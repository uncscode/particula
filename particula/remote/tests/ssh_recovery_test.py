"""Exercise SSH admission and ambiguous responses without invoking tools."""

import json
import os
import platform
import shutil
from pathlib import Path

import pytest

import particula
from particula.remote import (
    ComputeClient,
    _analysis,
    _evidence,
    _ssh,
    _ssh_worker,
)
from particula.remote._records import ComputeError, digest, read, write
from particula.remote.tests.conftest import script_execution, spec

pytestmark = pytest.mark.skipif(
    not hasattr(os, "geteuid"), reason="POSIX SSH client"
)


@pytest.fixture
def target(tmp_path, script, monkeypatch):
    """Run both sides of the JSON exchange against a synthetic filesystem."""
    host = tmp_path / "host"
    host.mkdir()
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(platform, "node", lambda: "fixture-host")
    profile = tmp_path / "host.json"
    job = json.loads(script.read_bytes())
    write(
        profile,
        dict(
            alias="fixture",
            host=platform.node(),
            uid=os.geteuid(),
            directory=str(host),
            device="CPU",
            versions=job["environment"],
        ),
    )
    events = []

    def call(argv, data=b"", timeout=0):
        if argv[0] == "rsync":
            src, dest = argv[-2:]
            remote = src if src.startswith("fixture:") else dest
            path = Path(remote.removeprefix("fixture:"))
            assert path.is_relative_to(host)
            shutil.copyfile(
                src.removeprefix("fixture:"), dest.removeprefix("fixture:")
            )
            return b""
        message = json.loads(data)
        events.append(message)
        try:
            result = _ssh_worker.dispatch(message)
        except ComputeError as error:
            return json.dumps({"error": error.code}).encode()
        except (ValueError, KeyError, TypeError, OSError, RecursionError):
            return b'{"error":"provider"}'
        return json.dumps(
            {"result": result, "request_sha256": digest(message)}
        ).encode()

    monkeypatch.setattr(_ssh, "_call", call)
    monkeypatch.setattr(
        _ssh_worker._plan,
        "environment",
        lambda: {
            "versions": job["environment"],
            "code_sha256": "synthetic",
            "system": "Linux",
        },
    )
    monkeypatch.setattr(
        _ssh_worker._colab_bootstrap,
        "probe",
        lambda *_: {
            "gpu": None,
            "cpus": 2,
            "memory_mib": 4096,
            "free_mib": 1 if events[-1]["action"] == "launch" else 4,
        },
    )
    return dict(target="ssh", job=script, profile=profile), events


def test_development_profile(target, monkeypatch):
    """SSH and Slurm allow a matching dated Particula pin only."""
    args, events = target
    profile = read(args["profile"])
    pins = profile["versions"]
    version = "0.6.0.dev20261221"
    monkeypatch.setattr(particula, "__version__", version)
    pins["particula"] = version
    assert _ssh_worker.profile_terms(profile)["versions"] == pins
    for name in ("python", "numpy", "scipy"):
        with pytest.raises(ComputeError, match="Incompatible versions"):
            _ssh_worker.profile_terms(
                {**profile, "versions": {**pins, name: version}}
            )
    pins["particula"] = "0.6.0"
    with pytest.raises(ComputeError, match="Incompatible versions"):
        _ssh_worker.profile_terms(profile)
    pins["particula"] = "0.6.0.dev20260229"
    monkeypatch.setattr(particula, "__version__", pins["particula"])
    with pytest.raises(ComputeError, match="Invalid Particula version"):
        _ssh_worker.profile_terms(profile)
    with pytest.raises(ComputeError, match="Invalid Particula version"):
        _ssh_worker.profile_terms(profile, stored=True)
    assert not events


@pytest.mark.parametrize("snapshot", [0, 800_000, 1_200_000])
def test_capacity_by_phase(client, target, snapshot, monkeypatch):
    """Only a snapshot still needs allocation after the bundle arrives."""
    args, events = target
    job = json.loads(args["job"].read_bytes())
    for filename in ("value.txt", "other.txt"):
        path = args["job"].parent / "files" / filename
        path.write_bytes(b"0" * 800_000)
        job["inputs"][path.stem] = spec(path, "text")
    write(args["job"], job)
    plan = client.request("plan", **args)["result"]
    if snapshot:
        plan = _analysis.bind(
            plan, {"run_id": "c" * 64, "files": [{"bytes": snapshot}]}
        )
    run = {**plan, "run_id": "a" * 64, "attempt": "b" * 32}
    _ssh._control(run, "validate")
    _ssh._control(run, "prepare")
    for path in (args["job"].parent / "files").iterdir():
        _ssh._rsync(run, path.name, path, upload=True)

    class AdmittedError(Exception):
        """Stop after resolving the uploaded bundle, before execution."""

    def admitted(*_):
        raise AdmittedError

    monkeypatch.setattr(_ssh_worker._colab_worker, "_run_resolved", admitted)
    if snapshot > 1024**2:
        result = _ssh._control(run, "launch")
        assert result["rejected.json"]["error"] == "capacity"
    else:
        with pytest.raises(AdmittedError):
            _ssh._control(run, "launch")
    assert [event["required_bytes"] for event in events] == [
        plan["staged_bytes"] + snapshot,
        plan["staged_bytes"] + snapshot,
        snapshot,
    ]


def _inject_fault(monkeypatch, scenario):
    original = _ssh._call

    def intervene(argv, data=b"", timeout=0):
        if argv[0] == "rsync" or json.loads(data)["action"] != "launch":
            return original(argv, data, timeout)
        message = json.loads(data)
        req = message["request"]
        attempt = (
            Path(message["profile"]["directory"])
            / req["run_id"]
            / "attempts"
            / req["attempt"]
        )
        if scenario == "input_changed":
            (attempt / "work" / "value.txt").write_bytes(b"5")
        if scenario == "started":
            (attempt / "started").touch()
        if scenario not in ("input_changed", "post_start"):
            monkeypatch.setattr(
                _ssh_worker._colab_bootstrap,
                "probe",
                lambda *_: {"gpu": None, "cpus": 0},
            )
        reply = original(argv, data, timeout)
        if scenario == "mismatched":
            record = json.loads(reply)["result"]["rejected.json"]
            record["reservation_sha256"] = "0" * 64
            write(attempt / "rejected.json", record)
            raise ComputeError("transport", "Disconnected")
        if scenario == "lost":
            raise ComputeError("transport", "Disconnected")
        if scenario == "unbound":
            return b'{"error":"capacity"}'
        return reply

    def after_start(attempt, *args):
        assert (attempt / "started").exists()
        raise ComputeError("capacity", "No space")

    monkeypatch.setattr(_ssh, "_call", intervene)
    monkeypatch.setattr(_ssh_worker._colab_worker, "_execute", after_start)


@pytest.mark.parametrize(
    "scenario",
    [
        "capacity",
        "input_changed",
        "started",
        "post_start",
        "lost",
        "unbound",
        "mismatched",
    ],
)
def test_launch_outcomes(client, target, scenario, monkeypatch):
    """Settle only bound pre-start refusals and never resend launch."""
    args, events = target
    approved = client.request("plan", **args)["result"]["plan_sha256"]
    submit = {**args, "trust_script": True, "plan_sha256": approved}
    _inject_fault(monkeypatch, scenario)
    reply = client.request("submit", **submit)
    status = reply["result"]
    proven = scenario in ("capacity", "input_changed")
    assert status["state"] == ("failed" if proven else "unknown"), reply
    assert reply["error"]["code"] == (scenario if proven else "unknown")
    assert (Path(status["remote"]) / "started").exists() == (
        scenario in ("started", "post_start")
    )
    fresh = ComputeClient(client.root)
    assert fresh.request("submit", **submit) == reply
    ids = {key: status[key] for key in ("run_id", "attempt")}
    recovered = fresh.request("reconcile", target="ssh", **ids)["result"]
    if proven or scenario in ("lost", "unbound"):
        code = scenario if proven else "capacity"
        assert recovered["state"] == "failed" and recovered["error"] == code
        assert recovered["started"] is False
        assert all(recovered[key] == value for key, value in ids.items())
        replay = fresh.request("submit", **submit)
        assert replay["error"]["code"] == code and replay["result"] == recovered
    else:
        assert recovered["state"] == "unknown"
    assert sum(event["action"] == "launch" for event in events) == 1


def _submit_fixture(client, target, monkeypatch, code=0, *, lost=False):
    args, _ = target
    approved = client.request("plan", **args)["result"]["plan_sha256"]
    control = _ssh._control

    def send(run, action):
        result = control(run, action)
        if lost and action == "launch":
            raise ComputeError("transport", "Disconnected")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_control", send)
        patch.setattr(
            _ssh_worker._colab_worker, "_execute", script_execution(code)
        )
        reply = client.request(
            "submit", **args, trust_script=True, plan_sha256=approved
        )
    status = reply["result"]
    assert status["state"] == ("unknown" if lost else "succeeded"), reply
    ids = dict(target="ssh", run_id=status["run_id"], attempt=status["attempt"])
    attempt = client.root / "ssh" / ids["run_id"] / "attempts" / ids["attempt"]
    return ids, attempt, Path(status["remote"])


def test_mixed_build_store(client, target, monkeypatch, tmp_path):
    """Read both SSH histories offline without admitting the old build."""
    args, events = target
    runtime = _ssh._plan.environment()
    monkeypatch.setattr(_ssh._plan, "environment", lambda: runtime)

    def submit(version, submission):
        monkeypatch.setattr(particula, "__version__", version)
        pins = _ssh._plan.pins()
        runtime["versions"] = pins
        write(args["profile"], {**read(args["profile"]), "versions": pins})
        write(
            args["job"],
            {
                **read(args["job"]),
                "submission_id": submission,
                "environment": pins,
            },
        )
        return _submit_fixture(client, target, monkeypatch)

    ids, attempt, _ = submit("0.6.0.dev20261221", "day-one")
    original = read(attempt / "status.json")
    monkeypatch.setattr(particula, "__version__", "0.6.0.dev20261222")
    count = len(events)
    for op, fields in [
        ("plan", args),
        ("validate", args),
        (
            "submit",
            dict(args, trust_script=True, plan_sha256=original["plan_sha256"]),
        ),
        ("reconcile", ids),
        ("fetch", ids),
        ("persist", dict(ids, to=tmp_path)),
    ]:
        assert client.request(op, **fields)["error"]["code"] == "environment"
    with pytest.raises(ComputeError, match="Incompatible versions"):
        _ssh_worker.dispatch(events[0])
    assert len(events) == count

    current, _, _ = submit("0.6.0.dev20261222", "day-two")
    count = len(events)
    rows = client.request("runs", target="ssh")["result"]["runs"]
    assert {row["run_id"] for row in rows} == {ids["run_id"], current["run_id"]}
    assert client.request("status", **ids)["result"] == original
    lookup = client.request("lookup", target="ssh", submission_id="day-one")
    assert lookup["result"] == original
    assert client.request("outputs", **ids)["ok"]
    assert client.request("logs", **ids)["result"]["stdout"] == "done"
    assert read(attempt / "status.json") == original
    for field in ("environment", "profile"):
        damaged = {**original[field], "versions": runtime["versions"]}
        write(attempt / "status.json", {**original, field: damaged})
        assert (
            client.request("runs", target="ssh")["error"]["code"] == "identity"
        )
    write(attempt / "status.json", original)
    write(attempt / "receipt.json", {"manifest_sha256": "0" * 64})
    assert not client.request("runs", target="ssh")["ok"]
    assert len(events) == count


@pytest.mark.parametrize("code", [0, 1])
def test_saved_completion_environment(client, target, monkeypatch, code):
    """Bind both outcomes to the original installation across upgrades."""
    ids, attempt, _ = _submit_fixture(
        client, target, monkeypatch, code, lost=True
    )
    original = client.request("reconcile", **ids)["result"]
    assert original["state"] == ("failed" if code else "succeeded")
    assert original["completion_sha256"]
    count = len(target[1])
    monkeypatch.setattr(particula, "__version__", "0.6.0.dev20261222")
    current = {"versions": _ssh._plan.pins(), "code_sha256": "0" * 64}
    monkeypatch.setattr(_ssh._plan, "environment", lambda: current)
    assert client.request("status", **ids)["result"] == original
    assert client.request("runs", target="ssh")["result"]["runs"] == [original]

    damaged = original.copy()
    environment = damaged.pop("environment")
    for record in (
        damaged,
        {**original, "environment": {**environment, "code_sha256": "0" * 64}},
    ):
        write(attempt / "status.json", record)
        for op, fields in [("status", ids), ("runs", {"target": "ssh"})]:
            assert client.request(op, **fields)["error"]["code"] == "identity"
    assert len(target[1]) == count


@pytest.mark.parametrize("interrupted", [True, False])
def test_saved_before_probe(client, target, monkeypatch, interrupted):
    """Only records without evidence of execution may lack a probe."""
    args, events = target
    approved = client.request("plan", **args)["result"]["plan_sha256"]

    def stop(run, action):
        assert action == "prepare"
        if interrupted:
            raise SystemExit
        raise ComputeError("transport", "Disconnected")

    monkeypatch.setattr(_ssh, "_control", stop)
    submit = {**args, "trust_script": True, "plan_sha256": approved}
    if interrupted:
        with pytest.raises(SystemExit):
            client.request("submit", **submit)
    else:
        assert (
            client.request("submit", **submit)["error"]["code"] == "transport"
        )
    monkeypatch.setattr(particula, "__version__", "0.6.0.dev20261222")
    (status,) = client.request("runs", target="ssh")["result"]["runs"]
    assert status["state"] == ("unknown" if interrupted else "failed")
    assert "environment" not in status and "completion_sha256" not in status
    ids = dict(target="ssh", run_id=status["run_id"], attempt=status["attempt"])
    attempt = client.root / "ssh" / ids["run_id"] / "attempts" / ids["attempt"]
    path = attempt / "status.json"

    def reject():
        before = path.read_bytes()
        for op, fields in [("status", ids), ("runs", {"target": "ssh"})]:
            assert client.request(op, **fields)["error"]["code"] == "identity"
        assert path.read_bytes() == before

    for evidence in (
        {"detail": "transport"},
        {"started_at": 0},
        {"finished_at": 1},
        {"error": "runner_failed"},
        {"error": "timeout"},
    ):
        write(path, {**status, **evidence})
        reject()
    write(path, status)
    for filename in (
        "start.json",
        "completion.json",
        "outputs.json",
        "receipt.json",
        "diagnostics.json",
    ):
        record = attempt / filename
        record.touch()
        reject()
        record.unlink()
    assert client.request("status", **ids)["result"] == status
    assert not events


@pytest.mark.parametrize("refused", [False, True])
def test_reconcile_restored_reservation(client, target, monkeypatch, refused):
    """Neither reservation snapshot authorizes saving a worker outcome."""
    args, events = target
    approved = client.request("plan", **args)["result"]["plan_sha256"]
    reservations = []

    def checkpoint(path, record):
        if path.name == "status.json":
            if record["phase"] == "reserved":
                reservations.append(record.copy())
            elif record["phase"] == "complete" or "completion_sha256" in record:
                # Stop before publishing any of the worker's evidence locally.
                raise SystemExit
        write(path, record)

    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "write", checkpoint)
        if refused:
            _inject_fault(patch, "capacity")
        else:
            patch.setattr(
                _ssh_worker._colab_worker, "_execute", script_execution(0)
            )
        with pytest.raises(SystemExit):
            client.request(
                "submit", **args, trust_script=True, plan_sha256=approved
            )

    before, prepared = reservations
    assert "environment" not in before and "environment" in prepared
    ids = dict(target="ssh", run_id=before["run_id"], attempt=before["attempt"])
    attempt = client.root / "ssh" / ids["run_id"] / "attempts" / ids["attempt"]
    path = attempt / "status.json"
    running = read(path)
    assert running["phase"] == "running"
    for saved in reservations:
        write(path, saved)
        snapshot = path.read_bytes()
        assert client.request("reconcile", **ids)["result"] == saved
        assert client.request("status", **ids)["result"] == saved
        assert client.request("runs", target="ssh")["result"]["runs"] == [saved]
        assert path.read_bytes() == snapshot
        assert set(attempt.iterdir()) == {path, attempt / "work"}
    write(path, {**before, "phase": "running"})
    assert client.request("reconcile", **ids)["error"]["code"] == "identity"
    assert [event["action"] for event in events] == ["prepare", "launch"]

    write(path, running)
    with monkeypatch.context() as patch:

        def offline(run, action):
            raise ComputeError("transport", "Disconnected")

        patch.setattr(_ssh, "_control", offline)
        assert client.request("reconcile", **ids)["result"] == {
            **running,
            "detail": "transport",
        }
        assert read(path) == running
    outcome = client.request("reconcile", **ids)["result"]
    assert outcome["state"] == ("failed" if refused else "succeeded")
    assert outcome["error"] == ("capacity" if refused else None)
    assert client.request("status", **ids)["result"] == outcome
    assert client.request("runs", target="ssh")["result"]["runs"] == [outcome]
    assert [event["action"] for event in events] == [
        "prepare",
        "launch",
        "inspect",
    ]


def test_saved_refusal_environment(client, target, monkeypatch):
    """Even a refused launch follows a successful prepare probe."""
    args, events = target
    approved = client.request("plan", **args)["result"]["plan_sha256"]
    _inject_fault(monkeypatch, "capacity")
    status = client.request(
        "submit", **args, trust_script=True, plan_sha256=approved
    )["result"]
    assert status["started"] is False and status["state"] == "failed"
    ids = dict(target="ssh", run_id=status["run_id"], attempt=status["attempt"])
    attempt = client.root / "ssh" / ids["run_id"] / "attempts" / ids["attempt"]
    count = len(events)
    monkeypatch.setattr(particula, "__version__", "0.6.0.dev20261222")
    assert client.request("status", **ids)["result"] == status
    for omitted in ("observed", "started"):
        damaged = status.copy()
        del damaged["environment"], damaged[omitted]
        write(attempt / "status.json", damaged)
        assert client.request("status", **ids)["error"]["code"] == "identity"
    assert len(events) == count


def test_cached_completion_environment(client, target, monkeypatch):
    """An older interrupted save can lack hashes but still needs a probe."""
    fresh, ids, attempt, _ = _interrupt_status(client, target, monkeypatch)
    path = attempt / "status.json"
    saved = read(path)
    saved["phase"] = "complete"
    for field in ("completion_sha256", "manifest_sha256", "observed"):
        saved.pop(field)
    write(path, saved)
    monkeypatch.setattr(particula, "__version__", "0.6.0.dev20261222")
    assert fresh.request("status", **ids)["result"]["state"] == "succeeded"
    del saved["environment"]
    write(path, saved)
    assert fresh.request("status", **ids)["error"]["code"] == "identity"
    assert fresh.request("runs", target="ssh")["error"]["code"] == "identity"
    assert len(target[1]) == 2


@pytest.mark.parametrize("damage", ["missing", "malformed", "unreadable"])
def test_transfer_without_remote_logs(client, target, monkeypatch, damage):
    """Neither selective transfer needs the worker's private logs."""
    ids, attempt, remote = _submit_fixture(client, target, monkeypatch)
    logs = remote / "diagnostics.json"
    if damage == "missing":
        logs.unlink()
    elif damage == "malformed":
        logs.write_bytes(b"{")
    else:
        stat = Path.lstat

        def deny(path):
            if path == logs:
                pytest.fail("fetch must not probe diagnostics")
            return stat(path)

        monkeypatch.setattr(Path, "lstat", deny)
    store = client.root.parent / "archive"
    store.mkdir()
    downloaded = client.request("fetch", **ids, only=["result.txt"])
    saved = client.request("persist", **ids, to=store)
    assert downloaded["ok"] and saved["ok"], (downloaded, saved)
    for folder in (attempt.parents[1] / "copies", store / ids["run_id"]):
        assert (folder / ids["attempt"] / "result.txt").read_bytes() == b"10.0"
    assert [event["action"] for event in target[1]] == [
        "prepare",
        "launch",
        "fetch",
        "fetch",
    ]


@pytest.mark.parametrize(
    ("code", "damage"),
    [
        (0, "missing"),
        (0, "malformed"),
        (0, "digest"),
        (1, "unreadable"),
        (1, "identity"),
        (124, "oversized"),
        (124, "missing"),
    ],
)
def test_recover_without_remote_logs(client, target, monkeypatch, code, damage):
    """Settle lost replies now, retry optional diagnostics after restoration."""
    ids, attempt, remote = _submit_fixture(
        client, target, monkeypatch, code, lost=True
    )
    path = remote / "diagnostics.json"
    original = path.read_bytes()
    if damage == "missing":
        path.unlink()
    elif damage == "malformed":
        path.write_bytes(b"{")
    elif damage == "oversized":
        write(path, {**read(path), "stdout": "a" * 1024**2})
    elif damage == "identity":
        write(path, {**read(path), "attempt": "0" * 32})
    elif damage == "digest":
        write(path, {**read(path), "stdout": "edited"})
    with monkeypatch.context() as patch:
        if damage == "unreadable":
            open_file = Path.open

            def deny(file, *args, **kwargs):
                if file == path:
                    raise PermissionError
                return open_file(file, *args, **kwargs)

            patch.setattr(Path, "open", deny)
        assert "diagnostics.json" not in _ssh_worker._evidence(remote)
        fresh = ComputeClient(client.root)
        reply = fresh.request("reconcile", **ids)
        assert reply["ok"], reply
        state = reply["result"]
        assert state["exit_status"] == code
        assert (
            state["error"]
            == {0: None, 1: "runner_failed", 124: "timeout"}[code]
        )
        assert fresh.request("outputs", **ids)["ok"] == (code == 0)
        assert not (attempt / "diagnostics.json").exists()
        assert fresh.request("logs", **ids)["error"]["code"] == "unavailable"
    path.write_bytes(original)
    assert client.request("reconcile", **ids)["result"] == state
    assert client.request("logs", **ids)["result"]["stdout"] == "done"
    assert [e["action"] for e in target[1]] == [
        "prepare",
        "launch",
        "inspect",
        "inspect",
    ]


@pytest.mark.parametrize("damage", ["digest", "malformed", "conflict"])
def test_optional_launch_logs(client, target, monkeypatch, damage):
    """An invalid log in a reply or a local conflict cannot undo success."""
    control = _ssh._control

    def intervene(run, action):
        records = control(run, action)
        if action == "launch":
            if damage == "conflict":
                folder = (
                    client.root
                    / "ssh"
                    / run["run_id"]
                    / "attempts"
                    / run["attempt"]
                )
                (folder / "diagnostics.json").write_bytes(b"existing")
            elif damage == "digest":
                records["diagnostics.json"]["stdout"] = "edited"
            else:
                records["diagnostics.json"] = ["bad record"]
        return records

    monkeypatch.setattr(_ssh, "_control", intervene)
    ids, attempt, _ = _submit_fixture(client, target, monkeypatch)
    logs = attempt / "diagnostics.json"
    assert not client.request("logs", **ids)["ok"]
    assert client.request("outputs", **ids)["ok"]
    if damage == "conflict":
        assert logs.read_bytes() == b"existing"
        logs.unlink()
    else:
        assert not logs.exists()
    assert client.request("reconcile", **ids)["result"]["state"] == "succeeded"
    assert client.request("logs", **ids)["result"]["stdout"] == "done"


def test_required_evidence_without_logs(client, target, monkeypatch):
    """Only diagnostics are optional during reconciliation and transfer."""
    ids, attempt, remote = _submit_fixture(
        client, target, monkeypatch, lost=True
    )
    (remote / "diagnostics.json").unlink()
    products = [
        remote / name
        for name in (
            "request.json",
            "start.json",
            "completion.json",
            "outputs.json",
            "receipt.json",
        )
    ]
    for path in products:
        original = path.read_bytes()
        write(path, {**read(path), "attempt": "wrong"})
        assert not client.request("reconcile", **ids)["ok"], path
        assert read(attempt / "status.json")["state"] == "unknown"
        path.write_bytes(original)
    assert client.request("reconcile", **ids)["result"]["state"] == "succeeded"
    assert not (attempt / "diagnostics.json").exists()
    for path in [*products, remote / "work" / "result.txt"]:
        original = path.read_bytes()
        if path.suffix == ".json":
            write(path, {**read(path), "attempt": "wrong"})
        else:
            path.write_bytes(b"11.0")
        result = client.request("fetch", **ids)
        assert not result["ok"] and not result["result"]["verified"], path
        path.write_bytes(original)
    assert client.request("fetch", **ids)["result"]["verified"] == [
        "result.txt"
    ]
    assert sum(event["action"] == "launch" for event in target[1]) == 1


def _interrupt_status(client, target, monkeypatch, code=0, *, logs="saved"):
    """Stop after receiving worker proof, then disconnect the fixture."""
    args, events = target
    approved = client.request("plan", **args)["result"]["plan_sha256"]
    submit = {**args, "trust_script": True, "plan_sha256": approved}

    def interrupt(path, record):
        if path.name == "status.json" and record["state"] != "unknown":
            assert record["exit_status"] == code
            raise SystemExit(72)
        write(path, record)

    with monkeypatch.context() as patch:
        if logs == "pending":
            # Stop with the checked outcome records but no local log yet.
            patch.setattr(_ssh, "_save_diagnostics", lambda *_: None)
        patch.setattr(
            _ssh_worker._colab_worker, "_execute", script_execution(code, logs)
        )
        patch.setattr(_ssh, "write", interrupt)
        with pytest.raises(SystemExit, match="72"):
            client.request("submit", **submit)
    assert [event["action"] for event in events] == ["prepare", "launch"]
    req = events[-1]["request"]
    ids = dict(target="ssh", run_id=req["run_id"], attempt=req["attempt"])
    attempt = client.root / "ssh" / req["run_id"] / "attempts" / req["attempt"]

    def offline(_, action):
        events.append({"action": action})
        raise ComputeError("transport", "Disconnected")

    monkeypatch.setattr(_ssh, "_control", offline)
    return ComputeClient(client.root), ids, attempt, submit


@pytest.mark.parametrize(
    ("code", "error"), [(0, None), (1, "runner_failed"), (124, "timeout")]
)
def test_cached_terminal(client, target, monkeypatch, code, error):
    """Read terminal evidence offline and persist only on reconcile."""
    fresh, ids, attempt, submit = _interrupt_status(
        client, target, monkeypatch, code
    )
    path = attempt / "status.json"
    before = path.read_bytes()
    assert read(path)["state"] == "unknown"
    state = fresh.request("status", **ids)["result"]
    assert state["state"] == ("failed" if code else "succeeded")
    assert state["error"] == error and state["exit_status"] == code
    assert fresh.request("runs", target="ssh")["result"]["runs"] == [state]
    assert (
        fresh.request(
            "lookup", target="ssh", submission_id=state["submission_id"]
        )["result"]
        == state
    )
    assert fresh.request("submit", **submit)["result"] == state
    assert fresh.request("logs", **ids)["result"]["stdout"] == "done"
    outputs = fresh.request("outputs", **ids)
    if code:
        assert outputs["error"]["code"] == "unavailable"
    else:
        (location,) = outputs["result"]["locations"]
        assert location["source"] == "ssh_at_completion"
        assert location["downloaded"] is location["durable"] is None
    wrong = {**ids, "attempt": "wrong"}
    assert fresh.request("reconcile", **wrong)["error"]["code"] == "not_found"
    assert path.read_bytes() == before
    assert fresh.request("reconcile", **ids)["result"] == state
    assert read(path) == state and len(target[1]) == 2


@pytest.mark.parametrize("code", [0, 1, 124])
def test_resume_diagnostics(client, target, monkeypatch, code):
    """A settled outcome survives an outage without losing promised logs."""
    control = _ssh._control
    fresh, ids, attempt, _ = _interrupt_status(
        client, target, monkeypatch, code, logs="pending"
    )
    path = attempt / "status.json"
    state = fresh.request("status", **ids)["result"]
    assert state["state"] == ("failed" if code else "succeeded")
    assert state["exit_status"] == code
    assert fresh.request("outputs", **ids)["ok"] == (code == 0)
    assert not fresh.request("logs", **ids)["ok"]
    assert read(path)["state"] == "unknown" and len(target[1]) == 2
    assert fresh.request("reconcile", **ids)["result"] == state
    assert read(path) == state and not (attempt / "diagnostics.json").exists()

    monkeypatch.setattr(_ssh, "_control", control)
    restored = ComputeClient(client.root)
    assert restored.request("reconcile", **ids)["result"] == state
    assert restored.request("logs", **ids)["result"]["stdout"] == "done"
    assert restored.request("reconcile", **ids)["result"] == state
    assert read(path) == state
    assert [e["action"] for e in target[1]] == [
        "prepare",
        "launch",
        "inspect",
        "inspect",
    ]


def test_no_diagnostics_promised(client, target, monkeypatch):
    """An explicit absence of diagnostics requires no host contact."""
    fresh, ids, _, _ = _interrupt_status(
        client, target, monkeypatch, logs="none"
    )
    assert fresh.request("reconcile", **ids)["result"]["state"] == "succeeded"
    assert not fresh.request("logs", **ids)["ok"]
    assert len(target[1]) == 2


def test_diagnostics_stage_unlink_failure(client, target, monkeypatch):
    """Repeated cleanup errors leave the verified log recoverable offline."""
    import errno

    control = _ssh._control
    fresh, ids, attempt, _ = _interrupt_status(
        client, target, monkeypatch, 1, logs="pending"
    )
    logs = attempt / "diagnostics.json"
    unlink = os.unlink

    def deny(path, *args, **kwargs):
        if Path(path).name == logs.name and logs.stat().st_nlink == 2:
            raise OSError(errno.EIO, "temporary staging failure")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", deny)
        with patch.context() as online:
            online.setattr(_ssh, "_control", control)
            state = fresh.request("reconcile", **ids)["result"]
        assert state["error"] == "runner_failed" and logs.stat().st_nlink == 2
        inode = logs.stat().st_ino
        assert fresh.request("reconcile", **ids)["result"] == state
        assert fresh.request("logs", **ids)["error"]["code"] == "integrity"
    restored = ComputeClient(client.root)
    assert restored.request("reconcile", **ids)["result"] == state
    assert restored.request("logs", **ids)["result"]["stdout"] == "done"
    assert logs.stat().st_ino == inode and logs.stat().st_nlink == 1
    assert [e["action"] for e in target[1]] == ["prepare", "launch", "inspect"]


def _crash_log_publication(client, ids, point, *, offline=False):
    """Exit without cleanup during the initial publication or a retry."""
    import subprocess
    import sys

    import particula

    code = """
import json, os, platform, sys
from pathlib import Path
from particula.remote import ComputeClient, _ssh, _ssh_worker

root = Path(sys.argv[1])
platform.node = lambda: "fixture-host"
link, unlink = Path.hardlink_to, Path.unlink
point, offline = sys.argv[3:]
trace = root / "stage.txt"

def inspect(run, action):
    assert action == "inspect" and offline == "False"
    return _ssh_worker._evidence(Path(_ssh._remote(run)))

def publish(dest, staged):
    if dest.name == "diagnostics.json":
        trace.write_text(str(staged))
        if point == "before-link":
            os._exit(77)
    link(dest, staged)
    if dest.name == "diagnostics.json" and point == "after-link":
        os._exit(77)

def remove(path, *args, **kwargs):
    unlink(path, *args, **kwargs)
    if point == "after-unlink" and str(path) == trace.read_text():
        os._exit(77)

_ssh._control = inspect
Path.hardlink_to = publish
Path.unlink = remove
ComputeClient(root).request("reconcile", **json.loads(sys.argv[2]))
"""
    process = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            code,
            str(client.root),
            json.dumps(ids),
            point,
            str(offline),
        ],
        cwd=client.root,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(particula.__file__).parents[1]),
        },
        check=False,
    )
    assert process.returncode == 77
    return Path((client.root / "stage.txt").read_text())


@pytest.mark.parametrize(
    ("code", "retry_exits"),
    [
        (0, ()),
        (1, ("before-link", "after-link")),
        (124, ("after-link", "after-unlink")),
    ],
)
def test_staged_log_recovery(client, target, monkeypatch, code, retry_exits):
    """Finish a pre-link crash offline, even across further interruptions."""
    _, ids, attempt, _ = _interrupt_status(
        client, target, monkeypatch, code, logs="pending"
    )
    staged = _crash_log_publication(client, ids, "before-link")
    logs = attempt / "diagnostics.json"
    original = staged.read_bytes()
    inode = staged.stat().st_ino
    (marker,) = attempt.glob("publish-*.json")
    assert not logs.exists() and staged.stat().st_nlink == 1
    state = read(attempt / "status.json")
    assert state["exit_status"] == code
    for point in retry_exits:
        assert (
            _crash_log_publication(client, ids, point, offline=True) == staged
        )
        assert marker.exists()
        if point == "after-unlink":
            assert not staged.exists() and logs.stat().st_nlink == 1

    for _ in range(2):
        fresh = ComputeClient(client.root)
        assert fresh.request("reconcile", **ids)["result"] == state
        assert len(target[1]) == 2
        assert fresh.request("logs", **ids)["result"]["stdout"] == "done"
        assert logs.stat().st_ino == inode and logs.stat().st_nlink == 1
        assert logs.read_bytes() == original
        assert not staged.exists() and not marker.exists()


def test_staged_log_conflicts(client, target, monkeypatch):
    """Only publish the exact verified stage and never clobber a winner."""
    _, ids, attempt, _ = _interrupt_status(
        client, target, monkeypatch, 1, logs="pending"
    )
    staged = _crash_log_publication(client, ids, "before-link")
    logs = attempt / "diagnostics.json"
    (marker,) = attempt.glob("publish-*.json")
    original = staged.read_bytes()
    state = read(attempt / "status.json")

    def reconcile():
        fresh = ComputeClient(client.root)
        assert fresh.request("reconcile", **ids)["result"] == state
        assert len(target[1]) == 2

    def blocked():
        reconcile()
        assert marker.exists() and staged.exists() and not logs.exists()

    staged.write_bytes(original.replace(b"done", b"edit"))
    blocked()
    staged.write_bytes(original)
    extra = attempt / "extra"
    extra.hardlink_to(staged)
    blocked()
    assert extra.samefile(staged)
    extra.unlink()

    # Keep the file inode and scratch name but change the directory inode.
    scratch = staged.parent
    saved = scratch.rename(attempt / "saved")
    scratch.mkdir()
    (saved / logs.name).rename(staged)
    blocked()
    staged.rename(saved / logs.name)
    scratch.rmdir()
    saved.rename(scratch)

    link = Path.hardlink_to

    def compete(dest, source):
        assert dest == logs and source == staged
        dest.write_bytes(b"existing")
        link(dest, source)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "hardlink_to", compete)
        reconcile()
    assert logs.read_bytes() == b"existing" and staged.read_bytes() == original
    assert marker.exists()
    logs.unlink()
    reconcile()
    assert logs.read_bytes() == original and not marker.exists()


def test_interrupted_log_publication(client, target, monkeypatch):
    """Recover only our interrupted link pair, offline after process exit."""
    _, ids, attempt, _ = _interrupt_status(
        client, target, monkeypatch, 1, logs="pending"
    )
    staged = _crash_log_publication(client, ids, "after-link")
    logs = attempt / "diagnostics.json"
    assert logs.samefile(staged) and logs.stat().st_nlink == 2
    original = logs.read_bytes()

    def retry():
        fresh = ComputeClient(client.root)
        status = fresh.request("reconcile", **ids)["result"]
        assert status["error"] == "runner_failed" and len(target[1]) == 2
        return fresh.request("logs", **ids)

    extra = attempt / "unrelated"
    extra.hardlink_to(logs)
    assert retry()["error"]["code"] == "integrity"
    assert extra.samefile(staged) and logs.stat().st_nlink == 3
    extra.unlink()
    logs.write_bytes(original.replace(b"done", b"edit"))
    assert retry()["error"]["code"] == "integrity"
    assert staged.samefile(logs) and b"edit" in logs.read_bytes()
    logs.write_bytes(original)

    # Even an identical pair at the original paths needs the recorded inode.
    saved = attempt / "saved"
    other = attempt / "other"
    staged.rename(saved)
    logs.rename(other)
    logs.write_bytes(original)
    staged.hardlink_to(logs)
    assert retry()["error"]["code"] == "integrity"
    assert logs.samefile(staged) and logs.read_bytes() == original
    staged.unlink()
    logs.unlink()
    saved.rename(staged)
    other.rename(logs)
    assert retry()["result"]["stdout"] == "done"
    assert logs.stat().st_nlink == 1 and logs.read_bytes() == original
    assert not staged.exists() and not list(attempt.glob("publish-*.json"))
    assert retry()["result"]["stdout"] == "done"


@pytest.mark.parametrize("fault", ["completion", "logs", "conflict", "race"])
def test_diagnostics_conflict(client, target, monkeypatch, fault):
    """Reject changed remote records and never replace a local entry."""
    control = _ssh._control
    fresh, ids, attempt, _ = _interrupt_status(
        client, target, monkeypatch, logs="pending"
    )
    path = attempt / "diagnostics.json"
    if fault == "conflict":
        path.write_bytes(b"existing")

    def inspect(run, action):
        assert action == "inspect"
        reply = control(run, action)
        if fault == "completion":
            reply["completion.json"]["reservation_sha256"] = "0" * 64
        if fault == "logs":
            reply["diagnostics.json"]["stdout"] = "changed"
        if fault == "race":
            path.write_bytes(b"existing")
        return reply

    monkeypatch.setattr(_ssh, "_control", inspect)
    assert fresh.request("reconcile", **ids)["result"]["state"] == "succeeded"
    assert not fresh.request("logs", **ids)["ok"]
    if fault in ("conflict", "race"):
        assert path.read_bytes() == b"existing"
    else:
        assert not path.exists()
    assert len(target[1]) == (2 if fault == "conflict" else 3)


@pytest.mark.parametrize("logs", ["saved", "pending"])
def test_legacy_cached_success(client, target, monkeypatch, logs):
    """Older interrupted attempts have no prepublication or worker pins."""
    control = _ssh._control
    fresh, ids, attempt, _ = _interrupt_status(
        client, target, monkeypatch, logs=logs
    )
    path = attempt / "status.json"
    status = read(path)
    for field in ("completion_sha256", "manifest_sha256"):
        status.pop(field, None)
    write(path, status)
    completion = attempt / "completion.json"
    record = read(completion)
    del record["reservation_sha256"]
    write(completion, record)
    write(Path(status["remote"]) / "completion.json", record)
    assert fresh.request("outputs", **ids)["ok"]
    assert read(path) == status
    monkeypatch.setattr(_ssh, "_control", control)
    assert fresh.request("reconcile", **ids)["result"]["state"] == "succeeded"
    assert read(path)["completion_sha256"] == digest(record)
    assert fresh.request("logs", **ids)["result"]["stdout"] == "done"
    assert len(target[1]) == (3 if logs == "pending" else 2)


@pytest.mark.parametrize(
    "damage",
    ["partial", "attempt", "receipt", "reservation", "failure", "manifest"],
)
def test_unproven_cache(client, target, monkeypatch, damage):
    """Incomplete or inconsistent local records cannot settle an attempt."""
    fresh, ids, attempt, _ = _interrupt_status(client, target, monkeypatch)
    if damage == "partial":
        (attempt / "receipt.json").unlink()
    elif damage == "receipt":
        path = attempt / "receipt.json"
        write(path, {**read(path), "manifest_sha256": "a" * 64})
    elif damage == "manifest":
        run = read(attempt.parents[1] / "compute-run.json")
        path = attempt / "outputs.json"
        manifest = read(path)
        manifest["files"][0]["bytes"] += 1
        write(path, manifest)
        write(attempt / "receipt.json", _evidence.receipt(run, attempt))
    else:
        path = attempt / "completion.json"
        changed = {
            "attempt": {"attempt": "a" * 32},
            "reservation": {"reservation_sha256": "a" * 64},
            "failure": {"exit_status": 1},
        }[damage]
        write(path, {**read(path), **changed})
    assert fresh.request("status", **ids)["result"]["state"] == "unknown"
    assert not fresh.request("outputs", **ids)["ok"]
    assert fresh.request("reconcile", **ids)["result"]["state"] == "unknown"
    assert [e["action"] for e in target[1]] == ["prepare", "launch", "inspect"]


def test_resume_partial_cache(client, target, monkeypatch):
    """A missing receipt permits inspection, never a contradictory refusal."""
    control = _ssh._control
    fresh, ids, attempt, _ = _interrupt_status(client, target, monkeypatch)
    (attempt / "receipt.json").unlink()

    def refusal(run, action):
        assert action == "inspect"
        return {
            "rejected.json": _ssh_worker.rejection(
                _ssh._request(run), "capacity"
            )
        }

    monkeypatch.setattr(_ssh, "_control", refusal)
    assert fresh.request("reconcile", **ids)["result"]["state"] == "unknown"
    monkeypatch.setattr(_ssh, "_control", control)
    assert fresh.request("reconcile", **ids)["result"]["state"] == "succeeded"
    assert fresh.request("outputs", **ids)["ok"]
    assert [e["action"] for e in target[1]] == ["prepare", "launch", "inspect"]
