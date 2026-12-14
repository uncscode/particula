"""Exercise SSH admission and ambiguous responses without invoking tools."""

import json
import os
import platform
import shutil
from pathlib import Path

import pytest

from particula.remote import ComputeClient, _analysis, _ssh, _ssh_worker
from particula.remote._records import ComputeError, digest, write
from particula.remote.tests.conftest import spec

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
            local, remote = argv[-2:]
            path = Path(remote.removeprefix("fixture:"))
            assert path.is_relative_to(host)
            shutil.copyfile(local, path)
            return b""
        message = json.loads(data)
        events.append(message)
        try:
            result = _ssh_worker.dispatch(message)
        except ComputeError as error:
            return json.dumps({"error": error.code}).encode()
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
