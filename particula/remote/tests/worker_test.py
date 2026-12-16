"""Real Linux processes, fresh clients and durable worker recovery."""

import os
import signal
import sys
import time
from pathlib import Path

import pytest

from particula.remote import (
    ComputeClient,
    _dispatcher,
    _evidence,
    _queue,
    _supervisor,
)
from particula.remote import _worker_plan as plans
from particula.remote._records import ComputeError, read, write
from particula.remote.tests.conftest import spec

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux worker")


@pytest.fixture
def request_worker(client, tmp_path):
    """Reopen from a separate client for every operation."""
    profile = tmp_path / "worker.json"
    identity = client.request("capabilities", target="worker")["result"][
        "identity"
    ]
    write(
        profile,
        {
            "identity": identity,
            "cpus": 2,
            "memory_mib": 2048,
            "walltime_s": 90,
            "gpus": [],
        },
    )

    def request(op, error=None, **args):
        response = ComputeClient(client.root).request(
            op, target="worker", profile=profile, **args
        )
        if error:
            assert not response["ok"] and response["error"]["code"] == error, (
                response
            )
            return None
        assert response["ok"], response
        return response["result"]

    return request


def submit(api, path):
    """Approve a fixture and save its attempt."""
    plan = api("plan", job=path)
    return api(
        "submit", job=path, trust_script=True, plan_sha256=plan["plan_sha256"]
    )


def ids(row):
    """Pin one exact attempt."""
    return {k: row[k] for k in ("run_id", "attempt")}


def change(script, source, seconds=60):
    """Update a reviewed fixture and its declared digest."""
    job = read(script)
    path = script.parent / "files" / "scale.py"
    path.write_text(source)
    job["entry_point"] = spec(path, "python")
    job["resources"]["walltime_s"] = seconds
    write(script, job)


@pytest.mark.parametrize("fixture", ["recipe", "script"])
def test_round_trip(request_worker, fixture, request, client):
    """Disconnect, verify receipt and selectively publish approved bytes."""
    api = request_worker
    path = request.getfixturevalue(fixture)
    api("submit", job=path, plan_sha256="wrong", error="stale_plan")
    assert not client.root.exists()
    first = submit(api, path)
    assert first["position"] == 1 and first["state"] == "queued"
    assert api("lookup", submission_id=first["submission_id"])["attempts"] == [
        first["attempt"]
    ]
    assert submit(api, path) == first
    assert api("drain") == {"quarantined": 0, "queued": 0}
    key = ids(first)
    status = api("status", **key)
    assert status["state"] == "succeeded", (
        status["failure"],
        status["exit_status"],
        api("logs", **key),
    )
    assert status["device"] == "cpu"
    out = api("outputs", **key)
    assert out["receipt"]["checks"]["declared_outputs"]
    selection = [out["files"][-1]["path"]]
    assert api("fetch", **key, only=selection)["verified"] == selection
    api(
        "retry",
        **key,
        submission_id="again",
        trust_script=True,
        plan_sha256=first["plan_sha256"],
        error="conflict",
    )
    assert api("cancel", **key)["state"] == "succeeded"
    assert api("queue")["attempts"] == []
    attempt = plans.folder(client.root / "worker", first)
    (attempt / "work" / selection[0]).write_bytes(b"tamper")
    api("outputs", **key, error="integrity")


def _start(api, script, client):
    job = submit(api, script)
    profile = read(script.parent / "worker.json")
    root = client.root / "worker"
    with _queue.connect(root, profile) as db:
        row = _queue.claim(db, profile)
        assert row["attempt"] == job["attempt"]
        pid = _dispatcher.reconcile(db, root, profile, row, start=True)
        # Simulate disconnect after spawn, before PID registration.
        assert _dispatcher.reconcile(db, root, profile, row, start=True) is None
    return ids(job), pid


def _until(test):
    deadline = time.monotonic() + 15
    while not test():
        assert time.monotonic() < deadline
        time.sleep(0.05)


def _group_gone(pgid):
    # A zombie can remain in the group until its new parent reaps it.
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    return False


@pytest.mark.slow
def test_restart_cancel(request_worker, client, script):
    """Adopt one live process and cancel its group with partial logs."""
    api = request_worker
    change(
        script,
        """import subprocess,sys,time
p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(15)"])
print("started",p.pid,flush=True)
time.sleep(15)""",
    )
    key, pid = _start(api, script, client)
    try:
        _until(lambda: "started" in api("logs", **key)["tail"])
        row = api("reconcile", **key)
        assert row["state"] == "running" and row["pid"] == pid
        assert not _supervisor.alive(
            {**row, "generation": row["generation"] + 1}
        )
        assert not _supervisor.alive({**row, "boot": "previous"})
        assert not _supervisor.alive({**row, "supervisor": "wrong"})
        assert api("cancel", **key)["cancel_requested"]
        api("drain")
        assert api("status", **key)["state"] == "cancelled"
        assert api("logs", **key)["tail"].count("started") == 1
        assert _supervisor.empty(pid)
    finally:
        api("cancel", **key)
        os.waitpid(pid, 0)


def test_running_cancel(monkeypatch, tmp_path):
    """A recorded cancellation interrupts monitoring before the next sleep."""
    from types import SimpleNamespace

    row = {
        "run_id": "run",
        "attempt": "attempt",
        "supervisor": "owner",
        "pid": os.getpid(),
        "walltime_s": 60,
        "cancel_requested": 1,
    }
    monkeypatch.setattr(_queue, "get", lambda *_: row)
    monkeypatch.setattr(_supervisor, "alive", lambda current: current is row)
    monkeypatch.setattr(os, "waitid", lambda *_: None)
    clock = SimpleNamespace(
        monotonic=lambda: 0,
        sleep=lambda _: pytest.fail("Ignored cancellation"),
    )
    monkeypatch.setattr(_supervisor, "time", clock)
    assert _supervisor._monitor(None, row, tmp_path, 1) == "cancelled"


@pytest.mark.parametrize("status", [0, 9, None])
def test_deadline_poll(monkeypatch, tmp_path, status):
    """A late poll preserves an observed exit and leaves the leader unreaped."""
    import subprocess
    from types import SimpleNamespace

    now = 0.0
    with subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            "-I",
            "-c",
            "import os, sys; os.read(0, 1); os._exit(int(sys.argv[1]))",
            str(status or 0),
        ],
        stdin=subprocess.PIPE,
        process_group=0,
    ) as child:

        def advance(_interval):
            nonlocal now
            assert now == 0.0  # No extra poll after the deadline.
            now = 0.97
            if status is not None:
                child.stdin.close()
                os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
            now = 1.004

        clock = SimpleNamespace(monotonic=lambda: now, sleep=advance)
        monkeypatch.setattr(_supervisor, "time", clock)
        monkeypatch.setattr(_supervisor, "_pulse", lambda *_: False)
        reason = _supervisor._monitor(
            None, {"walltime_s": 1}, tmp_path, child.pid
        )
        assert reason == ("timeout" if status is None else None)
        observed = os.waitid(
            os.P_PID, child.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG
        )
        if status is None:
            assert observed is None
        else:
            assert observed.si_status == status


@pytest.mark.slow
def test_timeout(request_worker, client, script):
    """Restart after a claim with no process and enforce a hard wall time."""
    api = request_worker
    change(script, "import time; time.sleep(20)", 1)
    key = ids(submit(api, script))
    with _queue.connect(
        client.root / "worker", read(script.parent / "worker.json")
    ) as db:
        claim = _queue.claim(db, read(script.parent / "worker.json"))
    api("drain")
    row = api("status", **key)
    assert row["state"] == "failed" and row["failure"] == "timeout"
    assert row["supervisor"] == claim["supervisor"] and _supervisor.empty(
        row["pid"]
    )


@pytest.mark.slow
def test_orphan(request_worker, client, script):
    """A dead supervisor never proves exit of its live workload."""
    api = request_worker
    change(script, 'import time; print("ready",flush=True); time.sleep(2)')
    key, pid = _start(api, script, client)
    try:
        _until(lambda: "ready" in api("logs", **key)["tail"])
        assert _supervisor.alive(api("status", **key))
        os.kill(pid, signal.SIGKILL)
    finally:
        os.waitpid(pid, 0)
    orphan = api("reconcile", **key)
    assert orphan["state"] == "unknown"
    api("resolve", **key, reason="operator", error="busy")
    _until(lambda: _group_gone(orphan["pgid"]))
    _until(lambda: _supervisor.empty(pid))
    row = api("resolve", **key, reason="observed-exit")
    assert (
        row["state"] == "failed"
        and row["resolution"]["reason"] == "observed-exit"
    )


def _check_sync_before_commit(monkeypatch, path):
    """Observe actual fsync calls made by the recovering client."""
    synced = []
    original_sync = os.fsync
    original_finish = _dispatcher._finish

    def sync(fd):
        original_sync(fd)
        synced.append(Path(os.readlink(f"/proc/self/fd/{fd}")))

    def finish(db, row, **proof):
        assert not db.in_transaction
        work = path / "work"
        assert synced.index(work / "result.txt") < synced.index(work)
        for name in (
            "outputs.json",
            "device.json",
            "receipt.json",
            "exit.json",
        ):
            assert synced.index(path / name) < synced.index(path)
        assert synced.index(work) < synced.index(path)
        assert synced[-4:] == [path, *path.parents[:3]]
        return original_finish(db, row, **proof)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(_dispatcher, "_finish", finish)


@pytest.mark.parametrize(
    "when",
    [
        pytest.param("before", marks=pytest.mark.remote_integration),
        "after",
        pytest.param("complete", marks=pytest.mark.remote_integration),
        pytest.param("full", marks=pytest.mark.remote_integration),
        pytest.param("sync", marks=pytest.mark.remote_integration),
        pytest.param("barrier", marks=pytest.mark.remote_integration),
        pytest.param("intent", marks=pytest.mark.remote_integration),
    ],
)
def test_publication_crash(request_worker, client, script, monkeypatch, when):
    """Interrupt a real supervisor around publication. A receipt alone cannot qualify."""
    api = request_worker
    original = _supervisor.command

    def command(action, *args):
        result = original(action, *args)
        if action == "supervise":
            inject = f"""
_write=_supervisor.write
_immutable=_supervisor.plans.immutable
def install(path, data):
    if path.name=="success.json" and "{when}"=="intent": raise OSError(28,"full")
    _immutable(path, data)
_supervisor.plans.immutable=install
_flush=_supervisor.plans._sync
flushed=False
def flush(path):
    global flushed
    if (path/"receipt.json").exists() and not (path/"exit.json").exists():
        if "{when}"=="barrier": raise OSError(5,"I/O")
        _flush(path)
        flushed=True
    else:
        _flush(path)
_supervisor.plans._sync=flush
_sync=_supervisor.plans._sync_file
def sync(path):
    if path.name=="result.txt" and "{when}"=="sync": raise OSError(5,"I/O")
    _sync(path)
_supervisor.plans._sync_file=sync
def interrupt(path,data):
    if path.name=="receipt.json" and "{when}"=="before": os._exit(7)
    if path.name=="exit.json" and "{when}"=="complete":
        assert flushed
    if path.name=="exit.json" and "{when}"=="full": raise OSError(28,"full")
    _write(path,data)
    if path.name=="receipt.json" and "{when}"=="after": os._exit(7)
    if path.name=="exit.json" and "{when}"=="complete": os._exit(7)
_supervisor.write=interrupt
"""
            result[4] = result[4].replace(
                "_supervisor.supervise(", inject + "_supervisor.supervise("
            )
        return result

    monkeypatch.setattr(_supervisor, "command", command)
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == (
        1 if when in ("full", "sync", "barrier", "intent") else 7
    )
    root = client.root / "worker"
    path = plans.folder(root, key)
    bound = api("status", **key)
    assert bound["exit_status"] == 0 and bound["receipt_sha256"]
    assert (path / "success.json").exists() == (when != "intent")
    if when == "complete":
        _check_sync_before_commit(monkeypatch, path)
    row = api("reconcile", **key)
    assert row["state"] == ("succeeded" if when == "complete" else "unknown")
    if when != "complete":
        assert not (path / "exit.json").exists()
        if when in ("after", "full", "barrier"):
            run = {**plans.stored(root, row), "device": "cpu"}
            _evidence.verify(run, path)
        else:
            assert not (path / "receipt.json").exists()
        assert api("drain")["quarantined"] == 1
        api("outputs", **key, error="unavailable")
        timestamp = api("cancel", **key)["cancel_requested"]
        row = api("resolve", **key, reason="observed-exit")
        assert row["state"] == "succeeded", row
        assert row["cancel_requested"] == timestamp
        assert row["resolution"]["reason"] == "observed-exit"
        assert api("outputs", **key)["receipt"]["exit_status"] == 0
        assert api("fetch", **key)["verified"] == ["result.txt"]
        api(
            "retry",
            **key,
            trust_script=True,
            submission_id="another",
            plan_sha256=row["plan_sha256"],
            error="conflict",
        )
    assert api("logs", **key)["tail"].count("Scaled") == 1
    api("drain")
    assert api("logs", **key)["tail"].count("Scaled") == 1
    assert len(api("runs")["attempts"]) == 1


def test_disk_full(request_worker, client, script, monkeypatch):
    """Fail launch with ENOSPC, then cancel the intact unstarted claim."""
    api = request_worker
    key = ids(submit(api, script))

    def full(*args):
        raise OSError(28, "no space")

    monkeypatch.setattr(_dispatcher, "_launch", full)
    api("drain", error="local_io")
    assert api("cancel", **key)["state"] == "claimed"
    assert api("reconcile", **key)["state"] == "cancelled"
    assert api("logs", **key)["tail"] == ""


def test_device(monkeypatch):
    """Refuse a mismatched UUID before loading any reviewed CUDA script."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a")
    monkeypatch.setattr(_supervisor.ctypes, "CDLL", lambda _: None)
    monkeypatch.setattr(_supervisor, "_cuda_uuid", lambda _: "GPU-b")
    with pytest.raises(ComputeError, match="ordinal"):
        _supervisor._device("GPU-a")


@pytest.mark.parametrize("boundary", ["before", "after"])
def test_dispatcher_death(request_worker, client, script, boundary):
    """A crash either side of spawn must still run the workload exactly once."""
    import subprocess

    api = request_worker
    job = submit(api, script)
    program = """
import os,sys
from particula.remote import _dispatcher
from particula.remote.__main__ import main

launch=_dispatcher._launch
def interrupt(*args):
    if sys.argv[0]=="after":
        launch(*args)
    os._exit(42)
_dispatcher._launch=interrupt
sys.argv=sys.argv[1:]
main()
"""
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            program,
            boundary,
            "serve",
            "--target",
            "worker",
            "--root",
            str(client.root),
            "--profile",
            str(script.parent / "worker.json"),
        ],
        check=False,
        timeout=20,
    )
    assert result.returncode == 42
    key = ids(job)
    token = api("status", **key)["supervisor"]
    api("drain")
    status = api("status", **key)
    assert status["state"] == "succeeded" and token == status["supervisor"]
    assert api("logs", **key)["tail"].count("Scaled one value") == 1


def test_cancel_queued_and_lock(request_worker, script, client):
    """Cancellation wins before claim. An existing dispatcher excludes another."""
    api = request_worker
    key = ids(submit(api, script))
    with _dispatcher._lock(client.root / "worker" / "dispatch.lock"):
        api("drain", error="busy")
        assert api("cancel", **key)["state"] == "cancelled"
    assert api("drain")["queued"] == 0
    assert api("status", **key)["supervisor"] is None


def test_admission_failure(request_worker, script, client):
    """Script trust, capacity, policy and request identities are non-interchangeable."""
    api = request_worker
    job = read(script)
    plan = api("plan", job=script)
    api(
        "submit",
        job=script,
        plan_sha256=plan["plan_sha256"],
        error="trust_required",
    )
    assert not client.root.exists()
    job["resources"]["backend"] = "cuda"
    write(script, job)
    api("plan", job=script, error="unsupported")
    job["resources"]["backend"] = "python"
    write(script, job)
    row = submit(api, script)
    job["arguments"] = ["3.5"]
    write(script, job)
    changed = api("plan", job=script)
    api(
        "submit",
        job=script,
        plan_sha256=changed["plan_sha256"],
        trust_script=True,
        error="conflict",
    )
    assert (
        api("lookup", submission_id=row["submission_id"])["attempt"]
        == row["attempt"]
    )
    profile = script.parent / "worker.json"
    write(profile, {**read(profile), "cpus": 4})
    api("lookup", submission_id=row["submission_id"], error="identity")


def test_damaged_exit(request_worker, client, script):
    """A contradictory terminal record cannot qualify corrupted outputs."""
    api = request_worker
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    path = plans.folder(client.root / "worker", key)
    exit_record = read(path / "exit.json")
    write(path / "exit.json", {**exit_record, "failure": False})
    assert api("reconcile", **key)["state"] == "unknown"
    # Restoring proof and resolving must preserve the success, even if the
    # operator initially only saw the damaged record.
    write(path / "exit.json", exit_record)
    assert (
        api("resolve", **key, reason="recovered-record")["state"] == "succeeded"
    )


def test_changed_receipt(request_worker, client, script):
    """The terminal proof pins the manifest even before the first reconnect."""
    from particula.remote._records import fingerprint

    api = request_worker
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    folder = plans.folder(client.root / "worker", key)
    data = folder / "work" / "result.txt"
    data.write_text("wrong")
    manifest = read(folder / "outputs.json")
    manifest["files"][0].update(fingerprint(data))
    write(folder / "outputs.json", manifest)
    status = read(folder / "receipt.json")
    status["manifest_sha256"] = fingerprint(folder / "outputs.json")["sha256"]
    write(folder / "receipt.json", status)
    assert api("reconcile", **key)["state"] == "unknown"
    api("fetch", **key, error="unavailable")


@pytest.mark.remote_integration
@pytest.mark.parametrize("blocked", ["exit.json", "receipt.json", "result.txt"])
def test_unreadable_proof(request_worker, client, script, monkeypatch, blocked):
    """A temporary read error must never authorize repeating a success."""
    from pathlib import Path

    api = request_worker
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    path = plans.folder(client.root / "worker", key)
    assert read(path / "exit.json")["exit_status"] == 0
    assert read(path / "receipt.json")["exit_status"] == 0
    original = Path.open

    def deny(self, *args, **kwargs):
        if self.name == blocked:
            raise PermissionError("temporarily inaccessible")
        return original(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", deny)
        assert api("reconcile", **key)["state"] == "unknown"
        row = api("resolve", **key, reason="observed-exit")
        assert row["state"] == "unknown" and row["resolution"] is None
    assert api("reconcile", **key)["state"] == "succeeded"
    api(
        "retry",
        **key,
        submission_id="repeat",
        trust_script=True,
        plan_sha256=row["plan_sha256"],
        error="conflict",
    )
    assert len(api("runs")["attempts"]) == 1


def test_committed_reference(request_worker, client, script, monkeypatch):
    """A full disk after commit still leaves one discoverable reservation."""
    api = request_worker
    plan = api("plan", job=script)

    def full(*args):
        raise OSError(28, "private path")

    with monkeypatch.context() as patch:
        patch.setattr(plans, "publish_run", full)
        reply = client.request(
            "submit",
            target="worker",
            job=script,
            profile=script.parent / "worker.json",
            trust_script=True,
            plan_sha256=plan["plan_sha256"],
        )
    assert reply["error"]["code"] == "local_io"
    assert "lookup" in reply["error"]["message"] and "private path" not in str(
        reply
    )
    ref = reply["result"]
    row = api("lookup", submission_id=ref["submission_id"])
    assert ids(row) == ids(ref) and row["state"] == "queued"
    api("drain")
    assert api("status", **ids(ref))["state"] == "succeeded"
    assert len(api("runs")["attempts"]) == 1


def test_orphan_handoff(request_worker, client, script, monkeypatch):
    """A live same-group successor can be invisible to one /proc scan."""
    from pathlib import Path

    api = request_worker
    change(
        script,
        """import os, time
from pathlib import Path
print("leader", os.getpid(), flush=True)
deadline = time.monotonic() + 12
while not Path("handoff").exists() and time.monotonic() < deadline:
    time.sleep(0.01)
if os.fork():
    os._exit(0)
print("successor", os.getpgrp(), flush=True)
while not Path("done").exists() and time.monotonic() < deadline:
    time.sleep(0.01)
""",
    )
    key, pid = _start(api, script, client)
    path = plans.folder(client.root / "worker", key) / "work"
    try:
        _until(lambda: "leader" in api("logs", **key)["tail"])
        group = int(api("logs", **key)["tail"].split()[-1])
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        assert api("reconcile", **key)["state"] == "unknown"
        original = Path.iterdir

        def snapshot(self):
            entries = list(original(self))
            if self == Path("/proc") and not (path / "handoff").exists():
                (path / "handoff").touch()
                _until(
                    lambda: f"successor {group}" in api("logs", **key)["tail"]
                )
                _until(lambda: (_supervisor.process(group) or ("Z",))[0] == "Z")
            return iter(entries)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "iterdir", snapshot)
            api("resolve", **key, reason="snapshot", error="busy")
        assert not _supervisor.empty(pid)
        held = api("queue")["attempts"][0]
        assert held["state"] == "unknown" and held["pgid"] == group
    finally:
        (path / "done").touch()
        (path / "handoff").touch()
        _until(lambda: _supervisor.empty(pid))
    _until(lambda: _group_gone(group))
    assert (
        api("resolve", **key, reason="gone")["failure"] == "operator_resolved"
    )


def test_launch_gate(request_worker, script, client, monkeypatch):
    """A supervisor lost before recording the group cannot leave running work."""
    api = request_worker
    original = _supervisor.command

    def interrupt(action, *args):
        result = original(action, *args)
        if action == "supervise":
            result[4] = result[4].replace(
                "_supervisor.supervise(",
                "_supervisor._release_child = lambda *args: os._exit(42)\n"
                "_supervisor.supervise(",
            )
        return result

    monkeypatch.setattr(_supervisor, "command", interrupt)
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 42
    _until(lambda: _supervisor.empty(pid))
    row = api("reconcile", **key)
    assert row["pgid"] is None and row["state"] == "unknown"
    assert api("logs", **key)["tail"] == ""
    assert not (
        plans.folder(client.root / "worker", key) / "device.json"
    ).exists()
    assert api("resolve", **key, reason="gone")["state"] == "failed"


def test_late_cancel(request_worker, client, script):
    """A late cancel records intent without hiding a completed result."""
    api = request_worker
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    folder = plans.folder(client.root / "worker", key)
    assert read(folder / "exit.json")["receipt_sha256"]
    assert api("cancel", **key)["cancel_requested"]
    row = api("reconcile", **key)
    assert row["state"] == "succeeded" and row["cancel_requested"]
    assert api("outputs", **key)["receipt"]["exit_status"] == 0
    assert api("fetch", **key)["verified"] == ["result.txt"]
    api(
        "retry",
        **key,
        submission_id="again",
        trust_script=True,
        plan_sha256=row["plan_sha256"],
        error="conflict",
    )


def test_process_visibility(monkeypatch):
    """Foreign stat restrictions cannot obscure a potentially relevant PID."""
    from pathlib import Path

    me = os.getpid()
    session = os.getsid(me)
    original = _supervisor.process

    def restricted(pid):
        if pid == me:
            raise PermissionError
        return original(pid)

    monkeypatch.setattr(_supervisor, "process", restricted)
    monkeypatch.setattr(Path, "iterdir", lambda _: iter([Path(f"/proc/{me}")]))
    assert _supervisor.empty(session + 1)
    assert not _supervisor.empty(session)
    monkeypatch.setattr(os, "getsid", restricted)
    assert not _supervisor.empty(session + 1)


def test_worker_persist(request_worker, script, tmp_path, client):
    """Archive a verified copy but fetch only from the worker workspace."""
    api = request_worker
    key = ids(submit(api, script))
    api("drain")
    store = tmp_path / "archive"
    store.mkdir()
    result = api("persist", **key, to=store, only=["result.txt"])
    assert result["verified"] == ["result.txt"]
    assert result["locations"][0]["durable"]["store"] == str(store)
    saved = store / key["run_id"] / key["attempt"] / "result.txt"
    api("fetch", **key, from_store=store, error="invalid")
    assert api("fetch", **key, only=["result.txt"])["verified"] == [
        "result.txt"
    ]
    copy = client.root / "worker" / key["run_id"] / "copies" / key["attempt"]
    assert (copy / "result.txt").read_bytes() == saved.read_bytes()


def test_contradictory_exit(request_worker, client, script):
    """Conflicting terminal fields cannot authorize a duplicate execution."""
    api = request_worker
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    path = plans.folder(client.root / "worker", key) / "exit.json"
    proof = read(path)
    assert proof["exit_status"] == 0 and proof["receipt_sha256"]
    for changes in (
        {"failure": "execution"},
        {"failure": "timeout", "receipt_sha256": None},
        {
            "failure": "invalid",
            "exit_status": None,
            "receipt_sha256": None,
            "device": None,
        },
        {"failure": None, "exit_status": False},
    ):
        write(path, {**proof, **changes})
        assert api("reconcile", **key)["state"] == "unknown"
        row = api("resolve", **key, reason="inspect")
        assert row["state"] == "unknown" and row["resolution"] is None
        api(
            "retry",
            **key,
            submission_id="duplicate",
            trust_script=True,
            plan_sha256=row["plan_sha256"],
            error="conflict",
        )
    write(path, proof)
    assert api("reconcile", **key)["state"] == "succeeded"
    assert len(api("runs")["attempts"]) == 1


def test_late_cancel_failure(request_worker, client, script):
    """A request after exit cannot turn a verified failure into cancellation."""
    api = request_worker
    change(script, "raise SystemExit(9)")
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    path = plans.folder(client.root / "worker", key) / "exit.json"
    proof = read(path)
    assert proof["failure"] == "execution" and proof["exit_status"] == 9
    timestamp = api("cancel", **key)["cancel_requested"]
    row = api("reconcile", **key)
    assert row["state"] == "failed" and row["cancel_requested"] == timestamp
    assert row["exit_status"] == 9 and row["failure"] == "execution"
    retry = api(
        "retry",
        **key,
        submission_id="authorized",
        trust_script=True,
        plan_sha256=row["plan_sha256"],
    )
    assert retry["run_id"] == row["run_id"] and retry["state"] == "queued"


def test_failure_domains(request_worker, client, script):
    """Accept natural exit races only for a genuine timeout or cancellation."""
    api = request_worker
    change(script, "raise SystemExit(9)")
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    root = client.root / "worker"
    row = api("status", **key)
    path = plans.folder(root, key) / "exit.json"
    proof = read(path)
    for changes in (
        {"failure": "invented"},
        {"failure": "cancelled"},
        {"failure": "worker_io"},
        {"exit_status": 0},
        {"exit_status": -65},
        {"exit_status": 256},
        {"exit_status": None},
        {"exit_status": True},
        {"device": None},
        {"device": "cuda:0"},
        {"receipt_sha256": "a" * 64},
    ):
        write(path, {**proof, **changes})
        with pytest.raises(ComputeError):
            _dispatcher._proof(root, row)
    for reason in ("timeout", "cancelled"):
        write(path, {**proof, "failure": reason, "exit_status": 0})
        current = row if reason == "timeout" else api("cancel", **key)
        assert _dispatcher._proof(root, current)["failure"] == reason


@pytest.mark.parametrize(
    "fault", ["never_started", "cancelled", "zero_exit", "missing_exit"]
)
def test_no_grant_proof(request_worker, client, script, fault):
    """A device observation or workload exit requires a recorded grant."""
    api = request_worker
    key = ids(submit(api, script))
    root = client.root / "worker"
    profile = read(script.parent / "worker.json")
    # Force a real preparation failure before a child can be granted work.
    (root / "inputs" / read(script)["entry_point"]["sha256"]).unlink()
    with _queue.connect(root, profile) as db:
        claim = _queue.claim(db, profile)
        pid = _dispatcher.reconcile(db, root, profile, claim, start=True)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    path = plans.folder(root, key)
    proof = read(path / "exit.json")
    row = api("status", **key)
    assert row["pgid"] is None and proof["exit_status"] is None
    if fault in ("cancelled", "zero_exit"):
        api("cancel", **key)
        proof["failure"] = "cancelled"
    else:
        proof["failure"] = "never_started"
    if fault == "zero_exit":
        proof["exit_status"] = 0
    else:
        write(
            path / "device.json",
            {**_evidence.identifiers(row), "device": "cpu", "gpu": ""},
        )
    if fault == "missing_exit":
        (path / "exit.json").unlink()
    else:
        write(path / "exit.json", proof)
    assert api("reconcile", **key)["state"] == "unknown"
    result = api("resolve", **key, reason="inspect")
    assert result["state"] == "unknown" and result["resolution"] is None
    api(
        "retry",
        **key,
        plan_sha256=row["plan_sha256"],
        trust_script=True,
        submission_id="again",
        error="conflict",
    )
    assert len(api("queue")["attempts"]) == 1


def test_granted_verification_failure(request_worker, client, script):
    """A missing declared output after grant remains a real worker failure."""
    api = request_worker
    change(script, "pass")
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    path = plans.folder(client.root / "worker", key)
    assert (path / "device.json").is_file()
    row = api("reconcile", **key)
    assert row["pgid"] and row["failure"] == "invalid"
    assert row["state"] == "failed" and row["exit_status"] is None


def _check_unbound_intent(api, key, path):
    """Only the original supervisor commitment permits binding repair."""
    intent = path / "success.json"
    saved = read(intent)
    assert not any(
        (path / entry).exists()
        for entry in ("outputs.json", "receipt.json", "exit.json")
    )
    for change in (
        {"generation": saved["generation"] + 1},
        {"attempt": "unrelated"},
        {"device": "cuda:0"},
        {"exit_status": False},
        {"receipt_sha256": "0" * 64},
    ):
        write(intent, {**saved, **change})
        row = api("resolve", **key, reason="inspect")
        assert row["state"] == "unknown" and row["receipt_sha256"] is None
        assert row["resolution"] is None
    write(intent, saved)
    output = path / "work" / "result.txt"
    original = output.read_bytes()
    output.write_bytes(b"tampered")
    row = api("resolve", **key, reason="inspect")
    assert row["state"] == "unknown" and row["receipt_sha256"] is None
    api(
        "retry",
        **key,
        trust_script=True,
        submission_id="again",
        plan_sha256=row["plan_sha256"],
        error="conflict",
    )
    output.write_bytes(original)
    return saved["receipt_sha256"]


def _check_completed_work(api, root, key, row, mode):
    """Recover the original result once the competing writer releases."""
    if mode == "exhaust":
        assert row["state"] == "unknown" and row["receipt_sha256"] is None
        assert api("drain")["quarantined"] == 1
        sha = _check_unbound_intent(api, key, plans.folder(root, key))
        row = api("resolve", **key, reason="writer-released")
        assert row["state"] == "succeeded", row
        assert row["receipt_sha256"] == sha
        assert row["resolution"]["reason"] == "writer-released"
    assert row["state"] == "succeeded" and row["exit_status"] == 0
    assert bool(row["cancel_requested"]) == (mode == "cancel")
    assert api("fetch", **key)["verified"] == ["result.txt"]
    api(
        "retry",
        **key,
        trust_script=True,
        submission_id="duplicate",
        plan_sha256=row["plan_sha256"],
        error="conflict",
    )
    api("drain")
    assert api("logs", **key)["tail"].count("Scaled one value") == 1


@pytest.mark.slow
@pytest.mark.parametrize("phase", ["register", "group", "bind"])
@pytest.mark.parametrize("mode", ["brief", "exhaust", "cancel"])
def test_launch_contention(
    request_worker, client, script, monkeypatch, phase, mode
):
    """A real WAL writer delays a transition without losing completed work."""
    api = request_worker
    key = ids(submit(api, script))
    root = client.root / "worker"
    profile = read(script.parent / "worker.json")
    original = _supervisor.command

    def command(action, *args):
        cmd = original(action, *args)
        if action == "supervise":
            injection = f"""
from pathlib import Path
import time
root = Path(sys.argv[2])
def pause():
    (root / 'ready').touch()
    until = time.monotonic() + 10
    while not (root / 'proceed').exists():
        if time.monotonic() >= until:
            os._exit(42)
        time.sleep(0.005)
if '{phase}' == 'register':
    original = _supervisor._queue.transaction
    def register(*args, **kwargs):
        _supervisor._queue.transaction = original
        pause()
        return original(*args, **kwargs)
    _supervisor._queue.transaction = register
else:
    hook = "_release_child" if "{phase}" == "group" else "_bind_success"
    original = getattr(_supervisor, hook)
    def release(*args):
        pause()
        return original(*args)
    setattr(_supervisor, hook, release)
"""
            cmd[4] = cmd[4].replace(
                "_supervisor.supervise(", injection + "_supervisor.supervise("
            )
        return cmd

    monkeypatch.setattr(_supervisor, "command", command)
    children, launched = set(), set()
    with (
        _queue.connect(root, profile) as db,
        _dispatcher._lock(root / "dispatch.lock"),
    ):
        _dispatcher._step(db, root, profile, children, launched)
        (pid,) = children
        try:
            _until(lambda: (root / "ready").exists())
            if phase == "bind":
                assert (plans.folder(root, key) / "success.json").is_file()
            if mode == "cancel":
                api("cancel", **key)
            with _queue.transaction(db):
                start = time.monotonic()
                (root / "proceed").touch()
                if mode == "exhaust":
                    _until(
                        lambda: os.waitid(
                            os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG
                        )
                    )
                    assert time.monotonic() - start < 6
                else:
                    time.sleep(0.55)
        finally:
            (root / "proceed").touch()
            os.waitpid(pid, 0)
        _dispatcher._step(db, root, profile, children, launched)
    row = api("status", **key)
    logs = api("logs", **key)["tail"]
    if phase == "bind":
        _check_completed_work(api, root, key, row, mode)
    elif mode == "brief":
        assert row["state"] == "succeeded" and row["pgid"], (row, logs)
        assert logs.count("Scaled one value") == 1
    else:
        assert row["pgid"] is None and "Scaled one value" not in logs
        if mode == "cancel":
            assert row["state"] == "cancelled" and row["cancel_requested"]
        else:
            assert (
                row["state"] == "failed" and row["failure"] == "never_started"
            )
            if phase == "group":
                exit_record = read(plans.folder(root, key) / "exit.json")
                assert exit_record["failure"] == "never_started"
    assert len(api("runs")["attempts"]) == 1


@pytest.mark.parametrize("mode", ["drain", "restart", "cancel", "reboot"])
@pytest.mark.parametrize(
    "record",
    [
        "device.json",
        "outputs.json",
        "receipt.json",
        "exit.json",
        "success.json",
    ],
)
def test_unregistered_evidence(
    request_worker, script, client, monkeypatch, mode, record
):
    """An unregistered claim cannot retire or overwrite unexplained records."""
    api = request_worker
    key = ids(submit(api, script))
    root = client.root / "worker"
    path = plans.folder(root, key)
    evidence = path / record
    if mode == "drain":
        original = _supervisor.command

        def interrupt(action, *args):
            cmd = original(action, *args)
            assert action == "supervise"
            cmd[4] = (
                f"import os, pathlib; pathlib.Path({str(evidence)!r})"
                ".write_bytes(b'unexpected'); os._exit(7)"
            )
            return cmd

        monkeypatch.setattr(_supervisor, "command", interrupt)
    else:
        profile = read(script.parent / "worker.json")
        with _queue.connect(root, profile) as db:
            _queue.claim(db, profile)
        path.mkdir(parents=True)
        evidence.write_bytes(b"unexpected")
        if mode == "cancel":
            api("cancel", **key)
        if mode == "reboot":
            monkeypatch.setattr(_queue, "boot", lambda: "new-boot")
    assert api("drain")["quarantined"] == 1
    assert api("reconcile", **key)["state"] == "unknown"
    row = api("resolve", **key, reason="inspect")
    assert row["state"] == "unknown" and row["resolution"] is None
    assert row["pid"] is None and row["pgid"] is None
    assert evidence.read_bytes() == b"unexpected"
    api(
        "retry",
        **key,
        trust_script=True,
        submission_id="duplicate",
        plan_sha256=row["plan_sha256"],
        error="conflict",
    )
    assert len(api("queue")["attempts"]) == 1
    assert "Scaled" not in api("logs", **key)["tail"]


@pytest.mark.slow
def test_cancel_unknown_resolution(request_worker, script, client):
    """A cancellation request alone cannot establish how an orphan stopped."""
    api = request_worker
    change(script, 'import time; print("ready",flush=True); time.sleep(1.5)')
    key, pid = _start(api, script, client)
    try:
        _until(lambda: "ready" in api("logs", **key)["tail"])
        os.kill(pid, signal.SIGKILL)
    finally:
        os.waitpid(pid, 0)
    assert api("reconcile", **key)["state"] == "unknown"
    row = api("cancel", **key)
    assert row["cancel_requested"]
    retry = dict(
        **key,
        plan_sha256=row["plan_sha256"],
        trust_script=True,
        submission_id="after-audit",
    )
    api("retry", **retry, error="conflict")
    _until(lambda: _group_gone(row["pgid"]))
    result = api("resolve", **key, reason="observed-exit")
    assert (
        result["state"] == "failed" and result["failure"] == "operator_resolved"
    )
    assert result["cancel_requested"] == row["cancel_requested"]
    assert result["resolution"]["reason"] == "observed-exit"
    assert api("retry", **retry)["state"] == "queued"


@pytest.mark.parametrize(
    "fault",
    [
        "unbound",
        pytest.param("manifest_only", marks=pytest.mark.remote_integration),
        pytest.param("missing_manifest", marks=pytest.mark.remote_integration),
        pytest.param(
            "contradictory_intent", marks=pytest.mark.remote_integration
        ),
        pytest.param("damaged", marks=pytest.mark.remote_integration),
        pytest.param("unreadable", marks=pytest.mark.remote_integration),
        pytest.param("resealed", marks=pytest.mark.remote_integration),
    ],
)
def test_partial_publication(
    request_worker, client, script, monkeypatch, fault
):
    """No receipt or partial manifest can authorize a second simulation."""
    from particula.remote._records import fingerprint

    api = request_worker
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    root = client.root / "worker"
    path = plans.folder(root, key)
    (path / "exit.json").unlink()
    manifest = path / "outputs.json"
    receipt = path / "receipt.json"
    row = api("reconcile", **key)
    assert row["state"] == "unknown"
    run = {**plans.stored(root, row), "device": "cpu"}
    if fault in ("unbound", "manifest_only"):
        # Emulate a prior worker that never committed a successful exit.
        (path / "success.json").unlink()
        with _queue.connect(root, read(script.parent / "worker.json")) as db:
            db.execute("UPDATE jobs SET exit_status=NULL, receipt_sha256=NULL")
        if fault == "manifest_only":
            receipt.unlink()
        else:
            _evidence.verify(run, path)
    elif fault == "contradictory_intent":
        intent = path / "success.json"
        write(intent, {**read(intent), "attempt": "wrong"})
    elif fault == "missing_manifest":
        manifest.unlink()
    elif fault == "damaged":
        receipt.write_bytes(b"{")
    elif fault == "unreadable":
        original = Path.open

        def deny(self, *args, **kwargs):
            if self == receipt:
                raise PermissionError
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", deny)
    elif fault == "resealed":
        # The changed data have an internally consistent manifest and
        # receipt but no longer match the supervisor's original commitment.
        (path / "work" / "result.txt").write_text("changed")
        write(manifest, _evidence.manifest(run, path / "work"))
        write(receipt, _evidence.receipt(run, path))
        _evidence.verify(run, path)
        assert fingerprint(receipt)["sha256"] != row["receipt_sha256"]
    result = api("resolve", **key, reason="inspect")
    assert result["state"] == "unknown" and result["resolution"] is None
    assert api("reconcile", **key)["state"] == "unknown"
    api("outputs", **key, error="unavailable")
    api(
        "retry",
        **key,
        submission_id="again",
        trust_script=True,
        plan_sha256=row["plan_sha256"],
        error="conflict",
    )
    assert len(api("queue")["attempts"]) == 1
    assert api("logs", **key)["tail"].count("Scaled") == 1


@pytest.mark.remote_integration
@pytest.mark.parametrize("missing_exit", [False, True])
@pytest.mark.parametrize(
    "target", ["result.txt", "work", "attempt", "attempts"]
)
def test_recovery_sync_fault(
    request_worker, client, script, monkeypatch, target, missing_exit
):
    """No successful outcome can be retired until its files are durable."""
    api = request_worker
    key, pid = _start(api, script, client)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    path = plans.folder(client.root / "worker", key)
    if missing_exit:
        (path / "exit.json").unlink()
    blocked = {
        "result.txt": path / "work" / "result.txt",
        "work": path / "work",
        "attempt": path,
        "attempts": path.parent,
    }[target]
    original = os.fsync

    def full(fd):
        if Path(os.readlink(f"/proc/self/fd/{fd}")) == blocked:
            raise OSError(28, "full")
        original(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", full)
        assert api("reconcile", **key)["state"] == "unknown"
        row = api("resolve", **key, reason="inspect")
        assert row["state"] == "unknown" and row["resolution"] is None
        assert row["receipt_sha256"] and row["exit_status"] == 0
        api(
            "retry",
            **key,
            submission_id="again",
            trust_script=True,
            plan_sha256=row["plan_sha256"],
            error="conflict",
        )
        assert api("drain")["quarantined"] == 1
    assert api("resolve", **key, reason="restored")["state"] == "succeeded"
    assert api("outputs", **key)["receipt"]["exit_status"] == 0
    assert api("queue")["attempts"] == []
    assert len(api("runs")["attempts"]) == 1
