"""Real Linux processes, fresh clients and durable worker recovery."""

import os
import signal
import sys
import time

import pytest

from particula.remote import ComputeClient, _dispatcher, _queue, _supervisor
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
    assert api("reconcile", **key)["state"] == "unknown"
    api("resolve", **key, reason="operator", error="busy")
    _until(lambda: _supervisor.empty(pid))
    row = api("resolve", **key, reason="observed-exit")
    assert (
        row["state"] == "failed"
        and row["resolution"]["reason"] == "observed-exit"
    )


@pytest.mark.parametrize("when", ["before", "after", "complete", "full"])
def test_publication_crash(request_worker, client, script, monkeypatch, when):
    """Interrupt a real supervisor around publication. A receipt alone cannot qualify."""
    api = request_worker
    original = _supervisor.command

    def command(action, *args):
        result = original(action, *args)
        if action == "supervise":
            inject = f"""
_write=_supervisor.write
def interrupt(path,data):
    if path.name=="receipt.json" and "{when}"=="before": os._exit(7)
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
        1 if when == "full" else 7
    )
    row = api("reconcile", **key)
    assert row["state"] == ("succeeded" if when == "complete" else "unknown")
    assert api("logs", **key)["tail"].count("Scaled") == 1
    api("drain")
    assert api("logs", **key)["tail"].count("Scaled") == 1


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
