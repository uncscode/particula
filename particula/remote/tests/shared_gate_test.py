"""Ordinary CI refusals are independent of the installed qualification run."""

import errno
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from particula.remote._admission import isolation, scheduler
from particula.remote._records import ComputeError

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux only")


def test_missing_isolation(client, monkeypatch):
    """A failed gate cannot reach a scheduler or affect shared-test."""

    def unavailable():
        raise ComputeError("unsupported", "Isolation unavailable")

    def forbidden(*args):
        pytest.fail("Unexpected admission or dispatch")

    monkeypatch.setattr(isolation, "qualify", unavailable)
    monkeypatch.setattr(scheduler, "reserve", forbidden)
    monkeypatch.setattr(scheduler._queue, "claim", forbidden)
    for op in ("capabilities", "drain"):
        assert not client.request(op, target="shared-local")["ok"]
    assert not client.request("drain", target="shared-test")["ok"]
    assert not client.request("capabilities", target="shared-test")["result"][
        "execution"
    ]
    assert not client.request("serve", target="shared-local")["ok"]
    assert not (client.root / "worker").exists()


def test_unreadable_scope(monkeypatch, tmp_path):
    """Never interpret a failed cgroup read or a missing hierarchy as exit."""
    scope = tmp_path / "parent" / "test.scope"
    monkeypatch.setattr(isolation, "_group", lambda token: scope)
    token = uuid4().hex
    assert not isolation.vacant(token)
    scope.mkdir(parents=True)
    assert not isolation.vacant(token)
    events = scope / "cgroup.events"
    events.write_text("populated 1\n")
    assert not isolation.vacant(token)
    events.write_text("populated 0\n")
    assert isolation.vacant(token)
    events.unlink()
    scope.rmdir()
    assert isolation.vacant(token)


def test_scope_removal_race(monkeypatch, tmp_path):
    """Retry a disappearing events file and require positive exit evidence."""
    scope = tmp_path / "test.scope"
    scope.mkdir()
    token = uuid4().hex
    monkeypatch.setattr(isolation, "_group", lambda token: scope)
    events = scope / "cgroup.events"
    read = Path.read_text

    def interrupted(path, *args, **kwargs):
        if path == events:
            raise OSError(errno.ENODEV, "Scope disappearing")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", interrupted)
    assert not isolation.vacant(token)
    monkeypatch.setattr(isolation.time, "sleep", lambda _: scope.rmdir())
    assert isolation.vacant(token)


def test_dispatch_requires_release():
    """A bare execution request can never authorize the installed runner."""
    with pytest.raises(ComputeError, match="Missing launch authorization"):
        isolation.invoke(uuid4().hex, "execute", {}, 512, 10)


def test_private_queue_is_separate(tmp_path, monkeypatch):
    """Never add shared service tables to a private worker database."""
    import sqlite3
    from contextlib import closing

    path = tmp_path / "queue.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(scheduler._queue._SCHEMA)
    before = path.read_bytes()
    monkeypatch.setattr(scheduler._queue, "_filesystem", lambda _: "ext4")
    with pytest.raises(ComputeError, match="Private worker store"):
        scheduler.initialize(path, "lab")
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "field",
    ["attempt", "device", "checks", "manifest_sha256", "request_sha256"],
)
def test_receipt_mismatch(field):
    """Reject incomplete checks or a reply for a different reservation."""
    from particula.remote._admission import products
    from particula.remote.tests.admission_test import encode

    run = {
        "outputs": ["summary.json"],
        "run_id": "a" * 32,
        "attempt": "b" * 32,
        "request_sha256": "c" * 64,
        "plan_sha256": "d" * 64,
        "owner": "alice",
        "endpoint": "lab",
        "case": {
            "scientific_sha256": "e" * 64,
            "operation": "coagulation.brownian",
        },
        "versions": {},
    }
    proof = products.receipt(
        run, products.manifest(run, {"summary.json": b"{}"})
    )
    proof[field] = {} if field == "checks" else "changed"
    with pytest.raises(ComputeError, match="Invalid runner evidence"):
        products.decode(
            run,
            encode({"receipt": proof, "products": {"summary.json": "e30="}}),
        )


def test_atomic_initialization(tmp_path, monkeypatch):
    """Interrupted DDL leaves an empty, reusable database for first clients."""
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from threading import Barrier

    from particula.remote._admission.service import RestrictedCommand

    path = tmp_path / "service.sqlite"
    monkeypatch.setattr(scheduler._queue, "_filesystem", lambda _: "ext4")
    create = scheduler._create

    def interrupt(db, schema):
        create(db, schema)
        if schema == scheduler._queue._SCHEMA:
            raise RuntimeError("Interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(scheduler, "_create", interrupt)
        with pytest.raises(RuntimeError, match="Interrupted"):
            scheduler.initialize(path, "lab")
    with closing(sqlite3.connect(path)) as db:
        assert not db.execute("SELECT name FROM sqlite_master").fetchall()

    barrier = Barrier(4)

    def first_client(_):
        barrier.wait(timeout=5)
        return RestrictedCommand(path, "lab", {}, isolated=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(list(pool.map(first_client, range(4)))) == 4
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT name FROM endpoint").fetchall() == [("lab",)]
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='mirror'"
        ).fetchone()
    with pytest.raises(ComputeError, match="separate queue"):
        scheduler.initialize(path, "other")


def test_rehearsal_store_is_separate(tmp_path, monkeypatch):
    """Even an empty initialized shared-test store stays a rehearsal."""
    path = tmp_path / "service.sqlite"
    monkeypatch.setattr(scheduler._queue, "_filesystem", lambda _: "ext4")
    with scheduler.storage.connect(path):
        pass
    before = path.read_bytes()
    with pytest.raises(ComputeError, match="separate queue"):
        scheduler.initialize(path, "lab")
    assert path.read_bytes() == before


def test_bounded_product_frames(tmp_path, monkeypatch):
    """Count actual reads of a synthetic 16 MiB product through local streams."""
    import os
    import sqlite3
    from contextlib import closing

    from particula.remote._admission import products, storage
    from particula.remote._admission.service import RestrictedCommand, Scope
    from particula.remote.tests.admission_test import call
    from particula.remote.tests.shared_local_test import _download, _ref

    monkeypatch.setattr(scheduler._queue, "_filesystem", lambda _: "ext4")
    path = tmp_path / "service.sqlite"
    command = RestrictedCommand(
        path, "lab", {"one": Scope("alice")}, isolated=True
    )
    history = bytes(range(256)) * 65536
    files = {"history.analysis": history, "summary.json": b"{}"}
    approved = {
        "job": {
            "submission_id": "first",
            "outputs": list(files),
            "resources": {
                "cpus": 1,
                "memory_mib": 512,
                "walltime_s": 60,
                "backend": "numpy",
            },
        },
        "owner": "alice",
        "endpoint": "lab",
        "plan_sha256": "a" * 64,
        "versions": {},
    }
    case = {
        "operation": "coagulation.brownian",
        "scientific_sha256": "b" * 64,
        "case_id": "c" * 64,
    }
    with storage.connect(path) as db:
        with db:
            scheduler.reserve(db, approved, "d" * 64, {}, [case], "one")
        row = scheduler._queue.claim(db, scheduler._POOL)
        run = storage.lookup(db, "alice", "first")["runs"][0]
        proof = products.receipt(run, products.manifest(run, files))
        prepared = products.persist(tmp_path, run, files, proof)
        ref = _ref(run)
        call(command, "outputs", error="unavailable", **ref)
        scheduler._finish(db, row, (run, tmp_path, prepared, proof), None)
        assert (
            db.execute("PRAGMA page_count").fetchone()[0]
            * db.execute("PRAGMA page_size").fetchone()[0]
            < 1024**2
        )

    reads = []
    pread = os.pread

    def count(fd, size, offset):
        if not reads:
            # An independent writer can proceed while the frame is read.
            with closing(sqlite3.connect(path, timeout=0)) as writer, writer:
                writer.execute("BEGIN IMMEDIATE")
        reads.append((size, offset))
        return pread(fd, size, offset)

    monkeypatch.setattr(os, "pread", count)
    large, small = call(command, "outputs", **ref)["files"]
    assert _download(command, ref, small, "one") == b"{}"
    assert reads == [(2, 0)]
    reads.clear()
    assert _download(command, ref, large, "one") == history
    assert reads == [(16384, n * 16384) for n in range(1024)]
    with storage.connect(path) as db, db:
        db.execute("UPDATE frames SET hash='changed' WHERE start=0")
    call(
        command,
        "fetch",
        error="input_changed",
        **ref,
        artifact_id=large["artifact_id"],
        sha256=large["sha256"],
        offset=1,
    )
    product = tmp_path / run["attempt"] / large["name"]
    product.chmod(0o600)
    with product.open("r+b") as stream:
        stream.write(b"!")
    product.chmod(0o400)
    call(command, "outputs", error="input_changed", **ref)
    product.unlink()
    call(command, "outputs", error="input_changed", **ref)


def test_inert_launcher(monkeypatch):
    """A failed spawn cannot create a scope or require a vacancy check."""

    def fail(*args, **kwargs):
        raise FileNotFoundError("No launcher")

    def forbidden(token):
        pytest.fail("No child ever existed")

    monkeypatch.setattr(isolation, "vacant", forbidden)
    monkeypatch.setattr(isolation.subprocess, "Popen", fail)
    with pytest.raises(ComputeError) as caught:
        isolation.invoke(uuid4().hex, "probe", {}, 512, 10)
    assert caught.value.code == "unavailable"


@pytest.mark.parametrize(
    ("ready", "code", "expected"),
    [
        (False, 23, "unavailable"),
        (True, 23, "runner_exit"),
        (True, -9, "runner_exit"),
    ],
)
def test_launcher_exit(ready, code, expected):
    """Distinguish a failure before readiness from a released nonzero exit."""
    import io
    import os
    import time
    from types import SimpleNamespace

    read, write = os.pipe()
    with os.fdopen(write, "wb") as source:
        if ready:
            source.write(b"R")
    with os.fdopen(read, "rb") as output:
        child = SimpleNamespace(
            stdin=io.BytesIO(),
            stdout=output,
            wait=lambda timeout: code,
            poll=lambda: code if not ready or child.stdin.getvalue() else None,
        )
        with pytest.raises(isolation.RunnerError) as caught:
            isolation._collect(child, time.monotonic() + 5, lambda: False, None)
        assert child.stdin.getvalue() == (b"G" if ready else b"")
    assert caught.value.code == expected
    assert caught.value.exit_status == code


def test_launcher_deadline():
    """An observed deadline is distinct from an unexplained process exit."""
    import os
    import time
    from types import SimpleNamespace

    read, write = os.pipe()
    with os.fdopen(write, "wb"), os.fdopen(read, "rb") as output:
        child = SimpleNamespace(stdout=output, poll=lambda: None)
        with pytest.raises(ComputeError) as caught:
            isolation._collect(child, time.monotonic() - 1, lambda: False, None)
    assert caught.value.code == "timeout"


def test_busy_public_and_wire(client, monkeypatch):
    """An established WAL opens read-only under contention and retries safely."""
    import sqlite3
    import time
    from contextlib import closing

    from particula.remote import ComputeClient
    from particula.remote._admission import storage
    from particula.remote._admission.service import RestrictedCommand, Scope
    from particula.remote.tests.admission_test import call

    monkeypatch.setattr(scheduler._queue, "_filesystem", lambda _: "ext4")
    opts = {"target": "shared-local"}
    first = client.request("operations", **opts)
    assert first["ok"]
    path = client.root / "shared-local/service.sqlite"
    with closing(sqlite3.connect(path)) as db:
        endpoint = db.execute("SELECT name FROM endpoint").fetchone()[0]
        db.execute("BEGIN IMMEDIATE")
        command = RestrictedCommand(
            path, endpoint, {"one": Scope("alice")}, isolated=True
        )
        with monkeypatch.context() as patch:
            opened = []
            connect = storage.connect

            def count(*args, **kwargs):
                opened.append(True)
                return connect(*args, **kwargs)

            patch.setattr(storage, "connect", count)
            start = time.monotonic()
            call(command, "operations", error="busy")
            result = ComputeClient(client.root).request("operations", **opts)
            assert result["error"]["code"] == "busy"
            assert time.monotonic() - start < 2
            assert len(opened) == 2  # No second lock wait for refusal audit.
        db.rollback()
    assert ComputeClient(client.root).request("operations", **opts) == first
    assert call(command, "operations") == first["result"]

    def io_error(*args):
        raise sqlite3.OperationalError("unrelated I/O error")

    monkeypatch.setattr(scheduler, "initialize", io_error)
    assert client.request("operations", **opts)["error"]["code"] == "local_io"


@pytest.mark.parametrize("code", [5, 6, 517, 262])
def test_extended_contention_codes(code):
    """Recognize busy and locked even with extended result codes."""
    import sqlite3

    error = sqlite3.OperationalError("busy")
    error.sqlite_errorcode = code
    assert scheduler.storage.busy(error)


@pytest.mark.parametrize(
    ("event", "cancelled", "expected", "calls"),
    [
        ("expired_at_read", False, "timeout", 0),
        ("expired_in_release", False, "timeout", 1),
        ("exited_before", False, "unavailable", 0),
        ("exited_before", True, "unavailable", 0),
        ("exited_in_release", False, "unavailable", 1),
        ("exited_in_release", True, "unavailable", 1),
        ("live", True, "cancelled", 0),
        ("cancel_in_release", False, "cancelled", 1),
    ],
)
def test_readiness_race(monkeypatch, event, cancelled, expected, calls):
    """Use a buffered readiness byte and a controlled clock around release."""
    import io
    import os
    from types import SimpleNamespace

    now = 9.8
    status = 23 if event == "exited_before" else None
    releases = []

    def read(fd, size):
        nonlocal now
        block = os.read(fd, size)
        if event == "expired_at_read":
            now = 10.0
        return block

    def release():
        nonlocal now, status
        releases.append(now)
        if event == "expired_in_release":
            now = 10.1
        if event == "exited_in_release":
            status = 23
        if cancelled or event == "cancel_in_release":
            raise ComputeError("cancelled", "Cancellation requested")

    monkeypatch.setattr(
        isolation, "time", SimpleNamespace(monotonic=lambda: now)
    )
    monkeypatch.setattr(isolation, "os", SimpleNamespace(read=read))
    reader, writer = os.pipe()
    with os.fdopen(writer, "wb") as source:
        source.write(b"R")
    with os.fdopen(reader, "rb") as output:
        child = SimpleNamespace(
            stdout=output,
            stdin=io.BytesIO(),
            poll=lambda: status,
            wait=lambda timeout: status,
        )
        with pytest.raises(ComputeError) as caught:
            isolation._collect(
                child,
                10,
                lambda: cancelled and event != "exited_in_release",
                release,
            )
    assert releases == [9.8] * calls
    assert child.stdin.getvalue() == b""
    assert caught.value.code == expected
    if expected == "unavailable":
        assert caught.value.exit_status == 23


@pytest.mark.parametrize("status", [0, -15])
def test_after_grant_drains_exited_runner(monkeypatch, status):
    """Preserve a released child's reply or exit at a late stop and deadline."""
    import io
    import os
    from types import SimpleNamespace

    now = 9.8
    committed = False
    monkeypatch.setattr(
        isolation, "time", SimpleNamespace(monotonic=lambda: now)
    )

    def release():
        nonlocal committed
        committed = True

    reader, writer = os.pipe()
    with (
        os.fdopen(reader, "rb") as output,
        os.fdopen(writer, "wb", buffering=0) as source,
    ):
        source.write(b"R")
        child = SimpleNamespace(
            stdin=io.BytesIO(),
            stdout=output,
            poll=lambda: status if source.closed else None,
            wait=lambda timeout: status,
        )

        def cancel():
            nonlocal now
            if not committed:
                return False
            assert child.stdin.getvalue() == b"G"
            if not source.closed:
                if status == 0:
                    source.write(b"verified reply")
                source.close()
                now = 10.1
            return True

        if status == 0:
            assert (
                isolation._collect(child, 10, cancel, release)
                == b"verified reply"
            )
        else:
            with pytest.raises(isolation.RunnerError) as caught:
                isolation._collect(child, 10, cancel, release)
            assert caught.value.code == "runner_exit"
            assert caught.value.exit_status == status
