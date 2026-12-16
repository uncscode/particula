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
        "case": {"scientific_sha256": "e" * 64},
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
