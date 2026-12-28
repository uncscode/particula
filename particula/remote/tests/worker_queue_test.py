"""Admission and resource accounting on a private Linux store."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from particula.remote import _queue, _worker_plan
from particula.remote._records import VERSION, ComputeError, read, write

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux worker")
GPU = "GPU-abcdef01-0123-4567-89ab-0123456789ab"


@pytest.fixture
def worker(client, tmp_path):
    """Bind a two-slot queue with one synthetic GPU reservation."""
    root = client.root / "worker"
    path = tmp_path / "profile.json"
    write(
        path,
        {
            "identity": _queue.endpoint(root),
            "cpus": 2,
            "memory_mib": 2048,
            "walltime_s": 90,
            "gpus": [GPU],
        },
    )
    return root, _queue.policy(root, path)


def test_idempotency(worker, script):
    """Concurrent clients get one durable attempt, including after lost responses."""
    root, profile = worker
    plan = _worker_plan.resolve(
        read(script), script.parent / "files", root, profile
    )

    def submit():
        with _queue.connect(root, profile, create=True) as db:
            _worker_plan.stage(root, script.parent / "files", plan)
            return _queue.admit(db, plan)["attempt"]

    def submit_until_admitted(_):
        # A slow disk can outlast the bounded lock wait. Clients may repeat a
        # busy submission because admission looks up the key before inserting.
        until = time.monotonic() + 30
        while True:
            try:
                return submit()
            except ComputeError as error:
                if error.code != "busy" or time.monotonic() >= until:
                    raise

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(submit_until_admitted, range(12)))
    assert len(set(ids)) == 1
    with _queue.connect(root, profile) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert _queue.lookup(db, "private-001")["attempt"] == ids[0]
        with pytest.raises(ComputeError, match="already bound"):
            _queue.admit(db, {**plan, "request_sha256": "changed"})
        with _queue.transaction(db), pytest.raises(ComputeError) as caught:
            submit()
        assert caught.value.code == "busy"
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1


def test_eligible(worker, script):
    """Respect UUID exclusivity even with stale, quarantined reservations."""
    root, profile = worker
    job = read(script)
    with _queue.connect(root, profile, create=True) as db:
        for i, backend in enumerate(("cuda", "cuda", "python", "python")):
            job["submission_id"] = f"test-{i}"
            job["resources"]["backend"] = backend
            plan = _worker_plan.resolve(
                job, script.parent / "files", root, profile
            )
            _queue.admit(db, plan)
        first = _queue.claim(db, profile)
        assert first["gpu"] == GPU and first["supervisor"] and first["boot"]
        assert not db.in_transaction
        db.execute("UPDATE jobs SET state='unknown',heartbeat=1 WHERE seq=1")
        assert _queue.claim(db, profile)["submission_id"] == "test-2"
        assert _queue.claim(db, profile) is None
        _queue.cancel(db, first)
        assert _queue.claim(db, profile) is None
        assert (
            _queue.cancel(db, _queue.lookup(db, "test-1"))["state"]
            == "cancelled"
        )


def test_reject(worker, script, monkeypatch):
    """Reject other accounts, oversize requests and nonlocal WAL stores."""
    root, profile = worker
    path = script.parent / "profile.json"
    profile["identity"]["owner"] = "other"
    path.write_text(json.dumps(profile))
    with pytest.raises(ComputeError, match="identity"):
        _queue.policy(root, path)
    profile["identity"] = _queue.endpoint(root)
    job = read(script)
    job["resources"]["memory_mib"] = 2049
    with pytest.raises(ComputeError, match="capacity"):
        _worker_plan.resolve(job, script.parent / "files", root, profile)
    monkeypatch.setattr(_queue, "_filesystem", lambda path: "nfs4")
    with (
        pytest.raises(ComputeError, match="local persistent"),
        _queue.connect(root, profile, create=True),
    ):
        pytest.fail()
    assert not root.exists()


def test_transient_dispatch_contention(worker, monkeypatch):
    """A finite drain recovers from temporary WAL writer contention."""
    import sqlite3

    from particula.remote import _dispatcher

    root, profile = worker
    original = _queue.claim
    calls = []

    def collide(db, profile):
        calls.append(None)
        if len(calls) == 1:
            error = sqlite3.OperationalError()
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        return original(db, profile)

    monkeypatch.setattr(_queue, "claim", collide)
    with _queue.connect(root, profile, create=True) as db:
        assert _dispatcher.dispatch(db, root, profile) == {
            "queued": 0,
            "quarantined": 0,
        }
    assert len(calls) == 2


@pytest.mark.parametrize("same", [True, False])
def test_concurrent_immutable_record(tmp_path, monkeypatch, same):
    """A competing publisher wins between the presence check and link."""
    path = tmp_path / "plans" / "record.json"
    winner = {"schema_version": VERSION, "revision": 1}
    link = _worker_plan.os.link

    def publish_first(pending, destination):
        assert destination == path
        write(path, winner)
        link(pending, destination)

    monkeypatch.setattr(_worker_plan.os, "link", publish_first)
    if same:
        _worker_plan.immutable(path, winner.copy())
    else:
        with pytest.raises(ComputeError, match="Changed immutable record"):
            _worker_plan.immutable(path, {**winner, "revision": 2})
    assert read(path) == winner
    assert list(path.parent.iterdir()) == [path]


def test_durable_reuse(worker, script, monkeypatch):
    """The second client must flush every visible link before committing."""
    root, profile = worker
    files = script.parent / "files"
    plan = _worker_plan.resolve(read(script), files, root, profile)
    with _queue.connect(root, profile, create=True) as db:
        synced = []
        sync = _worker_plan._sync

        def record(path):
            assert not db.in_transaction
            sync(path)
            synced.append(path)

        # Model a publisher stopped after linking each fsynced file and
        # before flushing its directories. All names are already visible.
        monkeypatch.setattr(_worker_plan, "_sync", lambda path: None)
        _worker_plan.stage(root, files, plan)
        monkeypatch.setattr(_worker_plan, "_sync", record)
        _worker_plan.stage(root, files, plan)
        assert synced[-1] == root
        assert {
            root / "inputs",
            root / "plans",
            root / "plans" / plan["plan_sha256"],
        } <= set(synced)
        assert _queue.admit(db, plan)["state"] == "queued"


def test_competing_retry(worker, script):
    """Another writer can win during hashing without admitting two retries."""
    root, profile = worker
    files = script.parent / "files"
    plan = _worker_plan.resolve(read(script), files, root, profile)
    with _queue.connect(root, profile, create=True) as db:
        _worker_plan.stage(root, files, plan)
        previous = _queue.admit(db, plan)
        db.execute("UPDATE jobs SET state='failed'")

        def verify():
            assert not db.in_transaction
            _worker_plan.verify_retry(db, root, plan)
            with _queue.connect(root, profile) as other:
                _queue.admit(
                    other,
                    plan,
                    key="first",
                    previous=previous,
                    verify_retry=lambda: _worker_plan.verify_retry(
                        other, root, plan
                    ),
                )

        with pytest.raises(ComputeError, match="last failed"):
            _queue.admit(
                db, plan, key="second", previous=previous, verify_retry=verify
            )
        assert _queue.lookup(db, "first")["predecessor"] == previous["attempt"]
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 2


def test_launch_locked(worker, monkeypatch):
    """Retry a locked BEGIN, but never replay the transaction body."""
    import sqlite3

    from particula.remote import _supervisor

    root, profile = worker
    original = _queue.transaction
    attempts = []

    def collide(db):
        attempts.append(None)
        if len(attempts) == 1:
            error = sqlite3.OperationalError()
            error.sqlite_errorcode = sqlite3.SQLITE_LOCKED
            raise error
        return original(db)

    monkeypatch.setattr(_queue, "transaction", collide)
    with _queue.connect(root, profile, create=True) as db:
        with pytest.raises(sqlite3.OperationalError, match="after begin"):
            with _supervisor._launch_write(db) as acquired:
                assert acquired and db.in_transaction
                error = sqlite3.OperationalError("after begin")
                error.sqlite_errorcode = sqlite3.SQLITE_BUSY
                raise error
        assert len(attempts) == 2 and not db.in_transaction
