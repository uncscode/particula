"""Installed admission checks that require positive setup on the CPU queue."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from particula.remote import _queue
from particula.remote._admission import scheduler, service, storage
from particula.remote._admission.service import Scope
from particula.remote.tests import admission_test as raw
from particula.remote.tests import shared_local_test as local
from particula.remote.tests.admission_test import (
    approval,
    bound,
    call,
    declaration,
    encode,
    stage,
)

pytestmark = local.pytestmark
command = local.command
bundle = local.bundle


def _reservations(command, count):
    with storage.connect(command.database) as db:
        jobs = {r[0] for r in db.execute("SELECT attempt FROM jobs")}
        channels = {r[0] for r in db.execute("SELECT attempt FROM channels")}
        runs = {r[0] for r in db.execute("SELECT attempt FROM runs")}
    assert len(jobs) == count
    assert jobs == channels == runs
    return jobs


@pytest.mark.parametrize(
    ("exercise", "expected"),
    [
        (raw.test_history_memory, 1),
        (raw.test_aggregate_and_valid_water_sweep, 2),
        (raw.test_run_quota_is_atomic, 15),
        (raw.test_retained_plan_blocks_begin, 1),
    ],
    ids=["history", "aggregate", "atomic-quota", "retained"],
)
def test_mixed_admissions(
    command, bundle, tmp_path, monkeypatch, exercise, expected
):
    """Repeat P09 boundaries and count even rolled-back enqueue calls."""
    queued = []
    enqueue = _queue.enqueue

    def counted(db, plan, key, run_id, attempt):
        queued.append(attempt)
        enqueue(db, plan, key, run_id, attempt)

    monkeypatch.setattr(_queue, "enqueue", counted)
    if exercise in (
        raw.test_history_memory,
        raw.test_aggregate_and_valid_water_sweep,
    ):
        exercise(command, bundle, tmp_path)
    else:
        exercise(command, bundle)
    assert len(queued) == expected
    assert set(queued) == _reservations(command, expected)


def test_busy_and_simultaneous_replay(command, bundle, monkeypatch):
    """A busy submit and two concurrent retries reserve each case once."""
    job, data = bundle
    matrix = raw.brownian()
    matrix["rows"].append({**matrix["rows"][0], "steps": 50})
    data["recipe"] = encode(matrix)
    job.update(kind="sweep", recipe=declaration(data["recipe"], "sweep"))
    request = stage(command, bundle)
    enqueue = _queue.enqueue
    queued = []

    def count(db, plan, key, run_id, attempt):
        queued.append(attempt)
        enqueue(db, plan, key, run_id, attempt)

    monkeypatch.setattr(_queue, "enqueue", count)
    with closing(sqlite3.connect(command.database)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        call(command, "submit", error="busy", **request)
    assert not queued
    _reservations(command, 0)
    call(command, "lookup", error="not_found", submission_id="first")
    prepare = service._preflight
    barrier = Barrier(2)

    def overlap(*args):
        checked = prepare(*args)
        barrier.wait(timeout=30)
        return checked

    with (
        monkeypatch.context() as patch,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        patch.setattr(service, "_preflight", overlap)
        left, right = pool.map(
            lambda _: call(command, "submit", **request), range(2)
        )
    assert left == right == call(command, "lookup", submission_id="first")
    assert len(queued) == len({r["case"]["case_id"] for r in left["runs"]}) == 2
    assert set(queued) == _reservations(command, 2)


def test_foreign_replay(command, bundle):
    """An exact replay still needs grants, and cannot replace retained IDs."""
    request = stage(command, bundle)
    other = approval(command, bundle[0], "two")
    foreign = bound(other, request["bindings"])
    call(command, "submit", "two", "denied", **foreign)
    _reservations(command, 0)
    command.principals["two"] = Scope(
        "bob",
        grants=frozenset(("bind", v) for v in request["bindings"].values()),
    )
    own = raw.send(command, other, "recipe", bundle[1]["recipe"], "two")
    saved = call(command, "submit", "two", **foreign)
    changed = bound(other, {**request["bindings"], "recipe": own})
    call(command, "submit", "two", "conflict", **changed)
    call(command, "begin", "two", "conflict", **other, role="recipe")
    command.principals["two"] = Scope("bob")
    call(command, "submit", "two", "denied", **foreign)
    assert call(command, "lookup", "two", submission_id="first") == saved
    _reservations(command, 1)


def test_parent_rejections_and_revocation(command, bundle, monkeypatch):
    """Check parent references, scientific bounds and a revoked launch grant."""
    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    assert scheduler.drain(command)["processed"] == 1
    ref = local._ref(run)
    history = call(command, "outputs", **ref)["files"][0]
    parent = {**ref, "sha256": history["sha256"]}
    recipe = {
        "schema_version": "1",
        "kind": "analysis",
        "version": "1",
        "operation": "size.histogram",
        "time_row": 10,
        "radius_edges": [0, 1e-6],
        "radius_units": "m",
        "parent_sha256": history["sha256"],
    }
    child = {
        **bundle[0],
        "kind": "analysis",
        "submission_id": "child",
        "inputs": {},
        "parent": parent,
        "outputs": ["histogram.json"],
        "recipe": declaration(encode(recipe), "analysis"),
    }

    def forbidden(*args):
        pytest.fail("Rejected analysis reached the scheduler")

    with monkeypatch.context() as patch:
        patch.setattr(_queue, "enqueue", forbidden)
        for key, value, error in (
            ("attempt", "0" * 32, "denied"),
            ("sha256", "0" * 64, "input_changed"),
        ):
            wrong = {**child, "parent": {**parent, key: value}}
            call(command, "validate", job=wrong, error=error)
        for change in ({"parent_sha256": "0" * 64}, {"time_row": 11}):
            data = encode({**recipe, **change})
            bad = {**child, "recipe": declaration(data, "analysis")}
            request = stage(command, (bad, {"recipe": data}))
            call(command, "analyze", error="invalid", **request)
        command.principals["two"] = Scope(
            "bob", grants=frozenset({("parent", run["run_id"])})
        )
        child["resources"]["memory_mib"] = 336
        request = stage(command, (child, {"recipe": encode(recipe)}), "two")
        call(command, "analyze", "two", "quota", **request)
        assert _reservations(command, 1) == {run["attempt"]}
    child["resources"]["memory_mib"] = 337
    request = stage(command, (child, {"recipe": encode(recipe)}), "two")
    (analysis,) = call(command, "analyze", "two", **request)["runs"]
    command.principals["two"] = Scope("bob")
    assert scheduler.drain(command)["processed"] == 1
    status = call(command, "status", "two", **local._ref(analysis))
    assert status["failure"] == "denied" and status["device"] is None
    _reservations(command, 2)
