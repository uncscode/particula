"""Single-slot C5 ledger with a foreground, recipe-only local dispatcher."""

import json
import os
import sqlite3
import time
from contextlib import closing

from particula.execution.archive import _json_bytes
from particula.remote import _dispatcher, _queue
from particula.remote._admission import isolation, products, storage
from particula.remote._admission.contract import LIMITS, plan, sha
from particula.remote._admission.parser import estimate
from particula.remote._records import (
    ComputeError,
    digest,
    directory,
    regular,
    require,
)

_POOL = {"cpus": 1, "memory_mib": LIMITS["memory_mib"], "gpus": []}


def initialize(path, endpoint):
    """Keep the FIFO and protocol records in one private WAL ledger."""
    info = directory(path.parent).stat()
    require(
        info.st_uid == os.geteuid() and not info.st_mode & 0o077,
        "Private directory required",
        "identity",
    )
    require(
        _queue._filesystem(path.parent)
        in {"ext4", "ext3", "xfs", "btrfs", "f2fs", "zfs"},
        "Local persistent disk required",
        "unsupported",
    )
    if path.exists() or path.is_symlink():
        require(regular(path).stat().st_nlink == 1, "Linked store", "identity")
    with closing(sqlite3.connect(path, timeout=5)) as db:
        # Refuse personal and rehearsal stores before changing journal mode.
        _check_store(db, endpoint)
        _queue._wal(db, True)
        with _queue.transaction(db):
            if not _check_store(db, endpoint):
                _create(db, storage.SCHEMA)
                _create(db, _queue._SCHEMA)
                _create(db, _SHARED)
                db.execute("INSERT INTO endpoint VALUES (?)", (endpoint,))


_SHARED = """
CREATE TABLE channels (attempt TEXT PRIMARY KEY, principal TEXT NOT NULL);
CREATE TABLE products (
  attempt TEXT, name TEXT, data BLOB, PRIMARY KEY(attempt,name));
CREATE TRIGGER mirror AFTER UPDATE OF state ON jobs
  BEGIN UPDATE runs SET state=NEW.state WHERE attempt=NEW.attempt; END;
"""


def _check_store(db, endpoint):
    tables = {
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    if not tables:
        return False
    require(
        "jobs" not in tables or "channels" in tables,
        "Private worker store",
        "identity",
    )
    require(
        {"jobs", "channels", "endpoint", "products"} <= tables
        and db.execute("SELECT name FROM endpoint").fetchall() == [(endpoint,)],
        "Use a separate queue for each endpoint",
        "identity",
    )
    return True


def _create(db, schema):
    # executescript implicitly commits an existing transaction. Execute
    # complete statements individually so even the trigger rolls back.
    statement = ""
    for line in schema.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            db.execute(statement)
            statement = ""
    require(not statement.strip(), "Incomplete schema")


def reserve(db, approved, request, bindings, cases, principal):
    """Use random per-case keys under the P09 owner/submission reservation."""

    def enqueue(run):
        db.execute(
            "INSERT INTO channels VALUES (?,?)", (run["attempt"], principal)
        )
        _queue.enqueue(
            db,
            {
                **run,
                "identity": run,
                "job": approved["job"],
                "scientific_sha256": run["case"]["scientific_sha256"],
                "case_id": run["case"]["case_id"],
            },
            run["run_id"],
            run["run_id"],
            run["attempt"],
        )

    storage.reserve(db, approved, request, bindings, cases, enqueue)


def status(db, run, *, cancel=False):
    """Expose only the selected attempt and its confirmed stop state."""
    row = _queue.get(db, run["run_id"], run["attempt"])
    if cancel:
        row = _queue.request_cancel(db, row)
    return {
        **run,
        "state": row["state"],
        "failure": row["failure"],
        "cancel_requested": row["cancel_requested"] is not None,
        "device": row["device"],
        "exit_status": row["exit_status"],
    }


def _snapshot(db, command, row, profile):
    channel = db.execute(
        "SELECT principal FROM channels WHERE attempt=?", (row["attempt"],)
    ).fetchone()
    scope = command.principals.get(channel[0]) if channel else None
    require(
        scope
        and scope.owner == row["owner"]
        and row["endpoint"] == command.endpoint,
        "Identity changed",
        "denied",
    )
    run = storage.attempt(db, scope, "status", row)
    saved = db.execute(
        "SELECT body,request FROM submissions WHERE owner=? AND submission=?",
        (scope.owner, run["submission_id"]),
    ).fetchone()
    require(saved is not None, "Missing submission", "input_changed")
    body = json.loads(saved["body"])
    job = body["plan"]["job"]
    op = "analyze" if job["kind"] == "analysis" else "submit"
    require(op in scope.operations, "Grant revoked", "denied")
    approved = plan(command.endpoint, scope.owner, job, profile)
    require(
        approved == body["plan"]
        and approved["plan_sha256"] == run["plan_sha256"] == row["plan_sha256"]
        and saved["request"]
        == row["request_sha256"]
        == run["request_sha256"]
        == digest([approved["plan_sha256"], body["bindings"]])
        and job["resources"]
        == run["resources"]
        == {k: row[k] for k in job["resources"]}
        and run["case"]["case_id"] == row["case_id"]
        and run["case"]["scientific_sha256"] == row["scientific_sha256"]
        and run["outputs"] == job["outputs"]
        and run.get("parent") == job.get("parent")
        and run["owner"] == scope.owner
        and run["endpoint"] == command.endpoint
        and run["run_id"] == row["run_id"]
        and run["attempt"] == row["attempt"],
        "Reservation changed",
        "input_changed",
    )
    data = storage.snapshot(db, scope, job, body["bindings"])
    if op == "analyze":
        parent = storage.attempt(db, scope, "parent", job["parent"])
        _, files = products.verified(db, parent)
        data["parent"] = files["history.analysis"]
        require(
            sha(data["parent"]) == job["parent"]["sha256"],
            "Parent changed",
            "input_changed",
        )
    return run, job, data


def _prepare(db, command, row, profile):
    # Do the expensive parser work outside any writer transaction.
    run, job, data = _snapshot(db, command, row, profile)
    require(run["case"] in estimate(job, data), "Case changed", "input_changed")
    return run, job, data


def _release(db, command, row, profile, snapshot):
    # Recheck grants, bindings and cancellation when the isolated runner
    # is ready. The first byte of approval follows this durable transition.
    require(profile == isolation.policy(), "Runtime changed", "stale_plan")
    with _queue.transaction(db):
        require(
            snapshot == _snapshot(db, command, row, profile),
            "Bindings changed",
            "input_changed",
        )
        started = db.execute(
            """UPDATE jobs SET state='running',device='cpu',heartbeat=?
               WHERE attempt=? AND supervisor=? AND state='claimed'
               AND cancel_requested IS NULL""",
            (time.time(), row["attempt"], row["supervisor"]),
        )
        require(started.rowcount == 1, "Cancelled", "cancelled")


def _finish(db, row, result, failure):
    with _queue.transaction(db):
        current = _queue.get(db, row["run_id"], row["attempt"])
        require(
            current["supervisor"] == row["supervisor"]
            and current["state"] in _queue.ACTIVE,
            "Reservation lost",
        )
        if failure == "unknown":
            _dispatcher._unknown(db, row)
            return
        if current["cancel_requested"] is not None:
            state = "cancelled"
        elif failure:
            state = "failed"
        else:
            state = "succeeded"
            run, files, proof = result
            for key, data in files.items():
                db.execute(
                    "INSERT INTO products VALUES (?,?,?)",
                    (row["attempt"], key, data),
                )
            run.update(receipt=proof, manifest_sha256=proof["manifest_sha256"])
            db.execute(
                "UPDATE runs SET record=? WHERE id=?",
                (_json_bytes(run), row["run_id"]),
            )
        db.execute(
            """UPDATE jobs SET state=?,failure=?,finished=?,exit_status=?,
                     receipt_sha256=? WHERE attempt=?""",
            (
                state,
                failure,
                time.time(),
                0 if state == "succeeded" else None,
                digest(proof) if state == "succeeded" else None,
                row["attempt"],
            ),
        )


def _perform(db, command, row, profile):
    def cancelled():
        return (
            _queue.get(db, row["run_id"], row["attempt"])["cancel_requested"]
            is not None
        )

    result = failure = None
    try:
        snapshot = _prepare(db, command, row, profile)
        run, job, data = snapshot
        control = _json_bytes(
            {"run": run, "job": job, "code_sha256": profile["code_sha256"]}
        )
        response = isolation.invoke(
            row["supervisor"],
            "execute",
            {**data, "control": control},
            row["memory_mib"],
            row["walltime_s"],
            cancelled,
            release=lambda: _release(db, command, row, profile, snapshot),
        )
        result = (run, *products.decode(run, response))
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
        failure = exc.code if isinstance(exc, ComputeError) else "unavailable"
    _finish(db, row, result, failure)


def drain(command):
    """Process a single local pool. Never replay an interrupted launch."""
    require(command.isolated, "No scheduler for shared-test", "unsupported")
    path = command.database
    with _dispatcher._lock(path.parent / "dispatcher.lock") as lease:
        require(lease is not None, "Dispatcher busy", "busy")
        with storage.connect(path) as db:
            saved = db.execute("SELECT name FROM endpoint").fetchone()
            require(
                not saved or saved[0] == command.endpoint,
                "Endpoint changed",
                "identity",
            )
            for row in _dispatcher._active(db):
                # The old dispatcher lost its lease. No success is inferred
                # from silence. A live scope retains its entire reservation.
                _finish(
                    db,
                    row,
                    None,
                    "interrupted"
                    if isolation.vacant(row["supervisor"])
                    else "unknown",
                )
            profile = isolation.qualify()
            count = 0
            while row := _queue.claim(db, _POOL):
                _perform(db, command, row, profile)
                count += 1
            return {
                "processed": count,
                "uncertain": len(_dispatcher._active(db)),
            }
