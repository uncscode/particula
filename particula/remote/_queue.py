"""Private Linux worker ledger. Only short state transitions hold a writer."""

import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from particula.remote._plan import check_store, identity
from particula.remote._records import (
    AdmissionError,
    ComputeError,
    digest,
    directory,
    exact,
    name,
    present,
    read,
    regular,
    require,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, policy TEXT);
CREATE TABLE IF NOT EXISTS jobs (
 seq INTEGER PRIMARY KEY,
 endpoint TEXT NOT NULL, owner TEXT NOT NULL, submission_id TEXT NOT NULL,
 run_id TEXT NOT NULL, attempt TEXT UNIQUE NOT NULL, predecessor TEXT UNIQUE,
 scientific_sha256 TEXT NOT NULL, request_sha256 TEXT NOT NULL,
 plan_sha256 TEXT NOT NULL, case_id TEXT, sweep_id TEXT,
 cpus INTEGER, memory_mib INTEGER, walltime_s INTEGER, backend TEXT,
 state TEXT, submitted REAL, claimed REAL, finished REAL, heartbeat REAL,
 supervisor TEXT UNIQUE, boot TEXT, pid INTEGER, generation INTEGER,
 pgid INTEGER,
 gpu TEXT, device TEXT, cancel_requested REAL, exit_status INTEGER,
 failure TEXT, receipt_sha256 TEXT, resolution TEXT,
 UNIQUE(endpoint,owner,submission_id)
);
CREATE INDEX IF NOT EXISTS active ON jobs(state,seq);
CREATE INDEX IF NOT EXISTS history ON jobs(run_id,seq);
"""
TERMINAL = ("failed", "cancelled", "succeeded")
ACTIVE = ("claimed", "running", "unknown")


def endpoint(root: Path) -> dict:
    return {**identity(root), "target": "worker"}


def _filesystem(path: Path) -> str:
    # Resolve the actual mount (including bind mounts) by kernel ID.
    fd = os.open(path, os.O_DIRECTORY)
    try:
        info = Path(f"/proc/self/fdinfo/{fd}").read_text()
        mount = next(
            line.split()[1]
            for line in info.splitlines()
            if line.startswith("mnt_id:")
        )
        with Path("/proc/self/mountinfo").open(errors="replace") as table:
            for line in table:
                if line.startswith(mount + " "):
                    return line.split(" - ", 1)[1].split()[0]
    except (StopIteration, IndexError):
        pass
    finally:
        os.close(fd)
    return "unknown"


def policy(root: Path, path: Path) -> dict:
    """Pin the actual endpoint, account and configured resource pool."""
    data = read(path)
    exact(
        data,
        "schema_version",
        "identity",
        "cpus",
        "memory_mib",
        "walltime_s",
        "gpus",
    )
    check_store(root)
    require(
        data["identity"] == endpoint(root),
        "Worker identity changed",
        "identity",
    )
    for k in ("cpus", "memory_mib", "walltime_s"):
        require(
            type(data[k]) is int and 0 < data[k] < 2**31,
            "Invalid worker limits",
        )
    gpus = data["gpus"]
    require(
        isinstance(gpus, list)
        and all(
            isinstance(g, str)
            and re.fullmatch(
                r"GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", g
            )
            for g in gpus
        )
        and len(set(gpus)) == len(gpus),
        "Expected unique GPU UUIDs",
    )
    return data


def _store(root: Path, create: bool) -> Path:
    base = (
        root if present(root) else next(p for p in root.parents if present(p))
    )
    require(
        _filesystem(base) in {"ext4", "ext3", "xfs", "btrfs", "f2fs", "zfs"},
        "Worker requires a supported local persistent disk",
        "unsupported",
    )
    path = root / "queue.sqlite"
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    else:
        require(present(path), "Worker store unavailable", "not_found")
    directory(root)
    info = root.stat()
    require(
        info.st_uid == os.geteuid() and not info.st_mode & 0o077,
        "Use a private worker directory",
        "identity",
    )
    if present(path):
        regular(path)
    return path


def _wal(db, create):
    # SQLite may return BUSY immediately when two connections both try
    # to upgrade an empty database from rollback mode. Bound that race too.
    until = time.monotonic() + 0.25
    while True:
        try:
            pragma = "PRAGMA journal_mode" + ("=WAL" if create else "")
            require(
                db.execute(pragma).fetchone()[0] == "wal",
                "WAL unavailable",
                "unsupported",
            )
            return
        except sqlite3.OperationalError as error:
            if (
                getattr(error, "sqlite_errorcode", 0) & 255 != 5
                or time.monotonic() >= until
            ):
                raise
            time.sleep(0.01)


@contextmanager
def connect(root: Path, profile: dict, *, create: bool = False):
    """Open the same WAL ledger for all clients. Never reset a busy store."""
    require(
        endpoint(root) == profile["identity"],
        "Worker identity changed",
        "identity",
    )
    path = _store(root, create)
    try:
        db = sqlite3.connect(path, timeout=0.25, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            _wal(db, create)
            db.execute("PRAGMA synchronous=FULL")
            if create:
                db.executescript(_SCHEMA)
                db.execute(
                    "INSERT OR IGNORE INTO config VALUES (1,?)",
                    (digest(profile),),
                )
            row = db.execute("SELECT policy FROM config WHERE id=1").fetchone()
            require(
                row is not None and row[0] == digest(profile),
                "Worker policy or identity changed",
                "identity",
            )
            yield db
        finally:
            db.close()
    except sqlite3.Error as error:
        if getattr(error, "sqlite_errorcode", 0) & 255 in (5, 6):
            raise ComputeError(
                "busy", "Worker busy. Lookup before retry."
            ) from error
        raise ComputeError("local_io", "Worker ledger unavailable") from error


@contextmanager
def transaction(db):
    db.execute("BEGIN IMMEDIATE")
    with db:
        yield


def get(db, run_id: str, attempt: str) -> dict:
    row = db.execute(
        "SELECT * FROM jobs WHERE run_id=? AND attempt=?",
        (name(run_id), name(attempt)),
    ).fetchone()
    require(row is not None, "Unknown worker attempt", "not_found")
    return dict(row)


def lookup(db, key: str) -> dict:
    row = db.execute(
        "SELECT * FROM jobs WHERE submission_id=?", (name(key),)
    ).fetchone()
    require(row is not None, "Unknown worker submission", "not_found")
    return dict(row)


def _check_admission(db, plan, key, previous):
    """Return a prior binding or validate eligibility against this snapshot."""
    predecessor = previous["attempt"] if previous else None
    found = db.execute(
        "SELECT * FROM jobs WHERE submission_id=?", (key,)
    ).fetchone()
    if found:
        require(
            found["plan_sha256"] == plan["plan_sha256"]
            and found["request_sha256"] == plan["request_sha256"]
            and found["predecessor"] == predecessor,
            "Submission already bound",
            "conflict",
        )
        return dict(found)
    if previous:
        current = get(db, previous["run_id"], previous["attempt"])
        require(
            current["state"] == "failed"
            and current["plan_sha256"] == plan["plan_sha256"]
            and not db.execute(
                "SELECT 1 FROM jobs WHERE predecessor=?", (predecessor,)
            ).fetchone(),
            "Retry needs the last failed attempt",
            "conflict",
        )
        if "sweep_id" in plan:
            count = db.execute(
                "SELECT count(*) FROM jobs WHERE sweep_id=? "
                "AND predecessor IS NOT NULL",
                (plan["sweep_id"],),
            ).fetchone()[0]
            require(
                count < plan["retry_limit"],
                "Sweep retry budget exhausted",
                "budget",
            )
    return None


def admit(
    db,
    plan: dict,
    *,
    key: str | None = None,
    previous: dict | None = None,
    verify_retry=None,
) -> dict:
    """Reserve a key once. Each predecessor can have only one successor."""
    job = plan["job"]
    key = name(job["submission_id"] if key is None else key)
    predecessor = previous["attempt"] if previous else None
    run_id = previous["run_id"] if previous else digest(job["submission_id"])
    if previous:
        # Replays and exhausted budgets precede input inspection. Never
        # hold the writer across file reads, and repeat all predicates at
        # insertion in case another client won during verification.
        with transaction(db):
            found = _check_admission(db, plan, key, previous)
            if found:
                return found
        require(verify_retry is not None, "Missing retry validation")
        verify_retry()
    with transaction(db):
        found = _check_admission(db, plan, key, previous)
        if found:
            return found
        enqueue(db, plan, key, run_id, uuid4().hex, predecessor)
        return lookup(db, key)


def enqueue(db, plan, key, run_id, attempt, predecessor=None):
    """Insert a verified reservation inside its owning admission transaction."""
    identity = plan["identity"]
    r = plan["job"]["resources"]
    db.execute(
        """INSERT INTO jobs
      (endpoint, owner, submission_id, run_id, attempt, predecessor,
       scientific_sha256,request_sha256,plan_sha256,case_id,sweep_id,
       cpus,memory_mib,walltime_s,backend,state,submitted)
      VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'queued',?)""",
        (
            identity["endpoint"],
            identity["owner"],
            key,
            run_id,
            attempt,
            predecessor,
            plan["scientific_sha256"],
            plan["request_sha256"],
            plan["plan_sha256"],
            plan.get("case_id"),
            plan.get("sweep_id"),
            r["cpus"],
            r["memory_mib"],
            r["walltime_s"],
            r["backend"],
            time.time(),
        ),
    )


@contextmanager
def admissions():
    """Retain the last confirmed commit across publication and cleanup."""
    last = None

    def reserve(db, plan):
        nonlocal last
        last = admit(db, plan)
        return last

    try:
        yield reserve
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        if last is None:
            raise
        code = "local_io" if isinstance(error, OSError) else "invalid"
        if isinstance(error, ComputeError):
            code = error.code
        raise AdmissionError(code, last) from error


def boot() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def claim(db, profile: dict) -> dict | None:
    """Reserve CPU, memory and an optional physical UUID before any launch."""
    epoch = boot()
    with transaction(db):
        used = db.execute(
            "SELECT cpus,memory_mib,gpu FROM jobs WHERE state IN (?,?,?)",
            ACTIVE,
        ).fetchall()
        free = [g for g in profile["gpus"] if g not in {r["gpu"] for r in used}]
        slots = [
            profile[k] - sum(r[k] for r in used) for k in ("cpus", "memory_mib")
        ]
        row = db.execute(
            """SELECT * FROM jobs WHERE state='queued'
          AND cpus<=? AND memory_mib<=? AND (backend!='cuda' OR ?)
          ORDER BY seq LIMIT 1""",
            (*slots, bool(free)),
        ).fetchone()
        if not row:
            return None
        gpu = free[0] if row["backend"] == "cuda" else None
        db.execute(
            """UPDATE jobs SET state='claimed',claimed=?,gpu=?,
                    supervisor=?, boot=? WHERE seq=?""",
            (time.time(), gpu, uuid4().hex, epoch, row["seq"]),
        )
        return get(db, row["run_id"], row["attempt"])


def cancel(db, row: dict) -> dict:
    """Linearize cancellation against claim and terminal publication."""
    with transaction(db):
        return request_cancel(db, row)


def request_cancel(db, row):
    """Record an exact cancellation within an existing writer transaction."""
    now = time.time()
    db.execute(
        """UPDATE jobs SET cancel_requested=?,
        finished=CASE WHEN state='queued' THEN ? ELSE finished END,
        state=CASE WHEN state='queued' THEN 'cancelled' ELSE state END
        WHERE attempt=?
        AND state IN ('queued','claimed','running','unknown')
        AND cancel_requested IS NULL""",
        (now, now, row["attempt"]),
    )
    return get(db, row["run_id"], row["attempt"])


def describe(db, row: dict, profile: dict) -> dict:
    result = dict(row)
    result["identity"] = profile["identity"]
    result["resources"] = {
        k: result.pop(k)
        for k in ("cpus", "memory_mib", "walltime_s", "backend")
    }
    result["position"] = None
    if row["state"] == "queued":
        result["position"] = db.execute(
            "SELECT count(*) FROM jobs WHERE state='queued' AND seq<=?",
            (row["seq"],),
        ).fetchone()[0]
    if row["resolution"]:
        result["resolution"] = json.loads(row["resolution"])
    return result
