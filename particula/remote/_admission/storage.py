"""Transactional upload and attempt records for the offline command."""

import base64
import json
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from particula.execution.archive import _json_bytes
from particula.remote._admission.contract import (
    FIELDS,
    LIMITS,
    identifier,
    integer,
    sha,
    sources,
)
from particula.remote._admission.parser import inspect_bytes
from particula.remote._records import require


@dataclass(frozen=True)
class Scope:
    """Trusted principal mapping, never synthesized from wire fields.

    Grants are (operation, object ID) pairs. Each also requires operation
    scope. Only 'bind' and 'parent' grant use as input, independently of
    reading logs or products. Neither grants mutation of a foreign upload.
    """

    owner: str
    operations: frozenset[str] = frozenset(FIELDS)
    grants: frozenset[tuple[str, str]] = frozenset()

    def authorize(self, operation, object_id, owner):
        require(
            self.owner == owner or (operation, object_id) in self.grants,
            "Access denied",
            "denied",
        )


SCHEMA = """
CREATE TABLE IF NOT EXISTS endpoint (name TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS uploads (
  id TEXT PRIMARY KEY, owner TEXT, plan TEXT, role TEXT,
  type TEXT, size INTEGER, hash TEXT, expires INTEGER, data BLOB,
  artifact TEXT UNIQUE, UNIQUE(owner,plan,role));
CREATE TABLE IF NOT EXISTS upload_submissions (
  upload TEXT PRIMARY KEY REFERENCES uploads(id) ON DELETE CASCADE,
  submission TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS submissions (
  owner TEXT, submission TEXT, request TEXT, body BLOB,
  PRIMARY KEY(owner,submission));
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, owner TEXT, submission TEXT, attempt TEXT,
  record BLOB, state TEXT);
CREATE TABLE IF NOT EXISTS audit (
  timestamp INTEGER, owner TEXT, operation TEXT, outcome TEXT);
"""


BUSY_SECONDS = 0.2


def busy(error):
    """Recognize SQLite contention, including extended busy and locked codes."""
    return isinstance(error, sqlite3.Error) and (
        getattr(error, "sqlite_errorcode", 0) & 255
    ) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


@contextmanager
def connect(path: Path, *, isolated=False):
    """Open a private fixture store. Its identity outlives each SSH command."""
    with closing(
        sqlite3.connect(path, timeout=BUSY_SECONDS if isolated else 30)
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='endpoint'"
        ).fetchone():
            with db:
                db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
        yield db


def is_queue(db):
    """Recognize the isolated ledger independently of an endpoint alias."""
    return (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='channels'"
        ).fetchone()
        is not None
    )


def quota(db, owner, specs, cases):
    """Charge declared sizes, including partial uploads, and every case."""
    used, size = db.execute(
        "SELECT count(*), coalesce(sum(size),0) FROM uploads WHERE owner=?",
        (owner,),
    ).fetchone()
    count = db.execute(
        "SELECT count(*) FROM runs WHERE owner=?", (owner,)
    ).fetchone()[0]
    require(
        used + len(specs) <= LIMITS["artifacts"]
        and size + sum(s["bytes"] for s in specs) <= LIMITS["storage_bytes"]
        and count + cases <= LIMITS["runs"],
        "Quota exceeded",
        "quota",
    )


def begin(db, owner, approved, role, saved):
    spec = sources(approved["job"])[role]
    key = (owner, approved["plan_sha256"], role)
    row = db.execute(
        "SELECT * FROM uploads WHERE owner=? AND plan=? AND role=?", key
    ).fetchone()
    if saved:
        retained = json.loads(saved["body"])
        require(
            approved == retained["plan"]
            and row is not None
            and row["artifact"] == retained["bindings"][role],
            "Changed submission",
            "conflict",
        )
    if row:
        return {"upload_id": row["id"], "offset": len(row["data"])}
    quota(db, owner, [spec], 0)
    upload = secrets.token_hex(16)
    db.execute(
        "INSERT INTO uploads VALUES (?,?,?,?,?,?,?,?,?,NULL)",
        (
            upload,
            *key,
            spec["type"],
            spec["bytes"],
            spec["sha256"],
            int(time.time()) + LIMITS["upload_seconds"],
            b"",
        ),
    )
    db.execute(
        "INSERT INTO upload_submissions VALUES (?,?)",
        (upload, approved["job"]["submission_id"]),
    )
    return {"upload_id": upload, "offset": 0}


def inspect_upload(db, owner, args):
    """Inspect an isolated upload before locking the writer."""
    identifier(args["upload_id"])
    row = db.execute(
        "SELECT * FROM uploads WHERE id=? AND owner=?",
        (args["upload_id"], owner),
    ).fetchone()
    require(
        row and (row["expires"] is None or row["expires"] > int(time.time())),
        "Upload unavailable",
        "expired",
    )
    if row["artifact"] is None:
        require(
            len(row["data"]) == row["size"] and sha(row["data"]) == row["hash"],
            "Incomplete or corrupt input",
            "input_changed",
        )
        inspect_bytes(row["type"], row["data"])
    return row["type"], row["hash"]


def transfer(db, owner, args, checked=None):
    """Append one ordered frame or publish a fully verified artifact."""
    upload = args["upload_id"]
    identifier(upload)
    row = db.execute(
        "SELECT * FROM uploads WHERE id=? AND owner=?", (upload, owner)
    ).fetchone()
    require(row is not None, "Upload unavailable", "expired")
    data = row["data"]
    if "data" in args:
        offset = args["offset"]
        integer(offset, row["size"], 0)
        frame = base64.b64decode(args["data"], validate=True)
        integer(len(frame), LIMITS["chunk_bytes"])
        require(
            row["artifact"] is None
            and offset == len(data)
            and offset + len(frame) <= row["size"],
            "Unexpected chunk",
        )
        db.execute(
            "UPDATE uploads SET data=? WHERE id=?", (data + frame, upload)
        )
        return {"offset": offset + len(frame)}
    require(
        len(data) == row["size"] and sha(data) == row["hash"],
        "Incomplete or corrupt input",
        "input_changed",
    )
    artifact = row["artifact"]
    if artifact is None:
        if checked is None:
            inspect_bytes(row["type"], data)
        else:
            require(
                checked == (row["type"], row["hash"]),
                "Upload changed during inspection",
                "input_changed",
            )
        artifact = secrets.token_hex(16)
        db.execute(
            "UPDATE uploads SET artifact=?, expires=NULL WHERE id=?",
            (artifact, upload),
        )
    return {"artifact_id": artifact, "sha256": row["hash"]}


def snapshot(db, scope, job, bindings):
    """Check exact roles, ACLs, metadata and hashes on the bytes handed off."""
    specs = sources(job)
    require(
        isinstance(bindings, dict) and bindings.keys() == specs.keys(),
        "Missing binding",
    )
    content = {}
    for role, spec in specs.items():
        artifact = bindings[role]
        identifier(artifact)
        row = db.execute(
            "SELECT * FROM uploads WHERE artifact=?", (artifact,)
        ).fetchone()
        require(row is not None, "Access denied", "denied")
        scope.authorize("bind", artifact, row["owner"])
        data = row["data"]
        require(
            row["role"] == role
            and row["type"] == spec["type"]
            and row["size"] == len(data) == spec["bytes"]
            and row["hash"] == sha(data) == spec["sha256"],
            "Input changed",
            "input_changed",
        )
        content[role] = data
    return content


def attempt(db, scope, op, args):
    identifier(args["run_id"])
    identifier(args["attempt"])
    row = db.execute(
        "SELECT * FROM runs WHERE id=? AND attempt=?",
        (args["run_id"], args["attempt"]),
    ).fetchone()
    require(row is not None, "Access denied", "denied")
    scope.authorize(op, row["id"], row["owner"])
    return {**json.loads(row["record"]), "state": row["state"]}


def lookup(db, owner, submission):
    rows = db.execute(
        """SELECT record,state FROM runs
           WHERE owner=? AND submission=? ORDER BY rowid""",
        (owner, submission),
    )
    runs = [
        {**json.loads(row["record"]), "state": row["state"]} for row in rows
    ]
    require(bool(runs), "No submission", "not_found")
    return {"runs": runs}


def discover(db, owner, op):
    if op == "artifacts":
        rows = db.execute(
            """SELECT artifact AS artifact_id, role, type, hash AS sha256,
                      size AS bytes FROM uploads
               WHERE owner=? AND artifact IS NOT NULL ORDER BY rowid""",
            (owner,),
        )
    else:
        rows = db.execute(
            """SELECT id AS run_id, attempt, submission AS submission_id, state
               FROM runs WHERE owner=? ORDER BY rowid""",
            (owner,),
        )
    return {op: [dict(row) for row in rows]}


def product(run, name):
    """Generate a synthetic marker without any scientific output."""
    return _json_bytes(
        {
            "synthetic": True,
            "execution": False,
            "name": name,
            "run_id": run["run_id"],
            "attempt": run["attempt"],
            "scientific_sha256": run["case"]["scientific_sha256"],
        }
    )


def manifest(run):
    records = []
    for name in run["outputs"]:
        data = product(run, name)
        records.append(
            {
                # Stable opaque locator derived from this attempt's random
                # identity. Authorization is independent of the ID.
                "artifact_id": sha(_json_bytes([run["attempt"], name]))[:32],
                "name": name,
                "type": "synthetic-json-v1",
                "bytes": len(data),
                "sha256": sha(data),
            }
        )
    return records


def record_double(db, approved, request, bindings, cases):
    """Reserve one attempt per case atomically, with synthetic products only."""
    reserve(db, approved, request, bindings, cases)


def reserve(db, approved, request, bindings, cases, enqueue=None):
    """Commit bindings, quota and all attempts in the caller's transaction."""
    job = approved["job"]
    owner = approved["owner"]
    key = job["submission_id"]
    quota(db, owner, [], len(cases))
    db.execute(
        "INSERT INTO submissions VALUES (?,?,?,?)",
        (
            owner,
            key,
            request,
            _json_bytes({"plan": approved, "bindings": bindings}),
        ),
    )
    # No unfinished upload can become part of this retained request.
    # Expire its handles atomically, including transfers awaiting finish.
    db.execute(
        """DELETE FROM uploads WHERE owner=? AND artifact IS NULL
           AND id IN (SELECT upload FROM upload_submissions
                      WHERE submission=?)""",
        (owner, key),
    )
    for case in cases:
        run = {
            "endpoint": approved["endpoint"],
            "owner": owner,
            "submission_id": key,
            "request_sha256": request,
            "plan_sha256": approved["plan_sha256"],
            "case": case,
            "run_id": secrets.token_hex(16),
            "attempt": secrets.token_hex(16),
            "outputs": job["outputs"],
            "synthetic": enqueue is None,
            "execution": enqueue is not None,
        }
        if enqueue is None:
            run["manifest_sha256"] = sha(_json_bytes(manifest(run)))
        else:
            run.update(
                resources=job["resources"], versions=approved["versions"]
            )
            if "parent" in job:
                run["parent"] = job["parent"]
        db.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?)",
            (
                run["run_id"],
                owner,
                key,
                run["attempt"],
                _json_bytes(run),
                "admitted" if enqueue is None else "queued",
            ),
        )
        if enqueue is not None:
            enqueue(run)
