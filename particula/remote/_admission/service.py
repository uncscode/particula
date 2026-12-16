"""Restricted SSH original-command handler. No listener or SSH client."""

import base64
import sqlite3
import time
from contextlib import suppress
from pathlib import Path
from typing import BinaryIO

from particula.execution.archive import _json_bytes, _json_load
from particula.remote._admission import isolation, products, scheduler, storage
from particula.remote._admission.contract import (
    COMMAND,
    FIELDS,
    LIMITS,
    catalog,
    integer,
    plan,
    sha,
    sources,
    validate,
)
from particula.remote._admission.parser import estimate
from particula.remote._admission.storage import Scope
from particula.remote._records import ComputeError, digest, exact, name, require


def _parent(db, scope, job, command, *, replay=False):
    if job["kind"] != "analysis":
        return None
    ref = job["parent"]
    run = storage.attempt(db, scope, "parent", ref)
    require(
        run["execution"] == command.isolated, "Deployment mismatch", "identity"
    )
    if command.isolated:
        files = products.verified(db, command.database.parent, run)
        require(
            files[0]["name"] == "history.analysis"
            and files[0]["sha256"] == ref["sha256"]
            and {"particle_population", "particle_masses", "volume"}
            <= set(run["case"]["fields"]),
            "Invalid parent",
            "input_changed",
        )
        return run
    require(
        (run["state"] == "admitted" or (replay and run["state"] == "cancelled"))
        and "history.analysis" in run["outputs"]
        and {"particle_population", "particle_masses", "volume"}
        <= set(run["case"]["fields"])
        and digest(storage.manifest(run)) == run["manifest_sha256"]
        and sha(storage.product(run, "history.analysis")) == ref["sha256"],
        "Invalid parent",
        "input_changed",
    )
    return run


def _preflight(db, scope, command, op, args, profile):
    """Keep parser processes and full parent reads outside the write lock."""
    if op == "finish":
        return storage.inspect_upload(db, scope.owner, args)
    job = args["job"]
    approved = plan(command.endpoint, scope.owner, job, profile)
    require(
        args["plan_sha256"] == approved["plan_sha256"],
        "Approval changed",
        "stale_plan",
    )
    if db.execute(
        "SELECT 1 FROM submissions WHERE owner=? AND submission=?",
        (scope.owner, job["submission_id"]),
    ).fetchone():
        return None  # Replay rechecks grants and bindings in the transaction.
    parent = _parent(db, scope, job, command)
    data = storage.snapshot(db, scope, job, args["bindings"])
    if parent:
        root = command.database.parent
        history = products.verified(db, root, parent)[0]
        products.parent_bytes(root, parent, history)
    return data, estimate(job, data, isolated=True)


def _admit(db, scope, command, op, args, principal, profile, checked):
    endpoint = command.endpoint
    job = args["job"]
    approved = plan(endpoint, scope.owner, job, profile)
    if op == "validate":
        _parent(db, scope, job, command)
        pending = [
            spec
            for role, spec in sources(job).items()
            if not db.execute(
                "SELECT 1 FROM uploads WHERE owner=? AND plan=? AND role=?",
                (scope.owner, approved["plan_sha256"], role),
            ).fetchone()
        ]
        storage.quota(db, scope.owner, pending, 1)
        return approved
    require(
        args["plan_sha256"] == approved["plan_sha256"],
        "Approval changed",
        "stale_plan",
    )
    key = (scope.owner, job["submission_id"])
    saved = db.execute(
        "SELECT request,body FROM submissions WHERE owner=? AND submission=?",
        key,
    ).fetchone()
    if op == "begin":
        # A retained submission can only reopen its exact finalized binding.
        _parent(db, scope, job, command, replay=saved is not None)
        return storage.begin(db, scope.owner, approved, args["role"], saved)
    require((op == "analyze") == (job["kind"] == "analysis"), "Wrong job kind")
    bindings = args["bindings"]
    request = digest([approved["plan_sha256"], bindings])
    require(request == args["request_sha256"], "Request changed", "conflict")
    require(not saved or saved["request"] == request, "ID reused", "conflict")
    # Exact replay reads a retained reservation. It still needs current
    # grants and the same immutable inputs, but no new use of the parent.
    parent = _parent(db, scope, job, command, replay=saved is not None)
    data = storage.snapshot(db, scope, job, bindings)
    if not saved:
        if command.isolated:
            require(
                checked is not None and checked[0] == data,
                "Bindings changed during validation",
                "input_changed",
            )
            cases = checked[1]
        else:
            cases = estimate(job, data)
        if parent:
            require(
                cases[0]["parent_sha256"] == job["parent"]["sha256"]
                and cases[0]["time_row"] < parent["case"]["rows"],
                "Invalid parent row or digest",
            )
        # The write transaction holds the snapshot through handoff. Recheck
        # the installed registry and immutable references after parsing.
        require(
            scope == command.principals.get(principal)
            and approved == plan(endpoint, scope.owner, job, profile)
            and parent == _parent(db, scope, job, command)
            and data == storage.snapshot(db, scope, job, bindings),
            "Changed during validation",
            "input_changed",
        )
        if command.isolated:
            scheduler.reserve(db, approved, request, bindings, cases, principal)
        else:
            storage.record_double(db, approved, request, bindings, cases)
    return storage.lookup(db, *key)


def _inspect(db, scope, op, args, command):
    run = storage.attempt(db, scope, op, args)
    require(
        run["execution"] == command.isolated, "Deployment mismatch", "identity"
    )
    if command.isolated:
        if op in ("status", "cancel"):
            return scheduler.status(db, run, cancel=op == "cancel")
        if op == "logs":
            integer(args["limit"], LIMITS["log_bytes"])
            status = scheduler.status(db, run)
            text = f"CPU attempt {status['state']}."
            if status["exit_status"] is not None:
                text += f" Exit {status['exit_status']}."
            if status["failure"]:
                text += " " + status["failure"]
            return {
                "text": text.encode()[-args["limit"] :].decode(errors="ignore")
            }
        files = products.verified(db, command.database.parent, run)
    else:
        return _double(db, run, op, args)
    return _output(run, op, args, files, (db, command.database.parent))


def _double(db, run, op, args):
    if op == "status":
        return run
    if op == "cancel":
        db.execute(
            "UPDATE runs SET state='cancelled' WHERE id=?", (run["run_id"],)
        )
        return {**run, "state": "cancelled"}
    if op == "logs":
        integer(args["limit"], LIMITS["log_bytes"])
        return {
            "text": "Synthetic admission only. No execution."[-args["limit"] :]
        }
    require(run["state"] == "admitted", "Cancelled", "unavailable")
    files = storage.manifest(run)
    require(
        digest(files) == run["manifest_sha256"],
        "Changed output",
        "input_changed",
    )
    return _output(run, op, args, files, None)


def _output(run, op, args, files, store):
    if op == "outputs":
        return {"files": files, "manifest_sha256": run["manifest_sha256"]}
    selected = [
        item for item in files if item["artifact_id"] == args["artifact_id"]
    ]
    require(op == "fetch" and len(selected) == 1, "Unknown output")
    item = selected[0]
    require(
        item["sha256"] == args["sha256"], "Changed product", "input_changed"
    )
    offset = args["offset"]
    if store:
        block = products.frame(*store, run, item, offset)
    else:
        data = storage.product(run, item["name"])
        integer(offset, len(data) - 1, 0)
        block = data[offset : offset + LIMITS["chunk_bytes"]]
    return {"offset": offset, "data": base64.b64encode(block).decode()}


def _dispatch(db, scope, command, op, args, principal, profile, checked):
    if op == "capabilities":
        return {
            "protocol": COMMAND,
            "execution": command.isolated,
            "synthetic": not command.isolated,
            **({"profile": profile} if command.isolated else {}),
            "endpoint": command.endpoint,
            "owner": scope.owner,
            "supported": sorted(scope.operations.intersection(FIELDS)),
            "limits": LIMITS,
        }
    if op == "operations":
        return catalog()
    if op in ("validate", "begin", "submit", "analyze"):
        return _admit(db, scope, command, op, args, principal, profile, checked)
    if op in ("chunk", "finish"):
        return storage.transfer(db, scope.owner, args, checked)
    if op in ("runs", "artifacts"):
        return storage.discover(db, scope.owner, op)
    if op == "lookup":
        return storage.lookup(db, scope.owner, name(args["submission_id"]))
    return _inspect(db, scope, op, args, command)


def _frame(stream):
    size = LIMITS["frame_bytes"]
    data = stream.readline(size + 1)
    require(
        len(data) <= size and data.endswith(b"\n") and not stream.read(1),
        "Expected one frame",
    )
    frame = _json_load(data.decode("utf8"))
    exact(frame, "schema_version", "operation", "args")
    require(frame["schema_version"] == "1", "Wrong version")
    require(frame["operation"] in FIELDS, "Unknown operation", "unsupported")
    return frame


class RestrictedCommand:
    """Serve one framed request from an already authenticated SSH channel.

    Only the trusted transport supplies the principal, mapping and original
    command. Use a private database per endpoint and synthetic mappings only.
    The default records markers. Only the trusted local harness may select
    isolated mode, which requires the installed CPU enclosure at admission
    and dispatch. No wire field can select or start a dispatcher.
    """

    def __init__(
        self,
        database: Path,
        endpoint: str,
        principals: dict[str, Scope],
        *,
        isolated: bool = False,
    ):
        self.database = database
        self.endpoint = name(endpoint)
        self.principals = principals
        self.isolated = isolated
        if isolated:
            scheduler.initialize(database, self.endpoint)

    def serve(
        self,
        principal: str,
        original_command: str,
        stdin: BinaryIO,
        stdout: BinaryIO,
    ) -> None:
        """Require the exact forced command and one UTF-8 JSON line plus EOF.

        Args:
            principal: Verified channel identity from outside the frame.
            original_command: Unmodified requested SSH command.
            stdin: Bounded by the protocol frame limit.
            stdout: Receives one v1 envelope after commit.
        """
        scope = self.principals.get(principal)
        op = "unknown"
        try:
            require(
                scope is not None and original_command == COMMAND,
                "Access denied",
                "denied",
            )
            frame = _frame(stdin)
            op = frame["operation"]
            require(
                scope is not None and op in scope.operations,
                "Access denied",
                "denied",
            )
            exact(frame["args"], *FIELDS[op])
            profile = None
            if self.isolated and op in {
                "capabilities",
                "validate",
                "begin",
                "submit",
                "analyze",
            }:
                if op != "capabilities":
                    validate(frame["args"]["job"])
                profile = isolation.qualify()
            with storage.connect(self.database, isolated=self.isolated) as db:
                reply = self._transaction(
                    db, principal, scope, op, frame["args"], profile
                )
        except (
            ValueError,
            TypeError,
            KeyError,
            RecursionError,
            ArithmeticError,
            sqlite3.Error,
            OSError,
        ) as exc:
            code = exc.code if isinstance(exc, ComputeError) else "invalid"
            if isinstance(exc, (OSError, sqlite3.Error)):
                code = "unavailable"
            if self.isolated and storage.busy(exc):
                code = "busy"
            reply = {
                "schema_version": "1",
                "operation": op,
                "ok": False,
                "error": {"code": code, "message": "Command refused"},
            }
            # A refusal audit may fail for the same reason as the request.
            # Preserve the original code. Success audits remain transactional.
            if code != "busy":
                with suppress(sqlite3.Error, OSError):
                    with (
                        storage.connect(
                            self.database, isolated=self.isolated
                        ) as db,
                        db,
                    ):
                        _audit(db, scope, op, code)
        stdout.write(_json_bytes(reply) + b"\n")

    def _transaction(self, db, principal, scope, op, args, profile):
        require(
            scope == self.principals.get(principal), "Scope changed", "denied"
        )
        checked = None
        if self.isolated and op in ("submit", "analyze", "finish"):
            checked = _preflight(db, scope, self, op, args, profile)
            require(
                scope == self.principals.get(principal),
                "Scope changed",
                "denied",
            )
        with db:
            reading = self.isolated and op in ("outputs", "fetch")
            db.execute("BEGIN" if reading else "BEGIN IMMEDIATE")
            require(
                storage.is_queue(db) == self.isolated,
                "Deployment mismatch",
                "identity",
            )
            saved = db.execute("SELECT name FROM endpoint").fetchone()
            if saved:
                require(
                    saved[0] == self.endpoint, "Endpoint changed", "identity"
                )
            else:
                db.execute("INSERT INTO endpoint VALUES (?)", (self.endpoint,))
            if not reading:
                db.execute(
                    "DELETE FROM uploads WHERE expires<=?", (int(time.time()),)
                )
            result = _dispatch(
                db,
                scope,
                self,
                op,
                args,
                principal,
                profile,
                checked,
            )
            reply = {
                "schema_version": "1",
                "operation": op,
                "ok": True,
                "result": result,
            }
            require(
                len(_json_bytes(reply)) < LIMITS["frame_bytes"],
                "Response too large",
            )
            if reading:
                # End the WAL reader before the short audit append. A
                # concurrent cancellation can commit during file reads.
                db.commit()
                require(
                    scope == self.principals.get(principal),
                    "Scope changed",
                    "denied",
                )
            _audit(db, scope, op, "ok")
            return reply


def _audit(db, scope, op, outcome):
    db.execute(
        "INSERT INTO audit VALUES (?,?,?,?)",
        (int(time.time()), scope.owner if scope else None, op, outcome),
    )
    db.execute("DELETE FROM audit WHERE rowid<=last_insert_rowid()-4096")
