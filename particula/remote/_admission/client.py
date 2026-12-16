"""Local loopback client for the restricted SSH command, with no SSH access."""

import base64
import io
import sqlite3
from contextlib import closing
from pathlib import Path

from particula.execution.archive import _json_bytes, _json_load
from particula.remote._admission import isolation, products, scheduler, storage
from particula.remote._admission.contract import (
    APPROVAL,
    ATTEMPT,
    COMMAND,
    LIMITS,
    identifier,
    integer,
    plan,
    sha,
    sources,
)
from particula.remote._admission.parser import estimate
from particula.remote._admission.service import RestrictedCommand
from particula.remote._admission.storage import Scope
from particula.remote._plan import check_store, identity
from particula.remote._records import (
    ComputeError,
    digest,
    directory,
    exact,
    name,
    regular,
    require,
)

_OWNER = "fixture"
_OPTIONS = {
    "capabilities": (),
    "operations": (),
    "plan": ("job",),
    "estimate": ("job",),
    "validate": ("job",),
    "upload": APPROVAL,
    "submit": APPROVAL,
    "analyze": APPROVAL,
    "runs": (),
    "artifacts": (),
    "lookup": ("submission_id",),
    "cancel": ATTEMPT,
    "status": ATTEMPT,
    "logs": (*ATTEMPT, "limit"),
    "outputs": ATTEMPT,
    "fetch": (*ATTEMPT, "only"),
}


def _request(command, op, **args):
    request = {"schema_version": "1", "operation": op, "args": args}
    output = io.BytesIO()
    command.serve(
        "fixture-channel",
        COMMAND,
        io.BytesIO(_json_bytes(request) + b"\n"),
        output,
    )
    response = output.getvalue()
    require(len(response) <= LIMITS["frame_bytes"], "Oversized response")
    reply = _json_load(response)
    require(
        reply["schema_version"] == "1" and reply["operation"] == op,
        "Mismatched response",
    )
    if not reply["ok"]:
        raise ComputeError(reply["error"]["code"], "Command refused")
    return reply["result"]


def _read(path, limit):
    with regular(path).open("rb") as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit, "Oversized file")
    return data


def _bundle(root, endpoint, path, profile=None):
    job = _json_load(_read(path, LIMITS["document_bytes"]).decode("utf8"))
    folder = directory(path.parent / "files")
    check_store(root, folder)
    paths = {}
    for role, spec in sources(job).items():
        exact(spec, "file", "type", "sha256", "bytes")
        filename = name(spec.pop("file"))
        require(
            filename.endswith(".aerosol" if role == "aerosol" else ".json"),
            "Incorrect file type",
        )
        paths[role] = folder / filename
    require(set(folder.iterdir()) == set(paths.values()), "Unexpected files")
    approved = plan(endpoint, _OWNER, job, profile)
    content = {}
    for role, spec in sources(job).items():
        data = _read(paths[role], spec["bytes"])
        require(
            len(data) == spec["bytes"] and sha(data) == spec["sha256"],
            "Local bytes changed",
            "input_changed",
        )
        content[role] = data
    return approved, content


def _upload(command, approval, role, data):
    start = _request(command, "begin", **approval, role=role)
    upload = start["upload_id"]
    identifier(upload)
    offset = start["offset"]
    integer(offset, len(data), 0)
    while offset < len(data):
        chunk = data[offset : offset + LIMITS["chunk_bytes"]]
        result = _request(
            command,
            "chunk",
            upload_id=upload,
            offset=offset,
            data=base64.b64encode(chunk).decode(),
        )
        offset += len(chunk)
        require(result["offset"] == offset, "Upload offset changed")
    artifact = _request(command, "finish", upload_id=upload)
    identifier(artifact["artifact_id"])
    require(artifact["sha256"] == sha(data), "Corrupt transfer")
    return artifact["artifact_id"]


def _key(approved):
    return (
        approved["endpoint"],
        approved["owner"],
        approved["job"]["submission_id"],
    )


def _record(db, key):
    row = db.execute(
        """SELECT body FROM requests
           WHERE endpoint=? AND owner=? AND submission=?""",
        key,
    ).fetchone()
    return _json_load(row[0]) if row else None


def _ledger(path, isolated):
    return closing(
        sqlite3.connect(path, timeout=storage.BUSY_SECONDS if isolated else 5)
    )


def _reserve(path, approved):
    """Commit the plan and release the write lock before the first frame."""
    key = _key(approved)
    with _ledger(path, approved["execution"]) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS requests(
            endpoint TEXT, owner TEXT, submission TEXT, body BLOB,
            PRIMARY KEY(endpoint,owner,submission))""")
        db.execute(
            "INSERT OR IGNORE INTO requests VALUES (?,?,?,?)",
            (*key, _json_bytes({"plan": approved})),
        )
        saved = _record(db, key)
        require(saved["plan"] == approved, "Changed submission", "conflict")


def _require_complete(saved):
    require(
        saved is not None and "bindings" in saved and "request_sha256" in saved,
        "Upload approved inputs first",
        "not_found",
    )


def _request_record(path, approved, bindings=None):
    """Finalize only a matching pending plan, or read a completed request."""
    key = _key(approved)
    require(path.exists(), "Upload approved inputs first", "not_found")
    with _ledger(path, approved["execution"]) as db, db:
        if bindings is not None:
            record = {
                "plan": approved,
                "bindings": bindings,
                "request_sha256": digest([approved["plan_sha256"], bindings]),
            }
            # Compare and swap the canonical plan-only record. Concurrent
            # retries can observe a completed request but never overwrite it.
            db.execute(
                """UPDATE requests SET body=?
                   WHERE endpoint=? AND owner=? AND submission=? AND body=?""",
                (_json_bytes(record), *key, _json_bytes({"plan": approved})),
            )
        saved = _record(db, key)
        _require_complete(saved)
        require(
            saved["plan"] == approved and (bindings is None or saved == record),
            "Changed submission",
            "conflict",
        )
        return saved


def _lookup(path, endpoint, submission, result, isolated):
    key = (endpoint, _OWNER, submission)
    with _ledger(path, isolated) as db:
        saved = _record(db, key)
    require(saved is not None, "Unknown local request", "identity")
    _require_complete(saved)
    _check_runs(result, saved["plan"], saved)
    return result


def _job(command, path, op, approved, content, args):
    job = approved["job"]
    if op == "validate":
        remote = _request(command, "validate", job=job)
        require(remote == approved, "Different endpoint or policy", "identity")
        return remote
    require(
        approved["plan_sha256"] == args["plan_sha256"],
        "Approval changed",
        "stale_plan",
    )
    approval = {"job": job, "plan_sha256": args["plan_sha256"]}
    if op == "upload":
        # A metadata-only validation returns the same approval digest.
        # Check all bound bytes before reserving the ID or sending a frame.
        estimate(job, content)
        _reserve(path, approved)
        bindings = {
            role: _upload(command, approval, role, data)
            for role, data in content.items()
        }
        return _request_record(path, approved, bindings)
    saved = _request_record(path, approved)
    result = _request(
        command,
        op,
        **approval,
        bindings=saved["bindings"],
        request_sha256=saved["request_sha256"],
    )
    _check_runs(result, approved, saved)
    return result


def _check_runs(result, approved, saved):
    require(
        result["runs"]
        and all(
            run["endpoint"] == approved["endpoint"]
            and run["owner"] == _OWNER
            and run["submission_id"] == approved["job"]["submission_id"]
            and run["plan_sha256"] == approved["plan_sha256"]
            and run["request_sha256"] == saved["request_sha256"]
            for run in result["runs"]
        ),
        "Reservation changed",
        "identity",
    )


def _download(command, ref, item, scientific):
    exact(item, "artifact_id", "name", "type", "sha256", "bytes")
    identifier(item["artifact_id"])
    if command.isolated:
        require(item["type"] == products.TYPES[item["name"]], "Unexpected type")
        integer(item["bytes"], isolation.SCRATCH)
    else:
        require(item["type"] == "synthetic-json-v1", "Unexpected output type")
        integer(item["bytes"], LIMITS["document_bytes"])
    data = bytearray()
    while len(data) < item["bytes"]:
        part = _request(
            command,
            "fetch",
            **ref,
            artifact_id=item["artifact_id"],
            sha256=item["sha256"],
            offset=len(data),
        )
        frame = base64.b64decode(part["data"], validate=True)
        integer(
            len(frame), min(LIMITS["chunk_bytes"], item["bytes"] - len(data))
        )
        require(part["offset"] == len(data), "Download offset changed")
        data.extend(frame)
    require(sha(data) == item["sha256"], "Corrupt download", "input_changed")
    if command.isolated:
        return {**item, "data": base64.b64encode(data).decode()}
    marker = _json_load(data)
    require(
        marker
        == {
            **ref,
            "synthetic": True,
            "execution": False,
            "name": item["name"],
            "scientific_sha256": scientific,
        },
        "Unexpected marker",
    )
    return marker


def _fetch(command, run_id, attempt, only):
    ref = {"run_id": run_id, "attempt": attempt}
    status = _request(command, "status", **ref)
    report = _request(command, "outputs", **ref)
    files = report["files"]
    if command.isolated:
        require(
            status["state"] == "succeeded"
            and status["endpoint"] == command.endpoint
            and status["owner"] == _OWNER
            and all(status[k] == v for k, v in ref.items())
            and digest(status["receipt"])
            == digest(products.receipt(status, files)),
            "Invalid receipt",
            "integrity",
        )
    require(
        digest(files) == report["manifest_sha256"] == status["manifest_sha256"]
        and [f["name"] for f in files] == status["outputs"],
        "Corrupt manifest",
        "input_changed",
    )
    require(
        isinstance(only, list)
        and 0 < len(only) == len(set(only))
        and set(only) <= set(status["outputs"]),
        "Select named outputs",
    )
    return {
        "verified": [
            _download(command, ref, item, status["case"]["scientific_sha256"])
            for item in files
            if item["name"] in only
        ]
    }


def dispatch(root: Path, op: str, args: dict, *, isolated=False):
    """Use a single synthetic identity and local store, never a host profile."""
    options = {**_OPTIONS, "drain": ()} if isolated else _OPTIONS
    require(op in options, "Unavailable on the offline fixture", "unsupported")
    if op == "logs":
        args.setdefault("limit", LIMITS["log_bytes"])
    exact(args, *options[op])
    check_store(root)
    target = "shared-local" if isolated else "shared-test"
    endpoint = (
        "isolated-" + digest(identity(root))
        if isolated
        else "fixture-" + digest(str(root))
    )
    if "job" in args:
        approved, content = _bundle(
            root,
            endpoint,
            Path(args["job"]),
            isolation.policy() if isolated else None,
        )
        if op in ("plan", "estimate"):
            return {
                **approved,
                "cases": estimate(approved["job"], content, isolated),
            }
    folder = root / target
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory(folder)
    try:
        command = RestrictedCommand(
            folder / "service.sqlite",
            endpoint,
            {"fixture-channel": Scope(_OWNER)},
            isolated=isolated,
        )
        if op == "drain":
            return scheduler.drain(command)
        if "job" in args:
            return _job(
                command, folder / "client.sqlite", op, approved, content, args
            )
        if op == "fetch":
            return _fetch(command, **args)
        result = _request(command, op, **args)
        if op == "lookup":
            return _lookup(
                folder / "client.sqlite",
                endpoint,
                args["submission_id"],
                result,
                isolated,
            )
        if op == "capabilities":
            return {
                **result,
                "wire": result["supported"],
                "supported": list(options),
                "target": target,
                "network_transfer": False,
                "unsupported": [
                    "retry",
                    "queue",
                    "sessions",
                    "reconcile",
                    "persist",
                    "release",
                    "serve",
                    *([] if isolated else ["drain"]),
                    "pilot",
                    "extend",
                ],
            }
        return result
    except sqlite3.Error as error:
        raise _store_error(error, isolated) from error


def _store_error(error, isolated):
    if isolated and storage.busy(error):
        return ComputeError("busy", "Store busy. Check status before retry.")
    return ComputeError("local_io", "Fixture store unavailable")
