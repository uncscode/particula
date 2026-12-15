"""Public operation adapter for one private, explicitly selected worker."""

import os
from pathlib import Path

from particula import recipes
from particula.remote import _dispatcher, _ensemble, _plan, _queue, _results
from particula.remote import _worker_plan as plans
from particula.remote._records import name, present, read, regular, require

_IDS = {"run_id", "attempt"}
_SWEEPS = {
    "plan-sweep": {"job"},
    "pilot": {"job", "plan_sha256"},
    "extend": {"sweep_id", "attempt", "plan_sha256"},
    "sweep": {"sweep_id"},
}
_REQUIRED = {
    **_SWEEPS,
    "capabilities": set(),
    "operations": set(),
    "plan": {"job"},
    "estimate": {"job"},
    "submit": {"job", "plan_sha256"},
    "analyze": _IDS | {"job", "plan_sha256"},
    "lookup": {"submission_id"},
    "runs": set(),
    "queue": set(),
    "drain": set(),
    "serve": set(),
    "retry": _IDS | {"submission_id", "plan_sha256"},
    "resolve": _IDS | {"reason"},
    "persist": _IDS | {"to"},
    **{
        op: _IDS
        for op in ("status", "reconcile", "cancel", "outputs", "fetch", "logs")
    },
}
_EXTRA = {
    "plan": _IDS,
    "estimate": _IDS,
    "submit": {"trust_script"},
    "retry": {"trust_script"},
    "logs": {"limit"},
    "fetch": {"only", "overwrite"},
    "persist": {"only", "expires_unix"},
}


def _submit(root, op, args, profile):
    path = Path(args["job"])
    job = read(path)
    files = path.parent / "files"
    parent = None
    if _IDS & args.keys():
        with _queue.connect(root, profile) as db:
            parent = plans.parent_binding(
                db, root, args["run_id"], args["attempt"]
            )
    plan = plans.resolve(job, files, root, profile, parent)
    if op in ("plan", "estimate"):
        return plan
    _approval(plan, args)
    with (
        _queue.admissions() as reserve,
        _queue.connect(root, profile, create=True) as db,
    ):
        plans.stage(root, files, plan)
        row = reserve(db, plan)
        plans.publish_run(root, plan, row)
        return _queue.describe(db, row, profile)


def _approval(plan, args):
    require(
        args["plan_sha256"] == plan["plan_sha256"],
        "Stale worker approval",
        "stale_plan",
    )
    require(
        plan["job"]["kind"] != "script" or args.get("trust_script") is True,
        "Explicit script trust required",
        "trust_required",
    )


def _logs(path, limit):
    require(type(limit) is int and 1 <= limit <= 65536, "Invalid log limit")
    if not present(path / "log.txt"):
        return {"tail": "", "truncated": False}
    with regular(path / "log.txt").open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - limit))
        tail = stream.read(limit).decode("utf-8", "replace")
    # Logs are untrusted even for reviewed scripts. Return printable lines.
    lines = [
        (
            "[redacted]"
            if _plan._SECRET.search(line)
            else "".join(c for c in line if c.isprintable())
        )
        for line in tail.splitlines()
    ]
    sanitized = "\n".join(lines).encode()
    return {
        "tail": sanitized[-limit:].decode("utf-8", "ignore"),
        "truncated": max(size, len(sanitized)) > limit,
    }


def _inspect(db, root, row, op, args):
    path = plans.folder(root, row)
    if op == "logs":
        return {
            "run_id": row["run_id"],
            "attempt": row["attempt"],
            **_logs(path, args.get("limit", 4096)),
        }
    manifest = plans.verify(root, row)
    if op == "outputs":
        return {
            **manifest,
            "receipt": read(path / "receipt.json"),
            "locations": _results.locations(path, manifest, "local_verified"),
        }
    return _results.transfer(
        path,
        manifest,
        "local_verified",
        _results.local_source(path / "work"),
        args,
    )


def _attempt(db, root, op, args, profile):
    row = _queue.get(db, args["run_id"], args["attempt"])
    if op == "cancel":
        row = _queue.cancel(db, row)
    elif op == "retry":
        plan = plans.stored(root, row)
        _approval(plan, args)
        _plan._public(name(args["submission_id"]))
        row = _queue.admit(
            db,
            plan,
            key=args["submission_id"],
            previous=row,
            verify_retry=lambda: plans.verify_retry(db, root, plan),
        )
    elif op in ("resolve", "reconcile"):
        if op == "resolve":
            _plan._public(name(args["reason"]))
            require(row["state"] == "unknown", "Expected a quarantined attempt")
        if row["state"] in _queue.ACTIVE:
            _dispatcher.reconcile(
                db, root, profile, row, reason=args.get("reason")
            )
            row = _queue.get(db, row["run_id"], row["attempt"])
    elif op != "status":
        return _inspect(db, root, row, op, args)
    if row["state"] == "succeeded":
        plans.verify(root, row)
    return _queue.describe(db, row, profile)


def _discovery(root, op, args):
    if op == "operations":
        return {
            "catalog": recipes.operation_catalog(),
            "simulation": recipes.simulation_schema(),
            "analyses": recipes.analysis_catalog(),
            "sweep": recipes.sweep_schema(),
        }
    return {
        "target": "worker",
        "identity": _queue.endpoint(root),
        "supported": list(_REQUIRED),
        "unsupported": ["validate", "upload", "sessions", "release"],
        "isolation": False,
        "explicit_trust_required": True,
        "network_transfer": False,
        "possible_charges": True,
        "enforced_limits": [
            "reserved_cpus",
            "reserved_memory_mib",
            "managed_gpu",
            "child_walltime_s",
        ],
        "detached": True,
        "scheduler": "private-sqlite",
        "exclusive_managed_gpus": True,
        "unmanaged_activity": "uncontrolled",
        "machine": "externally owned",
        "script_environment": _plan.pins(),
        "script_backends": ["python", "cuda"],
        "recipe_backends": _plan.BACKENDS.copy(),
        "retention": "manual",
        "limits": _queue.policy(root, Path(args["profile"]))
        if "profile" in args
        else None,
    }


def dispatch(base: Path, op: str, args: dict) -> dict:
    """Plan offline, enqueue once or act on one exact worker attempt."""
    root = base / "worker"
    require(op in _REQUIRED, "Unsupported worker operation", "unsupported")
    required = _REQUIRED[op]
    if op not in ("capabilities", "operations"):
        required = required | {"profile"}
    require(
        required
        <= args.keys()
        <= required | _EXTRA.get(op, set()) | {"profile"},
        "Invalid worker arguments",
    )
    if op in ("capabilities", "operations"):
        return _discovery(root, op, args)
    profile = _queue.policy(root, Path(args["profile"]))
    if op in _SWEEPS:
        return _ensemble.dispatch(root, profile, op, args)
    if "job" in args:
        return _submit(root, op, args, profile)
    with _queue.connect(root, profile, create=op in ("serve", "drain")) as db:
        if op in ("serve", "drain"):
            return _dispatcher.dispatch(db, root, profile, serve=op == "serve")
        if op in ("runs", "queue"):
            rows = db.execute("SELECT * FROM jobs ORDER BY seq").fetchall()
            return {
                "attempts": [
                    _queue.describe(db, dict(row), profile)
                    for row in rows
                    if op == "runs" or row["state"] not in _queue.TERMINAL
                ]
            }
        if op == "lookup":
            row = _queue.lookup(db, args["submission_id"])
            result = _queue.describe(db, row, profile)
            result["attempts"] = [
                r[0]
                for r in db.execute(
                    "SELECT attempt FROM jobs WHERE run_id=? ORDER BY seq",
                    (row["run_id"],),
                )
            ]
            return result
        return _attempt(db, root, op, args, profile)
