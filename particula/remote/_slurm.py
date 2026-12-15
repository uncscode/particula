"""Private Slurm jobs over SSH, with offline recovery by submission ID."""

import re
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from particula import recipes
from particula.execution.archive import _json_bytes
from particula.remote import (
    _analysis,
    _local,
    _plan,
    _results,
    _slurm_site,
    _ssh,
    _worker_plan,
)
from particula.remote._colab import _exclusive
from particula.remote._records import (
    VERSION,
    ComputeError,
    digest,
    name,
    present,
    read,
    regular,
    require,
    run_entries,
    write,
)

_COMMAND = "python3 -I -B -m particula.remote._slurm_site"
_IDS = {"run_id", "attempt"}
_SWEEPS = {
    "plan-sweep": {"job"},
    "pilot": {"job", "plan_sha256"},
    "extend": {"sweep_id", "attempt", "plan_sha256"},
    "sweep": {"sweep_id"},
}
_REQUIRED = {
    **_SWEEPS,
    **{op: set(fields) - {"profile"} for op, fields in _ssh._SUPPORTED.items()},
    "cancel": _IDS | {"job_id"},
}
_TERMINAL = {"succeeded", "failed", "cancelled"}


def _send(profile, action, **fields):
    message = {"profile": profile, "action": action, **fields}
    require(len(_json_bytes(message)) < 8 * 1024**2, "Oversized Slurm request")
    return _ssh._exchange(profile["alias"], _COMMAND, message)


def _plan_job(root, profile, job, files, code, **fields):
    specs = _plan.bundle(job, files, root)
    require(
        job["resources"]["backend"] != "cuda",
        "Use a GPU profile for trusted Python only",
        "unsupported",
    )
    _worker_plan.capacity(job["resources"], profile)
    resources = job["resources"]
    minutes = (resources["walltime_s"] + 59) // 60
    require(
        minutes * 60 <= profile["walltime_s"],
        "Rounded time exceeds site limit",
        "capacity",
    )
    if job["kind"] == "recipe":
        require(profile["device"] == "CPU", "CPU recipe only", "unsupported")
        workload = _worker_plan._workload(job, files, root, None)
    else:
        workload = _plan._script(job, profile["versions"])
    staged = sum(item["bytes"] for item in specs)
    terms = {
        "schema_version": VERSION,
        "target": "slurm",
        "identity": _plan.identity(root),
        "profile": profile,
        "job": job,
        "request_sha256": digest(job),
        "code_sha256": code,
        "staged_bytes": staged,
        "transfer_bytes": staged,
        "allocation_minutes": minutes,
        "rate_per_hour": None,
        "retention": "external",
        "cleanup": "operator",
        "possible_charges": True,
        "export": "<run_id>/copies/<attempt>",
        **workload,
        **fields,
    }
    return {**terms, "plan_sha256": digest(terms)}


def _proposal(root, profile, args):
    path = Path(args["job"])
    plan = _plan_job(
        root,
        profile,
        read(path),
        path.parent / "files",
        _plan.environment()["code_sha256"],
    )
    if _IDS & args.keys():
        run, status, folder = _load(
            root, profile, args["run_id"], args["attempt"]
        )
        parent = _analysis.remote_binding(
            run, _ssh._inventory(run, status, folder), status, folder
        )
        return _analysis.bind(plan, parent)
    return plan


def _load(root, profile, key, attempt=None):
    run, status, path = _ssh._load(root, key, target="slurm")
    require(
        run["profile"] == profile == status["profile"]
        and (attempt is None or run["attempt"] == attempt),
        "Wrong site or attempt",
        "identity",
    )
    batch = read(root / "batches" / (name(status["name"]) + ".json"))
    index = status["index"]
    require(
        batch["profile"] == profile
        and batch["name"] == status["name"]
        and digest(batch) == status["batch_sha256"]
        and type(index) is int
        and 0 <= index < len(batch["tasks"])
        and batch["tasks"][index] == _slurm_site.task(_ssh._request(run))
        and status["task_id"] == (index if batch["array"] else None),
        "Changed task binding",
        "identity",
    )
    if status["job_id"] is not None:
        task = status["task_id"]
        expected = status["job_id"]
        if task is not None:
            expected = f"{expected}_{task}"
        require(
            status["scheduler_id"] == expected, "Changed task ID", "identity"
        )
    if status["state"] == "succeeded":
        require(
            status["accounting_state"] == "COMPLETED"
            and status["job_id"] is not None
            and digest(status["execution"]) == status["execution_sha256"],
            "Missing Slurm completion",
            "integrity",
        )
        _ssh._inventory(run, status, path)
    return run, status, path


def _reserve(root, batch, index, run, files):
    status = {
        "schema_version": VERSION,
        **_local.reference(run),
        "state": "unknown",
        "phase": "reserved",
        "error": "unknown",
        "owned": False,
        "possible_charges": True,
        "cleanup": "external",
        "profile": run["profile"],
        "remote": _ssh._remote(run),
        "device": run["profile"]["device"],
        "backend": run["backend"],
        "name": batch["name"],
        "index": index,
        "batch_sha256": digest(batch),
        "task_id": index if batch["array"] else None,
        "job_id": None,
    }
    key = run["run_id"]
    with TemporaryDirectory(dir=root) as temp:
        pending = Path(temp) / key
        work = pending / "attempts" / run["attempt"] / "work"
        work.mkdir(parents=True)
        for spec in _plan.bundle(run["job"], files, root):
            shutil.copyfile(regular(files / spec["file"]), work / spec["file"])
        _plan.bundle(run["job"], work, root)
        write(pending / "compute-run.json", run)
        write(work.parent / "status.json", status)
        pending.rename(root / key)
    return status, root / key / "attempts" / run["attempt"]


def _stage(root, batch, requests, reservations, runs):
    profile = batch["profile"]
    _send(
        profile,
        "prepare",
        name=batch["name"],
        batch=batch,
        requests=requests,
        bytes=sum(r["staged_bytes"] + r.get("parent_bytes", 0) for r in runs),
    )
    for run, (status, path) in zip(runs, reservations, strict=True):
        for item in _plan.bundle(run["job"], path / "work", root):
            _ssh._rsync(
                run, item["file"], path / "work" / item["file"], upload=True
            )
        status["phase"] = "submitting"
        write(path / "status.json", status)


def _bind(status, job):
    require(
        isinstance(job, str)
        and bool(re.fullmatch("[1-9][0-9]*", job))
        and status["job_id"] in (None, job),
        "Changed scheduler ID",
        "identity",
    )
    status["job_id"] = job
    task = status["task_id"]
    status["scheduler_id"] = job if task is None else f"{job}_{task}"
    status["provider_handles"] = [status["scheduler_id"]]


def _submit(root, plans, sources, recheck, *, array=False):
    """Reserve every task before any transfer or scheduler mutation."""
    profile = plans[0]["profile"]
    keys = [_local.run_id(plan["job"]["submission_id"]) for plan in plans]
    if any(present(root / key) for key in keys):
        saved = [_load(root, profile, key) for key in keys]
        require(
            all(
                run["plan_sha256"] == plan["plan_sha256"]
                for (run, _, _), plan in zip(saved, plans, strict=True)
            ),
            "Changed submission",
            "conflict",
        )
        return [status for _, status, _ in saved]
    runs = [
        {**plan, "run_id": key, "attempt": uuid4().hex}
        for plan, key in zip(plans, keys, strict=True)
    ]
    requests = [_ssh._request(run) for run in runs]
    batch = {
        "schema_version": VERSION,
        "profile": profile,
        "name": "pc-" + uuid4().hex,
        "tasks": [_slurm_site.task(request) for request in requests],
        "resources": plans[0]["job"]["resources"],
        "array": array,
        "code_sha256": plans[0]["code_sha256"],
    }
    (root / "batches").mkdir(exist_ok=True)
    write(root / "batches" / (batch["name"] + ".json"), batch)
    reservations = [
        _reserve(root, batch, i, run, sources[i]) for i, run in enumerate(runs)
    ]
    entered = False
    try:
        _stage(root, batch, requests, reservations, runs)
        recheck()
        entered = True
        reply = _send(
            profile, "submit", name=batch["name"], batch_sha256=digest(batch)
        )
        for status, path in reservations:
            _bind(status, reply["job_id"])
            status.update(state="queued", phase="submitted", error=None)
            write(path / "status.json", status)
    except (ValueError, OSError, KeyError, TypeError, RecursionError) as error:
        code = error.code if isinstance(error, ComputeError) else "unknown"
        for status, path in reservations:
            if entered:
                status.update(state="unknown", error="unknown", detail=code)
            else:
                status.update(
                    state="failed", error=code, started=False, phase="complete"
                )
            write(path / "status.json", status)
    return [s for s, _ in reservations]


def _contact(run, status, action, cancel=None):
    return _send(
        run["profile"],
        action,
        name=status["name"],
        batch_sha256=status["batch_sha256"],
        index=status["index"],
        task=_slurm_site.task(_ssh._request(run)),
        job_id=status["job_id"],
        cancel=cancel,
    )


def _finish(run, status, path, reply):
    execution = reply["execution"]
    require(
        execution["allocation"]
        == {
            "index": status["index"],
            "job_id": status["job_id"],
            "batch_sha256": status["batch_sha256"],
        },
        "Wrong allocation",
        "identity",
    )
    records = reply["records"]
    if "rejected.json" not in records:
        require(
            execution["environment"]["code_sha256"] == run["code_sha256"]
            and execution["environment"]["versions"]
            == run["profile"]["versions"]
            and (execution["observed"]["gpu"] or "CPU")
            == run["profile"]["device"],
            "Unexpected execution environment",
            "identity",
        )
    if reply["state"] == "failed":
        require(
            "rejected.json" in records
            or records["completion.json"]["exit_status"] != 0,
            "Contradictory completion",
            "unknown",
        )
    status["execution"] = execution
    status["execution_sha256"] = digest(execution)
    status.pop("missing_since", None)
    _ssh._complete(run, status, path, records)


def _refresh(run, status, path, op, args):
    if status["state"] in _TERMINAL:
        require(op != "cancel", "Already finished", "unavailable")
        if "completion_sha256" in status and not present(
            path / "diagnostics.json"
        ):
            try:
                logs = _contact(run, status, "inspect")["records"]
            except (OSError, ValueError, KeyError):
                return status
            _ssh._save_diagnostics(run, status, path, logs)
        return status
    if op == "cancel":
        require(
            status["job_id"] and args["job_id"] == status["scheduler_id"],
            "Confirm the exact scheduler ID",
            "identity",
        )
        status["cancel_requested"] = time.time()
        write(path / "status.json", status)
    try:
        reply = _contact(run, status, op, args.get("job_id"))
        if "job_id" in reply:
            _bind(status, reply["job_id"])
        status.update(
            scheduler_state=reply["scheduler_state"],
            accounting_state=reply.get("accounting_state"),
        )
        state = reply["state"]
        if state == "completed" or "records" in reply:
            _finish(run, status, path, reply)
            return status
        if state == "unknown":
            status["detail"] = reply.get("detail", "awaiting_accounting")
            since = status.setdefault("missing_since", time.time())
            grace = run["profile"]["accounting_grace_s"]
            status.update(
                state="unknown",
                error="unknown",
                phase="accounting_pending"
                if time.time() - since < grace
                else "unknown",
            )
        else:
            status.pop("missing_since", None)
            status.pop("detail", None)
            status.update(
                state=state,
                phase="complete" if state in _TERMINAL else "submitted",
                error="scheduler" if state in _TERMINAL else None,
            )
    except ComputeError as error:
        if op == "cancel" or error.code not in (
            "unknown",
            "transport",
            "integrity",
            "invalid",
            "provider",
        ):
            raise
        status.update(state="unknown", error="unknown", detail=error.code)
    write(path / "status.json", status)
    return status


def _inspect(root, profile, op, args):
    if op == "runs":
        return {
            "runs": [
                _load(root, profile, p.name)[1]
                for p in sorted(run_entries(root))
            ]
            if present(root)
            else []
        }
    key = (
        _local.run_id(args["submission_id"])
        if op == "lookup"
        else args["run_id"]
    )
    run, status, path = _load(root, profile, key, args.get("attempt"))
    if op in ("lookup", "status"):
        return status
    if op in ("reconcile", "cancel"):
        return _refresh(run, status, path, op, args)

    def control(_, action):
        reply = _contact(run, status, action)
        require(
            digest(reply["execution"]) == status["execution_sha256"],
            "Changed allocation evidence",
            "integrity",
        )
        return reply["records"]

    return _ssh._products(run, status, path, op, args, control)


def _job(root, profile, op, args):
    proposal = _proposal(root, profile, args)
    if op in ("plan", "estimate"):
        return proposal
    if op == "validate":
        return _send(
            profile,
            "validate",
            code_sha256=proposal["code_sha256"],
            bytes=proposal["staged_bytes"] + proposal.get("parent_bytes", 0),
        )
    require(
        proposal["plan_sha256"] == args["plan_sha256"],
        "Stale approval",
        "stale_plan",
    )
    require(
        proposal["job"]["kind"] == "recipe" or args.get("trust_script") is True,
        "Review this script",
        "trust_required",
    )

    def recheck():
        require(
            read(Path(args["profile"])) == profile
            and _proposal(root, profile, args) == proposal,
            "Changed plan",
            "stale_plan",
        )

    with _exclusive(root):
        return _submit(
            root, [proposal], [Path(args["job"]).parent / "files"], recheck
        )[0]


def dispatch(base: Path, operation: str, args: dict) -> dict:
    """Run one Slurm operation with a private, persistent client store."""
    require(
        operation in _REQUIRED, "Unsupported Slurm operation", "unsupported"
    )
    required = _REQUIRED[operation]
    if operation not in ("capabilities", "operations"):
        required = required | {"profile"}
    optional = {
        "submit": {"trust_script"},
        "analyze": {"trust_script"},
        "validate": _IDS,
        "plan": _IDS,
        "estimate": _IDS,
        **_results.OPTIONS,
    }
    require(
        required <= args.keys() <= required | optional.get(operation, set())
        and (
            operation == "extend"
            or not _IDS & args.keys()
            or _IDS <= args.keys()
        ),
        "Invalid Slurm arguments",
    )
    if "attempt" in args:
        name(args["attempt"])
    if operation == "capabilities":
        return {
            "target": "slurm",
            "supported": list(_REQUIRED),
            "unsupported": [
                "upload",
                "queue",
                "sessions",
                "retry",
                "release",
                "serve",
                "drain",
                "resolve",
            ],
            "enforced_limits": ["child_walltime_s", "site_profile_limits"],
            "advisory": ["confirm_allocation_policy_with_site"],
            "recipe_backends": _plan.BACKENDS.copy(),
            "script_backend": "python",
            "devices": [
                "CPU",
                "site-approved single NVIDIA GPU (scripts only)",
            ],
            "explicit_trust_required": True,
            "qualified": False,
            "detached": True,
            "isolation": False,
            "network_transfer": True,
            "storage": "external",
            "ownership": "external",
            "possible_charges": True,
            "scheduler": "slurm",
        }
    if operation == "operations":
        return {
            "catalog": recipes.operation_catalog(),
            "simulation": recipes.simulation_schema(),
            "sweep": recipes.sweep_schema(),
        }
    root = base / "slurm"
    _plan.check_store(root)
    profile = _slurm_site.terms(read(Path(args["profile"])))
    if operation in _SWEEPS:
        from particula.remote import _slurm_sweep

        return _slurm_sweep.dispatch(root, profile, operation, args)
    if "job" in required:
        return _job(root, profile, operation, args)
    if operation in ("cancel", "reconcile", "fetch", "persist"):
        with _exclusive(root):
            return _inspect(root, profile, operation, args)
    return _inspect(root, profile, operation, args)
