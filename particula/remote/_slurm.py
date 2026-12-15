"""Private Slurm jobs over SSH, with offline recovery by submission ID."""

import os
import re
import shutil
import time
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from particula import recipes
from particula.execution.archive import _json_bytes
from particula.remote import (
    _analysis,
    _evidence,
    _local,
    _plan,
    _results,
    _slurm_scheduler,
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
    minutes = _slurm_scheduler.allocation_minutes(resources, profile)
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
        "startup_finalization_s": _slurm_scheduler.STARTUP_FINALIZATION_S,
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
    if profile is None:
        # Listing validates each stored binding before filtering by profile.
        profile = _slurm_site.terms(run["profile"])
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
        and (
            type(status["task_id"]) is int and status["task_id"] == index
            if batch["array"]
            else status["task_id"] is None
        ),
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
    if {"completion_sha256", "manifest_sha256"} & status.keys() or status[
        "state"
    ] == "succeeded":
        try:
            status = _cached(run, status, path)
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            RecursionError,
        ) as error:
            code = "local_io" if isinstance(error, OSError) else "integrity"
            if status["state"] in _TERMINAL:
                raise ComputeError(
                    code, "Cannot verify Slurm completion"
                ) from error
            status.update(
                state="unknown",
                phase="unknown",
                error="unknown",
                detail=code,
            )
    return run, status, path


def _initial(batch, index, run):
    return {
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


def _reserve(root, batch, index, run, files):
    status = _initial(batch, index, run)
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


def _pending(root, run):
    return root / "sweeps" / name(run["sweep_id"]) / "array.pending.json"


def _stage(root, batch, requests, reservations, runs):
    profile = batch["profile"]
    if batch["array"]:
        # Consume the local-only proof before the first possible SSH call.
        # Losing the connection from here on must never permit another stage.
        pending = _pending(root, runs[0])
        pending.rename(pending.with_name("array.claimed.json"))
        descriptor = os.open(pending.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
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


def _batch(root, plans, keys, pending, approval, journal):
    """Pin all attempts before publishing even the first array child."""
    batches = root / "batches"
    original = None
    if journal is not None:
        label = name(journal["name"])
        original = read(batches / (label + ".json"))
        require(
            journal["approval"] == approval
            and journal["batch_sha256"] == digest(original)
            and len(original["tasks"]) == len(keys),
            "Changed array reservation",
            "identity",
        )
        attempts = [name(row["attempt"]) for row in original["tasks"]]
    else:
        label = "pc-" + uuid4().hex
        attempts = [uuid4().hex for _ in keys]
    runs = [
        {**plan, "run_id": key, "attempt": attempt}
        for plan, key, attempt in zip(plans, keys, attempts, strict=True)
    ]
    requests = [_ssh._request(run) for run in runs]
    batch = {
        "schema_version": VERSION,
        "profile": plans[0]["profile"],
        "name": label,
        "tasks": [_slurm_site.task(request) for request in requests],
        "resources": plans[0]["job"]["resources"],
        "allocation_minutes": plans[0]["allocation_minutes"],
        "array": pending is not None,
        "code_sha256": plans[0]["code_sha256"],
    }
    if original is not None:
        require(digest(batch) == digest(original), "Changed array", "identity")
    else:
        batches.mkdir(exist_ok=True)
        write(batches / (label + ".json"), batch)
        if pending is not None:
            write(
                pending,
                {
                    "approval": approval,
                    "name": label,
                    "batch_sha256": digest(batch),
                },
            )
    return runs, requests, batch


def _submit(root, plans, sources, recheck, *, approval=None):
    """Reserve every task under the store lock before any remote contact."""
    profile = plans[0]["profile"]
    keys = [_local.run_id(plan["job"]["submission_id"]) for plan in plans]
    existing = [present(root / key) for key in keys]
    pending = _pending(root, plans[0]) if approval is not None else None
    claimed = pending is not None and present(
        pending.with_name("array.claimed.json")
    )
    journal = (
        read(pending) if pending is not None and present(pending) else None
    )
    require(not (journal and claimed), "Conflicting array records", "identity")
    if journal is None and (any(existing) or claimed):
        require(
            all(existing), "Incomplete array without local proof", "conflict"
        )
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

    # Planning ran before lock acquisition. Replays above require no new
    # authorization. Recheck before consuming IDs for any new work.
    recheck()
    runs, requests, batch = _batch(
        root, plans, keys, pending, approval, journal
    )
    reservations = []
    for i, run in enumerate(runs):
        if existing[i]:
            saved_run, status, path = _load(root, profile, keys[i])
            require(
                saved_run == run and status == _initial(batch, i, run),
                "Array task already advanced",
                "conflict",
            )
            _plan.bundle(run["job"], path / "work", root)
            reservations.append((status, path))
        else:
            reservations.append(_reserve(root, batch, i, run, sources[i]))
    if pending is not None:
        require(
            read(pending)
            == {
                "schema_version": VERSION,
                "approval": approval,
                "name": batch["name"],
                "batch_sha256": digest(batch),
            },
            "Changed array reservation",
            "identity",
        )
    entered = False
    try:
        recheck()
        _stage(root, batch, requests, reservations, runs)
        recheck()
        entered = True
        reply = _send(
            profile, "submit", name=batch["name"], batch_sha256=digest(batch)
        )
        for status, _ in reservations:
            _bind(status, reply["job_id"])
            status.update(state="queued", phase="submitted", error=None)
    except (ValueError, OSError, KeyError, TypeError, RecursionError) as error:
        if pending is not None and present(pending):
            raise
        code = _submission_code(error)
        for status, _ in reservations:
            if entered:
                status.update(state="unknown", error="unknown", detail=code)
            else:
                status.update(
                    state="failed", error=code, started=False, phase="complete"
                )
    return [_publish(status, path) for status, path in reservations]


def _submission_code(error):
    if isinstance(error, ComputeError):
        return error.code
    return "local_io" if isinstance(error, OSError) else "invalid"


def _publish(status, path):
    """Retry only the local status write. Keep the authoritative reply."""
    try:
        write(path / "status.json", status)
    except OSError:
        with suppress(OSError):
            write(path / "status.json", status)
        # This warning belongs to this response, not the durable outcome.
        return {**status, "status_error": "local_io"}
    return status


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
        pinned="completion_sha256" in status,
    )


def _execution(run, status, execution, *, rejected=False):
    """Validate the actual allocation, including when reopening local proof."""
    profile = run["profile"]
    job = status["job_id"]
    expected = {
        "index": status["index"],
        "job_id": job,
        "batch_sha256": status["batch_sha256"],
    }
    require(
        isinstance(job, str)
        and bool(re.fullmatch("[1-9][0-9]*", job))
        and isinstance(execution, dict)
        and digest(execution.get("allocation")) == digest(expected)
        and (
            "execution_sha256" not in status
            or status["execution_sha256"] == digest(execution)
        ),
        "Wrong allocation",
        "integrity",
    )
    if rejected:
        # A refusal can itself be caused by insufficient resources or drift.
        return
    env = execution.get("environment")
    observed = execution.get("observed")
    limits = run["job"]["resources"]
    require(
        _slurm_site.matches_resources(execution.get("slurm"), limits)
        and isinstance(execution.get("node"), str)
        and execution["node"].strip()
        and isinstance(env, dict)
        and isinstance(observed, dict)
        and env.get("code_sha256") == run["code_sha256"]
        and env.get("versions") == profile["versions"]
        and env.get("system") == observed.get("system") == "Linux"
        and isinstance(env.get("architecture"), str)
        and env["architecture"].strip()
        and env["architecture"] == observed.get("architecture")
        and isinstance(env.get("executable"), str)
        and Path(env["executable"]).is_absolute()
        and observed.get("python") == profile["versions"]["python"]
        and isinstance(observed.get("abi"), str)
        and observed["abi"].strip()
        and all(
            type(observed.get(k)) is int and observed[k] >= limits[k]
            for k in ("cpus", "memory_mib")
        )
        and "gpu" in observed
        and observed["gpu"]
        == (None if profile["device"] == "CPU" else profile["device"])
        and status["device"] == profile["device"]
        and status["backend"] == run["backend"],
        "Unexpected allocation evidence",
        "integrity",
    )


def _outcome(status, succeeded):
    final = status.get("accounting_state")
    require(
        status.get("scheduler_state") == final
        and (
            final == "COMPLETED"
            if succeeded
            else final in _slurm_scheduler._FAILED
        ),
        "Contradictory Slurm completion",
        "integrity",
    )


def _cached(run, status, path):
    """Recover only a pinned terminal reply, without writing or polling."""
    require(
        "execution_sha256" in status and "completion_sha256" in status,
        "Missing completion pins",
        "integrity",
    )
    _execution(run, status, status["execution"])
    if "start_sha256" in status:
        require(
            digest(read(path / "start.json")) == status["start_sha256"],
            "Changed start record",
            "integrity",
        )
    checked = _ssh._terminal(run, status, path)
    succeeded = checked["state"] == "succeeded"
    _outcome(status, succeeded)
    require(
        (status["state"] not in _TERMINAL or status == checked)
        and (not succeeded or "manifest_sha256" in status)
        and succeeded == (checked["exit_status"] == 0)
        and status.get("started") is not False,
        "Changed completion",
        "integrity",
    )
    return checked


def _start_digest(run, completion):
    """Derive a comparison value from a completion matching the saved hash."""
    require(
        type(completion.get("started_at")) in (int, float),
        "Invalid worker start time",
        "integrity",
    )
    return digest(
        {
            "schema_version": VERSION,
            **_evidence.identifiers(run),
            "started_at": completion["started_at"],
        }
    )


def _finish(run, status, path, reply):
    records = reply.get("records")
    require(isinstance(records, dict), "Invalid outcome", "integrity")
    rejected = "rejected.json" in records
    completion = records.get("completion.json")
    if not rejected:
        require(
            isinstance(completion, dict)
            and completion.get("schema_version") == VERSION
            and type(completion.get("exit_status")) is int
            and type(completion.get("timeout")) is bool,
            "Invalid worker completion",
            "integrity",
        )
    if "completion_sha256" in status:
        # Compare the received proof before reading any local worker files.
        # A refusal or a new outcome cannot replace a pinned completion.
        require(
            not rejected and digest(completion) == status["completion_sha256"],
            "Changed worker completion",
            "integrity",
        )
    execution = reply.get("execution")
    _execution(run, status, execution, rejected=rejected)
    succeeded = not rejected and completion["exit_status"] == 0
    _outcome(status, succeeded)
    require(
        (reply["state"] == "completed") == succeeded
        and (not succeeded or not completion["timeout"]),
        "Contradictory completion",
        "integrity",
    )
    # Preliminary products from a failed child may appear in the site's
    # partial evidence, never in the worker outcome we publish locally.
    for key in ("outputs.json", "receipt.json"):
        require(
            isinstance(records.get(key), dict)
            and records[key].get("schema_version") == VERSION
            if succeeded
            else key not in records,
            "Invalid worker product records",
            "integrity",
        )
    # Keep the allocation and grace period provisional until the worker's
    # full outcome (including a possible refusal) passes verification.
    candidate = status.copy()
    if not rejected:
        # Publication supplies a default version. Hash only a start that
        # already carries its version on the wire.
        require(
            isinstance(records.get("start.json"), dict)
            and records["start.json"].get("schema_version") == VERSION,
            "Invalid worker start",
            "integrity",
        )
        start = digest(records["start.json"])
        if "completion_sha256" in status:
            expected = (
                status["start_sha256"]
                if "start_sha256" in status
                else _start_digest(run, completion)
            )
            require(
                expected == start,
                "Changed worker start",
                "integrity",
            )
            if succeeded:
                require(
                    status.get("manifest_sha256")
                    == digest(records["outputs.json"]),
                    "Missing or changed inventory pin",
                    "integrity",
                )
        candidate["start_sha256"] = start
    candidate["execution"] = execution
    candidate["execution_sha256"] = digest(execution)
    candidate.pop("missing_since", None)
    try:
        _ssh._complete(run, candidate, path, records)
    except ComputeError:
        # _complete pins verified hashes before copying individual records.
        # Keep those pins if a conflicting local copy interrupts publication.
        if (
            "completion_sha256" in candidate
            and "completion_sha256" not in status
        ):
            status.update(candidate)
            status.pop("missing_since", None)
        raise
    return candidate


def _settle(run, status, path):
    """Persist a recovered outcome before any optional log refresh."""
    if read(path / "status.json")["state"] not in _TERMINAL:
        write(path / "status.json", status)
        return status
    if "completion_sha256" in status and not present(path / "diagnostics.json"):
        try:
            logs = _contact(run, status, "inspect")["records"]
        except (OSError, ValueError, KeyError):
            return status
        _ssh._save_diagnostics(run, status, path, logs)
    return status


def _valid_hash(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def _local_start_digest(run, path, checksum):
    """Compare pre-release starts without publishing a speculative hash."""
    source = path / "completion.json"
    try:
        if not present(source):
            return None
        completion = read(source)
    except OSError:
        return None
    except (ValueError, RecursionError) as error:
        raise ComputeError("integrity", "Invalid local completion") from error
    require(
        digest(completion) == checksum, "Changed local completion", "integrity"
    )
    return _start_digest(run, completion)


def _check_available(run, status, path, hashes):
    """Partial evidence can contradict a pin, never establish a new one."""
    expected = {
        "allocation.json": status.get("execution_sha256"),
        "completion.json": status.get("completion_sha256"),
        "start_identifiers": digest(_evidence.identifiers(run)),
    }
    if "start_sha256" in status:
        expected["start.json"] = status["start_sha256"]
    if "manifest_sha256" in status:
        expected["outputs.json"] = status["manifest_sha256"]
    require(
        isinstance(hashes, dict)
        and all(_valid_hash(value) for value in expected.values())
        and ("start.json" not in hashes or _valid_hash(hashes["start.json"])),
        "Invalid task evidence",
        "integrity",
    )
    if "start.json" in hashes and "start.json" not in expected:
        start = _local_start_digest(run, path, expected["completion.json"])
        if start is not None:
            expected["start.json"] = start
    if "outputs.json" in expected:
        expected["receipt.json"] = digest(
            _evidence.receipt_for_manifest(run, expected["outputs.json"])
        )
    # Earlier v1 records need full validation to establish their start.
    # A nonzero worker exit pins no products, even if the child wrote a
    # preliminary inventory and receipt before the final checks failed.
    require(
        "rejected.json" not in hashes
        and all(
            key not in hashes or hashes[key] == value
            for key, value in expected.items()
        ),
        "Conflicting task evidence",
        "integrity",
    )


def _observe(run, status, path, reply):
    """Ignore expired history for pinned records, but honor fresh conflicts."""
    if "job_id" in reply:
        _bind(status, reply["job_id"])
    require(
        reply.get("detail") != "identity",
        "Slurm job or task identity conflict",
        "identity",
    )
    active = reply["scheduler_state"]
    final = reply.get("accounting_state")
    pinned = "completion_sha256" in status
    if pinned:
        _check_available(run, status, path, reply.get("available", {}))
    # A failed local read and an empty query say nothing about the prior
    # accounting result. Leave the original pins available on the next read.
    if (
        pinned
        and "records" not in reply
        and reply.get("detail")
        in (None, "scheduler_unavailable", "evidence_unavailable")
        and active in (None, status.get("scheduler_state"))
        and final in (None, status.get("accounting_state"))
    ):
        return False
    status.update(
        scheduler_state=active, accounting_state=final, phase="unknown"
    )
    # A new result must agree with the pinned execution, completion and
    # inventory in _finish. Never replace those records with queue state.
    require(
        not pinned or "records" in reply,
        "Unconfirmed pinned completion",
        "integrity",
    )
    return True


def _progress(run, status, reply):
    """Save non-execution outcomes without claiming a cancellation."""
    state = reply["state"]
    if reply.get("cancel_error") == "unavailable":
        status.update(
            state="unknown",
            phase="unknown",
            error="unknown",
            detail="reconcile_terminal",
        )
    elif state == "unknown":
        status["detail"] = reply.get("detail", "awaiting_accounting")
        since = status.setdefault("missing_since", time.time())
        grace = run["profile"]["accounting_grace_s"]
        conflict = status["detail"] in (
            "ambiguous",
            "invalid",
            "invalid_evidence",
        )
        final = reply.get("accounting_state") in (
            "COMPLETED",
            "CANCELLED",
            *_slurm_scheduler._FAILED,
        )
        incomplete = final and status["detail"] == "evidence_unavailable"
        pending = not (conflict or incomplete) and time.time() - since < grace
        status.update(
            state="unknown",
            error="unknown",
            phase="accounting_pending" if pending else "unknown",
        )
    else:
        status.pop("missing_since", None)
        status.pop("detail", None)
        status.update(
            state=state,
            phase="complete" if state in _TERMINAL else "submitted",
            error="scheduler" if state in _TERMINAL else None,
        )


def _request_cancel(status, path, job_id):
    """Refuse stale caller IDs and locally known completions before contact."""
    require(
        status["job_id"] and job_id == status["scheduler_id"],
        "Confirm the exact scheduler ID",
        "identity",
    )
    require(
        "completion_sha256" not in status,
        "Recorded completion blocks cancellation. Verify the attempt.",
        "unavailable",
    )
    require(status["state"] not in _TERMINAL, "Already finished", "unavailable")
    status["cancel_requested"] = time.time()
    write(path / "status.json", status)


def _refresh(run, status, path, op, args):
    if status["state"] in _TERMINAL:
        return _settle(run, status, path)
    cancel_error = None
    reply = None
    try:
        reply = _contact(run, status, op, args.get("job_id"))
        cancel_error = reply.get("cancel_error")
        if not _observe(run, status, path, reply):
            return status
        state = reply["state"]
        if state == "completed" or "records" in reply:
            return _finish(run, status, path, reply)
        _progress(run, status, reply)
    except ComputeError as error:
        if error.code == "identity":
            # Caller-supplied IDs were checked before contact. A conflict
            # from the site invalidates any last-known active state.
            status.update(
                state="unknown",
                phase="unknown",
                error="identity",
                detail="identity",
                scheduler_state=None,
                accounting_state=None,
            )
            write(path / "status.json", status)
            raise
        if op == "cancel" or error.code not in (
            "unknown",
            "transport",
            "integrity",
            "invalid",
            "provider",
        ):
            raise
        # A purged directory can reject contact before any query. Only an
        # accepted reply or identity conflict can contradict a pin.
        if "completion_sha256" in status:
            if reply is None:
                return status
            status["scheduler_state"] = None
        status.update(state="unknown", error="unknown", detail=error.code)
    write(path / "status.json", status)
    if cancel_error:
        raise ComputeError(
            cancel_error,
            "No active task confirmed. Reconcile the attempt.",
        )
    return status


def _inspect(root, profile, op, args):
    if op == "runs":
        return {
            "runs": [
                status
                for p in sorted(run_entries(root))
                if (status := _load(root, None, p.name)[1])["profile"]
                == profile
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
        if status["task_id"] is not None and present(_pending(root, run)):
            require(op != "cancel", "No confirmed scheduler ID", "identity")
            return status
        if op == "cancel":
            _request_cancel(status, path, args["job_id"])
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
