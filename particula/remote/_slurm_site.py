"""Fixed installed SSH endpoint and one-shot Slurm batch entry point."""

import hashlib
import os
import platform
import re
import shutil
import signal
import sys
import time
from contextlib import suppress
from pathlib import Path

from particula.execution.archive import _json_bytes, _json_load
from particula.remote import (
    _colab_bootstrap,
    _colab_worker,
    _evidence,
    _plan,
    _slurm_scheduler,
    _ssh_worker,
)
from particula.remote._records import (
    ComputeError,
    digest,
    directory,
    exact,
    name,
    present,
    read,
    regular,
    require,
    write,
)

_SSH = ("schema_version", "alias", "host", "directory", "uid", "versions")
_SITE = ("site", "cluster", "user", "account", "partition")
_LIMITS = (
    "cpus",
    "memory_mib",
    "walltime_s",
    "max_tasks",
    "accounting_grace_s",
)


def terms(profile: dict, *, stored: bool = False) -> dict:
    """Accept an explicit operator profile with no implicit allocation."""
    exact(profile, *_SSH, *_SITE, *_LIMITS, "device", "gres", "template_sha256")
    _ssh_worker.profile_terms(
        {**{k: profile[k] for k in _SSH}, "device": "CPU"}, stored=stored
    )
    for key in _SITE:
        _plan._public(name(profile[key]))
    require(
        profile["cluster"] != "all"
        and all(
            profile[key] == profile[key].lower()
            for key in ("cluster", "account")
        ),
        "Specify one lowercase cluster and a lowercase account",
    )
    require(
        all(type(profile[k]) is int and 0 < profile[k] < 2**31 for k in _LIMITS)
        and profile["max_tasks"] <= 1000
        and re.fullmatch("[0-9a-f]{64}", profile["template_sha256"])
        is not None,
        "Invalid site limits or template",
    )
    if profile["device"] == "CPU":
        require(profile["gres"] is None, "Unexpected GPU request")
    else:
        require(
            bool(
                re.fullmatch(r"NVIDIA [A-Za-z0-9 ._-]{1,80}", profile["device"])
            )
            and bool(re.fullmatch(r"gpu:[A-Za-z0-9_-]+:1", profile["gres"])),
            "Specify one GPU type and exact CUDA name",
        )
    return profile


def _site(profile: dict, *, login: bool) -> Path:
    import pwd

    base = directory(Path(terms(profile)["directory"]))
    _plan.check_store(base)
    uid = os.geteuid()
    require(
        uid == profile["uid"]
        and pwd.getpwuid(uid).pw_name == profile["user"]
        and (not login or platform.node() == profile["host"])
        and digest(read(base / "site.json")) == digest(profile),
        "Site or execution account changed",
        "identity",
    )
    return base


def _template(base, profile):
    data = regular(base / "batch.sh").read_bytes()
    require(
        hashlib.sha256(data).hexdigest() == profile["template_sha256"]
        and data.startswith(b"#!")
        and data.endswith(b"\n")
        and b"#SBATCH" not in data
        and len(data) <= 65536,
        "Unapproved batch template",
        "identity",
    )
    return data


def _preflight(base, profile, code, staged):
    runtime = _plan.environment()
    require(
        runtime["system"] == "Linux"
        and runtime["code_sha256"] == code
        and runtime["versions"] == profile["versions"],
        "Installation mismatch",
        "environment",
    )
    require(
        all(
            shutil.which(tool)
            for tool in ("sbatch", "squeue", "sacct", "scancel", "rsync")
        ),
        "Missing site tools",
        "missing_cli",
    )
    _template(base, profile)
    require(
        shutil.disk_usage(base).free >= staged,
        "Insufficient storage",
        "capacity",
    )
    return {"login_environment": runtime, "allocation_verified": False}


def _path(base, row):
    require(
        bool(re.fullmatch("[0-9a-f]{64}", row["run_id"]))
        and bool(re.fullmatch("[0-9a-f]{32}", row["attempt"])),
        "Invalid task path",
    )
    return base / row["run_id"] / "attempts" / row["attempt"]


def _attempt(base, row, *, optional=False):
    path = _path(base, row)
    for part in (path.parents[1], path.parent, path):
        if optional and not present(part):
            raise FileNotFoundError
        directory(part)
    if optional and not present(path / "request.json"):
        raise FileNotFoundError
    require(
        digest(read(path / "request.json")) == row["sha256"],
        "Changed task request",
        "identity",
    )
    if optional and not present(path / "work"):
        raise FileNotFoundError
    directory(path / "work")
    return path


def _prepare(base, batch, requests):
    _slurm_scheduler.batch_minutes(batch)
    profile = batch["profile"]
    rows = batch["tasks"]
    require(
        0 < len(rows) == len(requests) <= profile["max_tasks"]
        and (batch["array"] or len(rows) == 1),
        "Invalid batch size",
    )
    for row, request in zip(rows, requests, strict=True):
        job = request["job"]
        require(
            row == task(request)
            and request["slurm_site"] == digest(profile)
            and job["resources"] == batch["resources"]
            and (not batch["array"] or job["kind"] == "recipe")
            and all(
                0 < job["resources"][key] <= profile[key]
                for key in ("cpus", "memory_mib", "walltime_s")
            ),
            "Unexpected task",
            "identity",
        )
        path = _path(base, row)
        path.parents[1].mkdir(mode=0o700)
        (path / "work").mkdir(parents=True)
        write(path / "request.json", request)
    folder = base / batch["name"]
    folder.mkdir(mode=0o700)
    write(folder / "batch.json", batch)


def task(request: dict) -> dict:
    """Bind the array slot to a specific complete request."""
    return {
        "run_id": request["run_id"],
        "attempt": request["attempt"],
        "sha256": digest(request),
    }


def _submit(base, folder, batch):
    _preflight(base, batch["profile"], batch["code_sha256"], 0)
    for row in batch["tasks"]:
        path = _attempt(base, row)
        _plan.bundle(read(path / "request.json")["job"], path / "work", base)
    # Only the operator's prologue and content-addressed batch path enter
    # the shell. No user-supplied commands, script names or arguments.
    script = (
        _template(base, batch["profile"])
        + (
            f"exec python3 -I -B -m particula.remote._slurm_site {folder}"
            f" {digest(batch)}\n"
        ).encode()
    )
    return {"job_id": _slurm_scheduler.submit(folder, batch, script)}


def _allocation(batch, index, job):
    return {"batch_sha256": digest(batch), "index": index, "job_id": job}


def _records(path, batch, index, job, logs):
    require(
        present(path / "allocation.json"), "No execution evidence", "unknown"
    )
    execution = read(path / "allocation.json")
    require(
        execution["allocation"] == _allocation(batch, index, job),
        "Wrong allocation",
        "identity",
    )
    return {
        "execution": execution,
        "records": _ssh_worker._evidence(path, include_logs=logs),
    }


def dispatch(message: dict) -> dict:
    """Check the login identity for every operation, including downloads."""
    profile = message["profile"]
    base = _site(profile, login=True)
    action = message["action"]
    if action == "validate":
        return _preflight(
            base, profile, message["code_sha256"], message["bytes"]
        )
    label = message["name"]
    require(bool(re.fullmatch("pc-[0-9a-f]{32}", label)), "Invalid job name")
    folder = base / label
    if action == "prepare":
        batch = message["batch"]
        require(
            batch["name"] == label and batch["profile"] == profile,
            "Unexpected site",
        )
        _preflight(base, profile, batch["code_sha256"], message["bytes"])
        _prepare(base, batch, message["requests"])
        return {}
    batch = read(directory(folder) / "batch.json")
    require(
        batch["profile"] == profile
        and batch["name"] == label
        and digest(batch) == message["batch_sha256"],
        "Changed reservation",
        "identity",
    )
    # The submitter may still be recording the returned job ID after the
    # workstation disconnected. Serialize recovery with that publication.
    from particula.remote._colab import _exclusive

    with _exclusive(folder):
        if action == "submit":
            return _submit(base, folder, batch)
        return _inspect(base, folder, batch, message)


def _evidence_present(path):
    """Distinguish absent records from invalid bytes before reading a set."""
    if not present(path / "allocation.json"):
        return False
    if present(path / "rejected.json"):
        return True
    if not present(path / "completion.json") or not present(
        path / "start.json"
    ):
        return False
    return read(path / "completion.json")["exit_status"] != 0 or (
        present(path / "outputs.json") and present(path / "receipt.json")
    )


def _check_start(path, row, start, completion):
    """Check a partial start even for attempts without a saved start hash."""
    ids = _evidence.identifiers(start)
    exact(start, "schema_version", *ids, "started_at")
    require(
        ids["run_id"] == row["run_id"]
        and ids["attempt"] == row["attempt"]
        and all(
            isinstance(ids[key], str) and re.fullmatch("[0-9a-f]{64}", ids[key])
            for key in ("request_sha256", "plan_sha256")
        )
        and type(start["started_at"]) in (int, float)
        and (
            completion is None
            or (
                start.keys() <= completion.keys()
                and digest(start) == digest({k: completion[k] for k in start})
            )
        ),
        "Inconsistent worker start",
    )
    # An unavailable request cannot invalidate an otherwise matching start.
    # _attempt independently verifies the request digest before full recovery.
    with suppress(OSError):
        if present(path / "request.json"):
            require(
                ids == _evidence.identifiers(read(path / "request.json")),
                "Changed start binding",
            )


def _available(path, row):
    """Hash readable siblings independently, including unexpected refusals."""
    for part in (path.parents[1], path.parent, path):
        if not present(part):
            return {}
        directory(part)
    hashes: dict[str, str | None] = {}
    completion = None
    for key in (
        "allocation.json",
        "rejected.json",
        "completion.json",
        "start.json",
        "outputs.json",
        "receipt.json",
    ):
        try:
            if present(path / key):
                record = read(path / key)
                if key == "completion.json":
                    completion = record
                elif key == "start.json":
                    _check_start(path, row, record, completion)
                    # The workstation knows the original IDs even if neither
                    # side can read a completion to check the timestamp.
                    hashes["start_identifiers"] = digest(
                        _evidence.identifiers(record)
                    )
                hashes[key] = digest(record)
        except OSError:
            continue
        except (ValueError, KeyError, RecursionError):
            # Malformed evidence conflicts with a saved digest. A failed
            # worker may also have left an unverified, partial receipt.
            hashes[key] = None
    return hashes


def _observe_task(base, batch, index, result, pinned):
    """Missing task files cannot hide a fresh scheduler observation."""
    # A task read fault must never downgrade a definitive query conflict.
    if result.get("detail") in ("identity", "ambiguous", "invalid"):
        return
    row = batch["tasks"][index]
    try:
        if pinned:
            result["available"] = _available(_path(base, row), row)
        # Validate the request even when no scheduler rows remain.
        path = _attempt(base, row, optional=True)
        if result["state"] not in ("completed", "failed"):
            return
        # The child can publish products before the worker records its
        # final exit. Either file rules out a scheduler-only failure.
        if result["state"] == "failed" and not any(
            present(path / key)
            for key in (
                "completion.json",
                "rejected.json",
                "outputs.json",
                "receipt.json",
            )
        ):
            return
        if not _evidence_present(path):
            result.update(state="unknown", detail="evidence_unavailable")
            return
        result.update(_records(path, batch, index, result["job_id"], True))
    except OSError:
        result.update(state="unknown", detail="evidence_unavailable")
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        identity = isinstance(error, ComputeError) and error.code == "identity"
        result.update(
            state="unknown",
            detail="identity" if identity else "invalid_evidence",
        )


def _inspect(base, folder, batch, message):
    index = message["index"]
    row = batch["tasks"][index]
    require(row == message["task"], "Wrong task", "identity")
    known = message["job_id"]
    action = message["action"]
    if action != "reconcile":
        # Cancellation and product access still require the intact attempt.
        path = _attempt(base, row)
        if action in ("fetch", "inspect"):
            return _records(path, batch, index, known, action == "inspect")
    require(action in ("reconcile", "cancel"), "Unknown action")
    cancel = message["cancel"] if action == "cancel" else None
    result = _slurm_scheduler.inspect(folder, batch, index, known, cancel)
    if action == "reconcile":
        _observe_task(base, batch, index, result, message.get("pinned"))
    return result


def _identity(batch, profile):
    env = os.environ
    require(
        all(
            env.get("SLURM_" + k) == v
            for k, v in {
                "JOB_NAME": batch["name"],
                "CLUSTER_NAME": profile["cluster"],
                "JOB_ACCOUNT": profile["account"],
                "JOB_PARTITION": profile["partition"],
            }.items()
        ),
        "Wrong scheduler assignment",
        "identity",
    )
    if batch["array"]:
        job = env["SLURM_ARRAY_JOB_ID"]
        index = int(env["SLURM_ARRAY_TASK_ID"])
        require(0 <= index < len(batch["tasks"]), "Invalid task")
    else:
        require("SLURM_ARRAY_TASK_ID" not in env, "Unexpected array")
        job = env["SLURM_JOB_ID"]
        index = 0
    require(bool(re.fullmatch("[1-9][0-9]*", job)), "Invalid job ID")
    return job, index


def _device(profile: dict) -> str | None:
    if profile["device"] == "CPU":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return None
    try:
        import warp as wp

        devices = wp.get_cuda_devices()
        require(
            len(devices) == 1 and devices[0].is_cuda,
            "Require one visible CUDA device",
            "device",
        )
        return str(devices[0].name)
    except (ImportError, RuntimeError) as exc:
        raise ComputeError("device", "CUDA unavailable") from exc


_RESOURCE_FIELDS = (
    "SLURM_JOB_NUM_NODES",
    "SLURM_NTASKS",
    "SLURM_CPUS_ON_NODE",
    "SLURM_CPUS_PER_TASK",
    "SLURM_MEM_PER_NODE",
)


def _resources():
    """Capture scheduler counts, using null for missing or invalid fields."""
    values = {}
    for field in _RESOURCE_FIELDS:
        raw = os.environ.get(field, "")
        values[field] = int(raw) if re.fullmatch(r"[0-9]{1,10}", raw) else None
    return values


def matches_resources(values: object, limits: dict) -> bool:
    """Check batch allocation and requests separately from host capacity."""
    return (
        isinstance(values, dict)
        and all(type(values.get(key)) is int for key in _RESOURCE_FIELDS)
        and values["SLURM_JOB_NUM_NODES"] == values["SLURM_NTASKS"] == 1
        and values["SLURM_CPUS_ON_NODE"] >= limits["cpus"]
        and values["SLURM_CPUS_PER_TASK"] == limits["cpus"]
        and values["SLURM_MEM_PER_NODE"] == limits["memory_mib"]
    )


def execute(folder: Path, checksum: str) -> int:
    """Resolve the staged job inside the allocation, never on login."""
    batch = read(directory(folder) / "batch.json")
    profile = batch["profile"]
    base = _site(profile, login=False)
    require(
        folder == base / batch["name"] and digest(batch) == checksum,
        "Changed batch",
        "identity",
    )
    deadline = time.time() + _slurm_scheduler.batch_minutes(batch) * 60
    job, index = _identity(batch, profile)
    # An allocation can start before sbatch has printed its ID. Once an
    # acknowledgement exists the launcher must agree with it as well.
    require(
        _slurm_scheduler.accepted(folder, batch) in (None, job),
        "Wrong scheduler job",
        "identity",
    )
    path = _attempt(base, batch["tasks"][index])
    (path / "launch.claim").touch(exist_ok=False)
    runtime = _plan.environment()
    observed = _colab_bootstrap.probe("CPU", path)
    record = {
        "allocation": _allocation(batch, index, job),
        "slurm": _resources(),
        "node": platform.node(),
        "environment": runtime,
        "observed": observed,
    }
    request = read(path / "request.json")
    limits = batch["resources"]
    try:
        require(
            runtime["versions"] == profile["versions"]
            and runtime["code_sha256"] == batch["code_sha256"],
            "Wrong installation",
            "environment",
        )
        require(
            matches_resources(record["slurm"], limits)
            and observed["cpus"] >= limits["cpus"]
            and observed["memory_mib"] >= limits["memory_mib"],
            "Insufficient resources",
            "capacity",
        )
        observed["gpu"] = _device(profile)
        require(
            (observed["gpu"] or "CPU") == profile["device"],
            "Wrong device",
            "device",
        )
        run = _colab_worker._resolve(path, digest(request))
    except ComputeError as error:
        write(path / "allocation.json", record)
        write(
            path / "rejected.json", _ssh_worker.rejection(request, error.code)
        )
        return 1
    write(path / "allocation.json", record)
    return _colab_worker._run_resolved(path, digest(request), deadline, run)


def main() -> None:
    """Serve one bounded control request independently of the terminal."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        message = _json_load(sys.stdin.buffer.read(8 * 1024**2))
        reply = {"result": dispatch(message), "request_sha256": digest(message)}
    except ComputeError as error:
        reply = {"error": error.code}
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        OSError,
        RecursionError,
    ):
        reply = {"error": "provider"}
    sys.stdout.buffer.write(_json_bytes(reply))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        sys.exit(execute(Path(sys.argv[1]), sys.argv[2]))
    main()
