"""Slurm CLI operations on the login host for one approved cluster."""

import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from particula.remote._records import (
    ComputeError,
    digest,
    present,
    read,
    require,
    write,
)

_ACTIVE = {
    "PENDING": "queued",
    "CONFIGURING": "queued",
    "RUNNING": "running",
    "COMPLETING": "running",
    "SUSPENDED": "suspended",
}
_FAILED = {
    "FAILED",
    "TIMEOUT",
    "NODE_FAIL",
    "PREEMPTED",
    "OUT_OF_MEMORY",
    "BOOT_FAIL",
    "DEADLINE",
    "REVOKED",
}
_TIME = "%Y-%m-%dT%H:%M:%S"
STARTUP_FINALIZATION_S = 60


class _UnavailableError(ComputeError):
    """The scheduler command failed before returning usable rows."""


def _command(tool: str, *args: str, script: bytes = b"") -> str:
    # Do not let login-shell defaults add resources or change the query.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("SBATCH_", "SQUEUE_", "SACCT_", "SCANCEL_", "SLURM_")
        )
    }
    env.update(TZ="UTC", SLURM_TIME_FORMAT="standard", LC_ALL="C")
    try:
        result = subprocess.run(  # noqa: S603
            [tool, *args],
            input=script,
            env=env,
            capture_output=True,
            timeout=45,
            check=True,
        )
    except FileNotFoundError as error:
        raise _UnavailableError(
            "missing_cli", "Slurm tool unavailable"
        ) from error
    except (OSError, subprocess.SubprocessError) as error:
        raise _UnavailableError(
            "unknown", "Scheduler reply unavailable"
        ) from error
    require(len(result.stdout) <= 1024**2, "Oversized scheduler response")
    return result.stdout.decode().strip()


def _scope(profile: dict) -> str:
    return "--clusters=" + profile["cluster"]


def allocation_minutes(resources: dict, profile: dict) -> int:
    """Round the child limit plus a single shared overhead allowance."""
    seconds = resources["walltime_s"]
    require(type(seconds) is int and seconds > 0, "Invalid wall time")
    minutes = (seconds + STARTUP_FINALIZATION_S + 59) // 60
    require(
        minutes * 60 <= profile["walltime_s"],
        "Rounded allocation exceeds site limit",
        "capacity",
    )
    return minutes


def batch_minutes(batch: dict) -> int:
    """Recheck the approved duration against the installed site cap."""
    minutes = allocation_minutes(batch["resources"], batch["profile"])
    require(
        type(batch["allocation_minutes"]) is int
        and batch["allocation_minutes"] == minutes,
        "Changed allocation time",
        "identity",
    )
    return minutes


def submit(folder: Path, batch: dict, script: bytes) -> str:
    """Claim the only submission window before entering sbatch."""
    profile = batch["profile"]
    resources = batch["resources"]
    args = [
        _scope(profile),
        "--parsable",
        "--no-requeue",
        "--nodes=1",
        "--ntasks=1",
        "--export=NIL",
        f"--chdir={folder}",
        "--job-name=" + batch["name"],
        "--account=" + profile["account"],
        "--partition=" + profile["partition"],
        f"--cpus-per-task={resources['cpus']}",
        f"--mem={resources['memory_mib']}M",
        f"--time={batch_minutes(batch)}",
    ]
    if profile["gres"]:
        args.append("--gres=" + profile["gres"])
    if batch["array"]:
        args.append(f"--array=0-{len(batch['tasks']) - 1}")
    (folder / "submission.claim").touch(exist_ok=False)
    start = int(time.time())
    write(
        folder / "window.json",
        {
            "batch_sha256": digest(batch),
            "start": start - 5,
            "end": start + 60,
        },
    )
    response = _command("sbatch", *args, script=script)
    job, sep, cluster = response.partition(";")
    require(
        bool(re.fullmatch("[1-9][0-9]*", job))
        and (not sep or cluster == profile["cluster"]),
        "Unexpected submission reply",
        "unknown",
    )
    _pin(folder, batch, job)
    return job


def _pin(folder, batch, job):
    record = {
        "schema_version": "1",
        "batch_sha256": digest(batch),
        "job_id": job,
    }
    path = folder / "accepted.json"
    if present(path):
        require(read(path) == record, "Conflicting scheduler IDs", "identity")
    else:
        write(path, record)


def accepted(folder: Path, batch: dict) -> str | None:
    """Read an original scheduler acknowledgement even during accounting lag."""
    path = folder / "accepted.json"
    if not present(path):
        return None
    record = read(path)
    job = record.get("job_id")
    require(
        record.get("batch_sha256") == digest(batch)
        and isinstance(job, str)
        and bool(re.fullmatch("[1-9][0-9]*", job)),
        "Changed scheduler acknowledgement",
        "identity",
    )
    return job


def _rows(batch, window, accounting):
    """Query this cluster only, expanding arrays and excluding job steps."""
    p = batch["profile"]
    filters = [
        _scope(p),
        "--noheader",
        "--array",
        "-J",
        batch["name"],
        "--user=" + p["user"],
    ]
    if accounting:
        start = datetime.fromtimestamp(window["start"], UTC).strftime(_TIME)
        reply = _command(
            "sacct",
            *filters,
            "-X",
            "--duplicates",
            "--parsable2",
            "--starttime=" + start,
            "--format=Cluster,JobID,User,Account,JobName,Submit,State,Partition",
        )
    else:
        reply = _command(
            "squeue",
            *filters,
            "--states=all",
            "--format=%i|%u|%a|%j|%V|%T|%P",
        )
    rows: dict[str, str] = {}
    indices = {str(i) for i in range(len(batch["tasks"]))}
    for line in reply.splitlines():
        # squeue %i reports the array parent and explicit index. Its cluster
        # is fixed by --clusters. Accounting includes a separate cluster field.
        fields = line.split("|")
        cluster = fields.pop(0) if accounting else p["cluster"]
        key, user, account, label, stamp, state, partition = fields
        epoch = datetime.strptime(stamp, _TIME).replace(tzinfo=UTC).timestamp()
        job, sep, index = key.partition("_")
        require(
            cluster == p["cluster"]
            and user == p["user"]
            and partition == p["partition"]
            and account == p["account"]
            and label == batch["name"]
            and window["start"] <= epoch <= window["end"]
            and bool(re.fullmatch("[1-9][0-9]*", job))
            and bool(sep) == batch["array"]
            and (not sep or index in indices)
            and key not in rows,
            "Uncertain Slurm identity",
            "unknown",
        )
        rows[key] = state.split()[0]
    return rows


def _query(batch, window, accounting):
    """Distinguish command unavailability from invalid or conflicting rows."""
    try:
        return _rows(batch, window, accounting)
    except _UnavailableError:
        return None


def _state(active, final):
    state = "unknown"
    if active in _ACTIVE and final in (*_ACTIVE, None):
        state = _ACTIVE[active]
    elif final and active in (None, final):
        if final == "COMPLETED":
            state = "completed"
        elif final == "CANCELLED":
            state = "cancelled"
        elif final in _FAILED:
            state = "failed"
    return state


def inspect(
    folder: Path, batch: dict, task: int, known: str | None, cancel: str | None
) -> dict:
    """Never infer success from disappearance or cancel a name alone."""
    window = read(folder / "window.json")
    require(
        window["batch_sha256"] == digest(batch)
        and type(window["start"]) is int
        and window["end"] == window["start"] + 65,
        "Wrong submission",
        "identity",
    )
    saved = accepted(folder, batch)
    require(
        saved is None or known is None or saved == known,
        "Conflicting scheduler IDs",
        "identity",
    )
    uncertain = {
        "state": "unknown",
        "scheduler_state": None,
        **({"job_id": saved} if saved else {}),
    }
    try:
        queued = _query(batch, window, False)
        accounted = _query(batch, window, True)
    except (ValueError, IndexError, OverflowError):
        require(cancel is None, "Invalid scheduler rows", "unknown")
        return {**uncertain, "detail": "invalid"}
    unavailable = queued is None or accounted is None
    queue = queued or {}
    history = accounted or {}
    ids = {key.partition("_")[0] for key in queue.keys() | history.keys()}
    if len(ids) > 1:
        require(cancel is None, "Ambiguous scheduler match", "unknown")
        return {**uncertain, "detail": "ambiguous"}
    job = next(iter(ids), None)
    if job and (known or saved) not in (None, job):
        return {**uncertain, "detail": "identity"}
    if unavailable or not job:
        require(cancel is None, "No complete scheduler lookup", "unknown")
        if unavailable:
            # A partial query cannot authorize action. Still report a visible
            # contradiction to any previously pinned terminal state.
            key = f"{job}_{task}" if batch["array"] else job
            uncertain.update(
                detail="scheduler_unavailable",
                scheduler_state=queue.get(key),
                accounting_state=history.get(key),
            )
        return uncertain
    _pin(folder, batch, job)
    key = f"{job}_{task}" if batch["array"] else job
    active = queue.get(key)
    final = history.get(key)
    state = _state(active, final)
    if cancel is not None:
        require(
            known == saved == job and cancel == key,
            "Changed cancellation identity",
            "identity",
        )
        if state not in _ACTIVE.values():
            return {
                **uncertain,
                "scheduler_state": active or final,
                "accounting_state": final,
                "cancel_error": "unknown"
                if state == "unknown"
                else "unavailable",
            }
        p = batch["profile"]
        _command(
            "scancel",
            _scope(p),
            "-J",
            batch["name"],
            "--account=" + p["account"],
            "--user=" + p["user"],
            key,
        )
    return {
        "job_id": job,
        "state": state,
        "scheduler_state": active or final,
        "accounting_state": final,
    }
