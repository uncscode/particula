"""Worker approval, content-addressed staging and immutable run records."""

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

from particula.recipes.analysis import _REQUIRED as _HISTOGRAM_FIELDS
from particula.recipes.analysis import _histogram_inputs, _request
from particula.recipes.registry import ISOTHERMAL
from particula.remote import _analysis, _evidence, _plan, _queue
from particula.remote._records import (
    ComputeError,
    digest,
    directory,
    exact,
    fingerprint,
    name,
    present,
    read,
    regular,
    require,
    write,
)


def folder(root: Path, row: dict) -> Path:
    return root / name(row["run_id"]) / "attempts" / name(row["attempt"])


def _plan_path(root: Path, sha: str) -> Path:
    return root / "plans" / name(sha) / "compute-run.json"


def _pinned(path: Path, reader: Callable[[Path], dict]) -> dict:
    """Classify missing or malformed evidence while preserving I/O faults."""
    try:
        return reader(path)
    except (
        ValueError,
        TypeError,
        RecursionError,
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
    ) as exc:
        raise ComputeError("integrity", "Invalid pinned worker record") from exc


def stored(root: Path, row: dict) -> dict:
    """Authenticate all plan fields against the transactional reservation."""
    plan = _pinned(_plan_path(root, row["plan_sha256"]), read)
    sha = plan.pop("plan_sha256", None)
    require(
        sha == digest(plan) == row["plan_sha256"]
        and plan["identity"] == _queue.endpoint(root)
        and plan["request_sha256"] == row["request_sha256"]
        and plan["scientific_sha256"] == row["scientific_sha256"],
        "Changed worker plan",
        "integrity",
    )
    return {
        **plan,
        "plan_sha256": sha,
        "run_id": row["run_id"],
        "gpu": row["gpu"],
        "attempt": row["attempt"],
    }


def verify(root: Path, row: dict) -> dict:
    """Verify outputs against a receipt independently pinned in the ledger."""
    require(row["state"] == "succeeded", "No successful attempt", "unavailable")
    run = stored(root, row)
    path = folder(root, row)
    require(
        _pinned(path / "receipt.json", fingerprint)["sha256"]
        == row["receipt_sha256"],
        "Worker receipt changed",
        "integrity",
    )
    return _evidence.verify({**run, "device": row["device"]}, path)


def parent_binding(db, root: Path, run_id: str, attempt: str) -> dict:
    row = _queue.get(db, run_id, attempt)
    run = stored(root, row)
    require(run["job"]["kind"] == "recipe", "Expected a simulation parent")
    binding = _analysis.binding(run, verify(root, row))
    # Verification compared these exact fields and times to the archive.
    observations = run["resolved"]["observations"]
    return {
        **binding,
        "fields": observations["fields"],
        "rows": len(observations["times_s"]),
    }


def capacity(resources: dict, profile: dict) -> None:
    exact(resources, "cpus", "memory_mib", "walltime_s", "backend")
    for key in ("cpus", "memory_mib", "walltime_s"):
        value = resources[key]
        require(
            type(value) is int and 0 < value <= profile[key],
            "Outside worker capacity",
            "capacity",
        )
    if resources["backend"] == "cuda":
        require(bool(profile["gpus"]), "No managed CUDA device", "unsupported")


def _analysis_job(job: dict, parent: dict, root: Path) -> dict:
    exact(
        job,
        "schema_version",
        "submission_id",
        "kind",
        "resources",
        "analysis",
        "outputs",
    )
    _plan._public(name(job["submission_id"]))
    require(
        job["kind"] == "analysis"
        and job["outputs"] == ["histogram.json"]
        and job["resources"]["backend"] == "cpu_native",
        "Expected a CPU histogram",
        "unsupported",
    )
    request = _request(json.dumps(job["analysis"], allow_nan=False))
    archive = next(
        item for item in parent["files"] if item["path"] == "history.analysis"
    )
    require(
        request["parent_sha256"] == archive["sha256"],
        "Wrong parent archive",
        "integrity",
    )
    require(
        set(_HISTOGRAM_FIELDS) <= set(parent["fields"])
        and request["time_row"] < parent["rows"],
        "Histogram requires raw counts, masses, volume and a recorded row",
    )
    _histogram_inputs(
        request, folder(root, parent) / "work" / "history.analysis"
    )
    return {
        "resolved": request,
        "backend": "cpu_native",
        "estimates": None,
        "scientific_sha256": digest(request),
        "parent": parent,
    }


def _workload(job: dict, files: Path, root: Path, parent: dict | None) -> dict:
    if parent is not None:
        return _analysis_job(job, parent, root)
    _plan.bundle(job, files, root)
    if job["kind"] == "recipe":
        result = _plan._recipe(job, files, operation=None)
        config = result["resolved"]
        if config["processes"][0]["operation"] == ISOTHERMAL:
            require(
                {
                    "particle_masses",
                    "particle_population",
                    "volume",
                    "gas_concentration",
                }
                <= set(config["observations"]["fields"]),
                "Record both water phases, counts and volume",
            )
        return result
    if job["resources"]["backend"] == "cuda":
        result = _plan._script({**job, "resources": {"backend": "python"}})
        return {**result, "backend": "cuda"}
    return _plan._script(job)


def specs(job: dict) -> list[dict]:
    if job["kind"] == "analysis":
        return []
    return [
        job["recipe" if job["kind"] == "recipe" else "entry_point"],
        *job["inputs"].values(),
    ]


def resolve(
    job: dict,
    files: Path,
    root: Path,
    profile: dict,
    parent: dict | None = None,
    *,
    case: dict | None = None,
    environment: dict | None = None,
) -> dict:
    """Resolve approved bytes and limits without starting or staging work."""
    capacity(job["resources"], profile)
    workload = _workload(job, files, root, parent)
    terms = {
        "schema_version": "1",
        "identity": _queue.endpoint(root),
        "profile": profile,
        "job": job,
        "request_sha256": _analysis.request_hash(job, parent),
        "environment": environment or _plan.environment(),
        "staged_bytes": sum(spec["bytes"] for spec in specs(job)),
        "transfer_bytes": 0,
        "rate_per_hour": None,
        "retention": "until removed",
        "cleanup": "manual",
        "export": "<run_id>/copies/<attempt>",
        **workload,
        **(case or {}),
    }
    return {**terms, "plan_sha256": digest(terms)}


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sync_file(path: Path) -> None:
    with regular(path).open("rb") as stream:
        os.fsync(stream.fileno())


def sync_work(path: Path, run: dict) -> None:
    """Flush child-written files and copied verification inputs bottom up."""
    work = directory(path / "work")
    for spec in specs(run["job"]):
        _sync_file(work / name(spec["file"]))
    for output in run["job"]["outputs"]:
        _sync_file(work / name(output))
    _sync(work)
    if "parent" in run:
        _sync_file(path / "parent.analysis")


def sync_attempt(path: Path) -> None:
    """Persist the attempt entry and its ancestors through the worker root."""
    for folder in (path, *path.parents[:3]):
        _sync(folder)


def immutable(path: Path, data: dict) -> None:
    """Install a complete record once, or compare to a concurrent winner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    directory(path.parent)
    if not present(path):
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            pending = Path(f.name)
        try:
            write(pending, data)
            try:
                os.link(pending, path)
            except FileExistsError:
                pass
        finally:
            pending.unlink(missing_ok=True)
    # A concurrent writer may have linked a flushed file and stopped
    # before flushing its directory. Every admitting client finishes it.
    _sync(path.parent)
    _sync(path.parent.parent)
    require(
        digest(read(path)) == digest(data),
        "Changed immutable record",
        "conflict",
    )


def stage_file(root: Path, source: Path, spec: dict) -> Path:
    """Reuse verified content while giving each child a private working copy."""
    pool = root / "inputs"
    pool.mkdir(exist_ok=True)
    target = directory(pool) / name(spec["sha256"])
    if not present(target):
        with NamedTemporaryFile(dir=pool) as f:
            with regular(source).open("rb") as stream:
                f.write(stream.read(spec["bytes"] + 1))
            f.flush()
            os.fsync(f.fileno())
            require(
                fingerprint(Path(f.name))["sha256"] == spec["sha256"],
                "Input changed during staging",
                "input_changed",
            )
            try:
                os.link(f.name, target)
            except FileExistsError:
                pass
    _verify_staged(target, spec)
    return target


def _verify_staged(path: Path, spec: dict) -> None:
    require(
        present(path)
        and fingerprint(path)
        == {"sha256": spec["sha256"], "bytes": spec["bytes"]},
        "Invalid staged input",
        "integrity",
    )
    _sync(path.parent)


def verify_retry(db, root: Path, plan: dict) -> None:
    """Recheck immutable inputs before consuming a new retry reservation."""
    if "parent" in plan:
        parent = plan["parent"]
        actual = parent_binding(db, root, parent["run_id"], parent["attempt"])
        require(actual == parent, "Parent changed", "integrity")
        _analysis_job(plan["job"], actual, root)
    for spec in specs(plan["job"]):
        _verify_staged(root / "inputs" / name(spec["sha256"]), spec)


def stage(root: Path, files: Path, plan: dict) -> None:
    for spec in specs(plan["job"]):
        stage_file(root, files / name(spec["file"]), spec)
    immutable(_plan_path(root, plan["plan_sha256"]), plan)
    _sync(root)


def publish_run(root, plan, row):
    """Keep the case plan stable while attempts accumulate in the ledger."""
    immutable(
        root / name(row["run_id"]) / "compute-run.json",
        {
            **plan,
            "run_id": row["run_id"],
            "submission_id": plan["job"]["submission_id"],
        },
    )


def prepare(root: Path, row: dict, run: dict, profile: dict) -> Path:
    """Recheck approval after copying and before invoking the interpreter."""
    attempt = folder(root, row)
    work = attempt / "work"
    work.mkdir(parents=True)
    for spec in specs(run["job"]):
        shutil.copyfile(
            regular(root / "inputs" / name(spec["sha256"])),
            work / name(spec["file"]),
        )
    case = {
        k: run[k]
        for k in ("case_id", "seed", "sweep_id", "retry_limit")
        if k in run
    }
    current = resolve(
        run["job"], work, root, profile, run.get("parent"), case=case
    )
    require(
        current["plan_sha256"] == row["plan_sha256"],
        "Stale worker plan",
        "stale_plan",
    )
    publish_run(root, current, row)
    return work
