"""Reconstruct expected evidence independently of manifest-provided paths."""

from pathlib import Path

import numpy as np

from particula.execution.analysis_io import load_analysis
from particula.remote._records import (
    VERSION,
    ComputeError,
    digest,
    directory,
    fingerprint,
    name,
    read,
    regular,
    require,
    write,
)


def identifiers(run: dict) -> dict:
    return {
        key: run[key]
        for key in ("run_id", "attempt", "request_sha256", "plan_sha256")
    }


def summary(run: dict, work: Path) -> dict:
    """Require P01 source identity, schedule, fields and finite data."""
    result = load_analysis(work / "history.analysis")
    config = run["resolved"]
    arrays = result.arrays
    metadata = result.metadata
    require(
        metadata["source_identity"]["simulation_sha256"]
        == run["scientific_sha256"]
        and metadata["configuration"] == config
        and metadata["numerical_settings"]["backend"] == run["backend"]
        and metadata["numerical_settings"]["device"] == "cpu",
        "Unexpected simulation provenance",
    )
    obs = config["observations"]
    require(
        arrays.keys() == {"time", *obs["fields"]}
        and np.array_equal(arrays["time"], obs["times_s"])
        and all(np.isfinite(values).all() for values in arrays.values()),
        "Invalid observations",
    )
    return {
        "schema_version": VERSION,
        "scientific_sha256": run["scientific_sha256"],
        "observations": len(arrays["time"]),
        "final_time_s": float(arrays["time"][-1]),
    }


def manifest(run: dict, work: Path) -> dict:
    """Build from declared names, never from untrusted manifest entries."""
    job = run["job"]
    entries = []
    for filename in job["outputs"]:
        path = regular(directory(work) / name(filename))
        require(path.stat().st_nlink == 1, "Linked output")
        schema = "private-text"
        if job["kind"] == "script":
            # The incremental decoder checks split sequences and EOF without
            # materializing an arbitrarily large or newline-free output.
            with path.open(encoding="utf-8") as stream:
                while stream.read(65536):
                    pass
        if job["kind"] == "recipe":
            schema = (
                "particula-analysis/v2"
                if filename == "history.analysis"
                else "compute-summary/v1"
            )
        entries.append(
            {
                "path": filename,
                "schema": schema,
                "purpose": "simulation"
                if job["kind"] == "recipe"
                else "script",
                "source_run_id": run["run_id"],
                **fingerprint(path),
            }
        )
    return {"schema_version": VERSION, **identifiers(run), "files": entries}


def receipt(run: dict, attempt: Path) -> dict:
    checks = {"declared_outputs": True}
    if run["job"]["kind"] == "recipe":
        checks.update(provenance=True, observations=True)
    return {
        "schema_version": VERSION,
        **identifiers(run),
        "exit_status": 0,
        "device": "cpu" if run["backend"] == "cpu_native" else None,
        "backend": run["backend"],
        "checks": checks,
        "manifest_sha256": fingerprint(attempt / "outputs.json")["sha256"],
    }


def verify(run: dict, attempt: Path) -> dict:
    """Recheck the closed outputs and every required success field."""
    try:
        work = directory(attempt / "work")
        expected = manifest(run, work)
        require(
            digest(read(attempt / "outputs.json")) == digest(expected),
            "Incomplete manifest",
        )
        require(
            digest(read(attempt / "receipt.json"))
            == digest(receipt(run, attempt)),
            "Wrong receipt",
        )
        if run["job"]["kind"] == "recipe":
            result = summary(run, work)
            if "summary.json" in run["job"]["outputs"]:
                require(read(work / "summary.json") == result, "Wrong summary")
        return expected
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise ComputeError(
            "integrity", "Invalid receipt, manifest or output"
        ) from exc


def record_copies(
    run: dict, path: Path, manifest_data: dict, *, fetched: bool
) -> dict:
    """Keep a complete snapshot of observed local locations by hash."""
    locations = [f"attempts/{run['attempt']}/work"]
    if fetched:
        locations.append(f"copies/{run['attempt']}")
    record = {
        "schema_version": VERSION,
        **identifiers(run),
        "retention": "local",
        "expires": None,
        "copies": [
            {"sha256": item["sha256"], "path": f"{folder}/{item['path']}"}
            for folder in locations
            for item in manifest_data["files"]
        ],
    }
    write(path / "copies.json", record)
    return record
