"""Closed v1 metadata shared by offline planning and command admission."""

import hashlib
import re
from pathlib import Path

from particula.recipes import (
    analysis_catalog,
    operation_catalog,
    sweep_schema,
)
from particula.remote._plan import _public, pins
from particula.remote._records import digest, exact, name, require

COMMAND = "particula-admission-v1"
MIB = 1024**2
LIMITS = {
    "frame_bytes": 65536,
    "chunk_bytes": 16384,
    "document_bytes": 65536,
    "aerosol_bytes": MIB,
    "expanded_bytes": MIB,
    "members": 12,
    "upload_seconds": 600,
    "artifacts": 32,
    "storage_bytes": 4 * MIB,
    "runs": 16,
    "cases": 8,
    "substeps": 10000,
    "pair_steps": 100_000_000,
    "rows": 4096,
    "output_bytes": 16 * MIB,
    "memory_mib": 1024,
    "walltime_s": 300,
    "log_bytes": 4096,
}
ATTEMPT = ("run_id", "attempt")
APPROVAL = ("job", "plan_sha256")
FIELDS = {
    "capabilities": (),
    "operations": (),
    "validate": ("job",),
    "begin": (*APPROVAL, "role"),
    "chunk": ("upload_id", "offset", "data"),
    "finish": ("upload_id",),
    "artifacts": (),
    "submit": (*APPROVAL, "bindings", "request_sha256"),
    "analyze": (*APPROVAL, "bindings", "request_sha256"),
    "lookup": ("submission_id",),
    "runs": (),
    "status": ATTEMPT,
    "logs": (*ATTEMPT, "limit"),
    "cancel": ATTEMPT,
    "outputs": ATTEMPT,
    "fetch": (*ATTEMPT, "artifact_id", "sha256", "offset"),
}
KINDS = {"recipe": "simulation", "sweep": "sweep", "analysis": "analysis"}
PROCESSES = {"coagulation.brownian", "condensation.isothermal"}


def catalog():
    """Advertise only registered deterministic CPU operations."""
    return {
        "catalog": [
            item
            for item in operation_catalog()
            if item["operation"] in PROCESSES and item["version"] == "1"
        ],
        "analyses": analysis_catalog(),
        "sweep": sweep_schema(),
    }


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identifier(value, width=32):
    require(
        isinstance(value, str)
        and bool(re.fullmatch("[a-f0-9]{%d}" % width, value)),
        "Invalid identifier",
    )


def integer(value, maximum, minimum=1):
    require(type(value) is int and minimum <= value <= maximum, "Invalid size")


def declaration(spec, role):
    exact(spec, "type", "bytes", "sha256")
    require(spec["type"] == role, "Unexpected role")
    integer(
        spec["bytes"],
        LIMITS["aerosol_bytes" if role == "aerosol" else "document_bytes"],
    )
    identifier(spec["sha256"], 64)


def sources(job):
    return {"recipe": job["recipe"], **job["inputs"]}


def validate(job):
    """Reject unknown fields and resources before allocating space."""
    analysis = job["kind"] == "analysis"
    exact(
        job,
        "schema_version",
        "submission_id",
        "kind",
        "resources",
        "recipe",
        "inputs",
        "outputs",
        *(("parent",) if analysis else ()),
    )
    require(
        job["schema_version"] == "1" and job["kind"] in KINDS, "Unsupported job"
    )
    _public(name(job["submission_id"]))
    resources = job["resources"]
    exact(resources, "cpus", "backend", "walltime_s", "memory_mib")
    require(resources["backend"] == "numpy", "CPU NumPy required")
    integer(resources["cpus"], 1)
    integer(resources["walltime_s"], LIMITS["walltime_s"])
    integer(resources["memory_mib"], LIMITS["memory_mib"], 64)
    declaration(job["recipe"], KINDS[job["kind"]])
    if analysis:
        exact(job["inputs"])
        exact(job["parent"], *ATTEMPT, "sha256")
        for key in ATTEMPT:
            identifier(job["parent"][key])
        identifier(job["parent"]["sha256"], 64)
        outputs = ["histogram.json"]
    else:
        exact(job["inputs"], "aerosol")
        declaration(job["inputs"]["aerosol"], "aerosol")
        outputs = ["history.analysis", "summary.json"]
    require(job["outputs"] == outputs, "Unsupported products")


def _code_identity():
    """Bind installed admission and recipe implementations without paths."""
    root = Path(__file__).resolve().parents[2]
    return digest(
        {
            path.relative_to(root).as_posix(): sha(path.read_bytes())
            for folder in (root / "recipes", root / "remote" / "_admission")
            for path in folder.glob("*.py")
        }
    )


def plan(endpoint, owner, job, profile=None):
    """Bind content and policy independently of staging locations."""
    validate(job)
    terms = {
        "endpoint": endpoint,
        "owner": owner,
        "job": job,
        "protocol": COMMAND,
        "versions": pins(),
        "registry_sha256": digest(catalog()),
        "code_sha256": _code_identity(),
        "limits": LIMITS.copy(),
        "execution": profile is not None,
        **({"profile": profile} if profile is not None else {}),
        "cost": 0,
        "export": None,
        "retention": "until fixture store removed",
        "cleanup": "manual",
    }
    return {**terms, "plan_sha256": digest(terms)}
