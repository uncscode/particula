"""Bind a trusted child script to one completed, immutable parent attempt."""

import shutil
from pathlib import Path

from particula.remote import _evidence
from particula.remote._records import (
    ComputeError,
    digest,
    directory,
    fingerprint,
    name,
    read,
    regular,
    require,
)


def binding(run: dict, manifest: dict) -> dict:
    """Pin every output, including those that never leave the host."""
    require("parent" not in run, "Expected a simulation, not another analysis")
    return {
        **_evidence.identifiers(run),
        "manifest_sha256": digest(manifest),
        "files": manifest["files"],
    }


def request_hash(job: dict, parent: dict | None) -> str:
    """Preserve v1 request identities for independent workloads."""
    return digest(job if parent is None else {"job": job, "parent": parent})


def bind(plan: dict, parent: dict | None) -> dict:
    """Include the script, arguments, resources and parent in approval."""
    if parent is None:
        return plan
    job = plan["job"]
    require(job["kind"] == "script", "Only trusted scripts can analyze results")
    require(
        digest(job["submission_id"]) != parent["run_id"],
        "Use a new submission ID",
        "conflict",
    )
    terms = {k: v for k, v in plan.items() if k != "plan_sha256"}
    terms.update(
        parent=parent,
        request_sha256=request_hash(job, parent),
        scientific_sha256=digest([plan["scientific_sha256"], parent]),
        parent_bytes=sum(item["bytes"] for item in parent["files"]),
    )
    return {**terms, "plan_sha256": digest(terms)}


def check_parent(run: dict, attempt: Path, *, stage: bool = False) -> None:
    """Check original evidence and a physically separate child snapshot."""
    if "parent" not in run:
        return
    try:
        parent = run["parent"]
        root = attempt.parents[2]
        path = directory(root / name(parent["run_id"]))
        source = directory(
            directory(path / "attempts") / name(parent["attempt"])
        )
        original = read(path / "compute-run.json")
        require(
            binding(original, _evidence.verify(original, source)) == parent,
            "Changed parent evidence",
        )
        snapshot = attempt / "parent"
        if stage:
            snapshot.mkdir()
        for item in parent["files"]:
            target = directory(snapshot) / name(item["path"])
            if stage:
                shutil.copyfile(regular(source / "work" / target.name), target)
            require(
                fingerprint(target) == {k: item[k] for k in ("bytes", "sha256")}
                and target.stat().st_nlink == 1,
                "Changed analysis input",
            )
        require(
            len(list(snapshot.iterdir())) == len(parent["files"]),
            "Unexpected snapshot files",
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        FileNotFoundError,
        NotADirectoryError,
    ) as error:
        raise ComputeError("integrity", "Parent or snapshot changed") from error
