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


def remote_binding(
    run: dict, manifest: dict, status: dict, attempt: Path
) -> dict:
    """Pin the workstation's verified record of the resolved worker plan."""
    completion = read(attempt / "completion.json")
    require(
        digest(completion) == status["completion_sha256"],
        "Changed worker completion",
        "integrity",
    )
    require(
        "reservation_sha256" in completion,
        "This worker did not record the parent reservation",
        "unavailable",
    )
    return {
        **binding(run, manifest),
        "reservation_sha256": completion["reservation_sha256"],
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


def _reservation(original: dict, run: dict, source: Path) -> None:
    """Check local plan terms or the worker's original approved request."""
    require(
        digest(original["job"]) == run["parent"]["request_sha256"],
        "Changed parent job",
    )
    if "parent_attempt" in run:
        # Lookup already validated the parent's store, including legacy
        # Windows directory IDs. Its approved plan pins that exact spelling.
        reserved = {"run_id", "attempt", "parent_attempt", "plan_sha256"}
        terms = {k: v for k, v in original.items() if k not in reserved}
        require(
            original["parent_attempt"] is None
            and original["identity"]
            == {**run["identity"], "endpoint": original["identity"]["endpoint"]}
            and digest(terms) == run["parent"]["plan_sha256"],
            "Changed parent plan",
        )
    else:
        # Remote workers resolve local terms but retain the workstation's
        # approval digest. Check the transferred request against both.
        request = read(source / "request.json")
        identity = run["identity"]
        if "slurm_site" in run:
            # Allocations can move between nodes on the same shared mount.
            require(
                request.get("slurm_site")
                == original.get("slurm_site")
                == run["slurm_site"],
                "Changed parent site",
            )
            identity = {**identity, "host": original["identity"]["host"]}
        require(
            original["identity"] == identity
            and digest(original) == run["parent"]["reservation_sha256"]
            and _evidence.identifiers(request)
            == _evidence.identifiers(original)
            and digest(request["job"]) == original["request_sha256"]
            and request["scientific_sha256"] == original["scientific_sha256"]
            and request["versions"] == original["environment"]["versions"],
            "Changed parent request",
        )


def check_parent(
    run: dict,
    attempt: Path,
    *,
    stage: bool = False,
    expected: str | None = None,
) -> str | None:
    """Check the original reservation, closed evidence and isolated snapshot."""
    if "parent" not in run:
        return None
    try:
        parent = run["parent"]
        root = attempt.parents[2]
        path = directory(root / name(parent["run_id"]))
        source = directory(
            directory(path / "attempts") / name(parent["attempt"])
        )
        record = path / "compute-run.json"
        original = read(record)
        checksum = fingerprint(record)["sha256"]
        require(expected is None or checksum == expected, "Changed reservation")
        _reservation(original, run, source)
        observed = binding(original, _evidence.verify(original, source))
        if "parent_attempt" not in run:
            observed["reservation_sha256"] = checksum
        require(observed == parent, "Changed parent evidence")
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
        return checksum
    except (
        ValueError,
        KeyError,
        TypeError,
        FileNotFoundError,
        NotADirectoryError,
    ) as error:
        raise ComputeError("integrity", "Parent or snapshot changed") from error
