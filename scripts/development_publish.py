"""Offline decisions for one development wheel. No upload or mutation API."""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

from scripts.development_evidence import (
    Candidate,
    positive,
    read_json,
    require,
    utc,
    verify_preview,
)
from scripts.release import REPOSITORY


def _capacity(size: int, capacity: dict) -> None:
    """Account separately for yanked storage and outstanding reservations."""
    usage = ("active", "yanked", "pending")
    if set(capacity) != {
        "file_limit",
        "project_limit",
        "stable_reserve",
        *usage,
    }:
        raise ValueError("Missing or unexpected capacity fields")
    file_limit = positive(capacity["file_limit"])
    project_limit = positive(capacity["project_limit"])
    required = positive(size) + positive(capacity["stable_reserve"])
    for key in usage:
        value = capacity[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"Unknown or invalid {key} bytes")
        required += value
    if size > file_limit or required > project_limit:
        raise ValueError("Insufficient file or project capacity")


def _existing(candidate: Candidate, index: dict, now: datetime) -> datetime:
    """Match the complete PyPI version response, including yanking state."""
    require(index, status=200)
    release = index["response"]
    require(
        release["info"],
        name="particula",
        version=candidate.build.version,
        yanked=False,
    )
    (file,) = release["urls"]
    require(
        file,
        filename=candidate.filename,
        size=positive(len(candidate.wheel)),
        packagetype="bdist_wheel",
        yanked=False,
    )
    require(file["digests"], sha256=candidate.sha256)
    uploaded = utc(file["upload_time_iso_8601"])
    if not candidate.completed <= uploaded <= now:
        raise ValueError("Unexpected upload time")
    return uploaded


def preflight(candidate: Candidate, snapshot: dict) -> str:
    """Report a duplicate or simulate a first attempt. Never authorize one."""
    now = utc(snapshot["as_of"])
    index = snapshot["index"]
    require(index, project="particula", version=candidate.build.version)
    if index["status"] == 200:
        _existing(candidate, index, now)
        return "already_present"
    # A missing release alone cannot establish that no upload was attempted.
    require(index, status=404, response=None)
    if (
        set(snapshot) != {"index", "as_of", "journal", "capacity"}
        or set(index) != {"project", "version", "status", "response"}
        or set(snapshot["journal"]) != {"state", "identity"}
    ):
        raise ValueError("Ambiguous first attempt")
    require(
        snapshot["journal"],
        state="never_attempted",
        identity=candidate.identity,
    )
    if not candidate.completed <= now < candidate.expires:
        raise ValueError("Preview unavailable at decision time")
    _capacity(len(candidate.wheel), snapshot["capacity"])
    return "dry_run_only"


def reconcile(
    candidate: Candidate, snapshot: dict, downloaded: bytes
) -> datetime:
    """Require matching public bytes AND independently verified provenance.

    The trusted journal records the attempt before upload. A separate verifier
    supplies publisher evidence after checking the attestation and run.
    A missing or inconsistent input leaves the attempt unresolved.
    """
    journal = snapshot["journal"]
    run_id = positive(journal["publisher_run_id"])
    require(journal, state="started", identity=candidate.identity)
    require(
        snapshot["publisher"],
        repository=REPOSITORY,
        workflow=".github/workflows/development-publish.yml",
        ref="refs/heads/main",
        environment="pypi-development",
        publisher_run_id=run_id,
        attempt=1,
        verified=True,
        identity=candidate.identity,
    )
    index = snapshot["index"]
    require(index, project="particula", version=candidate.build.version)
    uploaded = _existing(candidate, index, utc(snapshot["as_of"]))
    if downloaded != candidate.wheel:
        raise ValueError("Public bytes differ from preserved preview")
    return uploaded


def retention_due(
    candidate: Candidate, snapshot: dict, downloaded: bytes
) -> bool:
    """Review only. Incomplete evidence is an error and excludes a release."""
    # Reconciliation requires exactly one file. Extra files quarantine the
    # entire release, even when the original wheel is old enough.
    last_upload = reconcile(candidate, snapshot, downloaded)
    return utc(snapshot["as_of"]) - last_upload >= timedelta(days=90)


def main() -> None:
    """Print evidence or an offline decision. Any failure blocks processing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("inspect", "preflight", "reconcile", "review")
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("run_id", type=int)
    parser.add_argument("commit")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--download", type=Path)
    args = parser.parse_args()
    if (args.snapshot is not None) != (args.mode != "inspect") or (
        args.download is not None
    ) != (args.mode in ("reconcile", "review")):
        parser.error("Supply only the evidence required by the selected mode")
    candidate = verify_preview(args.directory, args.run_id, args.commit)
    if args.mode == "inspect":
        print(json.dumps(candidate.identity, sort_keys=True))
        return
    snapshot = read_json(args.snapshot.read_bytes())
    if args.mode == "preflight":
        print(preflight(candidate, snapshot))
    elif args.mode == "reconcile":
        print(
            reconcile(
                candidate, snapshot, args.download.read_bytes()
            ).isoformat()
        )
    elif retention_due(candidate, snapshot, args.download.read_bytes()):
        print("review_only", candidate.build.version)
    else:
        print("too_recent")


if __name__ == "__main__":
    main()
