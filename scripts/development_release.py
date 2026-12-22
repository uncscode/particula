"""Plan Particula development builds offline from verified release inputs."""

import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

from scripts.release import version_parts


@dataclass(frozen=True)
class DevelopmentBuild:
    """One build identity, also the record format for verified successes."""

    stable_version: str
    utc_day: str
    commit: str
    version: str


@dataclass(frozen=True)
class DevelopmentPlan:
    """A proposed build or the existing success that explains a skip."""

    action: Literal["build", "skip_retry", "skip_unchanged"]
    build: DevelopmentBuild


def _identity(
    stable_version: str, utc_day: str, commit: str
) -> DevelopmentBuild:
    """Derive a canonical version without consulting the clock or Git."""
    if not isinstance(stable_version, str) or not stable_version.isascii():
        raise ValueError("Expected an ASCII stable version")
    major, minor, _ = version_parts(stable_version)
    # Earlier years would lose a leading zero in the PEP 440 dev number.
    if not isinstance(utc_day, str) or not re.fullmatch(
        r"[1-9][0-9]{3}-[0-9]{2}-[0-9]{2}", utc_day
    ):
        raise ValueError("Expected a UTC day in YYYY-MM-DD form, year >= 1000")
    day = date.fromisoformat(utc_day)
    if (
        not isinstance(commit, str)
        or not re.fullmatch(r"[0-9a-f]{40}", commit)
        or commit == "0" * 40
    ):
        raise ValueError("Expected a full, nonzero lowercase Git commit SHA")
    version = f"{major}.{minor + 1}.0.dev{day:%Y%m%d}"
    return DevelopmentBuild(stable_version, utc_day, commit, version)


def _check_order(previous: DevelopmentBuild, current: DevelopmentBuild) -> None:
    """Reject a decrease in either the UTC day or the full stable version."""
    if current.utc_day < previous.utc_day:
        raise ValueError("UTC day regressed")
    if version_parts(current.stable_version) < version_parts(
        previous.stable_version
    ):
        raise ValueError("Stable version regressed")


def _history(
    successful: list[DevelopmentBuild] | tuple[DevelopmentBuild, ...],
) -> dict[str, DevelopmentBuild]:
    """Validate all records before allowing even a no-op decision."""
    if not isinstance(successful, (list, tuple)):
        raise ValueError("Supply successful builds as a list or tuple")
    by_commit: dict[str, DevelopmentBuild] = {}
    previous = None
    for record in successful:
        if not isinstance(record, DevelopmentBuild) or record != _identity(
            record.stable_version, record.utc_day, record.commit
        ):
            raise ValueError("Invalid successful build identity")
        if previous is not None:
            _check_order(previous, record)
            # With nondecreasing days and stable versions, ties are adjacent.
            if previous.version == record.version:
                raise ValueError(f"Multiple successes for {record.version}")
        if record.commit in by_commit:
            raise ValueError("Multiple successes for one commit")
        by_commit[record.commit] = record
        previous = record
    return by_commit


def plan(
    *,
    stable_version: str,
    utc_day: str,
    commit: str,
    successful: list[DevelopmentBuild] | tuple[DevelopmentBuild, ...],
) -> DevelopmentPlan:
    """Decide whether a verified upstream revision needs a development build.

    Args:
        stable_version: Literal MAJOR.MINOR.PATCH at the requested commit.
        utc_day: Explicit UTC calendar day in YYYY-MM-DD form.
        commit: Full lowercase SHA of the upstream main commit.
        successful: Verified successes in chronological order. Pass an empty
            collection only for a known first run.

    Returns:
        The proposed identity for a build, or the latest success on a skip.

    Raises:
        ValueError: Inputs are invalid, inconsistent, stale or in conflict.
    """
    candidate = _identity(stable_version, utc_day, commit)
    by_commit = _history(successful)
    if successful:
        latest = successful[-1]
        _check_order(latest, candidate)
        if latest.version == candidate.version and latest.commit != commit:
            raise ValueError(f"{candidate.version} belongs to another commit")
    existing = by_commit.get(commit)
    if existing is None:
        return DevelopmentPlan("build", candidate)
    if existing != successful[-1]:
        raise ValueError("Requested commit was superseded by a later success")
    if existing.stable_version != stable_version:
        raise ValueError("One commit cannot have two stable versions")
    if existing == candidate:
        return DevelopmentPlan("skip_retry", existing)
    return DevelopmentPlan("skip_unchanged", existing)
