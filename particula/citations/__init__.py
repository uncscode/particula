"""Offline citation reports and explicit collection of successful calls."""

from pathlib import Path

from . import _runs
from ._collection import collect
from ._runs import Report

__all__ = ["Report", "collect", "combine", "load"]


def combine(*reports: Report) -> Report:
    """Select frozen reports, preserving their labels and source executions."""
    labels: dict[str, str] = {}
    snapshots: list[_runs.Snapshot] = []
    for report in reports:
        snapshots.extend(report.snapshots())
        for execution, label in report.data()["labels"].items():
            if labels.setdefault(execution, label) != label:
                raise ValueError("Conflicting labels for selected execution")
    return _runs.combine(snapshots, labels=labels)


def load(path: str | Path, *, analysis: str | Path | None = None) -> Report:
    """Read a frozen report and optionally verify its local analysis binding.

    A bound report selects one result and may include its linked input
    snapshots. Verification checks the selected result against the supplied
    archive. A detached read leaves the binding unverified.
    """
    return _runs.load(
        Path(path), artifact=None if analysis is None else Path(analysis)
    )
