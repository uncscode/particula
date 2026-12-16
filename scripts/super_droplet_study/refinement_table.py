"""Export the audited fixed-step run without drawing any random numbers."""

import csv
import os
import sys
from contextlib import ExitStack, suppress
from io import StringIO
from pathlib import Path

from scripts.super_droplet_study.refinement import verify

SUMMARY = [
    "passes",
    "max_bound",
    "drift",
    "omitted",
    "min_effective",
    "empty_overflow",
    "empty_tail",
]
ENDPOINTS = [
    "number",
    "area",
    "second_moment",
    "water_tail",
    *(
        f"{kind}_cdf_{edge}"
        for kind in ("number", "mass")
        for edge in range(1, 9)
    ),
]


def write_tables(archive, summary, intervals):
    """Write every cohort and all available signed errors in tolerance units."""
    report = verify(archive)
    grid = csv.writer(summary, lineterminator="\n")
    bands = csv.writer(intervals, lineterminator="\n")
    key = ["law", "slots", "ceiling", "steps"]
    grid.writerow(
        [*key, "h_s", "rejections", *SUMMARY, "absolute_band", "time_band"]
    )
    bands.writerow(
        [
            *key,
            "comparison",
            "endpoint",
            "mean",
            "se",
            "multiplier",
            "lower",
            "upper",
        ]
    )
    for cell in report["cells"]:
        design = [cell[k] for k in key]
        grid.writerow(
            [
                *design,
                cell["h"],
                sum(cell["failures"].values()),
                *(cell.get(k) for k in SUMMARY),
                *(cell.get(k, {}).get("worst") for k in ("absolute", "time")),
            ]
        )
        for name in ("absolute", "time"):
            if name not in cell:
                continue
            block = cell[name]
            for endpoint, mean, se in zip(
                ENDPOINTS, block["mean"], block["se"], strict=True
            ):
                width = report["critical"] * se
                bands.writerow(
                    [
                        *design,
                        name,
                        endpoint,
                        mean,
                        se,
                        report["critical"],
                        mean - width,
                        mean + width,
                    ]
                )


def _remove_created(path, created):
    """Leave a replacement alone if the directory entry has changed."""
    with suppress(FileNotFoundError):
        if os.path.samestat(path.lstat(), created):
            path.unlink()


def publish_refinement_tables(folder: Path) -> None:
    """Verify and render both tables before exclusively creating the pair."""
    grid, intervals = StringIO(), StringIO()
    write_tables(folder / "data", grid, intervals)
    with ExitStack() as rollback:
        for name, table in (("grid.csv", grid), ("intervals.csv", intervals)):
            path = folder / name
            with path.open("x", encoding="utf-8", newline="") as output:
                rollback.callback(
                    _remove_created, path, os.fstat(output.fileno())
                )
                text = table.getvalue()
                if output.write(text) != len(text):
                    raise OSError(f"short write to {path}")
        rollback.pop_all()


if __name__ == "__main__":
    publish_refinement_tables(Path(sys.argv[1]))
