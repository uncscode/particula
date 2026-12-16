"""Export the audited fixed-step run without drawing any random numbers."""

import csv
import sys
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


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with (
        (folder / "grid.csv").open("x") as grid_file,
        (folder / "intervals.csv").open("x") as band_file,
    ):
        write_tables(folder / "data", grid_file, band_file)
