"""Publish the compact figure and summary tables from a completed replay."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.pi_chamber_lidar.data import FIGURE_DATA

# Curves, selected settings and summaries used by the figures and report.
TABLES = (
    "comparison_lidar.csv",
    "comparison_metrics.csv",
    "comparison_spectra.csv",
    "counter_placement.csv",
    "extinction_anchor.csv",
    "interface_heights.csv",
    "interior_lidar_change.csv",
    "liquid_water_comparison.csv",
    "selected-flow.json",
    "selected-wet-sources.csv",
    "size_optics.csv",
    "water_constraint_scores.csv",
    "water_refinement.csv",
)


def pack(results: Path, output: Path) -> None:
    """Write a deterministic ZIP and publish only after all inputs are read."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        with ZipFile(staged, "w") as archive:
            for name in TABLES:
                info = ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o644 << 16
                archive.writestr(
                    info,
                    (results / name).read_bytes(),
                    compress_type=ZIP_DEFLATED,
                    compresslevel=9,
                )
        staged.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, default=FIGURE_DATA)
    args = parser.parse_args()
    pack(args.results, args.output)
