"""Rebuild the website ZIP with both scaling scripts and saved trials."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.gpu_studies.timing_reports import ARCHIVE, DATA, REPORTS
from scripts.study_downloads import write_zip


def write_scaling_zip(archive, root, reports_dir=None):
    """Bundle both particle-scaling analyses and their saved measurements."""
    directory = Path("scripts/gpu_studies")
    paths = [
        directory / f"{name}.py"
        for name in (
            "__init__",
            "maximum_extent",
            "extent_worker",
            "extent_figure",
            "timing_reports",
            "condensation_reduction_figure",
            "coagulation_work_split_figure",
            "coagulation_work_splits",
            "condensation_reductions",
            "worker",
            "cases",
            "validation",
        )
    ]
    entries = {p.as_posix(): (root / p).read_bytes() for p in paths}
    if reports_dir is None:
        with ZipFile(archive) as previous:
            for name in REPORTS:
                member = (DATA / name).as_posix()
                entries[member] = previous.read(member)
    else:
        for name in REPORTS:
            entries[(DATA / name).as_posix()] = (
                reports_dir / name
            ).read_bytes()
    entries["scripts/__init__.py"] = ""
    entries["README.md"] = (
        root / directory / "particle-scaling.md"
    ).read_bytes()
    entries["LICENSE"] = (root / "license").read_bytes()
    with TemporaryDirectory(dir=archive.parent) as directory_name:
        temporary = Path(directory_name) / archive.name
        write_zip(temporary, entries)
        temporary.replace(archive)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports-dir",
        type=Path,
        help="Replace the six published JSON reports from this directory",
    )
    archive = root / ARCHIVE
    archive.parent.mkdir(parents=True, exist_ok=True)
    write_scaling_zip(archive, root, parser.parse_args().reports_dir)
