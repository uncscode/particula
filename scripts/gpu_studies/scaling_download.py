"""Rebuild the website ZIP with both scaling scripts and saved trials."""

from pathlib import Path

from scripts.study_downloads import write_zip


def write_scaling_zip(archive, root):
    """Bundle both particle-scaling analyses and their saved measurements."""
    directory = Path("scripts/gpu_studies")
    paths = [
        directory / f"{name}.py"
        for name in (
            "__init__",
            "maximum_extent",
            "extent_worker",
            "extent_figure",
            "coagulation_work_splits",
            "condensation_reductions",
            "worker",
            "cases",
            "validation",
        )
    ]
    paths += [
        Path("docs/data/gpu") / f"extent-{name}.json"
        for name in ("boxes", "upper", "slots", "single-upper")
    ]
    entries = {p.as_posix(): (root / p).read_bytes() for p in paths}
    entries["scripts/__init__.py"] = ""
    entries["README.md"] = (
        root / directory / "particle-scaling.md"
    ).read_bytes()
    entries["LICENSE"] = (root / "license").read_bytes()
    write_zip(archive, entries)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    archive = (
        root / "website/public/study-data/prepared-scaling/particle-scaling.zip"
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    write_scaling_zip(archive, root)
