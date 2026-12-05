"""Read local timing reports or published samples from the website ZIP."""

import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("docs/data/gpu")
ARCHIVE = Path(
    "website/public/study-data/prepared-scaling/particle-scaling.zip"
)
REPORTS = (
    "condensation-reductions-1828.json",
    "coagulation-work-splits-1830.json",
    "extent-boxes.json",
    "extent-upper.json",
    "extent-slots.json",
    "extent-single-upper.json",
)


def read_report(path):
    """Prefer the specified JSON file; load a bundled reference if requested."""
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        if path.resolve().parent != ROOT / DATA or path.name not in REPORTS:
            raise
    with ZipFile(ROOT / ARCHIVE) as archive:
        return json.loads(archive.read((DATA / path.name).as_posix()))
