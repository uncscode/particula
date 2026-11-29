"""Locate Π Chamber downloads and read their members without extraction."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
DOWNLOADS = ROOT / "website/public/study-data/pi-chamber-lidar"
SOURCE_DATA = DOWNLOADS / "source-data.zip"
FIGURE_DATA = DOWNLOADS / "figure-data.zip"


def member(source: Path, name: str) -> BytesIO:
    """Open a small study input from a ZIP or a loose replay directory."""
    if source.is_dir():
        path = source / name
        # Older --data directories override observations only.
        if path.is_file() or not name.startswith("reference/"):
            return BytesIO(path.read_bytes())
        source = SOURCE_DATA
    with ZipFile(source) as archive:
        return BytesIO(archive.read(name))
