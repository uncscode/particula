"""Read the two lidar windows and meteorological inputs without extraction."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np

DATA = (
    Path(__file__).resolve().parents[2] / "website/public/study-data/wuhan-ice"
)
SOURCE = DATA / "source-data.zip"


def channels(date):
    """Return photon counts, clipping flags and per-column backgrounds."""
    result = {}
    with ZipFile(SOURCE) as archive:
        for key in ("1_PC", "2_PC", "clip1", "clip2", "bg1_PC", "bg2_PC"):
            with archive.open(f"{date}/{key}.npy") as member:
                result[key] = np.load(member, allow_pickle=False)
    return result
