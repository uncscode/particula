"""Read the published graph data and write the canonical image assets."""

from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "website/public/study-data/xiong-coated-salt/plot-data.zip"
IMAGES = ROOT / "docs/images/xiong-coated-salt"


def table(name):
    """Load one CSV member of the compressed plot archive."""
    with ZipFile(ARCHIVE) as archive, archive.open(f"{name}.csv") as stream:
        return pd.read_csv(stream)


def save_png(fig, filename, dpi):
    """Use a shared indexed palette for the line drawings and antialiasing."""
    IMAGES.mkdir(parents=True, exist_ok=True)
    path = IMAGES / filename
    fig.savefig(path, dpi=dpi, facecolor="white")
    with Image.open(path) as image:
        indexed = image.convert("RGB").quantize(
            colors=256, dither=Image.Dither.NONE
        )
    indexed.save(path, optimize=True)
