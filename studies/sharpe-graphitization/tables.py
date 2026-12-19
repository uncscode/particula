"""Deterministic table archives shared by analysis and plotting."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/sharpe-graphitization"
FIGURES = ROOT / "docs/images/sharpe-graphitization"


def read(archive, name):
    """Load one named table, keeping scan identifiers as strings."""
    with ZipFile(archive) as bundle, bundle.open(name + ".csv") as stream:
        return pl.read_csv(stream, infer_schema_length=None)


def write(archive, tables):
    """Keep float precision, stable member ordering and constant timestamps."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w") as bundle:
        for name, frame in sorted(tables.items()):
            if not frame.height or any(frame.null_count().row(0)):
                raise ValueError(f"Empty or incomplete table {name}")
            for key in frame.select(pl.selectors.float()).columns:
                if not frame[key].is_finite().all():
                    raise ValueError(f"Nonfinite {name} {key}")
            bundle.writestr(
                ZipInfo(name + ".csv"),
                frame.write_csv(),
                compress_type=ZIP_DEFLATED,
                compresslevel=9,
            )
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        for name, frame in tables.items():
            assert bundle.read(name + ".csv") == frame.write_csv().encode()
