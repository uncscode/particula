"""Rebuild the standalone cloud schematic from the saved Wuhan comparisons."""

import csv
from io import TextIOWrapper
from pathlib import Path
from string import Template
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/wuhan-ice/figure-data.zip"
OUT = ROOT / "docs/images/wuhan-ice"


def matching(name, **keys):
    """Require a unique row for each label."""
    with ZipFile(DATA) as tables, tables.open(name) as table:
        (match,) = (
            row
            for row in csv.DictReader(TextIOWrapper(table))
            if all(row[key] == value for key, value in keys.items())
        )
    return match


def render():
    """Use the timed crossing and the measured ratio peak."""
    case = matching(
        "timing.csv", key="June_IGRA", mode="0", down="0.25", goal="840"
    )
    peak = matching(
        "lidar.csv", date="20190601", width="1", feature="ratio", offset="1"
    )
    assert (
        case["arrived"] == "true" and abs(float(case["distance"]) - 1500) < 0.01
    )
    brand = (ROOT / "particula/plotting/brand/dots.svg").read_text()
    dots = (
        '<g fill="#115f5a" transform="scale(.46)">'
        + brand.split(">", 1)[1].split("</svg>")[0]
        + "</g>"
    )
    svg = Template(
        Path(__file__).with_name("toc.svg.in").read_text()
    ).substitute(
        minutes=round(float(case["end_s"]) / 60),
        observed=int(peak["descent_m"]),
        model=round(float(case["y60"])),
        dots=dots,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "toc.svg").write_text(svg)


if __name__ == "__main__":
    render()
