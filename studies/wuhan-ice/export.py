"""Export figure inputs and numerical checks from a completed replay."""

import csv
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def subset(name, fields, keep):
    """Preserve file order and the original numeric strings."""
    out = io.StringIO()
    writer = csv.DictWriter(
        out, fields.split(), extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    with Path(name).open() as source:
        writer.writerows(row for row in csv.DictReader(source) if keep(row))
    return out.getvalue().encode()


def plotted_path(row):
    """Keep the four trajectories displayed in the humidity comparison."""
    return (row["key"], row["down"], row["mode"], row["goal"]) in {
        ("June_IGRA", "0.25", "0", "launch"),
        ("June_IGRA", "0.25", "0", "y60"),
        ("June_IGRA", "0.25", "1", "y60"),
        ("June_30.5_114.5", "0.0", "0", "y60"),
    }


def export():
    """Save plotted coordinates and compact evidence behind the text."""
    tables = {
        name + ".csv": Path(name + ".csv").read_bytes()
        for name in (
            "challenge",
            "challenge_check",
            "independent",
            "late",
            "lidar",
            "peaks",
            "reference",
            "ridges",
            "screen",
            "support",
            "timing",
            "vertical",
            "peak_choice",
        )
    }
    tables["profiles.csv"] = subset(
        "profiles.csv",
        "profile z_m RHi",
        lambda r: r["profile"].startswith("June"),
    )
    tables["paths.csv"] = subset(
        "paths.csv", "key down mode goal seconds distance", plotted_path
    )
    tables["signal.csv"] = subset(
        "signal.csv", "width minute gate ratio", lambda r: r["width"] == "1"
    )
    tables["track.csv"] = subset(
        "track.csv",
        "mass minute descent width offset",
        lambda r: r["width"] == "1" and r["offset"] == "0",
    )
    fields = "profile speed down scale mode fixed r0 state distance seconds radius east_km y60 fraction"
    tables["controls.csv"] = subset(
        "controls0.0625.csv",
        fields,
        lambda r: r["mode"] == "0"
        and (
            r["profile"].endswith("IGRA")
            or (
                r["profile"].startswith(("June", "J_"))
                and float(r["speed"]) == 2.5
                and float(r["down"]) == 0
            )
        ),
    )
    for step in ("1.0", "0.25", "0.0625"):
        name = f"cuts{step}.csv"
        tables[name] = subset(
            name,
            fields,
            lambda r: 0.075 <= float(r["down"]) <= 0.080
            or 0.690 <= float(r["scale"]) <= 0.694,
        )
    with ZipFile("figure-data.zip", "w") as out:
        for name, data in sorted(tables.items()):
            assert len(data.splitlines()) > 1, name
            out.writestr(ZipInfo(name), data, ZIP_DEFLATED, 9)


if __name__ == "__main__":
    export()
