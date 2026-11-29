"""Replot the published results from the archived figure data."""

import argparse
import csv
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "website/public/study-data/hyytiala-ice-burst/plot-data.zip"
IMAGES = ROOT / "docs/images/hyytiala-ice-burst"


def read(z, filename):
    """Read a named CSV from the plotted-data archive."""
    with (
        z.open(filename) as binary,
        TextIOWrapper(binary, encoding="utf-8") as text,
    ):
        return list(csv.DictReader(text))


def column(rows, key):
    """Convert a numeric column to an array, preserving missing values."""
    return np.array([float(r[key]) if r[key] else np.nan for r in rows])


def utc_axis(ax, ticks):
    """Label minutes since midnight as UTC clock times."""
    ax.set_xticks(ticks, [f"{m // 60:02}:{m % 60:02}" for m in ticks])


def save(fig, output):
    """Write a reproducible vector graphic and release its figure."""
    # Preserve vector text and remove run timestamps from publication assets.
    fig.savefig(output, metadata={"Date": None})
    plt.close(fig)
    output.write_bytes(
        b"\n".join(line.rstrip() for line in output.read_bytes().split(b"\n"))
    )


def burst(z, output):
    """Compare camera flux with the fitted arrival and release histories."""
    rows = read(z, "ground-flux.csv")
    x = column(rows, "start_utc_min") + 2.5
    y = read(z, "release-yield.csv")
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.9, 6.6), layout="constrained")
    for start in (900, 940, 970, 1000):
        a.axvspan(start, start + 10, facecolor="#e8edeb", zorder=0)
    a.axvline(1030, color="#667872", ls=":", lw=1.2)
    a.plot(
        x,
        column(rows, "measured"),
        "o-",
        color="#18322d",
        ms=3,
        label="Ground camera",
    )
    a.plot(
        x,
        column(rows, "variable_supply"),
        color="#08786c",
        ls="-",
        label="Vary visible supply",
    )
    a.plot(
        x,
        column(rows, "constant_yield"),
        color="#c2410c",
        ls="--",
        label="Vary fall times",
    )
    a.plot(
        x,
        column(rows, "peak_withheld"),
        color="#4338ca",
        ls=":",
        label="Withhold the peak",
    )
    a.legend(ncol=2, loc="upper right", fontsize=10)
    a.set(
        title="Can the fit recover the burst and its quiet tail?",
        ylabel="Crystal flux (m⁻² s⁻¹)",
        xlim=(889, 1075),
        ylim=(0, 4250),
    )
    utc_axis(a, [900, 930, 960, 990, 1020, 1050, 1070])
    for field, label in (
        ("central", "Central fall times"),
        ("half_depth", "Half the release height"),
        ("long_transit", "40% longer flight"),
    ):
        b.plot(column(y, "release_utc_min"), column(y, field), label=label)
    b.set(
        title="When would the supply of visible ice have risen?",
        ylabel="Fitted crystals per\ninferred breakup pair",
        xlabel="16 February 2024 (UTC)",
        xlim=(870, 1020),
        ylim=(0, 27),
    )
    utc_axis(b, [870, 900, 930, 960, 990, 1020])
    b.legend(loc="upper right", fontsize=10)
    save(fig, output)


def footprints(z, output):
    """Show the weather-radar field, predicted crossings and local echoes."""
    grid = read(z, "radar-grid.csv")
    east = np.unique(column(grid, "east_km"))
    north = np.unique(column(grid, "north_km"))
    field = column(grid, "measured_dbz").reshape(len(north), len(east))
    fig = plt.figure(figsize=(9.8, 5.0), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.4])
    a = fig.add_subplot(gs[:, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, 1], sharex=b)
    im = a.imshow(
        field,
        origin="lower",
        interpolation="nearest",
        cmap="Blues",
        extent=(east[0] - 0.5, east[-1] + 0.5, north[0] - 0.5, north[-1] + 0.5),
        vmin=12,
        vmax=27,
    )
    a.grid(False)
    a.set(
        title="Modeled crossings at 409 m",
        xlabel="East of camera (km)",
        ylabel="North of camera (km)",
    )
    for r in [
        dict(east_km=0, north_km=0, **{"class": "station"}),
        *read(z, "crossings.csv"),
    ]:
        x, y = float(r["east_km"]), float(r["north_km"])
        label, marker, color, dy = {
            "station": ("Camera / radar", "o", "#18322d", 6),
            "parent": ("Pellet halves", "s", "#c2410c", -13),
            "crystal": ("Crystals", "D", "#08786c", -13),
        }[r["class"]]
        if r["class"] != "station":
            a.plot([x, 0], [y, 0], ls=":", color=color)
        a.plot(x, y, marker=marker, mec="white", color=color, ms=7)
        a.annotate(
            label,
            (x, y),
            xytext=(4, dy),
            textcoords="offset points",
            fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9),
        )
    cb = fig.colorbar(im, ax=a, orientation="horizontal", shrink=0.85)
    cb.set_label("15:40 UTC bulk reflectivity (dBZ)", fontsize=11)
    echo = read(z, "radar-echo.csv")
    b.plot(
        column(echo, "start_utc_min") + 2.5,
        column(echo, "measured_excess_mm6_m3") * 1000,
        "o-",
        ms=3,
    )
    b.set(
        title="Ice-sensitive radar echo over the camera",
        ylabel="Slow excess\n(10⁻³ mm⁶ m⁻³)",
    )
    flux = [
        r
        for r in read(z, "ground-flux.csv")
        if 890 <= int(r["start_utc_min"]) < 1020
    ]
    c.plot(
        column(flux, "start_utc_min") + 2.5,
        column(flux, "measured"),
        "o-",
        color="#18322d",
        ms=3,
    )
    c.set(
        title="Crystals measured at the surface",
        ylabel="Flux (m⁻² s⁻¹)",
        xlabel="16 February 2024 (UTC)",
    )
    for ax in (b, c):
        ax.axvspan(950, 960, color="#e9dfc8", alpha=0.65, zorder=0)
        ax.set_xlim(890, 1020)
        utc_axis(ax, [900, 930, 960, 990, 1020])
    b.tick_params(labelbottom=False)
    save(fig, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=IMAGES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        plt.style.context("particula.default"),
        matplotlib.rc_context(
            {"svg.fonttype": "none", "svg.hashsalt": "hyytiala-ice-burst"}
        ),
        ZipFile(args.archive) as z,
    ):
        burst(z, args.output / "burst.svg")
        footprints(z, args.output / "footprints.svg")
