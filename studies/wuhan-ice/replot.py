"""Replot only. Read the saved trajectories and uncalibrated signals."""

import runpy
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/wuhan-ice/figure-data.zip"
OUT = ROOT / "docs/images/wuhan-ice"


def read(name):
    """Read the saved rows in acquisition or integration order."""
    with ZipFile(DATA) as tables, tables.open(name) as stream:
        return pl.read_csv(stream)


def save(fig, name, dpi):
    """Keep the original pixel grid and lossless color values."""
    fig.savefig(OUT / name, dpi=dpi, pil_kwargs={"lossless": True, "method": 6})
    plt.close(fig)


mpl.rcParams.update(
    {
        "svg.hashsalt": "wuhan",
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)
ink = "#243E43"
teal = "#135963"
rust = "#A44D21"
slate = "#617679"
runpy.run_path(str(Path(__file__).with_name("toc.py")), run_name="__main__")
fig, axes = plt.subplots(
    1, 2, figsize=(10, 4.25), layout="constrained", width_ratios=[0.87, 1.5]
)
a = read("profiles.csv")
ax = axes[0]
for i, k in enumerate(a["profile"].unique().sort()):
    if not k.startswith("June"):
        continue
    g = a.filter(pl.col("profile") == k)
    sonde = k.endswith("IGRA")
    ax.plot(
        100 * g["RHi"],
        g["z_m"] / 1000,
        color=rust if sonde else teal,
        alpha=1 if sonde else 0.45,
        lw=2 if sonde else 1.25,
        label="Regional balloon"
        if sonde
        else "ERA5 · nine cells"
        if i == 0
        else None,
    )
ax.axvline(100, lw=1, ls=":", c=ink)
ax.legend(frameon=False, loc="lower left", fontsize=9)
ax.set(
    xlabel="Relative humidity over ice (%)",
    ylabel="Height (km)",
    ylim=(6.3, 7.8),
    xlim=(20, 110),
)
ax.set_title("A   Dry air above 7.3 km", loc="left", weight="bold", fontsize=11)
ax = axes[1]
paths = read("paths.csv")
for key, d, goal, mode, lab, color, style in [
    ("June_IGRA", 0.25, "launch", 0, "Launch speed", slate, "--"),
    ("June_IGRA", 0.25, "y60", 0, "First minute", rust, "-"),
    ("June_IGRA", 0.25, "y60", 1, "Weaker ventilation", ink, ":"),
    ("June_30.5_114.5", 0.0, "y60", 0, "ERA5 + grid wind", teal, "-."),
]:
    g = paths.filter(
        (pl.col("key") == key)
        & (pl.col("down") == d)
        & (pl.col("goal") == goal)
        & (pl.col("mode") == mode)
    )
    stop = read("timing.csv").filter(
        (pl.col("key") == key)
        & (pl.col("down") == d)
        & (pl.col("goal") == goal)
        & (pl.col("mode") == mode)
    )
    ax.plot(
        np.r_[g["seconds"], stop["end_s"]] / 60,
        7.8 - np.r_[g["distance"], stop["distance"]] / 1000,
        style,
        c=color,
        lw=2,
        label=lab,
    )
    if goal == "launch":
        ax.scatter(
            stop["end_s"][0] / 60,
            7.8 - stop["distance"][0] / 1000,
            marker="x",
            s=60,
            c=slate,
        )
ax.scatter([12, 14], [6.3] * 2, marker="^", color=ink, s=45)
ax.text(13, 6.22, "12 / 14 min", ha="center", fontsize=9)
ax.axhline(6.3, color=slate, lw=0.7)
ax.set(
    xlabel="Minutes after 21:25 local time", ylim=(6.15, 7.82), xlim=(-0.3, 21)
)
ax.legend(frameon=False, loc="upper right", fontsize=9)
ax.set_title(
    "B   One sphere disappears. Three reach cloud top.",
    loc="left",
    weight="bold",
    fontsize=11,
)
save(fig, "crossing.webp", 165)
fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
signal = read("signal.csv").filter(pl.col("width") == 1)
mat = np.full((64, 15), np.nan)
for i in range(15):
    g = signal.filter(pl.col("minute") == 25 + i)
    mat[263 - g["gate"].to_numpy(), i] = g["ratio"] / g["ratio"].max()
cmap = LinearSegmentedColormap.from_list(
    "ice", ["#f5f7f6", "#97cac5", "#227b83", "#113542"]
)
im = ax.imshow(
    mat,
    extent=(-0.5, 14.5, 1725, -195),
    aspect="auto",
    interpolation="none",
    vmin=0,
    vmax=1,
    cmap=cmap,
)
fig.colorbar(im, ax=ax, label="Channel ratio / minute maximum", shrink=0.79)
g = read("lidar.csv").filter(
    (pl.col("width") == 1)
    & (pl.col("feature") == "ratio")
    & (pl.col("date") == 20190601)
    & pl.col("offset").is_between(0, 14)
)
ax.scatter(
    g["offset"],
    g["descent_m"],
    label="Strongest ratio",
    c="white",
    edgecolors=ink,
    s=33,
    zorder=4,
)
p = read("peaks.csv").filter(
    (pl.col("width") == 1)
    & pl.col("gate").is_in([216, 213, 208])
    & (pl.col("minute") < 39)
)
ax.scatter(
    p["minute"] - 25,
    p["descent"],
    label="Lower local peaks",
    marker="s",
    c="#ffd589",
    edgecolors=ink,
    s=39,
    zorder=4,
)
g = read("track.csv").filter((pl.col("width") == 1) & (pl.col("offset") == 0))
for mass, style, co in zip(
    [g["mass"].min(), g["mass"].max()],
    ["-", "--"],
    [rust, "#742662"],
    strict=True,
):
    d = g.filter(pl.col("mass") == mass)
    ax.plot(
        d["minute"],
        d["descent"],
        style,
        lw=2,
        color=co,
        label=f"Model · {mass:.1f} µg delivered",
    )
ax.axhline(1500, ls=":", c=slate)
ax.set(
    xlabel="Minutes after 21:25 local time",
    ylabel="Descent from the starting gate (m)",
    xticks=np.arange(0, 15, 2),
    ylim=(1680, -120),
)
ax.legend(loc="lower left", framealpha=0.95, fontsize=9)
save(fig, "returns.webp", 160)
