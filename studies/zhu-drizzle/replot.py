# %%
"""Only saved tables and the specified analytic slab. No simulation."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[2]
out = root / "docs/images/zhu-drizzle"
tables = root / "website/public/study-data/zhu-drizzle/figure-data.zip"


def table(name):
    """Read one verified study table without a simulation."""
    import hashlib

    with ZipFile(tables) as z:
        key = "results/" + name
        expected = {
            k: v
            for v, k in (
                line.split()
                for line in z.read("SHA256SUMS").decode().splitlines()
            )
        }
        raw = z.read(key)
        if hashlib.sha256(raw).hexdigest() != expected[key]:
            raise ValueError(key)
        return pl.read_csv(raw)


ink = "#153044"
teal = "#00796c"
orange = "#bd481a"
blue = "#2958a3"
plt.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8ba0a8",
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.titlesize": 13,
    }
)


def finish(fig, filename):
    """Save a labeled pair of panels."""
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4eaee", lw=0.8)
        ax.tick_params(length=3)
    fig.savefig(
        out / filename,
        dpi=165,
        bbox_inches="tight",
        pad_inches=0.16,
        pil_kwargs={"lossless": True},
    )
    plt.close(fig)


fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 4.0), layout="constrained")
p = table("profiles.csv").filter(
    (pl.col("case") == "cloud") & (pl.col("s") == 36000)
)
for method, label, color in [
    ("projected", "Exact cell means", teal),
    ("archive", "Zhu archive", orange),
    ("implicit", "Study upwind", blue),
]:
    s = p.filter(pl.col("method") == method)
    a.stairs(
        s["f"].to_numpy(),
        np.arange(25) * 100,
        orientation="horizontal",
        color=color,
        linestyle="--" if method == "implicit" else "-",
        lw=2.2,
        label=label,
        baseline=None,
    )
a.set(
    xlim=(0, 0.67),
    ylim=(800, 2200),
    xlabel="Concentration relative to initial peak",
    ylabel="Altitude (m)",
)
a.xaxis.set_major_formatter(PercentFormatter(1))
a.set_title("Cloud layer after 10 hours", loc="left")
a.legend(loc="lower right", fontsize=9.5)
d = table("columns.csv").filter(pl.col("case") == "drizzle")
x = d["s"].to_numpy() / 60
b.plot(
    [0, 2000 / 18, 2100 / 18, 290],
    [1, 1, 0, 0],
    color=teal,
    lw=2.5,
    label="Exact slab",
)
b.plot(x, d["study"], color=blue, lw=2, label="Study upwind")
b.plot(
    x,
    d["archive"],
    "o",
    color=orange,
    mfc="white",
    mew=1.7,
    ms=5,
    label="Zhu archive",
)
b.set(
    ylim=(-0.03, 1.04),
    xlim=(0, 295),
    xticks=[0, 60, 120, 180, 240],
    xlabel="Time since release (min)",
    ylabel="Drizzle mass remaining aloft",
)
b.yaxis.set_major_formatter(PercentFormatter(1))
b.set_title("Drizzle remaining above ground", loc="left")
b.legend(loc="upper right", fontsize=9.5)
finish(fig, "fall.webp")
