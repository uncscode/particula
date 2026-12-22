"""Draw both figures offline from the saved contrasts."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "website/public/study-data/morocco-dust/figure-data.zip"
OUT = ROOT / "docs/images/morocco-dust"
if not ARCHIVE.is_file():
    ARCHIVE = Path("figure-data.zip")
    OUT = Path("figures")
INK, TEAL, RUST = "#243E43", "#135963", "#A44D21"


def read(name):
    """Select a CSV directly from the plot archive."""
    with ZipFile(ARCHIVE) as z, z.open(f"{name}.csv") as stream:
        return pl.read_csv(stream)


def gallery():
    """Show the surface share and the maximum primary ice share."""
    table = read("bounds")
    row = table.filter((pl.col("run") == 16) & (pl.col("case") == "bar")).row(
        0, named=True
    )
    with plt.style.context("particula.toc"):
        mpl.rcParams["svg.hashsalt"] = "morocco-dust"
        fig = plt.figure()
        fig.text(0.07, 0.87, "Moroccan dust", fontsize=14, weight="bold")
        fig.text(0.07, 0.77, "Grains from 10 to <62.5 µm", fontsize=10.5)
        ax = fig.add_axes([0.07, 0.18, 0.9, 0.53])
        ax.set(xlim=(0, 0.23), ylim=(0, 2.1))
        ax.set_axis_off()
        for y, label, fraction, color in [
            (1.38, "Share of dust surface", row["area_fraction"], RUST),
            (0.33, "Maximum share of primary ice", row["max_fraction"], TEAL),
        ]:
            ax.text(0, y + 0.33, label, weight="bold", fontsize=9.4)
            ax.barh(y, fraction, height=0.39, color=color)
            ax.text(
                fraction + 0.009,
                y,
                f"{fraction:.1%}" if y < 1 else f"{fraction:.0%}",
                va="center",
                color=color,
                weight="bold",
                fontsize=12,
            )
        fig.text(0.07, 0.085, "Run 16   ·   Central estimate", fontsize=10)
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            OUT / "toc.svg",
            title="One primary freezing event per intact grain",
            description=(
                "At the central estimate in AIDA run 16, grains carrying "
                "about 17% of the surface could account for at most "
                "about 4.5% of primary ice."
            ),
        )
        plt.close(fig)


def comparison():
    """Keep both predictions for each start on one vertical line."""
    data = read("delivery").filter(pl.col("midpoint_um") == 6)
    base, tail = (
        data.filter(pl.col("extra_area") == value) for value in (0, 0.1)
    )
    np.testing.assert_(base["start_s"].equals(tail["start_s"]))
    order = np.argsort(base["gap"].to_numpy())
    a, b = (case["gap"].to_numpy()[order] for case in (base, tail))
    x = np.arange(1, len(a) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.85))
    fig.subplots_adjust(left=0.145, right=0.97, top=0.725, bottom=0.16)
    fig.text(
        0.035,
        0.913,
        "Can grains beyond the counter range change the sign?",
        fontsize=15,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.847,
        "Selective minus uniform delivery at 1 km   ·   "
        "6 µm immersion midpoint",
        fontsize=11,
        color=INK,
    )
    ax.axhline(0, color=INK, lw=1)
    ax.vlines(x, a, b, color="#94A8A6", lw=1.35)
    ax.scatter(
        x, a, s=22, marker="o", color=TEAL, label="Counter bins only", zorder=3
    )
    ax.scatter(
        x,
        b,
        s=21,
        marker="D",
        color=RUST,
        label="10% extra area in 35 µm grains",
        zorder=3,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        labelcolor=INK,
        fontsize=10.5,
    )
    ax.set(
        xlim=(-0.5, 71.5),
        xticks=[1, 10, 20, 30, 40, 50, 60, 70],
        xlabel="Release rank by difference using counter bins only",
        ylabel="Potential ice particles per m²\nper second of source emission",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#617679")
    ax.tick_params(colors=INK)
    for axis in (ax.xaxis, ax.yaxis):
        axis.label.set_color(INK)
        axis.label.set_fontsize(11)
        axis.labelpad = 6
    fig.savefig(
        OUT / "delivery.webp",
        dpi=180,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    gallery()
    comparison()
