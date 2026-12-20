"""Redraw the three Mount Helmos figures from the offline archive."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "website/public/study-data/helmos-activation/figure-data.zip"
OUT = ROOT / "docs/images/helmos-activation"
if not ARCHIVE.is_file():
    ARCHIVE = Path("figure-data.zip")
    OUT = Path("figures")


def read(name):
    """Preserve the UTC and supersaturation order in the archived rows."""
    with ZipFile(ARCHIVE) as data, data.open(name + ".csv") as stream:
        return pl.read_csv(stream).to_dicts()


def gallery(row):
    """Compare the two inventories at 05:29 with a common zero."""
    with plt.style.context("particula.toc"):
        mpl.rcParams["svg.hashsalt"] = "helmos-activation"
        fig = plt.figure()
        fig.text(0.07, 0.88, "Mount Helmos", fontsize=14, weight="bold")
        fig.text(0.07, 0.78, "22 Nov  ·  05:29 UTC", fontsize=10)
        ax = fig.add_axes([0.07, 0.25, 0.88, 0.46])
        ax.set(xlim=(0, 204), ylim=(0, 2.15))
        ax.set_axis_off()
        for y, label, x, color in [
            (1.4, "Retrieved drops", row["D"], "#006d70"),
            (0.32, "Nuclei needed for half", row["need"], "#a23e20"),
        ]:
            ax.text(0, y + 0.3, label, fontsize=10.5, weight="bold")
            ax.barh(y, x, height=0.38, color=color)
            ax.text(
                x + 5,
                y,
                f"{x:.1f}",
                fontsize=10,
                color=color,
                weight="bold",
                va="center",
            )
        fig.text(0.07, 0.145, "Counts per cm³ at the", fontsize=10)
        fig.text(0.07, 0.062, f"modeled peak of {row['p']:.3f}%", fontsize=10)
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            OUT / "toc.svg",
            title="One nucleus per drop leaves a shortfall",
            description=(
                f"At Mount Helmos, the probe estimate "
                f"gives {row['D']:.2f} drops per cubic centimeter. "
                f"Half activation at the modeled peak "
                f"would need {row['need']:.2f} additional nuclei per "
                "cubic centimeter."
            ),
        )
        plt.close(fig)


def save(name):
    """Keep the exact raster canvas in a lossless WebP."""
    plt.savefig(
        OUT / (name + ".webp"),
        dpi=155,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close()


def main():
    """Render the gallery comparison, six-window bound and counter scan."""
    OUT.mkdir(exist_ok=True, parents=True)
    b = read("bounds")
    gallery(next(r for r in b if r["i"] == 3))
    mpl.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#94a3b8",
            "axes.labelcolor": "#233349",
            "xtick.color": "#233349",
            "ytick.color": "#233349",
            "text.color": "#172b41",
            "axes.titleweight": "bold",
            "axes.titlepad": 13,
        }
    )
    navy = "#184c78"
    red = "#b34823"
    teal = "#057969"

    f, ax = plt.subplots(figsize=(8, 3.9), layout="constrained")
    for j, r in enumerate(b):
        x, y = float(r["D"]), float(r["need"])
        ax.plot([x, y], [j, j], color="#a0b4c5", lw=3)
        ax.scatter(
            x,
            j,
            s=64,
            color=navy,
            zorder=4,
            label="Retrieved drops" if not j else None,
        )
        ax.scatter(
            y,
            j,
            s=66,
            marker="D",
            color=red,
            zorder=4,
            label="Nuclei needed to reach half" if not j else None,
        )
        ax.text(y + 5, j, f"+{y - x:.1f}", va="center", color=red)
    ax.set_yticks(
        range(len(b)),
        ["Nov " + r["time"][8:16].replace("T", "   ") for r in b],
    )
    ax.set_xlim(0, 238)
    ax.set_ylim(5.5, -0.55)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e9ef")
    ax.set_xlabel("Concentration (cm⁻³)")
    ax.set_ylabel("Window start (UTC)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    save("bound")
    a = read("scan")
    x = np.array([float(r["pct"]) for r in a])
    f, ax = plt.subplots(figsize=(7.6, 4.25), layout="constrained")
    for field, color, label, marker in [
        ("fitMean", navy, "Mean of counter fits", "o"),
        ("a", teal, "115 nm addition", "s"),
        ("b", red, "180 nm addition", "^"),
    ]:
        ax.plot(
            x,
            [float(r[field]) for r in a],
            label=label,
            marker=marker,
            c=color,
            lw=2,
            ms=5,
        )
    ax.fill_between(
        x,
        [float(r["fitMin"]) for r in a],
        [float(r["fitMax"]) for r in a],
        alpha=0.13,
        color=navy,
    )
    ax.grid(axis="y", color="#e1e9ef")
    ax.set_axisbelow(True)
    ax.set_ylim(-4, 155)
    ax.set_ylabel("Cloud condensation nuclei (cm⁻³)")
    ax.set_xlabel("Counter supersaturation (%)")
    ax.set_xticks(x)
    ax.legend(loc="upper left", frameon=False)
    save("scan")


if __name__ == "__main__":
    main()
