"""Redraw both Créteil figures offline from the published figure tables."""

import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.ticker import PercentFormatter
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/creteil-rain"
OUT = ROOT / "docs/images/creteil-rain"
if (Path(__file__).parent / "figure-data.zip").is_file():
    DATA = Path(__file__).parent
    OUT = DATA / "figures"


def gallery(values):
    """Compare the same bottle with its sodium-constrained particle supply."""
    ink, teal, rust = "#243E43", "#135963", "#A44D21"
    observed = values["observed_cl_ug_m2"]
    allowed = values["allowed_cl_ug_m2"]
    with plt.style.context("particula.toc"):
        mpl.rcParams["svg.hashsalt"] = "creteil-rain"
        fig = plt.figure()
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 300), ylim=(0, 300))
        ax.axis("off")
        for x, y, r in [(48, 259, 14), (65, 267, 18), (85, 259, 14)]:
            ax.add_patch(Circle((x, y), r, color=teal))
        ax.add_patch(Rectangle((48, 245), 37, 14, color=teal))
        for x in (47, 63, 79, 95):
            for y in (237, 222):
                ax.plot(
                    [x, x - 4],
                    [y, y - 8],
                    color=teal,
                    lw=1.5,
                    solid_capstyle="round",
                )
        ax.add_patch(
            Polygon(
                [
                    (25, 207),
                    (102, 207),
                    (73, 187),
                    (73, 177),
                    (55, 177),
                    (55, 187),
                ],
                facecolor="#9BCDC5",
                edgecolor=ink,
                lw=1.3,
            )
        )
        ax.plot(
            [50, 43, 43, 85, 85, 78],
            [177, 169, 155, 155, 169, 177],
            lw=1.4,
            c=ink,
        )
        ax.plot([47, 81], [161, 161], lw=3, c=teal)
        ax.text(122, 242, "Créteil", color=ink, weight="bold", fontsize=15)
        ax.text(122, 214, "First rain sample", color=ink, fontsize=10.5)
        ax.text(
            122,
            190,
            f"{values['depth_mm']:.2f} mm assumed",
            color=ink,
            fontsize=9,
        )
        ax.text(
            21,
            126,
            "Chlorine per m² of ground",
            fontsize=12,
            weight="bold",
            color=ink,
        )
        for y, label, amount, color in [
            (88, "In rain", observed, teal),
            (37, "Pre-rain mix limit", allowed, rust),
        ]:
            ax.text(21, y + 4, label, color=ink, fontsize=9.5)
            ax.text(
                278,
                y + 4,
                f"{amount:.2f} µg",
                ha="right",
                color=color,
                weight="bold",
                fontsize=10,
            )
            ax.add_patch(
                Rectangle(
                    (21, y - 15), 257 * amount / observed, 11, color=color
                )
            )
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            OUT / "toc.svg",
            title="Chlorine in the first Créteil rain sample",
            description=f"At {values['depth_mm']} mm of rain, {observed:.2f} µg/m² entered the bottle. Its sodium allows at most {allowed:.2f} µg/m² from particles with the pre-rain composition.",
        )
        plt.close(fig)


def spectra(data):
    """Draw empirical cumulative fractions at bin edges with pointwise bounds."""
    fig, ax = plt.subplots(figsize=(8.2, 4.65), layout="constrained")
    for radius, color, style in [(30, "#006a64", "-"), (20, "#9d4221", "--")]:
        rows = data.filter(pl.col("radius_km") == radius).sort("edge_mm")
        edges, lo, med, hi = (
            rows.select("edge_mm", "q05", "q50", "q95").to_numpy().T
        )
        assert len(edges) == 17 and np.all(np.diff(edges) > 0)
        assert (lo <= med).all() and (med <= hi).all()
        n = rows["n"].unique().item()
        ax.fill_between(
            edges, lo, hi, color=color, alpha=0.15, step="post", lw=0
        )
        ax.step(
            edges,
            med,
            where="post",
            color=color,
            lw=2.1,
            ls=style,
            label=f"{radius} km  ·  {n} fits",
        )
        share = med[edges == 0.75].item()
        ax.plot(0.75, share, "o", color=color, ms=7, zorder=4)
        ax.annotate(
            f"{share:.1%}",
            (0.75, share),
            xytext=(8, -17 if radius == 30 else -14),
            textcoords="offset points",
            weight="bold",
            color=color,
        )
    ax.set_xscale("log", base=2)
    ticks = [0.25, 0.375, 0.5, 0.75, 1, 1.5, 2, 3, 4]
    ax.set_xticks(ticks, list(map(str, ticks)))
    ax.set(
        xlim=(0.25, 4),
        ylim=(-0.02, 1.045),
        xlabel="Upper edge of drop diameter class (mm)",
        ylabel="Cumulative share of first-bottle water",
    )
    ax.axvline(0.75, color="#485760", lw=1, ls=":", zorder=-1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", title="Gauge radius", frameon=False)
    fig.savefig(
        OUT / "water.webp", dpi=170, pil_kwargs={"lossless": True, "method": 6}
    )
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ZipFile(DATA / "figure-data.zip") as archive:
        with archive.open("budget.json") as stream:
            gallery(json.load(stream))
        with archive.open("water.csv") as stream:
            spectra(pl.read_csv(stream))
