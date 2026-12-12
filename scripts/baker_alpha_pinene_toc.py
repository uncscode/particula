"""Draw the Baker chamber and mean mass across the three mixed NO settings."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import Circle, Ellipse, Rectangle
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "website/public/study-data/baker-alpha-pinene"
INK, TEAL, RUST = "#243E43", "#135963", "#A44D21"
PAPER, COOL, WARM = "#FBF2E3", "#CAD9D2", "#EFD1A5"


def _mixed_means():
    """Match the same three seeded windows before averaging in µg/m³."""
    with ZipFile(DATA / "analysis.zip") as archive:
        with archive.open("figures/mass.csv") as stream:
            mixed = pl.read_csv(stream)
    if mixed["regime"].to_list() != [
        f"{level} NO, high HO2"
        for level in ("Middle", "Intermediate-high", "High")
    ]:
        raise ValueError("Expected the three mixed windows of experiment 4")
    values = mixed[["mass", "baseline", "total_shared"]].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Incomplete chamber comparison")
    return values.mean(axis=0)


def _chamber(ax):
    """Show the two incoming gases and schematic particles in the chamber."""
    for y, label, color in [(173, "NO", RUST), (151, "HO₂", TEAL)]:
        ax.text(
            37,
            y,
            label,
            ha="right",
            va="center",
            weight="bold",
            color=color,
            fontsize=12,
        )
        ax.annotate(
            "",
            xy=(80, y),
            xytext=(42, y),
            arrowprops=dict(arrowstyle="-|>", lw=1.8, color=color),
        )

    ax.text(
        116,
        201,
        "α-pinene",
        ha="center",
        va="center",
        weight="bold",
        fontsize=12,
    )
    ax.plot([158, 184, 184], [162, 162, 153], color=INK, lw=1.6)
    ax.add_patch(Ellipse((116, 140), 92, 14, fc=COOL, ec=INK, lw=1.5))
    ax.add_patch(Rectangle((70, 140), 92, 44, fc=COOL, ec="none"))
    for x in (70, 162):
        ax.plot([x, x], [140, 184], color=INK, lw=1.5)
    ax.add_patch(Ellipse((116, 184), 92, 14, fc=PAPER, ec=INK, lw=1.5))
    ax.annotate(
        "",
        xy=(116, 179),
        xytext=(116, 195),
        arrowprops=dict(arrowstyle="-|>", lw=1.4, color=INK),
    )
    ax.plot([155, 155], [145, 178], color=PAPER, lw=2.4)
    for x, y in ((86, 166), (98, 150), (112, 170), (124, 145), (142, 156)):
        ax.add_patch(Circle((x, y), 4.9, fc=WARM, ec=INK, lw=1.1))
        ax.add_patch(Circle((x, y), 2, fc=RUST, ec="none"))
    for x, y in (
        (91, 141),
        (99, 173),
        (112, 155),
        (127, 164),
        (137, 171),
        (147, 144),
        (84, 153),
        (132, 151),
    ):
        ax.add_patch(Circle((x, y), 1.5, fc=TEAL, ec="none"))
    for x, y, r in ((184, 146, 3.6), (194, 151, 1.8), (192, 138, 2.7)):
        ax.add_patch(Circle((x, y), r, fc=WARM, ec=INK, lw=1))


def main():
    """Render the chamber sketch and directly labeled, zero-based bars."""
    measured, gas, reaction = _mixed_means()
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 216), ylim=(0, 216))
        ax.set_axis_off()
        _chamber(ax)
        ax.text(
            108,
            113,
            "Mean aerosol mass (µg/m³)",
            ha="center",
            fontsize=12,
            weight="bold",
        )
        ax.text(108, 99, "Three NO + HO₂ mixtures", ha="center", fontsize=10)
        for y, label, mass, color in [
            (78, "Measured", measured, INK),
            (51, "Gas estimate", gas, RUST),
            (24, "Reaction model", reaction, TEAL),
        ]:
            width = mass * 80
            ax.barh(y, width, left=13, height=21, color=color)
            ax.text(
                20,
                y,
                label,
                va="center",
                color=PAPER,
                fontsize=10.5,
                weight="bold",
            )
            ax.text(
                19 + width,
                y,
                f"{mass:.1f}",
                va="center",
                color=color,
                fontsize=12,
                weight="bold",
            )
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            ROOT / "docs/images/baker-alpha-pinene/toc.svg",
            title="Mean organic aerosol mass across three NO and HO₂ mixtures",
            description=(
                "At common α-pinene oxidation by OH, Baker measured "
                f"{measured:.1f} µg/m³ on average. Gas signals predicted "
                f"{gas:.1f} µg/m³ and the reaction model predicted "
                f"{reaction:.1f} µg/m³. The chamber is schematic."
            ),
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
