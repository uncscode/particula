"""Two pulse directions at one loading. Draw from saved model results."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.patches import Circle, Rectangle
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "website/public/study-data/xie-matrix/figure-data.zip"
OUT = ROOT / "docs/images/xie-matrix/toc.svg"
INK, TEAL, RUST = "#243E43", "#135963", "#A44D21"


def pulse_icon(ax, y, sign):
    """Draw a smoke particle and a vapor tracer beside the bars."""
    x = 0.128
    ax.add_patch(Circle((x, y), 0.058, fc="#EFD1A5", ec=INK, lw=1.5))
    for dx, dy in [(-0.025, -0.023), (-0.010, 0.016), (0.018, -0.013)]:
        ax.add_patch(Circle((x + dx, y + dy), 0.009, color=INK))
    for dx, dy in [(-0.039, 0.108), (0.025, 0.144), (0.057, 0.085)]:
        ax.add_patch(Circle((x + dx, y + dy), 0.008, color=INK))
    a, b = (x, y + 0.024), (x, y + 0.135)
    ax.annotate(
        "",
        xy=b if sign > 0 else a,
        xytext=a if sign > 0 else b,
        arrowprops={
            "arrowstyle": "-|>",
            "color": INK,
            "lw": 1.7,
            "mutation_scale": 11,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def main(archive=ARCHIVE, output=OUT):
    """Render the 15-minute comparison for the matched W1c scenarios."""
    with ZipFile(archive) as z, z.open("pulses.csv") as data:
        rows = pl.read_csv(data).filter(
            (pl.col("sample") == "W1c")
            & (pl.col("mass") == 5)
            & (pl.col("t_s") == 900)
        )
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.text(
            0.061,
            0.915,
            "Smoke models · 15 min",
            weight="bold",
            color=INK,
            fontsize=11,
            va="center",
        )
        for y, title, field, sign in [
            (0.77, "Release to air", "escape", 1),
            (0.372, "Uptake from air", "uptake", -1),
        ]:
            pulse_icon(ax, y - 0.158, sign)
            ax.text(0.248, y, title, weight="bold", color=INK, fontsize=11)
            for i, (code, label, color) in enumerate(
                [
                    ("literal", "All mobile", TEAL),
                    ("blocked", "60% mobile", RUST),
                ]
            ):
                value = rows.filter(pl.col("model") == code)[field].item()
                baseline = y - 0.089 - 0.109 * i
                ax.text(
                    0.47,
                    baseline,
                    label,
                    ha="right",
                    va="center",
                    color=INK,
                    fontsize=9,
                )
                width = 0.615 * value
                ax.add_patch(
                    Rectangle(
                        (0.493, baseline - 0.032),
                        width,
                        0.064,
                        facecolor=color,
                        edgecolor=color,
                        lw=0,
                    )
                )
                ax.text(
                    0.51 + width,
                    baseline,
                    f"{value:.0%}",
                    weight="bold",
                    va="center",
                    color=color,
                    fontsize=10,
                )
        ax.plot([0.06, 0.94], [0.488, 0.488], color="#617679", lw=0.65)
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            output,
            title="Equal release, unequal uptake",
            description="At 5 micrograms per cubic meter of dry aerosol, both "
            "models release 49 percent of a particle dose in 15 minutes. The "
            "fully mobile model takes up 51 percent of a vapor dose. The "
            "model with 60 percent mobile takes up 19 percent.",
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
