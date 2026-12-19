"""Draw the square gallery graphic from the saved 3.1 s comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.patches import FancyArrowPatch, Rectangle
from particula.plotting.toc import add_toc_logo, save_toc_svg

if __package__:
    from .tables import DATA, FIGURES, read
else:
    from tables import DATA, FIGURES, read

INK = "#243E43"
TEAL = "#135963"
RUST = "#A44D21"
PAPER = "#FBF2E3"


def draw(archive: Path, folder: Path):
    """Show absolute stable mass per 100 units entering the model heater."""
    values = (
        read(archive, "plateau")
        .filter(
            (pl.col("rise") == 0.2)
            & (pl.col("case") == "primary")
            & (pl.col("diameter_nm") == 0)
            & (pl.col("seconds") == 3.1)
        )
        .sort("path", descending=True)
    )
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
        ax.text(
            0.065,
            0.921,
            "100 mass units in",
            fontsize=12,
            color=INK,
            weight="bold",
            va="center",
        )
        for y in (0.743, 0.842):
            ax.plot([0.06, 0.94], [y, y], lw=1, color=INK)
        for start in (0.14, 0.78):
            for j in range(3):
                x = start + 0.041 * j
                ax.plot(
                    [x - 0.019, x + 0.019],
                    [0.727, 0.858],
                    color=RUST,
                    lw=2.2,
                    solid_capstyle="round",
                )
        ax.text(
            0.5,
            0.793,
            "300 °C   ·   3.1 s",
            ha="center",
            va="center",
            weight="bold",
            fontsize=11,
            color=INK,
        )
        ax.add_patch(
            FancyArrowPatch(
                (0.035, 0.794),
                (0.121, 0.794),
                arrowstyle="-|>",
                mutation_scale=9,
                color=INK,
                lw=1,
            )
        )
        ax.text(
            0.065,
            0.647,
            "Modeled mass remaining",
            weight="bold",
            fontsize=10.7,
            color=INK,
        )
        for row, y, label in zip(
            values.to_dicts(),
            (0.451, 0.239),
            ("Evaporation alone", "Evaporation and conversion"),
            strict=True,
        ):
            ax.text(
                0.066, y + 0.115, label, color=INK, fontsize=9.2, va="center"
            )
            left = 0.066
            for amount, color in (
                (row["remaining"] - row["product"], TEAL),
                (row["product"], RUST),
            ):
                if amount < 1e-5:
                    continue
                width = 1.86 * amount
                ax.add_patch(
                    Rectangle(
                        (left, y - 0.05),
                        width,
                        0.10,
                        facecolor=color,
                        edgecolor=PAPER,
                        lw=0.8,
                    )
                )
                ax.text(
                    left + width / 2,
                    y,
                    f"{100 * amount:.0f}",
                    fontsize=12.5,
                    color=PAPER,
                    ha="center",
                    va="center",
                    weight="bold",
                )
                left += width
        for x, c, label in [
            (0.065, TEAL, "Stable at entry"),
            (0.516, RUST, "Newly stable"),
        ]:
            ax.add_patch(Rectangle((x, 0.068), 0.04, 0.04, facecolor=c, lw=0))
            ax.text(
                x + 0.054, 0.088, label, va="center", color=INK, fontsize=8.7
            )
        add_toc_logo(fig, corner="top right")
        folder.mkdir(parents=True, exist_ok=True)
        save_toc_svg(
            fig,
            folder / "toc.svg",
            title="Two routes to the same heated residue",
            description=(
                "Of 100 mass units entering the simulated heater, "
                "46 remain in each case. All 46 are initially stable in one "
                "case. In the other, 10 start stable and heating stabilizes 36."
            ),
        )
        plt.close(fig)


if __name__ == "__main__":
    draw(DATA / "figure-data.zip", FIGURES)
