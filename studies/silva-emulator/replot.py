"""Draw the screening decisions and the gallery comparison offline."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/images/silva-emulator"
DATA = ROOT / "website/public/study-data/silva-emulator/figure-data.zip"
RUST, TEAL, INK = "#A44D21", "#135963", "#243E43"


def gallery(data):
    """Count large losses on the original saturation-onset grid."""
    large = data.filter(
        (pl.col("block") == "onset")
        & (pl.col("ccn") > 0)
        & (pl.col("reference") < -100)
    )
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        fig.text(0.08, 0.87, "Cloud parcel screening", weight="bold", size=12)
        fig.text(
            0.08,
            0.75,
            f"Missed large droplet losses out of {len(large)}",
            size=9,
        )
        ax = fig.add_axes([0.09, 0.14, 0.81, 0.55])
        ax.set(xlim=(0, len(large) * 1.2), ylim=(0, 3))
        ax.axis("off")
        for i, (label, key, color) in enumerate(
            [
                ("Ordinary ridge", "ordinary", INK),
                ("Guided ridge", "guided", RUST),
                ("65-class parcel", "p65", TEAL),
            ]
        ):
            count = (large[key] >= 0).sum()
            y = 2.2 - i
            ax.text(0, y + 0.23, label, weight="bold", color=color)
            ax.barh(y, len(large), color="#E6DAC3", height=0.23)
            ax.barh(y, count, color=color, height=0.23)
            ax.text(
                len(large) * 1.18,
                y,
                str(count),
                ha="right",
                va="center",
                weight="bold",
            )
        fig.text(0.08, 0.08, "Uptake starts at saturation", size=9)
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            OUTPUT / "toc.svg",
            title="Missed large droplet losses in simulated parcels",
            description=(
                "Of 212 losses above 100 droplets per cubic centimeter "
                "with increased CCN, ordinary ridge missed all, guided "
                "ridge missed 27 and a 65-class parcel missed none."
            ),
        )
        plt.close(fig)


def main():
    """Show errors at the decision boundary for two different screens."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ZipFile(DATA) as archive, archive.open("cases.csv") as stream:
        data = pl.read_csv(stream)
    gallery(data)
    fig, axes = plt.subplots(
        1, 2, figsize=(8, 3.9), sharey=True, sharex=True, layout="constrained"
    )
    for ax, key, title in zip(
        axes,
        ["guided", "p65"],
        ["Guided ridge", "65-class parcel"],
        strict=True,
    ):
        block = data[:683].filter(pl.col("ccn") > 0)
        miss = (block["reference"] < -100) & (block[key] >= 0)
        ax.axvspan(-1200, -100, color="#fbeadd")
        ax.axhline(0, color=INK, lw=1)
        ax.axvline(-100, color=RUST, lw=1, ls="--")
        ax.plot([-1200, 2400], [-1200, 2400], ":", color=INK)
        ax.scatter(
            block["reference"],
            block[key],
            s=10,
            c=TEAL,
            alpha=0.5,
            linewidths=0,
        )
        ax.scatter(
            block["reference"].filter(miss),
            block[key].filter(miss),
            s=23,
            c=RUST,
            marker="x",
            lw=1.3,
        )
        ax.set(title=title, xlim=(-1200, 2300), ylim=(-1200, 2400))
        ax.text(
            0.04,
            0.92,
            f"{miss.sum()} missed",
            transform=ax.transAxes,
            color=RUST,
            weight="bold",
        )
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("513-class change in droplets per cm³")
    axes[0].set_ylabel("Predicted change in droplets per cm³")
    fig.savefig(
        OUTPUT / "screen.webp",
        dpi=180,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


def measured():
    """Compare predicted and reference wet changes for each measured input."""
    with (
        ZipFile(DATA.with_name("measured.zip")) as archive,
        archive.open("measured.csv") as stream,
    ):
        data = pl.read_csv(stream)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.65), layout="constrained")
    for ax, series, title, labels in zip(
        axes,
        ["Helmos", "Smoke"],
        ["Mount Helmos", "Williams Flats"],
        [("22 Nov", "23 Nov"), ("0.67 h", "3.81 h")],
        strict=True,
    ):
        rows = data.filter(pl.col("spectrum").str.starts_with(series))
        positions = [3, 2, 1, 0]
        ticks = [f"{label} · {w} m/s" for label in labels for w in (1, 2)]
        ax.set_yticks(positions, ticks, fontsize=9)
        ax.set_title(title, weight="bold", color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.axvline(-100, color=RUST, lw=1, ls="--")
        for grid, marker, color, offset in [
            ("reference", "o", TEAL, 0.10),
            ("screen", "s", RUST, -0.10),
        ]:
            x = (
                rows.filter(grid=grid)
                .sort("spectrum", "speed")["wet"]
                .to_numpy()
            )
            y = [p + offset for p in positions]
            ax.hlines(y, 0, x, color=color, alpha=0.6, lw=1.6)
            ax.scatter(
                x,
                y,
                c=color,
                marker=marker,
                s=32,
                label="513 classes"
                if grid == "reference"
                else "Grouped screen",
            )
        ax.set_ylim(-0.55, 3.55)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.locator_params(axis="x", nbins=5)
    fig.supxlabel("Simulated change in droplets per cm³", size=11)
    axes[0].legend(
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0, 1.12),
        frameon=False,
        fontsize=9,
    )
    fig.savefig(
        OUTPUT / "measured.webp",
        dpi=180,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
    measured()
