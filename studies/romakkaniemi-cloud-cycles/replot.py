"""Redraw all study graphics from archived paired counts, offline."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parents[1] / "docs/images" / HERE.name
DATA = (
    HERE.parents[1]
    / "website/public/study-data"
    / HERE.name
    / "figure-data.zip"
)
TEAL = "#006962"
RUST = "#ac411f"


def read(name):
    with ZipFile(DATA) as archive, archive.open(name + ".csv") as stream:
        return pl.read_csv(stream)


def toc():
    """Count losses under a controlled change of final speed."""
    data = read("matched")
    with plt.style.context("particula.toc"):
        fig, ax = plt.subplots()
        fig.subplots_adjust(left=0.26, right=0.84, top=0.68, bottom=0.19)
        fig.text(0.07, 0.88, "Fourth cloud", weight="bold", fontsize=12)
        fig.text(
            0.07,
            0.765,
            "Parcels with >3% fewer droplets\nwhen nitric acid was present",
        )
        values = []
        for j, x in enumerate([1, 0.5, 0.25, 0.15]):
            d = data.filter(ratio=x)
            count = int((d["n4_1"] < 0.97 * d["n4_0"]).sum())
            values.append(count)
            ax.barh(j, count, color=RUST, height=0.5)
            ax.text(count + 1, j, str(count), va="center", weight="bold")
        ax.set_yticks(range(4), ["100%", "50%", "25%", "15%"])
        ax.set_ylim(3.6, -0.6)
        ax.set_xlim(0, 33)
        ax.set_xticks([])
        ax.spines[["bottom", "top", "right"]].set_visible(False)
        fig.text(0.07, 0.115, "Updraft relative to clouds 1–3")
        fig.text(0.07, 0.055, "49 simulated parcels per row", fontsize=8)
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            IMAGES / "toc.svg",
            title="Droplet losses in the fourth cloud",
            description=f"Of 49 simulated pairs, {values} lost over 3 percent of droplets with nitric acid at 100, 50, 25 and 15 percent of the earlier speed respectively.",
        )
        plt.close(fig)


def save(fig, name):
    fig.savefig(
        IMAGES / (name + ".webp"),
        dpi=175,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


def results():
    """Show the absolute response next to the size of the paired control."""
    d = read("broad")
    x = d["ratio"].to_numpy()
    a = d["n4_0"].to_numpy()
    delta = d["n4_1"].to_numpy() - a
    mask = delta < -0.03 * a
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7, 5.4),
        sharex=True,
        layout="constrained",
        height_ratios=[1.6, 1],
    )
    for ax, y in zip(axes, [delta, a], strict=True):
        ax.set_xscale("log")
        ax.axvline(0.5, color="#575757", ls=":", lw=1.2)
        for subset, color, style, label in [
            (~mask, TEAL, "o", "Gain or small loss"),
            (mask, RUST, "v", "Loss over 3%"),
        ]:
            ax.scatter(
                x[subset],
                y[subset],
                s=21,
                marker=style,
                c=color,
                alpha=0.88,
                lw=0.4,
                edgecolors="white",
                label=label,
            )
        ax.grid(axis="y", alpha=0.2)
    axes[0].axhline(0, color="#424242", lw=0.8)
    axes[0].set_ylabel("With minus without HNO₃\n(droplets cm⁻³)")
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    axes[1].set_ylabel("Without HNO₃\n(droplets cm⁻³)")
    axes[1].set_xlabel("Fourth updraft / earlier updraft")
    axes[1].set_xticks(
        [0.03, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20],
        ["0.03", "0.1", "0.25", "0.5", "1", "2", "5", "10", "20"],
    )
    save(fig, "response")
    fig, ax = plt.subplots(figsize=(7, 3.15), layout="constrained")
    for i, count in enumerate([33, 160]):
        q = read("edges" + str(count))
        for key, style, color, label in [
            ("whole", "o", TEAL, "Whole classes"),
            ("smooth", "s", RUST, "Interpolated"),
        ]:
            ax.scatter(
                q[key].to_numpy(),
                i + (q["shift"].to_numpy() - 0.44) * 0.64,
                marker=style,
                c=color,
                s=30,
                label=label if i == 0 else None,
            )
    ax.axvline(-22, ls="--", color="#444", label="Table 3")
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_yticks([0, 1], ["33 classes", "160 classes"])
    ax.set_ylim(1.45, -0.45)
    ax.set_xlim(-25, 26)
    ax.legend(
        loc="center left", bbox_to_anchor=(0.08, 0.5), frameon=False, fontsize=9
    )
    ax.set_xlabel("Third cloud with minus without HNO₃ (droplets cm⁻³)")
    save(fig, "edges")


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    toc()
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False}):
        results()
