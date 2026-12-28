"""Draw both figures directly from the saved counter tables."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/images/romakkaniemi-counter"
COLORS = ["#087977", "#ad4828"]


def table(name):
    """Read one table without extracting the archive."""
    with (
        ZipFile(
            ROOT / "website/public/study-data/romakkaniemi-counter/counter.zip"
        ) as z,
        z.open(name + ".csv") as f,
    ):
        return pl.read_csv(f)


def main():
    """Compare thresholds and paired differences on separate scales."""
    OUT.mkdir(exist_ok=True, parents=True)
    obs = table("observations")
    pairs = table("pairs")
    values = [
        pairs.filter(both=b)["corrected_delta_nm"].to_numpy()
        for b in (False, True)
    ]
    labels = ["Sample only", "Sample + sheath"]
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        fig.text(0.075, 0.89, "CCN counter", size=14, weight="bold")
        fig.text(0.075, 0.80, "Median dry threshold shift (nm)", size=9)
        ax = fig.add_axes([0.08, 0.20, 0.84, 0.54])
        ax.set(xlim=(0, 2.1), ylim=(0, 2))
        for y, v, label, color in zip(
            [1.22, 0.22], values, labels, COLORS, strict=True
        ):
            ax.text(0, y + 0.27, label, weight="bold")
            m = np.median(v)
            ax.barh(y, m, height=0.29, color=color)
            ax.text(m + 0.06, y, f"{m:.2f}", va="center", weight="bold")
        ax.axis("off")
        fig.text(0.075, 0.106, "Low vapor minus high vapor", size=9)
        fig.text(0.075, 0.044, "Simulated ammonium nitrate", size=8)
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            OUT / "toc.svg",
            title="Vapor in the sheath amplifies the modeled shift",
            description=(
                "At 0.404% supersaturation, changing only sample vapor "
                "shifts the median threshold by 0.23 nm. Changing both "
                "streams shifts it by 1.61 nm."
            ),
        )
        plt.close(fig)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(8.4, 3.9), layout="constrained"
    )
    x = obs["s_pct"]
    left.plot(x, obs["blue_log_nm"], color=COLORS[1], label="Evaporation")
    left.plot(x, obs["red_log_nm"], color=COLORS[0], label="Fixed mass")
    left.scatter(
        x,
        obs["reference_nm"],
        marker="+",
        color="black",
        label="Particula fit",
        zorder=4,
    )
    left.scatter(
        x,
        obs["observed_nm"],
        facecolors="white",
        edgecolors="black",
        label="Measured",
        zorder=5,
    )
    left.set(
        xlabel="Water supersaturation (%)",
        ylabel="Dry inlet diameter (nm)",
        title="A   Published thresholds and fit",
    )
    left.legend(frameon=False, fontsize=9)
    right.axhline(2, color="#555555", ls="--", lw=1)
    right.text(-0.39, 2.06, "2 nm example", size=9)
    for lo, hi in zip(*values, strict=True):
        right.plot([0, 1], [lo, hi], color="#acbbba", lw=0.8, zorder=0)
    for i, v in enumerate(values):
        right.scatter(np.full_like(v, i), v, s=16, alpha=0.65, color=COLORS[i])
        m = np.median(v)
        right.plot(i, m, "k_", ms=22, mew=2.5)
        right.text(
            i + (0.09 if i == 0 else -0.1),
            m,
            f"{m:.2f}",
            ha="left" if i == 0 else "right",
            va="center",
            weight="bold",
            bbox=dict(fc="white", ec="none", pad=1),
        )
    right.set(
        xticks=[0, 1],
        xticklabels=labels,
        xlim=(-0.43, 1.43),
        ylim=(0, 3.1),
        ylabel="Low − high vapor threshold (nm)",
        title="B   Simulated pairs at 0.404%",
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(
        OUT / "counter.webp",
        dpi=200,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
