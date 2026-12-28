"""Redraw the five collector pairs and the event 2 ventilation test offline."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
NAME = "sellegri-recovery"


def draw():
    """Compare collector bounds with two model histories on percent scales."""
    with ZipFile(
        ROOT / f"website/public/study-data/{NAME}/figure-data.zip"
    ) as z:
        with z.open("budget.csv") as f:
            b = pl.read_csv(f)
        with z.open("flow.csv") as f:
            flow = pl.read_csv(f)
    blue, rust, ink = "#006887", "#b34519", "#18314a"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    y = b["event"].to_numpy()
    x = b["nitrate"].to_numpy() * 100
    ax.axvline(100, color=ink, ls=":", lw=1.4)
    ax.errorbar(
        x,
        y - 0.10,
        xerr=[x - 100 * b["lower"].to_numpy(), 100 * b["upper"].to_numpy() - x],
        fmt="o",
        capsize=4,
        color=blue,
        label="Nitrate + bounds",
    )
    ax.scatter(
        100 * b["ammonium"], y + 0.10, marker="D", color=rust, label="Ammonium"
    )
    ax.set(
        yticks=y,
        ylim=(5.6, 0.4),
        xlim=(0, 160),
        xticks=[0, 40, 80, 100, 120, 160],
        ylabel="Cloud event",
        xlabel="Residue / cloud water (%)",
    )
    ax.set_title("Measured recovery", loc="left", weight="bold")
    bx.axhspan(100 * b["lower"][1], 100 * b["upper"][1], color=blue, alpha=0.12)
    for rate, color, mark in [(0.1, ink, "o"), (10, rust, "s")]:
        rows = flow.filter(rate=rate)
        bx.plot(
            np.arange(5),
            100 * rows["nitrate"],
            marker=mark,
            color=color,
            label=f"{rate:g} replacements/s",
        )
    bx.text(0.08, 30, "Event 2 nitrate bounds", color=blue)
    bx.set(
        xticks=range(5),
        xticklabels=["0", "0.1", "1", "10", "100"],
        ylim=(0, 110),
        xlabel="Liquid hold after shrinkage (s)",
        ylabel="Median nitrate recovery (%)",
    )
    bx.set_title("Simulated drying in event 2", loc="left", weight="bold")
    for axis in (ax, bx):
        axis.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.20),
            ncol=2,
            frameon=False,
            fontsize=9,
        )
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(colors=ink)
    target = ROOT / f"docs/images/{NAME}/recovery.webp"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180, pil_kwargs={"lossless": True, "method": 6})
    plt.close(fig)


if __name__ == "__main__":
    draw()
