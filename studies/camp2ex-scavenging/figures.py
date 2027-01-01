"""Redraw both study figures from the archived simulation and flight tables."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/images/camp2ex-scavenging"
DATA = ROOT / "website/public/study-data/camp2ex-scavenging/figure-data.zip"
TEAL, RUST, INK = "#0b686a", "#aa4825", "#1e383f"


def read(name):
    """Read a single table without unpacking the distribution."""
    with ZipFile(DATA) as archive, archive.open(name + ".csv") as stream:
        return pl.read_csv(stream)


def axes():
    """Use a common open frame and horizontal guides."""
    fig, ax = plt.subplots(figsize=(7.5, 4.1), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dee8e8", linewidth=0.8)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=7)
    return fig, ax


def activation():
    """Compare fractions lost in the two dry diameter classes."""
    cases = read("virtual/activated").rename({"z": "block"})
    detector = read("virtual/sensors").filter(
        (pl.col("method") == "joint05") & (pl.col("scale_stress") == 0)
    )
    data = cases.join(detector, on="block", validate="1:1").sort("block")
    np.testing.assert_array_equal(data["block"], [0, 1, 2, 3])
    labels = [
        f"{row['speed']:.1f} m/s\n{row['soluble']:.0%} soluble"
        for row in data.iter_rows(named=True)
    ]
    fig, ax = axes()
    x = np.arange(len(labels))
    for key, offset, color, label in (
        ("small", -0.17, TEAL, "Small particles (51–103 nm)"),
        ("large", 0.17, RUST, "Large particles (103–485 nm)"),
    ):
        heights = 70 * data[key].to_numpy()
        bars = ax.bar(x + offset, heights, width=0.31, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=10)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 81)
    ax.set_yticks(np.arange(0, 81, 20))
    ax.set_ylabel("Particles lost within each size class (%)")
    ax.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2
    )
    return fig


def outflow():
    """Keep the measured spectrum and uniform model on a shared scale."""
    curves = read("curves").sort("D")
    x = curves["D"].to_numpy()
    if not np.all(np.diff(x) > 0):
        raise ValueError("Expected increasing dry diameters")
    fig, ax = axes()
    for cut in (100, 125):
        ax.axvline(cut, color="#a1b1af", lw=1, ls=":")
    for key, color, style, marker, label in (
        ("flat", RUST, "--", "s", "Uniform removal model"),
        ("measured", TEAL, "-", "o", "Aircraft spectrum"),
    ):
        y = curves[key].to_numpy()
        if not np.all(np.diff(y) <= 0):
            raise ValueError("Cumulative counts must decrease or stay equal")
        ax.plot(x, y, style, color=color, lw=2.2, label=label)
        mask = np.isin(x, [100, 125])
        ax.scatter(x[mask], y[mask], marker=marker, color=color, s=35, zorder=3)
    ax.set_xscale("log")
    ticks = [50, 75, 100, 125, 175, 250, 350, 485]
    ax.set_xticks(ticks, list(map(str, ticks)))
    ax.minorticks_off()
    ax.set(xlim=(50, 485), ylim=(0, 225))
    ax.set_xlabel("Dry mobility diameter cutoff (nm)")
    ax.set_ylabel("Particles above cutoff per standard cm³")
    ax.legend(frameon=False, loc="upper right")
    return fig


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {"text.color": INK, "axes.labelcolor": INK, "font.size": 11}
    ):
        for render in (activation, outflow):
            figure = render()
            figure.savefig(
                OUTPUT / f"{render.__name__}.webp",
                dpi=200,
                pil_kwargs={"lossless": True, "method": 6},
            )
            plt.close(figure)
