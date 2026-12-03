"""Render the water inventory and the isolated wet optical response."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    """Plot reproducible figure values from the two matched water runs."""
    with (HERE / "wet-results.json").open() as src:
        result = json.load(src)
    s = np.asarray(result["wet"]["series"])
    radiative = result["radiation"]
    same = np.asarray(radiative["frozen"])
    dry = np.asarray(radiative["online"]["water"])
    wet = np.asarray(radiative["online"]["wet"])
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.05), layout="constrained")
    ax = axes[0]
    ax.plot(s[:, 0] / 60, s[:, 1], color="#00736a", lw=2)
    ax.set(
        title="Particle-bound water",
        xlabel="Minutes since release",
        ylabel="Represented liquid (kg)",
    )
    ax = axes[1]
    ax.plot(
        same[:, 0] / 60,
        1e4 * same[:, 1],
        "o--",
        label="Dry optics",
        color="#825112",
    )
    ax.plot(
        same[:, 0] / 60,
        1e4 * same[:, 2],
        "o-",
        label="Wet optics",
        color="#00736a",
    )
    ax.set(
        title="Identical particle states",
        xlabel="Minutes since release",
        ylabel="441.5–625 nm optical depth (×10⁻⁴)",
    )
    ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    ax.axhline(0, lw=0.7, color="#777777")
    ax.plot(wet[:, 0] / 60, wet[:, 2] - dry[:, 2], color="#2c607f", lw=1.6)
    ax.set(
        title="Online surface response",
        xlabel="Minutes since release",
        ylabel="Wet − dry SW down (W m⁻²)",
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
        ax.yaxis.label.set_size(9)
        ax.xaxis.label.set_size(9)
    fig.savefig(HERE / "wet-response.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
