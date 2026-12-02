"""Render the transport accuracy figure from the recorded qualification."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    """Plot spatial error on the same three inventories and native grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.metrics.read_text())
    cases = data["experiments"]["shoc"]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    colors = ("#126590", "#b34f10", "#286e46")
    labels = ("Particle number", "Particle material", "Vapor")
    for i, (color, label) in enumerate(zip(colors, labels, strict=True)):
        keys = [f"r{ref}_offset0_midpoint_100s" for ref in (1, 2, 4)]
        left = [100 * cases[k]["final_pre_update_l1"][i] for k in keys]
        cadence = [100, 300, 600]
        right = [
            100 * cases[f"r2_anchor3_{dt}s"]["max_before_refresh_l1"][i]
            for dt in cadence
        ]
        for ax, values in zip(axes, (left, right), strict=True):
            ax.plot(np.arange(3), values, "o-", color=color, label=label)
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Wind and pressure alone")
    axes[0].set_xticks(range(3), ["5", "2.5", "1.25"])
    axes[0].set_xlabel("Particula cell width (km)")
    axes[0].set_ylabel("Final relative L1 error (%)")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set_title("Native inventory updates on 2.5 km cells")
    axes[1].set_xticks(range(3), ["100", "300", "600"])
    axes[1].set_xlabel("Time between updates (s)")
    axes[1].set_ylabel("Worst relative L1 just before an update (%)")
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
