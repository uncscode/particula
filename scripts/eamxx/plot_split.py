"""Plot representative coupled trajectories and the sampling check."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    """Render from compact qualification data without reopening EAMxx output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    report = json.loads(args.results.read_text())
    points = np.array(report["budget"]["sample_paths"]["positions"]) / 1000
    figure, (map_ax, mass_ax) = plt.subplots(
        1, 2, figsize=(9.2, 4.0), layout="constrained"
    )
    for j in range(points.shape[1]):
        x, y = points[:, j, :2].T
        map_ax.plot(x, y, color="#11658b", alpha=0.65)
    for step, marker, label in ((0, "o", "Release"), (-1, ">", "50 min")):
        map_ax.scatter(
            *points[step, :, :2].T,
            marker=marker,
            s=24,
            color="#0a4d72" if step == 0 else "#bb5425",
            label=label,
            zorder=3,
        )
    map_ax.axvline(50, color="0.4", lw=1, ls="--", label="Periodic boundary")
    map_ax.set(
        xlabel="Unwrapped east position (km)",
        ylabel="North position (km)",
        title="Particles advected by EAMxx winds",
        aspect="equal",
    )
    map_ax.legend(fontsize=8, frameon=False)
    motion = report["motion"]
    for offset, key, label, color in (
        (-0.19, "surface", "Surface area", "#11658b"),
        (0.19, "occupied", "Occupied cell", "#bb5425"),
    ):
        values = motion[f"base_dense_{key}_uptake_kg_without_feedback"]
        bars = mass_ax.bar(
            np.arange(2) + offset, values, width=0.36, color=color, label=label
        )
        mass_ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    mass_ax.set_xticks([0, 1], ["1,408", "5,632"])
    mass_ax.set(
        xlabel="Number of weighted particles",
        ylabel="Vapor transferred to aerosol (kg)",
        title="Uptake at equal initial aerosol number",
    )
    mass_ax.set_ylim(0, mass_ax.get_ylim()[1] * 1.17)
    mass_ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in (map_ax, mass_ax):
        ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(args.figure, dpi=165)
    plt.close(figure)


if __name__ == "__main__":
    main()
