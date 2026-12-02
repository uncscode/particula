"""Plot the saved ensemble and native EAMxx comparison in pressure layers."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    """Render the pressure profile and its agreement over the run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_text())["passive"]
    fractions = data["final_layer_fraction"]
    members = np.array([fractions[str(s)] for s in data["seeds"]]) * 100
    pressure = np.array(data["final_pressure_hpa"])
    keep = (
        np.max(
            [members.max(axis=0), np.array(fractions["native"]) * 100], axis=0
        )
        > 0.002
    )
    shown = np.flatnonzero(keep)
    region = slice(max(0, shown[0] - 1), min(len(pressure), shown[-1] + 2))
    p = pressure[region]
    fig, (ax, err) = plt.subplots(1, 2, figsize=(9.4, 4), layout="constrained")
    blue, gold, black = "#146887", "#a7510a", "#222222"
    ax.fill_betweenx(
        p,
        members[:, region].min(axis=0),
        members[:, region].max(axis=0),
        color=blue,
        alpha=0.18,
        label="Four-seed range",
    )
    ax.plot(
        100 * np.array(fractions["unmixed"])[region],
        p,
        "--",
        color=gold,
        label="Resolved winds only",
    )
    ax.plot(
        members[:, region].mean(axis=0),
        p,
        color=blue,
        label="Particle ensemble",
    )
    ax.plot(
        100 * np.array(fractions["native"])[region],
        p,
        ":",
        color=black,
        lw=2.4,
        label="Native EAMxx tracer",
    )
    ax.invert_yaxis()
    ax.set(
        title="Vertical number profile at 50 min",
        xlabel="Domain particle number per layer (%)",
        ylabel="Mean layer pressure (hPa)",
    )
    ax.legend(frameon=False, fontsize=8)
    series = data["profile_relative_l1"]
    minutes = np.array([r["seconds"] for r in series]) / 60
    seeds = 100 * np.array([r["per_seed"] for r in series])
    err.fill_between(
        minutes,
        seeds.min(axis=1),
        seeds.max(axis=1),
        color=blue,
        alpha=0.18,
        label="Four-seed range",
    )
    for key, color, style, label in (
        ("unmixed", gold, "--", "Resolved winds only"),
        ("ensemble_mean", blue, "-", "Error of ensemble mean"),
    ):
        err.plot(
            minutes,
            [100 * r[key] for r in series],
            style,
            color=color,
            label=label,
        )
    err.set(
        title="Difference from native EAMxx tracer",
        xlabel="Minutes since release",
        ylabel="Vertical profile relative L1 (%)",
    )
    err.legend(frameon=False, fontsize=8)
    for axis in (ax, err):
        axis.grid(alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.figure, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
