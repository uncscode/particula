"""Plot periodic plume maps, placement sensitivity and single-column widths."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    """Render the compact horizontal attribution results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    d = json.loads(args.results.read_text())
    options = d["placements"]
    names = {
        "uniform": "Uniform",
        "gaussian": "Source Gaussian",
        "limited": "Limited linear",
        "central_half": "Central half-width",
    }
    colors = ["#176588", "#ba5a26", "#257753", "#796188"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), layout="constrained")
    images = [
        d["reference_final_columns_release_fraction"],
        options["uniform"]["final_columns_release_fraction"],
    ]
    vmax = 100 * np.max(images)
    for ax, raw, title in zip(
        axes[0],
        images,
        ("Native EAMxx", "Particula, uniform release"),
        strict=True,
    ):
        im = ax.imshow(
            100 * np.array(raw).T,
            origin="lower",
            extent=(0, 50, 0, 50),
            aspect="equal",
            vmin=0,
            vmax=vmax,
            cmap="viridis",
            interpolation="nearest",
        )
        ax.set(
            title=title + " at 50 min", xlabel="East (km)", ylabel="North (km)"
        )
    fig.colorbar(
        im,
        ax=axes[0].tolist(),
        label="Released number per column (%)",
        shrink=0.82,
    )
    ax = axes[1, 0]
    for (key, label), color in zip(names.items(), colors, strict=True):
        ax.plot(
            np.array(d["seconds"]) / 60,
            100 * np.array(options[key]["time_column_l1"]),
            label=label,
            color=color,
        )
    ax.set(
        title="Whole plume versus native",
        xlabel="Minutes since release",
        ylabel="Horizontal column relative L1 (%)",
        ylim=(0, None),
    )
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 1]
    for origin, label, marker in (
        (3, "Native, source 03", "o"),
        (95, "Native, source 95", "s"),
    ):
        series = sorted(
            (
                r
                for r in d["short_step"]["first_transfers"]
                if r["origin"] == origin
                and r["initial_background"] == "standard"
            ),
            key=lambda r: r["dt_seconds"],
        )
        times = [r["dt_seconds"] for r in series]
        ax.plot(
            times,
            [100 * r["fraction_outside_origin"] for r in series],
            marker=marker,
            label=label,
        )
    ax.plot(
        times,
        [100 * r["uniform_resolved_wind_escape_upper_bound"] for r in series],
        "--",
        color="#222222",
        label="Resolved-wind upper bound",
    )
    ax.set(
        xscale="log",
        title="First transfer out of a single source",
        ylabel="Number outside release column (%)",
        xlabel="Time after injection (s)",
        ylim=(0, None),
    )
    ax.set_xticks(times, [str(t) for t in times])
    ax.legend(frameon=False, fontsize=8)
    for ax in axes[1]:
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.figure, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
