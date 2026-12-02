"""Plot cell convergence, cloud-local error and integrated cloud exposure."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    """Render the archived statistics with each of the four seeds visible."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    rows = data["layouts"]
    x = np.array([r["particles"] for r in rows])
    blue, amber, teal = "#1e6686", "#9e4d11", "#287458"
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4), layout="constrained")
    for ax, label, key, scatter, title in zip(
        axes[:2],
        ("Final cell", "Cloud-weighted"),
        ("cell_l1", "cloud_cell_time_l1"),
        ("seed_pair_cell_l1", "seed_pair_cloud_l1"),
        (
            "Individual host cells at 50 min",
            "Liquid-cloud-weighted cells over 50 min",
        ),
        strict=True,
    ):
        ax.plot(
            x,
            [100 * r["native"][key] for r in rows],
            "o-",
            color=blue,
            label="Ensemble vs native",
        )
        ax.plot(
            x,
            [100 * r[scatter] for r in rows],
            "s--",
            color=amber,
            label="Between individual seeds",
        )
        ax.plot(
            x[1:],
            [100 * r["change_from_coarser"][key] for r in rows[1:]],
            "D:",
            color=teal,
            label="Change from prior layout",
        )
        ax.set(title=title, ylabel=label + " relative L1 (%)", ylim=(0, None))
    axes[0].legend(frameon=False, fontsize=8)
    ax = axes[2]
    means = []
    for i, row in enumerate(rows):
        values = 1e4 * np.array(row["exposure_fraction_by_seed"])
        ax.scatter(
            [x[i]] * len(values),
            values,
            s=16,
            facecolors="none",
            edgecolors=amber,
            label="Individual seeds" if i == 0 else None,
        )
        means.append(values.mean())
    ax.plot(x, means, "o-", color=blue, label="Ensemble mean")
    ax.axhline(
        1e4 * data["native_time_mean_exposure_fraction"],
        color="#222222",
        ls="--",
        label="Native tracer",
    )
    ax.set(
        title="Time-mean liquid-cloud overlap",
        ylabel="Equivalent particles per 10,000 released",
    )
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Weighted particles per realization")
        ax.set_xticks(
            [x[0], x[1], x[2], x[-1]],
            ["1.4k", "5.6k", "22.5k", f"{x[-1] / 1e3:.0f}k"],
        )
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.figure, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
