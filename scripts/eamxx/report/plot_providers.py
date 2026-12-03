"""Plot the visible aerosol column depth from the two-provider test."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    """Compare common output times on separate and clearly marked scales."""
    data = json.loads((HERE / "provider-results.json").read_text())
    seconds, fixed, wet = np.array(data["series"]).T
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.9), layout="constrained")
    for ax, values, label, color in zip(
        axes,
        [fixed, wet],
        ["Prescribed aerosol", "Particula wet aerosol"],
        ["#174466", "#006f64"],
        strict=True,
    ):
        ax.plot(seconds, values, "o-", color=color, lw=2)
        ax.set(
            xlabel="Seconds since first callback",
            title=label,
            ylabel="Mean column optical depth",
            ylim=(0, max(values) * 1.18),
        )
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "provider-comparison.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
