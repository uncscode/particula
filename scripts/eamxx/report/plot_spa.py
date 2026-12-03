"""Render stock SPA and the live particle split from saved CASS histories."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.ticker import LogFormatterMathtext

HERE = Path(__file__).resolve().parent


def maps(data):
    """Compare column-integrated CCN over time on one absolute color scale."""
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(8.7, 4.35),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    norm = PowerNorm(0.5, vmin=0, vmax=50)
    for row, (key, label) in enumerate(
        (("spa", "SPA"), ("particula", "Particula"))
    ):
        for col, secs in enumerate((0, 3000, 6000)):
            ax = axes[row, col]
            values = (
                np.asarray(data[key]["ccn_column_per_m2"][str(secs)]) / 1e10
            )
            if np.min(values) < 0 or np.max(values) > norm.vmax:
                raise ValueError("CCN outside the common color scale")
            field = ax.imshow(
                values,
                origin="lower",
                extent=(0, 50, 0, 50),
                cmap="viridis",
                norm=norm,
                interpolation="nearest",
                aspect="equal",
            )
            ax.set(xticks=[0, 25, 50], yticks=[0, 25, 50])
            if col == 0:
                ax.set_ylabel(label + "\nNorth (km)")
            if row == 0:
                ax.set_title(f"{secs // 60} min")
            else:
                ax.set_xlabel("East (km)")
    cb = fig.colorbar(field, ax=axes, shrink=0.85, ticks=[0, 1, 5, 10, 25, 50])
    cb.set_label("Column CCN (10¹⁰ m⁻²)")
    fig.savefig(HERE / "spa-ccn.png", dpi=180)
    plt.close(fig)


def response(data):
    """Show both providers on matched axes for optics, P3 and radiation."""
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), layout="constrained")
    for key, label, color, style in (
        ("spa", "SPA", "#9b4908", "--"),
        ("particula", "Particula", "#006a69", "-"),
    ):
        sec, tau, nc, sw = np.array(data[key]["series"]).T
        for ax, y in zip(axes, (tau, nc / 1e6, sw), strict=True):
            ax.plot(sec / 60, y, label=label, lw=2, ls=style, color=color)
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(LogFormatterMathtext())
    axes[0].legend(frameon=False, loc="center right")
    for ax, title, unit in zip(
        axes,
        ("Aerosol optical depth", "Peak droplet number", "Surface sunlight"),
        (
            "Mean column AOD",
            "Million droplets per kg",
            "Mean downward SW (W/m²)",
        ),
        strict=True,
    ):
        ax.set(
            title=title,
            ylabel=unit,
            xlabel="Minutes since release",
            xlim=(0, 100),
            xticks=(0, 50, 100),
        )
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "spa-response.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    result = json.loads((HERE / "spa-comparison.json").read_text())
    maps(result)
    response(result)
