"""Rebuild the coupling diagram and exposure plots."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
HOST, PART, INK = "#174466", "#006f64", "#173140"


def overview():
    """Show the four operations in one accepted exchange in execution order."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 10), ylim=(0, 4.6))
    ax.axis("off")

    def card(x, y, owner, title, lines, color, face):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                4.32,
                1.47,
                boxstyle="round,pad=0.04,rounding_size=0.11",
                fc=face,
                ec=color,
                lw=1,
            )
        )
        ax.text(x + 0.16, y + 1.18, owner, color=color, size=10, weight="bold")
        ax.text(x + 0.16, y + 0.86, title, color=INK, size=15, weight="bold")
        ax.text(
            x + 0.16,
            y + 0.62,
            lines,
            size=11.5,
            va="top",
            color=INK,
            linespacing=1.35,
        )

    def arrow(a, b, color):
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=2, mutation_scale=17
            ),
        )

    card(
        0.2,
        2.9,
        "EAMxx   /   HOMME + SHOC",
        "Advance air and vapor",
        "Transport the vapor tracer. Supply winds,\n"
        "pressure layers, temperature and mixing.",
        HOST,
        "#edf4f8",
    )
    card(
        5.45,
        2.9,
        "Particula   /   trajectory integration",
        "Move persistent particles",
        "Sample winds at (x, y, p). Apply vertical\n"
        "spreading using SHOC diffusivity.",
        PART,
        "#eaf5f1",
    )
    card(
        5.45,
        0.26,
        "Particula   /   gas–particle exchange",
        "Grow particles and return feedback",
        "Debit vapor and grow particles. Aggregate\n"
        "CCN and optical properties by host layer.",
        PART,
        "#eaf5f1",
    )
    card(
        0.2,
        0.26,
        "EAMxx   /   P3 + RRTMGP",
        "Advance clouds and radiation",
        "P3 consumes CCN. Radiation consumes\noptics on its scheduled solves.",
        HOST,
        "#edf4f8",
    )
    arrow((4.57, 3.64), (5.38, 3.64), HOST)
    arrow((7.62, 2.85), (7.62, 1.81), PART)
    arrow((5.38, 1.0), (4.59, 1.0), PART)
    arrow((2.35, 1.81), (2.35, 2.85), HOST)
    ax.text(2.52, 2.33, "Next host interval", va="center", color=HOST, size=11)
    ax.text(7.79, 2.33, "Updated positions", va="center", color=PART, size=11)
    fig.savefig(HERE / "exchange.png", dpi=190, facecolor="white")
    plt.close(fig)


def exposures():
    """Compare local donor losses with the live response to CCN suppression."""
    data = json.loads((HERE.parent / "capability-results.json").read_text())
    vapor = data["vapor"]

    def donor(a):
        """Convert kilograms to micrograms."""
        return np.asarray(a) * 1e9

    fig, (mass, cloud) = plt.subplots(1, 2, figsize=(9.6, 3.4))
    layer = np.arange(1, 6)
    mass.bar(
        layer - 0.17,
        donor(vapor["runs"][0]["donor_kg"]),
        width=0.34,
        color="#b75b25",
        label="100 s endpoint",
    )
    mass.bar(
        layer + 0.17,
        donor(vapor["runs"][1]["donor_kg"]),
        width=0.34,
        color=PART,
        label="100 s along path",
    )
    mass.scatter(
        layer + 0.17,
        donor(vapor["analytic_donor_kg"]),
        marker="_",
        color="black",
        s=95,
        zorder=5,
        label="Analytic",
    )
    mass.set(
        xlabel="Vapor donor layer",
        ylabel="Vapor removed (µg)",
        title="Prescribed crossing",
        xticks=layer,
    )
    mass.legend(frameon=False, fontsize=9)
    series = np.array(data["live_cloud"]["series"])
    cloud.plot(series[:, 0] / 60, series[:, 3] / 1e6, color=HOST, lw=2)
    cloud.set(
        xlabel="Minutes since release",
        ylabel="Maximum |Δ droplet number| (million/kg)",
        title="Live CCN suppression",
        xlim=(0, 100),
        ylim=(0, None),
    )
    for ax in (mass, cloud):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=0.7, w_pad=2.8)
    fig.savefig(HERE / "exposure.png", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    overview()
    exposures()
