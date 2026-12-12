"""Plot activation, phase separation and surface-tension comparisons."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from tables import save_png, table

INK, TEAL, RUST, BLUE, GREY = (
    "#263744",
    "#007e76",
    "#ad582b",
    "#4168a5",
    "#73818a",
)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GREY,
        "xtick.color": INK,
        "ytick.color": INK,
    }
)


def plot_pair():
    """Set up the shared two-panel layout."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.75), layout="constrained")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e7e9", linewidth=0.7)
    return fig, axes


def finish(fig, name):
    """Save and close one figure."""
    save_png(fig, name, dpi=175)
    plt.close(fig)


def activation():
    """Compare chain means and host-specific differences."""
    fig, (ax, host_ax) = plot_pair()
    k = table("activation")
    phase = table("chain_fit")
    sulf = k.filter(host="AS", v=0.7).sort("chain")
    model = phase.sort("chain")
    if list(sulf["chain"]) != [2, 7, 8] or list(model["chain"]) != [2, 7, 8]:
        raise ValueError("Expected C2, C7 and C8 for sulfate.")
    x = np.arange(3)
    ax.errorbar(
        x - 0.12,
        sulf["target"],
        yerr=sulf["sd"],
        fmt="o",
        color=INK,
        capsize=3,
        label="Observed mean ± SD",
    )
    ax.scatter(
        x,
        sulf["published"],
        marker="s",
        facecolor="white",
        edgecolor=GREY,
        label="Published additive κ",
    )
    ax.scatter(
        x + 0.12,
        model["pred"],
        marker="D",
        color=TEAL,
        label="Phase-fitted AIOMFAC",
    )
    ax.set(
        xticks=x,
        xticklabels=["C2", "C7", "C8"],
        ylabel="Activation-derived κ",
        ylim=(0.17, 0.54),
        xlim=(-0.38, 2.38),
        title="70% organic volume on ammonium sulfate",
    )
    ax.legend(frameon=False, fontsize=8)
    for i, (host, style, color) in enumerate(
        [("AS", "o", TEAL), ("NaCl", "s", BLUE)]
    ):
        v = (
            k.filter(host=host)
            .pivot(index="v", on="chain", values="target")
            .sort("v")
        )
        host_ax.scatter(
            x + (-0.07 if i == 0 else 0.07),
            v["8"] - v["7"],
            color=color,
            marker=style,
            label="Ammonium sulfate" if i == 0 else "Sodium chloride",
        )
    host_ax.axhline(0, color=GREY, lw=0.9)
    host_ax.set(
        xticks=x,
        xticklabels=["25%", "70%", "90%"],
        ylim=(-0.032, 0.059),
        ylabel="Measured mean κ(C8) − κ(C7)",
        xlabel="Organic dry volume",
        xlim=(-0.38, 2.38),
        title="The chain effect varies with composition",
    )
    host_ax.legend(frameon=False, fontsize=8, loc="lower right")
    finish(fig, "activation.png")


def separation():
    """Compare visible drying onsets with the phase-fit direction."""
    fig, (ax, direction) = plot_pair()
    obs = table("separation")
    for h, m, c in [("AS", "o", TEAL), ("NaCl", "s", BLUE)]:
        group = obs.filter(host=h).drop_nulls(subset=["rh"])
        ax.errorbar(
            100 * group["v"],
            group["rh"],
            yerr=group["sd"],
            fmt=m,
            color=c,
            capsize=3,
            label="Ammonium sulfate" if h == "AS" else "Sodium chloride",
        )
    ax.set(
        xticks=[50, 70, 90],
        xlim=(44, 96),
        ylim=(50, 88),
        xlabel="Organic dry volume (%)",
        ylabel="Separation humidity (% RH)",
        title="C8 separation observed during drying",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    d = table("direction")
    for power, col, label, mark in [
        (0, RUST, "Constant interaction", "o"),
        (2, TEAL, "Concentration-dependent", "s"),
    ]:
        g = d.filter(power=power).sort("rh", descending=True)
        direction.plot(
            g["rh"], 1000 * g["gap"], marker=mark, color=col, label=label
        )
    direction.axhline(0.2, color=GREY, ls=":", lw=1.2, label="Fitted threshold")
    direction.set(
        xlim=(65.5, 58.9),
        xticks=[64.8, 62.2, 59.6],
        ylim=(-0.1, 2.3),
        xlabel="Relative humidity, decreasing (%)",
        ylabel="Free-energy gain (10⁻³ RT per dry mole)",
        title="The direction tests the phase fit",
    )
    direction.legend(frameon=False, fontsize=8, loc="upper right")
    finish(fig, "separation.png")


def interface():
    """Compare wet surface tensions and mixed-particle activation."""
    fig, (ax, transfer) = plot_pair()
    floor = table("surface").sort("chain")
    if list(floor["chain"]) != [7, 8]:
        raise ValueError("Expected tension measurements for C7 and C8.")
    x = np.arange(2)
    ax.errorbar(
        x - 0.065,
        floor["obs"],
        yerr=floor["reported_sd"],
        fmt="o",
        color=INK,
        capsize=3,
        label="Observed mean ± SD",
    )
    ax.scatter(
        x + 0.065,
        floor["predicted_floor"],
        marker="^",
        color=RUST,
        label="Gibbs model minimum",
    )
    ax.set(
        xticks=x,
        xticklabels=["Pure C7", "Pure C8"],
        xlim=(-0.45, 1.45),
        ylim=(33, 48.5),
        ylabel="Surface tension (mN/m)",
        title="Pure wet particles near saturation",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    wet = (
        table("activation")
        .filter(pl.col("chain") != 2, host="AS", v=0.7)
        .sort("chain")
    )
    transfer.errorbar(
        x - 0.13,
        wet["target"],
        yerr=wet["sd"],
        fmt="o",
        capsize=3,
        color=INK,
        label="Observed mean ± SD",
    )
    transfer.plot(
        x, floor["gibbs"], "^--", lw=1.1, color=RUST, label="Gibbs surface law"
    )
    transfer.plot(
        x + 0.13,
        floor["cooperative"],
        "s-",
        lw=1.1,
        color=TEAL,
        label="Cooperative surface fit",
    )
    transfer.set(
        xticks=x,
        xticklabels=["C7", "C8"],
        xlim=(-0.42, 1.42),
        ylim=(0.21, 0.32),
        ylabel="Activation-derived κ",
        title="Transfer to 70%-organic sulfate particles",
    )
    transfer.legend(frameon=False, fontsize=8, loc="upper left")
    finish(fig, "interface.png")
