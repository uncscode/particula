"""Replot the cloud impact figure."""

import matplotlib
from tables import save_png, table

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

COLORS = {2: "#007b76", 7: "#a94e2a", 8: "#425d99"}
MARKERS = {2: "o", 7: "s", 8: "D"}


def main():
    """Plot the activated number, radius and optical-depth contrast."""
    counts = table("cloud_count")
    profiles = table("cloud_growth")
    contrasts = table("cloud_optics")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": "#243e43",
            "text.color": "#243e43",
            "axes.edgecolor": "#829397",
        }
    )
    fig, (count, growth, optical) = plt.subplots(
        1, 3, figsize=(11, 3.65), layout="constrained"
    )
    for ax in (count, growth, optical):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e7e7", linewidth=0.7)
        ax.tick_params(length=3, color="#829397")
    for c, color in COLORS.items():
        curve = counts[counts.chain == c].sort_values("organic_fraction")
        count.plot(
            100 * curve.organic_fraction,
            curve.activated_cm3,
            color=color,
            marker=MARKERS[c],
            label=f"C{c}",
            lw=1.8,
        )
        g = profiles[profiles.chain == c]
        growth.plot(
            g.height_m,
            g.effective_radius_um,
            color=color,
            lw=1.8,
            marker=MARKERS[c],
            markevery=[-1],
            ms=4,
        )
    count.legend(
        frameon=False,
        ncol=3,
        loc="lower left",
        fontsize=8,
        handlelength=1.1,
        columnspacing=0.8,
    )
    count.set(
        title="Droplets activated",
        ylabel="Activated number (cm⁻³)",
        xlabel="Organic dry volume (%)",
        xticks=[25, 70, 90],
        ylim=(165, 315),
    )
    growth.set(
        title="Growth during ascent",
        xlabel="Height above release (m)",
        ylabel="Effective drop radius (µm)",
        xlim=(16, 105),
        xticks=[20, 40, 60, 80, 100],
    )
    for label, color, marker, name in [
        ("measured", "#243e43", "o", "Measured κ inputs"),
        ("additive", "#a44d21", "s", "Additive κ inputs"),
    ]:
        data = contrasts.query("source==@label and bins==288").sort_values(
            "share"
        )
        delta = data.set_index("share").delta
        optical.plot(
            [0, *100 * delta.index],
            [0, *delta],
            color=color,
            linestyle="-" if label == "measured" else "--",
            label=name,
            marker=marker,
            ms=4.5,
            lw=1.8,
        )
        limit = contrasts.query("share==.2 and source==@label").delta
        lo, hi = limit.min(), limit.max()
        optical.errorbar(
            20,
            delta.loc[0.2],
            yerr=[[delta.loc[0.2] - lo], [hi - delta.loc[0.2]]],
            fmt="none",
            ecolor=color,
            capsize=3,
            lw=1.2,
        )
    optical.axhline(0, color="#829397", lw=0.9)
    optical.yaxis.set_major_formatter(
        FuncFormatter(lambda y, _: "0" if abs(y) < 1e-8 else f"{y:+.02f}")
    )
    optical.set(
        title="Optical effect of C8 versus C7",
        xlabel="Particles carrying the coating (%)",
        ylabel="C8 − C7 optical depth at 550 nm",
        xticks=[0, 20, 50, 100],
        ylim=(-0.105, 0.11),
        yticks=[-0.08, -0.04, 0, 0.04, 0.08],
    )
    optical.legend(frameon=False, loc="upper left", fontsize=8)
    for ax in (count, growth, optical):
        ax.title.set_fontsize(11)
        ax.title.set_weight("bold")
    save_png(fig, "cloud-impact.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
