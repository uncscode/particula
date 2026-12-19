"""Redraw the Svalbard comparison from the published figure tables."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

root = Path(__file__).resolve().parents[2]
out = root / "docs/images/svalbard-inp"
out.mkdir(parents=True, exist_ok=True)
archive = root / "website/public/study-data/svalbard-inp/figure-data.zip"
if not archive.exists():
    archive = Path("figure-data.zip")


def read(name):
    """Read one CSV directly from the offline archive."""
    with ZipFile(archive) as book, book.open(name + ".csv") as stream:
        return pl.read_csv(stream)


def save(fig, name):
    """Write the lossless figure and release its canvas."""
    fig.savefig(
        out / (name + ".webp"),
        dpi=165,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


def gallery(rows):
    """Compare mixed minus direct primary ice in the 16 July layer."""
    plt.rcParams["svg.hashsalt"] = "svalbard-inp"
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        fig.text(0.07, 0.88, "Svalbard cloud", weight="bold", fontsize=13)
        fig.text(0.07, 0.78, "Simulated ice per 1,000 L", fontsize=10)
        fig.text(0.07, 0.69, "Mixed fit minus direct fit", fontsize=9.5)
        ax = fig.add_axes([0.07, 0.25, 0.86, 0.38])
        ax.set(xlim=(-6.1, 4.1), ylim=(-0.65, 1.65))
        ax.set_axis_off()
        ax.plot([0, 0], [-0.56, 1.56], color=navy, lw=1.2)
        for y, label, c in [(1, "Log", red), (0, "Linear", teal)]:
            x = 1000 * rows["freeze_diff"][1 - y]
            ax.barh(y, x, height=0.46, color=c)
            ax.text(-6.05, y, label, va="center", weight="bold", fontsize=9)
            ax.text(
                0.33 if y else -0.33,
                y,
                f"{x:+.2f}".replace("-", "−"),
                ha="left" if y else "right",
                va="center",
                weight="bold",
                fontsize=11,
                color=c,
            )
        fig.text(0.07, 0.13, "16 July  ·  0.8 m/s ascent", fontsize=9.2)
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            out / "toc.svg",
            title="Two ways to join seven freezing measurements",
            description=(
                "In the simulated 16 July layer, the mixed fit produces "
                "3.54 fewer ice crystals per 1,000 litres with log "
                "interpolation and 1.39 more with linear interpolation."
            ),
        )
        plt.close(fig)


def cloud(rows):
    """Display both soundings with the same scale and uncertainty convention."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True, sharey=True)
    for ax, day in zip(axes, [15, 16], strict=True):
        ax.axvline(0, color=navy, lw=1.2)
        ax.set_axisbelow(True)
        ax.grid(axis="x", c=faint, lw=0.7)
        ax.set_title(
            f"{day} July     •     "
            + ("Warmer layer" if day == 15 else "Colder layer"),
            loc="left",
            fontsize=12,
            weight="bold",
            pad=15,
        )
        for j, (w, hist) in enumerate(
            [(0.8, True), (0.8, False), (0.2, True), (0.2, False)]
        ):
            for law, marker, color, offset in [
                ("log", "o", red, 0.12),
                ("linear", "s", teal, -0.12),
            ]:
                row = rows.filter(day=day, w=w, history=hist, law=law).row(
                    0, named=True
                )
                x = 1000 * row["freeze_diff"]
                ax.errorbar(
                    x,
                    3 - j + offset,
                    xerr=1000 * row["freeze_se"],
                    fmt=marker,
                    ms=6,
                    c=color,
                    capsize=3,
                    label=law.title() if j == 0 else None,
                )
        ax.set(xlim=(-35, 7), ylim=(-0.5, 3.6), xticks=[-30, -20, -10, 0, 5])
        ax.set_yticks(
            [3, 2, 1, 0],
            [
                "0.8 m/s, prior wetting",
                "0.8 m/s, first wet",
                "0.2 m/s, prior wetting",
                "0.2 m/s, first wet",
            ],
        )
        ax.axhline(1.5, color=faint, lw=1)
    axes[1].legend(
        loc="lower left", frameon=False, title="Interpolation", alignment="left"
    )
    fig.supxlabel(
        "Primary ice per 1,000 standard litres of air   ·   mixed minus direct",
        y=0.035,
        fontsize=11,
    )
    fig.subplots_adjust(
        left=0.18, right=0.985, bottom=0.19, top=0.86, wspace=0.08
    )
    save(fig, "cloud")


navy = "#1b3741"
teal = "#006864"
red = "#aa4424"
faint = "#d1dce3"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.color": navy,
        "ytick.color": navy,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "font.family": "DejaVu Sans",
    }
)


def plot():
    """Show the mean calibration and the individual filter ratios."""
    ref = read("reference")
    pairs = read("rise").row(0, named=True)
    dates = read("pairs")
    f, (a, b) = plt.subplots(
        1, 2, figsize=(11.8, 4.8), gridspec_kw={"width_ratios": [1.13, 1]}
    )
    t = ref["Temp"].to_numpy()
    for ax in [a, b]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", c=faint, lw=0.75)
    a.set_title(
        "A   Matching the cold end leaves a warm excess",
        loc="left",
        weight="bold",
        fontsize=12,
        pad=15,
    )
    a.set_yscale("log")
    m = ref["observed"].to_numpy()
    a.errorbar(
        t,
        m,
        yerr=[m - ref["lower"].to_numpy(), ref["upper"].to_numpy() - m],
        color=teal,
        marker="o",
        ms=7,
        capsize=4,
        lw=2.2,
        label="Measured mean and range",
        zorder=5,
    )
    for k, label, c, style in [
        ("scaled", "Scaled NoBac", red, "s--"),
        ("bacteria", "Base minus NoBac", navy, "^:"),
    ]:
        a.plot(t, ref[k].to_numpy(), style, lw=2, ms=6, c=c, label=label)
    a.set_xlim(-8.9, -26.4)
    a.set_xticks(t)
    a.set_ylim(0.00065, 12)
    a.set_yticks([0.001, 0.01, 0.1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"])
    a.minorticks_off()
    a.legend(loc="upper left", frameon=False, fontsize=10)
    a.set(
        xlabel="Freezing temperature (°C)",
        ylabel="Cumulative ice nuclei per litre",
    )
    a.annotate(
        "Cold fit",
        (-25, m[-1]),
        (-22.8, 1.8),
        ha="center",
        fontsize=10,
        arrowprops={"arrowstyle": "->", "color": navy},
    )
    b.set_title(
        "B   All five pairs exceed the six-curve limit",
        loc="left",
        weight="bold",
        fontsize=12,
        pad=15,
    )
    ratios = dates["n20"].to_numpy() / dates["n125"].to_numpy()
    np.testing.assert_((np.isclose(ratios[0], 93.3902)))
    b.bar(range(5), ratios, color=teal, width=0.58)
    b.set(
        ylim=(0, 105),
        xlabel="July 2016 filter",
        ylabel="Count at −20 °C ÷ count at −12.5 °C",
    )
    b.set_xticks(range(5), ["I", "II", "III", "IV", "V"])
    for j, r in enumerate(ratios):
        b.text(j, r + 2, f"{r:.1f}", ha="center", weight="bold")
    for k, c, ls, label in [
        ("ratio", navy, ":", "Ratio of means"),
        ("max_ratio", red, "--", "Six-curve limit"),
    ]:
        r = float(pairs[k])
        b.axhline(r, ls=ls, c=c, lw=1.65)
        b.lines[-1].set_label(f"{label}  {r:.2f}")
    b.legend(loc="upper right", frameon=True, edgecolor="white", framealpha=1.0)
    f.subplots_adjust(
        left=0.08, right=0.985, bottom=0.15, top=0.89, wspace=0.26
    )
    save(f, "spectrum")


def mixtures():
    """Contrast the calibrated spectra between filter temperatures."""
    z = read("curves").to_numpy()
    f, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for ax in [a, b]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", c=faint, lw=0.7)
    a.set_title(
        "A   Both fits pass through all seven points",
        loc="left",
        weight="bold",
        fontsize=12,
        pad=12,
    )
    a.set_yscale("log")
    a.plot(z[:, 0], z[:, 2], c=teal, lw=2.2, label="Direct fit")
    a.plot(z[:, 0], z[:, 3], c=red, ls="--", lw=1.8, label="Mixed fit")
    a.plot(
        z[:, 0], z[:, 1], c=navy, ls=":", lw=2, label="Fitted dust contribution"
    )
    a.scatter(z[::250, 0], z[::250, 2], s=39, c=navy, zorder=5)
    a.legend(loc="upper left", frameon=False, fontsize=10)
    a.set_xlim(-9.5, -25.5)
    a.set_xticks(z[::250, 0])
    a.set_xticklabels(["−10", "−12.5", "−15", "−17.5", "−20", "−22.5", "−25"])
    a.set_yticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    a.minorticks_off()
    a.set(
        xlabel="Freezing temperature (°C)",
        ylabel="Cumulative ice nuclei per litre",
    )
    b.set_title(
        "B   The gap changes as the air cools",
        loc="left",
        fontsize=12,
        weight="bold",
        pad=12,
    )
    b.axhline(0, c=navy, lw=0.8)
    b.axvspan(-15.786, -16.704, color=teal, alpha=0.09)
    for i, c, style, label in [
        (2, red, "-", "Logarithmic"),
        (4, teal, "--", "Linear"),
    ]:
        b.plot(
            z[:, 0],
            1000 * (z[:, i + 1] - z[:, i]),
            style,
            c=c,
            lw=2,
            label=label,
        )
    b.set_xlim(-15, -17.5)
    b.set_ylim(-3.7, 1.5)
    b.text(-16.24, -3.37, "16 July layer", ha="center", c=teal, fontsize=10)
    b.legend(loc="upper center", ncol=2, frameon=False, fontsize=10)
    b.set(
        xlabel="Freezing temperature (°C)",
        ylabel="Mixed minus direct per 1,000 litres",
    )
    f.subplots_adjust(
        left=0.074, right=0.98, bottom=0.17, top=0.87, wspace=0.25
    )
    save(f, "fits")


if __name__ == "__main__":
    rows = read("mixed")
    gallery(
        rows.filter(day=16, w=0.8, history=True).sort("law", descending=True)
    )
    plot()
    mixtures()
    cloud(rows)
