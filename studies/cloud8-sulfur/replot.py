"""Redraw the CLOUD8 study entirely from the published ZIP, without CUDA."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/cloud8-sulfur/figure-data.zip"
OUT = ROOT / "docs/images/cloud8-sulfur"
if not DATA.is_file():
    DATA = Path("figure-data.zip")
    OUT = Path("figures")

TEAL, RUST, INK = "#006d70", "#b04420", "#19374b"


def read(name):
    """Keep the trailing zero in run 1306.20."""
    with ZipFile(DATA) as archive, archive.open(name + ".csv") as stream:
        return pl.read_csv(stream, schema_overrides={"stage": pl.String})


def gallery(row):
    """Compare one chamber stage with its initial sulfur supply."""
    with plt.style.context("particula.toc"):
        mpl.rcParams["svg.hashsalt"] = "cloud8-sulfur"
        fig = plt.figure()
        fig.text(0.07, 0.88, "CLOUD8", weight="bold", fontsize=16)
        fig.text(0.07, 0.785, "Chamber run " + row["stage"], fontsize=11)
        ax = fig.add_axes([0.07, 0.19, 0.87, 0.53])
        ax.set(xlim=(0, 15.6), ylim=(0, 2.2))
        ax.set_axis_off()
        for y, label, key, color in [
            (1.53, "Measured gain", "obs", TEAL),
            (0.42, "From initial SO₂", "cap", RUST),
        ]:
            value = row[key]
            ax.text(0, y + 0.33, label, fontsize=11, weight="bold")
            ax.barh(y, value, height=0.39, color=color)
            ax.text(
                value + 0.35,
                y,
                f"{value:.2f}",
                va="center",
                fontsize=11,
                color=color,
                weight="bold",
            )
        fig.text(0.07, 0.085, "Dry volume (µm³/cm³)", fontsize=11)
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            OUT / "toc.svg",
            title="Sulfur budget in CLOUD8 run 1249.03",
            description=(
                "The count-corrected volume gain was 11.66 cubic micrometers "
                "per cubic centimeter. Full conversion of the initial sulfur "
                "dioxide gives 4.83 with uniform late loss."
            ),
        )
        plt.close(fig)


def save(fig, name):
    """Write one full-resolution lossless image for both website themes."""
    fig.savefig(
        OUT / (name + ".webp"),
        dpi=165,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


def budget(table):
    """Keep a common volume scale for all four chamber expansions."""
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    pos = np.arange(4)
    gain = table["obs"].to_numpy()
    cap = table["cap"].to_numpy()
    ax.barh(pos - 0.16, gain, height=0.26, color=TEAL, label="Measured gain")
    ax.errorbar(
        gain,
        pos - 0.16,
        xerr=gain * 0.05,
        color=INK,
        fmt="none",
        capsize=4,
        lw=1.6,
    )
    ax.barh(
        pos + 0.16,
        cap,
        height=0.26,
        color=RUST,
        label="Full conversion of initial SO₂",
    )
    for j, (g, c) in enumerate(zip(gain, cap, strict=True)):
        ax.text(
            g * 1.05 + 0.27,
            j - 0.16,
            f"{g:.2f}",
            va="center",
            color=TEAL,
            weight="bold",
        )
        ax.text(
            c + 0.27,
            j + 0.16,
            f"{c:.2f}",
            va="center",
            color=RUST,
            weight="bold",
        )
    ax.set(
        xlim=(0, 18.5),
        ylim=(3.55, -0.55),
        xlabel="Dry volume gain (µm³/cm³ of initial air)",
    )
    ax.set_yticks(pos, table["stage"].to_list())
    ax.set_ylabel("CLOUD8 run")
    ax.axhline(1.5, color="#c3ced3", lw=0.8)
    ax.grid(axis="x", color="#e2e9ed")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2)
    save(fig, "inventory")


def sizes(table):
    """Difference successive cumulative counts to get disjoint size bins."""
    table = table.filter(
        (pl.col("bins") == 1024)
        & (pl.col("stage") == "1249.09")
        & (pl.col("height") == 120)
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.3, 4.05))
    fig.subplots_adjust(
        left=0.09, right=0.98, bottom=0.17, top=0.75, wspace=0.31
    )
    for held, label, color, style, marker in [
        (False, "Finite SO₂", TEAL, "-", "o"),
        (True, "Maintained SO₂", RUST, "--", "s"),
    ]:
        series = table.filter(pl.col("held") == held).sort("diameter")
        diameter = series["diameter"].to_numpy()
        count = series["count"].to_numpy()
        np.testing.assert_allclose(diameter, np.arange(201) / 20)
        if not (np.max(np.diff(count)) <= 1e-8 and count[-1] < 0.01):
            raise ValueError("Invalid cumulative count or truncated spectrum")
        y = -np.diff(count[::5])
        left.stairs(y, diameter[::5], fill=True, alpha=0.12, color=color)
        left.stairs(y, diameter[::5], color=color, lw=2, linestyle=style)
        right.plot(
            diameter,
            count,
            color=color,
            lw=2.2,
            ls=style,
            label=label,
            marker=marker,
            markevery=[60, 120],
            ms=6,
        )
    for ax in (left, right):
        ax.set(xlabel="Wet diameter (µm)", xlim=(0, 9), ylim=(0, None))
        ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        ax.grid(axis="y", color="#e2e9ed")
        for x in (3, 6):
            ax.axvline(x, lw=1, color="#8799a3", ls=":", zorder=0)
    left.set_title("Number in each 0.25 µm bin", loc="left")
    right.set_title("Number at or above each size", loc="left")
    left.set_ylabel("Particles per cm³")
    right.set_ylabel("Particles per cm³")
    right.set_ylim(0, 5100)
    fig.legend(
        loc="upper center", frameon=False, ncol=2, bbox_to_anchor=(0.5, 0.99)
    )
    save(fig, "sizes")


def water(table):
    """Show all 16 matched water histories on both physical responses."""
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.7), layout="constrained")
    for ax, key, title, unit, color in zip(
        axes,
        ["growth", "n3"],
        ["Extra dry volume", "Extra drops ≥3 µm at 120 m"],
        ["µm³/cm³", "Droplets per cm³"],
        [RUST, TEAL],
        strict=True,
    ):
        values = table.sort("j", "delta")[key].to_numpy().reshape(16, 3)
        x = np.array([0.85, 0.90, 0.95])
        ax.plot(x, values.T, color=color, alpha=0.29, lw=1.1)
        med = np.median(values, axis=0)
        ax.plot(x, med, color=color, marker="o", lw=3)
        for i, v in enumerate(med):
            ax.annotate(
                f"{v:.2f}" if key == "growth" else f"{v:.0f}",
                (x[i], v),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                weight="bold",
                color=INK,
                bbox=dict(
                    facecolor="white", alpha=0.8, edgecolor="none", pad=0.5
                ),
            )
        ax.set(
            xlim=(0.837, 0.963),
            xticks=x,
            ylabel=unit,
            xlabel="Peak liquid water (g/m³)",
        )
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#e2e9ed")
        ax.set_ylim(bottom=0)
    save(fig, "water")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    stages = read("budget")
    if not (
        stages["stage"].to_list()
        == [
            "1249.03",
            "1249.09",
            "1306.20",
            "1306.27",
        ]
    ):
        raise ValueError("Unexpected CLOUD8 run order")
    gallery(stages.row(0, named=True))
    with plt.rc_context(
        {
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#96a8b0",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.axisbelow": True,
        }
    ):
        budget(stages)
        sizes(read("spectra"))
        water(read("water"))
