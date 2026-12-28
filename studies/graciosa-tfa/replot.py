"""Redraw the Graciosa figures from the two public ZIPs without fitting."""

import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as tick
import numpy as np
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "website/public/study-data/graciosa-tfa"
OUT = ROOT / "docs/images/graciosa-tfa"
if not (DATA / "figure-data.zip").is_file():
    DATA = Path.cwd()
    OUT = DATA / "figures"


def gallery(ref):
    """Show the two distinct water concentrations and the measured gas."""
    ink, teal, rust = "#243E43", "#135963", "#A44D21"
    with plt.style.context("particula.toc"):
        mpl.rcParams["svg.hashsalt"] = "graciosa-tfa"
        fig = plt.figure()
        fig.text(
            0.065,
            0.885,
            "TFA in sea spray",
            fontsize=13,
            weight="bold",
            color=ink,
        )
        ax = fig.add_axes([0.055, 0.49, 0.89, 0.34])
        ax.set(xlim=(0, 100), ylim=(0, 40))
        ax.axis("off")
        x = np.linspace(4, 53, 101)
        y = 13 + 1.1 * np.sin(x * 0.56) - 5 * np.exp(-(((x - 23) / 4) ** 2))
        ax.fill_between(x, 2, y, color="#96C3BC")
        ax.plot(x, y, color=teal, lw=1.2)
        ax.plot([4, 4, 53, 53, 4], [34, 2, 2, 34, 34], color=ink, lw=1.6)
        ax.plot([10, 23, 23], [39, 39, 27], c=ink, lw=3)
        ax.plot([23, 23], [26, 9], color=teal, lw=2.4)
        ax.scatter(
            [13, 17, 29, 32, 35, 40, 43, 47, 57],
            [23, 18, 16, 23, 28, 19, 26, 23, 26],
            s=[8, 4, 7, 11, 4, 7, 4, 9, 5],
            color=teal,
        )
        ax.annotate(
            "",
            (69, 26),
            (59, 26),
            arrowprops=dict(arrowstyle="-|>", color=rust, lw=1.8),
        )
        ax.text(
            83,
            26,
            f"{ref['ppt']:.0f} ppt",
            ha="center",
            va="center",
            color=rust,
            weight="bold",
            fontsize=11,
        )
        ax.text(
            83, 14, "tank gas", ha="center", va="center", color=ink, fontsize=10
        )
        fig.text(
            0.065,
            0.402,
            "Unenriched outlet spray alone",
            fontsize=9.5,
            weight="bold",
            color=ink,
        )
        fig.text(
            0.065,
            0.29,
            f"{ref['minimum_mg_L']:.1f} mg/L",
            fontsize=12,
            weight="bold",
            color=rust,
        )
        fig.text(0.48, 0.293, "minimum in water", fontsize=9.3, color=ink)
        fig.text(
            0.065,
            0.185,
            f"{ref['source_ng_L']} ng/L",
            fontsize=12,
            weight="bold",
            color=teal,
        )
        fig.text(0.48, 0.19, "Atlantic example", fontsize=9.3, color=ink)
        fig.text(
            0.065,
            0.066,
            "Estimated load · complete release",
            fontsize=9,
            color=ink,
        )
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            OUT / "toc.svg",
            title="TFA supply from sea spray",
            description="At the estimated loading, unenriched outlet spray alone would require at least 37.1 mg/L to explain 202 ppt of gas. Another Atlantic site had 306 ng/L.",
        )
        plt.close(fig)


def save(fig, name, dpi):
    fig.savefig(OUT / name, dpi=dpi, pil_kwargs={"lossless": True, "method": 6})
    plt.close(fig)


navy = "#163451"
green = "#007b71"
orange = "#b25122"
gray = "#607489"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": navy,
        "text.color": navy,
        "axes.edgecolor": gray,
        "xtick.color": navy,
        "ytick.color": navy,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)


def amounts(table):
    """Compare model gas predictions with the measured daily range."""
    vals = table["ppt"]
    labels = table["label"].to_list()
    fig, ax = plt.subplots(figsize=(10.6, 4.6))
    fig.subplots_adjust(left=0.38, right=0.95, top=0.81, bottom=0.19)
    ax.set_xscale("log")
    ax.set_xlim(0.001, 900)
    ax.set_ylim(-0.6, 5.6)
    ax.set_yticks(range(6), labels[::-1])
    ax.tick_params(axis="y", length=0, pad=12)
    ax.set_xticks(
        [0.001, 0.01, 0.1, 1, 10, 100],
        ["0.001", "0.01", "0.1", "1", "10", "100"],
    )
    ax.xaxis.set_minor_locator(tick.NullLocator())
    ax.grid(axis="x", alpha=0.2)
    ax.set_xlabel(
        "Gaseous TFA after dilution (ppt, logarithmic scale)", labelpad=9
    )
    for i, v in enumerate(vals):
        color = orange if i == 5 else green
        ax.scatter(v, 5 - i, s=70, c=color, zorder=4)
        ax.annotate(
            f"{v:.3g}",
            (v, 5 - i),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            color=color,
            weight="bold",
        )
    ax.hlines(0, table["min_ppt"][-1], table["max_ppt"][-1], lw=2, color=orange)
    fig.text(
        0.025,
        0.925,
        "Even the favorable transfer cases fall short of the tank signal",
        weight="bold",
        fontsize=16,
    )
    fig.text(
        0.025,
        0.86,
        "Model points use 306 ng/L in source water. The orange line spans the seven daily means.",
        fontsize=11,
    )
    save(fig, "supply.webp", 165)


def readings(t, pred):
    """Plot readings and predictions at the center of the test windows."""
    fig, axs = plt.subplots(2, 4, figsize=(12, 6), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.08, bottom=0.14, right=0.97, top=0.82, wspace=0.12, hspace=0.33
    )
    for i, table in enumerate(t.partition_by("day")):
        ax = axs.flat[i]
        day = table["day"][0]
        ax.set_title(day.strftime("%d %b"), fontsize=11)
        x = np.arange(len(table)) * 10
        ax.axvspan(x[-3] - 4, x[-1] + 4, color="#edf4f3")
        ax.plot(x, table["TFA"], ".-", color=navy, markersize=6, lw=1)
        p = pred.filter(pl.col("day") == i)
        for mode, color, mark in [
            ("wash", orange, "v"),
            ("floor", green, "o"),
            ("wall", navy, "+"),
        ]:
            r = p.filter(pl.col("mode") == mode).row(0, named=True)
            val = r["predicted_ppt"]
            ax.scatter(
                r["center_s"], val, marker=mark, s=80, color=color, zorder=5
            )
        ax.set_xticks([0, 30, 60, 90, 120])
        ax.set_ylim(75, 290)
        ax.grid(axis="y", alpha=0.16)
    ax = axs.flat[-1]
    ax.axis("off")
    ax.text(
        0.02,
        0.94,
        "Final three readings",
        weight="bold",
        transform=ax.transAxes,
    )
    for j, (mark, c, label) in enumerate(
        [
            ("v", orange, "Initial gas only"),
            ("o", green, "Continuing source"),
            ("+", navy, "Slow reservoir"),
        ]
    ):
        ax.scatter(
            0.07,
            0.72 - 0.18 * j,
            color=c,
            s=75,
            marker=mark,
            transform=ax.transAxes,
        )
        ax.text(
            0.17,
            0.72 - 0.18 * j,
            label,
            color=c,
            va="center",
            transform=ax.transAxes,
        )
    fig.text(
        0.04,
        0.93,
        "Stored acid and continuing release predict almost the same end of each burst",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.04,
        0.875,
        "Dots mark 10-second observations. Symbols show the predicted mean in each shaded interval.",
        fontsize=11,
    )
    fig.text(0.5, 0.05, "Seconds from first archived reading", ha="center")
    fig.text(0.018, 0.5, "Gaseous TFA (ppt)", rotation=90, va="center")
    save(fig, "bursts.webp", 160)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (
        ZipFile(DATA / "source-data.zip") as source,
        source.open("tank.csv") as stream,
    ):
        tank = (
            pl.read_csv(stream, try_parse_dates=True)
            .sort("datetime")
            .with_columns(day=pl.col("datetime").dt.date())
        )
    with ZipFile(DATA / "figure-data.zip") as archive:
        with archive.open("reference.json") as stream:
            gallery(json.load(stream))
        with archive.open("supply.csv") as stream:
            amounts(pl.read_csv(stream))
        with archive.open("windows.csv") as stream:
            readings(tank, pl.read_csv(stream))


if __name__ == "__main__":
    main()
