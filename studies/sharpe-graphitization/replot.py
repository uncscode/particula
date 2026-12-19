"""Replot the study from the two compact archives without running a model."""

from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import toc
from matplotlib.lines import Line2D
from PIL import Image
from tables import DATA, FIGURES, read

INK = "#203d46"
TEAL = "#00646c"
RUST = "#ac4d22"
SLATE = "#536e78"
GRID = "#dce6e7"
PALE = "#d7eded"
WARM = "#f4dac5"
WHITE = "#ffffff"
SAMPLES = ("X1", "X2", "X4", "X5")
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "axes.edgecolor": SLATE,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlesize": 12,
    "axes.titlepad": 12,
    "axes.labelpad": 6,
    "axes.axisbelow": True,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "legend.fontsize": 9.5,
    "lines.linewidth": 2,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
}


def export(fig, folder, name):
    """Select a lossless encoding and compare all decoded channels."""
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=180)
    plt.close(fig)
    source = Image.open(stream).convert("RGB")
    png = BytesIO()
    source.save(png, format="PNG", optimize=True)
    path = folder / (name + ".webp")
    source.save(path, format="WEBP", lossless=True, method=6)
    with Image.open(path) as image:
        np.testing.assert_array_equal(
            np.asarray(source), np.asarray(image.convert("RGB"))
        )
    print(name, source.size, "PNG", png.tell(), "WebP", path.stat().st_size)
    if path.stat().st_size >= png.tell():
        raise ValueError(f"Reconsider encoding for {name}")


def geometry(source, data):
    """Keep the image tracks and the reported spectral indices separate."""
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9.2, 4.05), gridspec_kw={"width_ratios": [1.32, 1]}
    )
    fig.subplots_adjust(
        left=0.092, right=0.972, bottom=0.185, top=0.85, wspace=0.31
    )
    v = read(data, "ranges").filter(
        (pl.col("power") == 3) & (pl.col("error") == 0.025)
    )
    a.set_title("A   Five image tracks per sample")
    a.set(
        xlim=(13, 404),
        ylim=(0, 110),
        xlabel="Grid temperature (°C)",
        ylabel="Mean of cubed diameter ratios (%)",
        xticks=[25, 100, 200, 300, 389],
        yticks=[0, 25, 50, 75, 100],
    )
    a.grid(axis="y")
    for sample, c, fill, style in [
        ("X2", TEAL, PALE, "-"),
        ("X1", RUST, WARM, "--"),
    ]:
        rows = v.filter(pl.col("sample") == sample).sort("temp_c")
        t = np.r_[25.0, rows["temp_c"]]
        lo = np.r_[1.0, rows["lower"]] * 100
        hi = np.r_[1.0, rows["upper"]] * 100
        a.fill_between(t, lo, hi, color=fill, alpha=0.85)
        for edge in (lo, hi):
            a.plot(t, edge, color=c, ls=style, lw=1.1)
        a.vlines(t, lo, hi, lw=1.4, color=c)
        a.text(
            208,
            0.5 * (lo[3] + hi[3]),
            sample,
            color=c,
            weight="bold",
            fontsize=10,
            va="center",
        )
    b.set_title("B   Reported sp² index")
    b.set(
        xlim=(-0.025, 0.69),
        ylim=(-0.55, 3.95),
        xlabel="Index relative to graphite",
        xticks=[0, 0.2, 0.4, 0.6],
    )
    b.set_yticks([3, 2, 1, 0], labels=SAMPLES)
    b.grid(axis="x")
    sp = read(source, "sp2")
    for i, s in enumerate(SAMPLES):
        r = (
            sp.filter(pl.col("sample") == s)
            .sort("temp_c")["normalized_sp2"]
            .to_numpy()
        )
        j = 3 - i
        color = {"X1": RUST, "X2": TEAL}.get(s, SLATE)
        b.plot(r, [j, j], lw=2.5, color=color)
        for x, text, face, dx in [
            (r[0], f"{r[0]:.2f}", WHITE, -0.026),
            (r[1], f"{r[1]:.2f}", color, 0.026),
        ]:
            b.plot(x, j, "o", mec=color, mfc=face, ms=8, mew=1.7)
            b.text(
                x + dx,
                j,
                text,
                ha="left" if dx > 0 else "right",
                va="center",
                color=color,
                fontsize=9.2,
            )
    b.legend(
        handles=[
            Line2D(
                [],
                [],
                c=INK,
                marker="o",
                mfc=face,
                linestyle="none",
                label=label,
            )
            for face, label in [(WHITE, "25 °C"), (INK, "389 °C")]
        ],
        loc="upper center",
        ncol=2,
        columnspacing=1,
        handletextpad=0.25,
        borderpad=0.2,
    )
    return fig


def spectra(source, data):
    """Plot the blue curves on a single post-edge normalization."""
    trace = read(source, "trace").filter(pl.col("sample") == "X2")
    scores = (
        read(data, "bands")
        .filter(
            (pl.col("sample") == "X2")
            & (pl.col("window") == "main")
            & (pl.col("delta_ev") == 0.1)
        )
        .row(0, named=True)
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1, 1.14]}
    )
    fig.subplots_adjust(
        left=0.104, right=0.97, bottom=0.185, top=0.84, wspace=0.24
    )
    for t, c, ls, denom in [
        (25, TEAL, "-", scores["b0"]),
        (389, RUST, "--", scores["b1"]),
    ]:
        s = trace.filter(pl.col("temp_c") == t).sort("energy_ev")
        for ax in (a, b):
            ax.plot(
                s["energy_ev"],
                s["norm_od"].to_numpy() / denom,
                color=c,
                label=f"{t} °C",
                ls=ls,
                lw=2.1,
            )
    a.set_title("A   X2 near the carbon edge")
    a.set(
        xlim=(283.9, 287.35),
        xticks=[284, 285, 286, 287],
        ylabel="Optical density / post-edge mean",
        ylim=(0, 2.23),
        yticks=[0, 0.5, 1.0, 1.5, 2.0],
    )
    b.set_title("B   X2 around 307 eV")
    b.set(
        xlim=(301.5, 319.8), xticks=[302, 306, 310, 314, 318], ylim=(0.78, 2.23)
    )
    for ax in (a, b):
        ax.set_xlabel("Photon energy (eV)")
        ax.grid(axis="y")
    for ax, lo, hi, label in [
        (a, 284.5, 285.6, "W"),
        (b, 305, 309, "G"),
        (b, 310, 319, "B"),
    ]:
        ax.axvspan(
            lo, hi, color=PALE if label != "G" else WARM, ec="none", zorder=-1
        )
        ax.text(
            (lo + hi) / 2,
            ax.get_ylim()[1] - 0.10,
            label,
            ha="center",
            weight="bold",
            color=INK,
        )
    fig.subplots_adjust(top=0.76)
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.01),
    )
    return fig


def scans(data):
    """Display area-integrated field and pooled ratios, without pixel errors."""
    fields = read(data, "fields").filter(pl.col("group") != "od_le_1.5")
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.6), sharey=True)
    fig.subplots_adjust(
        left=0.123, right=0.973, bottom=0.24, top=0.82, wspace=0.13
    )
    for ax, key, title in zip(
        axes,
        ("pre_factor", "near_factor", "post_factor"),
        ("278 eV", "285.4 eV", "320 eV"),
        strict=True,
    ):
        ax.set_title(title, loc="center", pad=8)
        ax.set(
            xlim=(0.62, 1.27), xticks=[0.7, 0.85, 1, 1.15], ylim=(-0.4, 3.45)
        )
        ax.set_yticks(
            range(4),
            labels=[
                f"{s}   n={n}"
                for s, n in zip(reversed(SAMPLES), (3, 5, 7, 4), strict=True)
            ],
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.grid(axis="y")
        ax.axvline(1, lw=1.25, c=SLATE, ls="--", zorder=0)
        for i, s in enumerate(reversed(SAMPLES)):
            group = fields.filter(pl.col("sample") == s)
            pool = group.filter(pl.col("group") == "pool")[key][0]
            values = group.filter(pl.col("group") != "pool")[key].to_numpy()
            ax.hlines(i, 1, pool, lw=3, color=TEAL)
            ax.plot(pool, i, "D", ms=6, mfc=TEAL, mec=TEAL, zorder=3)
            ax.plot(
                values,
                i + np.array([-0.22, 0.22])[: len(values)],
                "o",
                ms=5,
                mfc=WHITE,
                mec=INK,
                mew=1.2,
            )
    fig.text(
        0.55,
        0.055,
        "Integrated optical density in the stack / earlier map",
        ha="center",
        fontsize=10.5,
    )
    axes[1].legend(
        handles=[
            Line2D([], [], marker=m, mfc=c, mec=k, ls="none", label=name)
            for m, c, k, name in [
                ("D", TEAL, TEAL, "Pooled particles"),
                ("o", WHITE, INK, "Individual fields"),
            ]
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.14),
        ncol=2,
        handletextpad=0.2,
        borderpad=0,
    )
    return fig


def time_check(source, data):
    """Show the measurement and two sensitivity tests on separate axes."""
    ambient = read(source, "poulain").sort("minimum_s")
    base = read(data, "plateau").filter(
        (pl.col("diameter_nm") == 0)
        & (pl.col("rise") == 0.2)
        & (pl.col("seconds") >= 0.9)
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 4.05), sharey=True)
    fig.subplots_adjust(
        left=0.092, right=0.97, bottom=0.20, top=0.832, wspace=0.14
    )
    a.set_title("A   Leipzig ambient aerosol")
    a.set_ylabel("Outlet volume / 3.1 s reference")
    a.set_xlabel("Minimum heating time (s)")
    b.set_title("B   Synthetic mixtures")
    b.set_xlabel("Prescribed heating time (s)")
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set(
            xlim=(0.75, 11.0),
            ylim=(0.81, 1.19),
            yticks=[0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15],
        )
        ax.set_xticks([0.9, 1.9, 3.1, 9.4], labels=["0.9", "1.9", "3.1", "9.4"])
        ax.minorticks_off()
        ax.grid(axis="y")
        ax.axhline(1, color=SLATE, lw=1.1)
    a.errorbar(
        ambient["minimum_s"],
        ambient["mean"],
        yerr=ambient["sd"],
        color=INK,
        fmt="o",
        ms=6,
        capsize=5,
        lw=1.5,
    )
    a.text(
        0.04,
        0.045,
        "Mean ± SD   ·   Poulain et al. (2014)",
        transform=a.transAxes,
        color=SLATE,
        fontsize=9.2,
    )
    for name, material, color, style, symbol, label in [
        ("primary", "initial", TEAL, "-", "o", "Evaporation"),
        ("primary", "bulk", RUST, "--", "s", "Conversion"),
        (
            "higher_activation",
            "bulk",
            SLATE,
            ":",
            "^",
            "Higher activation energy",
        ),
    ]:
        q = base.filter(
            (pl.col("case") == name) & (pl.col("path") == material)
        ).sort("seconds")
        b.plot(
            q["seconds"],
            q["relative"],
            ls=style,
            color=color,
            marker=symbol,
            label=label,
            mfc=WHITE if material == "initial" else color,
            ms=8 if material == "initial" else 4,
            mew=1.4,
            lw=1.7,
        )
    b.legend(
        loc="upper right", fontsize=9.0, borderaxespad=0.1, labelspacing=0.26
    )
    return fig


def origin(data):
    """Show the pooled match and the size discrimination at the same time."""
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9.2, 4.0), gridspec_kw={"width_ratios": [0.95, 1.25]}
    )
    fig.subplots_adjust(
        left=0.09, right=0.979, bottom=0.175, top=0.79, wspace=0.18
    )
    q = read(data, "plateau").filter(
        (pl.col("case") == "primary")
        & (pl.col("rise") == 0.2)
        & (pl.col("seconds") == 3.1)
    )
    a.set_title("A   Equal-volume mixture")
    b.set_title("B   The same mixture by size")
    for ax in (a, b):
        ax.set(ylim=(0, 74), yticks=[0, 20, 40, 60])
        ax.grid(axis="y")
    a.set_ylabel("Mass remaining (% of inlet)")
    a.set_xticks(
        [0, 1], labels=["Evaporation", "With conversion"], fontsize=9.7
    )
    a.set_xlim(-0.68, 1.68)
    b.set_xticks([0, 1, 2], labels=["100 nm", "200 nm", "400 nm"])
    b.set_xlim(-0.61, 2.61)
    for i, model in enumerate(["initial", "bulk"]):
        m = q.filter(pl.col("path") == model).sort("diameter_nm")
        for j, row in enumerate(m.iter_rows(named=True)):
            ax = b if j else a
            x = (j - 1 + (i - 0.5) * 0.335) if j else i
            width = 0.305 if j else 0.57
            total = 100 * row["remaining"]
            formed = 100 * row["product"]
            unaltered = total - formed
            ax.bar(x, unaltered, width, color=TEAL, linewidth=0)
            ax.bar(x, formed, width, bottom=unaltered, color=RUST, linewidth=0)
            ax.text(
                x,
                total + 1.4,
                f"{total:.1f}" if j else f"{total:.0f}%",
                color=INK,
                ha="center",
                va="bottom",
                fontsize=9.1,
                weight="bold",
            )
            if j == 0 and formed > 0:
                ax.text(
                    x,
                    unaltered + formed / 2,
                    f"{formed:.0f}",
                    color=WHITE,
                    va="center",
                    ha="center",
                    weight="bold",
                )
                ax.text(
                    x,
                    unaltered / 2,
                    f"{unaltered:.0f}",
                    color=WHITE,
                    va="center",
                    ha="center",
                    weight="bold",
                )
    fig.legend(
        handles=[
            Line2D(
                [], [], ls="none", ms=10, marker="s", color=color, label=label
            )
            for color, label in [
                (TEAL, "Stable at entry"),
                (RUST, "Product retained during heating"),
            ]
        ],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.01),
        handletextpad=0.25,
    )
    return fig


def loadings(data):
    """Show the shared targets and the unrefitted loading response."""
    g = read(data, "number").filter(
        (pl.col("wall") == 0) & (~pl.col("equal_mass"))
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9.35, 4.35), gridspec_kw={"width_ratios": [1.0, 1.13]}
    )
    fig.subplots_adjust(
        left=0.177, right=0.973, bottom=0.165, top=0.803, wspace=0.34
    )
    a.set_title("A   Three matched readings")
    b.set_title("B   Change only the loading")
    a.set(
        xlim=(25, 72),
        ylim=(-0.65, 3.9),
        xticks=[30, 40, 50, 60, 70],
        xlabel="Inlet mass retained (%)",
    )
    a.set_yticks(
        [3, 2, 1, 0],
        labels=[
            "200 nm   0.9 s",
            "400 nm   0.9 s",
            "400 nm   9.4 s",
            "400 nm   0.9 s",
        ],
    )
    a.tick_params(axis="y", length=0, pad=6, labelsize=9.5)
    a.axhspan(-0.65, 0.58, color=PALE, zorder=-2)
    a.text(
        26,
        0.31,
        "After 8× dilution",
        va="center",
        ha="left",
        fontsize=9,
        color=TEAL,
    )
    a.grid(axis="x")
    a.spines["left"].set_visible(False)
    b.set_xscale("log")
    b.set(
        xlim=(0.60, 41),
        ylim=(37, 88),
        yticks=[40, 50, 60, 70, 80],
        ylabel="400 nm mass left at 9.4 s (%)",
        xlabel="400 nm inlet loading (mg m⁻³)",
    )
    b.set_xticks([1.0, 3.0, 10.0, 30.0], labels=["1", "3", "10", "30"])
    b.minorticks_off()
    b.grid(axis="y")
    level = g.filter(pl.col("multiple") == 1)["large_load"][0] / 1000
    b.axvline(level, c=SLATE, lw=1.2, ls=":")
    b.text(
        level * 0.92,
        85,
        "Matched",
        ha="right",
        va="center",
        color=SLATE,
        fontsize=9,
    )
    for model, c, ls, symbol, label in [
        ("evaporation", TEAL, "-", "o", "Evaporation alone"),
        ("conversion", RUST, "--", "D", "With conversion"),
    ]:
        q = g.filter(pl.col("path") == model)
        same = q.filter(pl.col("multiple") == 1).sort("diameter_nm", "seconds")
        lowered = q.filter(
            (pl.col("multiple") == 0.125)
            & (pl.col("diameter_nm") == 400)
            & (pl.col("seconds") == 0.9)
        )
        m = np.r_[same["mass"], lowered["mass"]] * 100
        style = dict(
            color=c,
            marker=symbol,
            mfc=WHITE if model == "evaporation" else c,
            ms=9 if model == "evaporation" else 4.5,
            mew=1.5,
        )
        a.plot(m, [3, 2, 1, 0], ls="none", **style)
        line = q.filter(
            (pl.col("seconds") == 9.4) & (pl.col("large_load") >= 700.0)
        ).sort("large_load")
        b.plot(
            line["large_load"].to_numpy() / 1000,
            line["mass"].to_numpy() * 100,
            ls=ls,
            **style,
            label=label,
        )
        a.text(
            m[-1],
            -0.44,
            f"{m[-1]:.1f}",
            color=c,
            ha="center",
            fontsize=9.2,
            weight="bold",
        )
    for i, y in enumerate((3, 2, 1)):
        a.text(m[i] + 2, y, f"{m[i]:.1f}", color=INK, va="center", fontsize=9)
    fig.legend(
        *b.get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.53, 1.01),
    )
    return fig


def decision(data):
    """Separate identical cooled predictions by removing returning vapor."""
    g = read(data, "cooled").filter(
        (pl.col("ratio") == 0.5) & (pl.col("wall") == 0)
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9.4, 4.1), gridspec_kw={"width_ratios": [1.08, 1]}
    )
    fig.subplots_adjust(
        left=0.087, right=0.965, bottom=0.20, top=0.79, wspace=0.3
    )
    a.set_title("A   After cooling")
    a.set(
        xlim=(-0.45, 2.42),
        ylim=(20, 67),
        yticks=[20, 30, 40, 50, 60],
        ylabel="Inlet mass retained (%)",
    )
    a.set_xticks(
        [0, 1, 2],
        labels=["200 nm\nShort", "400 nm\nLong", "400 nm\nLong, stripped"],
    )
    a.grid(axis="y")
    a.axvspan(1.5, 2.42, color=PALE, zorder=-2)
    b.set_title("B   Remove vapor before cooling")
    b.set(
        xlim=(-3, 104),
        ylim=(20, 67),
        yticks=[20, 30, 40, 50, 60],
        xlabel="Vapor removed in the long run (%)",
        ylabel="400 nm mass retained (%)",
    )
    b.grid(axis="y")
    for model, color, ls, marker, label in [
        ("refitted", TEAL, "-", "o", "Evaporation refit"),
        ("conversion", RUST, "--", "D", "With conversion"),
    ]:
        line = g.filter(pl.col("model") == model).sort("capture")
        keep = line.filter(pl.col("capture") == 0.99)
        m = 100 * np.array([line["small"][0], line["long"][0], keep["long"][0]])
        style = dict(
            color=color,
            marker=marker,
            mfc=WHITE if model == "refitted" else color,
            ms=9 if model == "refitted" else 4.5,
            mew=1.5,
        )
        a.plot([0, 1, 2], m, ls="none", **style)
        for i, v in enumerate(m):
            if model == "refitted" and i < 2:
                continue
            a.text(
                i,
                v + 3.2,
                f"{v:.1f}",
                color=INK if i < 2 else color,
                ha="center",
                weight="bold",
            )
        b.plot(
            100 * line["capture"].to_numpy(),
            100 * line["long"].to_numpy(),
            ls=ls,
            **style,
            label=label,
            markevery=[0, 1, 2, 3, 5],
        )
    fig.legend(
        *b.get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.53, 1.012),
    )
    b.text(4, 23.5, "Only the long path changes.", fontsize=9.2, color=SLATE)
    return fig


def reversal(data):
    """Hold the particle source fixed while changing heater temperature."""
    scan = read(data, "temperature")
    tests = read(data, "split")
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9.75, 4.45), gridspec_kw={"width_ratios": [1.12, 1]}
    )
    fig.subplots_adjust(
        left=0.082, right=0.975, bottom=0.17, top=0.80, wspace=0.64
    )
    a.set_title("A   One feed, two explanations")
    a.set(
        xlim=(193, 347),
        ylim=(36, 94),
        xticks=[200, 235, 265, 300, 340],
        yticks=[40, 50, 60, 70, 80, 90],
        xlabel="Peak temperature (°C)",
        ylabel="Inlet mass retained (%)",
    )
    a.grid(axis="y")
    for case, color, marker, label in [
        (
            "two_feeds",
            TEAL,
            "o",
            "Evaporation, 400 nm fit",
        ),
        ("conversion", RUST, "D", "With conversion"),
    ]:
        line = scan.filter(
            (pl.col("case") == case) & (pl.col("strip") == 0)
        ).sort("peak_c")
        value = 100 * line.filter(pl.col("peak_c") == 235)["mass"].item()
        a.text(
            253,
            66 if case == "two_feeds" else 39.2,
            f"{value:.1f}%",
            ha="center",
            size=9.5,
            color=color,
            weight="bold",
        )
        a.plot(
            line["peak_c"],
            100 * line["mass"],
            color=color,
            marker=marker,
            ms=4,
            ls="-" if case == "two_feeds" else "--",
            label=label,
        )
    for i in (235, 300):
        a.axvline(i, color=SLATE, lw=0.95, ls=":", zorder=-2)
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.51, 1.005),
    )
    b.set_title("B   Hotter minus cooler")
    b.set(
        xlim=(-9.5, 18.9),
        ylim=(-0.7, 5.9),
        xticks=[-8, 0, 8, 16],
        xlabel="Change (percentage points)",
    )
    b.axvspan(8, 19, color=PALE, zorder=-2)
    b.axvline(0, color=SLATE, lw=0.95)
    b.axvline(8, color=TEAL, ls=":", lw=1.6, zorder=0)
    b.text(8.6, 5.48, "8-point limit", fontsize=9, color=TEAL)
    names = [
        "two_feeds",
        "equal_energy",
        "yield_60",
        "energy_120",
        "yield_80",
        "conversion",
    ]
    labels = [
        "Evaporation",
        "100 kJ/mol",
        "60% yield",
        "120 kJ/mol",
        "80% yield",
        "Conversion",
    ]
    b.set_yticks(range(6), labels, fontsize=9.5)
    for i, key in enumerate(names):
        row = tests.filter(pl.col("case") == key).row(0, named=True)
        v = 100 * row["difference"]
        b.barh(i, v, height=0.49, color=TEAL if i == 0 else RUST)
        b.text(
            8.55 if key == "yield_60" else max(v, 0) + 0.45,
            i,
            f"{v:+.1f}",
            va="center",
            color=INK,
            fontsize=9.3,
            weight="bold",
        )
    return fig


def directions(data):
    """Show where illustrative rates give a rising or falling response."""
    full = read(data, "sign").filter(pl.col("seconds") == 9.4)
    primary = read(data, "number").filter(pl.col("path") == "conversion")[
        "activation"
    ][0]
    thermal = full.filter((pl.col("alpha") == 0.01) & (pl.col("multiple") == 1))
    rate = full.filter(
        (pl.col("activation") == primary) & (pl.col("enthalpy") == 100000.0)
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(10.25, 4.2), gridspec_kw={"width_ratios": [5, 6]}
    )
    fig.subplots_adjust(
        left=0.096, right=0.99, bottom=0.23, top=0.79, wspace=0.29
    )
    fig.text(
        0.50,
        0.936,
        "Hotter minus cooler after 9.4 seconds (percentage points)",
        ha="center",
        weight="bold",
        color=INK,
        fontsize=12,
    )
    for ax, table, y, x, title, xlabel, ylabel in [
        (
            a,
            thermal,
            "activation",
            "enthalpy",
            "A   Temperature dependence",
            "Vaporization enthalpy (kJ/mol)",
            "Activation (kJ/mol)",
        ),
        (
            b,
            rate,
            "alpha",
            "multiple",
            "B   Competing rates",
            "Multiple of the fitted conversion rate",
            "Accommodation",
        ),
    ]:
        xv = table[x].unique().sort().to_numpy()
        yv = table[y].unique().sort().to_numpy()
        values = 100 * table.sort(y, x)["difference"].to_numpy().reshape(
            len(yv), len(xv)
        )
        ax.set_title(title)
        ax.set_xticks(
            range(len(xv)),
            [f"{u / 1000:g}" if ax == a else f"{u:g}" for u in xv],
        )
        ax.set_yticks(
            range(len(yv)),
            [f"{u / 1000:.1f}" if ax == a else f"{u:.2f}" for u in yv],
        )
        ax.set(
            xlabel=xlabel,
            ylabel=ylabel,
            xlim=(-0.5, len(xv) - 0.5),
            ylim=(len(yv) - 0.5, -0.5),
        )
        ax.spines[["bottom", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=5)
        for (j, i), v in np.ndenumerate(values):
            color = TEAL if v < 0 else RUST
            magnitude = min(abs(v) / 20.0, 1)
            face = np.ones(3) * (1 - magnitude) + magnitude * np.asarray(
                matplotlib.colors.to_rgb(color)
            )
            linear = np.where(
                face <= 0.04045, face / 12.92, ((face + 0.055) / 1.055) ** 2.4
            )
            luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
            fitted = (
                xv[i] == 100000 and yv[j] == primary
                if ax == a
                else xv[i] == 1 and yv[j] == 0.01
            )
            ax.add_patch(
                plt.Rectangle(
                    (i - 0.5, j - 0.5),
                    1,
                    1,
                    facecolor=face,
                    edgecolor=WHITE,
                    lw=2,
                )
            )
            if fitted:
                ax.add_patch(
                    plt.Rectangle(
                        (i - 0.46, j - 0.46),
                        0.92,
                        0.92,
                        fill=False,
                        edgecolor=INK,
                        lw=2,
                    )
                )
            ax.text(
                i,
                j,
                f"{v:+.1f}" if abs(v) >= 0.05 else "0.0",
                ha="center",
                va="center",
                fontsize=9.4,
                color=WHITE if luminance < 0.18 else "#071316",
                weight="bold" if fitted else "normal",
            )
    return fig


def render(folder, archives):
    """Read only compact zipped CSVs and export through the same RGB path."""
    source = archives / "source-data.zip"
    data = archives / "figure-data.zip"
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, chart, args in [
            ("geometry", geometry, (source, data)),
            ("spectra", spectra, (source, data)),
            ("scans", scans, (data,)),
            ("time", time_check, (source, data)),
            ("origin", origin, (data,)),
            ("loading", loadings, (data,)),
            ("decision", decision, (data,)),
            ("reversal", reversal, (data,)),
            ("directions", directions, (data,)),
        ]:
            export(chart(*args), folder, name)
    toc.draw(data, folder)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=FIGURES)
    cli.add_argument("--data", type=Path, default=DATA)
    args = cli.parse_args()
    render(args.output, args.data)
