"""Redraw the DCOTSS comparison from local CSV tables, without fitting models."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image

NAME = Path(__file__).resolve().parent.name
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website" / "public" / "study-data" / NAME
IMAGES = ROOT / "docs" / "images" / NAME
INK, TEAL, RUST = "#243E43", "#135963", "#A44D21"
GRAY, PALE, SAND = "#617679", "#CAD9D2", "#EFD1A5"


def table(source, name, **constraints):
    with source.open(name + ".csv") as stream:
        t = pl.read_csv(stream, infer_schema_length=None)
    return t.filter(**constraints) if constraints else t


def pair(wspace=0.37, height=3.35):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, height))
    fig.subplots_adjust(
        left=0.09, right=0.965, bottom=0.2, top=0.77, wspace=wspace
    )
    return fig, a, b


def heading(ax, title):
    ax.set_title(title, loc="left", pad=28, weight="bold", fontsize=11)


def key(ax, n=2):
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.025),
        ncols=n,
        borderaxespad=0,
        borderpad=0,
        frameon=False,
        fontsize=8.4,
        columnspacing=1.2,
        handletextpad=0.5,
        handlelength=1.3,
    )


def dumbbell(ax, y, left, right, labels):
    ax.hlines(y, left, right, color=PALE, lw=3)
    ax.scatter(left, y, c=TEAL, s=39, label=labels[0], zorder=3)
    ax.scatter(right, y, c=RUST, s=36, marker="D", label=labels[1], zorder=3)
    ax.invert_yaxis()
    ax.grid(axis="x")
    key(ax)


def field(z):
    t = table(z, "flight_check").filter(pl.col("flight") > 0).sort("flight")
    fig, a, b = pair(0.32, 3.6)
    y = np.arange(t.height)
    heading(a, "A   Particles bearing EC")
    heading(b, "B   Small particles by instrument")
    for ax in (a, b):
        ax.set_yticks(y, [f"RF{f}" for f in t["flight"]])
        ax.set_ylim(-0.6, t.height - 0.4)
        ax.tick_params(axis="y", length=0)
        ax.axhspan(3.5, 5.65, facecolor="#FBF2E3", zorder=-2)
    dumbbell(a, y, t["small"], t["large"], ("100–316 nm", "316–866 nm"))
    a.set(
        xlim=(-0.012, 0.401),
        xticks=np.arange(5) / 10,
        xlabel="Fraction within each size range",
    )
    a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    dumbbell(
        b,
        y,
        t["imaging_ratio"],
        t["counter_ratio"],
        ("X-ray images", "Optical counter"),
    )
    b.set(
        xlim=(0, 8.35),
        xticks=np.arange(0, 9, 2),
        xlabel="Small / large number ratio",
    )
    return fig


def location(z):
    t = table(z, "offset")
    fig, a, b = pair(0.48)
    heading(a, "A   Projected offsets")
    heading(b, "B   Weighting changes the fit")
    a.bar(t["r_mid"], t["p"], width=0.091, color=TEAL, label="Figure 6")
    a.stairs(
        t["random_probability"],
        np.arange(11) / 10,
        color=RUST,
        lw=2,
        label="One core ratio",
    )
    a.set(
        xlim=(0, 1),
        ylim=(0, 0.25),
        xlabel="Offset / maximum host radius",
        ylabel="Fraction of marks",
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    key(a)
    p = table(z, "placement", scale=1.0, clearance=0.0)
    for i, (law, label, color) in enumerate(
        [("volume", "Volume", TEAL), ("surface", "Rim", RUST)]
    ):
        vals = [
            p.filter(law=law, s4=s)["error"].item() for s in ("number", "mass")
        ]
        b.bar(
            np.arange(2) + 0.18 * (2 * i - 1),
            vals,
            width=0.33,
            label=label,
            color=color,
        )
    b.axhline(0.116, ls="--", lw=1.2, color=GRAY)
    b.text(0.5, 0.119, "0.116 reference", ha="center", fontsize=8.5, color=GRAY)
    b.set(
        ylim=(0, 0.138),
        xticks=[0, 1],
        xticklabels=["By particle", "By mass"],
        xlabel="Reading of Table S4",
        ylabel="Smallest cumulative error",
    )
    key(b)
    return fig


def compact(z):
    w = table(z, "widths", case="nominal", wave_nm=550)
    t = table(z, "populations", test="mass")
    fig, a, b = pair(0.75, 3.65)
    fig.subplots_adjust(left=0.08, right=0.98)
    heading(a, "A   Matching EC mass by host size")
    heading(b, "B   Maximum gap at 550 nm")
    for side, color, label, shift in [
        ("A", TEAL, "High absorption", -2.3),
        ("B", RUST, "Low absorption", 2.3),
    ]:
        s = (
            t.filter(side=side)
            .group_by("core_nm")
            .agg(pl.sum("ec_share"))
            .sort("core_nm")
        )
        a.bar(
            s["core_nm"] + shift,
            s["ec_share"],
            width=4.6,
            color=color,
            label=label,
        )
    a.set(
        xlim=(30, 310),
        xlabel="Core diameter (nm)",
        ylabel="Fraction of total EC mass",
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    key(a)
    tests = [
        "images",
        "mass",
        "mass_shared_cdf",
        "mass_d43",
        "mass_binary",
        "joint",
    ]
    labels = [
        "Images",
        "Mass",
        "Mass + offset",
        "Mass + D₄₃",
        "Mass + χ₂",
        "Joint sizes",
    ]
    y = np.arange(len(tests))
    v = [w.filter(test=test)["width"].item() for test in tests]
    b.barh(y, v, color=[GRAY, TEAL, TEAL, RUST, RUST, RUST], height=0.63)
    b.set(
        yticks=y,
        yticklabels=labels,
        xlim=(0, 8.4),
        xlabel="Difference in MAC (m²/g EC)",
    )
    b.tick_params(axis="y", length=0)
    b.invert_yaxis()
    for j, val in enumerate(v):
        b.text(val + 0.13, j, f"{val:.2f}", va="center", fontsize=8.6)
    return fig


def shape(z):
    fig, a, b = pair(0.35, 3.55)
    heading(a, "A   Matching shape labels")
    heading(b, "B   Finer labels restrict the choices")
    labels_table = table(z, "linkage", tol=0.02)
    cell = table(z, "cells", tol=0.02, classification="two")
    groups = [
        labels_table.filter(case="hist"),
        cell.filter(wave_nm=530),
        cell.filter(wave_nm=660),
    ]
    for i, (test, label, color) in enumerate(
        [
            ("none", "None", GRAY),
            ("pooled", "Pooled", TEAL),
            ("linked", "Paired", RUST),
        ]
    ):
        a.bar(
            np.arange(3) + 0.25 * (i - 1),
            [g.filter(test=test)["width"].item() for g in groups],
            width=0.22,
            color=color,
            label=label,
        )
    a.set(
        xticks=np.arange(3),
        xticklabels=["ADDA\n532 nm", "Cells\n530 nm", "Cells\n660 nm"],
        ylabel="MAC gap (m²/g BC)",
    )
    key(a, 3)
    cls = labels_table.filter(case="classes")
    tests = ["two", "threshold", "three", "exact"]
    for i, test in enumerate(tests):
        group = cls.filter(test=test)
        obs = group.filter(shuffle=-1)["width"].item()
        other = group.filter(pl.col("shuffle") >= 0)["width"]
        if len(other):
            b.vlines(
                i,
                min(other),
                max(other),
                color=PALE,
                lw=10,
                label="Reassigned" if i == 0 else None,
            )
        b.scatter(
            i,
            obs,
            color=RUST,
            marker="D",
            s=34,
            zorder=3,
            label="Original" if i == 0 else None,
        )
    b.set(
        xticks=np.arange(4),
        xticklabels=["Collapsed", r"$D_f$ ≥ 2.2", "Three", r"Exact $D_f$"],
        xlim=(-0.45, 3.45),
        ylabel="MAC gap (m²/g BC)",
    )
    b.tick_params(axis="x", labelsize=8)
    for ax in (a, b):
        ax.set_ylim(-0.06, 2.36)
        ax.grid(axis="y")
    key(b)
    return fig


def experiment(z):
    fig, a, b = pair(0.39, 3.55)
    heading(a, "A   Model distributions")
    heading(b, "B   Detection with 135 particles")
    t = table(z, "quantiles", mix=0.5)
    for col, color, style, label in [
        ("volume", TEAL, "-", "Volume"),
        ("alternative", RUST, "--", "Half at rim"),
    ]:
        a.plot(
            t[col], 1 - t["probability"], style, lw=2, color=color, label=label
        )
    a.set(
        xlim=(0, 1),
        ylim=(0, 1.03),
        xlabel="Threshold on offset / free radius",
        ylabel="Fraction above threshold",
    )
    t = table(z, "prospective", mix=0.5)
    a.axvline(t.filter(error=0.025)["t"].item(), ls=":", color=GRAY)
    for mix, color, mark, label in [
        (1.0, TEAL, "o", "All at rim"),
        (0.5, RUST, "D", "Half at rim"),
    ]:
        s = table(z, "prospective", mix=mix, separable=True).sort("error")
        limit = s["overlap_at"][0]
        b.plot(
            s["error"],
            s["power"],
            marker=mark,
            color=color,
            label=label,
            lw=1.4,
            ms=5,
        )
        b.axvline(limit, color=color, ls=":", lw=1.45)
    b.axhline(0.9, lw=1, color=GRAY, ls="--")
    b.set(
        xlim=(-0.005, 0.15),
        xticks=[0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15],
        xticklabels=["0", ".025", ".05", ".075", ".10", ".125", ".15"],
        ylim=(0, 1.06),
        xlabel="Maximum absolute error in ratio",
        ylabel="Worst detection probability",
    )
    for ax in (a, b):
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        key(ax)
    return fig


def labels(z):
    fig, a, b = pair(0.38, 3.7)
    heading(a, "A   Overlap in reference spectra")
    t = table(z, "reference_spectra", split="held")
    a.axvline(0.35, color=GRAY, lw=1.1, ls="--")
    a.axhline(0.05, color=GRAY, lw=1.1, ls="--")
    for group, name, mark, color in [
        ("SC", "Soot", "D", TEAL),
        ("BrC", "Brown carbon", "o", RUST),
    ]:
        sample = t.filter(group=group)
        a.scatter(
            sample["response"],
            sample["prominence"],
            marker=mark,
            color=color,
            s=39,
            edgecolor="white",
            linewidth=0.7,
            label=name,
        )
    a.annotate(
        "BL-4",
        xy=(0.564, 0.093),
        xytext=(0.636, 0.092),
        fontsize=8,
        color=RUST,
        arrowprops=dict(arrowstyle="-", lw=0.8, color=RUST),
    )
    a.set(
        xlim=(0.18, 0.76),
        ylim=(-0.226, 0.175),
        xlabel="285.4 eV response relative to graphite",
        ylabel="307 eV prominence",
        xticks=[0.2, 0.35, 0.5, 0.65],
        yticks=[-0.2, -0.1, 0, 0.05, 0.15],
    )
    key(a)
    heading(b, "B   Labels to check by flight")
    t = table(z, "envelope", allowed=0, pixels=3, ovf=8).sort("flight")
    y = np.arange(t.height)
    b.barh(y, t["take_large"], height=0.60, color=TEAL, label="Large, EC+")
    b.barh(
        y,
        t["take_small"],
        height=0.60,
        left=t["take_large"],
        color=SAND,
        label="Small, EC−",
    )
    for j, (large, small) in enumerate(
        t.select("take_large", "take_small").iter_rows()
    ):
        b.text(
            large + small + 2,
            j,
            f"{large} + {small}",
            va="center",
            fontsize=8.4,
        )
    b.set(
        xlim=(0, 110),
        xticks=[0, 20, 40, 60, 80, 100],
        xlabel="Particles if all checks must agree",
    )
    b.set_yticks(y, [f"RF{f}" for f in t["flight"]])
    b.invert_yaxis()
    b.tick_params(axis="y", length=0)
    b.grid(axis="x")
    key(b)
    return fig


def footprint(z):
    fig, a, b = pair(0.42, 3.55)
    heading(a, "A   Large particles labeled EC")
    t = table(z, "opportunities", side="maximum").filter(pl.col("flight") > 0)
    first = t.filter(kind="number").sort("flight")
    second = t.filter(kind="cap").sort("flight")
    y = np.arange(first.height)
    a.set_yticks(y, [f"RF{f}" for f in first["flight"]])
    a.hlines(y, first["expected"], second["expected"], color=PALE, lw=2.8)
    a.scatter(
        first["expected"], y, c=GRAY, marker="|", s=75, label="Count", lw=2
    )
    a.scatter(
        second["expected"],
        y,
        facecolors="none",
        edgecolors=RUST,
        s=63,
        lw=1.5,
        label="Area",
        zorder=3,
    )
    a.scatter(
        first["large"], y, c=TEAL, marker="D", s=17, label="Observed", zorder=4
    )
    a.set(
        xlim=(-1, 32),
        xticks=[0, 5, 10, 15, 20, 25, 30],
        ylim=(5.55, -0.55),
        xlabel="EC positives at 316–866 nm",
    )
    key(a, 3)
    heading(b, "B   Can random patches suffice?")
    d = table(z, "shapes", threshold=80, mixture="equal")
    for panel, marker, label, color in [
        ("3B", "o", "Figure 3B", TEAL),
        ("S4B", "D", "Figure S4B", RUST),
    ]:
        u = d.filter(panel=panel).sort("edge_nm")
        b.plot(
            u["edge_nm"],
            u["limit"],
            color=color,
            marker=marker,
            lw=1.5,
            markersize=5,
            label=label,
        )
    needed = table(z, "reversals", pixels=3, ovf=8)["needed"].sum()
    b.axhline(needed, color=GRAY, ls="--", lw=1.2)
    b.text(67, 56, f"{needed} needed", color=INK, ha="right", fontsize=8.4)
    b.set(
        xlim=(-3, 73),
        xticks=[0, 17.5, 35, 70],
        xticklabels=["0", "17.5", "35", "70"],
        ylim=(0, 140),
        yticks=[0, 35, 70, 105, 135],
        xlabel="Excluded border width (nm)",
        ylabel="Most isolated errors retained",
    )
    key(b)
    for ax in (a, b):
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    return fig


def save(fig, file, compare):
    options = {"dpi": 300, "facecolor": "white"}
    fig.savefig(file, **options, pil_kwargs={"lossless": True, "method": 6})
    if compare:
        raw = BytesIO()
        fig.savefig(raw, format="png", **options, pil_kwargs={"optimize": True})
        raw.seek(0)
        with Image.open(raw) as png, Image.open(file) as webp:
            assert (
                png.convert("RGBA").tobytes() == webp.convert("RGBA").tobytes()
            )
            print(
                file.name,
                webp.size,
                file.stat().st_size,
                "bytes vs",
                len(raw.getvalue()),
                "PNG",
            )
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=DATA / "figure-data.zip")
    p.add_argument("--output", type=Path, default=IMAGES)
    p.add_argument(
        "--compare",
        action="store_true",
        help="Also compare decoded pixels with optimized PNGs",
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    style = {
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titlecolor": INK,
        "axes.edgecolor": GRAY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": "#E0E8E5",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.labelpad": 6,
    }
    with mpl.rc_context(style), ZipFile(args.archive) as z:
        for plot in (
            field,
            location,
            compact,
            shape,
            experiment,
            labels,
            footprint,
        ):
            save(plot(z), args.output / (plot.__name__ + ".webp"), args.compare)


if __name__ == "__main__":
    main()
