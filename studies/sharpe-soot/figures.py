"""Redraw the article from the two small ZIP files, without rerunning models."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from particula.plotting.toc import add_toc_logo, save_toc_svg
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/sharpe-soot"
IMAGES = ROOT / "docs/images/sharpe-soot"
INK = "#243E43"
TEAL = "#135963"
RUST = "#A44D21"
SLATE = "#617679"
PALE = "#CAD9D2"
GOLD = "#EFD1A5"
PAPER = "#FBF2E3"
GRID = "#DFE7E4"
GREY = "#F2F5F3"
FONT = {
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": SLATE,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titlelocation": "left",
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "legend.frameon": False,
    "legend.fontsize": 10,
    "lines.linewidth": 2,
    "axes.axisbelow": True,
}


def table(key):
    """Read each member at its stored precision and infer mixed labels."""
    for name in ["figure-data.zip", "source-data.zip"]:
        with ZipFile(DATA / name) as z:
            if f"{key}.csv" in z.namelist():
                return pl.read_csv(
                    z.read(f"{key}.csv"), infer_schema_length=None
                )
    raise FileNotFoundError(key)


def save(fig, folder, name):
    """Save the smaller lossless rendering and check that no pixels change."""
    image = BytesIO()
    fig.savefig(image, format="png", dpi=240, facecolor="white")
    plt.close(fig)
    rgb = Image.open(image).convert("RGB")
    packed = {}
    for fmt, params in [
        ("png", {"optimize": True}),
        ("webp", {"lossless": True, "method": 6}),
    ]:
        stream = BytesIO()
        rgb.save(stream, format=fmt, **params)
        np.testing.assert_array_equal(Image.open(stream), rgb)
        packed[fmt] = stream.getvalue()
    ext = min(packed, key=lambda f: len(packed[f]))
    (folder / f"{name}.{ext}").write_bytes(packed[ext])
    print(name, ext, {k: len(v) for k, v in packed.items()})


def line(color, marker, label, ls="-", **kwargs):
    """Make keys distinguishable when printed in monochrome."""
    return Line2D(
        [],
        [],
        color=color,
        marker=marker,
        ls=ls,
        label=label,
        markersize=6,
        **kwargs,
    )


def swarm(x):
    """Offset points only along the unmeasured categorical axis."""
    shift = []
    offsets = [0, *(v for i in range(1, 16) for v in (i, -i))]
    for v in x:
        for level in offsets:
            if all(
                abs(v - x[j]) > 0.032 or a != level for j, a in enumerate(shift)
            ):
                shift.append(level)
                break
    return (np.array(shift) - np.mean(shift)) * 0.105


def panel_scores(folder):
    """The single-channel threshold and the two integrated envelopes."""
    data = table("scores")
    fig, axes = plt.subplots(2, 1, figsize=(7.45, 5.65))
    fig.subplots_adjust(
        left=0.22, right=0.97, bottom=0.105, top=0.92, hspace=0.66
    )
    for ax, key, title, xlabel in zip(
        axes,
        ["score", "area"],
        [
            "A    Aromatic signal at 285.4 eV",
            "B    Area of the fitted graphitic-like peak",
        ],
        ["Signal relative to graphite", "Area relative to the aromatic peak"],
        strict=True,
    ):
        ax.set_title(title, pad=10)
        names = []
        for y, (group, label, col, sym) in enumerate(
            [
                ("BrC", "Brown carbon", RUST, "o"),
                ("mixed", "Mixed", SLATE, "D"),
                ("SC", "Soot", TEAL, "s"),
            ]
        ):
            raw = data.filter(pl.col("group") == group)
            sub = raw.drop_nulls(key).sort(key)
            x = sub[key].to_numpy()
            yy = y + swarm(x)
            if key == "score":
                names.append(f"{label}\n{(x >= 0.35).sum()}/{len(raw)} pass")
            else:
                names.append(f"{label}\n{len(sub)}/{len(raw)} resolved")
            if key == "score":
                ax.hlines(
                    yy, sub["low"], sub["high"], lw=1, color=col, alpha=0.65
                )
            ax.scatter(
                x,
                yy,
                color=col,
                marker=sym,
                s=39,
                edgecolor="white",
                lw=0.65,
                zorder=4,
            )
        if key == "score":
            ax.axvline(0.35, color=INK, ls=(0, (3, 3)), lw=1.3)
            ax.text(
                0.338, 2.25, "0.35 cutoff", ha="right", va="center", fontsize=10
            )
        else:
            ax.text(
                0.405,
                0,
                "13 brown carbon peaks unresolved",
                va="center",
                color=RUST,
                fontsize=10,
            )
        ax.set(
            yticks=[0, 1, 2],
            yticklabels=names,
            ylim=(-0.58, 2.56),
            xlabel=xlabel,
            xlim=(0, 1.14),
        )
        ax.grid(axis="x", color=GRID)
        ax.tick_params(axis="y", length=0, pad=9)
        ax.spines["left"].set_visible(False)
    save(fig, folder, "references")


def field_map(ax):
    """Show original study coordinates without smoothing, with a tag outline."""
    data = table("rays")
    y, x = data.select("y", "x").to_numpy().T
    pic = np.full((max(y) + 1, max(x) + 1), np.nan)
    pic[y, x] = data["jump"]
    cmap = LinearSegmentedColormap.from_list(
        "carbon", ["#F0F4EC", "#74A5A3", "#123E48"]
    )
    img = ax.imshow(pic, cmap=cmap, interpolation="nearest", vmin=0, vmax=0.9)
    pix = set(
        map(tuple, data.filter(pl.col("tag") == 1).select("x", "y").rows())
    )
    edges = []
    for i, j in sorted(pix):
        for a, b in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            if (i + a, j + b) not in pix:
                edges.append(
                    (
                        [i + 0.5 * a - 0.5 * b, i + 0.5 * a + 0.5 * b],
                        [j + 0.5 * b - 0.5 * a, j + 0.5 * b + 0.5 * a],
                    )
                )
    for color, lw in [("white", 2.9), (RUST, 1.55)]:
        for xx, yy in edges:
            ax.plot(xx, yy, color=color, lw=lw, solid_capstyle="projecting")
    ax.set_axis_off()
    ax.set_ylim(26.4, -0.75)
    ax.plot([0.5, 5.5], [25, 25], color=INK, lw=2.5, solid_capstyle="butt")
    ax.text(6.3, 25, "175 nm", fontsize=9, va="center")
    return img


def reconstruction(folder):
    """Compare alternative fitted areas beneath the same spectrum."""
    t = table("stress_curves").filter(~pl.col("uniform"))
    p = table("stress_parameters").filter(
        (~pl.col("uniform")) & (pl.col("peak") == 13)
    )
    fig = plt.figure(figsize=(7.55, 5.45))
    left = fig.add_axes([0.045, 0.265, 0.254, 0.61])
    img = field_map(left)
    fig.text(0.04, 0.925, "A    Carbon jump", fontsize=12, weight="bold")
    color = fig.colorbar(
        img,
        cax=fig.add_axes([0.061, 0.172, 0.22, 0.028]),
        orientation="horizontal",
        ticks=[0, 0.3, 0.6, 0.9],
    )
    color.set_label("Optical depth", fontsize=10)
    color.ax.tick_params(labelsize=9)
    upper = fig.add_axes([0.424, 0.545, 0.541, 0.34])
    lower = fig.add_axes([0.424, 0.137, 0.541, 0.262])
    upper.set_title("B    Spectrum of the 73 marked pixels", pad=10)
    lower.set_title("C    Fitted peak near 307 eV", pad=9)
    upper.axvspan(298, 316, color=GREY)
    for name, col, ls in [("0.2", TEAL, "-"), ("0.8", RUST, "--")]:
        s = t.filter(pl.col("profile") == name)
        if name == "0.2":
            upper.scatter(s["energy"], s["obs"], color=INK, s=11, zorder=4)
        upper.plot(s["energy"], s["model"], c=col, ls=ls, lw=1.65)
        g = p.filter(pl.col("profile") == name).row(0, named=True)
        e = np.linspace(298, 316, 361)
        y = g["height"] * np.exp(
            -4 * np.log(2) * ((e - g["centre"]) / g["width"]) ** 2
        )
        lower.plot(e, y, color=col, ls=ls)
        lower.fill_between(e, y, alpha=0.11, color=col)
    upper.set(
        xlim=(277.5, 320.5),
        xticks=[280, 290, 300, 310, 320],
        ylim=(-0.15, 1.74),
        ylabel="Normalized OD",
    )
    lower.set(
        xlim=(298, 316),
        xticks=[298, 302, 306, 310, 314],
        ylim=(0, 0.185),
        ylabel="Peak height",
        xlabel="Photon energy (eV)",
    )
    for ax in [upper, lower]:
        ax.grid(axis="y", color=GRID)
        ax.tick_params(labelsize=10)
    upper.text(317, 0.26, "Measured", color=INK, ha="right", fontsize=10)
    upper.plot(306, 0.26, "o", c=INK, ms=3.5)
    lower.text(
        298.3, 0.143, "Ratio 0.20", color=TEAL, fontsize=10, weight="bold"
    )
    lower.text(
        315.6, 0.109, "0.80", color=RUST, ha="right", fontsize=10, weight="bold"
    )
    save(fig, folder, "spectrum")


def optical_rows(refine):
    """Orientational means at the same grid spacing in all three cases."""
    tab = table("dda").filter(
        (pl.col("shape") == "carbon")
        & (pl.col("refine") == refine)
        & (pl.col("layout") == "middle")
        & (pl.col("directions") == 14)
        & (pl.col("pol") == "rrc")
    )
    for allocation, host, label, marker, col, ls in [
        ("none", "reference", "Local host alone", "s", SLATE, ":"),
        ("matched", "reference", "Local host + soot", "o", TEAL, "-"),
        ("none", "C3_16", "Darker host alone", "^", RUST, "--"),
    ]:
        subset = tab.filter(
            (pl.col("allocation") == allocation) & (pl.col("host") == host)
        ).sort("wave")
        yield subset, label, marker, col, ls


def optical(folder, refine=4):
    """Absolute optical cross sections for the same shape and volume."""
    fig, axes = plt.subplots(1, 2, figsize=(7.65, 3.95))
    fig.subplots_adjust(
        left=0.105, right=0.978, bottom=0.17, top=0.765, wspace=0.29
    )
    handles = []
    for t, label, sym, color, ls in optical_rows(refine):
        np.testing.assert_array_equal(t["wave"], [450, 550, 660, 870])
        handles.append(line(color, sym, label, ls))
        for ax, key in zip(axes, ["abs_um2", "sca_um2"], strict=True):
            ax.plot(
                t["wave"],
                t[key],
                color=color,
                marker=sym,
                ls=ls,
                ms=7,
                markeredgecolor="white",
                markeredgewidth=0.7,
            )
    for ax, title, high in zip(
        axes, ["A    Absorption", "B    Scattering"], [0.107, 0.25], strict=True
    ):
        ax.set_title(title, pad=10)
        ax.set(
            xlim=(423, 899),
            xticks=[450, 550, 660, 870],
            ylim=(0, high),
            xlabel="Wavelength (nm)",
        )
        ax.grid(axis="y", color=GRID)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("Modeled cross section (µm²)")
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        columnspacing=1.25,
        handletextpad=0.6,
    )
    save(fig, folder, "cross-sections")


def gallery(folder):
    """Compare material volume with power in the modeled core."""
    from matplotlib.patches import Circle

    t = table("phase_power").filter(
        diameter=200, wave=870, f=0.1, mode="core", optics="central"
    )
    v, q = t.select("f", "share").row(0)
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
        ax.text(0.5, 0.911, "200 nm model", ha="center", size=11, weight="bold")
        for r, fc, ec in [
            (0.199, GOLD, RUST),
            (0.199 * np.cbrt(v), TEAL, TEAL),
        ]:
            ax.add_patch(Circle((0.44, 0.64), r, fc=fc, ec=ec, lw=1.1))
        for x, y, name, c in [
            (0.465, 0.64, "Soot core", TEAL),
            (0.54, 0.762, "Coating", RUST),
        ]:
            ax.plot([x, 0.645], [y, y], color=c, lw=1.2)
            ax.text(
                0.666, y, name, color=c, va="center", fontsize=9, weight="bold"
            )
        for y, pct, name in [
            (0.298, v, "Volume"),
            (0.118, q, "Absorption at 870 nm"),
        ]:
            ax.text(0.085, y + 0.065, name, fontsize=9.2, va="bottom")
            ax.text(
                0.915,
                y + 0.065,
                f"{pct:.0%}",
                ha="right",
                fontsize=9.7,
                va="bottom",
                color=TEAL,
                weight="bold",
            )
            for left, w, c in [(0.0, pct, TEAL), (pct, 1 - pct, GOLD)]:
                ax.add_patch(
                    Rectangle((0.085 + left * 0.83, y), w * 0.83, 0.05, fc=c)
                )
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            folder / "toc.svg",
            title="How much light does the core absorb?",
            description=(
                "In a modeled 200 nm particle the central soot sphere "
                "occupies 10 percent of volume and absorbs 65 percent "
                "of the light absorbed at 870 nm."
            ),
        )
        plt.close(fig)


def transfer(folder):
    """Rim enrichment at fixed cutoff and matched prevalence."""
    raw = table("tail").filter(pl.col("screen") == "simple")
    fixed = raw.filter(pl.col("rate") == 0).sort("field")
    matched = raw.filter(pl.col("rate").is_between(0.21, 0.22)).sort("field")
    fig, ax = plt.subplots(figsize=(7.45, 3.65))
    fig.subplots_adjust(left=0.117, right=0.971, top=0.797, bottom=0.19)
    x = np.arange(len(fixed))
    ax.axvspan(2.5, 5.6, color=GREY)
    ax.axhline(1, color=SLATE, lw=1, ls="--")
    ax.axhline(2, color=SLATE, lw=1, ls=":")
    ax.vlines(
        x, fixed["enrichment"], matched["enrichment"], color=SLATE, lw=1.4
    )
    ax.plot(x, fixed["enrichment"], "o", ms=9, color=TEAL, label="Fixed cutoff")
    ax.plot(
        x,
        matched["enrichment"],
        "D",
        ms=7,
        mfc="white",
        mew=1.8,
        color=RUST,
        label="Matched hit rate",
    )
    ax.set(
        xticks=x,
        xticklabels=[str(n)[-3:] for n in fixed["field"]],
        xlim=(-0.58, 5.58),
        ylim=(0.7, 3.97),
        yticks=[1, 1.5, 2, 2.5, 3, 3.5],
        ylabel="Rim / interior hit rate",
        xlabel="Carbon scan number",
    )
    for i, title in enumerate(["August 2018 scans", "March 2019 scans"]):
        ax.text(1 + 3 * i, 3.62, title, weight="bold", ha="center")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    save(fig, folder, "sessions")


def heating(folder):
    """Two different thermal series with separate units and sources."""
    q = table("scores").filter(pl.col("panel") >= 50)
    high = q.filter(pl.col("temp_c") == 389)
    low = q.filter(pl.col("temp_c") == 25)
    fig, axes = plt.subplots(1, 2, figsize=(7.55, 4.1))
    fig.subplots_adjust(
        left=0.084, right=0.965, top=0.765, bottom=0.19, wspace=0.39
    )
    ax = axes[0]
    ax.set_title("A    Condensates by X-ray", pad=12)
    y = np.arange(4)
    ax.axvline(0.35, lw=1.3, ls=":", color=SLATE)
    ax.hlines(y, low["score"], high["score"], color=SLATE, lw=1.2)
    for t, c, s, title in [
        (low, TEAL, "o", "25 °C"),
        (high, RUST, "s", "389 °C"),
    ]:
        ax.hlines(y, t["low"], t["high"], color=c, lw=4, alpha=0.4)
        ax.plot(t["score"], y, s, color=c, ms=7, label=title)
    ax.set(
        yticks=y,
        yticklabels=low["material"].to_list(),
        ylim=(3.45, -0.48),
        xlim=(0, 0.72),
        xlabel="Aromatic signal / graphite",
    )
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.145),
        columnspacing=0.7,
        handletextpad=0.25,
    )
    ax = axes[1]
    ax.set_title("B    Nanochar by laser", pad=12)
    data = table("interference")
    for power, c, s, ls in [(2250, TEAL, "o", "-"), (3200, RUST, "s", "--")]:
        sub = data.filter(
            (pl.col("power_ma") == power)
            & (pl.col("temp_c").is_in([350, 400, 450, 500, 550]))
        )
        ax.plot(
            sub["temp_c"],
            sub["threshold"],
            color=c,
            ls=ls,
            marker=s,
            ms=7,
            label=f"{power} mA",
        )
    ax.axhline(0.9, color=INK, ls=":", lw=1.4)
    ax.text(345, 0.84, "90% target", fontsize=10, va="top")
    ax.set(
        ylim=(0, 1.01),
        xlim=(337, 564),
        xticks=[350, 400, 450, 500, 550],
        xlabel="Furnace temperature (°C)",
        ylabel="Flagged histogram weight",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.51, 1.145),
        columnspacing=0.75,
        handletextpad=0.42,
    )
    save(fig, folder, "heating")


def thresholds(folder):
    """Logical overlap tests for diameter and real-index sensitivity."""
    fig, axes = plt.subplots(1, 2, figsize=(7.72, 4.2))
    fig.subplots_adjust(
        left=0.099, right=0.973, top=0.816, bottom=0.29, wspace=0.26
    )
    for ax, title in zip(
        axes,
        ["A    Diameter uncertainty", "B    Real index of darker host"],
        strict=True,
    ):
        ax.axhspan(9 / 11, 11 / 9, color=GREY)
        ax.axhline(9 / 11, color=SLATE, ls=":", lw=1.5)
        ax.set_title(title, pad=11)
        ax.set(ylim=(0.5, 1.26), yticks=[0.6, 0.8, 1, 1.2])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax = axes[0]
    fixed = table("population").filter(
        pl.col("varied")
        & pl.col("paired")
        & (pl.col("error") == 0.1)
        & (pl.col("test") == "max550")
    )
    drift = table("frontier").filter(
        (pl.col("layout") == "all")
        & (pl.col("test") == "max550")
        & pl.col("volume").is_null()
        & (pl.col("extent") <= 8)
    )
    ax.plot(drift["extent"], drift["ratio"], "s--", color=RUST, ms=5)
    ax.plot(fixed["extent"], fixed["ratio"], "o-", color=TEAL, ms=6)
    ax.text(0.35, 1.115, "Independent sizes", color=RUST, fontsize=10)
    ax.text(2.6, 0.661, "Matched sizes", color=TEAL, fontsize=10)
    ax.set(
        xlim=(-0.5, 8.45),
        xticks=[0, 2, 4, 6, 8],
        ylabel="Maximum scattering ratio",
        xlabel="Allowed diameter error (±%)",
    )
    ax = axes[1]
    ref = table("index_scan").filter(
        (pl.col("test") == "max550") & (pl.col("centre") <= 1.46)
    )
    ax.plot(ref["centre"], ref["ratio"], "o-", color=TEAL, ms=4)
    ax.plot(
        [1.31],
        [ref.filter(pl.col("centre") == 1.31)["ratio"].item()],
        "o",
        ms=10,
        mfc="white",
        mew=2,
        color=TEAL,
    )
    ax.text(1.286, 1.095, "Matched sizes", color=TEAL, fontsize=10)
    ax.text(1.369, 0.565, "Reported 1.31", ha="center", fontsize=9.5)
    ax.set(
        xlim=(1.274, 1.468),
        xticks=[1.28, 1.34, 1.40, 1.46],
        xlabel="Center of ±0.03 range",
    )
    fig.text(
        0.5,
        0.063,
        "Above the dotted line, a 550 nm scattering test can lose separation.",
        ha="center",
        fontsize=10.2,
    )
    save(fig, folder, "limits")


def omission(folder):
    """Refit every reference after removing a single post-edge feature."""
    tab = table("omissions").filter(pl.col("panel") <= 37)
    fig, ax = plt.subplots(figsize=(7.55, 4.36))
    fig.subplots_adjust(left=0.107, right=0.975, bottom=0.17, top=0.863)
    ax.axvspan(0.5, 9.5, color="#EDF4F2")
    ax.axvspan(12.5, 36.5, color="#FBF2E3")
    ax.axhline(1, color=SLATE, ls=":", lw=1.45)
    for name, drop, c, s, shift in [
        ("Omit 301 eV", 12, TEAL, "s", -0.11),
        ("Omit 307 eV", 13, RUST, "o", 0.11),
    ]:
        differences = []
        for wide in [False, True]:
            sub = tab.filter(pl.col("wide") == wide)
            full = sub.filter(pl.col("drop") == 0).sort("panel")
            test = sub.filter(pl.col("drop") == drop).sort("panel")
            differences.append((test["post_px"] - full["post_px"]).to_numpy())
        x = full["panel"].to_numpy() + shift
        ax.vlines(x, *differences, color=c, lw=1)
        ax.scatter(
            x,
            differences[0],
            s=26,
            marker=s,
            facecolor=c,
            edgecolor="white",
            lw=0.45,
            label=name,
            zorder=4,
        )
        ax.scatter(x, differences[1], s=12, marker="_", color=c, lw=1)
    ax.set_xlim(0.5, 37.5)
    ax.set_yscale("symlog", linthresh=1, linscale=0.55)
    ax.set(
        ylim=(-0.15, 16),
        xlabel="Supplement figure number",
        ylabel="Added RMS error (plot pixels)",
        xticks=[1, 3, 6, 9, 12, 16, 20, 24, 28, 32, 37],
        yticks=[0, 1, 2, 5, 10],
        yticklabels=[0, 1, 2, 5, 10],
    )
    ax.text(5, 11.5, "Soot group", ha="center", color=INK, fontsize=10)
    ax.text(24.5, 11.5, "Brown carbon", ha="center", color=INK, fontsize=10)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    save(fig, folder, "omission")


def sections(folder):
    """Plot vertical sections and orientation-averaged optical data."""
    t = table("section")
    data = table("dda").filter(
        (pl.col("shape") == "carbon")
        & (pl.col("refine") == 4)
        & (pl.col("allocation") == "matched")
        & (pl.col("directions") == 14)
        & (pl.col("wave") == 870)
        & (pl.col("host") == "reference")
    )
    fig = plt.figure(figsize=(7.65, 4.68))
    fig.text(
        0.075,
        0.925,
        "A    Slice through the particle",
        weight="bold",
        fontsize=12,
    )
    fig.text(
        0.58, 0.925, "B    Absorption at 870 nm", weight="bold", fontsize=12
    )
    ax = fig.add_axes([0.582, 0.148, 0.379, 0.733])
    for i, (layout, name) in enumerate(
        [("middle", "Middle"), ("top", "One face"), ("balanced", "Both faces")]
    ):
        plane = fig.add_axes([0.073, 0.637 - i * 0.267, 0.377, 0.237])
        r = t.filter(pl.col("layout") == layout)
        for k in r.iter_rows(named=True):
            plane.add_patch(
                Rectangle(
                    (k["y"], k["first"]),
                    1.01,
                    k["last"] - k["first"] + 1,
                    facecolor=PALE,
                    edgecolor="none",
                )
            )
            if k["soot"]:
                for z in str(k["soot"]).split():
                    plane.add_patch(
                        Rectangle(
                            (k["y"], int(z)), 1.01, 1.02, fc=TEAL, ec="none"
                        )
                    )
        plane.set(
            xlim=(0, 96),
            ylim=(t["first"].min() - 1, t["last"].max() + 1),
            aspect="equal",
        )
        plane.set_axis_off()
        if i == 2:
            plane.plot([81, 91], [3, 3], lw=2, color=INK)
            plane.text(86, 5, "87.5 nm", fontsize=8.5, ha="center")
        v = data.filter(pl.col("layout") == layout)["abs_um2"].item()
        ax.barh(i, v, height=0.35, color=TEAL)
        ax.text(0, i - 0.24, name, va="bottom", fontsize=10, weight="bold")
        ax.text(
            v - 0.001,
            i,
            f"{v:.4f}",
            ha="right",
            va="center",
            color="white",
            fontsize=10,
        )
    ax.set(
        yticks=[],
        xticks=[0, 0.02, 0.04],
        xlim=(0, 0.044),
        ylim=(2.38, -0.52),
        xlabel="Cross section (µm²)",
    )
    ax.grid(axis="x", color=GRID)
    ax.spines["left"].set_visible(False)
    save(fig, folder, "layers")


def path_calibration(folder):
    """Compare an independent retrieval with the optical path stress test."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.05, 4.12))
    fig.subplots_adjust(
        left=0.099, right=0.968, wspace=0.34, top=0.855, bottom=0.173
    )
    t = table("path_series")
    pred = table("path_predictions")
    for key, name, color, symbol, ls in [
        ("n", "Real index", TEAL, "o", "-"),
        ("k", "Loss index", RUST, "s", "--"),
    ]:
        ax.plot(
            pred["path_nm"],
            pred[key + "_model"] / t[key][0],
            color=color,
            ls=ls,
        )
        ax.plot(
            t["path_nm"],
            t[key] / t[key][0],
            color=color,
            marker=symbol,
            ls="none",
            ms=6,
            mfc="white",
            mew=1.5,
            label=name,
        )
    ax.set(
        ylim=(0.45, 1.045),
        xticks=[130, 145, 160, 175, 190],
        xlabel="Assumed path (nm)",
        ylabel="Fraction of starting value",
    )
    ax.set_title("A   One tar ball", pad=11)
    ax.legend(loc="lower left", fontsize=9.2, handletextpad=0.25)
    data = table("path_scan").filter(pl.col("test") == "max550")
    bx.axhspan(9 / 11, 11 / 9, color=GREY)
    bx.axhline(9 / 11, color=SLATE, ls=":", lw=1.5)
    for scenario, name, col, sym, ls in [
        ("fire", "Darker host", RUST, "^", "--"),
        ("host", "Local host", SLATE, "s", ":"),
        ("joint", "Both", TEAL, "o", "-"),
    ]:
        v = data.filter(pl.col("scenario") == scenario)
        bx.plot(
            v["path"],
            v["ratio"],
            marker=sym,
            color=col,
            ls=ls,
            label=name,
            ms=4,
        )
    bx.set(
        xlabel="Path / projected diameter",
        ylabel="Maximum scattering ratio",
        xlim=(0.733, 1.267),
        ylim=(0.19, 1.57),
        xticks=[0.75, 0.875, 1.0, 1.125, 1.25],
        xticklabels=["0.75", "0.875", "1", "1.125", "1.25"],
    )
    bx.set_title("B   Population at 550 nm", pad=11)
    bx.legend(
        fontsize=8.8,
        loc="upper right",
        handlelength=1.7,
        ncol=2,
        columnspacing=0.7,
        handletextpad=0.5,
    )
    for target in [ax, bx]:
        target.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        target.grid(axis="y", color=GRID)
        target.tick_params(labelsize=9.5)
    save(fig, folder, "path-length")


def main():
    """Render the article, optionally the gallery image alone."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=IMAGES)
    parser.add_argument("--toc-only", action="store_true")
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    gallery(folder)
    if not args.toc_only:
        with plt.rc_context(FONT):
            from paper_plots import draw

            draw(folder)
            panel_scores(folder)
            reconstruction(folder)
            optical(folder)
            thresholds(folder)
            transfer(folder)
            heating(folder)
            omission(folder)
            sections(folder)
            path_calibration(folder)


if __name__ == "__main__":
    main()
