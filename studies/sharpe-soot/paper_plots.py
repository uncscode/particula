"""Original figures from stored coordinates and optical predictions only."""

import numpy as np
from figures import (
    GOLD,
    GREY,
    GRID,
    INK,
    PALE,
    PAPER,
    RUST,
    SLATE,
    TEAL,
    save,
    table,
)
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

MODELS = [
    ("base", "Reference", TEAL, "-"),
    ("fit", "Lower core loss", SLATE, ":"),
    ("third", "Lower core index", RUST, "--"),
]


def evidence(folder):
    """Compare thresholds across spectra and call rates across map regions."""
    fig = plt.figure(figsize=(9.2, 4.25))
    ax = fig.add_axes([0.09, 0.18, 0.391, 0.68])
    bx = fig.add_axes([0.61, 0.18, 0.36, 0.68])
    spectra = table("fig3")
    high = spectra["ratio"].to_numpy() > 0.3
    si = spectra["si"].to_numpy()
    ax.axhline(0.1, color=INK, ls="--", lw=1.2)
    for position, mask, color in [(0, ~high, RUST), (1, high, TEAL)]:
        v = np.sort(si[mask])
        # Spread points horizontally in rank order so ties remain visible.
        x = position + np.linspace(-0.32, 0.32, len(v))
        ax.scatter(x, v, color=color, s=41, edgecolor="white", lw=0.6, zorder=3)
        ax.text(
            position,
            0.502,
            f"{sum(v > 0.1)} of {len(v)} above",
            ha="center",
            weight="bold",
            color=color,
            fontsize=10,
        )
    ax.annotate(
        "Flaming wood",
        (0.32, si[~high].max()),
        (-0.37, 0.28),
        arrowprops=dict(arrowstyle="-", color=SLATE),
        fontsize=10,
    )
    ax.set(
        xlim=(-0.49, 1.49),
        ylim=(-0.14, 0.55),
        xticks=[0, 1],
        xticklabels=["R ≤ 0.3", "R > 0.3"],
        xlabel="Fitted area ratio",
        ylabel="Published Soot Index",
        yticks=[-0.1, 0, 0.1, 0.2, 0.3, 0.4],
    )
    ax.set_title("A   Reference spectra", pad=14)
    sites = table("sites")
    proxy = sites["panel"].to_numpy() == "4a"
    distance = np.hypot(
        sites["row"].to_numpy() - 44, sites["column"].to_numpy() - 34
    )
    soot = sites["soot"].to_numpy()
    rows = [
        ("Proxy", proxy),
        ("Flaming", ~proxy),
        ("Disk", ~proxy & (distance <= 4)),
        ("Ring", ~proxy & (distance > 5) & (distance <= 9)),
    ]
    for i, (name, mask) in enumerate(rows):
        n = mask.sum()
        count = soot[mask].sum()
        y = [3.5, 2.5, 1, 0][i]
        bx.barh(y, 1, height=0.42, color=GOLD)
        bx.barh(y, count / n, height=0.42, color=TEAL)
        bx.text(-0.045, y, name, ha="right", va="center", fontsize=10.5)
        bx.text(
            0, y + 0.31, f"{count:,} of {n:,} soot", va="bottom", fontsize=10
        )
    bx.axhline(1.76, c=GRID, lw=1)
    bx.set(
        xlim=(0, 1),
        ylim=(-0.5, 4.45),
        yticks=[],
        xticks=[0, 0.25, 0.5, 0.75, 1],
        xlabel="Soot share of flagged sites",
    )
    bx.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bx.spines["left"].set_visible(False)
    bx.set_title("B   Printed maps", pad=14)
    save(fig, folder, "agreement")


def peak(folder):
    """Overlay the two witnesses with identical short measurements."""
    fig, ax = plt.subplots(figsize=(8.65, 3.85))
    fig.subplots_adjust(left=0.1, right=0.975, top=0.86, bottom=0.2)
    t = table("peak_curves").filter(equal=True)
    for label, color, ls in [("high", TEAL, "-"), ("low", RUST, "--")]:
        p = t.filter(label=label)
        x, y = p.select("energy", "signal").to_numpy().T
        a, c, g, j = np.interp([285.4, 288.5, 307, 320], x, y)
        si = (g - c) / (g + c) * a * g / j / y.max()
        ax.plot(
            x,
            y,
            c=color,
            ls=ls,
            label=f"Scan-normalized index {si:.3f}",
            lw=2.4,
        )
    ax.scatter(
        [285.4, 288.5, 307, 320],
        [a, c, g, j],
        color=INK,
        zorder=4,
        s=46,
        edgecolor="white",
        lw=0.9,
        label="Shared readings",
    )
    ax.axvline(297, color=SLATE, lw=0.9, ls=":")
    ax.text(
        296.6,
        2.143,
        "Extra band",
        color=SLATE,
        ha="right",
        va="top",
        fontsize=10,
    )
    ax.set(
        xlim=(282.4, 320.8),
        ylim=(-0.02, 2.29),
        xlabel="X-ray energy (eV)",
        ylabel="Optical depth / carbon jump",
        xticks=[285.4, 288.5, 292, 297, 301, 307, 313, 320],
    )
    ax.legend(fontsize=9.3, loc="lower right")
    ax.grid(axis="y", color=GREY)
    ax.set_title(
        "Equal flame-reference weight and identical four-band measurements",
        pad=12,
    )
    save(fig, folder, "same-readings")


def crossings(folder):
    """Compare power and classification thresholds on a shared volume axis."""
    t = table("crossover")
    roots = table("detection").filter(
        diameter=200, q=2.0, beam=35.0, offset=0.0, nodes=64
    )
    hot = table("majority").filter(
        diameter=200, mode="core", host="Richland", soot="central"
    )
    x = t["fraction"].to_numpy()
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.5, 5.7), sharex=True)
    fig.subplots_adjust(
        left=0.105, right=0.954, bottom=0.13, top=0.915, hspace=0.46
    )
    a.set_title("A   The index depends on the normalization", pad=9)
    b.set_title(
        "B   The core can absorb most of the light before the index passes",
        pad=9,
    )
    for key, label, color, ls in [
        ("peak", "Full peak", TEAL, "-"),
        ("four", "Four-band peak", RUST, "--"),
        ("jump", "Jump", SLATE, ":"),
    ]:
        a.plot(x, t[key + "2"], color=color, ls=ls, label=label, lw=2.5)
        a.scatter(
            roots.filter(scale=key)["fraction"][0],
            0.1,
            s=55,
            color=color,
            zorder=4,
            edgecolors="white",
        )
    for w, col, style in [(450, TEAL, "-"), (870, RUST, "--")]:
        b.plot(
            x,
            t["central" + str(w)],
            color=col,
            ls=style,
            label=f"{w} nm",
            lw=2.5,
        )
        b.scatter(
            hot.filter(wave=w)["fraction"][0],
            0.5,
            s=55,
            c=col,
            edgecolors="white",
            zorder=4,
        )
    for ax, u in [(a, 0.10), (b, 0.5)]:
        ax.axhline(u, color=INK, lw=1, zorder=1)
        ax.axvline(0.10, color=SLATE, lw=1, ls="--", zorder=1)
        ax.axvspan(
            hot.filter(wave=450)["fraction"][0],
            roots.filter(scale="peak")["fraction"][0],
            fc=PAPER,
            zorder=-2,
        )
        ax.set_xlim(0, 0.35)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.legend(loc="lower right", ncol=3, fontsize=9.7)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.set(
        ylim=(0, 0.23), ylabel="Center index", yticks=[0, 0.05, 0.1, 0.15, 0.2]
    )
    b.set(
        ylim=(0, 1),
        ylabel="Core share",
        xlabel="Soot core volume / particle volume",
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    save(fig, folder, "crossings")


def alternatives(folder):
    """Use separate axes for intact totals, deposition and bare scattering."""
    t = table("witnesses")
    fig, axes = plt.subplots(2, 2, figsize=(9.25, 5.8))
    fig.subplots_adjust(
        left=0.099,
        right=0.974,
        bottom=0.193,
        top=0.929,
        hspace=0.51,
        wspace=0.35,
    )
    for ax, (key, title, label, mult) in zip(
        axes.flat,
        [
            ("total_abs", "A   Coated absorption", "Cross section (nm²)", 1e6),
            ("total_sca", "B   Coated scattering", "Cross section (nm²)", 1e6),
            ("share", "C   Power absorbed in the core", "Core share", 1),
            ("bare_sca", "D   Bare scattering", "Cross section (nm²)", 1e6),
        ],
        strict=True,
    ):
        for mode, name, col, ls in MODELS:
            v = t.filter(model=mode)
            ax.plot(
                v["wave"], v[key] * mult, label=name, color=col, ls=ls, lw=2.3
            )
        ax.set(xticks=[450, 550, 660, 750, 870], xlim=(440, 881), ylabel=label)
        ax.set_title(title, pad=9)
        ax.grid(axis="y", color=GRID)
        ax.tick_params(labelsize=9.5)
        if key == "share":
            ax.axhline(0.5, color=INK, lw=1)
            ax.set_ylim(0.35, 0.70)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.set_ylim(bottom=0)
        if ax in axes[1]:
            ax.set_xlabel("Wavelength (nm)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.005),
    )
    save(fig, folder, "where-power-goes")


def seed_data(folder):
    """Distinguish the pooled absorption points from independent boxes."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.15, 4.5))
    fig.subplots_adjust(
        left=0.11, right=0.96, top=0.864, bottom=0.305, wspace=0.39
    )
    t = table("seed_ratios").filter(low=75)
    u = table("seed_bins").filter(center=0.54)
    for j, (mode, label, c, _) in enumerate(MODELS):
        dx = (j - 1) * 0.19
        for k, key in enumerate(["2b", "2c", "5d"]):
            r = t.filter(model=mode, figure=key).row(0, named=True)
            ax.plot([k + dx, k + dx], [r["q25"], r["q75"]], lw=2, c=c)
            ax.plot(
                k + dx,
                r["median"],
                marker=["o", "D", "^"][j],
                ms=6,
                label=label if k == 0 else None,
                c=c,
                ls="none",
            )
        r = u.filter(model=mode).row(0, named=True)
        bx.plot([3.025 + j * 0.37] * 2, [r["minimum"], r["maximum"]], c=c, lw=2)
        bx.plot(
            [3.025 + j * 0.37],
            [r["predicted"]],
            marker=["o", "D", "^"][j],
            ms=6,
            c=c,
        )
    for k, (key, color) in enumerate(
        [("4a", "grey"), ("4a", "black"), ("6a", "black")]
    ):
        r = u.filter(figure=key, color=color, model="base").row(0, named=True)
        bx.add_patch(
            plt.Rectangle(
                (k - 0.22, r["lower"]),
                0.44,
                r["upper"] - r["lower"],
                fc=PALE,
                ec=TEAL,
            )
        )
        bx.plot([k - 0.22, k + 0.22], [r["median"]] * 2, c=INK, lw=2)
    ax.axhline(1, c=SLATE, ls="--", lw=1)
    ax.set(
        ylabel="Model / measured absorption",
        xticks=[0, 1, 2],
        xticklabels=["Methane\n532 nm", "Methane\n630 nm", "Ethylene\n532 nm"],
        xlim=(-0.55, 2.55),
        ylim=(0.4, 1.36),
    )
    bx.set(
        ylabel="Single-scattering albedo",
        ylim=(0, 0.255),
        xlim=(-0.52, 4.16),
        xticks=[0, 1, 2, 3.395],
        xticklabels=[
            "CH₄\nFresh",
            "CH₄\nStripped",
            "C₂H₄\nStripped",
            "Bare\nspheres",
        ],
    )
    ax.set_title("A   Bare particles, 75–110 nm", pad=12)
    bx.set_title("B   Albedo near 91 nm, 532 nm", pad=12)
    for a in [ax, bx]:
        a.grid(axis="y", color=GRID)
        a.tick_params(labelsize=9.3)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.018),
    )
    save(fig, folder, "bare-flames")


def offset(folder):
    """Separate conditioning on detection from a shifted image centroid."""
    t = table("selection").filter(diameter=320, scale="peak", bins=48)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.95, 3.95))
    fig.subplots_adjust(
        left=0.092, right=0.967, bottom=0.214, top=0.847, wspace=0.34
    )
    for q, c, ls in [(2.0, TEAL, "-"), (2.5, RUST, "--")]:
        v = t.filter(q=q)
        a.plot(v["offset"], v["any"], lw=2.5, c=c, ls=ls, label=f"q = {q:g}")
        b.plot(
            v["offset"],
            v["weighted"] / 160,
            lw=2.5,
            c=c,
            ls=ls,
            label=f"q = {q:g}",
        )
    b.plot([0, 0.47], [0, 0.47], c=SLATE, lw=1.4, ls=":", label="True position")
    for ax in (a, b):
        ax.set(
            xlabel="Projected offset / outer radius",
            xlim=(0, 0.48),
            xticks=np.arange(0, 0.5, 0.1),
        )
        ax.grid(axis="y", color=GRID)
        ax.tick_params(labelsize=9.8)
    a.set(ylabel="At least one positive site", ylim=(-0.032, 1.04))
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.set(ylim=(0, 0.74), ylabel="Mapped centroid / outer radius")
    a.set_title("A   Detection", pad=10)
    b.set_title("B   Apparent position if detected", pad=10)
    a.legend(loc="center left")
    b.legend(loc="upper left")
    save(fig, folder, "offset")


def calibration(folder):
    """Put the calibration tie next to the 29-site counting test."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.45, 6.6))
    fig.subplots_adjust(
        left=0.18, right=0.957, bottom=0.1, top=0.925, hspace=0.59
    )
    a.set_title(
        "A   Tied classifications give different detection limits", pad=10
    )
    a.axvline(0.1, ls=":", color=INK, lw=1.5)
    for i, scale in enumerate(["jump", "four", "peak"]):
        for key in ["recalibrate", "tied"]:
            values = table(key).filter(target="area", scale=scale)
            for item in values.iter_rows(named=True):
                a.plot(
                    [item["first"], item["last"]],
                    [i, i],
                    color=TEAL,
                    lw=5,
                    solid_capstyle="round",
                )
                a.scatter(
                    item["cross"],
                    i,
                    marker="o",
                    color=TEAL,
                    edgecolor="white",
                    s=62,
                    zorder=4,
                )
        cross = table("detection").filter(
            diameter=200, q=2.0, beam=35.0, offset=0.0, nodes=64, scale=scale
        )["fraction"][0]
        a.scatter(cross, i + 0.25, color=RUST, marker="D", s=35)
    a.plot(
        [],
        [],
        color=TEAL,
        lw=4,
        marker="o",
        label="Equal error, cut at midpoint",
    )
    a.scatter([], [], color=RUST, marker="D", s=35, label="Fixed cutoff of 0.1")
    a.legend(loc="upper right")
    a.set(
        yticks=range(3),
        yticklabels=["Edge jump", "Four bands", "Full peak"],
        ylim=(-0.4, 2.73),
        xlim=(0, 0.75),
        xlabel="Core volume fraction at the first positive central site",
    )
    b.set_title(
        "B   Searching more sites also finds more false positives", pad=10
    )
    for i, (v, color, name) in enumerate(
        [
            (0.0, SLATE, "Host only"),
            (0.1, RUST, "10% core"),
            (0.25, TEAL, "25% core"),
        ]
    ):
        t = table("site_noise").filter(
            f=v, rule="fixed", scale="measured", count=4096
        )
        vec = t.select("any", "three", "central").to_numpy()[0]
        x = np.arange(3) + (i - 1) * 0.235
        b.bar(x, vec, width=0.215, color=color, label=name)
        for j, p in zip(x, vec, strict=True):
            b.text(
                j,
                p + 0.025,
                ("0" if p == 0 else f"{100 * p:.1f}%"),
                ha="center",
                fontsize=9.2,
            )
    b.set(
        xticks=range(3),
        xticklabels=[
            "At least one of 29",
            "At least three of 29",
            "Center only",
        ],
        ylim=(0, 1.34),
        yticks=[0, 0.25, 0.5, 0.75, 1],
        ylabel="Trials positive",
    )
    b.legend(loc="upper center", ncol=3)
    for ax, axis in [(a, "x"), (b, "y")]:
        ax.grid(axis=axis, color=GRID)
        getattr(ax, axis + "axis").set_major_formatter(
            PercentFormatter(1, decimals=0)
        )
    save(fig, folder, "calibration")


def shared(folder):
    """Show why changes in the bare to coated ratio motivate a paired test."""
    t = table("shared")
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.55, 6.65))
    fig.subplots_adjust(
        left=0.125, right=0.96, bottom=0.12, top=0.93, hspace=0.6
    )
    a.set_title("A   Opposite errors can fit inside the same tolerance", pad=9)
    a.axhspan(1 / 1.10526316 - 1, 1.10526316 - 1, color=GREY)
    a.axhline(0, color=INK, lw=0.8)
    for key, title, c, ls in [
        ("bare", "Bare", SLATE, ":"),
        ("coated", "Coated", TEAL, "-"),
        ("control", "Organic only", RUST, "--"),
    ]:
        a.plot(
            t["wave"], t[key + "_a"] - 1, color=c, label=title, ls=ls, lw=2.3
        )
    a.set(
        xlim=(450, 870),
        ylim=(-0.115, 0.173),
        yticks=[-0.1, -0.05, 0, 0.05, 0.1],
        xlabel="Wavelength (nm)",
        ylabel="Absorption difference",
    )
    a.legend(loc="upper center", ncol=3)
    b.set_title(
        "B   A paired absorption test has more leverage at 870 nm", pad=9
    )
    b.axvspan(0, 0.03, color=PAPER)
    b.axvline(0.03, color=SLATE, ls=":", lw=1.3)
    for y, gain in [(0, 0.1), (1, 0.05), (2, None)]:
        for w, off, c, m in [(450, 0.11, TEAL, "o"), (870, -0.11, RUST, "s")]:
            tab = table("enhancement").filter(wave=w, cap=0.4999, valid=True)
            vals = (
                tab.filter(tab["gain"].is_null())
                if gain is None
                else tab.filter(gain=gain)
            )
            val = vals["factor"].min()
            b.plot([0, val], [y + off] * 2, color=c, lw=1.5)
            b.scatter(
                val,
                y + off,
                marker=m,
                s=45,
                color=c,
                label=f"{w} nm" if y == 2 else None,
            )
            b.text(
                val + 0.004, y + off, f"{val:.1%}", va="center", fontsize=9.5
            )
    b.set(
        yticks=[0, 1, 2],
        yticklabels=["±10%", "±5%", "Ratio only"],
        xlim=(-0.004, 0.195),
        xticks=[0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18],
        ylim=(-0.45, 2.5),
        xlabel="Smallest factor difference found in coated / bare absorption",
        ylabel="Number error",
    )
    b.legend(loc="upper right", ncol=2)
    for ax, axis in [(a, "y"), (b, "x")]:
        ax.grid(axis=axis, color=GRID)
        getattr(ax, axis + "axis").set_major_formatter(
            PercentFormatter(1, decimals=0)
        )
    save(fig, folder, "paired")


def draw(folder):
    """Draw the main paper and its extensions from the shipped tables."""
    for render in [
        evidence,
        peak,
        crossings,
        alternatives,
        seed_data,
        offset,
        calibration,
        shared,
    ]:
        render(folder)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from figures import FONT

    with plt.rc_context(FONT):
        draw(Path(sys.argv[1]))
