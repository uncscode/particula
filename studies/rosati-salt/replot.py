"""Redraw the Rosati panels and graphical abstract without a simulation."""

import sys
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import numpy as np
import polars as pl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/rosati-salt"
OUT = ROOT / "docs/images/rosati-salt"


def read(name):
    """Load the digitized observations or the saved model rows in file order."""
    archive = "digitizations" if name == "observations" else "figure-data"
    folder = (
        "chlorine" if name in {"curves", "kinetic_traces"} else "mechanisms"
    )
    with ZipFile(DATA / f"{archive}.zip") as tables:
        with tables.open(f"{folder}/{name}.csv") as stream:
            return pl.read_csv(stream).to_numpy(structured=True)


def save(fig, name, dpi=145):
    """Use the original pixel grid and compress it losslessly."""
    fig.savefig(
        OUT / f"{name}.webp",
        dpi=dpi,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


@mpl.rc_context()
def particles():
    """Compare growth histories, activation and longer humidification."""
    ink = "#182f46"
    blue = "#146ca5"
    gold = "#b95012"
    teal = "#007c72"
    grey = "#586c7c"
    purple = "#82539e"
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelcolor": ink,
            "axes.edgecolor": "#a5b4bd",
            "text.color": ink,
            "xtick.color": grey,
            "ytick.color": grey,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.axisbelow": True,
            "figure.dpi": 145,
        }
    )

    def fmt(ax):
        ax.grid(axis="y", color="#dce4e9", lw=0.75)
        ax.tick_params(length=3)

    f, axes = plt.subplots(1, 2, figsize=(10.6, 4.45))
    f.subplots_adjust(
        left=0.09, right=0.982, bottom=0.245, top=0.875, wspace=0.21
    )
    data = read("forced193")
    obs = read("observations")
    for ax, d in zip(axes, [50, 200], strict=True):
        fmt(ax)
        ax.set_title(str(d) + " nm dry selection", pad=12)
        ax.set_xlabel("Hours since UV lamps switched on")
        if d == 50:
            ax.set_ylabel("Growth factor at 80% RH")
        a = obs[(obs["nm"] == d) & (obs["heat"] == 0) & (obs["t"] > -0.1)]
        ax.plot(
            a["t"],
            a["gf"],
            "o",
            ms=5.5,
            mew=0.65,
            mec="white",
            color=ink,
            zorder=8,
            label="Unheated measurements",
        )
        for m, c, g, cal, ls, text in [
            (
                "porous",
                gold,
                1.0,
                "reference",
                "-",
                "OH at the reference concentration",
            ),
            ("delay", teal, 0.1, "endpoint", "-", "Coating fitted at 3 h"),
            (
                "delay",
                purple,
                0.1,
                "early",
                "--",
                "Coating fitted through 0.9 h",
            ),
        ]:
            b = data[
                (data["d"] == d)
                & (data["mode"] == m)
                & (data["cal"] == cal)
                & (data["gamma"] == g)
                & (data["fill"] == 1)
            ]
            ax.plot(b["t"], b["gf"], ls, color=c, lw=2.4, label=text)
        ax.set_xlim(-0.12, 3.08)
        ax.set_ylim((1.3, 1.8) if d == 50 else (1.55, 1.95))
        ax.set_xticks(np.arange(4))
        if d == 200:
            ax.set_yticks([1.6, 1.7, 1.8, 1.9])
    f.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    save(f, "time")
    f, (ax, bx) = plt.subplots(
        1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1.06, 1]}
    )
    f.subplots_adjust(
        left=0.19, right=0.974, bottom=0.20, top=0.84, wspace=0.38
    )
    a = read("ends513")
    y = np.arange(4)
    ax.set_title("Activation at matched growth", pad=15)
    ax.axvspan(0.37, 0.41, color="#e5eaf0")
    ax.axvline(0.39, color=ink, ls="--", lw=1.35)
    for i, (m, c) in enumerate(
        [
            ("equilibrium", gold),
            ("compact", gold),
            ("delay", teal),
            ("porous", teal),
        ]
    ):
        s = a[(a["nm"] == 50) & (a["mode"] == m) & (a["stage"] == "late")][
            "sc"
        ][0]
        ax.plot(s, i, "o" if i < 2 else "D", color=c, ms=7)
        ax.text(
            s + 0.012,
            i,
            f"{s:.3f}%",
            va="center",
            fontsize=10,
            color=c,
            weight="bold",
        )
    ax.set_yticks(
        y,
        [
            "Inert coating",
            "Compact salt mixture",
            "Delayed uptake*",
            "Porous salt mixture*",
        ],
    )
    ax.set_xlim(0.313, 0.633)
    ax.set_xticks([0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
    ax.set_ylim(3.55, -0.55)
    ax.set_xlabel("Critical supersaturation (%)")
    ax.text(0.389, -0.62, "Reported", size=9, ha="center", color=ink)
    fmt(bx)
    bx.set_title("Double the humidification time", pad=15)
    mix = read("mixed")
    for j, color, label in [
        (0, blue, "Compact mixture"),
        (1, teal, "Added dry voids"),
    ]:
        r = mix[(mix["beta"] > 0) == j]
        bx.plot(
            100 * r["f"],
            r["twice"],
            "o-" if j == 0 else "s--",
            color=color,
            lw=2,
            ms=5,
            label=label,
        )
    bx.axhline(71, ls=":", c=ink)
    bx.text(1, 71.25, "Starting diameter", fontsize=9)
    bx.set_xlim(-1.5, 49)
    bx.set_ylim(70.6, 79.4)
    bx.set_xlabel("Chloride replaced (%)")
    bx.set_ylabel("Wet diameter (nm)")
    bx.legend(loc="upper right", frameon=False, fontsize=9)
    save(f, "contrast")


@mpl.rc_context()
def chlorine():
    """Show growth measurements alongside conditional gas predictions."""
    r = read("observations")
    r = r[(r["heat"] == 0) & (r["t"] > 0)]
    c = read("curves")
    navy = "#192f42"
    mut = "#496071"
    teal = "#007771"
    coral = "#b34824"
    gray = "#728298"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelcolor": navy,
            "text.color": navy,
            "xtick.color": mut,
            "ytick.color": mut,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#bccad4",
            "font.family": "DejaVu Sans",
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.6))
    fig.subplots_adjust(
        left=0.085,
        right=0.976,
        top=0.799,
        bottom=0.134,
        wspace=0.195,
        hspace=0.48,
    )
    fig.text(
        0.05,
        0.946,
        "Which gases would distinguish two fits to particle growth?",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.05,
        0.903,
        "Experiment 2   /   NaCl from a plunging jet    •    "
        "80% humidity in the growth instrument",
        fontsize=11,
        color=mut,
    )
    labels = [
        ("proxy", "OH ceiling", gray, ":"),
        ("bounded0.001", "OH + surface source", teal, "-"),
        ("direct", "High OH + return", coral, "--"),
    ]
    handles = [
        Line2D([], [], lw=2.4, color=col, ls=ls, label=label)
        for tag, label, col, ls in labels
    ]
    handles.append(
        Line2D([], [], lw=2.0, color="#7455aa", ls="-.", label="OH surface law")
    )
    kin = read("kinetic_traces")
    kin = kin[(kin["eta"] == 0) & (kin["tag"] == "proxy")]
    handles.append(
        Line2D(
            [],
            [],
            color=navy,
            marker="o",
            ls="",
            markersize=4,
            label="Observed",
        )
    )
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=5,
        loc="upper left",
        bbox_to_anchor=(0.04, 0.885),
        fontsize=9.4,
        columnspacing=1.3,
    )
    for ax, k, title, ylim in zip(
        axs.flat,
        ["gf50", "gf200", "Cl2", "HCl"],
        [
            "50 nm growth factor",
            "200 nm growth factor",
            "Predicted molecular chlorine (ppt)",
            "Predicted hydrogen chloride (ppt)",
        ],
        [(1.30, 1.85), (1.60, 1.97), (-0.6, 19), (-2.5, 87)],
        strict=True,
    ):
        ax.set_xlim(0, 3.04)
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=11, pad=9)
        ax.grid(axis="y", lw=0.75, color="#e1e8ec")
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.axvspan(2.1, 3.04, color="#edf2f6", zorder=-3)
        ax.plot(kin["t"], kin[k], c="#7455aa", lw=1.8, ls="-.")
        for tag, _label, col, ls in labels:
            z = c[c["case"] == tag]
            ax.plot(z["t"], z[k], c=col, ls=ls, lw=2.15)
        if k.startswith("gf"):
            o = r[r["nm"] == int(k[2:])]
            ax.scatter(
                o["t"],
                o["gf"],
                s=20,
                color=navy,
                zorder=6,
                edgecolor="white",
                linewidth=0.55,
            )
            ax.text(
                2.57,
                ylim[1] - 0.09 * (ylim[1] - ylim[0]),
                "Forecast",
                ha="center",
                color=mut,
                fontsize=9,
            )
        else:
            ax.set_xlabel("Hours since UV began", labelpad=7)
            for tag, _label, col, _ls in labels[1:]:
                z = c[(c["case"] == tag) & (np.abs(c["t"] - 2) < 1e-8)]
                y = float(z[k][0])
                ax.scatter([2], [y], s=26, color=col, zorder=4)
                ax.annotate(
                    f"{y:.1f}",
                    (2, y),
                    xytext=(0, 7 if tag == "bounded0.001" else -14),
                    textcoords="offset points",
                    ha="center",
                    color=col,
                    weight="bold",
                    fontsize=9,
                )
    fig.text(
        0.05,
        0.036,
        "Gas predictions assume the same aerosol loading, light and wall loss. "
        "The published study did not measure these gases.",
        fontsize=9.4,
        color=mut,
    )
    save(fig, "chlorine", dpi=175)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from scripts.render_literature_tocs import render_svg

    OUT.mkdir(parents=True, exist_ok=True)
    particles()
    chlorine()
    render_svg(
        ROOT / "docs/studies/literature/rosati-salt/toc.svg.in", OUT / "toc.svg"
    )
