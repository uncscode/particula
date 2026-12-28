"""Redraw the three study images offline from the archived tables."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
from particula.plotting.toc import add_toc_logo, save_toc_svg

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "website/public/study-data/drizzle-memory/figure-data.zip"
IMAGES = ROOT / "docs/images/drizzle-memory"
INK = "#243E43"
TEAL = "#135963"
RUST = "#A44D21"
SLATE = "#617679"


def read(path):
    """Load one ordered score row per recovery time."""
    with ZipFile(path) as data, data.open("scores.csv") as source:
        frame = pl.read_csv(source)
    np.testing.assert_array_equal(
        frame["minutes"].to_numpy(), np.arange(0, 61, 5)
    )
    values = {name: frame[name].to_numpy() for name in frame.columns}
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Expected finite scores and coordinates")
    return values


def toc(data, out):
    """Show the direction and size of the physical forecast's gain."""
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 300), ylim=(0, 300))
        ax.set_axis_off()

        def label(x, y, text, size=11, **kwargs):
            ax.text(x, y, text, fontsize=size, va="center", color=INK, **kwargs)

        for x, y, r in [(36, 242, 14), (56, 255, 19), (77, 244, 13)]:
            ax.add_patch(Circle((x, y), r, color="#CAD9D2"))
        for x, y, r in [(33, 216, 3), (60, 215, 5), (71, 203, 3), (45, 202, 6)]:
            ax.add_patch(Circle((x, y), r, color=TEAL))
        label(102, 253, "Drizzle forecast", 11.5, weight="bold")
        label(102, 229, "Keep the slow", 11)
        label(102, 209, "collection rate?", 11)
        ax.plot([20, 280], [182, 182], color=SLATE, lw=0.8)
        gain = data["physical"] - data["physical_rate"]
        for y, i, title, color in [
            (138, 0, "Immediate recovery", RUST),
            (73, -1, "Slow for one hour", TEAL),
        ]:
            label(24, y + 20, title, 11.5, weight="bold")
            ax.barh(y - 5, gain[i] * 1850, left=130, height=14, color=color)
            label(
                130 + gain[i] * 1850 + np.sign(gain[i]) * 5,
                y - 5,
                f"{gain[i]:+.3f}",
                9.5,
                ha="left" if i < 0 else "right",
            )
            ax.plot([130, 130], [y - 16, y + 6], color=INK, lw=1)
        label(24, 24, "Brier gain  •  + helps", 10)
        add_toc_logo(fig, corner="bottom right")
        save_toc_svg(
            fig,
            out / "toc.svg",
            title="Remembering slow collection in a drizzle forecast",
            description=(
                "Keeping the rate hurts with immediate recovery "
                "and helps when collection stays slow for an hour."
            ),
        )
        plt.close(fig)


def plot(data, out, *, gain):
    """Draw either the paired gain or the absolute forecast scores."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fig.subplots_adjust(left=0.135, right=0.966, bottom=0.17, top=0.81)
    minutes = data["minutes"]
    curves = [
        ("physical_rate", "Physical fit", TEAL, "o", "-"),
        ("neural_rate", "Neural network", RUST, "s", "-"),
    ]
    if gain:
        ax.axhline(0, color=INK, lw=1)
        ax.axhline(0.01, color=SLATE, lw=1, ls="--")
        ax.text(59, 0.012, "0.01 margin", ha="right", color=INK, fontsize=10)
        ax.set_ylim(-0.05, 0.07)
        ax.set_ylabel("Brier gain from retaining the rate")
        name = "memory"
    else:
        curves.extend(
            [
                ("direct_average", "Direct · average", INK, "D", "--"),
                ("direct_informed", "Direct · known time", SLATE, "^", ":"),
            ]
        )
        ax.set_ylabel("Brier score (lower is better)")
        name = "forecast"
    for key, label, color, marker, style in curves:
        y = data[key]
        if gain:
            base = key.removesuffix("_rate")
            y = data[base] - y
            lo, hi = [data[f"{base}_gain_{side}"] for side in ("low", "high")]
            ax.fill_between(minutes, lo, hi, color=color, alpha=0.16, lw=0)
        ax.plot(
            minutes,
            y,
            color=color,
            label=label,
            lw=2,
            marker=marker,
            ms=5,
            ls=style,
            markerfacecolor="white",
            markeredgewidth=1.4,
        )
    ax.set_xticks(minutes)
    ax.set_xlim(-1, 61)
    ax.set_xlabel("Time until collection recovers (minutes after forecast)")
    ax.grid(axis="y", color="#DFE6E3", lw=0.75)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        columnspacing=2.4,
    )
    fig.savefig(
        out / f"{name}.webp",
        dpi=200,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


def main():
    """Render from the shipped archive or from a fresh numerical replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=IMAGES)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = read(args.archive)
    toc(data, args.out)
    with plt.rc_context(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.edgecolor": SLATE,
        }
    ):
        plot(data, args.out, gain=True)
        plot(data, args.out, gain=False)


if __name__ == "__main__":
    main()
