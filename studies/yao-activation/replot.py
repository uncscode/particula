"""Redraw the gallery and height comparison from the shipped tables."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "docs/images/yao-activation"
ARCHIVE = ROOT / "website/public/study-data/yao-activation/figure-data.zip"
COLORS = ["#12646b", "#aa4825"]
LABELS = ["Fixed growth", "Feedback"]


def draw_card(rows):
    """Compare the two changes on one signed scale."""
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        fig.text(0.08, 0.89, "Second cloud", size=14, weight="bold")
        fig.text(0.08, 0.79, "Wet diameter >2 µm at 100 m", size=10)
        fig.text(0.08, 0.70, "Change from sulfate alone (cm⁻³)", size=9)
        ax = fig.add_axes([0.06, 0.19, 0.88, 0.45])
        ax.set(xlim=(-610, 610), ylim=(-0.55, 1.75))
        ax.axis("off")
        for y in [0, 1]:
            ax.plot([0, 0], [y - 0.28, y + 0.22], lw=1, color="#324449")
        for i, name in enumerate(["fixed", "feedback"]):
            diff = rows[name]["nd"] - rows["sulfate"]["nd"]
            ax.barh(1 - i, diff, height=0.32, color=COLORS[i])
            ax.text(
                diff / 2,
                1 - i,
                f"{diff:+.0f}".replace("-", "−"),
                ha="center",
                va="center",
                color="white",
                size=10,
                weight="bold",
            )
            ax.text(0, 1.32 - i, LABELS[i], ha="center", weight="bold", size=10)
        ccn = rows["fixed"]["c0.02"]
        fig.text(
            0.50,
            0.095,
            f"Both give {ccn:.0f} CCN/cm³ at 0.02%",
            ha="center",
            size=9,
        )
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            IMAGES / "toc.svg",
            title="Nitrate in a second simulated cloud",
            description=(
                "Relative to sulfate alone, the wet count rises with "
                "fixed growth and falls with feedback at 1.8 m/s."
            ),
        )
        plt.close(fig)


def draw_heights(rows):
    """Contrast instantaneous size and the individual activation barrier."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.65), sharey=True)
    fig.subplots_adjust(
        left=0.11, right=0.98, bottom=0.26, top=0.78, wspace=0.09
    )
    fig.text(
        0.11,
        0.92,
        "Change from sulfate alone (particles/cm³)",
        weight="bold",
        size=13,
    )
    for ax, keys, title in zip(
        axes,
        [("nd", "ndend"), ("crit", "critend")],
        ["Wet diameter >2 µm", "Above critical diameter"],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=11, pad=9)
        ax.axhline(0, color="#233c43", lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8e0df", lw=0.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set(
            ylim=(-2150, 850),
            yticks=[-2000, -1500, -1000, -500, 0, 500],
            xticks=[0, 1],
            xticklabels=["100 m", "200 m"],
            xlim=(-0.5, 1.5),
        )
        for i, name in enumerate(["fixed", "feedback"]):
            values = [rows[name][k] - rows["sulfate"][k] for k in keys]
            bars = ax.bar(
                [i * 0.36 - 0.18, 1 + i * 0.36 - 0.18],
                values,
                width=0.32,
                color=COLORS[i],
                hatch="" if not i else "///",
                edgecolor="white",
                linewidth=0,
                label=LABELS[i],
            )
            ax.bar_label(
                bars,
                labels=[f"{v:+.0f}".replace("-", "−") for v in values],
                padding=4,
                fontsize=10,
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.52, 0.005),
    )
    fig.savefig(
        IMAGES / "heights.webp",
        dpi=180,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


def draw_counter(rows):
    """Show nominal CCN and the range from independent setpoint offsets."""
    fig, ax = plt.subplots(figsize=(8.2, 3.1))
    fig.subplots_adjust(left=0.28, right=0.94, bottom=0.22, top=0.84)
    ax.set_title(
        "CCN at 0.08% supersaturation (cm⁻³)",
        loc="left",
        weight="bold",
        size=12,
        pad=12,
    )
    ax.set(
        xlim=(2600, 4800),
        ylim=(-0.5, 3.5),
        yticks=[3, 2, 1, 0],
        yticklabels=["Sulfate alone", *LABELS, "Quarter-rate feedback"],
        xticks=[2800, 3200, 3600, 4000, 4400, 4800],
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d8e0df", lw=0.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    for i, name in enumerate(["sulfate", "fixed", "feedback", "slow"]):
        row = rows[name]
        color = ["#4a5359", *COLORS, "#803868"][i]
        low, mid, high = [row[key] for key in ("c0.076", "c0.08", "c0.084")]
        ax.plot([low, high], [3 - i] * 2, color=color, lw=3, marker="|", ms=10)
        ax.plot(
            mid,
            3 - i,
            marker=["s", "o", "D", "^"][i],
            ms=8,
            color=color,
            mec="white",
        )
        ax.text(
            high + 52,
            3 - i,
            f"{mid:,.0f}",
            va="center",
            color=color,
            weight="bold",
        )
    fig.savefig(
        IMAGES / "counter.webp",
        dpi=180,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


def main():
    """Read the matched second ascents without importing the simulation."""
    IMAGES.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE) as archive, archive.open("responses.csv") as stream:
        data = pl.read_csv(stream).filter(w=1.8)
    rows = {r["case"]: r for r in data.iter_rows(named=True)}
    draw_card(rows)
    draw_heights(rows)
    draw_counter(rows)


if __name__ == "__main__":
    main()
