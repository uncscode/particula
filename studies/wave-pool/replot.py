"""Draw the wave-pool gallery and depth comparison from the saved quantiles."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "website/public/study-data/wave-pool/figure-data.zip"
OUT = ROOT / "docs/images/wave-pool"
if not ARCHIVE.is_file():
    ARCHIVE = Path("figure-data.zip")
    OUT = Path("figures")
INK, TEAL, RUST = "#243E43", "#135963", "#A44D21"


def gallery(table):
    """Compare changes in Mg share at the same distance and depth."""
    selected = table.filter(pl.col("depth_m") == 50)
    change = selected.filter(pl.col("model") == "interval")[
        "median_pct"
    ].item()
    with plt.style.context("particula.toc"):
        mpl.rcParams["svg.hashsalt"] = "wave-pool"
        fig = plt.figure()
        fig.text(
            0.07, 0.89, "Sea spray after 10 km", weight="bold", fontsize=12
        )
        fig.text(0.07, 0.79, "Change in airborne Mg share", fontsize=10)
        ax = fig.add_axes([0.08, 0.20, 0.84, 0.53])
        ax.set(xlim=(-4, 0.4), ylim=(-0.6, 1.7))
        ax.axis("off")
        ax.plot([0, 0], [-0.45, 1.5], color=INK, lw=1)
        for y, label, value, color in [
            (1, "Uniform spray", 0.0, TEAL),
            (0, "Mg-rich fast drops", change, RUST),
        ]:
            ax.text(-4, y + 0.32, label, color=INK, weight="bold", fontsize=10)
            ax.plot(
                [value, 0], [y, y], color=color, lw=5, solid_capstyle="butt"
            )
            ax.scatter(value, y, color=color, s=32)
            ax.text(
                -3.95,
                y - 0.14,
                f"{value:.2f}%" if value else "0%",
                va="top",
                color=color,
                weight="bold",
                fontsize=11,
            )
        fig.text(0.07, 0.075, "Model · 50 m layer · 5 m/s", fontsize=9)
        add_toc_logo(fig, corner="top right")
        save_toc_svg(
            fig,
            OUT / "toc.svg",
            title="Selective settling changes airborne composition",
            description="In a simulated 50 m layer after 10 km, the median Mg share falls by 3.16% for an enriched size interval and stays constant for uniform spray.",
        )
        plt.close(fig)


def comparison(table):
    """Keep the three simulated depths discrete and label the percentile range."""
    with plt.rc_context(
        {"font.size": 11, "text.color": INK, "axes.labelcolor": INK}
    ):
        fig, ax = plt.subplots(figsize=(7.1, 3.9), layout="constrained")
        for key, label, color, marker in [
            ("residual", "Uniform spray", TEAL, "s"),
            ("interval", "Enriched size interval", RUST, "o"),
        ]:
            group = table.filter(pl.col("model") == key).sort("depth_m")
            y = group["median_pct"].to_numpy()
            x = range(len(y))
            ax.errorbar(
                x,
                y,
                yerr=[
                    y - group["p10_pct"].to_numpy(),
                    group["p90_pct"].to_numpy() - y,
                ],
                label=label,
                color=color,
                marker=marker,
                lw=2,
                capsize=6,
                markersize=7,
            )
            if key == "interval":
                for j, val in enumerate(y):
                    ax.annotate(
                        f"{val:.2f}%",
                        (j, val),
                        xytext=(12, -3),
                        textcoords="offset points",
                        color=color,
                        weight="bold",
                    )
        ax.set_xticks(list(x), group["depth_m"].to_list())
        ax.set(
            xlim=(-0.25, 2.48),
            ylim=(-8.7, 0.6),
            xlabel="Mixed-layer depth (m)",
            ylabel="Relative change in Mg share (%)",
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce5e5")
        ax.legend(frameon=False, loc="lower right")
        fig.savefig(
            OUT / "transport.webp",
            dpi=180,
            pil_kwargs={"lossless": True, "method": 6},
        )
        plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE) as archive, archive.open("transport.csv") as stream:
        data = pl.read_csv(stream)
    gallery(data)
    comparison(data)
