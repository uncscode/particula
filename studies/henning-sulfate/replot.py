"""Draw the comparison from archived tables without solving the model."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/henning-sulfate"
OUTPUT = ROOT / "docs/images/henning-sulfate/activation.webp"


def read(archive, member):
    """Read a CSV member without extracting the archive."""
    with ZipFile(DATA / (archive + "-data.zip")) as bundle:
        with bundle.open(member + ".csv") as stream:
            return pl.read_csv(stream)


def draw():
    """Compare measured shifts with both histories and their shared doses."""
    obs = read("source", "table2").filter(flow="FCE").sort("ss")
    fits = read("figure", "fits").filter(case="nominal", step_nm=0.125)
    model = fits.pivot(on="stage", index="ss_pct", values="centre_nm").sort(
        "ss_pct"
    )
    np.testing.assert_array_equal(obs["ss"], model["ss_pct"])
    doses = read("figure", "uptake").filter(case="nominal").sort("gain_pct")
    ink, teal, rust = "#203b40", "#126e72", "#a84219"
    with plt.rc_context(
        {
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(9, 4.1), layout="constrained"
        )
        y = np.arange(3)
        for ax in (left, right):
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e1e6e6")
        left.set_title("Decrease in dry midpoint", loc="left", weight="bold")
        for offset, values, marker, color, label in [
            (0.17, obs["up"] - obs["down"], "o", ink, "Measured"),
            (
                0,
                model["incoming"] - model["sulfate"],
                "s",
                teal,
                "Sulfate added",
            ),
            (-0.17, model["incoming"] - model["both"], "^", rust, "Both added"),
        ]:
            left.scatter(
                values, y + offset, marker=marker, c=color, s=50, label=label
            )
        left.set_yticks(y, [f"{s:.2f}%" for s in obs["ss"]])
        left.set(
            xlim=(0, 24),
            ylim=(-0.5, 2.5),
            xlabel="Upwind − downwind (nm)",
            ylabel="Supersaturation",
        )
        left.legend(frameon=False, fontsize=9, loc="upper left")
        right.set_title("Simulated sulfate gain", loc="left", weight="bold")
        gains = doses["gain_pct"].to_numpy()
        amounts = 100 * doses["number_fraction"].to_numpy()
        bars = right.barh(
            range(len(gains)),
            amounts,
            height=0.62,
            color=[rust if g > 72 else teal for g in gains],
        )
        for bar, gain in zip(bars, gains, strict=True):
            if gain > 72:
                bar.set_edgecolor("white")
                bar.set_hatch("///")
        right.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=10)
        right.set_yticks(
            range(len(gains)), [f"+{g}%" if g else "0%" for g in gains]
        )
        right.set(
            xlim=(0, max(amounts) * 1.28), xlabel="Share of particles (%)"
        )
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT, dpi=180, pil_kwargs={"lossless": True, "method": 6})
        plt.close(fig)


if __name__ == "__main__":
    draw()
