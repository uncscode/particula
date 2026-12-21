# %% [markdown]
# # Reproduce the Abu Dhabi drying and humidity-cycle figures
#
# Oxford and colleagues cycled twelve PM₂.₅ filter deposits between about
# 20% and 54% relative humidity (RH). How much of the observed change can
# liquid sulfate explain? Compare the twelve-filter measurements with archived
# AIOMFAC predictions for eight candidate filter inventories at nominal volume.
# The ZIP supplies the measurements, model results and digitization record.
#
# To redraw the figures, install Matplotlib with
# `python -m pip install matplotlib` in a Python 3.12+ environment.
# Extract the complete download and leave `filter-water-data.zip`
# beside `example.py`. This script reads the archived predictions.
# To change the humidity grid and solve again, use the separate
# [AIOMFAC calculation](aiomfac_drying.py).
#
# ## Read the retained results
#
# Each drying row gives the mass difference between two descending
# weighings. The humidity-cycle rows use the reference at 35% RH on the
# same branch. Differences and their standard errors are in micrograms.

# %%
import argparse
import csv
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK = "#253947"
TEAL = "#146966"
RUST = "#A44629"
GRAY = "#8B999F"
WET = {"color": TEAL, "linestyle": "-", "marker": ">"}
DRY = {"color": RUST, "linestyle": "--", "marker": "<"}
ARCHIVE = "filter-water-data.zip"
REPOSITORY_INPUT = (
    Path("website/public/study-data/oxford-filter-water") / ARCHIVE
)


def find_data():
    """Locate the figure archive in a checkout or the example download."""
    source = Path(globals().get("__file__", ".")).resolve().parent
    for start in (Path.cwd(), source):
        for folder in (start, *start.parents):
            for relative in (Path(ARCHIVE), REPOSITORY_INPUT):
                path = folder / relative
                if path.is_file():
                    return path
    raise FileNotFoundError(f"Place {ARCHIVE} beside the script.")


def read_rows(archive, table):
    """Read one named figure table without extracting other members."""
    with archive.open(f"figures/{table}.csv") as raw:
        return list(csv.DictReader(TextIOWrapper(raw, encoding="utf-8")))


def report_summary():
    """Print the archived whole-step comparison and matched 45% RH offsets."""
    with ZipFile(find_data()) as archive:
        drying = read_rows(archive, "drying")
        cycle = read_rows(archive, "humidity-cycle")
    for row in drying:
        if float(row["from_rh_percent"]) > 40:
            print(f"{row['case']}: {float(row['total_ug']):.1f} µg lost")
    for row in cycle:
        if row["setpoint"] == "45":
            print(
                f"At 45% RH on {row['branch']}, the measured change was "
                f"{float(row['observed_ug']):+.1f} µg relative to 35%."
            )


# %% [markdown]
# ## Compare two drying intervals
#
# The graphite bar gives the loss after refitting evaporation against repeated
# 35% RH weighings. The gray bar reconstructs the paper's pooled Wilson model.
# Teal shows the explicitly modeled salts. Hatching shows the fitted water
# loss from the remaining deposit in the sodium-bearing case. Both panels
# use the same mass axis. The vertical line marks the observed loss.
#
# In the 45% to 19% panel, the sodium-bearing bar reaches the measured
# loss only after adding 26.8 µg of fitted background to 65.3 µg from
# the salts. Check the shorter interval on the right. The same model
# gives 47.7 µg against 41.4 µg measured, so matching the longer interval
# leaves too much loss at low humidity.


# %%
def drying_figure(rows):
    """Plot the measured and reconstructed losses with a common scale."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.7), sharey=True)
    fig.subplots_adjust(
        left=0.28, right=0.98, top=0.85, bottom=0.27, wspace=0.10
    )
    cases = [
        "Observed, drift corrected",
        "Reconstructed Wilson",
        "All inferred bisulfate liquid",
        "Dry letovicite",
        "Sodium-bearing liquid",
    ]
    labels = [
        "Measured (12 filters)",
        "Oxford pooled\ncorrection",
        "AIOMFAC\nAll bisulfate liquid",
        "AIOMFAC\nDry letovicite",
        "AIOMFAC\nSodium-bearing liquid",
    ]
    for ax, start in zip(axes, [45, 35], strict=True):
        step = {
            row["case"]: row
            for row in rows
            if round(float(row["from_rh_percent"])) == start
        }
        ax.axvline(float(step[cases[0]]["total_ug"]), color=INK, ls=":", lw=1.0)
        for y, case in enumerate(cases):
            row = step[case]
            base = float(row["base_ug"])
            background = float(row["fitted_background_ug"])
            total = float(row["total_ug"])
            base_color = [INK, GRAY, TEAL, TEAL, TEAL][y]
            ax.barh(y, base, color=base_color, height=0.51)
            if background:
                ax.barh(
                    y,
                    background,
                    left=base,
                    height=0.51,
                    hatch="////",
                    facecolor="#DFECEA",
                    edgecolor=TEAL,
                    linewidth=0.7,
                )
            ax.text(total + 5, y, f"{total:.1f}", va="center", fontsize=9)
        ax.set(
            xlim=(0, 242),
            xticks=[0, 50, 100, 150, 200],
            yticks=range(len(labels)),
            yticklabels=labels,
        )
        ax.set_title(f"{start}% → 19% RH", loc="left", weight="bold")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.text(0.61, 0.145, "Aggregate mass lost on drying (µg)", ha="center")
    fig.legend(
        handles=[
            Patch(facecolor=TEAL, label="AIOMFAC salt water"),
            Patch(
                facecolor="#DFECEA",
                edgecolor=TEAL,
                hatch="////",
                label="Fitted water from other material",
            ),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    return fig


# %% [markdown]
# ## Trace the aqueous response between weighings
#
# Each line uses forward AIOMFAC evaluations at intermediate humidities.
# The measured offsets appear only at Oxford's sampled humidities. Their
# whiskers show one standard error after correcting for evaporation. All
# values use the approximately 35% reference on their own branch.
#
# Follow the wetting curves toward higher RH, then the drying curves back
# toward lower RH. In the threshold cases one mixed domain starts dry.
# Gaps in a line separate the prescribed states on either side of a phase
# switch. The detailed panel compares two wetting thresholds that produced
# the same predictions at Oxford's measured humidities.


# %%
def plot_path(ax, rows, **style):
    """Connect consecutive evaluated points within each phase state."""
    x = []
    y = []
    for point in rows:
        if point["state"] == "after" and x:
            # Two rows at the same RH straddle an imposed state change.
            ax.plot(x, y, **style)
            x, y = [], []
        x.append(float(point["rh_pct"]))
        y.append(float(point["offset_ug"]))
    if x:
        ax.plot(x, y, **style)


def cycle_figure(observations, predictions):
    """Overlay observed offsets on five forward curves and detail a proposed test."""
    fig, axes = plt.subplots(3, 2, figsize=(7.6, 7.8))
    fig.subplots_adjust(
        left=0.11, right=0.97, top=0.90, bottom=0.08, hspace=0.47, wspace=0.22
    )
    models = [
        ("acid_only", "All inferred bisulfate liquid"),
        ("mineral_sodium_bisulfate", "Partly solid · sodium-bearing"),
        ("delayed_42", "Mixed domain · wet at 42%"),
        ("delayed_46", "Mixed domain · wet at 46%"),
        ("delayed_50", "Mixed domain · wet at 50%"),
    ]
    for ax, (case, title) in zip(axes.flat, models):
        for name, style, observed_branch in (
            ("ascending", WET, "wetting"),
            ("descending", DRY, "drying"),
        ):
            path = [
                r
                for r in predictions
                if r["case"] == case and r["branch"] == name
            ]
            plot_path(
                ax,
                path,
                color=style["color"],
                linestyle=style["linestyle"],
                lw=1.65,
                zorder=2,
            )
            points = [
                r
                for r in observations
                if r["branch"] == observed_branch and r["observed_se_ug"]
            ]
            ax.errorbar(
                [float(r["rh_percent"]) for r in points],
                [float(r["observed_ug"]) for r in points],
                yerr=[float(r["observed_se_ug"]) for r in points],
                fmt=style["marker"],
                color=style["color"],
                markerfacecolor="white",
                elinewidth=0.9,
                capsize=2.5,
                ms=6.5,
                zorder=4,
            )
        ax.axhline(0, lw=0.7, color=GRAY, zorder=0)
        ax.set_title(title, loc="left", weight="bold")
        ax.set(
            xlim=(17, 56),
            xticks=[20, 35, 45, 54],
            ylim=(-60, 120),
            yticks=[-50, 0, 50, 100],
        )
        if case == "acid_only":
            ax.set(ylim=(-125, 230), yticks=[-100, 0, 100, 200])
        ax.grid(alpha=0.14)
    for ax in axes[:, 0]:
        ax.set_ylabel("Change from 35% RH (µg)")
    axes[2, 0].set_xlabel("Relative humidity (%)")

    detail = axes[2, 1]
    for threshold, color, dash in (
        (46, TEAL, "-"),
        (50, "#68528A", (0, (3, 2))),
    ):
        path = [
            r
            for r in predictions
            if r["case"] == f"delayed_{threshold}"
            and r["branch"] == "ascending"
            and 44 <= float(r["rh_pct"]) <= 52
        ]
        plot_path(detail, path, color=color, linestyle=dash, lw=1.9)
        at48 = next(
            float(r["offset_ug"]) for r in path if float(r["rh_pct"]) == 48
        )
        detail.plot(48, at48, marker="o", color=color, ms=4)
        detail.annotate(
            f"Wet at {threshold}%\n{at48:.1f} µg",
            (48, at48),
            xytext=(-5, 8) if threshold == 46 else (5, -8),
            textcoords="offset points",
            color=color,
            va="bottom" if threshold == 46 else "top",
            ha="right" if threshold == 46 else "left",
            fontsize=9,
            linespacing=1.1,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
    detail.axvline(48, color=GRAY, ls=":", lw=0.9, zorder=0)
    detail.set(
        xlim=(43.5, 52.5),
        xticks=[44, 46, 48, 50, 52],
        xlabel="Relative humidity (%)",
        ylabel="Change from 35% RH (µg)",
    )
    detail.grid(alpha=0.14)
    detail.set_title(
        "Wetting detail · a test at 48%", loc="left", weight="bold"
    )
    handles = []
    for style, label in ((WET, "wetting"), (DRY, "drying")):
        handles.append(
            Line2D(
                [],
                [],
                color=style["color"],
                ls=style["linestyle"],
                label=f"AIOMFAC {label}",
            )
        )
    for style, label in ((WET, "wetting"), (DRY, "drying")):
        handles.append(
            Line2D(
                [],
                [],
                color=style["color"],
                marker=style["marker"],
                ls="none",
                markerfacecolor="white",
                label=f"Measured {label}",
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        columnspacing=2,
        handlelength=2.5,
    )
    return fig


# %% [markdown]
# ## Replay from the download
#
# From the extracted directory, run `python example.py --output-dir figures`.
# Open `figures/drying.png` and `figures/humidity-cycle.png`. Omitting
# the flag prints a summary without writing either image. Wetting after
# 45% produces a branch separation of the observed sign, but the aggregate
# measurements leave the composition and transition humidity uncertain.


# %%
def save_figures(directory):
    """Render both publication figures from the archived plot tables."""
    directory.mkdir(parents=True, exist_ok=True)
    with (
        ZipFile(find_data()) as archive,
        plt.rc_context(
            {
                "font.size": 10,
                "axes.titlesize": 12,
                "axes.labelsize": 10,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.edgecolor": GRAY,
                "text.color": INK,
                "axes.labelcolor": INK,
                "xtick.color": INK,
                "ytick.color": INK,
                "font.family": "DejaVu Sans",
                "savefig.facecolor": "white",
            }
        ),
    ):
        drying = drying_figure(read_rows(archive, "drying"))
        cycle = cycle_figure(
            read_rows(archive, "humidity-cycle"),
            read_rows(archive, "refined-cycle"),
        )
        for name, figure in (("drying", drying), ("humidity-cycle", cycle)):
            figure.savefig(directory / f"{name}.png", dpi=300)
            plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    report_summary()
    if args.output_dir:
        save_figures(args.output_dir)
