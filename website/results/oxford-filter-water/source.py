# %% [markdown]
# # Reproduce the Abu Dhabi drying and humidity-cycle figures
#
# Oxford and colleagues cycled twelve PM₂.₅ filter deposits between about
# 20% and 54% relative humidity (RH). How much of the observed change can
# liquid sulfate explain? Compare the twelve-filter measurements with archived
# AIOMFAC predictions for eight candidate filter inventories at nominal volume.
# The ZIP supplies the measurements, model results and digitization record.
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
# ## Follow the same humidity in both directions
#
# Lines connect the reported steps in sequence. Each branch has its own
# 35% reference. The second panel shows the exploratory calculation that
# allows one mixed domain to wet at 46% RH and retain liquid on drying.
# The lower panel compares the models where the observed paths separate
# most clearly. The 42% and 46% thresholds apply to the same mixed domain.
# The sodium-bearing calculation keeps its phases fixed across the cycle.


# %%
def cycle_figure(rows):
    """Show the observed and modeled branches and compare their 45% offsets."""
    fig = plt.figure(figsize=(7.6, 6.1))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.11,
        right=0.98,
        top=0.88,
        bottom=0.09,
        hspace=0.60,
        wspace=0.23,
        height_ratios=[1.35, 1],
    )
    panels = [fig.add_subplot(grid[0, i]) for i in range(2)]
    for ax, column, title in zip(
        panels,
        ["observed_ug", "wet_at_46_ug"],
        ["Measured filter deposits", "AIOMFAC · wet at 46%"],
        strict=True,
    ):
        for branch, style in (("wetting", WET), ("drying", DRY)):
            points = sorted(
                (r for r in rows if r["branch"] == branch),
                key=lambda r: float(r["rh_percent"]),
                reverse=branch == "drying",
            )
            x = [float(r["rh_percent"]) for r in points]
            y = [float(r[column]) for r in points]
            ax.plot(x, y, **style, lw=1.6, ms=7, markerfacecolor="white")
            if column == "observed_ug":
                for r in points:
                    if r["observed_se_ug"]:
                        ax.errorbar(
                            float(r["rh_percent"]),
                            float(r[column]),
                            yerr=float(r["observed_se_ug"]),
                            fmt="none",
                            color=style["color"],
                            capsize=3,
                            lw=1.1,
                        )
        ax.set(
            xlim=(16, 57),
            ylim=(-60, 120),
            xticks=[20, 35, 45, 54],
            yticks=[-50, 0, 50, 100],
            xlabel="Relative humidity (%)",
        )
        ax.set_title(title, loc="left", weight="bold")
        ax.axhline(0, lw=0.7, color=GRAY, zorder=0)
        ax.grid(alpha=0.13)
    panels[0].set_ylabel("Change from 35% RH (µg)")
    panels[1].tick_params(labelleft=False)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                **WET,
                markerfacecolor="white",
                label="Wetting · humidity rises",
            ),
            Line2D(
                [],
                [],
                **DRY,
                markerfacecolor="white",
                label="Drying · humidity falls",
            ),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
    )

    # Read the two 45% rows at their actual chamber RH in each direction.
    points = {r["branch"]: r for r in rows if r["setpoint"] == "45"}
    detail = fig.add_subplot(grid[1, :])
    detail.set_position([0.36, 0.09, 0.61, 0.27])
    categories = [
        "observed_ug",
        "sodium_total_ug",
        "wet_at_42_ug",
        "wet_at_46_ug",
    ]
    labels = [
        "Measured",
        "Sodium-bearing · fixed phases",
        "Mixed domain · wet at 42%",
        "Mixed domain · wet at 46%",
    ]
    for i, column in enumerate(categories):
        wet = float(points["wetting"][column])
        dry = float(points["drying"][column])
        detail.plot([wet, dry], [i, i], color=GRAY, lw=1.3)
        for branch, style, value in (
            ("wetting", WET, wet),
            ("drying", DRY, dry),
        ):
            # At nearly equal values, opposing hollow triangles can cover
            # each other. Offset their centers vertically by 0.10 category.
            y = i - 0.05 if branch == "wetting" else i + 0.05
            detail.plot(
                value,
                y,
                marker=style["marker"],
                color=style["color"],
                markerfacecolor="white",
                ms=8,
                linestyle="none",
            )
    detail.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        ylim=(3.55, -0.5),
        xlim=(33, 56),
        xticks=[35, 40, 45, 50, 55],
        xlabel="Mass above the same branch’s 35% reference (µg)",
    )
    detail.set_title("On the two visits to 45% RH", loc="left", weight="bold")
    detail.tick_params(axis="y", length=0, pad=8)
    detail.grid(axis="x", alpha=0.18)
    return fig


# %% [markdown]
# ## Replay from the download
#
# Run the script to print the primary comparisons. Add
# `--output-dir figures` to redraw both figures from the compact tables.
# The sodium-bearing case matches the long drying step after fitting the
# background. The shorter step still overpredicts the loss. Wetting after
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
        for name, renderer in (
            ("drying", drying_figure),
            ("humidity-cycle", cycle_figure),
        ):
            figure = renderer(read_rows(archive, name))
            figure.savefig(directory / f"{name}.png", dpi=300)
            plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    report_summary()
    if args.output_dir:
        save_figures(args.output_dir)
