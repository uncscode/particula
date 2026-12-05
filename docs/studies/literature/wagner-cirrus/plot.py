# %% [markdown]
# # The clouds switched order in ice mass five minutes before they switched in light attenuation
#
# Track the same 20-minute pulse of dry air through two simulated cirrus
# layers. The layers begin with equal ice mass. Freeze-dried mineral cores
# produced many small crystals, and re-compacted cores produced fewer large
# ones. As ice sublimates and settles, compare the suspended ice mass with
# the fraction of 804 nm light removed from the direct beam.
# [Study and assumptions](index.md) · [Downloadable data](data.md)

# %%
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# %% [markdown]
# ## Read the ice mass and direct transmission for each cloud
#
# The archive contains the calculated ice water content and the fraction of
# the incident beam transmitted at a solar zenith angle of 45°. Subtract the
# latter from one to get the fraction removed. Both populations were sampled
# every 30 seconds. A separate integration sampled the crossovers at
# two-second intervals.


# %%
def read_pulse(archive):
    """Read only the columns needed to compare ice mass and direct light."""
    with ZipFile(archive) as bundle:
        with bundle.open("pulse.csv") as member:
            records = list(csv.DictReader(io.TextIOWrapper(member)))
        with bundle.open("crossings.csv") as member:
            crossings = {
                row["quantity"]: [float(row["start_s"]), float(row["end_s"])]
                for row in csv.DictReader(io.TextIOWrapper(member))
            }
    series = {}
    for coating in ("dried", "compact"):
        rows = sorted(
            (row for row in records if row["coating"] == coating),
            key=lambda row: float(row["time_s"]),
        )
        series[coating] = {
            "time_min": [float(row["time_s"]) / 60 for row in rows],
            "mass": [float(row["IWC_mg_m3"]) for row in rows],
            "removed": [
                100 * (1 - float(row["direct_fraction"])) for row in rows
            ],
        }
    return {"series": series, "crossings_s": crossings}


# %% [markdown]
# ## The mass and optical crossings bracket the 15-minute snapshot
#
# Use the same time axis for both quantities. The logarithmic vertical
# scales resolve the small amounts of ice and light near the end. The shaded
# interval starts at the upper edge of the mass crossover bracket and ends at
# the lower edge of the light crossover bracket. The markers locate the
# 15-minute snapshot used in the graphical abstract.


# %%
def plot_results(report, output=None):
    """Draw the paired dry-pulse trajectories or save them at a chosen path."""
    data = report["series"]
    bounds = report["crossings_s"]
    shaded_start = bounds["IWC_mg_m3"][1] / 60
    shaded_end = bounds["direct_fraction"][0] / 60
    fig, axes = plt.subplots(
        1, 2, figsize=(8.0, 3.65), constrained_layout=True, sharex=True
    )
    curves = (
        ("dried", "Freeze-dried cores", "#00776f", "-", "o"),
        ("compact", "Re-compacted cores", "#ab4d26", "--", "s"),
    )
    for ax, field, ylabel, limits, ticks in [
        (
            axes[0],
            "mass",
            "Suspended ice (mg m⁻³)",
            (0.0003, 0.8),
            [0.001, 0.01, 0.1, 0.5],
        ),
        (
            axes[1],
            "removed",
            "Direct 804 nm light removed (%)",
            (0.003, 3.5),
            [0.01, 0.1, 1],
        ),
    ]:
        ax.axvspan(shaded_start, shaded_end, color="#e6e2cb", alpha=0.8, lw=0)
        for key, label, color, style, marker in curves:
            series = data[key]
            ax.plot(
                series["time_min"],
                series[field],
                color=color,
                ls=style,
                lw=2.1,
                label=label,
            )
            snapshot = series["time_min"].index(15)
            ax.plot(15, series[field][snapshot], marker, color=color, ms=5.5)
        ax.set(
            xlim=(0, 20),
            ylim=limits,
            yscale="log",
            xlabel="Dry mixing time (min)",
            ylabel=ylabel,
        )
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:g}")
        )
        ax.grid(axis="y", which="major", lw=0.7, color="#b9c2c5", alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    if output is None:
        plt.show()
    else:
        fig.savefig(output, dpi=170, bbox_inches="tight")
        plt.close(fig)


def run_example(archive=None, output=None):
    """Use a caller-provided archive, a local download or the repository copy."""
    if archive is None:
        archive = Path("figure-data.zip")
        if not archive.is_file():
            root = Path(__file__).resolve().parents[4]
            archive = (
                root / "website/public/study-data/wagner-cirrus/figure-data.zip"
            )
    report = read_pulse(archive)
    plot_results(report, output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, help="Path to figure-data.zip")
    parser.add_argument(
        "--output", type=Path, help="Save the figure to this path"
    )
    options = parser.parse_args()
    run_example(options.data, options.output)

# %% [markdown]
# *Figure 1. In the shaded interval the freeze-dried population contains less
# suspended ice but still removes more light from the direct beam. Its greater
# projected area per gram persists as the small crystals sublimate. At the
# 15-minute markers it contains 0.025 mg m⁻³ versus 0.045 mg m⁻³, while it
# removes 0.169% versus 0.060% of the beam.*
#
# For this prescribed pulse the optical ordering changes about five minutes
# after the mass ordering. To determine whether a different cloud crosses
# earlier, the simulation needs its initial size distribution and the
# humidity and duration of its encounter with dry air. The light removed
# from this direct beam includes scattering into other directions.
