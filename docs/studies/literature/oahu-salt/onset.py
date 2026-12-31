# %% [markdown]
# # How early do sea-salt drops reach drizzle size?
#
# Reanalyse the [Oʻahu simulations](index.md) without repeating the
# trajectories. First check the speed of a drop in the [Figure 4
# archive](https://doi.org/10.5281/zenodo.10052135) of Ackerman and
# Nugent. At 1,021 m, a salt core with a dry radius of 12.2 µm has a
# calculated equilibrium wet radius of 48.68 µm. Use Particula to check
# how quickly a sphere of that size settles through the humid air.

# %%
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import particula as pa
import polars as pl
from matplotlib.lines import Line2D


def archive_path():
    """Locate the input in a checkout or an extracted example."""
    starts = [Path.cwd()]
    if "__file__" in globals():
        starts.insert(0, Path(__file__).resolve().parent)
    for start in starts:
        for parent in (start, *start.parents):
            for folder in (".", "website/public/study-data/oahu-salt"):
                path = parent / folder / "source-data.zip"
                if path.is_file():
                    return path
    raise FileNotFoundError("Place source-data.zip beside this example.")


with ZipFile(archive_path()) as archive:
    profile = pl.read_csv(archive.read("plt4_data.csv"))
    arrivals = pl.read_csv(archive.read("arrivals.csv"))
    clouds = pl.read_csv(archive.read("clouds.csv"))

top = profile.filter(pl.col("alts") == 1021).row(0, named=True)
rh = top["rh"] / 100
temp = top["t"] + 273.15
radius = 1.08 * 12.2 * np.cbrt(1.1 + 1 / (1 - rh))
rho = (100 * top["p"] - 0.378 * rh * pa.gas.get_buck_vapor_pressure(temp)) / (
    287.05 * temp
)
speed = float(
    pa.particles.get_particle_settling_velocity_with_drag(
        radius * 1e-6,
        1000 + 1160 * (12.2 / radius) ** 3,
        rho,
        pa.gas.get_dynamic_viscosity(temp),
        1.0,
        drag_model="schiller_naumann_dense",
        tol=1e-11,
    )
)
np.testing.assert_allclose(radius, top["r122um"], atol=1e-5)
np.testing.assert_allclose(speed, top["bd_fallv_122um"], rtol=0.01)
print(f"Archived fall speed {top['bd_fallv_122um']:.3f} m/s")
print(f"Particula fall speed {speed:.3f} m/s at {radius:.2f} µm wet radius")

# %% [markdown]
# ## How many drops are close to drizzle size at cloud entry?
#
# We prescribed a rise to saturation over the final 29 m to 1,050 m.
# The wind codes 22 and 40 mean 0.22 and 0.40 m/s below cloud. Level 0
# means finite uptake from release. Levels 850 and 1021 give the altitudes
# in metres where finite uptake replaces equilibrium. Compare counts
# per initial cubic metre within each wind.

# %%
for wind in (22, 40):
    subset = arrivals.filter(pl.col("wind") == wind).sort("level")
    assert subset["level"].to_list() == [0, 850, 1021]
    full, early, late = subset["wet40"]
    assert abs(early / full - 1) < 0.01
    print(
        f"{wind / 100:.2f} m/s, radius ≥40 µm from release vs last 29 m"
        f"  {full:.3f} vs {late:.3f} per m³ ({100 * (late / full - 1):+.1f}%)"
    )

# %% [markdown]
# ## Does earlier drizzle imply more water?
#
# A cloud reaches the count threshold when it has one drop of wet radius
# at least 50 µm per starting cubic metre, including drops that left at
# that size. Check the liquid budget at 900 seconds. Then pair each cloud
# with the same random seed under the other uptake histories. Resample
# whole pairs to preserve the shared weather and collision draws.

# %%
assert (
    clouds.height
    == clouds.unique(["wind", "mode", "level", "seed"]).height
    == 2160
)
np.testing.assert_allclose(
    clouds["total_mg"].to_numpy(),
    clouds.select(
        pl.sum_horizontal("bottom_mg", "suspended_mg", "collector_mg")
    )
    .to_series()
    .to_numpy(),
    atol=1e-10,
    rtol=0,
)


def paired_change(full, late, indices, relative):
    """Return the mean change and the paired 95% percentile interval."""
    delta = late - full
    point = delta.mean()
    draws = delta[indices].mean(axis=1)
    if relative:
        point = 100 * point / full.mean()
        draws = 100 * draws / full[indices].mean(axis=1)
    return point, *np.percentile(draws, [2.5, 97.5])


changes = {}
for wind in (22, 40):
    for mode, count in [("mix", 32), ("native", 16)]:
        data = clouds.filter(
            (pl.col("wind") == wind) & (pl.col("mode") == mode)
        )
        starts = [
            data.filter(pl.col("level") == h).sort("seed")
            for h in (0, 850, 1021)
        ]
        assert all(
            s["seed"].to_list() == list(range(100, 100 + count)) for s in starts
        )
        indices = np.random.default_rng(32761).integers(
            0, count, (10000, count)
        )
        for field, units in [("onset", "s"), ("total_mg", "%")]:
            full, early, late = [s[field].to_numpy() for s in starts]
            assert np.isfinite(full + early + late).all()
            estimate = paired_change(full, late, indices, field == "total_mg")
            changes[wind, mode, field] = estimate
            point, lo, hi = estimate
            print(
                f"{wind / 100:.2f} m/s {mode} {field}  {point:+.2f} {units} ({lo:+.2f}, {hi:+.2f})"
            )
            if field == "onset":
                assert (late < full).all() and abs(
                    early.mean() - full.mean()
                ) < 1
            elif mode == "native":
                assert lo < 0 < hi

# %% [markdown]
# The timing intervals lie to the left of zero with both collision
# samplers. When Particula matches only occupied positions, the intervals
# for the mass change span zero. The intervals measure variation between
# simulated clouds under the [assumed conditions](methods.md).

# %%
colors = ["#086d76", "#be5627"]
ink = "#122e43"
style = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": ink,
    "axes.labelcolor": ink,
    "xtick.color": ink,
    "ytick.color": ink,
    "axes.spines.left": False,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.spines.bottom": False,
}
with plt.rc_context(style):
    fig, axs = plt.subplots(1, 2, figsize=(11.7, 5.0))
    fig.subplots_adjust(
        left=0.153, right=0.963, top=0.71, bottom=0.255, wspace=0.24
    )
    fig.text(
        0.04,
        0.905,
        "A late start shifts drizzle timing more clearly than water mass",
        weight="bold",
        size=16.5,
    )
    fig.text(
        0.04,
        0.832,
        "Final 29 m of growth compared with growth from release   •   15-minute mixed cloud",
        size=12,
    )
    for ax, field, label, ticks in zip(
        axs,
        ["onset", "total_mg"],
        [
            "Time to one drizzle drop per m³ (s)",
            "Water in drizzle-sized drops (%)",
        ],
        [[-60, -40, -20, 0], [-10, -5, 0, 5, 10]],
    ):
        ax.set_title(label, weight="bold", fontsize=12, pad=11)
        for k, w in enumerate((22, 40)):
            for j, mode in enumerate(["mix", "native"]):
                x, lo, hi = changes[w, mode, field]
                y = 1 - k + (0.155 if j == 0 else -0.155)
                ax.errorbar(
                    x,
                    y,
                    xerr=[[x - lo], [hi - x]],
                    fmt="os"[j],
                    ms=7,
                    capsize=4,
                    elinewidth=2,
                    color=colors[j],
                    zorder=4,
                )
                if field == "onset":
                    ax.text(
                        hi + 2,
                        y,
                        f"{x:.1f} s".replace("-", "−"),
                        va="center",
                        fontsize=10.5,
                        color=colors[j],
                        fontweight="bold",
                    )
        ax.axvline(0, c=ink, linewidth=1)
        ax.axhline(0.5, c="#dce7e8", linewidth=0.8)
        ax.set_yticks(
            [0, 1], ["0.40 m/s", "0.22 m/s"] if field == "onset" else ["", ""]
        )
        ax.set_xticks(ticks)
        ax.set_ylim(-0.42, 1.42)
        ax.grid(axis="x", color="#deebed", linewidth=0.6)
        ax.tick_params(length=0, pad=7)
        ax.set_xlim(
            min(ax.get_xlim()[0], min(ticks) - 2),
            max(ax.get_xlim()[1], max(ticks) + 2),
        )
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=m, lw=1.5, markersize=7, label=name)
            for c, m, name in zip(
                colors,
                "os",
                [
                    "Fixed slots, 32 paired runs",
                    "Particula active slots, 16 paired runs",
                ],
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.094),
        frameon=False,
        ncol=2,
    )
    fig.text(
        0.04,
        0.067,
        "Bars show 95% intervals from resampling cloud runs. Wind labels refer to the climb below cloud.",
        fontsize=10.5,
    )
    fig.text(
        0.04,
        0.022,
        "Drizzle starts at 50 µm wet radius. Counts and mass include exported drops per initial cubic metre.",
        fontsize=10.5,
    )
    if plt.get_backend().lower() == "agg":
        fig.savefig("drizzle.png", dpi=160)
    else:
        plt.show()
