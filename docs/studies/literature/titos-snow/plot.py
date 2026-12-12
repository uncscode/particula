# %% [markdown]
# # How viewing angle and solar angle change the snow comparison
#
# Recalculate the green-light sign threshold from the measured optical
# coefficients, then compare aircraft and tower observations with saved
# Particula simulations. The original transport ran on CUDA. Reading the
# results and rebuilding the figures only needs a CPU.

# %%
import argparse
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import PercentFormatter

# %% [markdown]
# ## The measured snow brightness clears the green threshold on eight dates
#
# Apply the scattering and backscattering enhancements separately. Convert
# absorption from 530 to 550 nm using its measured wavelength exponent.
# Solve the zero of the forcing term in Titos et al. (2021), equations 7–9.
# Compare this threshold with the annual Arctic value and with the daily
# broadband snow ratio used as a proxy for green light.


# %%
def thresholds(daily):
    """Return the albedo where the 550 nm forcing changes sign at 85% RH."""
    scattering = daily["BsG0"] * daily["f85dry_G"]
    fraction = daily["BbsG0"] * daily["fb85dry_G"] / scattering
    beta = 0.0817 + 1.8495 * fraction - 2.9682 * fraction**2
    absorption = daily["BaG0"] * (550 / 530) ** (-daily["expA_bg0"])
    ratio = absorption / (scattering * beta)
    critical = 1 / (1 + ratio + np.sqrt(ratio * (ratio + 2)))
    np.testing.assert_allclose((1 - critical) ** 2, 2 * critical * ratio)
    return critical


def read_results(path):
    """Check the reference and compare cases with matched spectral albedo."""
    with ZipFile(path) as archive:

        def table(name):
            with archive.open(f"figures/{name}.csv") as stream:
                return pl.read_csv(stream)

        daily = table("daily")
        critical = thresholds(daily)
        print(f"Cooling over 0.65: {(critical > 0.65).sum()} of {len(daily)}")
        print(
            f"Warming over snow proxy: {(daily['albedo'] > critical).sum()} of {len(daily)}"
        )
        beam = table("beam")
        flux = beam.pivot(index="limit", on="boundary", values="forcing").sort(
            "limit"
        )
        gain = flux["angular"] - flux["matched_spectrum"]
        print("Shift in net downward shortwave flux (W/m²)")
        for limit, change in zip(flux["limit"], gain, strict=True):
            print(f"{limit}    {change:.3f}")
        flight = table("angles")
        keys = ["id", "band"]
        channels = ["observed", "cap78", "cap85"]
        near = flight.filter(lo=0).select(*keys, *channels)
        flight = flight.join(
            near,
            on=keys,
            how="left",
            validate="m:1",
            suffix="_near",
            maintain_order="left",
        ).with_columns(
            (pl.col(key) / pl.col(key + "_near") - 1).alias(key + "_change")
            for key in channels
        )
        return flight, table("sweep"), table("towers")


# %% [markdown]
# ## The aircraft saw the largest directional increase at 1,032 nm
#
# Each point averages four circles on one flight. The vertical bars span the
# circles. A direction-independent surface gives a horizontal line at zero.
# The two angular limits give nearly identical curves at these viewing angles.


# %%
INK = "#243E43"
TEAL = "#135963"
RUST = "#A44D21"


def prepare(ax):
    """Use a light horizontal grid and a common reference at zero."""
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DBE4E4", lw=0.7)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#9DACAE")
    ax.tick_params(length=0, pad=5, colors=INK)


def aircraft(flight):
    """Compare azimuth-mean brightness relative to the near-nadir band."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 4.25), sharey=True)
    bands = flight.sort("band").group_by("band", maintain_order=True)
    for ax, ((band,), data) in zip(axes, bands, strict=True):
        prepare(ax)
        groups = (
            data.group_by("lo")
            .agg(
                pl.col("hi").first(),
                pl.col(
                    "observed_change", "cap78_change", "cap85_change"
                ).mean(),
                low=pl.col("observed_change").min(),
                high=pl.col("observed_change").max(),
            )
            .sort("lo")
        )
        x = (groups["lo"] + groups["hi"]) / 2
        y = groups["observed_change"]
        ax.axhline(0, color=INK, ls="--", lw=1.4, label="Isotropic")
        for cap, style in [(78, "-"), (85, ":")]:
            ax.plot(
                x,
                groups[f"cap{cap}_change"],
                color=RUST,
                lw=2,
                ls=style,
                label=f"Angular, {cap}°",
            )
        ax.errorbar(
            x,
            y,
            yerr=[
                y - groups["low"],
                groups["high"] - y,
            ],
            color=TEAL,
            fmt="o",
            capsize=3,
            ms=6,
            label="Aircraft",
            zorder=4,
        )
        ax.set_title(f"{band:,} nm", loc="left", weight="bold", color=INK)
        ax.set(xticks=[5, 25, 45, 60, 70], ylim=(-0.025, 0.445))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.text(
            66,
            y[-1] + (0.057 if band == 873 else 0.035),
            f"+{y[-1]:.1%}",
            ha="right",
            color=TEAL,
            weight="bold",
        )
    axes[0].set_ylabel("Change from near-nadir reflectance")
    fig.supxlabel("Viewing angle from nadir (degrees)", y=0.04, fontsize=11)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        frameon=False,
        ncol=4,
    )
    fig.subplots_adjust(
        left=0.1, right=0.98, top=0.78, bottom=0.18, wspace=0.16
    )
    return fig


# %% [markdown]
# ## The angle limit changes the sign when the Sun is low
#
# Keep the 28 March column and the Barrow brightness adjustment. Compare
# the aerosol effect with each angular limit and its isotropic control.
# The control keeps the spectrum established at 68.03°. The right panel
# changes the satellite footprint at that same reference solar angle.


# %%
def column(sweep):
    """Show the solar-angle response and the footprint sensitivity."""
    center = sweep.filter(pixel="r+0c+0")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9, 4.45), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    for ax in [left, right]:
        prepare(ax)
        ax.axhline(0, color=INK, lw=1)
    for cap, style, marker in [(78, "-", "o"), (85, "--", "s")]:
        g = center.filter(cap=cap).sort("zenith")
        left.plot(
            g["zenith"],
            g["F_angular"],
            color=TEAL,
            ls=style,
            lw=2.2,
            marker=marker,
            ms=3.7,
            label=f"Angular, {cap}°",
        )
        left.plot(
            g["zenith"],
            g["F_fixed"],
            color=RUST,
            lw=1.8,
            ls=style,
            label=f"Isotropic, {cap}°",
        )
        pixels = ["r+0c+0", "r+0c-1", "r+0c+1", "r+1c-1", "mean"]
        test = sweep.filter(pl.col("zenith").is_between(68.02, 68.04), cap=cap)
        test = pl.DataFrame({"pixel": pixels}).join(
            test, on="pixel", how="inner", validate="1:1", maintain_order="left"
        )
        right.scatter(
            np.arange(5) + (-0.08 if cap == 78 else 0.08),
            test["F_angular"] - test["F_fixed"],
            c=TEAL,
            marker=marker,
            s=48,
            label=f"{cap}° limit",
        )
    left.set(
        title="Station cell",
        xlabel="Solar zenith angle (degrees)",
        ylabel="Aerosol effect (W m⁻²)",
        xticks=[68, 72, 76, 80, 84],
        ylim=(-2.05, 0.78),
    )
    left.legend(loc="lower left", frameon=False, fontsize=9)
    right.set(
        title="Same solar zenith (68°)",
        ylabel="Angular minus isotropic (W m⁻²)",
        ylim=(-0.055, 0.56),
        xlim=(-0.5, 4.5),
    )
    right.set_xticks(
        range(5),
        ["Site", "West", "East", "South*", "Mean"],
        rotation=30,
        ha="right",
    )
    right.legend(frameon=False, fontsize=9)
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.87, bottom=0.21, wspace=0.35
    )
    return fig


# %% [markdown]
# ## The tower ranking depends on the incident-light measurement
#
# Recalculate absolute errors from the mean change on each April day.
# Each point is one date. A thick bar marks the mean absolute error.
# Compare the global sensor with the sum of projected direct and diffuse
# irradiance. The two panels share weather on overlapping dates.


# %%
def towers(days):
    """Compare the 78° cases with the same dates and flux denominators."""
    data = days.filter(cap=78)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, (site, title) in zip(
        axes, [("BAR", "BSRN Barrow"), ("C1", "ARM C1")], strict=True
    ):
        prepare(ax)
        for x, method in enumerate(["global", "sum"]):
            g = data.filter(method=method, site=site)
            for model, dx, color, mark in [
                ("angular", -0.13, TEAL, "o"),
                ("fixed", 0.13, RUST, "s"),
            ]:
                err = (g["observed"] - g[model]).abs()
                pos = x + dx
                ax.scatter(
                    pos + np.linspace(-0.055, 0.055, len(err)),
                    err,
                    s=32,
                    marker=mark,
                    color=color,
                    alpha=0.78,
                    label=("Angular" if dx < 0 else "Isotropic")
                    if x == 0
                    else None,
                )
                ax.hlines(
                    err.mean(), pos - 0.105, pos + 0.105, color=color, lw=3
                )
        ax.set_xticks([0, 1], ["Global sensor", "Direct + diffuse"])
        ax.set(xlim=(-0.42, 1.42), ylim=(-0.004, 0.11), title=title)
    axes[0].set_ylabel("Absolute error in albedo change")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.1, right=0.98, top=0.78, bottom=0.14, wspace=0.12
    )
    return fig


def run_example(archive=None, output=None):
    """Redraw all figures from the downloaded ZIP or a source checkout."""
    if archive is None:
        archive = Path("analysis.zip")
        if not archive.exists():
            archive = (
                Path(__file__).resolve().parents[4]
                / "website/public/study-data/titos-snow/analysis.zip"
            )
    flight, sweep, days = read_results(archive)
    for draw, data in [(aircraft, flight), (column, sweep), (towers, days)]:
        fig = draw(data)
        if output is None:
            plt.show()
        else:
            output.mkdir(exist_ok=True, parents=True)
            fig.savefig(output / f"{draw.__name__}.png", dpi=170)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    run_example(opts.data, opts.output)

# %% [markdown]
# The south cell marked with an asterisk is one grid row south and one
# column west. Its shift is close to zero. The station cell gives the
# largest reduction in simulated cooling. The aircraft detects directional
# reflection, while the tower ranking depends on how incident light was
# measured. A local measurement of both quantities over the same snow
# would test how well the aircraft comparison transfers to the tower.
