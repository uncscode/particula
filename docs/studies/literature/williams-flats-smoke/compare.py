# %% [markdown]
# # Compare wildfire smoke before and after heating
#
# Two fits can reproduce the fraction of smoke left after heating yet disagree
# on how that material formed. This example compares the elemental ratios,
# heater responses and optical size spectra measured on the FIREX-AQ flights
# of 7 August 2019 (fresh smoke) and 8 August (aged smoke).
#
# The three model series are Particula fits to the same fire. The fit that
# withholds the measured organic hydrogen-to-carbon ratio (H:C) represents
# six source volatility bins with oxygenated C₈H₁₀ surrogates. Both fits
# that include H:C also allow a C₈H₁₆O₄ source surrogate. One lets that
# material oxidize in particles to C₈H₁₄O₆.
#
# To redraw the figures on CPU, place the study's replay.zip beside this
# script. The first cell reads two small tables of flight medians and refit
# intervals. Each table labels the fresh flight as day 7 and the aged flight
# as day 8. [Study and replay download](index.md) · [Model and instrument methods](methods.md)

# %%
import csv
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np


def locate_replay():
    """Locate the data in a checkout or extracted example download."""
    relative = Path("website/public/study-data/williams-flats-smoke/replay.zip")
    here = Path(globals().get("__file__", ".")).resolve().parent
    for start in (Path.cwd(), here):
        for parent in (start, *start.parents):
            for candidate in (parent / relative, parent / "replay.zip"):
                if candidate.is_file():
                    return candidate
    raise FileNotFoundError("Place replay.zip beside compare.py.")


def read_rows(archive, member):
    with archive.open(member) as stream:
        return list(csv.DictReader(TextIOWrapper(stream, encoding="utf-8")))


with ZipFile(locate_replay()) as archive:
    composition = read_rows(archive, "composition.csv")
    spreads = read_rows(archive, "aging-chemistry/rich-family/ox-intervals.csv")


# %% [markdown]
# The hot instrument measured the fraction of dry optical volume that remained.
# Compare the aged observation with the paired refits that allow particle
# oxidation of C₈H₁₆O₄. Both calibrations use measured aged meteorology.
# Only the fit to both flights uses the aged response during calibration.

# %%
measured = next(
    float(row["median"])
    for row in composition
    if row["series"] == "Aircraft"
    and row["day"] == "8"
    and row["metric"] == "vfr"
)
print(f"Aged aircraft hot fraction: {measured:.3f}")
for row in spreads:
    if row["metric"] == "vfr" and row["day"] == "8":
        print(
            f"{row['design']} training: {float(row['0.5']):.3f} "
            f"({float(row['0.1']):.3f}–{float(row['0.9']):.3f})"
        )


# %% [markdown]
# The joint calibration gives an aged hot fraction of 0.197 (0.189–0.211),
# compared with 0.294 (0.251–0.357) when only the fresh responses enter the
# fit. Plot the hot fraction alongside the warm mass fraction, H:C and O:C
# to see which measurements distinguish the three joint fits.


# %%
def plot_comparison(rows):
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.9), layout="constrained")
    channels = {
        "hc": "Organic H:C",
        "oc": "Organic O:C",
        "vfr": "350 °C optical volume remaining",
        "mfr": "40 °C organic mass remaining",
    }
    series = [
        ("Aircraft", "x", "#252828"),
        ("H:C withheld", "s", "#6e647a"),
        ("H:C fitted", "^", "#af5028"),
        ("H:C fitted + particle oxidation", "o", "#12676e"),
    ]
    for ax, (channel, title) in zip(axes.flat, channels.items(), strict=True):
        for offset, (label, marker, color) in zip(
            [-0.18, -0.06, 0.06, 0.18], series, strict=True
        ):
            selected = sorted(
                (
                    r
                    for r in rows
                    if r["metric"] == channel and r["series"] == label
                ),
                key=lambda r: r["day"],
            )
            low, median, high = np.array(
                [
                    [float(r[key]) for key in ("low", "median", "high")]
                    for r in selected
                ]
            ).T
            ax.errorbar(
                np.arange(2) + offset,
                median,
                yerr=[median - low, high - median],
                marker=marker,
                linestyle="none" if label == "Aircraft" else ":",
                color=color,
                label=label,
                capsize=3,
                lw=1.2,
                markersize=5,
            )
        ax.set(xticks=[0, 1], xticklabels=["Fresh", "Aged"], xlim=(-0.38, 1.38))
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        title="FIREX-AQ measurements and Particula fits",
        loc="outside upper center",
        ncols=2,
        frameon=False,
        fontsize=9,
    )
    return fig


figure = plot_comparison(composition)
plt.show()

# %% [markdown]
# *Elemental ratios and heater fractions in fresh and aged smoke. Crosses
# and bars show aircraft medians and quartiles. Colored symbols and bars
# show medians and 10th–90th percentiles across model refits. Dotted lines
# connect the two endpoints.*
#
# The aged heater fractions cluster close together. H:C separates the fits.
# The six-bin organic mixture has at most 1.25 hydrogen atoms per carbon
# atom. Allowing a hydrogen-rich source brings aged H:C much closer to the
# aircraft median of 1.69.


# %% [markdown]
# ## Six optical bands used for fitting
#
# Each measurement is a background-subtracted volume per ppbv of excess CO,
# integrated over one optical diameter band. Divide by the band's width in
# log₁₀ diameter to compare volume density across bands. The plotted edges
# span the channels whose centers fall in each nominal group. Compare
# observations and nominal predictions for the same flight windows.

# %%
with ZipFile(locate_replay()) as archive:
    spectra = read_rows(archive, "size-distribution.csv")

fig, axes = plt.subplots(
    2, 2, figsize=(8, 5.6), sharex=True, sharey=True, layout="constrained"
)
for column, (day, age) in enumerate([("7", "Fresh"), ("8", "Aged")]):
    for row, (channel, inlet) in enumerate(
        [("cold_v", "Dry"), ("hot_v", "350 °C")]
    ):
        ax = axes[row, column]
        selected = [
            s for s in spectra if s["day"] == day and s["channel"] == channel
        ]
        selected.sort(key=lambda s: float(s["lower_nm"]))

        values = {
            key: np.array([float(sample[key]) for sample in selected])
            for key in (
                "lower_nm",
                "upper_nm",
                "aircraft",
                "aircraft_p25",
                "aircraft_p75",
                "bulk",
                "size",
                "oxidation",
            )
        }

        lower, upper = values["lower_nm"], values["upper_nm"]
        width = np.log10(upper / lower)
        center = np.sqrt(lower * upper)
        observed = values["aircraft"] / width
        ax.errorbar(
            center,
            observed,
            yerr=[
                observed - values["aircraft_p25"] / width,
                values["aircraft_p75"] / width - observed,
            ],
            label="Aircraft",
            fmt="o",
            markersize=4.5,
            color="#21292c",
            capsize=3,
            zorder=5,
        )
        for key, label, color, style in [
            ("bulk", "H:C withheld (bulk fit)", "#925b2e", "--"),
            ("size", "H:C withheld (size-constrained fit)", "#716389", ":"),
            ("oxidation", "H:C fitted + particle oxidation", "#006e70", "-"),
        ]:
            ax.stairs(
                values[key] / width,
                np.append(lower, upper[-1]),
                baseline=None,
                label=label,
                color=color,
                linestyle=style,
                lw=1.8,
            )
        ax.set(xscale="log", yscale="log", xlim=(93, 1080))
        ax.set_title(f"{age} · {inlet}", loc="left", fontsize=11)
        ax.set_xticks(
            [100, 200, 500, 1000], labels=["100", "200", "500", "1000"]
        )
        ax.tick_params(axis="x", which="minor", labelbottom=False)
        ax.grid(axis="y", which="major", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
fig.supxlabel("Optical particle diameter (nm)", fontsize=11)
fig.supylabel("dV/dlog₁₀D per excess CO (µm³ cm⁻³ ppbv⁻¹)", fontsize=11)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="outside upper center",
    ncols=2,
    frameon=False,
    fontsize=9,
)
plt.show()

# %% [markdown]
# *Six optical bands used in calibration. Aircraft symbols show the median
# and quartiles across windows. Steps show three nominal Particula predictions.
# Each row shares the optical diameter and volume-density scales.*
#
# The dry bulk fit puts excess aged volume in the large-particle tail.
# After heating, both size-constrained fits undershoot the measurement in the
# fifth band. Its nominal center-selection interval is 460–680 nm and its
# plotted channel edges are 450–666 nm.
#
# | Aged smoke, Particula fits with H:C withheld | Aircraft | Bulk fit | Size-constrained fit |
# | --- | ---: | ---: | ---: |
# | Dry fifth-band volume (µm³ cm⁻³ ppbv⁻¹ excess CO) | 0.0088 | 0.1226 | 0.0198 |
# | Gross vapor uptake (µg per standard m³ per ppbv excess CO) | — | 0.162 | 0.074 |
# | Gross evaporation (same units) | — | 0.122 | 0.066 |
#
# The dry fifth-band prediction falls from fourteen times the measurement to
# about twice the measurement. Uptake and evaporation accumulate positive
# and negative transfers separately over species, sizes and time.

# %% [markdown]
# ## All 48 aircraft size channels
#
# The aircraft records number by optical diameter. For each channel, multiply
# its background-subtracted number per excess CO by the volume of a sphere at
# the calibrated midpoint, then divide by the channel width in log10 diameter.
# Apply that same measurement to the simulated particle counts. The model
# starts with 48 optical sizes and two counter-constrained smaller sizes.
# The saved summaries below retain the measured spread between windows and
# the modeled spread across 32 paired fits.
# This replay fits H:C and includes oxidation of particle-phase C₈H₁₆O₄.

# %%
with ZipFile(locate_replay()) as archive:
    native = read_rows(archive, "native-reference.csv")
    ensemble = read_rows(archive, "native-ensemble.csv")


def spectrum_key(record):
    return (record["day"], record["inlet"], float(record["d_um"]))


intervals = {spectrum_key(record): record for record in ensemble}
if set(intervals) != {spectrum_key(record) for record in native}:
    raise ValueError("Aircraft channels and model intervals must match.")

fig, axes = plt.subplots(
    2, 2, figsize=(8.1, 5.7), sharex=True, sharey="row", layout="constrained"
)
for column, (day, age) in enumerate([("7", "Fresh"), ("8", "Aged")]):
    for row, inlet in enumerate(["Dry", "Heated"]):
        ax = axes[row, column]
        records = sorted(
            (s for s in native if s["day"] == day and s["inlet"] == inlet),
            key=spectrum_key,
        )
        if len(records) != 48:
            raise ValueError("Expected all 48 LAS channels in each spectrum.")
        x = np.array([float(s["d_um"]) * 1000 for s in records])
        obs, lo, hi, fitted = np.array(
            [
                [float(s[k]) for k in ("aircraft", "q25", "q75", "native")]
                for s in records
            ]
        ).T
        p10, p90 = np.array(
            [
                [float(intervals[spectrum_key(s)][k]) for k in ("p10", "p90")]
                for s in records
            ]
        ).T
        ax.fill_between(
            x,
            p10,
            p90,
            color="#7eb8b2",
            alpha=0.47,
            label="Particula 10th–90th percentiles",
        )
        ax.plot(
            x,
            fitted,
            color="#006a6e",
            lw=1.8,
            label="H:C fitted + particle oxidation",
        )
        ax.errorbar(
            x,
            obs,
            yerr=[obs - lo, hi - obs],
            fmt="o",
            ms=2.8,
            color="#242832",
            ecolor="#727983",
            elinewidth=0.85,
            label="Aircraft median and quartiles",
        )
        ax.set_title(
            f"{age} · {'Dry' if inlet == 'Dry' else '350 °C'}",
            loc="left",
            fontsize=11,
        )
        ax.set_xscale("log")
        ax.set_xlim(94, 1070)
        ax.set_xticks(
            [100, 200, 300, 500, 1000],
            labels=["100", "200", "300", "500", "1000"],
        )
        ax.tick_params(axis="x", which="minor", labelbottom=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
for ax in axes[:, 0]:
    ax.set_ylim(bottom=0)

fig.supxlabel("Optical particle diameter (nm)", fontsize=11)
fig.supylabel("dV/dlog₁₀D per excess CO (µm³ cm⁻³ ppbv⁻¹)", fontsize=11)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="outside upper center",
    ncols=3,
    frameon=False,
    fontsize=8,
)
plt.show()

# %% [markdown]
# *Native optical spectra for both flights and inlets. Symbols and bars show
# the aircraft median and quartiles in each channel. Lines show the nominal
# fit, and shading spans the middle 80% of modeled medians across refits.*
#
# The aged dry spectrum peaks at 435 nm in the aircraft data and 394 nm in
# the nominal fit. The aged heated peaks are 266 and 230 nm, respectively.
# Both discrepancies persist when each aged block is omitted in turn from
# the observed median. For another plume, comparing these two spectra at
# matched organic loading would test whether a fit to the integrated heater
# fraction also places the surviving volume in the measured size channels.
