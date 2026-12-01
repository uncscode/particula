# %% [markdown]
# # Replay the measured Raman changes and carrier-gas switch
#
# Could a shrinking droplet change its Raman spectrum even when its chemical
# composition stays fixed? From 64 to 82 minutes, Angle and Grassian’s two bands
# of protonated glycine changed relative to each other. The droplet optics can
# reproduce that change. Here we check three other ratios against the same
# optical prediction, then compare two simulated outcomes of switching to gas
# with less ammonia. The simulated switch is a proposed experimental control.
# [Angle and Grassian](https://doi.org/10.1039/D2SC06994F)
#
# ## Read the peak fits and the modeled responses
#
# The example runs on CPU with NumPy and Matplotlib. The bundled CSV files
# contain the measured peak fits and precomputed simulation folds. The optical
# and chemical calculations that produced those folds are described in the
# [study](index.md). In a source checkout the example finds its data under
# the website folder. For a standalone run, place the data archive beside the
# script. [Download the four input tables](../../../../website/public/study-data/angle-glycine/raman-signals.zip)

# %%
import csv
import hashlib
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np


def read_inputs():
    """Read and verify the four tables in the study data download."""
    name = "raman-signals.zip"
    location = Path("website/public/study-data/angle-glycine") / name
    script_dir = Path(globals().get("__file__", ".")).resolve().parent
    candidates = (script_dir / name, Path.cwd() / name)
    checkout_files = (
        parent / location
        for start in (Path.cwd(), script_dir)
        for parent in (start, *start.parents)
    )
    for candidate in (*candidates, *checkout_files):
        if candidate.is_file():
            break
    else:
        raise FileNotFoundError(f"Place {name} beside raman_replay.py")

    with ZipFile(candidate) as archive:
        tables = {}
        for line in archive.read("SHA256SUMS").decode().splitlines():
            expected, member = line.split("  ", maxsplit=1)
            data = archive.read(member)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Study input checksum differs for {member}")
            tables[member] = list(csv.DictReader(StringIO(data.decode())))
    return tables


tables = read_inputs()

# %% [markdown]
# ## Calculate the four measured changes
#
# Each spectrum supplies five fitted peak heights. The 878 cm⁻¹ band measures
# glycinium and the 898 cm⁻¹ band measures its zwitterion. The glycine
# calibration gives these different responses per molecule, so the total
# glycine proxy adds the zwitterion height to the glycinium height divided by
# 1.15664. The carbonyl band at 1740 cm⁻¹ belongs to the same glycinium ion
# as the 878 cm⁻¹ band. Using ratios removes a scale factor common to all bands.


# %%
def band_ratios(row):
    """Return the four Raman ratios reconstructed from fitted peak heights."""
    cation = float(row["cation"])
    zwitterion = float(row["zwitterion"])
    glycine = zwitterion + cation / 1.15664
    return np.array(
        [
            float(row["sulfate"]) / glycine,
            float(row["nitrate"]) / glycine,
            cation / zwitterion,
            float(row["carbonyl"]) / cation,
        ]
    )


spectra = {
    float(row["minute"]): row
    for row in tables["observed.csv"]
    if row["series"] == "Fig4a"
}
measured_fold = band_ratios(spectra[82]) / band_ratios(spectra[64])
names = ["Sulfate / glycine", "Nitrate / glycine", "878 / 898", "1740 / 878"]
for label, fold in zip(names, measured_fold, strict=True):
    print(f"{label}: {100 * (fold - 1):+.1f}% from 64 to 82 minutes")

# %% [markdown]
# ## Compare a fixed chemical composition with the same droplet
#
# Select the central optical solution. The radius and refractive index at each
# time come from the narrow resonance positions; five peak strengths were
# calibrated at minute 64 and held fixed. The loss parameter sets an assumed
# effective resonance width and both radii use their fitted values. Each table
# entry is already the late-to-early ratio. Subtracting one gives the
# fractional change displayed below. [Optical analysis](optics.md)

# %%
central = [
    row
    for row in tables["paired_forecasts.csv"]
    if row["state82"] == "refined"
    and int(row["rank64"]) == 1
    and row["law"] == "shell"
    and float(row["loss"]) == 0.0003
    and float(row["offset64_nm"]) == 0
    and float(row["offset82_nm"]) == 0
]
assert len(central) == 1
columns = (
    "sulfate_over_g",
    "nitrate_over_g",
    "cation_over_z",
    "carbonyl_over_cation",
)
optical_fold = np.array([float(central[0][key]) for key in columns])
fig, ax = plt.subplots(figsize=(6.6, 3.0), layout="constrained")
rows = np.arange(len(names))
ax.axvline(0, color="0.5", linewidth=1)
ax.scatter(
    100 * (measured_fold - 1),
    rows - 0.12,
    label="Measured",
    color="#24343e",
    s=47,
)
ax.scatter(
    100 * (optical_fold - 1),
    rows + 0.12,
    label="Fixed composition",
    color="#16748c",
    marker="s",
    s=42,
)
ax.set(
    yticks=rows, yticklabels=names, xlabel="Change from 64 to 82 minutes (%)"
)
ax.invert_yaxis()
ax.spines[["top", "right"]].set_visible(False)
ax.legend(
    frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2
)
plt.show()

# %% [markdown]
# *Two peaks from the same glycinium ion change by −22.9% relative to each
# other, close to the central optical prediction of −22.7%. The sulfate and
# 878/898 changes have opposite signs to their fixed-composition predictions.*
#
# ## Would an ammonia scrubber change the glycine response?
#
# Compare a simulated gas switch at minute 64 with its own bypass in the
# same optical geometry. The example assumes 90% upstream ammonia removal,
# a 25% downstream contribution and a three-minute flushing time. The two
# uptake laws allow a constant capacity for ammonia uptake or a finite pool
# of available protons. Both use the same untreated endpoint. We compute the
# paired contrast from the switch and bypass folds and check it against the
# contrast saved by the forward model. A difference of 22 percentage points
# would change a 32% fall into a 10% fall.

# %%
cases = {
    "Base + response": "base and glycine response",
    "Base + peptide": "base and diglycine",
    "Acid + response": "acid export and glycine response",
    "Acid + peptide": "acid export and diglycine",
}
bypass = {
    row["model"]: float(row["cation_over_z"])
    for row in tables["uptake-cases.csv"]
    if float(row["uptake_fraction"]) == 1
}
contrasts = {model: [] for model in cases}
for row in tables["switch-cases.csv"]:
    if (
        row["model"] in cases
        and float(row["removal"]) == 0.9
        and float(row["downstream"]) == 0.25
        and float(row["flush_min"]) == 3
        and float(row["delay_min"]) == 0
        and float(row["endpoint_offset_nm"]) == 0
    ):
        name = row["model"]
        baseline = bypass[cases[name]]
        contrast = 100 * (float(row["cation_over_z"]) - baseline)
        np.testing.assert_allclose(
            contrast, float(row["paired_cation_pp"]), atol=1e-6
        )
        contrasts[name].append(contrast)

for name, values in contrasts.items():
    assert len(values) == 2
    print(f"{name}: {min(values):+.1f} to {max(values):+.1f} percentage points")

# %% [markdown]
# At matched optical geometry the two ammonia scenarios give a 22–25
# percentage-point contrast. The acid-export scenarios give zero because
# their fitted ammonia uptake is zero and the switch holds acid export fixed.
# The calculation shows which comparison to make in a replicate experiment.
# A bypass-to-bypass switch and measurements of resonance positions and
# widths would set the size of an apparent change produced by the instrument.
# [Gas-switch and spectral controls](raman-tests.md)
