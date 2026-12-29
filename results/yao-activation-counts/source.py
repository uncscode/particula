# %% [markdown]
# # How does the droplet definition change the nitrate comparison?
#
# Compare the two simulated nitrate histories with sulfate alone at
# 1.8 m/s. The histories agree in equilibrium cloud condensation nuclei
# (CCN) at 0.02% supersaturation. Do they also agree on how many particles
# grow past their individual critical diameters?
#
# Extract the download before running. Read the table once and select a
# single row per history so every difference uses the same updraft.

# %%
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl


def read_cases(member):
    """Read the paired ascents from a checkout or extracted example."""
    relative = Path("website/public/study-data/yao-activation/figure-data.zip")
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for directory in (start, *start.parents):
            if (directory / relative).is_file():
                with ZipFile(directory / relative) as archive:
                    with archive.open(member) as stream:
                        return pl.read_csv(stream).filter(w=1.8)
    raise FileNotFoundError("Extract the example ZIP before running.")


cases = read_cases("responses.csv")
control, fixed, feedback, slow = [
    cases.row(by_predicate=pl.col("case") == name, named=True)
    for name in ("sulfate", "fixed", "feedback", "slow")
]
for case in (fixed, feedback, slow):
    np.testing.assert_allclose(case["nitrate"], 28.1)
    print(
        case["case"],
        f"CCN/cm³ at 0.02% and 0.08%: {case['c0.02']:.0f}, {case['c0.08']:.0f}",
    )
np.testing.assert_allclose(fixed["c0.02"], feedback["c0.02"])

# %% [markdown]
# Subtract the sulfate count at each height before rounding. The wet
# cutoff counts every particle over 2 µm. The critical diameter depends
# on each particle's dry size and composition and on local temperature.
# Read across each row to see whether the two histories agree in sign.

# %%
print("Change from sulfate alone (cm⁻³)    Fixed    Feedback")
for label, key in [
    ("100 m, wet >2 µm", "nd"),
    ("100 m, above critical diameter", "crit"),
    ("200 m, wet >2 µm", "ndend"),
    ("200 m, above critical diameter", "critend"),
]:
    changes = [case[key] - control[key] for case in (fixed, feedback)]
    print(f"{label:<34}{changes[0]:+7.0f}{changes[1]:+12.0f}")

# %% [markdown]
# ## Why height matters
#
# At 100 m both histories reduce the count above critical diameter,
# even though the wet counts move in opposite directions. At 200 m the
# histories disagree under both definitions.
# Compare the printed differences with the [study](index.md).
#
# ![The two wet counts change in opposite directions at both heights. Both critical counts fall at 100 m.](../../../images/yao-activation/heights.webp)


# %% [markdown]
# ## Which wet sizes account for the difference?
#
# Subtract the count above 3 µm from the count above 2 µm. Add the
# resulting band back to the larger particles to check the net change.
# The final column shows what happens at an even larger cutoff.

# %%
print("Particles/cm³ at 100 m       (2, 3] µm      >3 µm      >5 µm")
for case in (control, fixed, feedback):
    band = case["nd"] - case["n3"]
    if band < -1e-8 or case["n3"] < case["n5"]:
        raise ValueError("Wet counts should decrease with increasing cutoff")
    np.testing.assert_allclose(
        band - (control["nd"] - control["n3"]) + (case["n3"] - control["n3"]),
        case["nd"] - control["nd"],
        atol=1e-8,
    )
    print(f"{case['case']:<28}{band:10.0f}{case['n3']:11.0f}{case['n5']:11.0f}")

# %% [markdown]
# ## How much counting error would erase the separation?
#
# Let each counter setting vary independently by 5% around 0.08%.
# Compare the nearest endpoints, then allow the same absolute counting
# error on each side. A positive gap closes at half its width.


# %%
def signed_gap(left, right):
    """Return the gap or the negative width of the interval intersection."""
    return max(left["c0.076"], right["c0.076"]) - min(
        left["c0.084"], right["c0.084"]
    )


for case in (feedback, slow):
    gap = max(signed_gap(fixed, case), 0)
    print(f"{case['case']}: gap {gap:.2f} cm⁻³, half-width {gap / 2:.2f} cm⁻³")

# %% [markdown]
# ## Does the second setting still help after evaporation?
#
# Compare each alternative with baseline feedback. Keep the first
# cloud fixed within each history and vary the fraction of salt that
# survives. Negative gaps give the width of the overlap with the
# baseline range at 0.08%. Positive gaps indicate separation.

# %%
partial = read_cases("retention.csv")
print("Nitrate   History      CCN at 0.02%   Wet change    Gap at 0.08%")
print("µg/m³                   (cm⁻³)        (cm⁻³)         (cm⁻³)")
for dose in (2.81, 14.05):
    group = partial.filter((pl.col("nitrate") - dose).abs() < 1e-8)
    base = group.row(by_predicate=pl.col("case") == "feedback", named=True)
    for name in ("feedback", "fixed", "slow"):
        row = group.row(by_predicate=pl.col("case") == name, named=True)
        np.testing.assert_allclose(row["c0.02"], base["c0.02"])
        separation = (
            "reference"
            if name == "feedback"
            else f"{signed_gap(row, base):+.1f}"
        )
        print(
            f"{dose:5.2f}     {name:<10}{row['c0.02']:9.0f}"
            f"{row['nd'] - control['nd']:+14.0f}{separation:>16}"
        )

# %% [markdown]
# At 10% retention, the intervals overlap even though the wet changes
# have opposite signs. At half retention both alternatives separate
# from baseline feedback. Try replacing the wet count `nd` with `crit`
# in both terms of the subtraction to test sensitivity to the definition.
