# %% [markdown]
# # How much size selectivity survives a change in cloud conditions?
#
# Why would a cloud that removes more particles leave a smaller difference
# between sizes? Compare [four simulated clouds](index.md) using saved
# results. In each case we counted droplets at least 3 µm across at the
# end of a 300 m ascent as activated and removed 70% of them. The
# [reproduction guide](reproduce.md) explains how to repeat the ascents.
#
# Read the fractions activated in each dry size band. Use the block number
# to pair each simulation with its virtual aircraft test. The selected
# detector uses the particle spectrum and a dry volume measurement with
# 5% log scatter. Its nominal sizing offsets range from −2% to +2%.

# %%
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl


def figure_data():
    """Locate the saved tables in a distribution or a checkout."""
    starts = [Path.cwd()]
    if "__file__" in globals():
        starts.append(Path(__file__).resolve().parent)
    for start in starts:
        for root in (start, *start.parents):
            for folder in (".", "website/public/study-data/camp2ex-scavenging"):
                path = root / folder / "figure-data.zip"
                if path.is_file():
                    return path
    raise FileNotFoundError("Place figure-data.zip beside analysis.py.")


with ZipFile(figure_data()) as archive:
    with archive.open("virtual/activated.csv") as stream:
        activated = pl.read_csv(stream).rename({"z": "block"})
    with archive.open("virtual/sensors.csv") as stream:
        detectors = pl.read_csv(stream)
    with archive.open("curves.csv") as stream:
        outflow = pl.read_csv(stream)

selected = detectors.filter(
    (pl.col("method") == "joint05") & (pl.col("scale_stress") == 0)
)
cases = activated.join(selected, on="block", validate="1:1").sort("block")
assert cases["block"].to_list() == [0, 1, 2, 3]
assert (cases["n_pairs"] == 500).all()

# %% [markdown]
# ## The loss gap fell from 58 to 12 percentage points
#
# Multiply the activated fraction in each dry diameter band (about
# 51–103 and 103–485 nm) by 0.70. Subtract the smaller particles’ loss
# fraction from the larger particles’ and multiply by 100 to get the
# gap in percentage points. Compare the first and last rows. The small
# particles account for most of the change.
#
# Each row also reports how often the test detected preferential removal
# in 500 simulated flights. Each flight had a paired control that lost the
# same number of particles from each source regardless of size.

# %%
loss = 0.70
for case in cases.iter_rows(named=True):
    small = loss * case["small"]
    large = loss * case["large"]
    np.testing.assert_allclose(
        large - small, case["small_large_gap"], atol=1e-12
    )
    print(
        f"{case['speed']:.1f} m/s, {case['soluble']:.0%} soluble by volume "
        f"→ {small:.1%} small and {large:.1%} large lost, "
        f"{100 * (large - small):.1f} points apart. "
        f"Detected in {round(case['n_pairs'] * case['power'])} of 500 trials."
    )

# %% [markdown]
# ## The model matched the total but overpredicted large particles
#
# As the gap narrowed, detections fell from 497 to 332 out of 500.
# Can a difference in measured counts establish preferential removal?
# Compare the spectrum from 14 seconds of CAMP²Ex outflow
# with a model that removes the same fraction at every size before
# mixing in the background. Each row counts particles above the cutoff
# up to about 485 nm per standard cm³ (273 K and 1013 hPa). We fitted
# the total above 50 nm. Check the excess above 100 and 125 nm.

# %%
cutoffs = outflow.filter(pl.col("D").is_in([50.0, 100.0, 125.0])).sort("D")
assert cutoffs["D"].to_list() == [50.0, 100.0, 125.0]
differences = cutoffs["flat"] - cutoffs["measured"]
np.testing.assert_allclose(
    differences.to_numpy(), [0, 16.07, 27.84], atol=0.005
)
for row in cutoffs.iter_rows(named=True):
    print(
        f"Above {row['D']:.0f} nm, model {row['flat']:.2f}, "
        f"aircraft {row['measured']:.2f} per standard cm³"
    )

# %% [markdown]
# ## What would distinguish the explanations?
#
# Faster ascent with a high soluble fraction brought many small particles
# into droplets. Strong removal then left only a small difference between
# bands. In the field, the model overpredicted the count above 125 nm
# by 27.84 particles per standard cm³. Changing the
# air entering a cloud can change the spectrum even if the fraction lost
# within each air sample is constant across sizes. The [field checks](field.md)
# suggest a test on a new flight. Constrain the inflow first, then predict
# counts above both cutoffs for a separate outflow segment with similar
# cloud conditions. A persistent excess beyond measurement errors would
# warrant testing whether measured activation accounts for it.
