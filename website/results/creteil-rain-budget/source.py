# %% [markdown]
# # How much chlorine can the sodium in rain account for?
#
# In the [Créteil study](index.md), a filter sampled airborne particles
# before a storm. If drops collect particles with that composition, every
# microgram of sodium they bring into the bottle carries a fixed mass of
# chlorine. We can test that prediction even without knowing how much rain
# the bottle held.
#
# For the March storm (R3), compare two results from
# [Audoux et al.](https://doi.org/10.5194/acp-23-13485-2023).
# Table S6 gives each washout ratio W in µg/kg of rain divided by µg/kg
# of air. Check those ratios against Figure 5b using the pixel coordinates
# and four-decade axes in the [extraction notes](data.md).

# %%
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from particula.dynamics.coagulation.sedimentation_kernel import (
    get_sedimentation_kernel_sp2016,
)


def archive_path():
    """Locate the registered input in a checkout or extracted example."""
    starts = [Path.cwd()]
    if "__file__" in globals():
        starts.insert(0, Path(__file__).resolve().parent)
    for start in starts:
        for parent in (start, *start.parents):
            for folder in (".", "website/public/study-data/creteil-rain"):
                path = parent / folder / "source-data.zip"
                if path.is_file():
                    return path
    raise FileNotFoundError("Place source-data.zip beside this example.")


with ZipFile(archive_path()) as archive, archive.open("r3.csv") as stream:
    samples = pl.read_csv(stream).filter(pl.col("element").is_in(["Cl", "Na"]))
samples = samples.sort("element")
assert samples["element"].to_list() == ["Cl", "Na"]
washout = samples["W"].to_numpy()
rain = 10.0 ** (4 * (321 - samples["y"].to_numpy()) / 292)
air_plot = 10.0 ** (-4 + 4 * (samples["x"].to_numpy() - 560) / 388)
np.testing.assert_allclose(rain / air_plot, washout, rtol=0.012)
print("Figure 5b ratios for chlorine and sodium", np.rint(rain / air_plot))
print("Table S6 ratios", washout)

# %% [markdown]
# The plotted concentrations recover both washout ratios to within 1.2%.
# Use the tabulated ratios to infer air concentrations from the rain readings.
# Assign all the bottle's sodium to the particles. Divide the chlorine per
# microgram of sodium in those particles by the corresponding value in rain.
# This gives the largest share of chlorine the particles could supply.
# A separate source of sodium would lower it.

# %%
air = rain / washout
ceiling = (air[0] / air[1]) / (rain[0] / rain[1])
np.testing.assert_allclose(ceiling, washout[1] / washout[0], rtol=1e-12)
print(f"Chlorine per µg sodium in air {air[0] / air[1]:.3f} µg")
print(f"Chlorine per µg sodium in rain {rain[0] / rain[1]:.3f} µg")
print(f"Maximum share of rain chlorine {ceiling:.2%}")

# %% [markdown]
# The 15.97% limit holds at any rain depth. Could a single column supply
# even that much chlorine? A millimetre of rain deposits one kilogram of
# water per square metre. The first bottles across storms held 0.06–0.10 mm.
# Try the midpoint for R3. Compare the masses implied by that depth and
# the measured concentrations with the inventory below a 2 km cloud base.
# Assume 1.20 kg of air per cubic metre throughout the column.

# %%
depth_mm = 0.08
height_m = 2000.0
density = 1.20
demand = rain * depth_mm
inventory = air * density * height_m
allowed = demand[1] * air / air[1]
print("Masses in µg/m², chlorine then sodium")
print("First bottle", demand.round(2))
print("Whole column", inventory.round(2))
print("At the sodium limit", allowed.round(2))
np.testing.assert_allclose([demand[0], allowed[0]], [93.08, 14.87], atol=0.005)

# %% [markdown]
# The column holds more than enough chlorine to reach the sodium limit
# of 14.87 µg Cl/m². How much of that stock could drops actually collect?
# For a geometric check, let every drop be 0.30 mm across and collect
# every point particle in its path. Particula's sedimentation kernel
# gives swept volume per second. Dividing by the assumed relative speed
# recovers the cross section. When the air stays in place, paths can
# overlap and the same particle cannot be removed twice.
# [Equation 6.4.3.1](../../../theory/clouds/cloud-processing-wet-deposition.md#theory-6.4.3-eq1)
# gives the collected share for randomly placed paths.

# %%
diameter_m = 0.30e-3
speed_m_s = 1.0
kernel = get_sedimentation_kernel_sp2016(
    np.array([0.0, diameter_m / 2]), np.array([0.0, speed_m_s]), False
)[0, 1]
drops_m2 = depth_mm * 1e-3 / (np.pi * diameter_m**3 / 6)
swept_m = drops_m2 * kernel * height_m / speed_m_s
np.testing.assert_allclose(
    swept_m, 1.5 * height_m * depth_mm * 1e-3 / diameter_m
)
closed = inventory * -np.expm1(-swept_m / height_m)
print(f"Equivalent air depth swept {swept_m:.0f} m")
print("Particle supply in isolated air (µg/m²)", closed.round(2))

# %% [markdown]
# These drops sweep the equivalent of 800 m of air. Accounting for overlap
# gives 13.22 µg Cl/m², below the sodium limit. Changing the drop size
# changes how much they collect. It cannot raise the 15.97% chlorine
# ceiling while the captured particles keep the filter composition.
# To test that assumption, compare size-resolved chlorine and sodium
# measurements over the same interval as the rain sample.
