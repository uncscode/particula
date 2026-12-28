# %% [markdown]
# # How much TFA would unenriched outlet spray need to carry?
#
# Could drying the outlet spray alone explain the gaseous trifluoroacetic
# acid (TFA) measured at Graciosa? Start with the corrected tank readings in
# the [Aggarwal et al. archive](https://doi.org/10.17043/aggarwal-2026-pfas-1).
# Convert their mean to the mass of TFA passing the sampling point each
# minute, assuming the readings represent the entire mixed air flow.

# %%
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from particula.particles import get_kappa_activity
from scipy.optimize import brentq


def archive_path():
    """Find the data in the checkout or the extracted example."""
    starts = [Path.cwd()]
    if "__file__" in globals():
        starts.append(Path(__file__).resolve().parent)
    for start in starts:
        for parent in (start, *start.parents):
            for folder in ("website/public/study-data/graciosa-tfa", "."):
                path = parent / folder / "source-data.zip"
                if path.is_file():
                    return path
    raise FileNotFoundError("Extract source-data.zip alongside budget.py.")


with ZipFile(archive_path()) as archive, archive.open("tank.csv") as stream:
    tank = pl.read_csv(stream, try_parse_dates=True).sort("datetime")
assert tank.height == tank["datetime"].n_unique() == 85
assert tank["datetime"].dt.date().n_unique() == 7
mean_ppt = tank["TFA"].mean()
gas_constant = 0.082057366  # L atm/(mol K)
ng_m3_per_ppt = 114.02 / (gas_constant * 298.15)  # 1 atm
flow_m3_min = 0.006
demand_ng_min = mean_ppt * ng_m3_per_ppt * flow_m3_min
print(
    f"{mean_ppt:.2f} ppt in the mixed flow requires {demand_ng_min:.3f} ng/min."
)

# %% [markdown]
# How much seawater does the salt in the outlet spray represent?
# At 45% relative humidity the authors estimated 370 µg/m³ of liquid
# water in particles up to 10 µm in dry diameter. Find the salt mass
# that gives a water activity of 0.45. Assume liquid particles, neglect
# curvature and assign the spray loading to the entire mixed flow.


# %%
def activity(salt_ug_m3):
    """Return water activity with water first and salt second."""
    return get_kappa_activity(
        np.array([370.0, salt_ug_m3]) * 1e-9,
        np.array([0.0, 1.1]),
        np.array([1000.0, 2160.0]),
        np.array([0.018015, 0.05844]),
        water_index=0,
    )[0]


salt = brentq(lambda mass: activity(mass) - 0.45, 1e-6, 1e6)
salinity_g_l = 35.0  # also µg/µL
seawater_ul_min = salt * flow_m3_min / salinity_g_l
print(f"{salt:.1f} µg/m³ of salt represents {seawater_ul_min:.4f} µL/min.")

# %% [markdown]
# Assume the spray starts with the same TFA-to-salt ratio as the seawater.
# For complete release, divide the gas flux by the volume of seawater
# represented each minute. One ng per µL equals one mg per L.
# For partial release, apply the paper’s effective Henry coefficient at
# pH 5 and 298 K. The aerosol water volume is in L per L of air.

# %%
minimum = demand_ng_min / seawater_ul_min
henry = 5800 * 10 ** (-0.14 * 0.60) * (1 + 10 ** (5 - 0.54))
fraction = 1 / (1 + gas_constant * 298 * henry * 370e-12)
example_ppt = mean_ppt * (306e-6 / minimum)
np.testing.assert_allclose(
    [salt, minimum, fraction], [888, 37.10692, 0.444974], rtol=1e-6
)
print(f"Complete release requires {minimum:.1f} mg/L.")
print(
    f"At pH 5 the gas fraction is {fraction:.2%}, requiring {minimum / fraction:.1f} mg/L."
)
print(f"At 306 ng/L, complete release supplies {example_ppt:.5f} ppt.")

# %% [markdown]
# At this spray loading, matching the gas mean requires 37.1 mg/L of TFA
# in seawater for complete release and 83.4 mg/L at equilibrium at pH 5.
# Tenfold enrichment would divide both requirements by ten. Returning
# drops could also supply some of the gas. The 306 ng/L example comes
# from another Atlantic station. The Graciosa water concentration is unknown.
