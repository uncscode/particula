# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: particula_dev312
#     language: python
#     name: python3
# ---

# %% [markdown]
# # How does water uptake change organic aerosol partitioning?
#
# This calculation passes its organic mass checks but gives an implausible
# amount of water. At water activity 0.8 the solver assigns about 18 kg of
# water per cubic metre of air to an aerosol with only 41 µg/m³ of available
# organics. Use this example to diagnose the result before drawing a
# conclusion about humidity and organic partitioning.
#
# Use the [BAT phase-property walkthrough](activity_part1.py) to understand the
# activity coefficients and phase weights. This functional calculation does not
# require an aerosol container and does not predict a condensation timescale.
# It uses the reduced thermodynamic framework of
# [Gorkowski, Preston, and Zuend (2019)](https://doi.org/10.5194/acp-19-13383-2019).

# %%
# From the repository root, install with python -m pip install -e ".[plot]"
import matplotlib.pyplot as plt  # For creating plots and visualizations
import numpy as np  # For numerical operations
from particula import plotting
from particula.activity.water_activity import get_bat_phases_at_water_activity

# For partitioning calculations in liquid-vapor equilibrium
from particula.equilibria import partitioning
from particula.particles.properties.organic_density_module import (
    get_organic_density_array,
)  # For calculating species density

plt.style.use("particula.default")

# %% [markdown]
# ## Span volatility while fixing the available organic mass
#
# The dry saturation concentrations $C_i^*$ range from $10^{-6}$ to $10^4$
# µg/m³. Total gas-plus-particle organic concentrations are [1, 5, 10, 15, 10]
# µg/m³, summing to 41 µg/m³. These are independent inputs: saturation
# concentration describes volatility, while total concentration bounds the
# available material. All five molar masses are 200 g/mol.
#
# O:C and estimated density supply the activity calculation. The density helper
# returns kg/m³ using its default elemental assumptions. The generic components
# are illustrative, not a measured speciation or fitted emission mixture.

# %%
# Defining system parameters
c_star_j_dry = np.array(
    [1e-6, 1e-4, 1e-1, 1e2, 1e4], dtype=float
)  # Volatility distribution in ug/m3
# Total concentration in ug/m3
concentration_organic_matter = np.array([1, 5, 10, 15, 10], dtype=float)
oxygen2carbon = np.array([0.2, 0.3, 0.5, 0.4, 0.4])  # Oxygen to carbon ratios

molar_mass = np.array([200, 200, 200, 200, 200])  # Molar mass in g/mol
water_activity_desired = np.array([0.8])  # Desired water activity
molar_mass_ratio = 18.015 / np.array(molar_mass)  # Molar mass ratio

# Calculate the density of organic compounds
density = get_organic_density_array(
    molar_mass,
    oxygen2carbon,
    hydrogen2carbon=None,
    nitrogen2carbon=None,
)

# %% [markdown]
# ## Connect phase properties to mass partitioning
#
# At $a_w=0.8$, first calculate organic activity coefficients, water fractions,
# and alpha/beta phase weights. The partitioning solver then uses them with
# volatility and total loading to allocate organic mass. The printed organic
# and water concentrations describe the combined aerosol phases.
#
# Almost all 41 µg/m³ of organics condense in the calculation. To find
# where the water comes from, inspect the second species (index 1, O:C
# 0.3). Its alpha branch gets less than a millionth of that species'
# condensed organic mass. Yet it accounts for almost all the water.
# Repeat the binary calculation for that species with the same descriptors.
# Its alpha branch returns water activity 1.0 for a target of 0.8. That
# discrepancy rules out using the reported mass as an equilibrium prediction.

# %%
# Calculate the properties needed for liquid-vapor partitioning
gamma_organic_ab, mass_fraction_water_ab, q_ab = (
    partitioning.get_properties_for_liquid_vapor_partitioning(
        water_activity_desired=water_activity_desired,
        molar_mass=molar_mass,
        oxygen2carbon=oxygen2carbon,
        density=density,
    )
)

# Solve for organic partition coefficients.
alpha_opt, beta_opt, system_opt, fit_result = (
    partitioning.liquid_vapor_partitioning(
        c_star_j_dry=c_star_j_dry,
        concentration_organic_matter=concentration_organic_matter,
        molar_mass=molar_mass,
        gamma_organic_ab=gamma_organic_ab,
        mass_fraction_water_ab=mass_fraction_water_ab,
        q_ab=q_ab,
        partition_coefficient_guess=None,
    )
)

second = get_bat_phases_at_water_activity(
    water_activity=water_activity_desired,
    molar_mass_ratio=molar_mass_ratio[1],
    oxygen2carbon=oxygen2carbon[1],
    density=density[1],
)
print(f"Target water activity: {water_activity_desired[0]:.3f}")
print(f"Species 2 alpha water activity: {second.alpha[0][0]:.3f}")
print(f"mass in organic aerosol [ug/m3]: {system_opt[0]}")
print(f"mass in water [ug/m3]: {system_opt[1]}")
print(f"Optimizer success: {fit_result.success}")
print(f"Species 2 alpha allocation: {q_ab[1, 0]:.3e}")
print(f"Alpha water mass fraction: {mass_fraction_water_ab[1, 0]:.16f}")
print(f"Species 2 alpha organic [ug/m3]: {alpha_opt[0][1]:.3e}")
print(f"Species 2 alpha water [ug/m3]: {alpha_opt[1][1]:.3e}")

# %% [markdown]
# ## Check the water conversion before interpreting the sweep
#
# For water mass fraction $w$ below one, the solver multiplies the branch's
# organic mass by $w/(1-w+10^{-16})$. In this calculation the
# floating-point difference $1-w$ is about $1.11\times10^{-16}$. A factor
# of about $4.7\times10^{15}$ turns just $3.8\times10^{-6}$ µg/m³ of
# organic material into about $1.8\times10^{10}$ µg/m³ of water. The
# optimizer can report success even when this conversion is so sensitive
# to rounding. A prescribed humidity supplies water without an inventory
# limit, so the organic mass bound cannot catch the problem.
#
# Inspect the phase arrays now. The loop below replaces them at each step.
# The grid advances by 0.02 and samples 0.79 and 0.81 on either side of
# the separate 0.80 calculation.
#
# Each of the 50 points from $a_w=0.01$ to 0.99 is a separate equilibrium
# calculation with unchanged organic loading. This is not a time trajectory or
# a closed water budget. Water activity equals RH/100 only under the assumed
# flat-interface equilibrium at a common temperature; curvature is omitted.
#
# The arrays retain **condensed mass concentrations**, not activity coefficients.
# Changing humidity influences those masses through both phase properties and
# partitioning. No parameter fitting to observations occurs in this sweep.

# %%
# Calculating activity coefficients across a range of RH values
# Range of water activity (RH/100)
water_activity_curve = np.linspace(0.01, 0.99, 50)
total_oa_concentration = np.empty([len(water_activity_curve), 1], dtype=float)
water_concentration = np.empty([len(water_activity_curve), 1], dtype=float)

for i, water_activity in enumerate(water_activity_curve):
    # Get properties for liquid-vapor partitioning at each RH value
    gamma_organic_ab, mass_fraction_water_ab, q_ab = (
        partitioning.get_properties_for_liquid_vapor_partitioning(
            water_activity_desired=water_activity,
            molar_mass=molar_mass,
            oxygen2carbon=oxygen2carbon,
            density=density,
        )
    )

    # Optimize the partition coefficients for each RH value
    alpha_opt, beta_opt, system_opt, fit_result = (
        partitioning.liquid_vapor_partitioning(
            c_star_j_dry=c_star_j_dry,
            concentration_organic_matter=concentration_organic_matter,
            molar_mass=molar_mass,
            gamma_organic_ab=gamma_organic_ab,
            mass_fraction_water_ab=mass_fraction_water_ab,
            q_ab=q_ab,
            partition_coefficient_guess=None,
        )
    )

    # Record the total organic and water concentration
    total_oa_concentration[i] = system_opt[0]
    water_concentration[i] = system_opt[1]

print("Calculation complete")

# %% [markdown]
# ## Locate the spike in the water calculation
#
# The right panel peaks above 10¹⁶ µg/m³ near water activity 0.95.
# Meanwhile the left curve stays below the 41 µg/m³ organic limit. The
# solver uses the liquid mass in the partitioning calculation, so the
# apparent plateau in condensed organics also needs scrutiny. Neither
# curve establishes a physical transition.

# %%
fig, (organic_ax, water_ax) = plotting.subplots(1, 2)
organic_ax.plot(
    water_activity_curve,
    total_oa_concentration,
    color=plotting.COLORS["indigo"],
)
organic_ax.set(xlabel="Water activity", ylabel="Condensed organics (µg/m³)")
water_ax.plot(
    water_activity_curve,
    water_concentration,
    color=plotting.COLORS["teal"],
)
water_ax.set(xlabel="Water activity", ylabel="Aerosol water (µg/m³)")
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Decide whether to use an equilibrium result
#
# The checks below rule out negative masses, nonfinite values and excess
# condensed organics. They all pass here. Before using a point as a
# reference for a growth calculation, also check that the branch carrying
# the water recovers the requested activity. Compare its returned water
# activity with the target using the
# [binary phase calculation](activity_part1.py) at the same molar mass,
# O:C and density. A branch at the pure-water endpoint cannot represent
# equilibrium at a water activity of 0.8.

# %%
# Check finite, physically bounded condensed organic mass across the RH sweep.
assert np.all(np.isfinite(total_oa_concentration))
assert np.all(total_oa_concentration >= 0)
assert np.all(total_oa_concentration <= concentration_organic_matter.sum())
assert np.all(np.isfinite(water_concentration))
assert np.all(water_concentration >= 0)
