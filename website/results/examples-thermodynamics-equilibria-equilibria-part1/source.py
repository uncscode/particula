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
# At water activity 0.8 the solver predicts about 4.83 µg/m³ of water
# alongside 22.38 µg/m³ of condensed organics. At 0.99 the water mass
# exceeds the entire organic inventory. How can we check whether the
# liquids carrying that water match the prescribed humidity?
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
# assumes H:C = 2 − O:C and N:C = 0 for each species and returns kg/m³.
# These five generic components illustrate a range of volatilities.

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
# For species 2 (O:C = 0.3), the water-rich alpha branch starts near
# 0.986. At a target of 0.8 the helper reports that endpoint and gives
# alpha zero weight. Only the organic-rich beta branch receives organic
# mass for this species. Compare its returned activity with the target.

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
print(f"Species 2 alpha endpoint: {second.alpha[0][0]:.3f}")
print(f"Species 2 beta water activity: {second.beta[0][0]:.6f}")
print(f"mass in organic aerosol [ug/m3]: {system_opt[0]}")
print(f"mass in water [ug/m3]: {system_opt[1]}")
print(f"Mass balance satisfied: {fit_result.success}")
print(f"Species 2 alpha allocation: {q_ab[1, 0]:.3e}")
print(f"Species 2 alpha organic [ug/m3]: {alpha_opt[0][1]:.3e}")
print(f"Species 2 alpha water [ug/m3]: {alpha_opt[1][1]:.3e}")

# %% [markdown]
# ## Check the water conversion before interpreting the sweep
#
# For a branch with organic mass $m_o$ and water mass fraction $w$,
# the associated water mass is $m_o w/(1-w)$. A small error in $w$
# matters most near one. An unavailable branch has zero organic mass,
# so its endpoint composition contributes no water.
#
# At each step, check the organic inventory species by species. Add the
# gas remainder to the organic mass in both liquids. The prescribed
# humidity supplies water from an open reservoir, so 41 µg/m³ limits the
# condensed organics alone.
#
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

    # Solve for the partition coefficients for each RH value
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

    gas = concentration_organic_matter * (1 - system_opt[2])
    np.testing.assert_allclose(
        gas + alpha_opt[0] + beta_opt[0],
        concentration_organic_matter,
        rtol=1e-12,
    )

    # Record the total organic and water concentration
    total_oa_concentration[i] = system_opt[0]
    water_concentration[i] = system_opt[1]

print(f"Water at 0.97 and 0.99 [ug/m3]: {water_concentration[-2:, 0]}")
print(f"Organics at 0.97 and 0.99 [ug/m3]: {total_oa_concentration[-2:, 0]}")

# %% [markdown]
# ## Compare water and organic mass near saturation
#
# Near saturation, aerosol water rises much faster than condensed organic
# mass. From 0.97 to 0.99, water rises from 36.26 to 208.93 µg/m³ while
# condensed organic mass rises from 26.54 to 28.73 µg/m³.
# At 0.99, species 3 and 4 alone account for about 174 µg/m³ of water
# in alpha. Inspect `alpha_opt[1][2:4]` after the loop. Both species
# have water mass fractions above 0.88 in that liquid.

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
# Check every branch with a positive allocation, including one that
# carries only a small fraction of the organic mass. Repeat the
# [binary inversion](activity_part1.py) for each species over the same
# grid. The largest absolute activity error here is below $6\times10^{-6}$.
# This tolerance describes these inputs and interpolation grid.

# %%
# Check finite, physically bounded condensed organic mass across the RH sweep.
assert np.all(np.isfinite(total_oa_concentration))
assert np.all(total_oa_concentration >= 0)
assert np.all(total_oa_concentration <= concentration_organic_matter.sum())
assert np.all(np.isfinite(water_concentration))
assert np.all(water_concentration >= 0)

errors = []
for ratio, oc, rho in zip(
    molar_mass_ratio, oxygen2carbon, density, strict=True
):
    alpha, beta, q = get_bat_phases_at_water_activity(
        water_activity_curve, ratio, oc, rho
    )
    for phase, weight in ((alpha, q), (beta, 1 - q)):
        active = weight > 0
        if np.any(active):
            assert phase is not None
            errors.extend(abs(phase[0][active] - water_activity_curve[active]))
print(f"Maximum activity error on populated branches: {max(errors):.2e}")
assert max(errors) < 6e-6

# %% [markdown]
# The high water content at 0.99 passes the activity and inventory checks.
# These checks establish numerical consistency. They cannot identify a
# stable phase or validate uptake against measurements. Below the selected
# alpha range, all condensed organic mass for that species goes to beta.
# If the two interpolation ranges leave a gap, the helper checks whether
# the next beta sample brackets the target and solves for its composition
# there. An unresolved target raises `ValueError`.
#
# To investigate a sharp change, refine the humidity grid and track each
# species’ allocation alongside its water mass fraction. See the
# [equilibrium equations](../../../../theory/thermodynamics/equilibria-theory.md).
