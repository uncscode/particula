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
# # Follow water–organic mixing from composition to water activity
#
# How can the amount of water in a liquid change while the fraction of
# organics assigned to that liquid stays fixed? The Binary
# Activity Thermodynamics (BAT) model provides a reduced description of nonideal
# water–organic mixing. We first inspect composition-dependent activities, then
# ask for phase properties at prescribed water activities. This connects a
# composition calculation to the humidity-controlled inputs used in
# [organic partitioning](equilibria_part1.py).
#
# The model and its calibration are described by
# [Gorkowski, Preston, and Zuend (2019)](https://doi.org/10.5194/acp-19-13383-2019).
# These calculations illustrate its response to idealized molecular descriptors;
# they are not measurements of a named organic compound or a simulation of
# phase-separation kinetics.

# %%
# From the repository root, install with python -m pip install -e ".[plot]"
import matplotlib.pyplot as plt  # For plotting graphs
import numpy as np  # For numerical operations
from particula import plotting

# Specific functions from the particula package for activity calculations
from particula.activity import (
    activity_coefficients,
    phase_separation,
    water_activity,
)
from particula.particles.properties.organic_density_module import (
    get_organic_density_estimate,
)

plt.style.use("particula.default")

# %% [markdown]
# ## Describe one generic organic component
#
# The organic has molar mass 100 g/mol and O:C=0.225. The water-to-organic
# molar-mass ratio is dimensionless; the density helper takes g/mol and returns
# kg/m³. Its default elemental assumptions are part of this illustrative density
# estimate, not independently measured composition.
#
# Sweep organic mole fraction from 0.001 to 1. The returned arrays contain water
# and organic activities, mass fractions, and activity coefficients. Keep those
# quantities distinct: $a_i=\gamma_i x_i$, so an activity coefficient above one
# is not by itself a phase-separation criterion.

# %%
# Define a range of organic mole fractions for the calculation
organic_mole_fraction = np.linspace(0.001, 1, 1000)

# Define other necessary parameters
oxygen2carbon = 0.225  # Oxygen to carbon ratio
molar_mass_ratio = 18.016 / 100  # Water to organic molecular weight ratio
density = get_organic_density_estimate(
    18.016 / molar_mass_ratio,
    oxygen2carbon,
)  # Estimate of organic compound density

# Calculate activity coefficients using the binary_activity function
(
    activity_water,
    activity_organic,
    mass_water,
    mass_organic,
    gamma_water,
    gamma_organic,
) = activity_coefficients.get_bat_activity_coefficients(
    molar_mass_ratio,
    organic_mole_fraction,
    oxygen2carbon,
    density,
    functional_group=None,
)

# %% [markdown]
# ## Read activities and coefficients separately
#
# The horizontal coordinate is **water** mole fraction, the complement of the
# input organic fraction. The first plot shows activities; the second shows
# activity coefficients. Departures from ideal molar behavior reflect the BAT
# model's nonideality for these descriptors.
#
# The separation helper inspects activity-curve monotonicity to select branches.
# Nonmonotonic curves can signal a region requiring a phase treatment in this
# model. Neither an arbitrary activity above one nor a large coefficient alone
# constitutes experimental proof of liquid–liquid separation.

# %%
fig, ax = plotting.subplots()
ax.plot(
    1 - organic_mole_fraction,
    activity_water,
    label="water",
    linestyle="dashed",
)
ax.plot(
    1 - organic_mole_fraction,
    activity_organic,
    label="organic",
)
ax.set_ylim()
ax.set_xlabel("water mole fraction")
ax.set_ylabel("activity")
plotting.legend(ax)
plotting.fit(fig)
plt.show()

fig, ax = plotting.subplots()
ax.plot(
    1 - organic_mole_fraction, gamma_water, label="water", linestyle="dashed"
)
ax.plot(
    1 - organic_mole_fraction,
    gamma_organic,
    label="organic",
)
ax.set_ylim()
ax.set_xlabel("water mole fraction")
ax.set_ylabel("activity coefficient")
plotting.legend(ax)
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Understand the phase-transition weight
#
# The helper extracts a separation activity and constructs a smooth $q^\alpha$
# transition. This dimensionless parameter weights the water-rich alpha branch
# relative to the organic-rich beta branch in the reduced model. It is not water
# mass fraction, a time coordinate, or a measured fraction of droplets.
#
# The plot shows how that parameter varies with the computed water activity;
# it does not evolve particles through a separation event.

# %%
# Finding phase separation points and calculating q_alpha
phase_sep_aw = phase_separation.get_binary_phase_separation(
    activity_water, activity_organic
)
q_alpha = phase_separation.get_bat_alpha_phase_fraction(
    separation_activity=phase_sep_aw["upper_seperation"],
    activities=activity_water,
)

# Plotting q_alpha
fig, ax = plotting.subplots()
plt.plot(activity_water, q_alpha)
plt.xlabel("Water Activity")
plt.ylabel("$q^{\\alpha}$ [Organic Rich to Water Rich]")
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Prescribe water activity instead of composition
#
# Now set O:C=0.25 and ask for properties over $a_w=0.5$ to 1. The density and
# molar mass remain fixed from the preceding setup, isolating the descriptor
# change rather than updating an entire material-property model. Under
# flat-interface equilibrium at a common temperature, $a_w=\mathrm{RH}/100$.
# Curvature and finite equilibration rates would change that connection.
#
# At O:C = 0.25 the helper returns one branch. The dashed line stays
# at one because all organic material is assigned to alpha. The solid
# line gives the water mass fraction within that liquid, `alpha[2]`.
# At index 59, water activity is about 0.798 and water makes up only
# 8% of the liquid mass. The steep rise farther right occurs without a
# beta branch. Check `beta_raw is None` before interpreting the bend.

# %%
# select the water activity desired
water_activity_desired = np.linspace(0.5, 1, 100)
oxygen2carbon = 0.25

# calculate the mass fraction of water in the alpha and beta phases
# for each water activity
alpha_raw, beta_raw, q_alpha_raw = (
    water_activity.get_bat_phases_at_water_activity(
        water_activity=water_activity_desired,
        molar_mass_ratio=molar_mass_ratio,
        oxygen2carbon=oxygen2carbon,
        density=density,
    )
)
alpha = np.atleast_1d(np.asarray(alpha_raw, dtype=float))
q_alpha = np.atleast_1d(np.asarray(q_alpha_raw, dtype=float))
beta = (
    np.atleast_1d(np.asarray(beta_raw, dtype=float))
    if beta_raw is not None
    else None
)

# plot the results vs water activity
fig, ax = plotting.subplots()
ax.plot(
    water_activity_desired,
    alpha[2],
    label="alpha phase mass fraction water",
)
ax.plot(
    water_activity_desired,
    q_alpha,
    label="q_alpha",
)
if beta is not None:
    ax.plot(
        water_activity_desired,
        beta[2],
        label="beta phase mass fraction water",
    )
ax.set_ylim()
ax.set_xlabel("Water activity")
ax.set_ylabel("Water mass fraction\nor phase weight")
plotting.legend(plt.gca())
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Increase oxygenation while holding other descriptors fixed
#
# At O:C = 0.6 the water mass fraction at the same index rises to about
# 36%. The molar mass, density and activity grid are unchanged. Both
# cases have $q^\alpha=1$ throughout, so the difference comes from the
# composition of a single liquid. To check how closely the interpolation
# recovers the target, compare `alpha[0, 59]` with `water_activity_desired[59]`.
#
# Real oxidation can change molar mass, density, volatility, and functionality
# together. This controlled descriptor change does not represent those coupled
# processes or establish a universal O:C threshold for every organic aerosol.

# %%
# select the water activity desired
water_activity_desired = np.linspace(0.5, 1, 100)
# select the oxygen to carbon ratio
oxygen2carbon = 0.6

# calculate the mass fraction of water in the alpha and beta phases
# for each water activity
alpha_raw, beta_raw, q_alpha_raw = (
    water_activity.get_bat_phases_at_water_activity(
        water_activity=water_activity_desired,
        molar_mass_ratio=molar_mass_ratio,
        oxygen2carbon=oxygen2carbon,
        density=density,
    )
)
alpha = np.atleast_1d(np.asarray(alpha_raw, dtype=float))
q_alpha = np.atleast_1d(np.asarray(q_alpha_raw, dtype=float))
beta = (
    np.atleast_1d(np.asarray(beta_raw, dtype=float))
    if beta_raw is not None
    else None
)

# plot the results vs water activity
fig, ax = plotting.subplots()
ax.plot(
    water_activity_desired,
    alpha[2],
    label="alpha phase mass fraction water",
)
ax.plot(
    water_activity_desired,
    q_alpha,
    label="q_alpha",
)
if beta is not None:
    ax.plot(
        water_activity_desired,
        beta[2],
        label="beta phase mass fraction water",
    )
ax.set_ylim()
ax.set_xlabel("Water activity")
ax.set_ylabel("Water mass fraction\nor phase weight")
plotting.legend(plt.gca())
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Carry the phase information into a research question
#
# The more oxygenated case contains more water near 80% RH even though
# both cases allocate all the organic material to one branch. Report the
# water fraction and branch allocation separately when comparing mixtures.
#
# The helper selects branches once for each set of molecular descriptors.
# To explore that choice, vary O:C and molar mass together and record which
# pairs return a beta branch. For those pairs, compare the modeled separation
# activity with measurements. Before using the phase properties to predict
# condensed mass, see how to [check the returned water activity](equilibria_part1.py).
