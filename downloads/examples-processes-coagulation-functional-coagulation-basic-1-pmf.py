# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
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
# # A compact PMF coagulation calculation
#
# The before and after curves nearly coincide, yet the population loses
# about 35,000 particles per m³ in 200 s. You can measure that change
# directly from the bin totals in this Brownian coagulation example.
#
# Read [distribution measures](../../../../tutorials/building-an-aerosol/particles/aerosol_distributions.py)
# to connect these concentrations with measurements. The companion
# [alternative representation](coagulation_basic_2_pdf.py) uses different initial parameters,
# so the two pages are not a controlled solver comparison.
#
# Run this CPU example with Particula and Matplotlib. From a checkout,
# install both with `python -m pip install -e ".[plot]"` in your active
# environment. The imports below also load the Particula plotting style.

# %%
import matplotlib.pyplot as plt
import numpy as np
import particula as par
from particula import plotting

plt.style.use("particula.default")

# %% [markdown]
# ## Assign physical meaning to the array
#
# The 120 radius nodes span 10 nm–1 µm. The lognormal radius scale is
# 80 nm, geometric standard deviation 1.5, and target number density
# 5×10⁸ m⁻³. The density accessor reports number per volume in each bin (m⁻³);
# sum to obtain the total. Density is 1000 kg m⁻³.
#
# The environment stays at 298.15 K and 101325 Pa. A zero-concentration carrier
# fills the gas species axis but is not consumed. Condensation, charging, sources,
# and external losses are absent.

# %%
# Radius bins (log-spaced, modest resolution for speed)
radius_bins = np.logspace(-8, -6, 120)  # m

# Lognormal PMF (concentration per bin)
concentration_pmf = par.particles.get_lognormal_pmf_distribution(
    x_values=radius_bins,
    mode=np.array([80e-9]),
    geometric_standard_deviation=np.array([1.5]),
    number_of_particles=np.array([5e8]),  # m^-3 total
)

# Native ambient environment. GasData requires a species axis, so a
# zero-concentration, non-partitioning carrier fills that axis. Coagulation
# does not consume it; ambient pressure is specified independently.
environment = par.gas.EnvironmentData(
    temperature=np.array([298.15]),
    pressure=np.array([101325.0]),
    saturation_ratio=np.zeros((1, 1)),
)
gas = par.gas.GasData(
    name=["carrier"],
    molar_mass=np.array([0.02897]),
    partitioning=np.array([False]),
    concentration=np.zeros((1, 1)),
)

# PMF particle representation
particles_pmf = par.particles.create_particle_data_from_radii(
    radii=radius_bins,
    concentration=concentration_pmf,
    distribution_type="discrete",
    density=1000.0,
)

# Aerosol object
pmf_aerosol = par.Aerosol(
    particles=particles_pmf, gas=gas.copy(), environment=environment.copy()
)

# %% [markdown]
# ## Select a strategy consistent with the measure
#
# The builder specifies Brownian collision physics and the distribution type.
# The wrapper then advances the aerosol. This separation matters when replacing
# the collision mechanism: changing a strategy must not silently reinterpret
# the per-slot density units.

# %%
coagulation_strategy = (
    par.dynamics.BrownianCoagulationBuilder()
    .set_distribution_type("discrete")
    .build()
)
coagulation_process = par.dynamics.Coagulation(
    coagulation_strategy=coagulation_strategy
)

print(coagulation_process)

# %% [markdown]
# ## Preserve a reference before advancing
#
# The process mutates the supplied aerosol over 200 s with ten substeps. Copying
# the initial array preserves the control for the plot. This single timestep
# choice illustrates execution; the page does not test time-discretization error.

# %%
time_step = 200  # seconds
time_substeps = 10

pmf_before = pmf_aerosol.particles.slot_concentration_density[0].copy()
radii = pmf_aerosol.particles.radii[0].copy()

pmf_after_aerosol = coagulation_process.execute(
    pmf_aerosol, time_step=time_step, sub_steps=time_substeps
)
pmf_after = pmf_after_aerosol.particles.slot_concentration_density[0].copy()

# %% [markdown]
# ## Read a small change in the correct units
#
# Sum the bins before and after the step. The expression
# `pmf_before.sum() - pmf_after.sum()` gives about 35,049 m⁻³. Relative to
# the initial 5 × 10⁸ m⁻³, the loss is only 0.00701%. That is why the two
# curves below are hard to distinguish. Each entry already covers a bin,
# so multiplying by a radius width here would count that width twice.

# %%
fig, ax = plotting.subplots(size="wide")
ax.plot(radii, pmf_before, label="Before", color=plotting.COLORS["teal"])
ax.plot(radii, pmf_after, label="After", color=plotting.COLORS["rust"])
ax.set_xscale("log")
ax.set_xlabel("Particle radius (m)")
ax.set_ylabel(r"Number concentration ($m^{-3}$)")
ax.set_title("PMF coagulation (Brownian, discrete)")
plotting.legend(ax)
ax.grid(alpha=0.3)
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Make the next comparison controlled
#
# A merger should conserve material even as the number falls. To check
# this separately, form `mass = (4 * np.pi / 3) * 1000 * radii**3` in kg
# and evaluate `(pmf_after @ mass) / (pmf_before @ mass) - 1`. The mass
# concentration falls by about 36 parts per billion with the refined
# [parent sampling](../../../../../guide/processes/coagulation.md).
# Refine the grid and timestep separately to test how that drift changes.
#
# Use the [matched comparison](coagulation_basic_3_compared.py) to change
# representation while holding the initial size law and abundance fixed.
