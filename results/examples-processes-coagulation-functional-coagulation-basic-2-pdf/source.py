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
# # A compact PDF coagulation calculation
#
# Brownian coagulation lowers the number concentration by about 73,700
# particles per m³ in 200 s. To see that small loss, integrate the radius
# density in metres, even though the plot uses a logarithmic axis.
#
# Read [distribution measures](../../../../tutorials/building-an-aerosol/particles/aerosol_distributions.py)
# to connect these concentrations with measurements. The companion
# [alternative representation](coagulation_basic_1_pmf.py) uses different initial parameters,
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
# The 140 radius nodes span 10 nm–1 µm. The lognormal radius scale is
# 120 nm, geometric standard deviation 1.5, and target number density
# 8×10⁸ m⁻³. The density accessor reports number per volume per metre of radius (m⁻⁴);
# integrate over radius to obtain the total. Density is 1000 kg m⁻³.
#
# The environment stays at 298.15 K and 101325 Pa. A zero-concentration carrier
# fills the gas species axis but is not consumed. Condensation, charging, sources,
# and external losses are absent.

# %%
# Radius bins (log-spaced)
radius_bins = np.logspace(-8, -6, 140)  # m

# Lognormal PDF (concentration per unit size)
concentration_pdf = par.particles.get_lognormal_pdf_distribution(
    x_values=radius_bins,
    mode=np.array([120e-9]),
    geometric_standard_deviation=np.array([1.5]),
    number_of_particles=np.array([8e8]),  # m^-3 total when integrated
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

# PDF particle representation
particles_pdf = par.particles.create_particle_data_from_radii(
    radii=radius_bins,
    concentration=concentration_pdf,
    distribution_type="continuous_pdf",
    density=1000.0,
)

aerosol_pdf = par.Aerosol(
    particles=particles_pdf, gas=gas.copy(), environment=environment.copy()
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
    .set_distribution_type("continuous_pdf")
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
sub_steps = 10

pdf_before = aerosol_pdf.particles.slot_concentration_density[0].copy()
radii = aerosol_pdf.particles.radii[0].copy()

aerosol_pdf_after = coagulation_process.execute(
    aerosol_pdf, time_step=time_step, sub_steps=sub_steps
)
pdf_after = aerosol_pdf_after.particles.slot_concentration_density[0].copy()

# %% [markdown]
# ## Read a small change in the correct units
#
# Integrate the difference with
# `np.trapezoid(pdf_before - pdf_after, x=radii)`. The result is about
# 73,671 m⁻³, or 0.00921% of the initial 8 × 10⁸ m⁻³. The unequal spacing
# matters. Summing the heights gives a quantity in m⁻⁴, and integrating
# against the logarithm of radius would require changing the density too.

# %%
fig, ax = plotting.subplots(size="wide")
ax.plot(radii, pdf_before, label="Before", color=plotting.COLORS["teal"])
ax.plot(radii, pdf_after, label="After", color=plotting.COLORS["rust"])
ax.set_xscale("log")
ax.set_xlabel("Particle radius (m)")
ax.set_ylabel(r"PDF concentration ($m^{-4}$)")
ax.set_title("PDF coagulation (Brownian, continuous)")
plotting.legend(ax)
ax.grid(alpha=0.3)
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Make the next comparison controlled
#
# The peak also depends on how you express the distribution. Check
# `radii[pdf_before.argmax()] * 1e9` against the plot. The largest density
# per metre occurs near 102 nm on this grid. The 120 nm input is the
# lognormal scale. To plot number per natural logarithmic interval,
# multiply the density by radius and look for the peak near 120 nm.
#
# Use the [matched comparison](coagulation_basic_3_compared.py) to change
# representation while holding the initial size law and abundance fixed.
