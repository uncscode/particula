# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: particula
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Radial relative velocity comparison
#
# How fast does the separation of two droplets change as they reach contact?
# Figure 13 holds one radius at 30 µm and varies the other. The DNS markers
# give the mean absolute radial relative speed in cm/s. This speed contributes
# one factor to the geometric collision kernel. [Ayala et al., Part 2](https://doi.org/10.1088/1367-2630/10/7/075016)

# %%
import matplotlib.pyplot as plt
import numpy as np
import particula as par
from particula import plotting
from particula.dynamics.coagulation.turbulent_dns_kernel.radial_velocity_module import (
    get_radial_relative_velocity_dz2002,
)
from particula.dynamics.coagulation.turbulent_dns_kernel.sigma_relative_velocity_ao2008 import (
    get_relative_velocity_variance,
)

plt.style.use("particula.default")

# data from AO2008 Fig. 13
data = np.array(
    [
        [10.06195787, 5.602409639],
        [15.01858736, 5.13253012],
        [19.97521685, 3.506024096],
        [25.11771995, 2.096385542],
        [27.53407683, 1.265060241],
        [30.01239157, 0.108433735],
        [32.49070632, 1.518072289],
        [40.04956629, 5.746987952],
        [49.96282528, 11.85542169],
        [60, 19.37349398],
    ]
)

# %% [markdown]
# ## Parameter Definition and Viscosity Calculation
#
# Use water droplets in 273 K air at a Taylor-scale Reynolds number of 72.41.
# The code converts the dissipation rate of 400 cm²/s³ to SI units before
# calculating the Kolmogorov time. Including 30 µm exactly in the radius grid
# makes the equal-size comparison possible.

# %%
particle_radius = np.unique(np.r_[np.linspace(10e-6, 60e-6, 150), 30e-6])
temperature = 273  # Temperature in Kelvin
particle_density = 1000  # Particle density in kg/m³
fluid_density = 1.0  # Fluid (air) density in kg/m³

# Convert turbulent dissipation rate from cm²/s³ to m²/s³
turbulent_dissipation = 400 * par.util.get_unit_conversion(
    "cm^2/s^3", "m^2/s^3"
)
reynolds_lambda = 72.41  # Example value


dynamic_viscosity = par.gas.get_dynamic_viscosity(temperature)
kinematic_viscosity = par.gas.get_kinematic_viscosity(
    dynamic_viscosity, fluid_density
)
kolmogorov_time = par.gas.get_kolmogorov_time(
    kinematic_viscosity=kinematic_viscosity,
    turbulent_dissipation=turbulent_dissipation,
)

# %% [markdown]
# ## Particle Inertia and Settling Velocity
#
# Calculate the particle inertia time, which is a measure of how quickly particles respond to changes in the surrounding fluid flow.
# Also, calculate the settling velocity of particles using the drag model, which involves calculating the mean free path, Knudsen number, and slip correction factor.

# %%
particle_inertia_time = par.particles.get_particle_inertia_time(
    particle_radius=particle_radius,
    particle_density=particle_density,
    fluid_density=fluid_density,
    kinematic_viscosity=kinematic_viscosity,
)

mean_free_path = par.gas.get_molecule_mean_free_path(
    temperature=temperature, dynamic_viscosity=dynamic_viscosity
)
# 2. Slip correction factors
knudsen_number = par.particles.get_knudsen_number(
    mean_free_path=mean_free_path, particle_radius=particle_radius
)
slip_correction_factor = par.particles.get_cunningham_slip_correction(
    knudsen_number
)
particle_settling_velocity = (
    par.particles.get_particle_settling_velocity_with_drag(
        particle_radius=particle_radius,
        particle_density=particle_density,
        fluid_density=fluid_density,
        dynamic_viscosity=dynamic_viscosity,
        slip_correction_factor=slip_correction_factor,
        re_threshold=0.1,
    )
)

# %% [markdown]
# ## Turbulence and Velocity Calculations
#
# Calculate the root mean square (RMS) velocity of the fluid, which is used to determine the intensity of turbulence in the fluid.
# Additionally, calculate various turbulence scales such as the Taylor microscale, Eulerian integral length, and Lagrangian integral time.
# These scales are important for understanding the turbulence characteristics.

# %%
fluid_rms_velocity = par.gas.get_fluid_rms_velocity(
    re_lambda=reynolds_lambda,
    kinematic_viscosity=kinematic_viscosity,
    turbulent_dissipation=turbulent_dissipation,
)

taylor_microscale = par.gas.get_taylor_microscale(
    fluid_rms_velocity=fluid_rms_velocity,
    kinematic_viscosity=kinematic_viscosity,
    turbulent_dissipation=turbulent_dissipation,
)
eulerian_integral_length = par.gas.get_eulerian_integral_length(
    fluid_rms_velocity=fluid_rms_velocity,
    turbulent_dissipation=turbulent_dissipation,
)
lagrangian_integral_time = par.gas.get_lagrangian_integral_time(
    fluid_rms_velocity=fluid_rms_velocity,
    turbulent_dissipation=turbulent_dissipation,
)
normalized_accel_variance = par.gas.get_normalized_accel_variance_ao2008(
    re_lambda=reynolds_lambda
)
lagrangian_taylor_microscale_time = (
    par.gas.get_lagrangian_taylor_microscale_time(
        kolmogorov_time=kolmogorov_time,
        re_lambda=reynolds_lambda,
        accel_variance=normalized_accel_variance,
    )
)

# %% [markdown]
# ## Collision and Velocity Dispersion
#
# Calculate the collisional radius, which is the sum of the radii of two colliding particles.
# This is used in the calculation of collision rates and velocities.
# Also, calculate the velocity dispersion, which is a measure of the spread of particle velocities.
# This is used to compute the radial relative velocities.

# %%
collisional_radius = (
    particle_radius[:, np.newaxis] + particle_radius[np.newaxis, :]
)

velocity_variance = get_relative_velocity_variance(
    fluid_rms_velocity=fluid_rms_velocity,
    collisional_radius=collisional_radius,
    particle_inertia_time=particle_inertia_time,
    particle_velocity=particle_settling_velocity,
    taylor_microscale=taylor_microscale,
    eulerian_integral_length=eulerian_integral_length,
    lagrangian_integral_time=lagrangian_integral_time,
    lagrangian_taylor_microscale_time=lagrangian_taylor_microscale_time,
)

# The radial-velocity formula uses standard deviation in m/s.
velocity_dispersion = np.sqrt(velocity_variance)

fig, ax = plotting.subplots()
ax.grid(False)
graph = ax.contourf(
    particle_radius * 1e6,
    particle_radius * 1e6,
    velocity_dispersion,
    cmap=plotting.colormap("magnitude"),
)
ax.set_xlabel("First droplet radius (µm)")
ax.set_ylabel("Second droplet radius (µm)")
ax.set_title("Radial velocity\nstandard deviation (m/s)")
plt.colorbar(graph)
plotting.fit(fig)
plt.show()


# %% [markdown]
# ## Radial relative velocities
#
# The Dodin and Elperin expression combines the turbulent standard deviation
# with differential settling. The dashed curve uses an exactly 30 µm
# partner, matching the DNS comparison.

# %%
radial_relative_velocity = get_radial_relative_velocity_dz2002(
    velocity_dispersion, particle_inertia_time
)
index = np.flatnonzero(particle_radius == 30e-6).item()
fig, ax = plotting.subplots()
# Show the other partner radii for context.
ax.plot(
    particle_radius * 1e6,
    radial_relative_velocity * 100,
    label="Model Prediction",
    color="brown",
    alpha=0.2,
)
ax.plot(
    particle_radius * 1e6,
    radial_relative_velocity[:, index] * 100,
    label="Model Prediction at 30 µm",
    color=plotting.COLORS["teal"],
    linestyle="--",
)
ax.scatter(
    data[:, 0], data[:, 1], label="DNS Data", color=plotting.COLORS["berry"]
)
ax.set_xlabel("Particle Radius (µm)")
ax.set_ylabel("Radial Relative Velocity (cm/s)")
ax.set_title("Radial relative velocity\ncomparison")
ax.grid(True)
plotting.fit(fig)
plt.show()

fig, ax = plotting.subplots()
ax.grid(False)
graph = ax.contourf(
    particle_radius * 1e6,
    particle_radius * 1e6,
    radial_relative_velocity * 100,
    cmap=plotting.colormap("magnitude"),
)
ax.set_xlabel("First droplet radius (µm)")
ax.set_ylabel("Second droplet radius (µm)")
ax.set_title("Mean absolute radial relative speed")
fig.colorbar(graph, ax=ax, label="Radial relative speed (cm/s)")
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Summary
#
# The slowest approach occurs near equal size, where differential settling
# vanishes for the equal-radius pair. The dashed curve gives about 0.058 cm/s
# at exactly 30 µm. The digitized DNS point near 30 µm is about 0.108 cm/s.
# Both show a minimum, though the model gives a lower speed there. This
# comparison combines turbulence and settling, so a difference between the
# curve and a DNS point does not by itself identify a drag error.
#
# Use the dashed line for quantitative comparisons. The faint lines show
# other partner sizes. In the final contour, follow the horizontal line at
# a second radius of 30 µm to recover the dashed curve. Follow the diagonal
# to see how the equal-size relative speed changes with radius.

# %% [markdown]
# Return to the [equation and assumptions](../../../theory/dynamics/cloud-droplet-coagulation/droplet-coagulation-kernel-ayala2008.md#radial-relative-velocity) used in this comparison.
