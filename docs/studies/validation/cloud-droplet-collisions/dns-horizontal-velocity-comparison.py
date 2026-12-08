# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
#
# # Horizontal Velocity Comparison
#
# How strongly do droplets follow horizontal turbulent fluctuations as their
# radius increases? The observable in Figure 12 is the mean square of one
# droplet's horizontal velocity fluctuation, in cm²/s². Each line follows
# one dissipation rate at a fixed Taylor-scale Reynolds number of 72.41.
# [Ayala et al., Part 2](https://doi.org/10.1088/1367-2630/10/7/075016)

# %%
import matplotlib.pyplot as plt
import numpy as np
import particula as par
from particula import plotting
from particula.dynamics.coagulation.turbulent_dns_kernel.sigma_relative_velocity_ao2008 import (
    _compute_rms_fluctuation_velocity,
    _velocity_correlation_terms,
)
from particula.dynamics.coagulation.turbulent_dns_kernel.velocity_correlation_terms_ao2008 import (
    compute_beta,
    compute_z,
)

plt.style.use("particula.default")

# %% [markdown]
#
# ## Read the DNS points
#
# Each array pairs the droplet radius in µm with the simulated mean-square
# velocity in cm²/s². The three arrays give the published direct numerical
# simulation (DNS) points for 10, 100 and 400 cm²/s³ dissipation.

# %%
# %% DNS values

# Figure 12: Comparison of the predicted and simulated mean-square horizontal
# particle velocities for droplets falling in a turbulent ﬂow of Rλ = 72.41 and
# turbulent_dissipation = 400 cm2 s−3

# droplet radius (a2, microns) vs rms_velocity (cm2/s2)

# dns_10cm2/s3: 6 rows, 2 columns (X, Y)
dns_10cm2_s3 = np.array(
    [
        [9.938118812, 26.66666667],
        [20.02475248, 26.41975309],
        [30.04950495, 26.41975309],
        [40.01237624, 24.69135802],
        [50.16089109, 22.71604938],
        [60.06188119, 18.51851852],
    ]
)

# dns_100_cm2/s3: 6 rows, 2 columns (X, Y)
dns_100_cm2_s3 = np.array(
    [
        [9.938118812, 84.44444444],
        [20.02475248, 80.98765432],
        [29.98762376, 77.03703704],
        [39.95049505, 71.11111111],
        [49.97524752, 59.25925926],
        [60.06188119, 44.19753086],
    ]
)

# dns_400_cm2/s3: 6 rows, 2 columns (X, Y)
dns_400_cm2_s3 = np.array(
    [
        [9.876237624, 166.9135802],
        [20.08663366, 163.9506173],
        [30.11138614, 150.1234568],
        [40.07425743, 129.1358025],
        [50.03712871, 100.4938272],
        [60.06188119, 69.62962963],
    ]
)

# %% [markdown]
# ## Function Definitions
#
# The following functions perform repeated calculations and data manipulations:
# - **calculate_horizontal_velocity:** Computes the mean-square horizontal velocity of particles.
#

# %%
# %% Model equations

# Define Particle Radii and Parameters
particle_radius = np.linspace(10e-6, 60e-6, 6)
temperature = 273  # Temperature in Kelvin
particle_density = 1000  # Particle density in kg/m³
fluid_density = 1.0  # Fluid (air) density in kg/m³
air_velocity = 1e-9  # Relative velocity in m/s

reynolds_lambda = 72.41  # Example value


# Calculate dynamic and kinematic viscosity
dynamic_viscosity = par.gas.get_dynamic_viscosity(temperature)
kinematic_viscosity = par.gas.get_kinematic_viscosity(
    dynamic_viscosity, fluid_density
)

# Calculate Particle Settling Velocity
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
# iterative terminal settling velocity
particle_settling_velocity = (
    par.particles.get_particle_settling_velocity_with_drag(
        particle_radius=particle_radius,
        particle_density=particle_density,
        fluid_density=fluid_density,
        dynamic_viscosity=dynamic_viscosity,
        slip_correction_factor=slip_correction_factor,
    )
)
# Calculate Particle Inertia Time
particle_inertia_time = par.particles.get_particle_inertia_time(
    particle_radius=particle_radius,
    particle_density=particle_density,
    fluid_density=fluid_density,
    kinematic_viscosity=kinematic_viscosity,
)


def calculate_horizontal_velocity(turbulent_dissipation, reynolds_lambda):
    """Helper function to calculate the mean-square horizontal velocity of particles
    for these specific cases.
    """
    # Calculate Fluid RMS Velocity
    fluid_rms_velocity = par.gas.get_fluid_rms_velocity(
        re_lambda=reynolds_lambda,
        kinematic_viscosity=kinematic_viscosity,
        turbulent_dissipation=turbulent_dissipation,
    )

    # Calculate Turbulence Scales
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
    kolmogorov_time = par.gas.get_kolmogorov_time(
        kinematic_viscosity=kinematic_viscosity,
        turbulent_dissipation=turbulent_dissipation,
    )
    lagrangian_taylor_microscale_time = (
        par.gas.get_lagrangian_taylor_microscale_time(
            kolmogorov_time=kolmogorov_time,
            re_lambda=reynolds_lambda,
            accel_variance=normalized_accel_variance,
        )
    )

    z = compute_z(lagrangian_taylor_microscale_time, lagrangian_integral_time)
    beta = compute_beta(taylor_microscale, eulerian_integral_length)

    # Calculate v'² Values
    vel_corr_terms = _velocity_correlation_terms(
        z, beta, lagrangian_integral_time, eulerian_integral_length
    )

    return _compute_rms_fluctuation_velocity(
        fluid_rms_velocity,
        particle_inertia_time,
        particle_settling_velocity,
        vel_corr_terms,
    )


# %% [markdown]
# ## Running the Code
#
# Here we run the code for each configuration.

# %%
model_rms_10cm2_s3 = calculate_horizontal_velocity(
    turbulent_dissipation=10
    * par.util.get_unit_conversion("cm^2/s^3", "m^2/s^3"),
    reynolds_lambda=reynolds_lambda,
)
model_rms_100cm2_s3 = calculate_horizontal_velocity(
    turbulent_dissipation=100
    * par.util.get_unit_conversion("cm^2/s^3", "m^2/s^3"),
    reynolds_lambda=reynolds_lambda,
)

model_rms_400cm2_s3 = calculate_horizontal_velocity(
    turbulent_dissipation=400
    * par.util.get_unit_conversion("cm^2/s^3", "m^2/s^3"),
    reynolds_lambda=reynolds_lambda,
)

# %% [markdown]
# ## Plotting and Graph Comparisons
#
# Match each set of DNS symbols to the line of the same color.
# The factor of 10,000 converts the modeled mean-square fluctuation from
# m²/s² to cm²/s² because the velocity unit is squared.

# %%
fig, ax = plotting.subplots(size="wide")

# Case 1: R_lambda = 72.41, epsilon = 10 cm²/s³
ax.scatter(
    dns_10cm2_s3[:, 0],
    dns_10cm2_s3[:, 1],
    label=r"DNS: $R_\lambda=72.41$, $\varepsilon=10$",
    color=plotting.COLORS["teal"],
    marker="o",
)
ax.plot(
    particle_radius * 1e6,
    model_rms_10cm2_s3 * 1e4,
    label=r"Model: $R_\lambda=72.41$, $\varepsilon=10$",
    color=plotting.COLORS["teal"],
)

# Case 2: R_lambda = 72.41, epsilon = 100 cm²/s³
ax.scatter(
    dns_100_cm2_s3[:, 0],
    dns_100_cm2_s3[:, 1],
    label=r"DNS: $R_\lambda=72.41$, $\varepsilon=100$",
    color=plotting.COLORS["indigo"],
    marker="^",
)
ax.plot(
    particle_radius * 1e6,
    model_rms_100cm2_s3 * 1e4,
    label=r"Model: $R_\lambda=72.41$, $\varepsilon=100$",
    color=plotting.COLORS["indigo"],
)

# Case 3: R_lambda = 72.41, epsilon = 400 cm²/s³
ax.scatter(
    dns_400_cm2_s3[:, 0],
    dns_400_cm2_s3[:, 1],
    label=r"DNS: $R_\lambda=72.41$, $\varepsilon=400$",
    color=plotting.COLORS["rust"],
    marker="s",
)
ax.plot(
    particle_radius * 1e6,
    model_rms_400cm2_s3 * 1e4,
    label=r"Model: $R_\lambda=72.41$, $\varepsilon=400$",
    color=plotting.COLORS["rust"],
)

# Set labels, title, legend, etc.
ax.set_xlabel("Particle Radius (µm)")
ax.set_ylabel(r"$<(v'_x)^2>$ (cm²/s²)")
ax.set_ylim(0, 180)
ax.set_xlim(5, 65)
ax.set_title("Mean-Square Horizontal Velocity Comparison")
plotting.legend(ax, loc="upper right")
ax.grid(True)
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Summary
#
# The strongest turbulence gives the largest horizontal fluctuations, but the
# larger droplets respond less strongly at every dissipation rate shown. At
# 400 cm²/s³ the DNS mean-square velocity falls from about 167 to 70 cm²/s²
# between 10 and 60 µm. The modeled values fall from 155 to 76 cm²/s².
# The calculation captures the decline while underestimating the small-droplet
# endpoint and overestimating the large-droplet endpoint. Predicting encounters
# also requires the relative motion of *two* droplets.

# %% [markdown]
# Return to the [equation and assumptions](../../../theory/dynamics/cloud-droplet-coagulation/droplet-coagulation-kernel-ayala2008.md#horizontal-velocity-correlation) used in this comparison.
