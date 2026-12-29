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
# # Fluid and Particle Properties for Cloud Droplet Coagulation
#
# How closely do the inputs to a cloud-droplet collision model reproduce the
# droplet and flow properties in Ayala et al. (2008)? Table 2 supplies the
# particle Reynolds numbers and response times for six radii from 10 to 60 µm.
# Table 3 puts those same droplets in three turbulence conditions. Checking
# these quantities first helps locate a discrepancy before combining them
# into a collision kernel. [Ayala et al., Part 1](https://doi.org/10.1088/1367-2630/10/7/075015)

# %%
import matplotlib.pyplot as plt
import numpy as np
import particula as par
import polars as pl
from particula import plotting

plt.style.use("particula.default")


def display(table):
    """Show every row and full column labels in scripts and published tables."""
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, fmt_str_lengths=60, tbl_width_chars=130
    ):
        print(table)


# %% [markdown]
# ## Model Equations and Parameters
# In this section, we define the particle radii and other parameters needed for the calculations. These include temperature, particle density, fluid density, and air velocity.

# %%
# %%

particle_radius = np.linspace(10e-6, 60e-6, 6)
temperature = 273  # Temperature in Kelvin
particle_density = 1000  # Particle density in kg/m³
fluid_density = 1.0  # Fluid (air) density in kg/m³
air_velocity = 1e-9  # Relative velocity in m/s

turbulent_dissipation = 400 * par.util.get_unit_conversion(
    "cm^2/s^3", "m^2/s^3"
)  # Example value in m²/s³
reynolds_lambda = 72.41  # Example value

# %% [markdown]
# ### Calculate Dynamic and Kinematic Viscosity
# We calculate the dynamic and kinematic viscosity of the fluid using the temperature and fluid density.

# %%
dynamic_viscosity = par.gas.get_dynamic_viscosity(temperature)
kinematic_viscosity = par.gas.get_kinematic_viscosity(
    dynamic_viscosity, fluid_density
)
kolmogorov_time = par.gas.get_kolmogorov_time(
    kinematic_viscosity=kinematic_viscosity,
    turbulent_dissipation=turbulent_dissipation,
)

# %% [markdown]
#
# ### Calculate Particle Settling Velocity
# This section calculates the particle settling velocity using the slip correction factor and other parameters.

# %%
# %%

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
iterative_settling_velocity = (
    par.particles.get_particle_settling_velocity_with_drag(
        particle_radius=particle_radius,
        particle_density=particle_density,
        fluid_density=fluid_density,
        dynamic_viscosity=dynamic_viscosity,
        slip_correction_factor=slip_correction_factor,
    )
)
settling_velocity = par.particles.get_particle_settling_velocity(
    particle_radius=particle_radius,
    particle_density=particle_density,
    slip_correction_factor=slip_correction_factor,
    dynamic_viscosity=dynamic_viscosity,
)
relative_velocity = iterative_settling_velocity - air_velocity

# %% [markdown]
# ### Calculate Particle Inertia Time
# We calculate the particle inertia time, which is a measure of how quickly a particle responds to changes in the surrounding fluid.

# %%
# %%

particle_inertia_time = par.particles.get_particle_inertia_time(
    particle_radius=particle_radius,
    particle_density=particle_density,
    fluid_density=fluid_density,
    kinematic_viscosity=kinematic_viscosity,
)

re_p = 2 * particle_radius * relative_velocity / kinematic_viscosity
f_re_p = 1 + 0.15 * re_p**0.687

ao2008_re_p = np.array([0.015, 0.116, 0.378, 0.851, 1.566, 2.537])
ao2008_t_p = np.array([0.0013, 0.0052, 0.0118, 0.0209, 0.0327, 0.0471])
ao2008_f_re_p = np.array([1.008, 1.034, 1.077, 1.134, 1.204, 1.284])

# calculate relative velocity from re_p
ao2008_velocity = ao2008_re_p * kinematic_viscosity / (2 * particle_radius)


particle_settling_velocity = (
    par.particles.get_particle_settling_velocity_via_inertia(
        particle_inertia_time=particle_inertia_time,
        particle_radius=particle_radius,
        relative_velocity=iterative_settling_velocity,
        slip_correction_factor=slip_correction_factor,
        gravitational_acceleration=par.util.constants.STANDARD_GRAVITY,
        kinematic_viscosity=kinematic_viscosity,
    )
)

# %% [markdown]
# ### Comparison of Paper Values and Computed Values
# #### Property comparison analysis
#
# Read the plots at a single radius. The reference settling speed is
# reconstructed from the published particle Reynolds number, the droplet
# diameter and the air kinematic viscosity. The two reference curves therefore
# share information. In Particula the Reynolds number uses the iterative drag
# solution, while the plotted settling speed uses the inertia-based calculation.
# Their percentage departures from the references can differ at the same radius.

# %%
# Plot comparison
fig, ax = plotting.subplots(3, 1, size="wide")

ax[0].plot(
    particle_radius * 1e6,
    ao2008_re_p,
    "o-",
    color="black",
    alpha=0.6,
    label="ao2008 Re_p",
)
ax[0].plot(
    particle_radius * 1e6, re_p, "x--", color="black", label="Particula Re_p"
)
ax[0].set_title("Reynolds Number Comparison")
ax[0].set_xlabel("Particle Radius (micrometers)")
ax[0].set_ylabel("Reynolds Number (Re_p)")
plotting.legend(ax[0])

ax[1].plot(
    particle_radius * 1e6,
    ao2008_t_p,
    "o-",
    color=plotting.COLORS["rust"],
    alpha=0.6,
    label="ao2008 t_p",
)
ax[1].plot(
    particle_radius * 1e6,
    particle_inertia_time,
    "x--",
    color=plotting.COLORS["rust"],
    label="Particula t_p",
)
ax[1].set_title("Particle Inertia Time Comparison")
ax[1].set_xlabel("Particle Radius (micrometers)")
ax[1].set_ylabel("Inertia Time (seconds)")
plotting.legend(ax[1])

ax[2].plot(
    particle_radius * 1e6,
    ao2008_velocity * 100,
    "o-",
    color=plotting.COLORS["teal"],
    alpha=0.6,
    label="ao2008 Velocity",
)
ax[2].plot(
    particle_radius * 1e6,
    particle_settling_velocity * 100,
    "x--",
    color=plotting.COLORS["teal"],
    label="Particula Velocity",
)
ax[2].set_title("Particle Settling Velocity Comparison")
ax[2].set_xlabel("Particle Radius (micrometers)")
ax[2].set_ylabel("Settling Velocity (centimeters per second)")
plotting.legend(ax[2])

plotting.fit(fig)
plt.show()

# %% [markdown]
# Table 2: Values for Reynolds number, inertia time, settling velocity, and correction factors for different particle sizes.
#
# Percents of error are calculated as:
# $$\text{Error} = \frac{\text{Computed Value} - \text{Paper Value}}{\text{Paper Value}} \times 100$$

# %%
# Calculate percent error
percent_error_re_p = 100 * (re_p - ao2008_re_p) / ao2008_re_p
percent_error_tp = 100 * (particle_inertia_time - ao2008_t_p) / ao2008_t_p
percent_error_velocity = (
    100 * (particle_settling_velocity - ao2008_velocity) / ao2008_velocity
)
percent_error_f_re_p = 100 * (f_re_p - ao2008_f_re_p) / ao2008_f_re_p

# Create DataFrame for Paper Values From Table 2
paper_values_df = pl.DataFrame(
    {
        "Radius (µm)": particle_radius * 1e6,
        "t_p (s)": ao2008_t_p,
        "Settling Velocity (cm/s)": ao2008_velocity * 100,
        "Re_p": ao2008_re_p,
        "f(Re_p)": ao2008_f_re_p,
    }
)
print("Paper Values From Table 2")
display(paper_values_df)

# print settling velocity in a table format
# Create DataFrame for Particula Computed Values
computed_values_df = pl.DataFrame(
    {
        "Radius (µm)": particle_radius * 1e6,
        "t_p (s)": particle_inertia_time,
        "Settling Velocity (cm/s)": particle_settling_velocity * 100,
        "Re_p": re_p,
        "f(Re_p)": f_re_p,
    }
)
print("Particula Computed Values")
display(computed_values_df)

# Create a DataFrame for percent errors
percent_errors_df = pl.DataFrame(
    {
        "Radius (µm)": particle_radius * 1e6,
        "Percent Error in t_p (%)": percent_error_tp,
        "Percent Error in Settling Velocity (%)": percent_error_velocity,
        "Percent Error in Re_p (%)": percent_error_re_p,
        "Percent Error in f(Re_p) (%)": percent_error_f_re_p,
    }
)
print("Percent Errors for Re_p, t_p, and Settling Velocity")
display(percent_errors_df)

# %% [markdown]
# ### Stokes Number and Velocity Comparison
#
# We calculate and compare the Stokes number and velocity for different turbulent dissipation rates.
#
# #### Significance
#
# The **Stokes number** (St) is a dimensionless parameter that characterizes the behavior of particles suspended in a fluid flow, defined as the ratio of the particle's response time to a characteristic time scale of the flow (e.g., the Kolmogorov time scale in turbulence). It indicates how much the particle's motion is influenced by the fluid's turbulence. A small Stokes number implies that the particle closely follows the fluid motion, while a large Stokes number suggests that the particle's inertia dominates, and it is less affected by the fluid fluctuations.
# By comparing the computed Stokes numbers and Stokes velocities with the values from Ayala et al. (2008), we can assess the accuracy of the `Particula` library in capturing particle dynamics within turbulent flows at different intensities (represented by different turbulent dissipation rates).
# The plots below illustrate these comparisons for three turbulent dissipation rates: 10 cm²/s³ (weak turbulence), 100 cm²/s³ (moderate turbulence), and 400 cm²/s³ (strong turbulence).
# #### Stokes-number comparison analysis
# - **Stokes Number (St):** The computed Stokes numbers show excellent agreement with the paper values across all particle sizes and turbulence levels. This consistency confirms that `Particula` accurately models the interplay between particle inertia and turbulent flow scales.
# - **Stokes Velocity (Sv):** The Stokes velocities (particle settling velocity normalized by the Kolmogorov velocity scale) also match closely with the paper values. This indicates that `Particula` effectively captures how turbulence modulates particle settling rates.
# These results validate the `Particula` library's capability to simulate particle-turbulence interactions, which are critical for understanding processes like cloud droplet collision-coalescence in atmospheric physics.

# %%
length_kolmogorov = par.gas.get_kolmogorov_length(
    kinematic_viscosity=kinematic_viscosity,
    turbulent_dissipation=turbulent_dissipation,
)

timescale_kolmogorov_10 = par.gas.get_kolmogorov_time(
    kinematic_viscosity=kinematic_viscosity,
    turbulent_dissipation=10
    * par.util.get_unit_conversion("cm^2/s^3", "m^2/s^3"),
)
velocity_kolmogorov_10 = par.gas.get_kolmogorov_velocity(
    kinematic_viscosity=kinematic_viscosity,
    turbulent_dissipation=10
    * par.util.get_unit_conversion("cm^2/s^3", "m^2/s^3"),
)
stokes_number_10 = par.particles.get_stokes_number(
    particle_inertia_time=particle_inertia_time,
    kolmogorov_time=timescale_kolmogorov_10,
)
stokes_velocity_10 = particle_settling_velocity / velocity_kolmogorov_10

# 100 cm^2/s^3
timescale_kolmogorov_100 = par.gas.get_kolmogorov_time(
    kinematic_viscosity=kinematic_viscosity,
    turbulent_dissipation=100
    * par.util.get_unit_conversion("cm^2/s^3", "m^2/s^3"),
)
velocity_kolmogorov_100 = par.gas.get_kolmogorov_velocity(
    kinematic_viscosity=kinematic_viscosity,
    turbulent_dissipation=100
    * par.util.get_unit_conversion("cm^2/s^3", "m^2/s^3"),
)
stokes_number_100 = par.particles.get_stokes_number(
    particle_inertia_time=particle_inertia_time,
    kolmogorov_time=timescale_kolmogorov_100,
)
stokes_velocity_100 = particle_settling_velocity / velocity_kolmogorov_100

# 400 cm^2/s^3
timescale_kolmogorov_400 = par.gas.get_kolmogorov_time(
    kinematic_viscosity=kinematic_viscosity,
    turbulent_dissipation=400
    * par.util.get_unit_conversion("cm^2/s^3", "m^2/s^3"),
)
velocity_kolmogorov_400 = par.gas.get_kolmogorov_velocity(
    kinematic_viscosity=kinematic_viscosity,
    turbulent_dissipation=400
    * par.util.get_unit_conversion("cm^2/s^3", "m^2/s^3"),
)
stokes_number_400 = par.particles.get_stokes_number(
    particle_inertia_time=particle_inertia_time,
    kolmogorov_time=timescale_kolmogorov_400,
)
stokes_velocity_400 = particle_settling_velocity / velocity_kolmogorov_400


# from paper

st_ao2008 = np.array(
    [
        [0.010, 0.032, 0.063],
        [0.040, 0.127, 0.253],
        [0.090, 0.285, 0.570],
        [0.160, 0.507, 1.014],
        [0.250, 0.792, 1.585],
        [0.361, 1.141, 2.282],
    ]
)
sv_ao2008 = np.array(
    [
        [1.113, 0.626, 0.442],
        [4.343, 2.442, 1.727],
        [9.385, 5.278, 3.732],
        [15.841, 8.908, 6.299],
        [23.316, 13.111, 9.271],
        [31.478, 17.701, 12.516],
    ]
)

# %% [markdown]
# ### Comparison of Stokes Number and Velocity
# We compare the Stokes number and velocity from the paper with the computed values for different turbulent dissipation rates.

# %%
# Plot Stokes number comparison
fig, ax = plotting.subplots(2, 1, size="wide")

ax[0].plot(
    particle_radius * 1e6,
    st_ao2008[:, 0],
    "o-",
    color="black",
    alpha=0.6,
    label="ao2008 St (10 cm^2/s^3)",
)
ax[0].plot(
    particle_radius * 1e6,
    stokes_number_10,
    "x--",
    color="black",
    label="Particula St (10 cm^2/s^3)",
)
ax[0].plot(
    particle_radius * 1e6,
    st_ao2008[:, 1],
    "o-",
    color=plotting.COLORS["rust"],
    alpha=0.6,
    label="ao2008 St (100 cm^2/s^3)",
)
ax[0].plot(
    particle_radius * 1e6,
    stokes_number_100,
    "x--",
    color=plotting.COLORS["rust"],
    label="Particula St (100 cm^2/s^3)",
)
ax[0].plot(
    particle_radius * 1e6,
    st_ao2008[:, 2],
    "o-",
    color=plotting.COLORS["teal"],
    alpha=0.6,
    label="ao2008 St (400 cm^2/s^3)",
)
ax[0].plot(
    particle_radius * 1e6,
    stokes_number_400,
    "x--",
    color=plotting.COLORS["teal"],
    label="Particula St (400 cm^2/s^3)",
)
ax[0].set_title("Stokes Number Comparison")
ax[0].set_xlabel("Particle Radius (micrometers)")
ax[0].set_ylabel("Stokes Number (St)")

# Plot Stokes velocity comparison
ax[1].plot(
    particle_radius * 1e6,
    sv_ao2008[:, 0],
    "o-",
    color="black",
    alpha=0.6,
    label="ao2008 Sv (10 cm^2/s^3)",
)
ax[1].plot(
    particle_radius * 1e6,
    stokes_velocity_10,
    "x--",
    color="black",
    label="Particula Sv (10 cm^2/s^3)",
)
ax[1].plot(
    particle_radius * 1e6,
    sv_ao2008[:, 1],
    "o-",
    color=plotting.COLORS["rust"],
    alpha=0.6,
    label="ao2008 Sv (100 cm^2/s^3)",
)
ax[1].plot(
    particle_radius * 1e6,
    stokes_velocity_100,
    "x--",
    color=plotting.COLORS["rust"],
    label="Particula Sv (100 cm^2/s^3)",
)
ax[1].plot(
    particle_radius * 1e6,
    sv_ao2008[:, 2],
    "o-",
    color=plotting.COLORS["teal"],
    alpha=0.6,
    label="ao2008 Sv (400 cm^2/s^3)",
)
ax[1].plot(
    particle_radius * 1e6,
    stokes_velocity_400,
    "x--",
    color=plotting.COLORS["teal"],
    label="Particula Sv (400 cm^2/s^3)",
)
ax[1].set_title("Stokes Velocity Comparison")
ax[1].set_xlabel("Particle Radius (micrometers)")
ax[1].set_ylabel("Stokes Velocity (dimensionless)")

plotting.legend(ax[1], placement="right")
plotting.fit(fig)
plt.show()

# %%
# Create DataFrame for Paper Values From Table 3 (Stokes Numbers)
stokes_number_paper_df = pl.DataFrame(
    {
        "Radius (µm)": particle_radius * 1e6,
        "St (10 cm^2/s^3)": st_ao2008[:, 0],
        "St (100 cm^2/s^3)": st_ao2008[:, 1],
        "St (400 cm^2/s^3)": st_ao2008[:, 2],
    }
)
print("Paper Values From Table 3 (Stokes Numbers)")
display(stokes_number_paper_df)

# Create DataFrame for Particula Computed Stokes Numbers
stokes_number_particula_df = pl.DataFrame(
    {
        "Radius (µm)": particle_radius * 1e6,
        "St (10 cm^2/s^3)": stokes_number_10,
        "St (100 cm^2/s^3)": stokes_number_100,
        "St (400 cm^2/s^3)": stokes_number_400,
    }
)
print("Particula Computed Stokes Numbers")
display(stokes_number_particula_df)

# Calculate percent errors for Stokes Numbers
percent_error_stokes_number_10 = (
    100 * (stokes_number_10 - st_ao2008[:, 0]) / st_ao2008[:, 0]
)
percent_error_stokes_number_100 = (
    100 * (stokes_number_100 - st_ao2008[:, 1]) / st_ao2008[:, 1]
)
percent_error_stokes_number_400 = (
    100 * (stokes_number_400 - st_ao2008[:, 2]) / st_ao2008[:, 2]
)

percent_errors_stokes_df = pl.DataFrame(
    {
        "Radius (µm)": particle_radius * 1e6,
        "Percent Error in St (10 cm^2/s^3)": percent_error_stokes_number_10,
        "Percent Error in St (100 cm^2/s^3)": percent_error_stokes_number_100,
        "Percent Error in St (400 cm^2/s^3)": percent_error_stokes_number_400,
    }
)
print("Percent Errors for Stokes Numbers")
display(percent_errors_stokes_df)


# print ao2008 values
# Create DataFrame for Paper Values From Table 3 (Scaled Velocities)
sv_paper_df = pl.DataFrame(
    {
        "Radius (µm)": particle_radius * 1e6,
        "Stokes Velocity (10 cm^2/s^3)": sv_ao2008[:, 0],
        "Stokes Velocity (100 cm^2/s^3)": sv_ao2008[:, 1],
        "Stokes Velocity (400 cm^2/s^3)": sv_ao2008[:, 2],
    }
)
print("Paper Values From Table 3 (Stokes Velocities)")
display(sv_paper_df)

# print stokes velocity in a table format
# Create DataFrame for Particula Computed Stokes Velocities
sv_particula_df = pl.DataFrame(
    {
        "Radius (µm)": particle_radius * 1e6,
        "Stokes Velocity (10 cm^2/s^3)": stokes_velocity_10,
        "Stokes Velocity (100 cm^2/s^3)": stokes_velocity_100,
        "Stokes Velocity (400 cm^2/s^3)": stokes_velocity_400,
    }
)
print("Particula Computed Stokes Velocities")
display(sv_particula_df)

# Calculate percent errors for Stokes Velocities
percent_error_sv_10 = (
    100 * (stokes_velocity_10 - sv_ao2008[:, 0]) / sv_ao2008[:, 0]
)
percent_error_sv_100 = (
    100 * (stokes_velocity_100 - sv_ao2008[:, 1]) / sv_ao2008[:, 1]
)
percent_error_sv_400 = (
    100 * (stokes_velocity_400 - sv_ao2008[:, 2]) / sv_ao2008[:, 2]
)

percent_errors_sv_df = pl.DataFrame(
    {
        "Radius (µm)": particle_radius * 1e6,
        "Percent Error in Sv (10 cm^2/s^3)": percent_error_sv_10,
        "Percent Error in Sv (100 cm^2/s^3)": percent_error_sv_100,
        "Percent Error in Sv (400 cm^2/s^3)": percent_error_sv_400,
    }
)
print("Percent Errors for Stokes Velocities")
display(percent_errors_sv_df)

# %% [markdown]
# ### Summary of Notebook Comparisons
#
# **Which input deserves a closer look?**
#
# At 40 µm radius, the iterative solution gives a particle Reynolds number
# of 0.8365 against the tabulated 0.851, about 1.7% lower. This falls in
# the range where Particula interpolates between Stokes and Schiller–Naumann
# drag. The inertia-based speed uses the Schiller–Naumann factor at that
# Reynolds number and gives 17.98 cm/s against the reconstructed 18.25 cm/s.
#
# Table 3 puts the 40 µm droplet near a change in response regime. At
# 400 cm²/s³ its calculated Stokes number is 1.001 (tabulated 1.014), so
# its response time is close to the Kolmogorov time. At 10 cm²/s³ it is
# only 0.158 (tabulated 0.160), and the droplet can respond much faster
# than that flow timescale. These comparisons check inputs to the kernel.
# Pair clustering and relative motion require separate comparisons.

# %% [markdown]
# Return to the [equation and assumptions](../../../theory/dynamics/cloud-droplet-coagulation/droplet-coagulation-kernel-ayala2008.md#fluid-and-particle-timescales) used in this comparison.
