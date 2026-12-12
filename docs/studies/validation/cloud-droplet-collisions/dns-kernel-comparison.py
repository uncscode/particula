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
# # Cloud-droplet collision kernel against DNS
#
# How closely does Particula reproduce the published model for collisions
# with a 30 µm droplet in turbulence? Figure 18(a) of
# [Ayala, Rosa and Wang (2008)](https://research.me.udel.edu/lwang/reprints/njp8_7_075016.pdf#page=32)
# shows both the geometric model curve and the dynamic collision rates
# measured in direct numerical simulation (DNS). Comparing with both reveals
# where the model itself differs from DNS.
#
# ## Read the figure data
#
# The two CSVs were extracted from the vector paths in Figure 18(a). The DNS
# values use error-bar centers at the nominal simulated radii. The half-widths
# reproduce the plotted bars. The denser model points from 26 to 34 µm use
# the paper's inset to resolve the sharp change near 30 µm.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import particula as par
import polars as pl
from particula import plotting
from particula.dynamics import get_turbulent_dns_kernel_ao2008
from particula.dynamics.coagulation.turbulent_dns_kernel.sigma_relative_velocity_ao2008 import (
    get_relative_velocity_variance,
)
from particula.util import get_unit_conversion

plt.style.use("particula.default")
data_dir = Path(__file__).resolve().parent
dns = np.loadtxt(
    data_dir / "ayala2008-fig18a-dns.csv", delimiter=",", skiprows=1
)
published = np.loadtxt(
    data_dir / "ayala2008-fig18a-model.csv", delimiter=",", skiprows=1
)
fixed_radius_um = 30.0
radii_um = np.unique(np.r_[dns[:, 0], published[:, 0], fixed_radius_um])
particle_radius = radii_um * 1e-6
fixed_index = np.flatnonzero(radii_um == fixed_radius_um).item()
turbulent_dissipation = 400 * get_unit_conversion("cm^2/s^3", "m^2/s^3")
reynolds_lambda = 72.41


def display(table):
    """Show every row and full column labels in scripts and published tables."""
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, fmt_str_lengths=60, tbl_width_chars=130
    ):
        print(table)


# %% [markdown]
# ## Calculate the geometric collision rate
#
# The explicit calculation converts the relative-velocity variance to a
# standard deviation before passing it to the collision kernel. The
# system-state helper performs the same steps. Both paths use water droplets
# at 1000 kg/m³ and air at 273 K and 1 kg/m³. The radius grid contains 30 µm
# and each DNS radius exactly, which avoids interpolating across the sharp
# equal-radius peak.


# %%
def kernel_calc(particle_radius, turbulent_dissipation, reynolds_lambda):
    # Define constants and parameters
    temperature = 273  # Temperature in Kelvin
    particle_density = 1000  # Particle density in kg/m³
    fluid_density = 1.0  # Fluid (air) density in kg/m³

    # Air transport properties.
    dynamic_viscosity = par.gas.get_dynamic_viscosity(temperature)
    kinematic_viscosity = par.gas.get_kinematic_viscosity(
        dynamic_viscosity=dynamic_viscosity, fluid_density=fluid_density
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

    # Handle radius addition properly for arrays
    collisional_radius = (
        particle_radius[:, np.newaxis] + particle_radius[np.newaxis, :]
        if isinstance(particle_radius, np.ndarray)
        else 2.0 * particle_radius
    )

    # 3. Particle inertia and settling velocity
    particle_inertia_time = par.particles.get_particle_inertia_time(
        particle_radius=particle_radius,
        particle_density=particle_density,
        fluid_density=fluid_density,
        kinematic_viscosity=kinematic_viscosity,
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

    # 4. Turbulence scales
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

    # 6. Additional turbulence-based quantities
    kolmogorov_time = par.gas.get_kolmogorov_time(
        kinematic_viscosity=kinematic_viscosity,
        turbulent_dissipation=turbulent_dissipation,
    )
    stokes_number = par.particles.get_stokes_number(
        particle_inertia_time=particle_inertia_time,
        kolmogorov_time=kolmogorov_time,
    )
    kolmogorov_length_scale = par.gas.get_kolmogorov_length(
        kinematic_viscosity=kinematic_viscosity,
        turbulent_dissipation=turbulent_dissipation,
    )
    # Keep the Taylor-scale Reynolds number supplied for the flow;
    # particle Reynolds numbers describe a different physical quantity.
    normalized_accel_variance = par.gas.get_normalized_accel_variance_ao2008(
        re_lambda=reynolds_lambda,
    )
    kolmogorov_velocity = par.gas.get_kolmogorov_velocity(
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

    # 5. Relative velocity variance
    velocity_variance = get_relative_velocity_variance(
        fluid_rms_velocity=fluid_rms_velocity,
        collisional_radius=collisional_radius,
        particle_inertia_time=particle_inertia_time,
        particle_velocity=np.abs(particle_settling_velocity),
        taylor_microscale=taylor_microscale,
        eulerian_integral_length=eulerian_integral_length,
        lagrangian_integral_time=lagrangian_integral_time,
        lagrangian_taylor_microscale_time=lagrangian_taylor_microscale_time,
    )

    # Compute Kernel Values
    kernel_values = get_turbulent_dns_kernel_ao2008(
        particle_radius=particle_radius,
        velocity_dispersion=np.sqrt(velocity_variance),
        particle_inertia_time=particle_inertia_time,
        stokes_number=stokes_number,
        kolmogorov_length_scale=kolmogorov_length_scale,
        reynolds_lambda=reynolds_lambda,
        normalized_accel_variance=normalized_accel_variance,
        kolmogorov_velocity=kolmogorov_velocity,
        kolmogorov_time=kolmogorov_time,
    )

    return kernel_values


kernel_values = kernel_calc(
    particle_radius, turbulent_dissipation, reynolds_lambda
)
kernel_via_system_state = (
    par.dynamics.get_turbulent_dns_kernel_ao2008_via_system_state(
        particle_radius=particle_radius,
        particle_density=1000,
        fluid_density=1.0,
        temperature=273,
        turbulent_dissipation=turbulent_dissipation,
        re_lambda=reynolds_lambda,
        relative_velocity=0.0,
    )
)
np.testing.assert_allclose(
    kernel_values, kernel_via_system_state, rtol=1e-12, atol=0
)
particula_curve = kernel_via_system_state[:, fixed_index] * get_unit_conversion(
    "m^3/s", "cm^3/s"
)

# %% [markdown]
# ## Compare the model curve with the DNS points
#
# The first panel spans the full radius range. The second magnifies the
# near-equal pairs, for which differential settling is small. The lines
# show geometric collision rates. The points and bars show the digitized
# DNS results.

# %%
fig, axes = plotting.subplots(1, 2, size="wide")
for ax in axes:
    ax.plot(
        published[:, 0],
        published[:, 1],
        color=plotting.COLORS["indigo"],
        linestyle="--",
        label="Published model",
    )
    ax.plot(
        radii_um,
        particula_curve,
        color=plotting.COLORS["rust"],
        label="Particula",
    )
    ax.errorbar(
        dns[:, 0],
        dns[:, 1],
        yerr=dns[:, 2],
        color=plotting.COLORS["teal"],
        fmt="o",
        markersize=4,
        capsize=3,
        label="DNS",
    )
    ax.set_xlabel("Second droplet radius (µm)")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("Collision kernel (cm³/s)")
axes[0].set_title("Fixed 30 µm droplet")
axes[1].set_title("Near-equal radii")
axes[1].set(xlim=(26, 34), ylim=(0, 0.001))
plotting.legend(axes[0], loc="upper left")
plotting.fit(fig)
plt.show()

# %% [markdown]
# ## Read the differences
#
# The table compares the rates at the same droplet radii. A small difference
# from the paper's curve tests equation reproduction. A difference from the
# DNS points also reflects the model's assumptions and its approximation of
# near-equal pairs.

# %%
at_dns = np.searchsorted(radii_um, dns[:, 0])
published_at_dns = np.interp(dns[:, 0], published[:, 0], published[:, 1])
particula_at_dns = particula_curve[at_dns]
errors = pl.DataFrame(
    {
        "Radius (µm)": dns[:, 0],
        "DNS (cm³/s)": dns[:, 1],
        "Published model (cm³/s)": published_at_dns,
        "Particula (cm³/s)": particula_at_dns,
        "Particula vs DNS (%)": 100 * (particula_at_dns / dns[:, 1] - 1),
    }
)
display(errors.select(pl.all().round(6)))

uniform = np.isclose(published[:, 0] * 4, np.round(published[:, 0] * 4))
sampled = published[uniform]
particula_at_model = particula_curve[np.searchsorted(radii_um, sampled[:, 0])]
relative_error = np.abs(particula_at_model / sampled[:, 1] - 1)
print(
    f"Mean absolute difference from the published curve: {100 * relative_error.mean():.2f}%"
)

# %% [markdown]
# Reproducing the published model leaves a sizable discrepancy with DNS for
# nearly equal droplets. Across the sampled quarter-micrometer grid, the
# mean absolute percentage difference between Particula and the digitized
# model curve is 3.44%. At exactly 30 µm, however, the calculated kernel is
# 0.000192 cm³/s against 0.000337 cm³/s in DNS, about 43% below the point.
# At 32.5 µm the shortfall is still about 40%. The digitized error bars at
# these two radii are much smaller than the model–DNS gaps. At 60 µm the
# calculated value is about 5% above DNS. Thus the discrepancy depends on
# the partner size even in this one flow and fixed-collector comparison.

# See the [geometric collision kernel derivation](../../../theory/dynamics/cloud-droplet-coagulation/droplet-coagulation-kernel-ayala2008.md#geometric-collision-kernel)
# for the factors that control the peak and the limits of the model.
