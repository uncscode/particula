# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Configure chamber loss without a unit mismatch
#
# A chamber radius entered in centimetres instead of metres changes the physical
# problem. First check unit conversions in a sphere and a box. Then use
# particles with opposite charges to check the electric field configuration
# in those chambers and an upright cylinder.

# %% [markdown]
# ## Use a known population for the configuration check
#
# Run with Particula and its example dependencies installed, including the unit
# conversion dependency. The native preset supplies a discrete, two-mode population
# for the spherical rate calculation. Temperature is 298 K and pressure 101325 Pa;
# this page does not evolve that population.

# %%
import numpy as np
import particula as par

# Light-weight particle distribution for rate calculations
particle = par.particles.create_lognormal_binned_particle_data(
    distribution_type="discrete"
)
T = 298.0  # K
P = 101325.0  # Pa

# %% [markdown]
# ## Convert geometry and the wall-mixing coefficient explicitly
#
# The spherical builder converts 3.6 h⁻¹ to 10⁻³ s⁻¹ and 60 cm to 0.6 m.
# The wall eddy parameter in this model has units s⁻¹; it is not a gas diffusivity
# in m² s⁻¹. The discrete rate is concentration change per bin in m⁻³ s⁻¹.
# A tiny first-bin rate can reflect negligible occupancy, so it is not a summary
# of loss across the whole distribution.

# %%
spherical = (
    par.dynamics.SphericalWallLossBuilder()
    .set_wall_eddy_diffusivity(3.6, "1/hr")
    .set_chamber_radius(60.0, "cm")
    .build()
)

rate = spherical.rate(particle=particle, temperature=T, pressure=P)

print("eddy diffusivity [1/s]", f"{spherical.wall_eddy_diffusivity:.3e}")
print("chamber radius [m]", f"{spherical.chamber_radius:.2f}")
print("distribution type", spherical.distribution_type)
print("rate[0]", f"{rate[0]:.3e} m^-3 s^-1")

# %% [markdown]
# ## Express the same choices as a configuration dictionary
#
# The factory constructs a rectangular strategy with dimensions 1.8 × 1.5 × 1.2 m
# and coefficient 1.2 h⁻¹ = 3.333…×10⁻⁴ s⁻¹. It selects particle-resolved semantics,
# but no resolved population is advanced here. Strategy configuration and the
# representation of the data must match when the strategy is used.

# %%
factory = par.dynamics.WallLossFactory()

rectangular = factory.get_strategy(
    "rectangular",
    {
        "wall_eddy_diffusivity": 1.2,
        "wall_eddy_diffusivity_units": "1/hr",
        "chamber_dimensions": (180.0, 150.0, 120.0),
        "chamber_dimensions_units": "cm",
        "distribution_type": "particle_resolved",
    },
)

print("rectangular dims [m]", rectangular.chamber_dimensions)
print("distribution type", rectangular.distribution_type)
print("diffusivity [1/s]", f"{rectangular.wall_eddy_diffusivity:.3e}")

# %% [markdown]
# ## Check a horizontal field in all three chambers
#
# A neutral particle and two particles carrying opposite elementary charges
# all have radius 50 nm and density 1500 kg/m³. At a fixed mixing coefficient,
# a uniform field increases the loss of either charged particle. Reversing
# the charge swaps the collecting side, so both signs give the same total
# loss. Keep the charges separate until after computing the coefficients.
# Averaging them first would give zero charge and hide the effect.
#
# Enter −3 kV/m along x. For the box, x spans the 1.8 m length. The two
# curved chambers give the same total for either horizontal axis. Each row
# reports the loss coefficients in charge order −1, 0, +1. The last
# value is the zero-field control, shared by all three charges.

# %%
chambers = {
    "coupled_rectangular": {
        "chamber_dimensions": rectangular.chamber_dimensions
    },
    "coupled_spherical": {"chamber_radius": spherical.chamber_radius},
    "coupled_cylindrical": {"chamber_radius": 0.6, "chamber_height": 1.2},
}
sample = {
    "particle_radius": np.full(3, 50e-9),
    "particle_density": np.full(3, 1500.0),
    "particle_charge": np.array([-1.0, 0.0, 1.0]),
    "temperature": T,
    "pressure": P,
}
for name, geometry in chambers.items():
    settings = {
        **geometry,
        "wall_eddy_diffusivity": 0.05,
        "field_axis": "x",
        "wall_electric_field_units": "kV/m",
    }
    model = factory.get_strategy(
        name, {**settings, "wall_electric_field": -3.0}
    )
    control = factory.get_strategy(
        name, {**settings, "wall_electric_field": 0.0}
    )
    assert model.wall_electric_field == -3000.0
    coefficients = model.compute_coefficient_from_arrays(**sample)
    baseline = control.compute_coefficient_from_arrays(**sample)
    np.testing.assert_allclose(baseline, coefficients[1], rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        coefficients[0], coefficients[2], rtol=1e-12, atol=0
    )
    assert coefficients[0] > baseline[0]
    print(name, "[1/s]", coefficients, "zero field [1/s]", baseline[0])

# %% [markdown]
# ## Verify configuration before interpreting chamber decay
#
# Read across each row to see the effect of charge. Comparing rows mixes
# changes in shape and volume. In the box, either charged particle has a
# loss coefficient of 5.61 × 10⁻⁵ s⁻¹ with the field on and 1.54 × 10⁻⁵ s⁻¹
# with it off. The neutral particle stays at the zero-field rate. The
# [chamber fit](coupled_wall_fit.py) shows how to combine charge classes
# into a predicted size spectrum.
#
# For a chamber-specific study, enter measured geometry and a justified wall-mixing
# parameter, then use the [geometry comparison](wall_loss_tutorial.py) with matched
# initial populations. Vary the coefficient over its uncertainty range and compare
# size-dependent survival, rather than treating a successful builder call as a
# calibrated deposition model.
