"""Physical limits and population balances for coagulation."""

import numpy as np
from particula.dynamics.coagulation import (
    brownian_kernel,
    charged_dimensionless_kernel,
    coagulation_rate,
    turbulent_shear_kernel,
)
from particula.util.constants import BOLTZMANN_CONSTANT


def test_brownian_kernel_approaches_continuum_capture():
    """Diffusion to an absorbing sphere sets the continuum pair flux."""
    small_radius = 10e-6  # m
    small_diffusivity = 1e-12  # m²/s
    kernel = brownian_kernel.get_brownian_kernel(
        particle_radius=small_radius * np.array([1.0, 2.0]),
        diffusivity_particle=small_diffusivity * np.array([1.0, 0.5]),
        g_collection_term_particle=np.array([2e-8, 3e-8]),  # m
        mean_thermal_speed_particle=np.array([5e-5, 2e-5]),  # m/s
    )

    # Smoluchowski's capture flux is 4π times contact radius and relative
    # diffusivity. With D ∝ 1/r, the two self-pair fluxes are equal.
    expected = (
        np.pi
        * small_radius
        * small_diffusivity
        * np.array([[16.0, 18.0], [18.0, 16.0]])
    )
    # Allow the small kinetic and finite collection-distance corrections.
    np.testing.assert_allclose(kernel, expected, rtol=0.006, atol=0.0)


def test_brownian_system_state_respects_ballistic_sticking_probability():
    """At low pressure the collision area times relative speed sets the rate."""
    radius = 5e-9  # m
    mass = (4 / 3) * np.pi * radius**3 * 1000.0  # kg
    temperature = 298.15  # K
    sticking_probability = 0.25
    kernel = brownian_kernel.get_brownian_kernel_via_system_state(
        particle_radius=radius,
        particle_mass=mass,
        temperature=temperature,
        pressure=1000.0,  # Pa
        alpha_collision_efficiency=sticking_probability,
    )

    # For two identical Maxwellian particles the reduced mass is m/2.
    relative_speed = np.sqrt(
        16 * BOLTZMANN_CONSTANT * temperature / (np.pi * mass)
    )
    expected = np.pi * (2 * radius) ** 2 * relative_speed * sticking_probability
    # The residual diffusive resistance at this state is below 1e-5.
    np.testing.assert_allclose(kernel, [[expected]], rtol=1e-5, atol=0.0)


def test_turbulent_shear_kernel_scales_with_dissipation():
    """Sixteenfold dissipation quadruples shear-driven collision rates."""
    radii = np.array([0.8e-6, 1.6e-6])  # m
    viscosity = 1.5e-5  # m²/s
    dissipation = 2.5e-5  # m²/s³
    baseline = turbulent_shear_kernel.get_turbulent_shear_kernel_st1956(
        radii, dissipation, viscosity
    )
    stronger = turbulent_shear_kernel.get_turbulent_shear_kernel_st1956(
        radii, 16 * dissipation, viscosity
    )
    still = turbulent_shear_kernel.get_turbulent_shear_kernel_st1956(
        radii, 0.0, viscosity
    )

    assert np.all(baseline > 0.0)
    np.testing.assert_allclose(stronger, 4 * baseline, rtol=1e-12, atol=0.0)
    np.testing.assert_array_equal(still, np.zeros((2, 2)))


def test_turbulent_shear_system_state_uses_fluid_density():
    """At fixed temperature, pair rates scale with the square root of density."""
    radii = np.array([1e-6, 2e-6])  # m
    dissipation = 1e-4  # m²/s³
    temperature = 298.15  # K
    thinner = turbulent_shear_kernel.get_turbulent_shear_kernel_st1956_via_system_state(
        radii, dissipation, temperature, 0.8
    )
    denser = turbulent_shear_kernel.get_turbulent_shear_kernel_st1956_via_system_state(
        radii, dissipation, temperature, 1.8
    )

    # Dynamic viscosity is fixed at constant temperature. ν = μ/ρ.
    assert np.all(thinner > 0.0)
    np.testing.assert_allclose(denser, 1.5 * thinner, rtol=1e-12, atol=0.0)


def test_hard_sphere_kernel_reaches_both_transport_limits():
    """Recover the continuum and free-molecular scalings of H."""
    diffusive_knudsen = np.array([1e-4, 1e4])
    kernel = charged_dimensionless_kernel.get_hard_sphere_kernel(
        diffusive_knudsen
    )

    # Gopalakrishnan and Hogan (2012), the limits underlying their Eq. (5).
    expected = [4 * np.pi * 1e-8, np.sqrt(8 * np.pi) * 1e4]
    # Finite-Kn corrections to the asymptotes at these inputs are O(1e-4).
    np.testing.assert_allclose(kernel, expected, rtol=5e-4, atol=0.0)


def test_gopalakrishnan_kernel_uses_hard_sphere_at_weak_attraction():
    """At fixed Kn_D, repulsion and weak attraction share the normalized fit."""
    diffusive_knudsen = np.full(4, 0.5)
    potential_ratio = np.array([-1.0, 0.25, 0.5, 1.0])
    kernel = charged_dimensionless_kernel.get_coulomb_kernel_gopalakrishnan2012(
        diffusive_knudsen, potential_ratio
    )

    # Published hard-sphere fit (Gopalakrishnan and Hogan 2012, Eq. 5) at 0.5.
    np.testing.assert_allclose(
        kernel[:3], [1.65971644] * 3, rtol=1e-8, atol=0.0
    )
    assert kernel[3] > kernel[2]


def test_chahl_kernel_enhancement_weakens_toward_free_molecular_limit():
    """Strong attraction yields a near-free-molecular excess that declines."""
    diffusive_knudsen = np.array([5.0, 1000.0])
    potential_ratio = np.full(2, 10.0)
    kernel = charged_dimensionless_kernel.get_coulomb_kernel_chahl2019(
        diffusive_knudsen, potential_ratio
    )

    # Both states are in the unscreened fit range of Chahl and Gopalakrishnan
    # (2019). Normalize by the analytic free-molecular asymptote.
    enhancement = kernel / (np.sqrt(8 * np.pi) * diffusive_knudsen)
    assert enhancement[0] > enhancement[1] > 1.0


def test_discrete_coagulation_loss_counts_both_particles_per_event():
    """Count both parents in a self-collision and one in each cross-collision."""
    concentration = np.array([2e6, 3e6, 0.0])  # m⁻³
    self_kernel, cross_kernel = 1.5e-15, 4e-15  # m³/s
    kernel = np.array(
        [
            [self_kernel, cross_kernel, 0.0],
            [cross_kernel, 0.0, 0.0],
            [0.0, 0.0, self_kernel],
        ]
    )

    loss = coagulation_rate.get_coagulation_loss_rate_discrete(
        concentration, kernel
    )

    self_events = 0.5 * self_kernel * concentration[0] ** 2
    cross_events = cross_kernel * concentration[0] * concentration[1]
    expected = [2 * self_events + cross_events, cross_events, 0.0]  # m⁻³ s⁻¹
    np.testing.assert_allclose(loss, expected, rtol=1e-12, atol=0.0)


def test_continuous_coagulation_loss_integrates_nonuniform_radius_grid():
    """A constant kernel weights each radius by the integrated population."""
    radius_scale = 1e-6  # m
    radius = np.array([1.0, 2.0, 5.0]) * radius_scale
    density_scale = 2e12  # m⁻⁴, number per unit air volume and radius
    concentration = density_scale * (radius / radius_scale)
    collision_kernel = 4e-16  # m³/s
    loss = coagulation_rate.get_coagulation_loss_rate_continuous(
        radius, concentration, np.full((3, 3), collision_kernel)
    )

    # ∫ x dx over [1, 5] is 12. Trapezoids integrate this linear PDF exactly.
    total_number_density = 12 * density_scale * radius_scale  # m⁻³
    expected = collision_kernel * total_number_density * concentration
    np.testing.assert_allclose(loss, expected, rtol=1e-12, atol=0.0)
