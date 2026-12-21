"""Test Brownian module functions."""

# pylint: disable=protected-access

import numpy as np
import pytest
from particula.dynamics.coagulation import brownian_kernel
from particula.util.constants import BOLTZMANN_CONSTANT


def test_mean_free_path_l_single_value():
    """Test mean_free_path_l with single float inputs for diffusivity and mean
    thermal speed.
    """
    diffusivity_particle = 1.0e-5  # example diffusivity [m^2/s]
    mean_thermal_speed_particle = 100  # example speed [m/s]
    expected_path = (
        8 * diffusivity_particle / (np.pi * mean_thermal_speed_particle)
    )
    value = brownian_kernel._mean_free_path_l(
        diffusivity_particle, mean_thermal_speed_particle
    )
    assert np.isclose(value, expected_path, rtol=1e-14, atol=0)


def test_mean_free_path_l_array_input():
    """Test mean_free_path_l with numpy array inputs for diffusivity and mean
    thermal speed.
    """
    diffusivity_particle = np.array([1.0e-5, 1.0e-4])
    mean_thermal_speed_particle = np.array([100, 200])
    expected_path = (
        8 * diffusivity_particle / (np.pi * mean_thermal_speed_particle)
    )
    value = brownian_kernel._mean_free_path_l(
        diffusivity_particle, mean_thermal_speed_particle
    )
    np.testing.assert_allclose(value, expected_path, rtol=1e-6)


def test_mean_free_path_l_input_validation():
    """Ensure that providing incorrect input types to mean_free_path_l raises a
    TypeError.
    """
    with pytest.raises(TypeError):
        brownian_kernel._mean_free_path_l("not a number", "also not a number")


def test_g_collection_term_single_value():
    """Test g_collection_term with single float inputs for mean free path and
    radius of particles.
    """
    mean_free_path_particle = 6.085302617379366e-08  # mean free path in meters
    particle_radius = 1e-5  # radius in meters
    expected_value = (
        (2 * particle_radius + mean_free_path_particle) ** 3
        - (4 * particle_radius**2 + mean_free_path_particle**2) ** (3 / 2)
    ) / (6 * particle_radius * mean_free_path_particle) - 2 * particle_radius
    value = brownian_kernel._g_collection_term(
        mean_free_path_particle, particle_radius
    )
    assert np.isclose(value, expected_value, rtol=1e-9, atol=0)


def test_g_collection_term_array_input():
    """Test g_collection_term with numpy array inputs for mean free path and
    radius of particles.
    """
    mean_free_path_particle = np.array([0.0005, 0.0005])
    particle_radius = np.array([0.0001, 0.0002])
    expected_value = (
        (2 * particle_radius + mean_free_path_particle) ** 3
        - (4 * particle_radius**2 + mean_free_path_particle**2) ** (3 / 2)
    ) / (6 * particle_radius * mean_free_path_particle) - 2 * particle_radius
    value = brownian_kernel._g_collection_term(
        mean_free_path_particle, particle_radius
    )
    np.testing.assert_allclose(value, expected_value, rtol=1e-6)


def test_g_collection_term_input_validation():
    """Ensure that providing incorrect input types to g_collection_term raises
    a TypeError.
    """
    with pytest.raises(TypeError):
        brownian_kernel._g_collection_term("not a number", "also not a number")


def test_g_collection_term_zero_radius():
    """Test that g_collection_term handles a case where the radius is zero
    without crashing.
    """
    mean_free_path_particle = 0.0005
    particle_radius = 0.0
    with pytest.raises(ZeroDivisionError):
        brownian_kernel._g_collection_term(
            mean_free_path_particle, particle_radius
        )


def test_brownian_diffusivity_single_value():
    """Test brownian_diffusivity with single float inputs for temperature and
    aerodynamic mobility.
    """
    temperature = 298  # example temperature in Kelvin
    aerodynamic_mobility = 1.5e-9  # mobility in s/kg
    expected_diffusivity = (
        float(BOLTZMANN_CONSTANT) * temperature * aerodynamic_mobility
    )
    value = brownian_kernel._brownian_diffusivity(
        temperature, aerodynamic_mobility
    )
    assert np.isclose(value, expected_diffusivity, rtol=1e-14, atol=0)


def test_brownian_diffusivity_array_input():
    """Test brownian_diffusivity with numpy array inputs for temperature and
    aerodynamic mobility.
    """
    temperature = np.array([298, 300])
    aerodynamic_mobility = np.array([1.5e-9, 2.0e-9])
    expected_diffusivity = (
        float(BOLTZMANN_CONSTANT) * temperature * aerodynamic_mobility
    )
    value = brownian_kernel._brownian_diffusivity(
        temperature, aerodynamic_mobility
    )
    np.testing.assert_allclose(value, expected_diffusivity, rtol=1e-6)


def test_brownian_coagulation_kernel_basic():
    """Test brownian_coagulation_kernel with basic input values."""
    particle_radius = np.array([1e-9, 2e-9])  # radii in meters
    diffusivity_particle = np.array([1e-12, 1e-12])  # diffusivity in m^2/s
    g_collection_term_particle = np.array([0.5, 0.5])  # m
    mean_thermal_speed_particle = np.array([100, 100])  # speed in m/s
    alpha_collision_efficiency = np.array([1.0, 1.0])  # dimensionless

    # Calculate expected values
    expected_kernel = np.array(
        [[1.77697548e-15, 3.99769516e-15], [3.99769516e-15, 7.10577039e-15]]
    )

    result_kernel = brownian_kernel.get_brownian_kernel(
        particle_radius,
        diffusivity_particle,
        g_collection_term_particle,
        mean_thermal_speed_particle,
        alpha_collision_efficiency,
    )

    np.testing.assert_allclose(result_kernel, expected_kernel, rtol=1e-6)


def test_brownian_coagulation_kernel_with_defaults():
    """Test that default parameters are handled correctly."""
    particle_radius = np.array([1e-9])  # single radius
    diffusivity_particle = np.array([1e-12])  # single diffusivity
    g_collection_term_particle = np.array([0.5])  # single collection term
    mean_thermal_speed_particle = np.array([100])  # single speed

    # expected result for a single input with default alpha
    expected_kernel = np.array([[1.77697548e-15]])

    result_kernel = brownian_kernel.get_brownian_kernel(
        particle_radius,
        diffusivity_particle,
        g_collection_term_particle,
        mean_thermal_speed_particle,
    )
    np.testing.assert_allclose(
        result_kernel, expected_kernel, rtol=1e-8, atol=0
    )


def test_brownian_coagulation_kernel_input_validation():
    """Ensure that providing incorrect input types raises a TypeError."""
    with pytest.raises(TypeError):
        brownian_kernel.get_brownian_kernel(
            "not a number", "not a number", "not a number", "not a number"
        )


def test_brownian_coagulation_kernel_via_system_state_basic():
    """Test the complete system function with basic input values."""
    # diameters, 2 nm, 1 um, 20 um
    particle_radius = np.array([1e-9, 5e-7, 10e-6])  # radii in meters
    particle_mass = 4 / 3 * np.pi * particle_radius**3 * 1000  # mass in kg
    temperature = 298  # temperature in Kelvin
    pressure = 101325  # pressure in Pascal
    alpha_collision_efficiency = np.array([1.0, 1.0, 1.0])  # dimensionless

    # Seinfeld and Pandis Table 13.3, larger particles seem off by 2x
    # table 13.3
    # [8.9e-16, 7.8e-12, 17e-9],
    # [7.8e-12, 6.9e-16, 3.9e-15],
    # [17e-9, 3.9e-15, 6.0e-16]
    expected_output = np.array(
        [
            [8.88541843e-16, 7.57666671e-12, 1.64739803e-10],
            [7.57666671e-12, 6.80940034e-16, 3.82064762e-15],
            [1.64739803e-10, 3.82064762e-15, 5.99655468e-16],
        ]
    )

    # Call the system function
    result = brownian_kernel.get_brownian_kernel_via_system_state(
        particle_radius,
        particle_mass,
        temperature,
        pressure,
        alpha_collision_efficiency,
    )

    # Assert to check if the calculated results match expected results closely
    np.testing.assert_allclose(result, expected_output, rtol=1e-6)


def test_brownian_coagulation_kernel_via_system_state_input_validation():
    """Ensure that providing incorrect input types or sizes raises appropriate
    errors.
    """
    with pytest.raises(TypeError):
        brownian_kernel.get_brownian_kernel_via_system_state(
            particle_radius="not a number",
            particle_mass="not a number",
            temperature="not a number",
            pressure="not a number",
            alpha_collision_efficiency="not a number",
        )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_supplied_collection_lengths(mode):
    """Match diffusive and ballistic resistances for equal and unequal pairs."""
    from particula import citations, dynamics

    radius = np.array([2e-8, 5e-8])
    diffusion = np.array([3e-9, 1e-9])
    lengths = np.array([3e-8, 4e-8])
    speed = np.array([0.4, 0.3])
    with citations.collect() as run:
        kernel = dynamics.get_brownian_kernel(
            radius, diffusion, lengths, speed, 0.5, algorithm_mode=mode
        )
    for j, delta, relative in [
        (0, np.sqrt(2) * 3e-8, np.sqrt(2) * 0.4),
        (1, 5e-8, 0.5),
    ]:
        contact = radius[0] + radius[j]
        outer = 4 * np.pi * (diffusion[0] + diffusion[j]) * (contact + delta)
        inner = np.pi * contact**2 * 0.5 * relative
        assert kernel[0, j] == pytest.approx(
            1 / (1 / outer + 1 / inner), rel=2e-15, abs=0
        )
    assert run.cite().snapshots()[0].data()["observed"] == [
        f"coagulation.brownian.kernel.{mode}"
    ]


def test_broadcast_fallback_credits_only_returned_kernel():
    """A scalar supplied speed triggers the reference broadcast for two radii."""
    from particula import citations, dynamics

    args = (
        np.array([2e-8, 5e-8]),
        np.array([3e-9, 1e-9]),
        np.array([3e-8, 4e-8]),
        0.5,
    )
    with citations.collect() as run:
        actual = dynamics.get_brownian_kernel(*args)
    np.testing.assert_array_equal(
        actual, dynamics.get_brownian_kernel(*args, algorithm_mode="reference")
    )
    assert run.cite().snapshots()[0].data()["observed"] == [
        "coagulation.brownian.kernel.reference"
    ]


def test_pair_credit_requires_physical_inputs():
    """A zero length is valid. Invalid inputs retain their numerical behavior."""
    from particula import citations, dynamics

    pair = dynamics.get_brownian_kernel
    with citations.collect() as run:
        assert pair(2e-8, 3e-9, 0.0, 0.4, algorithm_mode="reference")[0, 0] > 0
        assert pair(2e-8, 3e-9, 3e-8, 0.4, -0.5)[0, 0] < 0
        assert pair(2e-8, 3e-9, -3e-8, 0.4)[0, 0] > 0
        with pytest.warns(RuntimeWarning, match="divide by zero"):
            zero = dynamics.get_brownian_kernel_via_system_state(
                np.array([2e-8]), np.array([1e-18]), 300.0, 101325.0, 0.0
            )
    np.testing.assert_array_equal(zero, np.zeros((1, 1)))
    assert run.cite().snapshots()[0].data()["observed"] == [
        "coagulation.brownian.kernel.reference"
    ]


def test_system_fallback_after_optimized_return():
    """A Boolean efficiency array requires the reference implementation."""
    from particula import citations, dynamics

    system = dynamics.get_brownian_kernel_via_system_state
    args = np.array([2e-8]), np.array([1e-18]), 300.0, 101325.0
    with citations.collect() as run:
        optimized = system(*args)
        fallback = system(*args, alpha_collision_efficiency=np.array(True))
    np.testing.assert_allclose(fallback, optimized, rtol=2e-15, atol=0)
    observed = run.cite().snapshots()[0].data()["observed"]
    assert "coagulation.brownian.kernel.optimized" in observed
    assert "coagulation.brownian.kernel.reference" in observed
