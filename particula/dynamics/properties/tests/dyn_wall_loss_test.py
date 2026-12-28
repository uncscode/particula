"""Test the wall loss functions."""
# pylint: disable=R0801

import numpy as np
import pytest
from particula.dynamics.properties.wall_loss_coefficient import (
    get_cylindrical_wall_loss_coefficient,
    get_rectangle_wall_loss_coefficient,
    get_rectangle_wall_loss_coefficient_via_system_state,
    get_spherical_wall_loss_coefficient,
    get_spherical_wall_loss_coefficient_via_system_state,
)
from scipy.integrate import quad


@pytest.mark.parametrize(
    "eddy, diffusion, settling, radius",
    [(1.5, 0.01, 0.05, 2.0), (1e-2, 5e-6, 1e-4, 0.5)],
)
def test_spherical_wall_loss_coefficient(eddy, diffusion, settling, radius):
    """Average opposing surface fluxes over the sphere's direction cosine."""
    speed = 2 * np.sqrt(eddy * diffusion) / np.pi

    def mean_flux(mu):
        normal = settling * mu
        return normal / (2 * np.tanh(normal / (2 * speed)))

    expected = 3 / radius * quad(mean_flux, 0, 1)[0]
    actual = get_spherical_wall_loss_coefficient(
        eddy, diffusion, settling, radius
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


def test_rectangle_wall_loss():
    """Test the rectangular wall loss coefficient function."""
    # Test case with hypothetical values
    ktp_value = 1.5  # Example value
    diffusion_coefficient_value = 0.01  # Example value
    settling_velocity_value = 0.05  # Example value
    dimension = (1.0, 1.0, 1.0)  # Example value

    expected_output = 0.47312  # This is a hypothetical value.

    # Call the function with the test case
    calculated_output = get_rectangle_wall_loss_coefficient(
        ktp_value,
        diffusion_coefficient_value,
        settling_velocity_value,
        dimension,
    )

    # Assertion to check if the calculated output matches the expected output
    assert np.isclose(calculated_output, expected_output, rtol=1e-4)


def test_rectangle_example():
    """Check the example using the separate floor and ceiling fluxes."""
    speed = 2 * np.sqrt(1e-3 * 1e-5) / np.pi
    settling = 2e-4
    floor = -settling / np.expm1(-settling / speed)
    ceiling = settling / np.expm1(settling / speed)
    expected = 2 * speed * (1 / 1.0 + 1 / 0.5) + (floor + ceiling) / 0.5
    actual = get_rectangle_wall_loss_coefficient(
        1e-3, 1e-5, settling, (1.0, 0.5, 0.5)
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


def test_spherical_system_state():
    """Test the spherical wall loss coefficient function via system state."""
    # inpust
    wall_eddy = 1.5  # Example value
    radii1 = np.array([1e-9, 1e-6, 1e-3])  # Example value
    densities = np.array([1000, 1000, 1000])  # Example value
    temperature = 298.15  # Example value
    pressure = 101325  # Example value
    chamber_radius = 2.0  # Example value

    result = get_spherical_wall_loss_coefficient_via_system_state(
        wall_eddy_diffusivity=wall_eddy,
        particle_radius=radii1,
        particle_density=densities,
        temperature=temperature,
        pressure=pressure,
        chamber_radius=chamber_radius,
    )

    # Independent surface averages using the same diffusion and settling.
    expected_output = np.array([1.34173805e-03, 4.83506427e-05, 4.44868085e01])
    np.testing.assert_allclose(result, expected_output, rtol=1e-8, atol=0)


def test_rectangle_system_state():
    """Test the rectangular wall loss coefficient function via system state."""
    # inpust
    wall_eddy = 1.5  # Example value
    radii2 = np.array([1e-9, 1e-6, 1e-3])  # Example value
    densities = np.array([1000, 1000, 1000])  # Example value
    temperature = 298.15  # Example value
    pressure = 101325  # Example value
    dimensions = (1.0, 1.0, 1.0)  # Example value

    result = get_rectangle_wall_loss_coefficient_via_system_state(
        wall_eddy_diffusivity=wall_eddy,
        particle_radius=radii2,
        particle_density=densities,
        temperature=temperature,
        pressure=pressure,
        chamber_dimensions=dimensions,
    )

    expected_output = np.array([5.36695219e-03, 1.39727287e-04, 1.18631490e02])
    assert np.allclose(result, expected_output, rtol=1e-4)


def test_cylinder_surface_integral():
    """Sum the side, floor, and ceiling fluxes from Crump and Seinfeld Eq. 31."""
    eddy, radius, height = 0.1, 0.4, 1.3
    diffusion = np.array([1e-5, 1e-5, 0])
    settling = np.array([0.0, 0.002, 0.002])
    scale = np.sqrt(eddy * diffusion[0])
    side_area = 2 * np.pi * radius * height
    cap_area = np.pi * radius**2
    volume = cap_area * height
    vertical_flux = 2 * scale / np.pi
    exponent = np.pi * settling[1] / (2 * scale)
    floor = -settling[1] / np.expm1(-exponent)
    ceiling = settling[1] / np.expm1(exponent)
    expected = np.array(
        [
            vertical_flux * (side_area + 2 * cap_area) / volume,
            (vertical_flux * side_area + (floor + ceiling) * cap_area) / volume,
            settling[2] * cap_area / volume,
        ]
    )
    actual = get_cylindrical_wall_loss_coefficient(
        eddy, diffusion, settling, radius, height
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
