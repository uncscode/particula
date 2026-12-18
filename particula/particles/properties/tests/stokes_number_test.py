"""Tests for the stokes_number module."""

import numpy as np
import pytest
from particula.particles.properties.stokes_number import get_stokes_number


def test_get_stokes_number_scalar():
    """Test get_stokes_number with scalar inputs."""
    particle_inertia_time = 0.02  # s
    kolmogorov_time = 0.005  # s

    expected = particle_inertia_time / kolmogorov_time
    result = get_stokes_number(particle_inertia_time, kolmogorov_time)

    assert np.isclose(result, expected, atol=1e-10)


def test_get_stokes_number_array():
    """Test get_stokes_number with NumPy array inputs."""
    particle_inertia_time = np.array([0.02, 0.03])
    kolmogorov_time = np.array([0.005, 0.004])

    expected = particle_inertia_time / kolmogorov_time
    result = get_stokes_number(particle_inertia_time, kolmogorov_time)

    assert np.allclose(result, expected, atol=1e-10)


def test_get_stokes_number_invalid():
    """Test that get_stokes_number raises errors for invalid inputs."""
    with pytest.raises(ValueError):
        get_stokes_number(-0.02, 0.005)  # Negative inertia time

    with pytest.raises(ValueError):
        get_stokes_number(0.02, -0.005)  # Negative Kolmogorov time

    with pytest.raises(ValueError):
        get_stokes_number(0.02, 0)  # Zero Kolmogorov time (division by zero)


def test_stokes_number_across_cloud_droplet_sizes_and_dissipation():
    """Reproduce the dimensionless St columns in Ayala et al. (2008).

    Part 1, §§2.1–2.2, Tables 1–3 and Eqs. (1), (2) and (5),
    https://doi.org/10.1088/1367-2630/10/7/075015. Use the Stokes
    response time before nonlinear drag correction and unrounded air
    turnover times. Allow one last printed digit in Table 3, whose
    entries do not all round to the nearest 0.001. At each dissipation
    rate, the unrounded ratios to the 10 µm row are perfect squares
    because inertia scales with radius squared. A synthetic 5 ms
    response spans 1/20, 1/10 and 1/4 of the specified turnover
    times, fixing the absolute scale independently of table rounding.
    """
    radius = np.arange(10, 61, 10)[:, None] * 1e-6  # m
    viscosity = 1.7e-5  # m²/s
    dissipation = np.array([0.001, 0.01, 0.04])  # m²/s³
    response = 2 * 1000 * radius**2 / (9 * viscosity)  # density ratio 1000
    turnover = np.sqrt(viscosity / dissipation)
    stokes = get_stokes_number(response, turnover)
    np.testing.assert_allclose(
        stokes,
        [
            [0.010, 0.032, 0.063],
            [0.040, 0.127, 0.253],
            [0.090, 0.285, 0.570],
            [0.160, 0.507, 1.014],
            [0.250, 0.792, 1.585],
            [0.361, 1.141, 2.282],
        ],
        rtol=0,
        atol=0.001,
    )
    # The ratio uses only unrounded float64 values.
    np.testing.assert_allclose(
        stokes[1:] / stokes[0],
        np.broadcast_to([[4], [9], [16], [25], [36]], (5, 3)),
        rtol=1e-14,
        atol=0,
    )
    np.testing.assert_allclose(
        get_stokes_number(0.005, np.array([0.1, 0.05, 0.02])),
        [0.05, 0.1, 0.25],
        rtol=1e-14,
        atol=0,
    )
