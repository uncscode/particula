"""Tests for the aerodynamic size module."""

import numpy as np
import pytest
from particula.particles.properties.aerodynamic_size import (
    get_aerodynamic_length,
    get_aerodynamic_shape_factor,
)


def test_particle_aerodynamic_length_single_value():
    """Verify that the particle_aerodynamic_length function calculates the
    correct aerodynamic length for a single particle.
    """
    physical_length = 0.00005  # 50 micrometers
    physical_slip_correction_factor = 1.1
    aerodynamic_slip_correction_factor = 1.0
    density = 1000  # kg/m^3
    expected_length = physical_length * np.sqrt(
        (physical_slip_correction_factor / aerodynamic_slip_correction_factor)
        * (density / 1000)
    )
    actual_length = get_aerodynamic_length(
        physical_length,
        physical_slip_correction_factor,
        aerodynamic_slip_correction_factor,
        density,
    )
    assert np.isclose(actual_length, expected_length), (
        "The value does not match."
    )


def test_particle_aerodynamic_length_array_input():
    """Test that the particle_aerodynamic_length function handles numpy array
    inputs correctly.
    """
    physical_length = np.array([0.00005, 0.00007])  # Array of lengths
    physical_slip_correction_factor = np.array([1.1, 1.2])
    aerodynamic_slip_correction_factor = np.array([1.0, 1.1])
    density = np.array([1000, 1200])
    expected_length = physical_length * np.sqrt(
        (physical_slip_correction_factor / aerodynamic_slip_correction_factor)
        * (density / 1000)
    )
    actual_length = get_aerodynamic_length(
        physical_length,
        physical_slip_correction_factor,
        aerodynamic_slip_correction_factor,
        density,
    )
    assert np.allclose(actual_length, expected_length)


@pytest.mark.parametrize(
    "shape_key, expected_factor",
    [
        ("sphere", 1.0),
        ("cube", 1.08),
        ("cylinder_avg_aspect_2", 1.1),
        ("cylinder_avg_aspect_5", 1.35),
        ("cylinder_avg_aspect_10", 1.68),
        ("spheres_cluster_3", 1.15),
        ("spheres_cluster_4", 1.17),
        ("bituminous_coal", 1.08),
        ("quartz", 1.36),
        ("sand", 1.57),
        ("talc", 1.88),
    ],
)
def test_get_aerodynamic_shape_factor(shape_key, expected_factor):
    """Test the get_aerodynamic_shape_factor function."""
    actual_factor = get_aerodynamic_shape_factor(shape_key)
    assert actual_factor == expected_factor, "The shape factor does not match."


def test_get_aerodynamic_shape_factor_invalid():
    """Test that the get_aerodynamic_shape_factor function raises a ValueError
    for unknown shapes.
    """
    with pytest.raises(ValueError):
        get_aerodynamic_shape_factor("unknown_shape")


def test_aerodynamic_length_matches_reference_stokes_settling_speed() -> None:
    """The equivalent diameter carries the same weight-to-drag ratio."""
    diameter = np.array([6e-6, 9e-6])
    density = np.array([1450.0, 2200.0])
    physical_slip = np.array([1.026, 1.018])
    reference_slip = np.array([1.031, 1.017])
    reference_density = 1250.0
    shape_factor = 1.6
    equivalent_diameter = get_aerodynamic_length(
        diameter,
        physical_slip,
        reference_slip,
        density,
        reference_density=reference_density,
        aerodynamic_shape_factor=shape_factor,
    )

    # Neglect gas buoyancy. At low Re, F_drag = 3π μ d χ u / Cc.
    gravity = 9.81
    viscosity = 1.8e-5
    weight = (np.pi / 6) * diameter**3 * density * gravity
    physical_drag_per_speed = (
        3 * np.pi * viscosity * diameter * shape_factor / physical_slip
    )
    equivalent_weight = (
        (np.pi / 6) * equivalent_diameter**3 * reference_density * gravity
    )
    equivalent_drag_per_speed = (
        3 * np.pi * viscosity * equivalent_diameter / reference_slip
    )
    np.testing.assert_allclose(
        equivalent_weight / equivalent_drag_per_speed,
        weight / physical_drag_per_speed,
        rtol=3e-15,
        atol=0,
    )
