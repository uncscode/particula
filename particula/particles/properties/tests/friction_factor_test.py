"""Test the friction_factor function."""

from math import pi

import numpy as np
import pytest
from particula import citations, particles
from particula.particles import get_friction_factor


def test_friction_factor_scalar():
    """Test the friction_factor function with scalar inputs."""
    radius = 0.1  # meters
    dynamic_viscosity = 1.81e-5  # Pascal-second, typical air at room temp
    slip_correction = 1.0  # No slip correction

    result = get_friction_factor(radius, dynamic_viscosity, slip_correction)

    expected_result = 6 * np.pi * dynamic_viscosity * radius / slip_correction
    assert np.isclose(result, expected_result), "Test failed for scalar inputs"


def test_friction_factor_array():
    """Test the friction_factor function with array inputs."""
    radius = np.array([0.1, 0.2])
    dynamic_viscosity = 1.81e-5  # Pascal-second, typical air at room temp
    slip_correction = np.array([1.0, 1.5])  # Different slip corrections

    with citations.collect() as run:
        result = get_friction_factor(
            radius, dynamic_viscosity, slip_correction=slip_correction
        )

    expected_result = 6 * np.pi * dynamic_viscosity * radius / slip_correction
    np.testing.assert_allclose(result, expected_result, rtol=2e-15, atol=0)
    (snapshot,) = run.cite().snapshots()
    assert snapshot.data()["observed"] == ["particle.transport.friction.numpy"]


def test_with_zero_radius():
    """Test the friction_factor function with zero radius."""
    radius = 0.0
    dynamic_viscosity = 1.81e-5
    slip_correction = 1.0

    result = get_friction_factor(radius, dynamic_viscosity, slip_correction)

    assert result == 0, "Test failed with zero radius"


def test_continuum_limit():
    """Test the friction_factor function in the continuum limit."""
    # Continuum limit where slip correction factor approaches 1
    radius = 0.1  # meters
    dynamic_viscosity = 1.81e-5  # Pascal-second, typical air at room temp

    result = get_friction_factor(radius, dynamic_viscosity, 1.0)

    # Expected result using the continuum limit formula
    expected_result = 6 * np.pi * dynamic_viscosity * radius
    assert np.isclose(result, expected_result), (
        "Test failed for continuum limit"
    )


def test_kinetic_limit():
    """Test the friction_factor function in the kinetic limit."""
    # Kinetic limit where slip correction factor is significantly higher
    radius = 10e-9  # meters
    dynamic_viscosity = 1.81e-5  # Pascal-second
    slip_correction = 10.0  # Higher slip correction factor

    result = get_friction_factor(radius, dynamic_viscosity, slip_correction)

    expected_result = 6 * np.pi * dynamic_viscosity * radius / slip_correction
    assert np.isclose(result, expected_result), "Test failed for kinetic limit"


def test_friction_and_mobility_are_distinct_calculations():
    """Compare drag at 0.02 m/s with the diameter-based force balance."""
    with citations.collect() as drag:
        friction = particles.get_friction_factor(100e-9, 1.8e-5, 1.5)
    force = 3 * pi * 1.8e-5 * 200e-9 * 0.02 / 1.5  # N
    assert friction * 0.02 == pytest.approx(force, rel=2e-15, abs=0)
    (snapshot,) = drag.cite().snapshots()
    assert snapshot.data()["observed"] == ["particle.transport.friction.numpy"]

    with citations.collect() as motion:
        mobility = particles.get_aerodynamic_mobility(100e-9, 1.5, 1.8e-5)
    assert friction * mobility == pytest.approx(1.0, rel=2e-15)
    (snapshot,) = motion.cite().snapshots()
    assert snapshot.data()["observed"] == ["particle.transport.mobility.numpy"]


def test_empty_and_rejected_friction_have_no_credit():
    """Neither an empty array nor invalid slip gives a friction value."""
    with citations.collect() as run:
        assert get_friction_factor(np.array([]), 1.8e-5, 1.5).size == 0
        with pytest.raises(ValueError):
            particles.get_friction_factor(100e-9, 1.8e-5, 0.0)
    assert run.cite().snapshots() == ()
