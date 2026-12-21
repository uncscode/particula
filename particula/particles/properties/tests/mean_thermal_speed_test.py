"""Tests for the mean_thermal_speed function."""

from math import pi, sqrt

import numpy as np
import pytest
from particula import citations, dynamics, particles
from particula.particles.properties.mean_thermal_speed_module import (
    get_mean_thermal_speed,
)
from particula.util.constants import BOLTZMANN_CONSTANT


def test_mean_thermal_speed_single_value():
    """Test mean_thermal_speed for single float mass and temperature inputs."""
    mass = 4.188790204786391e-12  # Example mass in kg
    temperature = 300  # Temperature in Kelvin
    expected_speed = np.sqrt(
        (8 * BOLTZMANN_CONSTANT * temperature) / (np.pi * mass)
    )
    assert np.isclose(get_mean_thermal_speed(mass, temperature), expected_speed)


def test_mean_thermal_speed_array_input():
    """Test mean_thermal_speed with numpy array mass and temperature."""
    mass = np.array([2.18e-25, 2.18e-25])
    temperature = np.array([300, 350])
    expected_speed = np.sqrt(
        (8 * BOLTZMANN_CONSTANT * temperature) / (np.pi * mass)
    )
    with citations.collect() as run:
        speed = get_mean_thermal_speed(mass, temperature=temperature)
    assert np.allclose(speed, expected_speed, rtol=1e-6)
    assert run.cite().snapshots()[0].data()["observed"] == [
        "particle.transport.mean_thermal_speed.numpy"
    ]


def test_mean_thermal_speed_input_validation():
    """Ensure that providing incorrect input types to mean_thermal_speed raises
    a TypeError.
    """
    with pytest.raises(TypeError):
        get_mean_thermal_speed("not a number", "also not a number")


def test_mean_speed_credit_requires_calculation():
    """Use the equivalent molar form for a molecule of a 28 g/mol gas."""
    molar_mass = 0.028  # kg/mol
    expected = sqrt(8 * 8.31446261815324 * 300 / (pi * molar_mass))
    with citations.collect() as calculated:
        speed = particles.get_mean_thermal_speed(
            molar_mass / 6.02214076e23, 300.0
        )
    assert speed == pytest.approx(expected, rel=2e-15, abs=0)
    assert calculated.cite().snapshots()[0].data()["observed"] == [
        "particle.transport.mean_thermal_speed.numpy"
    ]

    with citations.collect() as supplied:
        kernel = dynamics.get_brownian_kernel(1e-9, 1e-6, 1e-8, speed)
    assert kernel[0, 0] > 0
    assert supplied.cite().snapshots()[0].data()["observed"] == [
        "coagulation.brownian.kernel.optimized"
    ]


def test_undefined_speed_does_not_earn_credit():
    """Keep the existing scalar and array zero-mass behavior."""
    with citations.collect() as run:
        with pytest.raises(ZeroDivisionError):
            particles.get_mean_thermal_speed(0.0, 300.0)
        with pytest.warns(RuntimeWarning, match="divide by zero"):
            speed = particles.get_mean_thermal_speed(
                particle_mass=np.array([0.0]), temperature=300.0
            )
        assert np.isinf(speed[0])
    assert run.cite().snapshots() == ()
