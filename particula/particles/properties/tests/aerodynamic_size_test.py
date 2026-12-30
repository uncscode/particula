"""Tests for the aerodynamic size module."""

from math import exp
from textwrap import dedent
from typing import Any

import numpy as np
import pytest
from particula.particles.properties.aerodynamic_size import (
    get_aerodynamic_length,
    get_aerodynamic_shape_factor,
)


def test_aerodynamic_length_examples(capsys) -> None:
    """Run both snippets independently and check the unrounded speed match."""

    def run_example(block: str) -> dict[str, Any]:
        code = dedent(block.split("\n", 1)[1])
        namespace: dict[str, Any] = {}
        exec(code, namespace)  # noqa: S102 - trusted package docstring
        return namespace

    reference, contrast = get_aerodynamic_length.__doc__.split("```")[1::2]
    assert run_example(reference)["aerodynamic"] == 50e-6
    matched = run_example(contrast)["matched"]
    assert capsys.readouterr().out.splitlines() == [
        "50 µm",
        "169.71 nm",
        "196.28 nm",
    ]

    # Independent Stokes balance for spheres, neglecting buoyancy.
    def settling_term(diameter, density):
        kn = 2 * 65e-9 / diameter
        slip = 1 + kn * (1.257 + 0.4 * exp(-1.1 / kn))
        return density * diameter**2 * slip

    np.testing.assert_allclose(
        settling_term(matched, 1000),
        settling_term(120e-9, 2000),
        rtol=1e-6,
        atol=0,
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


def test_aerodynamic_length_rejects_cancelling_negatives() -> None:
    """A positive product cannot make two negative inputs physical."""
    with pytest.raises(ValueError):
        get_aerodynamic_length(2e-6, 1.0, 1.0, 1000.0, -1000.0, -1.0)


@pytest.mark.parametrize(
    "argument",
    [
        "aerodynamic_slip_correction_factor",
        "reference_density",
        "aerodynamic_shape_factor",
    ],
)
@pytest.mark.parametrize("value", [0.0, -1.0, np.inf, np.nan])
def test_aerodynamic_length_rejects_invalid_denominator(
    argument: str, value: float
) -> None:
    """Identify the invalid factor before division or square root."""
    inputs = {"aerodynamic_slip_correction_factor": 1.0, "density": 1000.0}
    inputs[argument] = value
    with pytest.raises(ValueError, match=argument):
        get_aerodynamic_length(2e-6, 1.0, **inputs)


def test_aerodynamic_length_rejects_zero_in_slip_array() -> None:
    """One zero invalidates the entire array."""
    with pytest.raises(ValueError, match="aerodynamic_slip_correction_factor"):
        get_aerodynamic_length(2e-6, 1.0, np.array([1.0, 0.0]), 1000.0)


def test_aerodynamic_length_broadcasts_slip_and_density() -> None:
    """Quadrupling density doubles size in each slip row."""
    result = get_aerodynamic_length(
        2.2e-6, 1.0, np.array([[1.0], [1.21]]), np.array([1000.0, 4000.0])
    )
    np.testing.assert_allclose(
        result, [[2.2e-6, 4.4e-6], [2e-6, 4e-6]], rtol=1e-15, atol=0
    )


@pytest.mark.parametrize(
    "shape_key, expected_factor",
    [
        ("sphere", 1.0),
        ("cube", 1.08),
        # Hinds, Table 3.2, Cylinder / Orientation averaged.
        ("cylinder_avg_aspect_2", 1.09),
        ("cylinder_avg_aspect_5", 1.23),
        ("cylinder_avg_aspect_10", 1.43),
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


def test_cylinder_diameter_at_matching_density_ratio() -> None:
    """At equal slip, a density ratio equal to χ preserves the diameter."""
    diameter = 5e-6  # Volume-equivalent diameter in metres.
    result = get_aerodynamic_length(
        physical_length=diameter,
        physical_slip_correction_factor=1.0,
        aerodynamic_slip_correction_factor=1.0,
        density=1430.0,
        reference_density=1000.0,
        aerodynamic_shape_factor=get_aerodynamic_shape_factor(
            " CYLINDER_AVG_ASPECT_10 "
        ),
    )
    np.testing.assert_allclose(result, diameter, rtol=1e-15, atol=0)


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
