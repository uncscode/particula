"""Test the Kelvin effect module."""

import numpy as np
import pytest
from particula.particles.properties.kelvin_effect_module import (
    get_kelvin_radius,
    get_kelvin_term,
)
from particula.util.constants import GAS_CONSTANT


def test_prop_kelvin_radius_scalar():
    """Test kelvin_radius function with scalar inputs."""
    effective_surface_tension = 0.072  # N/m
    effective_density = 1000  # kg/m^3
    molar_mass = 0.018  # kg/mol
    temperature = 298  # K
    expected_radius = (2 * effective_surface_tension * molar_mass) / (
        float(GAS_CONSTANT) * temperature * effective_density
    )
    assert np.isclose(
        get_kelvin_radius(
            effective_surface_tension,
            effective_density,
            molar_mass,
            temperature,
        ),
        expected_radius,
    )


def test_prop_kelvin_radius_array():
    """Test kelvin_radius function with array inputs."""
    effective_surface_tension = np.array([0.072, 0.072])
    effective_density = np.array([1000, 1500])
    molar_mass = np.array([0.018, 0.018])
    temperature = 298
    expected_radius = (2 * effective_surface_tension * molar_mass) / (
        float(GAS_CONSTANT) * temperature * effective_density
    )
    np.testing.assert_allclose(
        get_kelvin_radius(
            effective_surface_tension,
            effective_density,
            molar_mass,
            temperature,
        ),
        expected_radius,
        atol=1e-5,
    )


def test_prop_kelvin_term_scalar():
    """Test kelvin_term function with scalar inputs."""
    radius = 0.5  # m
    kelvin_radius_value = 0.1  # m
    expected_term = np.exp(kelvin_radius_value / radius)
    assert np.isclose(
        get_kelvin_term(radius, kelvin_radius_value), expected_term
    )


@pytest.mark.parametrize("radius", [0.0, -0.0, np.float64(0), np.array([0.0])])
def test_kelvin_term_zero_radius(radius):
    """A positive Kelvin length gives the numerical cap at zero radius."""
    result = get_kelvin_term(radius, 1.05e-9)
    assert np.shape(result) == np.shape(radius)
    np.testing.assert_allclose(result, np.exp(100.0), rtol=1e-15, atol=0)


def test_kelvin_term_zero_radius_broadcast():
    """Cap only zero-radius rows and preserve the particle and species axes."""
    radius = np.array([0.0, 5e-8, -0.0])
    species = np.array([1.05e-9, 2.1e-9])
    expected = np.exp([[100, 100], [0.021, 0.042], [100, 100]])
    for kelvin in (species, np.broadcast_to(species, (3, 2))):
        result = get_kelvin_term(radius, kelvin)
        assert result.shape == (3, 2)
        np.testing.assert_allclose(result, expected, rtol=1e-15, atol=0)


def test_kelvin_term_zero_radius_mixed_species():
    """Keep zero over zero indeterminate beside a capped species."""
    result = get_kelvin_term(-0.0, np.array([0.0, 1.05e-9]))
    assert result.shape == (1, 2)
    assert np.isnan(result[0, 0])
    np.testing.assert_allclose(result[0, 1], np.exp(100.0), rtol=1e-15, atol=0)


@pytest.mark.parametrize("radius, exponent", [(5e-8, 0.021), (1e-12, 100.0)])
def test_kelvin_term_positive_radius(radius, exponent):
    """Apply the exponent cap only when the positive-radius ratio exceeds it."""
    result = get_kelvin_term(radius, 1.05e-9)
    np.testing.assert_allclose(result, np.exp(exponent), rtol=1e-15, atol=0)


def test_kelvin_term_zero_kelvin_radius():
    """A zero Kelvin length gives unity only for positive particle radii."""
    assert get_kelvin_term(5e-8, 0.0) == 1.0
    with pytest.raises(ZeroDivisionError):
        get_kelvin_term(0.0, 0.0)
    assert np.isnan(get_kelvin_term(np.float64(0), 0.0))
    assert np.isnan(get_kelvin_term(np.array([0.0]), 0.0)[0])


@pytest.mark.parametrize("radius, kelvin", [(-1e-9, 1.05e-9), (0.0, -1e-9)])
def test_kelvin_term_negative_radius(radius, kelvin):
    """Reject negative lengths before applying the numerical cap."""
    with pytest.raises(ValueError, match="nonnegative"):
        get_kelvin_term(radius, kelvin)


def test_prop_kelvin_term_broadcast():
    """Test kelvin_term function with broadcasting."""
    radius = np.array([0.5, 1.0, 5.0, 8.0])
    kelvin_radius_value = np.array([0.1, 0.2])
    expected_term = np.exp(
        kelvin_radius_value[np.newaxis, :] / radius[:, np.newaxis]
    )
    np.testing.assert_allclose(
        get_kelvin_term(radius, kelvin_radius_value), expected_term, rtol=1e-8
    )


def test_prop_kelvin_term_broadcast_single():
    """Test kelvin_term function with broadcasting."""
    radius = np.array([0.5, 1.0, 5.0, 8.0])
    kelvin_radius_value = np.array([0.1])
    expected_term = np.exp(kelvin_radius_value / radius)
    np.testing.assert_allclose(
        get_kelvin_term(radius, kelvin_radius_value), expected_term, rtol=1e-8
    )


def test_kelvin_radius_high_temperature_limit():
    """Kelvin radius should shrink at high temperature."""
    surface_tension = 0.072
    density = 1000
    molar_mass = 0.018
    temperature = 10000.0
    expected = (2 * surface_tension * molar_mass) / (
        float(GAS_CONSTANT) * temperature * density
    )
    result = get_kelvin_radius(
        surface_tension, density, molar_mass, temperature
    )
    assert np.isclose(result, expected)
    assert result < 1e-10

    radii = np.array([1e-9, 1e-12])
    expected_term = np.exp(result / radii)
    np.testing.assert_allclose(get_kelvin_term(radii, result), expected_term)


def test_kelvin_radius_low_surface_tension():
    """Kelvin radius should shrink with small surface tension."""
    surface_tension = 1e-10
    density = 1000
    molar_mass = 0.018
    temperature = 298.0
    expected = (2 * surface_tension * molar_mass) / (
        float(GAS_CONSTANT) * temperature * density
    )
    result = get_kelvin_radius(
        surface_tension, density, molar_mass, temperature
    )
    assert np.isclose(result, expected)
    assert result > 0

    radii = np.array([1e-9, 1e-12])
    expected_term = np.exp(result / radii)
    np.testing.assert_allclose(get_kelvin_term(radii, result), expected_term)


def test_kelvin_radius_combined_limits():
    """Kelvin radius at high T and low surface tension remains finite."""
    surface_tension = 1e-10
    density = 1000
    molar_mass = 0.018
    temperature = 10000.0
    expected = (2 * surface_tension * molar_mass) / (
        float(GAS_CONSTANT) * temperature * density
    )
    result = get_kelvin_radius(
        surface_tension, density, molar_mass, temperature
    )
    assert np.isclose(result, expected)
    assert 0 < result < 1e-10

    radii = np.array([1e-9, 1e-12])
    expected_term = np.exp(result / radii)
    np.testing.assert_allclose(get_kelvin_term(radii, result), expected_term)


@pytest.mark.parametrize("particles", [1, 2, 3])
def test_particle_species_kelvin_terms_preserve_both_axes(particles):
    """Composition-dependent radii already have a particle axis, not an outer grid."""
    radius = np.linspace(1e-8, 4e-8, particles)
    kelvin = np.linspace(1e-9, 4e-9, particles * 2).reshape(particles, 2)
    expected = np.exp(kelvin / radius[:, None])
    actual = get_kelvin_term(radius, kelvin)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=0)
