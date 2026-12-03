"""Test the kappa convert module."""

import numpy as np
from particula.particles.properties.convert_kappa_volumes import (
    get_kappa_from_volumes,
    get_solute_volume_from_kappa,
    get_water_volume_from_kappa,
    get_water_volume_in_mixture,
)


def test_kappa_volume_solute():
    """Test the kappa_volume_solute function."""
    # Test with water_activity = 0.95 and kappa = 0.4
    assert np.allclose(
        get_solute_volume_from_kappa(100, 0.4, 0.95), 11.6279, rtol=1e-4
    )

    # Test with water_activity = 1 and kappa = 0.0 (zero kappa correction)
    assert np.allclose(
        get_solute_volume_from_kappa(200, 0.0, 1), 0.0, rtol=1e-4
    )


def test_kappa_volume_water():
    """Test the kappa_volume_water function."""
    # Test with water_activity = 0.95 and kappa = 0.4
    assert np.allclose(
        get_water_volume_from_kappa(5, 0.5, 0.99), 247.49, rtol=1e-4
    )


def test_solute_volume_matches_wet_volume_balance() -> None:
    """For κ=0.5 and aw=0.8, water occupies two thirds of wet volume."""
    wet_volume = np.array([3.0e-21, 12.0e-21])
    actual = get_solute_volume_from_kappa(wet_volume, 0.5, 0.8)
    np.testing.assert_allclose(actual, [1.0e-21, 4.0e-21], rtol=2e-15, atol=0)
    # At fixed wet volume, nonzero κ gives zero dry-volume fraction as aw→1.
    assert get_solute_volume_from_kappa(5e-21, 0.5, 1.0) == 0.0


def test_kappa_from_volume():
    """Test the kappa_from_volume function."""
    # Test with water_activity = 0.95 and kappa = 0.4
    assert np.allclose(get_kappa_from_volumes(100, 200, 0.5), 2.0, rtol=1e-2)

    # Test with water_activity = 1 (zero kappa correction)
    assert np.allclose(
        get_kappa_from_volumes(100, 200, 1), 4.44089e-16, rtol=1e-17
    )


def test_water_volume_scales_with_dry_volume_and_has_dry_limit() -> None:
    """At aw=3/4, κ=1/2 implies three water volumes per two dry volumes."""
    dry_volume = np.array([2.0e-21, 8.0e-21])
    actual = get_water_volume_from_kappa(dry_volume, 0.5, 0.75)
    np.testing.assert_allclose(actual, [3.0e-21, 12.0e-21], rtol=2e-15, atol=0)
    dry_limit = get_water_volume_from_kappa(dry_volume, 0.5, 0.0)
    np.testing.assert_array_equal(dry_limit, [0.0, 0.0])


def test_kappa_inversion_uses_each_water_activity_and_volume_pair() -> None:
    """Recover distinct κ values from selected water-to-dry ratios."""
    dry_volume = np.array([2.0e-21, 1.0e-21, 0.5e-21])
    water_volume = np.array([1.0e-21, 3.0e-21, 7.0e-21])
    # Water-to-dry ratios are 1/2, 3 and 14. Multiply by 1/aw - 1.
    actual = get_kappa_from_volumes(
        dry_volume, water_volume, np.array([0.5, 0.75, 0.875])
    )
    np.testing.assert_allclose(actual, [0.5, 1.0, 2.0], rtol=2e-15, atol=0)


def test_water_volume_in_mixture_closes_specified_wet_fractions() -> None:
    """The specified fraction is relative to the wet mixture volume."""
    dry_volume = np.array([4.0e-21, 6.0e-21, 2.0e-21])
    water_fraction = np.array([0.0, 0.25, 0.75])
    actual = get_water_volume_in_mixture(dry_volume, water_fraction)
    np.testing.assert_allclose(
        actual, [0.0, 2.0e-21, 6.0e-21], rtol=2e-15, atol=0
    )
