"""Tests for the organic density module."""

import numpy as np
from particula.particles.properties.organic_density_module import (
    get_organic_density_array,
    get_organic_density_estimate,
)


def test_missing_hydrogen_uses_oxygen_ratio():
    """Use H:C = 2 − O:C unless an explicit ratio reaches the cutoff."""
    # At H:C = 1.5 the mass per carbon is 21.522 g/mol and the
    # polar correction reaches its 30% cap.
    expected = 1000 * 1.3 * 21.522 / (5 * 4.5)
    for args in [(), (None,), (-1.0,), (0.0,), (1.5,)]:
        np.testing.assert_allclose(
            get_organic_density_estimate(200.0, 0.5, *args),
            expected,
            rtol=1e-12,
        )
    np.testing.assert_allclose(
        get_organic_density_estimate(200.0, 0.5, 0.1),
        1686.712258064516,
        rtol=1e-12,
    )


def test_missing_hydrogen_array_uses_each_oxygen_ratio():
    """Check capped and uncapped corrections for H:C = 1.5 and 1.775."""
    masses = [200.0, 100.0]
    oxygen = [0.5, 0.225]
    expected = [1243.4933333333333, 930.1396449704142]
    np.testing.assert_allclose(
        get_organic_density_array(masses, oxygen), expected, rtol=1e-12
    )
    np.testing.assert_allclose(
        get_organic_density_array(masses, oxygen, [0.1, -1.0]),
        [1686.712258064516, expected[1]],
        rtol=1e-12,
    )


def test_organic_density_estimate():
    """Test the organic_density_estimate function."""
    # Test case 1: Known values
    molar_mass = 180.16
    oxygen2carbon = 0.5
    hydrogen2carbon = 1.0
    nitrogen2carbon = 0.1

    assert (
        get_organic_density_estimate(
            molar_mass, oxygen2carbon, hydrogen2carbon, nitrogen2carbon
        )
        > 0.0
    )

    # Test case 2: Unknown hydrogen2carbon
    molar_mass = 200.0
    oxygen2carbon = 0.4
    nitrogen2carbon = 0.2

    np.testing.assert_allclose(
        get_organic_density_estimate(
            molar_mass, oxygen2carbon, nitrogen2carbon=nitrogen2carbon
        ),
        1236.3075833333332,
        rtol=1e-12,
    )

    # Test case 3: No nitrogen2carbon
    molar_mass = 150.0
    oxygen2carbon = 0.6
    hydrogen2carbon = 0.8

    assert (
        get_organic_density_estimate(molar_mass, oxygen2carbon, hydrogen2carbon)
        > 0.0
    )

    # Test case 4: Mass ratio conversion
    molar_mass = 18 / 250.0
    oxygen2carbon = 0.3
    hydrogen2carbon = 1.2
    nitrogen2carbon = 0.05

    assert (
        get_organic_density_estimate(
            molar_mass,
            oxygen2carbon,
            hydrogen2carbon,
            nitrogen2carbon,
            mass_ratio_convert=True,
        )
        > 0.0
    )


def test_organic_array():
    """Test the organic_array function."""
    molar_mass_array = [180.16, 200.0, 150.0]
    oxygen2carbon_array = [0.5, 0.4, 0.6]
    hydrogen2carbon_array = [1.0, 1.0, 0.8]
    nitrogen2carbon_array = None

    assert np.all(
        get_organic_density_array(
            molar_mass=molar_mass_array,
            oxygen2carbon=oxygen2carbon_array,
            hydrogen2carbon=hydrogen2carbon_array,
            nitrogen2carbon=nitrogen2carbon_array,
        )
        > 0.0
    )
