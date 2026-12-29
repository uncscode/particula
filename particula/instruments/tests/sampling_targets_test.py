"""Check historical ambient sampling targets against Hinds (1999)."""

import math
from collections import UserList, deque

import numpy as np
import pytest
from particula.instruments.sampling_targets import (
    get_inhalable_fraction,
    get_respirable_fraction,
    get_thoracic_fraction,
)

_TARGETS = (
    get_inhalable_fraction,
    get_thoracic_fraction,
    get_respirable_fraction,
)


@pytest.mark.parametrize(
    ("diameter_um", "expected"),
    [(4, [0.89, 0.89, 0.50]), (10, [0.77, 0.50, 0.01])],
)
def test_table_11_5(diameter_um, expected):
    """Match the two nominal cuts at the precision of Table 11.5."""
    actual = [target(diameter_um * 1e-6) for target in _TARGETS]
    np.testing.assert_array_equal(np.round(actual, 2), expected)


@pytest.mark.parametrize("diameter_um", [0.1, 3, 4, 5, 10, 100])
def test_printed_equations(diameter_um):
    """Check the printed coefficients and resolve the tiny tail at 100 µm."""
    inhalable = 0.5 * (1 + math.exp(-0.06 * diameter_um))
    x = 2.466 * math.log(diameter_um)
    expected = [
        inhalable,
        inhalable * math.erfc((x - 6.053) / math.sqrt(2)) / 2,
        inhalable * math.erfc((x - 3.568) / math.sqrt(2)) / 2,
    ]
    actual = [target(diameter_um / 1e6) for target in _TARGETS]
    np.testing.assert_allclose(actual, expected, rtol=5e-14, atol=0)


@pytest.mark.parametrize(
    ("size", "by_count", "by_mass"),
    [(4, 0.99525519, 0.02522244), (3, 0.99623794, 0.97664254)],
)
def test_respirable_point_classes(size, by_count, by_mass):
    """Recompute both denominators when the largest class is removed."""
    diameter_um = np.array([0.1, 0.3, 1, 10])[:size]
    count = np.array([900, 90, 9, 1])[:size]
    response = get_respirable_fraction(diameter_um * 1e-6)
    mass = count * diameter_um**3  # Compact unit-density spheres.
    np.testing.assert_allclose(
        [np.average(response, weights=w) for w in (count, mass)],
        [by_count, by_mass],
        rtol=0,
        atol=1e-7,
    )


def test_order_and_bounds():
    """Check nested ambient fractions over the supported diameter range."""
    diameter = np.geomspace(1e-12, 100e-6, 1001)
    inhalable, thoracic, respirable = (target(diameter) for target in _TARGETS)
    assert np.all(respirable > 0)
    assert np.all(respirable <= thoracic)
    assert np.all(thoracic <= inhalable)
    assert np.all(inhalable <= 1)
    for fraction in (inhalable, thoracic, respirable):
        assert np.all(np.diff(fraction) <= 0)


@pytest.mark.parametrize("target", _TARGETS)
def test_shape_and_scalar_agreement(target):
    """Preserve shape and input values, including empty dimensions."""
    diameter = np.array([[4e-6, 10e-6], [100e-6, np.nextafter(0.0, 1.0)]])
    original = diameter.copy()
    result = target(diameter)
    np.testing.assert_array_equal(diameter, original)
    assert target(np.empty((0, 2))).shape == (0, 2)
    assert result.shape == diameter.shape
    for index, value in np.ndenumerate(diameter):
        scalar = target(value)
        assert isinstance(scalar, float)
        assert result[index] == pytest.approx(scalar, rel=5e-14, abs=0)


@pytest.mark.parametrize("target", _TARGETS)
def test_extended_precision_limits(target):
    """Validate before narrowing, including on platforms with wide floats."""
    upper = np.longdouble(100e-6)
    above = np.nextafter(upper, np.longdouble(np.inf))
    tiny = np.nextafter(np.longdouble(0), upper)
    for invalid in (above, np.finfo(np.longdouble).max):
        with pytest.raises(ValueError, match="aerodynamic_diameter"):
            target(invalid)
    assert target(tiny) == 1.0
    result = target(np.array([tiny, upper]))
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, [1, target(100e-6)], rtol=5e-14, atol=0)


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize(
    "invalid",
    [
        0,
        -1e-6,
        np.nextafter(100e-6, np.inf),
        np.inf,
        -np.inf,
        np.nan,
        1e-6 + 1j,
        4e-6 + 0j,
        None,
        True,
        "1e-6",
        np.ma.masked,
    ],
)
def test_invalid_diameter(target, invalid):
    """Reject the entire input if any diameter is outside the domain."""
    with pytest.raises(ValueError, match="aerodynamic_diameter"):
        target(invalid)
    with pytest.raises(ValueError, match="aerodynamic_diameter"):
        target([4e-6, invalid])


@pytest.mark.parametrize("target", _TARGETS)
def test_masked_diameter(target):
    """Do not use the hidden value of a missing size, even in a sequence."""
    masked = np.ma.array([1e-6, 2e-6], mask=[True, False])
    for invalid in (
        masked,
        [masked],
        (masked,),
        UserList([masked]),
        deque([masked]),
    ):
        with pytest.raises(ValueError, match="masked"):
            target(invalid)
