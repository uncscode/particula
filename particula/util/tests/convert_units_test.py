"""Pytest coverage for ``convert_units`` helper."""

import numpy as np
import particula.util.convert_units as convert_units
import pytest


@pytest.fixture
def pint():
    """Only conversion tests need the optional registry."""
    return pytest.importorskip("pint")


def test_factor_unit_conversion_returns_conversion_factor(pint):
    """Factor-only units return a multiplicative conversion factor."""
    assert convert_units.get_unit_conversion("m", "cm") == pytest.approx(100.0)


def test_offset_unit_conversion_with_value(pint):
    """Offset units convert numeric values correctly."""
    assert convert_units.get_unit_conversion(
        "degC", "degF", value=25.0
    ) == pytest.approx(77.0)
    # Additional test cases for different temperatures
    assert convert_units.get_unit_conversion(
        "degC", "degF", value=0.0
    ) == pytest.approx(32.0)
    assert convert_units.get_unit_conversion(
        "degC", "degF", value=100.0
    ) == pytest.approx(212.0)


def test_array_magnitude_conversion(pint):
    """Array inputs convert elementwise and preserve shape."""
    meters = np.array([0.0, 1.0, 2.5])
    centimeters = convert_units.get_unit_conversion("m", "cm", value=meters)

    assert np.allclose(centimeters, np.array([0.0, 100.0, 250.0]))


def test_conversion_factor_when_value_none(pint):
    """When value is None, multiplicative units return the factor only."""
    factor = convert_units.get_unit_conversion("ug/m^3", "kg/m^3")
    assert factor == pytest.approx(1e-9)


def test_invalid_unit_raises_undefined_unit_error(pint):
    """Bad unit strings surface Pint's UndefinedUnitError."""
    with pytest.raises(pint.errors.UndefinedUnitError):
        convert_units.get_unit_conversion("not_a_unit", "m")


def test_missing_pint_dependency_raises_importerror(monkeypatch):
    """If Pint is absent, an ImportError with guidance is raised."""
    monkeypatch.setattr(convert_units, "unit_registry", None)
    with pytest.raises(ImportError, match="Install pint"):
        convert_units.get_unit_conversion("degC", "degF")


def test_offset_conversion_preserves_zero_and_negative_array_values(pint):
    """An affine conversion must shift even the zero entry in a 2D sample."""
    celsius = np.array([[-273.15, -40.0], [0.0, 100.0]])
    original = celsius.copy()
    kelvin = convert_units.get_unit_conversion("degC", "K", value=celsius)
    np.testing.assert_allclose(
        kelvin, [[0, 233.15], [273.15, 373.15]], rtol=1e-14, atol=1e-13
    )
    np.testing.assert_array_equal(celsius, original)
