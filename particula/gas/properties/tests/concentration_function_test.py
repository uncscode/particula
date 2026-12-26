"""Test the calculate_concentration function."""

import numpy as np
import pytest
from particula.gas.properties.concentration_function import (
    get_concentration_from_pressure,
)
from particula.util.constants import GAS_CONSTANT


def test_calculate_concentration_scalar():
    """Test the calculate_concentration function with scalar values."""
    # Test the function with scalar values
    partial_pressure = 101325  # Pa
    molar_mass = 0.029  # kg/mol (approx. for air)
    temperature = 298  # K (approx. 25 degrees Celsius)
    expected_concentration = (partial_pressure * molar_mass) / (
        GAS_CONSTANT * temperature
    )
    assert get_concentration_from_pressure(
        partial_pressure, molar_mass, temperature
    ) == pytest.approx(expected_concentration)


def test_calculate_concentration_array():
    """Test the calculate_concentration function with NumPy arrays."""
    # Test the function with NumPy arrays
    partial_pressure = np.array([101325, 202650])  # Pa
    molar_mass = np.array([0.029, 0.032])  # kg/mol (approx. for air and O2)
    temperature = np.array([298, 310])  # K
    expected_concentration = (partial_pressure * molar_mass) / (
        GAS_CONSTANT * temperature
    )
    np.testing.assert_array_almost_equal(
        get_concentration_from_pressure(
            partial_pressure, molar_mass, temperature
        ),
        expected_concentration,
    )


@pytest.mark.parametrize("mixed", [False, True], ids=["scalar", "mixed-array"])
@pytest.mark.parametrize(
    ("argument", "invalid"),
    [
        (name, value)
        for name in ("partial_pressure", "molar_mass", "temperature")
        for value in (-1.0, np.nan, np.inf, -np.inf)
    ]
    + [("molar_mass", 0.0), ("temperature", 0.0)],
)
def test_invalid_concentration_input(argument, invalid, mixed):
    """Reject a single invalid value before performing gas-law arithmetic."""
    inputs = dict(partial_pressure=1.0, molar_mass=0.048, temperature=298.0)
    inputs[argument] = (
        np.array([inputs[argument], invalid]) if mixed else invalid
    )
    with np.errstate(all="raise"), pytest.raises(ValueError, match=argument):
        get_concentration_from_pressure(**inputs)


def test_zero_pressure_and_broadcast_concentration():
    """Absent species have zero mass at every box temperature."""
    assert get_concentration_from_pressure(0.0, 0.048, 298.0) == 0.0
    temperature = np.array([[250.0], [300.0]])
    molar_mass = np.array([0.048, 0.018, 0.044])
    # Each row contains 0, 1 and 2 mol/m³ at that box's temperature.
    pressure = GAS_CONSTANT * temperature * np.array([0.0, 1.0, 2.0])
    concentration = get_concentration_from_pressure(
        pressure, molar_mass, temperature
    )
    np.testing.assert_allclose(
        concentration,
        [[0.0, 0.018, 0.088], [0.0, 0.018, 0.088]],
        rtol=1e-14,
        atol=0.0,
    )
