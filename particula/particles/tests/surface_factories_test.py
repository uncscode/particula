"""Test for calling the surface builders with factory.
Is the factory function working as expected, creating the right surface
strategy based on the input parameters, and raising the right exceptions
when needed.

The Builder is tested independently.
"""

import numpy as np
import pytest
from particula.particles.surface_factories import (
    SurfaceFactory,
)
from particula.particles.surface_strategies import (
    SurfaceStrategyMass,
    SurfaceStrategyMolar,
    SurfaceStrategyVolume,
)
from particula.util.constants import GAS_CONSTANT


def test_surface_molar_with_parameters():
    """Test factory function for surface molar strategy with parameters."""
    parameters = {
        "molar_mass": np.array([100.0, 200.0, 300.0]),
        "molar_mass_units": "kg/mol",
        "density": np.array([1000.0, 2000.0, 3000.0]),
        "density_units": "kg/m^3",
        "surface_tension": np.array([0.1, 0.2, 0.3]),
        "surface_tension_units": "N/m",
    }
    strategy = SurfaceFactory().get_strategy("molar", parameters)
    assert isinstance(strategy, SurfaceStrategyMolar)
    np.testing.assert_allclose(
        strategy.molar_mass, parameters["molar_mass"], atol=1e-4
    )
    np.testing.assert_allclose(
        strategy.density, parameters["density"], atol=1e-4
    )
    np.testing.assert_allclose(
        strategy.surface_tension, parameters["surface_tension"], atol=1e-4
    )


def test_surface_factory_converts_tensions_before_kelvin_calculation():
    """Recover capillary work per mole from the Kelvin radii."""
    pytest.importorskip("pint")
    strategy = SurfaceFactory().get_strategy(
        "molar",
        {
            "molar_mass": np.array([0.02, 0.06]),
            "molar_mass_units": "kg/mol",
            "density": np.array([1000.0, 1500.0]),
            "density_units": "kg/m^3",
            "surface_tension": np.array([70.0, 50.0]),
            "surface_tension_units": "mN/m",
        },
    )
    radius = strategy.kelvin_radius(
        strategy.molar_mass, np.array([1e-9, 3e-9]), 300.0
    )
    # r_K RT = 2 sigma V_m, with molar volumes 2e-5 and 4e-5 m³/mol.
    np.testing.assert_allclose(
        radius * (GAS_CONSTANT * 300.0), [2.8e-6, 4e-6], rtol=1e-14, atol=0
    )


def test_surface_mass_with_parameters():
    """Test factory function for surface mass strategy with parameters."""
    parameters = {
        "density": np.array([1000.0, 2000.0, 3000.0]),
        "density_units": "kg/m^3",
        "surface_tension": np.array([0.1, 0.2, 0.3]),
        "surface_tension_units": "N/m",
    }
    strategy = SurfaceFactory().get_strategy("mass", parameters)
    assert isinstance(strategy, SurfaceStrategyMass)
    np.testing.assert_allclose(
        strategy.density, parameters["density"], atol=1e-4
    )
    np.testing.assert_allclose(
        strategy.surface_tension, parameters["surface_tension"], atol=1e-4
    )


def test_surface_volume_with_parameters():
    """Test factory function for surface volume strategy with parameters."""
    parameters = {
        "density": np.array([1000.0, 2000.0, 3000.0]),
        "density_units": "kg/m^3",
        "surface_tension": np.array([0.1, 0.2, 0.3]),
        "surface_tension_units": "N/m",
    }
    strategy = SurfaceFactory().get_strategy("volume", parameters)
    assert isinstance(strategy, SurfaceStrategyVolume)
    np.testing.assert_allclose(
        strategy.density, parameters["density"], atol=1e-4
    )
    np.testing.assert_allclose(
        strategy.surface_tension, parameters["surface_tension"], atol=1e-4
    )


def test_invalid_strategy_type():
    """Test factory function with an invalid strategy type."""
    with pytest.raises(ValueError) as excinfo:
        SurfaceFactory().get_strategy("invalid_type")
    assert "Unknown strategy type: invalid_type" in str(excinfo.value)
