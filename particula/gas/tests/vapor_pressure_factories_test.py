"""Tests for the vapor pressure factories."""

import pytest
from particula.gas.vapor_pressure_factories import VaporPressureFactory
from particula.gas.vapor_pressure_strategies import (
    AntoineVaporPressureStrategy,
    ClausiusClapeyronStrategy,
    ConstantVaporPressureStrategy,
    WaterBuckStrategy,
)


def test_factory_with_constant_strategy():
    """Test factory creates a ConstantVaporPressureStrategy correctly."""
    strategy = VaporPressureFactory().get_strategy(
        strategy_type="constant",
        parameters={"vapor_pressure": 101325, "vapor_pressure_units": "Pa"},
    )
    assert isinstance(strategy, ConstantVaporPressureStrategy)


def test_factory_with_antoine_strategy():
    """Test factory creates an AntoineVaporPressureStrategy correctly."""
    parameters = {"a": 10.0, "b": 2000.0, "c": 100.0}
    strategy = VaporPressureFactory().get_strategy(
        strategy_type="antoine", parameters=parameters
    )
    assert isinstance(strategy, AntoineVaporPressureStrategy)


def test_factory_with_clausius_clapeyron_strategy():
    """Test factory creates a ClausiusClapeyronStrategy correctly."""
    parameters = {
        "latent_heat": 2260,
        "latent_heat_units": "J/mol",
        "temperature_initial": 300,
        "temperature_initial_units": "K",
        "pressure_initial": 101325,
        "pressure_initial_units": "Pa",
    }
    strategy = VaporPressureFactory().get_strategy(
        strategy_type="clausius_clapeyron", parameters=parameters
    )
    assert isinstance(strategy, ClausiusClapeyronStrategy)


def test_factory_with_water_buck_strategy():
    """Test factory creates a WaterBuckStrategy correctly without
    parameters.
    """
    strategy = VaporPressureFactory().get_strategy(strategy_type="water_buck")
    assert isinstance(strategy, WaterBuckStrategy)


def test_factory_with_saturation_concentration_strategy():
    """Test factory creates a ConstantVaporPressureStrategy from the
    SaturationConcentrationVaporPressureBuilder.
    """
    parameters = {
        "saturation_concentration": 1e-6,
        "saturation_concentration_units": "kg/m^3",
        "molar_mass": 0.018,
        "molar_mass_units": "kg/mol",
        "temperature": 298.15,
        "temperature_units": "K",
    }
    strategy = VaporPressureFactory().get_strategy(
        strategy_type="saturation_concentration",
        parameters=parameters,
    )
    assert isinstance(strategy, ConstantVaporPressureStrategy)


def test_factory_with_unknown_strategy():
    """Test factory raises an error for an unknown strategy."""
    with pytest.raises(ValueError) as excinfo:
        VaporPressureFactory().get_strategy(strategy_type="unknown")
    assert "Unknown strategy type: unknown" in str(excinfo.value)


def test_factory_with_incomplete_parameters():
    """Test factory raises an error when parameters are incomplete for a
    strategy.
    """
    parameters = {"a": 10.0, "b": 2000.0}  # Missing 'c'
    with pytest.raises(ValueError) as excinfo:
        VaporPressureFactory().get_strategy(
            strategy_type="antoine", parameters=parameters
        )
    # Assuming builders check and raise for missing params
    assert "Missing required parameter(s): c" in str(excinfo.value)


@pytest.mark.parametrize(
    "phase,pressure", [("liquid", 191.41), ("ice", 165.34)]
)
def test_buck_builder_and_factory_select_surface(phase, pressure):
    """The optional phase reaches the strategy through either configuration API."""
    from particula.gas import WaterBuckVaporPressureBuilder

    builder = WaterBuckVaporPressureBuilder().set_phase(phase)
    factory = VaporPressureFactory()
    for law in (
        builder.build(),
        factory.get_strategy("water_buck", {"phase": phase}),
    ):
        assert isinstance(law, WaterBuckStrategy)
        assert law.phase == phase
        assert law.pure_vapor_pressure(258.15) == pytest.approx(
            pressure, abs=0.005
        )
    assert factory.get_strategy("water_buck").pure_vapor_pressure(
        258.15
    ) == pytest.approx(165.34, abs=0.005)


@pytest.mark.parametrize("phase", ["mixed", "ICE", "", None, 1, ["ice"]])
def test_unknown_buck_phase_never_falls_back(phase):
    """Reject invalid selectors before evaluating or preparing the model."""
    from particula.gas import (
        WaterBuckVaporPressureBuilder,
        get_buck_vapor_pressure,
    )

    with pytest.raises(ValueError, match="phase"):
        get_buck_vapor_pressure(258.15, phase=phase)
    with pytest.raises(ValueError, match="phase"):
        WaterBuckStrategy(phase=phase)
    law = WaterBuckStrategy(phase="liquid")
    with pytest.raises(ValueError, match="phase"):
        law.phase = phase
    assert law.phase == "liquid"
    with pytest.raises(ValueError, match="phase"):
        WaterBuckVaporPressureBuilder().set_phase(phase)
    with pytest.raises(ValueError, match="phase"):
        VaporPressureFactory().get_strategy("water_buck", {"phase": phase})


def test_buck_factory_rejects_unrecognized_keys():
    """A misspelled option cannot silently select the default switch."""
    with pytest.raises(ValueError, match="phase"):
        VaporPressureFactory().get_strategy("water_buck", {"phases": "liquid"})
