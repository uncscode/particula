"""Test the Condensation module."""

import numpy as np
import particula as par
import pytest
from particula.dynamics.condensation.mass_transfer import (
    get_first_order_mass_transport_k,
    get_latent_heat_energy_released,
    get_mass_transfer,
    get_mass_transfer_of_multiple_species,
    get_mass_transfer_of_single_species,
    get_mass_transfer_rate,
    get_mass_transfer_rate_latent_heat,
    get_radius_transfer_rate,
    get_thermal_resistance_factor,
)
from particula.util.constants import GAS_CONSTANT


def test_first_order_mass_transport_k():
    """Test the first_order_mass_transport_k function."""
    radius = 1e-6
    vapor_transition = 0.6
    diffusion_coefficient = 2e-9
    expected_result = 1.5079644737231005e-14
    result = get_first_order_mass_transport_k(
        radius, vapor_transition, diffusion_coefficient
    )
    np.testing.assert_allclose(result, expected_result, rtol=1e-8)


def test_multi_radius_first_order_mass_transport_k():
    """Test the first_order_mass_transport_k function for multiple radii."""
    radius = np.array([1e-6, 2e-6, 3e-6])
    vapor_transition = 0.6
    diffusion_coefficient = 2e-9
    expected_result = np.array([1.50796447e-14, 3.01592895e-14, 4.52389342e-14])
    result = get_first_order_mass_transport_k(
        radius, vapor_transition, diffusion_coefficient
    )
    np.testing.assert_allclose(result, expected_result, rtol=1e-8)


def test_mass_transfer_rate():
    """Test the mass_transfer_rate function."""
    pressure_delta = 10.0
    first_order_mass_transport = 1e-17
    temperature = 300.0
    molar_mass = 0.02897
    expected_result = 1.16143004e-21
    result = get_mass_transfer_rate(
        pressure_delta, first_order_mass_transport, temperature, molar_mass
    )
    assert np.isclose(
        result,
        expected_result,
    )


def test_mass_transfer_mulit_particle_rate():
    """Test the mass_transfer_rate multi radii function."""
    pressure_delta = np.array([10.0, 15.0])
    first_order_mass_transport = np.array([1e-17, 2e-17])
    temperature = 300.0
    molar_mass = 0.02897
    expected_result = np.array([1.16143004e-21, 3.48429013e-21])
    result = get_mass_transfer_rate(
        pressure_delta, first_order_mass_transport, temperature, molar_mass
    )
    np.testing.assert_allclose(result, expected_result, rtol=1e-8)


def test_mass_transfer_rate_changes_sign_at_equilibrium():
    """A signed vapor mass-density difference drives the diffusive flux."""
    temperature = 298.15  # K
    molar_mass = 0.018015  # kg/mol
    transport = 3e-10  # m³/s
    mass_density_delta = np.array([-2e-7, 0.0, 2e-7])  # kg/m³
    pressure_delta = (
        mass_density_delta * (GAS_CONSTANT / molar_mass) * temperature
    )

    rate = get_mass_transfer_rate(
        pressure_delta, transport, temperature, molar_mass
    )

    # Allow roundoff at kg/s scales while requiring zero flux at equilibrium.
    np.testing.assert_allclose(rate, [-6e-17, 0.0, 6e-17], rtol=1e-12, atol=0.0)


def test_thermal_resistance_factor_isothermal_limit():
    """Ensure latent heat of zero returns the isothermal limit."""
    diffusion_coefficient = 2.5e-5
    latent_heat = 0.0
    vapor_pressure_surface = 2339.0
    thermal_conductivity = 0.0257
    temperature = 293.0
    molar_mass = 0.018015
    expected = GAS_CONSTANT / molar_mass * temperature
    result = get_thermal_resistance_factor(
        diffusion_coefficient=diffusion_coefficient,
        latent_heat=latent_heat,
        vapor_pressure_surface=vapor_pressure_surface,
        thermal_conductivity=thermal_conductivity,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    np.testing.assert_allclose(result, expected, rtol=1e-15)


def test_thermal_resistance_factor_water_293k():
    """Check known water-in-air values at 293 K."""
    diffusion_coefficient = 2.5e-5
    latent_heat = 2.454e6
    vapor_pressure_surface = 2339.0
    thermal_conductivity = 0.0257
    temperature = 293.0
    molar_mass = 0.018015
    expected = 461992.50781411503
    result = get_thermal_resistance_factor(
        diffusion_coefficient=diffusion_coefficient,
        latent_heat=latent_heat,
        vapor_pressure_surface=vapor_pressure_surface,
        thermal_conductivity=thermal_conductivity,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_thermal_resistance_factor_reference_value():
    """Lock a reference value to confirm sign and scale behavior."""
    diffusion_coefficient = 1.0
    latent_heat = 1.0
    vapor_pressure_surface = 1.0
    thermal_conductivity = 1.0
    temperature = 1.0
    molar_mass = 1.0
    expected = 7.43473497315324
    result = get_thermal_resistance_factor(
        diffusion_coefficient=diffusion_coefficient,
        latent_heat=latent_heat,
        vapor_pressure_surface=vapor_pressure_surface,
        thermal_conductivity=thermal_conductivity,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    np.testing.assert_allclose(result, expected, rtol=1e-9)


def test_thermal_resistance_factor_array_broadcasting():
    """Verify array inputs broadcast and preserve shape."""
    diffusion_coefficient = 2.5e-5
    latent_heat = np.array([0.0, 1.0e6])
    vapor_pressure_surface = np.array([1000.0, 2000.0])
    thermal_conductivity = 0.0257
    temperature = 293.0
    molar_mass = 0.018015
    result = get_thermal_resistance_factor(
        diffusion_coefficient=diffusion_coefficient,
        latent_heat=latent_heat,
        vapor_pressure_surface=vapor_pressure_surface,
        thermal_conductivity=thermal_conductivity,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    assert np.asarray(result).shape == latent_heat.shape

    latent_heat_2d = np.array([[0.0, 1.0e6], [2.0e6, 3.0e6]])
    vapor_pressure_2d = np.array([[1000.0, 1500.0], [2000.0, 2500.0]])
    result_2d = get_thermal_resistance_factor(
        diffusion_coefficient=diffusion_coefficient,
        latent_heat=latent_heat_2d,
        vapor_pressure_surface=vapor_pressure_2d,
        thermal_conductivity=thermal_conductivity,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    assert np.asarray(result_2d).shape == latent_heat_2d.shape


def test_thermal_resistance_factor_temperature_molar_mass_broadcasting():
    """Ensure temperature and molar mass arrays broadcast correctly."""
    diffusion_coefficient = 2.5e-5
    latent_heat = 2.454e6
    vapor_pressure_surface = 2339.0
    thermal_conductivity = 0.0257
    temperature = np.array([285.0, 293.0])
    molar_mass = np.array([[0.018015], [0.02897]])
    result = get_thermal_resistance_factor(
        diffusion_coefficient=diffusion_coefficient,
        latent_heat=latent_heat,
        vapor_pressure_surface=vapor_pressure_surface,
        thermal_conductivity=thermal_conductivity,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    assert np.asarray(result).shape == (2, 2)


def test_thermal_resistance_excess_scales_with_surface_pressure():
    """The heat-transfer term vanishes at zero vapor pressure and scales with it."""
    temperature = 293.15  # K
    molar_mass = 0.018015  # kg/mol
    resistance = get_thermal_resistance_factor(
        diffusion_coefficient=2.5e-5,  # m²/s
        latent_heat=2.454e6,  # J/kg
        vapor_pressure_surface=np.array([0.0, 1000.0, 2000.0]),  # Pa
        thermal_conductivity=0.0257,  # W/(m·K)
        temperature=temperature,
        molar_mass=molar_mass,
    )

    isothermal_resistance = GAS_CONSTANT * temperature / molar_mass  # J/kg
    assert resistance[0] == pytest.approx(isothermal_resistance, rel=1e-12)
    excess = resistance[1:] - isothermal_resistance
    assert excess[0] > 0.0
    assert excess[1] == pytest.approx(2.0 * excess[0], rel=1e-12, abs=0.0)


@pytest.mark.parametrize("latent_heat", [1.0e6, 2.0e6, 2.454e6])
def test_thermal_resistance_factor_positive_vs_baseline(latent_heat):
    """Thermal factor should be no less than the isothermal baseline."""
    diffusion_coefficient = 2.5e-5
    vapor_pressure_surface = 2339.0
    thermal_conductivity = 0.0257
    temperature = 293.0
    molar_mass = 0.018015
    baseline = GAS_CONSTANT / molar_mass * temperature
    result = get_thermal_resistance_factor(
        diffusion_coefficient=diffusion_coefficient,
        latent_heat=latent_heat,
        vapor_pressure_surface=vapor_pressure_surface,
        thermal_conductivity=thermal_conductivity,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    assert result >= baseline


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("diffusion_coefficient", -1.0),
        ("latent_heat", -1.0),
        ("vapor_pressure_surface", -1.0),
        ("thermal_conductivity", 0.0),
        ("thermal_conductivity", -1.0),
        ("temperature", 0.0),
        ("temperature", -1.0),
        ("molar_mass", 0.0),
        ("molar_mass", -1.0),
    ],
)
def test_thermal_resistance_factor_rejects_invalid_inputs(field, value):
    """Invalid inputs should raise ValueError from validation."""
    kwargs = {
        "diffusion_coefficient": 2.5e-5,
        "latent_heat": 2.454e6,
        "vapor_pressure_surface": 2339.0,
        "thermal_conductivity": 0.0257,
        "temperature": 293.0,
        "molar_mass": 0.018015,
    }
    kwargs[field] = value
    with pytest.raises(ValueError, match="positive|nonnegative"):
        get_thermal_resistance_factor(**kwargs)


def test_thermal_resistance_factor_rejects_nonpositive_result():
    """Non-positive thermal factors should raise a ValueError."""
    with pytest.raises(ValueError, match="Thermal resistance factor"):
        get_thermal_resistance_factor(
            diffusion_coefficient=1.0e6,
            latent_heat=1.0,
            vapor_pressure_surface=1.0e6,
            thermal_conductivity=1.0,
            temperature=1.0,
            molar_mass=0.08314,
        )


def test_mass_transfer_rate_latent_heat_isothermal_parity():
    """Latent heat of zero should match the isothermal rate (scalar)."""
    pressure_delta = 23.39
    first_order_mass_transport = 1.5e-14
    temperature = 293.0
    molar_mass = 0.018015
    result = get_mass_transfer_rate_latent_heat(
        pressure_delta=pressure_delta,
        first_order_mass_transport=first_order_mass_transport,
        temperature=temperature,
        molar_mass=molar_mass,
        latent_heat=0.0,
        thermal_conductivity=0.0257,
        vapor_pressure_surface=2339.0,
        diffusion_coefficient=2.5e-5,
    )
    expected = get_mass_transfer_rate(
        pressure_delta=pressure_delta,
        first_order_mass_transport=first_order_mass_transport,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    np.testing.assert_allclose(result, expected, rtol=1e-15)


def test_mass_transfer_rate_latent_heat_isothermal_parity_array():
    """Latent heat of zero should match isothermal rate (arrays)."""
    pressure_delta = np.array([10.0, 15.0])
    first_order_mass_transport = np.array([1e-17, 2e-17])
    temperature = np.array([300.0, 310.0])
    molar_mass = np.array([0.02897, 0.018015])
    result = get_mass_transfer_rate_latent_heat(
        pressure_delta=pressure_delta,
        first_order_mass_transport=first_order_mass_transport,
        temperature=temperature,
        molar_mass=molar_mass,
        latent_heat=0.0,
        thermal_conductivity=0.0257,
        vapor_pressure_surface=2339.0,
        diffusion_coefficient=2.5e-5,
    )
    expected = get_mass_transfer_rate(
        pressure_delta=pressure_delta,
        first_order_mass_transport=first_order_mass_transport,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    np.testing.assert_allclose(result, expected, rtol=1e-15)


def test_mass_transfer_rate_latent_heat_rate_reduction():
    """Non-isothermal rate magnitude should be reduced when latent heat > 0."""
    pressure_delta = np.array([23.39, -23.39])
    first_order_mass_transport = 1.5e-14
    temperature = 293.0
    molar_mass = 0.018015
    latent_heat = 2.454e6
    thermal_conductivity = 0.0257
    vapor_pressure_surface = 2339.0
    diffusion_coefficient = 2.5e-5
    non_isothermal = get_mass_transfer_rate_latent_heat(
        pressure_delta=pressure_delta,
        first_order_mass_transport=first_order_mass_transport,
        temperature=temperature,
        molar_mass=molar_mass,
        latent_heat=latent_heat,
        thermal_conductivity=thermal_conductivity,
        vapor_pressure_surface=vapor_pressure_surface,
        diffusion_coefficient=diffusion_coefficient,
    )
    isothermal = get_mass_transfer_rate(
        pressure_delta=pressure_delta,
        first_order_mass_transport=first_order_mass_transport,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    assert np.all(np.abs(non_isothermal) < np.abs(isothermal))


def test_mass_transfer_rate_latent_heat_water_293k():
    """Check water-in-air values at 293 K with latent heat correction."""
    pressure_delta = 23.39
    first_order_mass_transport = 1.5e-14
    temperature = 293.0
    molar_mass = 0.018015
    latent_heat = 2.454e6
    thermal_conductivity = 0.0257
    vapor_pressure_surface = 2339.0
    diffusion_coefficient = 2.5e-5
    thermal_factor = get_thermal_resistance_factor(
        diffusion_coefficient=diffusion_coefficient,
        latent_heat=latent_heat,
        vapor_pressure_surface=vapor_pressure_surface,
        thermal_conductivity=thermal_conductivity,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    expected = first_order_mass_transport * pressure_delta / thermal_factor
    result = get_mass_transfer_rate_latent_heat(
        pressure_delta=pressure_delta,
        first_order_mass_transport=first_order_mass_transport,
        temperature=temperature,
        molar_mass=molar_mass,
        latent_heat=latent_heat,
        thermal_conductivity=thermal_conductivity,
        vapor_pressure_surface=vapor_pressure_surface,
        diffusion_coefficient=diffusion_coefficient,
    )
    isothermal_rate = get_mass_transfer_rate(
        pressure_delta=pressure_delta,
        first_order_mass_transport=first_order_mass_transport,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    assert result > 0.0
    assert expected < isothermal_rate
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_mass_transfer_rate_latent_heat_array_shapes():
    """Mix scalar and array inputs to confirm broadcasting."""
    pressure_delta = np.array([[10.0], [15.0]])
    first_order_mass_transport = np.array(
        [[1e-17, 2e-17, 3e-17], [1.1e-17, 2.1e-17, 3.1e-17]]
    )
    temperature = np.array([[290.0], [300.0]])
    result = get_mass_transfer_rate_latent_heat(
        pressure_delta=pressure_delta,
        first_order_mass_transport=first_order_mass_transport,
        temperature=temperature,
        molar_mass=0.02897,
        latent_heat=2.454e6,
        thermal_conductivity=0.0257,
        vapor_pressure_surface=2339.0,
        diffusion_coefficient=2.5e-5,
    )
    assert np.asarray(result).shape == (2, 3)
    assert np.all(np.isfinite(result))


def test_mass_transfer_rate_latent_heat_validation_negative_latent_heat():
    """Negative latent heat should raise a validation error."""
    with pytest.raises(ValueError, match="latent_heat"):
        get_mass_transfer_rate_latent_heat(
            pressure_delta=10.0,
            first_order_mass_transport=1e-17,
            temperature=293.0,
            molar_mass=0.018015,
            latent_heat=-1.0,
            thermal_conductivity=0.0257,
            vapor_pressure_surface=2339.0,
            diffusion_coefficient=2.5e-5,
        )


def test_mass_transfer_rate_latent_heat_validation_zero_temperature():
    """Zero temperature should raise a validation error."""
    with pytest.raises(ValueError, match="temperature"):
        get_mass_transfer_rate_latent_heat(
            pressure_delta=10.0,
            first_order_mass_transport=1e-17,
            temperature=0.0,
            molar_mass=0.018015,
            latent_heat=2.454e6,
            thermal_conductivity=0.0257,
            vapor_pressure_surface=2339.0,
            diffusion_coefficient=2.5e-5,
        )


def test_mass_transfer_rate_latent_heat_validation_negative_molar_mass():
    """Negative molar mass should raise a validation error."""
    with pytest.raises(ValueError, match="molar_mass"):
        get_mass_transfer_rate_latent_heat(
            pressure_delta=10.0,
            first_order_mass_transport=1e-17,
            temperature=293.0,
            molar_mass=-0.01,
            latent_heat=2.454e6,
            thermal_conductivity=0.0257,
            vapor_pressure_surface=2339.0,
            diffusion_coefficient=2.5e-5,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("diffusion_coefficient", -1.0),
        ("thermal_conductivity", 0.0),
        ("thermal_conductivity", -1.0),
        ("vapor_pressure_surface", -1.0),
    ],
)
def test_mass_transfer_rate_latent_heat_validation_additional_inputs(
    field, value
):
    """Additional validated inputs should reject invalid values."""
    kwargs = {
        "pressure_delta": 10.0,
        "first_order_mass_transport": 1e-17,
        "temperature": 293.0,
        "molar_mass": 0.018015,
        "latent_heat": 2.454e6,
        "thermal_conductivity": 0.0257,
        "vapor_pressure_surface": 2339.0,
        "diffusion_coefficient": 2.5e-5,
    }
    kwargs[field] = value
    with pytest.raises(ValueError, match=field):
        get_mass_transfer_rate_latent_heat(**kwargs)


def test_latent_heat_energy_released_precision():
    """Check latent heat energy calculation at high precision."""
    mass_transfer = 1.5e-15
    latent_heat = 2.454e6
    expected = 3.681e-9
    result = get_latent_heat_energy_released(
        mass_transfer=mass_transfer,
        latent_heat=latent_heat,
    )
    np.testing.assert_allclose(result, expected, rtol=1e-14)


def test_latent_heat_energy_released_sign_convention():
    """Positive mass transfer releases heat; negative absorbs heat."""
    latent_heat = 2.454e6
    positive_result = get_latent_heat_energy_released(
        mass_transfer=1.0e-15,
        latent_heat=latent_heat,
    )
    negative_result = get_latent_heat_energy_released(
        mass_transfer=-1.0e-15,
        latent_heat=latent_heat,
    )
    assert positive_result > 0.0
    assert negative_result < 0.0


def test_latent_heat_energy_released_zero_latent_heat():
    """Zero latent heat returns exact zero."""
    result = get_latent_heat_energy_released(
        mass_transfer=1.0e-15,
        latent_heat=0.0,
    )
    assert result == 0.0


def test_latent_heat_energy_released_zero_mass_transfer():
    """Zero mass transfer returns exact zero."""
    result = get_latent_heat_energy_released(
        mass_transfer=0.0,
        latent_heat=2.454e6,
    )
    assert result == 0.0


def test_latent_heat_energy_released_array_shapes():
    """Broadcast scalar and array inputs and preserve shapes."""
    mass_transfer_1d = np.array([1.0e-15, -2.0e-15])
    latent_heat_scalar = 2.454e6
    result_1d = get_latent_heat_energy_released(
        mass_transfer=mass_transfer_1d,
        latent_heat=latent_heat_scalar,
    )
    expected_1d = mass_transfer_1d * latent_heat_scalar
    assert np.asarray(result_1d).shape == mass_transfer_1d.shape
    np.testing.assert_allclose(result_1d, expected_1d, rtol=1e-14)

    mass_transfer_2d = np.array([[1.0e-15, -1.0e-15], [2.0e-15, 3.0e-15]])
    latent_heat_1d = np.array([2.454e6, 1.8e6])
    result_2d = get_latent_heat_energy_released(
        mass_transfer=mass_transfer_2d,
        latent_heat=latent_heat_1d,
    )
    expected_2d = mass_transfer_2d * latent_heat_1d
    assert np.asarray(result_2d).shape == mass_transfer_2d.shape
    np.testing.assert_allclose(result_2d, expected_2d, rtol=1e-14)


def test_latent_heat_energy_released_list_inputs():
    """List inputs should coerce to arrays before multiplication."""
    mass_transfer = [1.0e-15, -2.0e-15]
    latent_heat = [2.454e6, 1.8e6]
    result = get_latent_heat_energy_released(
        mass_transfer=mass_transfer,
        latent_heat=latent_heat,
    )
    expected = np.asarray(mass_transfer) * np.asarray(latent_heat)
    np.testing.assert_allclose(result, expected, rtol=1e-14)


def test_latent_heat_energy_released_validation_negative_latent_heat():
    """Negative latent heat should raise validation error."""
    with pytest.raises(ValueError, match="latent_heat"):
        get_latent_heat_energy_released(
            mass_transfer=1.0e-15,
            latent_heat=-1.0,
        )


@pytest.mark.parametrize("latent_heat", [np.nan, np.inf])
def test_latent_heat_energy_released_validation_nonfinite_latent_heat(
    latent_heat,
):
    """Non-finite latent heat should raise validation error."""
    with pytest.raises(ValueError, match="latent_heat"):
        get_latent_heat_energy_released(
            mass_transfer=1.0e-15,
            latent_heat=latent_heat,
        )


@pytest.mark.parametrize("mass_transfer", [np.nan, np.inf])
def test_latent_heat_energy_released_validation_nonfinite_mass_transfer(
    mass_transfer,
):
    """Non-finite mass transfer should raise validation error."""
    with pytest.raises(ValueError, match="mass_transfer"):
        get_latent_heat_energy_released(
            mass_transfer=mass_transfer,
            latent_heat=2.454e6,
        )


def test_latent_heat_energy_released_public_reexport():
    """Public API should re-export the latent heat helper."""
    result = par.dynamics.get_latent_heat_energy_released(
        mass_transfer=1.0e-15,
        latent_heat=2.454e6,
    )
    assert result == pytest.approx(2.454e-9)


def test_multi_species_mass_transfer_rate():
    """Test the mass_transfer_rate function for multiple species."""
    pressure_delta = np.array([10.0, 15.0])
    first_order_mass_transport = np.array([1e-17, 2e-17])
    temperature = 300.0
    molar_mass = np.array([0.02897, 0.018015])
    expected_result = np.array([1.16143004e-21, 2.16670648e-21])
    result = get_mass_transfer_rate(
        pressure_delta, first_order_mass_transport, temperature, molar_mass
    )
    np.testing.assert_allclose(result, expected_result, rtol=1e-8)


def test_single_species_condensation_not_enough_gas_mass():
    """Test mass transfer for a single particle species where there is not
    enough gas mass for full condensation.
    """
    mass_rate = np.array([0.1, 0.5])  # kg/s (mass transfer rate per particle)
    time_step = 10  # seconds
    gas_mass = np.array([0.5])  # kg (not enough to satisfy both requests)
    particle_mass = np.array([1.0, 50])  # kg
    particle_concentration = np.array([1, 0.5])  # particles/m^3

    # Calculate the total mass to be transferred, accounting for particle
    # concentration
    total_mass_to_change = (
        mass_rate * time_step * particle_concentration
    )  # Total mass requested

    # Total requested mass is (0.1 * 10 * 1) + (0.5 * 10 * 0.5) = 1.0 kg,
    # but only 0.5 kg is available
    # Scaling factor: we need to scale the mass transfer so that the total
    # matches the available gas mass
    scaling_factor = gas_mass / total_mass_to_change.sum()

    # Expected mass transfer is the scaled version of the mass_to_change
    expected_mass_transfer = total_mass_to_change * scaling_factor

    # Calculate using the direct single species function
    result_direct = get_mass_transfer_of_single_species(
        mass_rate, time_step, gas_mass, particle_mass, particle_concentration
    )
    np.testing.assert_allclose(result_direct, expected_mass_transfer, rtol=1e-8)
    # second calc
    result_direct2 = get_mass_transfer_of_single_species(
        mass_rate, time_step, gas_mass, particle_mass, particle_concentration
    )
    np.testing.assert_allclose(
        result_direct2, expected_mass_transfer, rtol=1e-8
    )

    # Calculate using the general helper function
    result = get_mass_transfer(
        mass_rate, time_step, gas_mass, particle_mass, particle_concentration
    )
    np.testing.assert_allclose(result, expected_mass_transfer, rtol=1e-8)


def test_single_species_evaporation_not_enough_particle_mass():
    """Test mass transfer for a single particle species where there is not
    enough particle mass for full evaporation.
    """
    mass_rate = np.array([-0.2, -8])  # kg/s (negative for evaporation)
    time_step = 10  # seconds
    gas_mass = np.array([1.0])  # kg
    particle_mass = np.array([0.8, 0.3])  # kg per particle
    particle_concentration = np.array([1, 5])  # particles/m^3

    # ───── expected result ────────────────────────────────────────────
    requested = mass_rate * time_step * particle_concentration
    inventory = (particle_mass * particle_concentration).sum()

    # species-level down-scaling (evaporation)
    scale = 1.0
    if requested.sum() < 0.0 and -requested.sum() > inventory:
        scale = inventory / (-requested.sum())
    scaled = requested * scale

    # per-bin clip so we never evaporate more than each bin owns
    per_bin_limit = -particle_mass * particle_concentration
    expected_mass_transfer = np.maximum(scaled, per_bin_limit)

    result_direct = get_mass_transfer_of_single_species(
        mass_rate, time_step, gas_mass, particle_mass, particle_concentration
    )
    np.testing.assert_allclose(result_direct, expected_mass_transfer, rtol=1e-8)

    result = get_mass_transfer(
        mass_rate, time_step, gas_mass, particle_mass, particle_concentration
    )
    np.testing.assert_allclose(result, expected_mass_transfer, rtol=1e-8)


def test_multiple_species_condensation():
    """Test mass transfer for multiple particle and gas species (n=2, m=3)
    where there is not enough gas mass for full condensation, and particle
    concentration is greater than 1.
    """
    # mass_rate for 2 particles and 3 gas species
    mass_rate = np.array([[0.1, 0.05, 0.03], [0.2, 0.15, 0.07]])  # kg/s
    time_step = 10  # seconds

    # gas_mass for 3 gas species
    gas_mass = np.array([1.0, 0.8, 0.5])  # kg

    # particle_mass for 2 particles and 3 gas species
    particle_mass = np.array([[1.0, 0.9, 0.8], [1.2, 1.0, 0.7]])  # kg

    # particle_concentration for 2 particles, greater than 1
    particle_concentration = np.array([5, 4])  # particles/m^3

    # Step 1: Calculate the total mass to change (before scaling)
    mass_to_change = (
        mass_rate * time_step * particle_concentration[:, np.newaxis]
    )

    # Step 2: Calculate the total requested mass for each gas species
    total_requested_mass = mass_to_change.sum(axis=0)

    # Step 3: Apply scaling if requested mass exceeds available gas mass
    scaling_factor = np.ones_like(gas_mass)
    scaling_mask = total_requested_mass > gas_mass
    scaling_factor[scaling_mask] = (
        gas_mass[scaling_mask] / total_requested_mass[scaling_mask]
    )

    # Step 4: Calculate expected mass transfer (scaled)
    expected_mass_transfer = mass_to_change * scaling_factor

    # Test the direct multiple species function
    result_direct = get_mass_transfer_of_multiple_species(
        mass_rate, time_step, gas_mass, particle_mass, particle_concentration
    )
    # Check that the total mass transfer for each gas species is equal to the
    # total mass transfer for the gas phase
    np.testing.assert_allclose(result_direct.sum(axis=0), gas_mass, rtol=1e-8)
    # Check for each individual particle and species
    np.testing.assert_allclose(result_direct, expected_mass_transfer, rtol=1e-8)

    # Test the general helper function
    result = get_mass_transfer(
        mass_rate, time_step, gas_mass, particle_mass, particle_concentration
    )
    np.testing.assert_allclose(result, expected_mass_transfer, rtol=1e-8)


def test_multiple_species_evaporation_column_inventory_limit():
    """Evaporation across several species should never remove more mass
    than the *total particle inventory* of that species, even when
    the requested evaporation (rate × dt × conc) is far larger.

    Scenario
    --------
    * 2 particle‐size bins, 2 condensable species.
    * All fluxes are negative (evaporation).
    * Requested evaporation in each species exceeds its inventory
      so the routine must down-scale the column uniformly, then
      apply per-bin clipping.

    Expected behaviour
    ------------------
    * Column sum for every species equals **at most** the inventory.
    * No individual bin evaporates more mass than it owns.
    """
    # ──────────────────────────────────────────────────────────────
    # Inputs
    # ──────────────────────────────────────────────────────────────
    mass_rate = np.array([[-1.0, -0.2], [-1.5, -0.6]])  # kg s⁻¹  (shape 2×2)
    time_step = 10.0  # s

    # Gas mass is irrelevant for evaporation limit, pick generous values
    gas_mass = np.array([100.0, 100.0])  # kg  (shape 2,)

    particle_mass = np.array([[0.4, 0.2], [0.6, 0.3]])  # kg  (shape 2×2)

    particle_concentration = np.array([1.0, 1.0])  # # m⁻³  (shape 2,)

    # ──────────────────────────────────────────────────────────────
    # Manually compute the *expected* result following the algorithm
    # ──────────────────────────────────────────────────────────────
    requested = mass_rate * time_step * particle_concentration[:, None]
    # column sums (negative => evaporation)
    total_req = requested.sum(axis=0)  # [-25.0, -8.0]

    # inventories per species (positive)
    inventory = (particle_mass * particle_concentration[:, None]).sum(axis=0)
    # [1.0, 0.5]

    # species-level down-scaling
    scale = np.where(
        -total_req > inventory, inventory / (-total_req), 1.0
    )  # [0.04, 0.0625]
    scaled = requested * scale  # broadcast

    # per-bin clip so we never exceed its own mass
    per_bin_limit = -particle_mass * particle_concentration[:, None]
    expected = np.maximum(scaled, per_bin_limit)

    # ──────────────────────────────────────────────────────────────
    # Call the routine under test
    # ──────────────────────────────────────────────────────────────
    result = get_mass_transfer_of_multiple_species(
        mass_rate=mass_rate,
        time_step=time_step,
        gas_mass=gas_mass,
        particle_mass=particle_mass,
        particle_concentration=particle_concentration,
    )

    # ──────────────────────────────────────────────────────────────
    # Assertions
    # ──────────────────────────────────────────────────────────────
    # 1. element-wise equality
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_condensation_inventory_limit():
    """Requested condensation exceeds gas_mass → routine must down-scale so that
    the column sum equals the available gas.
    """
    # 2 size bins × 1 species (condensation only, values > 0)
    mass_rate = np.array([[0.5], [0.8]])  # kg s⁻¹
    time_step = 10.0  # s

    gas_mass = np.array([1.0])  # kg (scarce)
    particle_mass = np.array([[0.1], [0.1]])  # kg
    particle_conc = np.array([10.0, 10.0])  # # m⁻³

    # -------- expected result ------------------------------------------------
    requested = mass_rate * time_step * particle_conc[:, None]
    scale = gas_mass[0] / requested.sum()  # 1 / 130
    expected = requested * scale  # shape (2,1)

    # -------- routine under test --------------------------------------------
    res = get_mass_transfer_of_multiple_species(
        mass_rate, time_step, gas_mass, particle_mass, particle_conc
    )

    # elementwise equality
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=1e-12)
    # column-sum (mass conservation vs. gas reservoir)
    np.testing.assert_allclose(res.sum(axis=0), gas_mass, rtol=1e-12)


# ──────────────────────────────────────────────────────────────────────────
# Evaporation-limited case ─ scarce particle inventory, ample gas
# ──────────────────────────────────────────────────────────────────────────
def test_evaporation_inventory_limit():
    """Requested evaporation exceeds the particle inventory → routine must
    down-scale so that the column sum does not exceed −inventory and no bin
    evaporates more mass than it owns.
    """
    # 2 size bins × 1 species (evaporation only, values < 0)
    mass_rate = np.array([[-1.0], [-1.5]])  # kg s⁻¹
    time_step = 10.0  # s

    gas_mass = np.array([100.0])  # kg (irrelevant, ample)
    particle_mass = np.array([[0.1], [0.3]])  # kg
    particle_conc = np.array([10.0, 10.0])  # # m⁻³

    # inventories and per-bin limits
    inventory = (particle_mass * particle_conc[:, None]).sum(axis=0)  # [4.]
    per_bin_evap_limit = (
        -particle_mass * particle_conc[:, None]
    )  # [[-1.], [-3.]]

    # -------- expected result ------------------------------------------------
    requested = (
        mass_rate * time_step * particle_conc[:, None]
    )  # [[-100.], [-150.]]
    scale = inventory[0] / -requested.sum()  # 4 / 250
    scaled = requested * scale  # down-scaled
    expected = np.maximum(scaled, per_bin_evap_limit)  # per-bin clip

    # -------- routine under test --------------------------------------------
    res = get_mass_transfer_of_multiple_species(
        mass_rate, time_step, gas_mass, particle_mass, particle_conc
    )

    # elementwise equality
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=1e-12)
    # column-sum should equal −inventory or be slightly less (if per-bin clip)
    np.testing.assert_allclose(
        res.sum(axis=0), expected.sum(axis=0), rtol=1e-12
    )
    # per-bin safety: never exceed negative inventory
    assert np.all(res >= per_bin_evap_limit - 1e-12)


def test_zero_mass_transfer():
    """Test mass transfer when there is no mass transfer."""
    mass_rate = np.array([0.0])  # No mass transfer
    time_step = 10  # seconds
    gas_mass = np.array([1.0])  # kg
    particle_mass = np.array([1.0])  # kg
    particle_concentration = np.array([1])  # particles/m^3

    expected_mass_transfer = np.array([0.0])  # No mass transfer should occur

    result = get_mass_transfer(
        mass_rate, time_step, gas_mass, particle_mass, particle_concentration
    )
    np.testing.assert_array_almost_equal(result, expected_mass_transfer)


def test_radius_transfer_rate():
    """Test the radius_transfer_rate function."""
    # Test normal case
    result = get_radius_transfer_rate(1e-21, 1e-6, 1000)
    np.testing.assert_allclose(result, 7.95774715e-14, rtol=1e-8, atol=0.0)

    # Test edge cases
    np.testing.assert_allclose(get_radius_transfer_rate(0, 1e-6, 1000), 0)

    # Test with array inputs
    mass_rate = np.array([1e-21, 2e-21])  # kg/s
    radius = np.array([1e-6, 2e-6])  # m
    density = 1000  # kg/m^3
    expected_result = np.array([7.95774715e-14, 3.97887358e-14])  # m/s
    result = get_radius_transfer_rate(mass_rate, radius, density)
    np.testing.assert_allclose(result, expected_result, rtol=1e-8, atol=0.0)

    # Test with zero mass rate
    mass_rate = np.array([1e-21, 0])  # kg/s
    radius = np.array([1e-6, 2e-6])  # m
    density = 1000  # kg/m^3
    expected_result = np.array([7.95774715e-14, 0])  # m/s
    result = get_radius_transfer_rate(mass_rate, radius, density)
    np.testing.assert_allclose(result, expected_result, rtol=1e-8, atol=0.0)


def test_radius_transfer_rate_preserves_signed_spherical_mass_flux():
    """Recover per-species flux from each sphere's fractional growth rate."""
    radius = np.array([0.5e-6, 2e-6])  # m, particle axis
    density = 1000.0  # kg/m³
    mass_rate = np.array([[2e-17, -1e-17], [-3e-17, 0.0]])  # kg/s

    radius_rate = get_radius_transfer_rate(mass_rate, radius, density)

    # At fixed density, m ∝ r³ and (dm/dt)/m = 3 (dr/dt)/r.
    sphere_mass = (4 / 3) * np.pi * radius**3 * density
    recovered_mass_rate = 3 * (sphere_mass / radius)[:, None] * radius_rate
    np.testing.assert_allclose(
        recovered_mass_rate, mass_rate, rtol=1e-12, atol=0.0
    )


def test_mixed_condensation_and_evaporation_inventory_limit():
    """Mixed-sign fluxes: one bin condenses while another evaporates.
    Only the *condensation* part must be down–scaled to respect the
    limited gas reservoir; the evaporation part must remain untouched
    except for the usual per-bin inventory clip.
    """
    # ───── scenario ───────────────────────────────────────────────
    # 2 size bins, 1 condensable species
    mass_rate = np.array([0.3, -0.1])  # kg s⁻¹  (+ condense, − evaporate)
    time_step = 10.0  # s
    gas_mass = np.array([1.0])  # kg  (scarce → scaling expected)
    particle_mass = np.array([0.5, 0.5])  # kg per particle
    particle_conc = np.array([1.0, 1.0])  # # m⁻³

    # ───── manual expectation ────────────────────────────────────
    requested = mass_rate * time_step * particle_conc  # [+3.0, −1.0]
    positive_sum = requested[requested > 0.0].sum()  # 3.0
    negative_sum = requested[requested < 0.0].sum()  # −1.0

    # scale *only* the condensation so that the column net equals gas_mass
    if positive_sum + negative_sum > gas_mass[0]:
        cond_scale = (gas_mass[0] - negative_sum) / positive_sum
    else:
        cond_scale = 1.0

    expected = np.where(requested > 0.0, requested * cond_scale, requested)

    # per-bin evaporation cannot exceed its inventory
    per_bin_limit = -particle_mass * particle_conc  # [−0.5, −0.5]
    expected = np.maximum(expected, per_bin_limit)

    # ───── routine under test ────────────────────────────────────
    result = get_mass_transfer_of_single_species(
        mass_rate=mass_rate,
        time_step=time_step,
        gas_mass=gas_mass,
        particle_mass=particle_mass,
        particle_concentration=particle_conc,
    )

    # ───── assertions ────────────────────────────────────────────
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
