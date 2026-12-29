"""Raw water growth and closed CPU regressions from before extraction."""

import numpy as np
import pytest
from particula.dynamics.parcel import (
    CP,
    LATENT,
    RD,
    RHO_W,
    RV,
    SIGMA,
    ParcelInitialState,
    _water_growth,
    run_parcel,
)
from particula.flow.kinematic.parcel_wind import TabulatedUpdraft


def test_raw_water_growth():
    """Check dry, condensing and evaporating classes against the scalar law."""
    dry = np.array([4e-8, 7e-8, 1e-7])
    radius = np.array([4e-8, 1e-7, 1e-6])
    kappa, temperature, pressure, rh, saturation = (
        0.45,
        290.0,
        87000.0,
        0.9,
        1900.0,
    )
    growth = _water_growth(
        radius, dry, kappa, temperature, pressure, rh, saturation
    )
    fraction = (dry / radius) ** 3
    activity = (1 - fraction) / (1 - fraction + kappa * fraction)
    kelvin_length = 2 * SIGMA / (RHO_W * RV * temperature)
    equilibrium = activity * np.exp(kelvin_length / radius)
    diffusion = 2.11e-5 * 101325 / pressure * (temperature / 273.15) ** 1.94
    conductivity = 0.001 * (4.39 + 0.071 * temperature)
    vapor = RV * temperature / (saturation * diffusion)
    heat = (
        LATENT * (LATENT / RV - temperature) / (conductivity * temperature**2)
    )
    resistance = RHO_W * (vapor + heat)
    np.testing.assert_allclose(growth.diffusion, diffusion, rtol=2e-15)
    np.testing.assert_allclose(growth.resistance, resistance, rtol=2e-15)
    np.testing.assert_allclose(growth.equilibrium, equilibrium, rtol=2e-15)
    np.testing.assert_allclose(
        growth.dr2, 2 * (rh - equilibrium) / resistance, rtol=1e-14
    )
    np.testing.assert_array_equal(np.sign(growth.dr2), [1, 1, -1])


def test_carried_thin_film():
    """A film below radius resolution can still evaporate in dry air."""
    dry = np.array([1e-7])
    water_r3 = dry**3 * 1e-18
    args = (dry, dry, 0.5, 290.0, 87000.0, 0.0, 1900.0)
    bare = _water_growth(*args)
    film = _water_growth(*args, water_r3=water_r3)
    expected = 2e-18 * np.exp(2 * SIGMA / (RV * RHO_W * 290.0 * dry))
    np.testing.assert_array_equal(bare.dr2, 0.0)
    np.testing.assert_allclose(film.equilibrium, expected, rtol=2e-15)
    np.testing.assert_allclose(
        film.dr2, -2 * expected / film.resistance, rtol=2e-15
    )


@pytest.mark.parametrize("phase_exchange", [True, False])
def test_closed_history(phase_exchange):
    """Replay the original Radau trajectory across an off-grid wind reversal."""
    initial = ParcelInitialState(
        np.array([40e-9, 100e-9]),
        np.array([2e7, 5e7]),
        0.5,
        90000.0,
        288.15,
        0.0118,
    )
    wind = TabulatedUpdraft(
        np.array([0.0, 0.75, 2.0]), np.array([2.0, 0.0, -2.0])
    )
    result = run_parcel(
        initial,
        updraft=wind,
        timestep=1.0,
        steps=2,
        device="cpu",
        phase_exchange=phase_exchange,
    )
    if phase_exchange:
        radius = [
            [9.897073097383829e-8, 2.6538469103079646e-7],
            [9.934331072625466e-8, 2.665788681473813e-7],
            [9.870958079267241e-8, 2.645754128217488e-7],
        ]
        temperature = [288.15, 288.14308903189414, 288.15493641133645]
        vapor = [0.0118, 0.011799999945996611, 0.01180000003634418]
        np.testing.assert_allclose(result.wet_radius, radius, rtol=2e-10)
        np.testing.assert_allclose(result.vapor, vapor, rtol=0, atol=2e-15)
    else:
        temperature = [288.15, 288.1430888975573, 288.15493650174477]
        np.testing.assert_array_equal(result.vapor, initial.vapor)
        np.testing.assert_array_equal(
            result.wet_radius, np.tile(result.wet_radius[0], (3, 1))
        )
    np.testing.assert_allclose(
        result.temperature, temperature, rtol=0, atol=1e-10
    )


@pytest.mark.parametrize("mass, thermal", [(0.1, None), (None, 0.6), (1, 1)])
def test_interfacial_resistances(mass, thermal):
    """Build independent surface resistances from incident molecular flux."""
    radius = np.array([0.1, 0.3, 1, 5]) * 1e-6
    temperature = np.array([288.15, 280, 295, 300])
    pressure = np.array([85000, 70000, 95000, 101325])
    saturation = np.array([1700, 990, 2600, 3500])
    rh = np.array([1.01, 0.8, 1.01, 0.8])
    args = (
        radius,
        np.full(4, 50e-9),
        0.61,
        temperature,
        pressure,
        rh,
        saturation,
    )
    bulk = _water_growth(*args)
    corrected = _water_growth(
        *args, mass_accommodation=mass, thermal_accommodation=thermal
    )
    # The one-sided collision flux is number density times mean speed / 4.
    inv_d = 1 / bulk.diffusion
    inv_k = 1 / bulk.conductivity
    if mass is not None:
        vapor_speed = np.sqrt(8 * RV * temperature / np.pi)
        inv_d += 4 / (mass * vapor_speed * radius)
    if thermal is not None:
        air_speed = np.sqrt(8 * RD * temperature / np.pi)
        heat_capacity = CP * pressure / (RD * temperature)
        inv_k += 4 / (thermal * air_speed * radius * heat_capacity)
    np.testing.assert_allclose(corrected.diffusion, 1 / inv_d, rtol=2e-15)
    np.testing.assert_allclose(corrected.conductivity, 1 / inv_k, rtol=2e-15)
    np.testing.assert_array_equal(corrected.equilibrium, bulk.equilibrium)
    vapor = RV * temperature * inv_d / saturation
    heat = LATENT / temperature * (LATENT / (RV * temperature) - 1) * inv_k
    expected = 2 * (rh - bulk.equilibrium) / (RHO_W * (vapor + heat))
    np.testing.assert_allclose(corrected.dr2, expected, rtol=3e-15)
    np.testing.assert_array_equal(np.sign(corrected.dr2), [1, -1, 1, -1])


@pytest.mark.parametrize("mass, tolerance", [(1, 0.011), (0.1, 0.036)])
def test_large_drop_limit(mass, tolerance):
    """At 288.15 K and 850 hPa the kinetic lengths are 0.20 and 0.74 µm."""
    radius = np.array([20, 50, 100]) * 1e-6
    args = (radius, np.full(3, 75e-9), 0.61, 288.15, 85000, 1.01, 1700)
    bulk = _water_growth(*args)
    corrected = _water_growth(
        *args, mass_accommodation=mass, thermal_accommodation=1
    )
    # The relative deficit is length / (radius + length), largest at 20 µm.
    deficit = 1 - corrected.dr2 / bulk.dr2
    assert tolerance > deficit[0] > deficit[1] > deficit[2] > 0
