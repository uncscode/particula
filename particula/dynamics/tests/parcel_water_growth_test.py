"""Raw water growth and closed CPU regressions from before extraction."""

import numpy as np
import pytest
from particula.dynamics.parcel import (
    LATENT,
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
