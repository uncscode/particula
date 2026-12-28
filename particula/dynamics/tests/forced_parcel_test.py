"""Native CPU rate checks for prescribed warm air and carried water."""

import math
from dataclasses import replace

import numpy as np
import pytest
from particula.aerosol import Aerosol
from particula.dynamics import _forced_parcel as forced
from particula.dynamics.parcel import (
    RD,
    RHO_W,
    RV,
    WATER_FACTOR,
    ParcelInitialState,
    ParcelTrajectory,
    run_parcel,
)
from particula.gas.environment_data import EnvironmentData
from particula.gas.gas_data import GasData
from particula.particles.particle_data import ParticleData


@pytest.fixture
def batch():
    """Two equal-density samples and an empty cell with water in lane zero."""
    process = forced._WaterParcel(
        kappa=0.5,
        dry_density=1500.0,
        dry_lane=1,
        liquid_lane=0,
        gas_names=("inert", "water"),
        vapor_lane=1,
        rd=287.0,
        rv=461.505,
    )
    volume = np.array([0.25, 4.0, 1.0])
    dry_mass = volume * 1.125
    temperature = np.full(3, 290.0)
    saturation = 611.2 * math.exp(2.5e6 / RV * (1 / 273.15 - 1 / 290.0))
    rh = np.array([0.85, 0.85, 1.01])
    vapor = rh * saturation / (process.rv * temperature)
    pressure = temperature * (1.125 * process.rd + vapor * process.rv)
    masses = np.zeros((3, 3, 2))
    masses[:, :, 1] = (4 * np.pi / 3) * process.dry_density * (5e-8) ** 3
    masses[:, 2, 0] = WATER_FACTOR * ((1e-6) ** 3 - (5e-8) ** 3)
    population = np.array([[2.0, 0.0, 3.0], [32.0, 0.0, 48.0], [0.0, 0.0, 0.0]])
    particles = ParticleData(
        masses=masses,
        population=population,
        charge=np.zeros_like(population),
        density=np.array([RHO_W, process.dry_density]),
        volume=volume,
        distribution_type="discrete",
    )
    gas = GasData(
        name=list(process.gas_names),
        molar_mass=np.array([0.028, 0.01801528]),
        concentration=np.column_stack((np.full(3, 0.001), vapor)),
        partitioning=np.array([False, True]),
    )
    env = EnvironmentData(
        temperature, pressure, np.column_stack((np.zeros(3), rh))
    )
    return (
        Aerosol(particles=particles, gas=gas, environment=env),
        process,
        dry_mass,
    )


def test_native_rates(batch, monkeypatch):
    """Use the shared kernel once per populated box and weight by counts."""
    state, process, mass = batch
    calls = []
    original = forced._water_growth

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(forced, "_water_growth", observe)
    for array in (
        state.particles.masses,
        state.particles.population,
        state.gas.concentration,
        state.environment.saturation_ratio,
        mass,
    ):
        array.flags.writeable = False
    first, second, empty = forced._initial_rates(
        state, process=process, dry_mass=mass
    )
    assert first is not None and second is not None and empty is None
    assert len(calls) == 2
    assert first.growth is calls[0] and second.growth is calls[1]
    np.testing.assert_array_equal(first.slots, [0, 2])
    np.testing.assert_allclose(first.wet_radius, [5e-8, 1e-6], rtol=2e-15)
    np.testing.assert_array_equal(np.sign(first.water_rate), [1, -1])
    expected = 1.5 * WATER_FACTOR * np.array([5e-8, 1e-6]) * first.growth.dr2
    np.testing.assert_allclose(first.water_rate, expected, rtol=2e-15)
    assert first.liquid_mixing_rate == pytest.approx(
        (2 * expected[0] + 3 * expected[1]) / mass[0], rel=3e-15, abs=0
    )
    assert first.liquid_mixing_rate == second.liquid_mixing_rate
    first.wet_radius[:] = 0
    assert np.all(second.wet_radius > 0)
    assert state.particles.masses[0, 2, 0] > 0


def test_native_film(batch):
    """Sub-resolution carried liquid must survive the native conversion."""
    state, process, mass = batch
    state.particles.masses[0, 0, 0] = WATER_FACTOR * (5e-8) ** 3 * 1e-18
    first, second, _ = forced._initial_rates(
        state, process=process, dry_mass=mass
    )
    assert first is not None and second is not None
    assert first.wet_radius[0] == first.dry_radius[0]
    assert first.growth.equilibrium[0] > 0
    assert second.growth.equilibrium[0] == 0


def test_native_snapshot():
    """Read a closed parcel at its carried radius and actual sample volume."""
    initial = ParcelInitialState(
        np.array([6e-8, 1e-7]),
        np.array([2000.0, 3000.0]),
        0.5,
        90000.0,
        288.15,
        0.0118,
        dry_air_mass=0.25,
    )
    result = run_parcel(
        initial, updraft=1.0, timestep=0.25, steps=1, device="cpu"
    )
    assert isinstance(result, ParcelTrajectory)
    state = result.aerosol_at(-1, dry_density=1450.0)
    process = forced._WaterParcel(0.5, 1450.0, 0, 1, ("water",), 0, RD, RV)
    (rates,) = forced._initial_rates(
        state, process=process, dry_mass=np.array([initial.dry_air_mass])
    )
    assert rates is not None
    np.testing.assert_allclose(
        rates.wet_radius, result.wet_radius[-1], rtol=2e-15
    )
    np.testing.assert_allclose(rates.dry_radius, initial.dry_radius, rtol=2e-15)


@pytest.mark.parametrize(
    "fault",
    [
        "oversized",
        "core",
        "count",
        "charge",
        "material",
        "name",
        "flag",
        "molar",
        "gas",
        "humidity",
        "pressure",
        "mass",
        "volume",
        "temperature",
    ],
)
def test_invalid_batch(batch, fault, monkeypatch):
    """One stale box or lane rejects the whole batch before growth."""
    state, process, mass = batch
    p, g, e = state.particles, state.gas, state.environment
    array, index, value = {
        "oversized": (p.masses, (1, 0, 0), WATER_FACTOR * (31e-6) ** 3),
        "core": (p.masses, (1, 0, 1), 0),
        "count": (p.population, (1, 2), 1.5),
        "charge": (p.charge, (1, 2), 1),
        "material": (p.density, 0, 1500.0),
        "name": (g.name, 0, "other"),
        "flag": (g.partitioning, 1, False),
        "molar": (g.molar_mass, 1, 0.018),
        "gas": (g.concentration, (1, 1), 0),
        "humidity": (e.saturation_ratio, (1, 1), 0),
        "pressure": (e.pressure, 2, 100000.0),
        "mass": (mass, 1, np.nan),
        "volume": (p.volume, 1, 1.0),
        "temperature": (e.temperature, 1, 262.0),
    }[fault]
    array[index] = value
    before = p.masses.tobytes(), g.concentration.tobytes()
    monkeypatch.setattr(
        forced, "_water_growth", lambda *a, **kw: pytest.fail("premature rate")
    )
    with pytest.raises(ValueError):
        forced._initial_rates(state, process=process, dry_mass=mass)
    assert (p.masses.tobytes(), g.concentration.tobytes()) == before


@pytest.mark.parametrize(
    "change",
    [
        {"liquid_lane": 1},
        {"vapor_lane": -1},
        {"dry_lane": True},
        {"kappa": 0.0},
        {"rv": np.inf},
    ],
)
def test_invalid_binding(batch, change):
    """Invalid physical and lane parameters cannot form a binding."""
    with pytest.raises(ValueError):
        replace(batch[1], **change)


@pytest.mark.parametrize("field", ["population", "vapor", "dry_mass"])
def test_masked_state(batch, field):
    """Masked values cannot remove a class or bypass an empty box check."""
    state, process, mass = batch
    if field == "population":
        state.particles.population = np.ma.array(
            state.particles.population, mask=False
        )
        state.particles.population[0, 0] = np.ma.masked
    elif field == "vapor":
        state.gas.concentration = np.ma.array(
            state.gas.concentration, mask=False
        )
        state.gas.concentration[2, 1] = np.ma.masked
    else:
        mass = np.ma.array(mass, mask=[False, False, True])
    with pytest.raises(ValueError, match="masked"):
        forced._initial_rates(state, process=process, dry_mass=mass)


def test_scalar_precision(batch):
    """An exactly represented scalar must not lower the working precision."""
    state, process, mass = batch
    narrow = replace(process, dry_density=np.float32(1500))
    expected = forced._initial_rates(state, process=process, dry_mass=mass)[0]
    actual = forced._initial_rates(state, process=narrow, dry_mass=mass)[0]
    assert expected is not None and actual is not None
    np.testing.assert_array_equal(actual.dry_radius, expected.dry_radius)
    np.testing.assert_array_equal(actual.water_rate, expected.water_rate)


def test_low_humidity_snapshot():
    """Recover RH from vapor through the lossy supersaturation round trip."""
    initial = ParcelInitialState(
        np.array([6e-8]), np.array([2000.0]), 0.5, 90000.0, 288.15, 1e-6
    )
    result = run_parcel(
        initial,
        updraft=0.0,
        timestep=0.25,
        steps=1,
        device="cpu",
        phase_exchange=False,
    )
    assert isinstance(result, ParcelTrajectory)
    state = result.aerosol_at(0, dry_density=1450.0)
    process = forced._WaterParcel(0.5, 1450.0, 0, 1, ("water",), 0, RD, RV)
    forced._initial_rates(state, process=process, dry_mass=np.array([1.0]))
    state.environment.saturation_ratio[0, 0] += 1e-14
    with pytest.raises(ValueError, match="humidity"):
        forced._initial_rates(state, process=process, dry_mass=np.array([1.0]))


def test_distinct_carriers(batch):
    """Use each box's water lane and air even when particle radii agree."""
    state, process, mass = batch
    state.gas.concentration[1, 1] = 0
    state.environment.temperature[1] = 295.0
    state.environment.pressure[1] = 1.125 * process.rd * 295.0
    state.environment.saturation_ratio[1, 1] = 0
    first, second, _ = forced._initial_rates(
        state, process=process, dry_mass=mass
    )
    assert first is not None and second is not None
    np.testing.assert_array_equal(first.wet_radius, second.wet_radius)
    assert first.water_rate[0] > 0
    assert second.water_rate[0] == 0
    assert second.water_rate[1] < 0
    expected = (
        2.11e-5
        * (295.0 / 273.15) ** 1.94
        * (101325 / state.environment.pressure[1])
    )
    assert second.growth.diffusion == pytest.approx(expected, rel=2e-15, abs=0)
    state.environment.saturation_ratio[1, 1] = np.finfo(float).eps / 4
    with pytest.raises(ValueError, match="humidity"):
        forced._initial_rates(state, process=process, dry_mass=mass)
