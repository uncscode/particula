"""Weighted condensation after collisions against unit-expanded members.

Each slot holds identical members. Collisions change their multiplicities
and masses before condensation runs on its own. An independent sum over
individual members supplies the expected exchange. This checks one
synchronous CPU exchange per call, with no collision rates or GPU substeps.
"""

from math import exp, fsum, pi, sqrt

import numpy as np
import pytest
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet as sd,
)
from particula.dynamics.condensation import condensation_strategies as native
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.gas.gas_data import GasData
from particula.gas.vapor_pressure_strategies import (
    ConstantVaporPressureStrategy,
)
from particula.particles.activity_strategies import ActivityIdealMolar
from particula.particles.particle_data import ParticleData
from particula.particles.surface_strategies import SurfaceStrategyVolume

R = 8.31446261815324
TEMPERATURE = 293.0
PRESSURE = 101325.0
VISCOSITY = 1.8126042751588682e-5
DIFFUSIVITY = 7e-6
TENSION = 0.035
SATURATION_PA = 0.01
# Two nonvolatile cores, then the condensate C.
DENSITY = np.array([1400.0, 1800.0, 1200.0])
MOLAR = np.array([0.100, 0.200, 0.150])
GAS_MOLAR = {"inert": 0.028, "C": MOLAR[2]}
CORE = DENSITY[:2] * 4 * pi / 3 * 1e-24

# The physical chamber has 4e-16 m³. Larger boxes hold the same members and
# the same vapor mass. Diluting saturation and stretching time by the volume
# ratio leaves every member's mass change unchanged.
CHAMBER = 4e-16
VOLUMES = (CHAMBER, 0.25, 4.0)
# One step uses about a quarter of the vapor. LONG asks for several times it.
STEP = 0.24 / 8192
LONG = 32 * STEP
VAPOR = 4e-7
COUNTS = (0, 5, 2, 6, 6, 0, 1, 1, 3)
# Unequal collection, an equal split and exhaustion of slot 6.
PAIRS = np.array([[1, 2], [3, 4], [6, 7]])
MERGED = (0, 3, 2, 3, 3, 0, 0, 1, 3)


def _box(volume):
    """Alternate the two cores, with different films and two empty slots."""
    counts = np.array(COUNTS, dtype=float)
    masses = np.zeros((len(counts), 3))
    for i in np.flatnonzero(counts):
        masses[i, i % 2] = CORE[i % 2]
        masses[i, 2] = i * 4e-22
    return ParticleData(
        masses=masses[None],
        population=counts[None],
        charge=np.zeros((1, len(counts))),
        density=DENSITY.copy(),
        volume=np.array([volume]),
        distribution_type="particle_resolved",
    )


def _merged(volume):
    box = _box(volume)
    before = sd._inventory(box)
    loss, splits = sd._collect(box, PAIRS)
    assert (loss, splits) == (9, 2)
    assert tuple(box.population[0]) == MERGED
    sd._check_conservation(before, sd._inventory(box), loss)
    return box


def _expand(box):
    """Give every represented member its own unit-count slot."""
    counts = box.population[0].astype(int)
    masses = np.repeat(box.masses[0], counts, axis=0)
    return ParticleData(
        masses=masses[None],
        population=np.ones((1, len(masses))),
        charge=np.zeros((1, len(masses))),
        density=box.density.copy(),
        volume=box.volume.copy(),
        distribution_type="particle_resolved",
    )


def _gas(vapor, order=("inert", "C")):
    """Give the inert gas a concentration unrelated to the vapor."""
    values = {"inert": 1e-6, "C": vapor}
    return GasData(
        name=list(order),
        molar_mass=np.array([GAS_MOLAR[name] for name in order]),
        concentration=np.array([[values[name] for name in order]]),
        partitioning=np.array([name == "C" for name in order]),
    )


def _strategy(gas, volume, *, lane=2, density=DENSITY, molar=MOLAR):
    pressures = [
        ConstantVaporPressureStrategy(SATURATION_PA * CHAMBER / volume)
        for _ in gas.name
    ]
    return native.CondensationIsothermal(
        molar_mass=gas.molar_mass.copy(),
        diffusion_coefficient=DIFFUSIVITY,
        accommodation_coefficient=1.0,
        activity_strategy=ActivityIdealMolar(molar_mass=molar),
        surface_strategy=SurfaceStrategyVolume(TENSION, density[lane]),
        vapor_pressure_strategy=pressures,
        species_map=CondensationSpeciesMap(
            tuple(gas.name), ((gas.name.index("C"), lane),)
        ),
    )


def _step(strategy, box, gas, duration):
    strategy.step(box, gas, TEMPERATURE, PRESSURE, duration, VISCOSITY)


def _flux(mass, vapor, saturation):
    """Write the Fuchs-Sutugin exchange for one member in kg/s."""
    radius = (3 * fsum(mass / DENSITY) / (4 * pi)) ** (1 / 3)
    moles = mass / MOLAR
    kelvin = 2 * TENSION * MOLAR[2] / (DENSITY[2] * R * TEMPERATURE * radius)
    surface = saturation * moles[2] / fsum(moles) * exp(kelvin)
    path = VISCOSITY / PRESSURE * sqrt(pi * R * TEMPERATURE / (2 * MOLAR[2]))
    kn = path / radius
    transition = 0.75 * (1 + kn) / (kn * kn + 1.283 * kn + 0.75)
    return 4 * pi * radius * DIFFUSIVITY * transition * (vapor - surface)


def _exchange(members, vapor, volume, duration):
    """Step individual members together, then return films and transfers.

    Release leaves each member before uptake shares the remaining vapor.
    """
    saturation = SATURATION_PA * CHAMBER / volume * MOLAR[2] / (R * TEMPERATURE)
    change = [
        max(duration * _flux(row, vapor, saturation), -row[2])
        for row in members
    ]
    release = -fsum(x for x in change if x < 0)
    demand = fsum(x for x in change if x > 0)
    available = vapor * volume + release
    share = min(1.0, available / demand) if demand else 1.0
    change = np.array([x * share if x > 0 else x for x in change])
    vapor = max(0.0, available - share * demand) / volume
    return members[:, 2] + change, vapor, share * demand, release, share


def _check(box, gas, before, vapor, duration, *, lane=2):
    """Compare weighted slots with members and close V dc = -sum(w dm)."""
    volume = float(box.volume[0])
    counts = before.population[0].astype(int)
    owner = np.repeat(np.arange(len(counts)), counts)
    # Condensation cannot change who represents whom, or any core.
    np.testing.assert_array_equal(box.population, before.population)
    cores = [i for i in range(3) if i != lane]
    np.testing.assert_array_equal(
        box.masses[..., cores], before.masses[..., cores]
    )
    assert not box.masses[0, counts == 0].any()
    films, left, uptake, release, share = _exchange(
        before.masses[0][owner][:, [*cores, lane]], vapor, volume, duration
    )
    np.testing.assert_allclose(
        box.masses[0, owner, lane], films, rtol=2e-12, atol=1e-36
    )
    index = gas.name.index("C")
    final = gas.concentration[0, index]
    transfer = fsum(
        w * (after - old)
        for w, after, old in zip(
            counts,
            box.masses[0, :, lane],
            before.masses[0, :, lane],
            strict=True,
        )
    )
    inventory = vapor * volume + fsum(counts * before.masses[0, :, lane])
    # Exhausted vapor leaves only roundoff from the larger film inventory.
    np.testing.assert_allclose(
        final, left, rtol=2e-11, atol=4e-16 * inventory / volume
    )
    assert abs(volume * (final - vapor) + transfer) <= 4e-16 * inventory
    assert abs(transfer - (uptake - release)) <= 2e-12 * (uptake + release)
    assert gas.concentration[0, 1 - index] == 1e-6
    return uptake, release, share


def _case(volume, vapor=VAPOR, step=STEP):
    """Dilute one chamber problem into the requested air volume."""
    ratio = volume / CHAMBER
    return vapor / ratio, step * ratio


CASES = {
    # Name: vapor (kg/m³) and duration (s) in the 4e-16 m³ chamber.
    "uptake": (4e-7, STEP),
    "release": (0.0, STEP),
    "mixed": (2e-7, STEP),
    "starved": (4e-7, LONG),
    "mixed_starved": (2e-7, LONG),
    "dried": (0.0, 1.0),
}


@pytest.mark.parametrize("volume", VOLUMES)
@pytest.mark.parametrize("case", CASES)
def test_weighted_slots_match_members(case, volume):
    """Exercise each limiter after all three kinds of collision."""
    vapor, duration = _case(volume, *CASES[case])
    box, before, gas = _merged(volume), _merged(volume), _gas(vapor)
    _step(_strategy(gas, volume), box, gas, duration)
    uptake, release, share = _check(box, gas, before, vapor, duration)
    assert (uptake > 0) == (case not in ("release", "dried"))
    assert (release > 0) == (
        case in ("release", "mixed", "mixed_starved", "dried")
    )
    assert (share < 1) == (case in ("starved", "mixed_starved"))

    # The library must also give this result for explicit unit members.
    single, single_gas = _expand(before), _gas(vapor)
    _step(_strategy(single_gas, volume), single, single_gas, duration)
    owner = np.repeat(np.arange(len(MERGED)), MERGED)
    np.testing.assert_allclose(
        single.masses[0], box.masses[0, owner], rtol=4e-15, atol=0
    )
    np.testing.assert_allclose(
        single_gas.concentration,
        gas.concentration,
        rtol=4e-15,
        atol=1e-35 / volume,
    )
    if case == "dried":
        # A dry core still represents members and keeps its slot.
        assert not box.masses[0, :, 2].any()
        assert (box.masses[0, box.population[0] > 0].sum(axis=1) > 0).all()


@pytest.mark.parametrize("case", ["uptake", "mixed", "starved"])
def test_same_members_in_two_volumes(case):
    """Recover the same films and vapor mass in 0.25 and 4 m³ of air."""
    results = []
    for volume in (0.25, 4.0):
        vapor, duration = _case(volume, *CASES[case])
        box, gas = _merged(volume), _gas(vapor)
        _step(_strategy(gas, volume), box, gas, duration)
        results.append((box.masses[0], gas.concentration[0, 1] * volume))
    np.testing.assert_allclose(results[0][0], results[1][0], rtol=4e-15, atol=0)
    assert results[0][1] == pytest.approx(results[1][1], rel=4e-15, abs=1e-35)


@pytest.mark.parametrize("volume", [CHAMBER, 0.25])
def test_consecutive_calls_use_remaining_vapor(volume):
    """Refresh the shared vapor and wet radius before each further call."""
    vapor, duration = _case(volume)
    box, gas = _merged(volume), _gas(vapor)
    strategy = _strategy(gas, volume)
    totals = []
    for _ in range(4):
        before, start = box.copy(), gas.concentration[0, 1]
        _step(strategy, box, gas, duration)
        totals.append(_check(box, gas, before, start, duration)[0])
    # Films approach saturation, so each call takes up less.
    assert all(b < a for a, b in zip(totals, totals[1:], strict=False))


@pytest.mark.parametrize("order", [("inert", "C"), ("C", "inert")])
@pytest.mark.parametrize("columns", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_permuted_lanes(order, columns):
    """Follow names through reordered gas and particle materials."""
    volume = 0.25
    vapor, duration = _case(volume)
    box, gas = _merged(volume), _gas(vapor, order)
    columns = list(columns)
    box.masses[:] = box.masses[..., columns]
    box.density[:] = box.density[columns]
    before, lane = box.copy(), columns.index(2)
    strategy = _strategy(
        gas, volume, lane=lane, density=box.density, molar=MOLAR[columns]
    )
    _step(strategy, box, gas, duration)
    # Core order in the oracle follows the original A, B materials.
    undo = np.argsort(columns)
    for state in (box, before):
        state.masses[:] = state.masses[..., undo]
        state.density[:] = state.density[undo]
    _check(box, gas, before, vapor, duration)


def test_no_exchange_leaves_state_and_streams():
    """Keep every byte without exchange, and never touch collision draws."""
    box = _merged(0.25)
    vapor, duration = _case(0.25)
    gas = _gas(vapor)
    strategy = _strategy(gas, 0.25)
    rng = np.random.default_rng(47354547)
    stream, legacy = rng.bit_generator.state, np.random.get_state()
    before = box.copy()
    _step(strategy, box, gas, 0.0)
    strategy.species_map = CondensationSpeciesMap(tuple(gas.name), ())
    _step(strategy, box, gas, duration)
    for field in ("masses", "population", "charge", "volume"):
        assert getattr(box, field).tobytes() == getattr(before, field).tobytes()
    assert gas.concentration.tobytes() == _gas(vapor).concentration.tobytes()
    _step(_strategy(gas, 0.25), box, gas, duration)
    assert rng.bit_generator.state == stream
    after = np.random.get_state()
    np.testing.assert_array_equal(after[1], legacy[1])
    assert after[2:] == legacy[2:]


@pytest.mark.parametrize("case", ["uptake", "mixed", "starved"])
@pytest.mark.parametrize(
    "fault", ["before_merge", "unit", "volume_twice", "no_volume", "lane"]
)
def test_wrong_exchange_is_detected(monkeypatch, case, fault):
    """Fail on stale weights, a second volume division or a swapped lane."""
    volume = 0.25
    vapor, duration = _case(volume, *CASES[case])
    box, before, gas = _merged(volume), _merged(volume), _gas(vapor)
    strategy = _strategy(gas, volume)
    if fault == "lane":
        gas.partitioning[:] = True
        strategy.species_map = CondensationSpeciesMap(
            tuple(gas.name), ((0, 2),)
        )
    else:
        counts = np.array(MERGED, dtype=float)
        wrong = {
            "before_merge": np.array(COUNTS) / volume,
            "unit": (counts > 0) / volume,
            "volume_twice": counts / volume**2,
            "no_volume": counts,
        }[fault]
        monkeypatch.setattr(
            native, "condensation_population_weights", lambda _: wrong
        )
    _step(strategy, box, gas, duration)
    with pytest.raises(AssertionError):
        _check(box, gas, before, vapor, duration)
