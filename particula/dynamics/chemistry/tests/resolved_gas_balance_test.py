"""Closed gas transfers in the version-two resolved chemistry solver."""

from copy import deepcopy
from itertools import permutations

import numpy as np
import pytest
import warp as wp
from numpy.testing import assert_allclose, assert_array_equal
from particula import Aerosol
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver
from particula.dynamics.chemistry.resolved import (
    ResolvedChemistry,
    _BoxKinetics,
)
from particula.dynamics.chemistry.resolved_adapter import (
    ResolvedChemistryAdapter,
)
from particula.dynamics.chemistry.statistical import StatisticalChemistry
from particula.dynamics.chemistry.tests.resolved_roundoff_test import (
    CASES,
    _run,
)
from particula.dynamics.chemistry.tests.resolved_test import (
    _check_metadata,
    _same_state,
    owner_for,
)
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData, StatisticalParticleData

INITIAL = 0.006  # kg/m³ air
DURATION = 125.0  # s
ORDERS = list(permutations(range(3)))


def _case(order, fast, slots=1):
    """Map A to the last column and leave an inactive gas between D and C."""
    masses = np.zeros((1, slots, 2))
    masses[0, 0] = 2e-15
    population = np.zeros((1, slots))
    population[0, 0] = 1e4
    state = Aerosol(
        particles=ParticleData(
            masses=masses,
            population=population,
            charge=np.zeros_like(population),
            density=np.full(2, 1000.0),
            volume=np.ones(1),
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            ["D", "inert", "C", "precursor"],
            np.full(4, 0.04),
            np.array([[0.0, 1e-7, INITIAL, INITIAL]]),
            np.zeros(4, bool),
        ),
        environment=EnvironmentData(
            np.array([298.0]), np.array([101325.0]), np.zeros((1, 4))
        ),
    )

    def convert(source, target):
        return {
            "id": source + target,
            "reactants": {f"gas:{source}": 1},
            "products": {f"gas:{target}": 1},
            "orders": {f"gas:{source}": 0},
            "rate": {"type": "constant", "k": fast, "units": "mol/m^3/s"},
        }

    slow = {
        "id": "slow",
        "reactants": {"gas:A": 1},
        "products": {"gas:D": 1},
        "rate": {"type": "constant", "k": 1e-13, "units": "1/s"},
    }
    channels = [convert("C", "A"), slow, convert("A", "C")]
    mechanism = ReactionMechanism(
        {
            "version": 2,
            "basis": "mol/m^3-phase",
            "species": {
                name: {"molar_mass_kg_per_mol": 0.04, "elements": {"X": 1}}
                for name in ("gas:A", "gas:C", "gas:D")
            },
            "reactions": [channels[i] for i in order],
        }
    )
    return state, mechanism.bind_resolved(
        state, {}, gas_overrides={"gas:A": "precursor"}
    )


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("fast", [0.0, 4096.0])
def test_initial_gas_rate(order, fast):
    """The opposing rates cancel, leaving k[A] in mol/m³ air/s."""
    state, bound = _case(order, fast)
    kinetics = _BoxKinetics(bound, state)
    rate = kinetics.rate(0, kinetics.initial)
    assert_allclose(rate, [1.5e-14, 0, 0, -1.5e-14, 0, 0], rtol=2e-16, atol=0)


def _check_transfer(before, after):
    _check_metadata(after, before)
    assert_array_equal(after.particles.masses, before.particles.masses)
    gas = after.gas.concentration[0]
    assert_array_equal(gas[1:3], [1e-7, INITIAL])
    loss, gain = INITIAL - gas[3], gas[0]
    expected = -INITIAL * np.expm1(-1e-13 * DURATION)
    tolerance = 2 * np.spacing(INITIAL)
    assert abs(loss - expected) <= tolerance
    assert_allclose(gain, expected, rtol=3e-15, atol=0)
    assert abs(loss - gain) <= tolerance


@pytest.mark.parametrize("device,mode,slots", CASES)
@pytest.mark.parametrize("steps", [1, 8, 64])
@pytest.mark.parametrize("order", ORDERS)
def test_gas_transfer(device, mode, slots, steps, order):
    """Measure each side separately, including the zero fast-rate control."""
    h = DURATION / steps
    solver = ChemistrySolver(first_step=h, max_step=h, rtol=1e-13, atol=1e-21)
    for fast in (4096.0, 0.0):
        state, bound = _case(order, fast, slots)
        process = ResolvedChemistry(bound, solver, algorithm_mode=mode)
        result = _run(state, process, device, duration=DURATION)
        _check_transfer(state, result)


def _rebind(state, record):
    return ReactionMechanism(record).bind_resolved(
        state, {}, gas_overrides={"gas:A": "precursor"}
    )


@pytest.mark.parametrize("device,mode,slots", CASES)
def test_gas_overflow(device, mode, slots):
    """Recover a finite net rate but reject a truly overflowing derivative."""
    state, bound = _case((0, 1, 2), float(np.finfo(float).max), slots)
    record = bound.mechanism.to_dict()
    forward, slow, reverse = record["reactions"]
    # Each direction alone overflows. The weak A loss still survives.
    record["reactions"] = [
        forward,
        {**forward, "id": "second"},
        slow,
        reverse,
        {**reverse, "id": "last"},
    ]
    solver = ChemistrySolver(
        first_step=DURATION, max_step=DURATION, max_trials=2
    )
    process = ResolvedChemistry(
        _rebind(state, record), solver, algorithm_mode=mode
    )
    result = _run(state, process, device, duration=DURATION)
    _check_transfer(state, result)

    # Remove both reverse reactions. A trial retry cannot repair this.
    record["reactions"] = record["reactions"][:3]
    process = ResolvedChemistry(
        _rebind(state, record), solver, algorithm_mode=mode
    )
    before = deepcopy(state)
    if device == "numpy":
        with pytest.raises(RuntimeError, match="maximum trial count"):
            process.execute(state, DURATION)
    else:
        owner, _ = owner_for(state, process, device, DURATION)
        with owner as sim:
            with pytest.raises(ValueError, match="failure 110"):
                sim.step()
                sim.synchronize()
            with pytest.raises(RuntimeError, match="faulted"):
                sim.snapshot()
    _same_state(state, before)


@pytest.mark.parametrize("device,mode,slots", CASES)
def test_gas_retry_and_restart(device, mode, slots):
    """Only accepted trials contribute, and carry ends at publication."""
    state, bound = _case((0, 1, 2), 4096.0, slots)
    state.gas.concentration[0, 3] = 0.04  # exactly 1 mol/m³
    record = bound.mechanism.to_dict()
    # A loses 0.4 spacings in one second. One lifetime of C forces a
    # half-step retry. Leaking the rejected debit would move A by one ulp.
    record["reactions"][1]["rate"]["k"] = 0.4 * 2.0**-53
    record["species"]["gas:inert"] = record["species"]["gas:C"]
    record["reactions"].append(
        {
            "id": "decay",
            "reactants": {"gas:C": 1},
            "products": {"gas:inert": 1},
            "rate": {"type": "constant", "k": 1.0, "units": "1/s"},
        }
    )
    bound = _rebind(state, record)

    def solve(first):
        return ResolvedChemistry(
            bound,
            ChemistrySolver(first_step=first, max_step=1.0, rtol=0.005),
            algorithm_mode=mode,
        )

    process = solve(1.0)
    result = _run(state, process, device, duration=1.0)
    assert result.gas.concentration[0, 3] == 0.04
    assert result.gas.concentration[0, 0] > 0
    _same_state(result, _run(state, solve(0.5), device, duration=1.0))
    if device != "numpy":
        owner, registry = owner_for(state, process, device, 1.0)
        with owner as sim:
            sim.step()
            saved = sim.checkpoint()
            (counts,) = saved.extension_state
            assert_array_equal(
                np.frombuffer(counts.data, dtype=np.int64), [2, 1]
            )
            sim.step()
            second = sim.snapshot()
        _same_state(second, _run(result, process, device, duration=1.0))
        with process.resume(saved, process_registry=registry) as resumed:
            resumed.step()
            _same_state(second, resumed.snapshot())


def test_gas_workspace():
    """Only gas lanes need carry in a gas-only solve, even with many slots."""
    state, bound = _case((0, 1, 2), 4096.0, slots=64)
    process = ResolvedChemistry(bound, algorithm_mode="reference")
    # Six RK vectors, two gas carries, reference volumes, weights,
    # and three vectors of rate coefficients, fluxes and partials.
    required = 8 * (6 * (4 + 64 * 2) + 2 * 4 + 2 * 64 + 3 * 3)
    ResolvedChemistryAdapter(workspace_bytes=required).plan(process, state)
    with pytest.raises(ValueError, match=f"requires {required} scratch bytes"):
        ResolvedChemistryAdapter(workspace_bytes=required - 1).plan(
            process, state
        )


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_statistical_gas_transfer(device):
    """The shared gas solve also serves weighted statistical endpoints."""
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    state, bound = _case((0, 1, 2), 4096.0)
    state.particles = StatisticalParticleData.from_resolved(
        state.particles, species=("core", "other"), capacity=1
    )
    binding = bound.mechanism.bind_statistical(
        state, {}, gas_overrides={"gas:A": "precursor"}
    )
    h = DURATION / 64
    process = StatisticalChemistry(
        binding, ChemistrySolver(first_step=h, max_step=h)
    )
    if device == "numpy":
        result = deepcopy(state)
        process.execute(result, DURATION)
    else:
        with process.prepare(state, device=device, time_step=DURATION) as sim:
            sim.step()
            result = sim.snapshot()
    expected = -INITIAL * np.expm1(-1e-13 * DURATION)
    gas = result.gas.concentration[0]
    assert abs(INITIAL - gas[3] - expected) <= 2 * np.spacing(INITIAL)
    assert_allclose(gas[0], expected, rtol=3e-15, atol=0)
    assert_array_equal(gas[1:3], state.gas.concentration[0, 1:3])
    assert_array_equal(result.particles.population, state.particles.population)
