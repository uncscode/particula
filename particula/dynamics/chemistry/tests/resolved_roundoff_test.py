"""Resolve transfers much smaller than either initial phase inventory."""

from copy import deepcopy
from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from particula import Aerosol
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver
from particula.dynamics.chemistry.resolved import (
    ResolvedChemistry,
    _BoxKinetics,
)
from particula.dynamics.chemistry.tests.resolved_test import (
    _check_metadata,
    _same_state,
    experiment,
    owner_for,
)
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from scipy.constants import R

RADIUS = 1e-6
NUMBER = 1e4
GAMMA = 2e-10
DURATION = 500 / 32  # 512 steps at the fine step size in #2808


def _conversion_case(order, initial, flux):
    """Map A to the last gas lane, with an inert gas and particle core."""
    state = Aerosol(
        particles=ParticleData(
            masses=np.array([[[1000 * (4 * np.pi / 3) * RADIUS**3, 0.0]]]),
            population=np.array([[4 * NUMBER]]),
            charge=np.zeros((1, 1)),
            density=np.full(2, 1000.0),
            volume=np.array([4.0]),
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            ["C", "inert", "vapor"],
            np.array([0.04, 0.02, 0.04]),
            np.array([[initial, 1e-7, initial]]),
            np.zeros(3, bool),
        ),
        environment=EnvironmentData(
            np.array([298.0]), np.array([101325.0]), np.zeros((1, 3))
        ),
    )

    def convert(source, target):
        return {
            "id": source + target,
            "reactants": {f"gas:{source}": 1},
            "products": {f"gas:{target}": 1},
            "orders": {f"gas:{source}": 0},
            "rate": {"type": "constant", "k": flux, "units": "mol/m^3/s"},
        }

    uptake = {
        "id": "uptake",
        "reactants": {"gas:A": 1},
        "products": {"particle:B": 1},
        "rate": {"type": "reactive_uptake", "gamma": GAMMA},
    }
    rows = [convert("C", "A"), uptake, convert("A", "C")]
    mechanism = ReactionMechanism(
        {
            "version": 2,
            "basis": "mol/m^3-phase",
            "species": {
                name: {"molar_mass_kg_per_mol": 0.04, "elements": {"X": 1}}
                for name in ("gas:A", "gas:C", "particle:B")
            },
            "reactions": [rows[i] for i in order],
        }
    )
    return state, mechanism.bind_resolved(
        state, {"particle:B": 1}, gas_overrides={"gas:A": "vapor"}
    )


@pytest.mark.parametrize("order", [(1,), *permutations(range(3))])
@pytest.mark.parametrize(
    "scale,k", [(1.0, 4096.0), (2**-28, 4096.0), (1.0, 0.0)]
)
def test_conversion_and_uptake_order(order, scale, k):
    """Opposite conversions cancel before integration and in both budgets."""
    initial, flux = 0.006 * scale, k * scale
    state, bound = _conversion_case(order, initial, flux)
    speed = np.sqrt(8 * R * 298 / (np.pi * 0.04))
    extent = np.pi * RADIUS**2 * speed * GAMMA * (initial / 0.04)
    terms = (flux, -NUMBER * extent, -flux)
    gas_rate = float(sum(Fraction(terms[i]) for i in order))
    product_rate = extent / (4 * np.pi * RADIUS**3 / 3)
    kinetics = _BoxKinetics(bound, state)
    rate = kinetics.rate(0, kinetics.initial)
    np.testing.assert_allclose(
        rate, [0, 0, gas_rate, 0, product_rate], rtol=1e-13, atol=0
    )

    duration = 125.0
    solver = ChemistrySolver(
        first_step=duration,
        max_step=duration,
        rtol=1e-13,
        atol=1e-21,
    )
    ResolvedChemistry(bound, solver).execute(state, duration)
    assert_array_equal(state.gas.concentration[0, :2], [initial, 1e-7])
    debit = initial - state.gas.concentration[0, 2]
    gain = NUMBER * state.particles.masses[0, 0, 1]
    # Constant initial gas bounds radial growth from above. Gas depletion
    # is below 4e-13 of the initial inventory over this interval.
    growth = GAMMA * speed * duration * initial / (4 * 1000 * RADIUS)
    expected = NUMBER * extent * 0.04 * duration * (1 + growth + growth**2 / 3)
    np.testing.assert_allclose(gain, expected, rtol=1e-12, atol=0)
    assert abs(debit - gain) <= 2 * np.spacing(initial)


def test_mixed_gas_intermediate_overflow():
    """Preserve uptake even when it precedes cancellation of an overflow."""
    initial = 0.006
    # Each smaller flux is a quarter of the spacing at the float64 limit.
    # Together three cross the overflow threshold before cancellation.
    limit, small = float(np.finfo(float).max), 2.0**969
    paired = [limit, -limit, small, -small, small, -small, small, -small]
    delayed = [limit, small, small, small, -small, -small, -small, -limit]
    solver = ChemistrySolver(
        first_step=125.0, max_step=125.0, max_trials=64, rtol=1e-13, atol=1e-21
    )
    reference, uptake = _conversion_case((1,), initial, 0.0)
    kinetics = _BoxKinetics(uptake, reference)
    expected = kinetics.rate(0, kinetics.initial)
    ResolvedChemistry(uptake, solver).execute(reference, 125.0)
    assert reference.gas.concentration[0, 2] < initial

    # With uptake after the positive terms, a sequential retry would
    # lose the entire debit before the opposing conversions cancel.
    for rates, position in ((paired, 8), (delayed, 8), (delayed, 4)):
        state, bound = _conversion_case((0, 1, 2), initial, 1.0)
        record = bound.mechanism.to_dict()
        forward, deposit, reverse = record["reactions"]
        rows = []
        for i, rate in enumerate(rates):
            row = deepcopy(forward if rate > 0 else reverse)
            row["id"] = f"conversion{i}"
            row["rate"]["k"] = abs(rate)
            rows.append(row)
        rows.insert(position, deposit)
        record["reactions"] = rows
        bound = ReactionMechanism(record).bind_resolved(
            state, {"particle:B": 1}, gas_overrides={"gas:A": "vapor"}
        )
        kinetics = _BoxKinetics(bound, state)
        assert_array_equal(kinetics.rate(0, kinetics.initial), expected)
        ResolvedChemistry(bound, solver).execute(state, 125.0)
        _same_state(state, reference)


def test_mixed_gas_overflow_rejects_trial():
    """Two finite sources overflow their sum without publishing either phase."""
    state, bound = _conversion_case((0, 1), 0.006, 1e308)
    record = bound.mechanism.to_dict()
    record["reactions"].append({**record["reactions"][0], "id": "second"})
    bound = ReactionMechanism(record).bind_resolved(
        state, {"particle:B": 1}, gas_overrides={"gas:A": "vapor"}
    )
    before = deepcopy(state)
    process = ResolvedChemistry(bound, ChemistrySolver(max_trials=2))
    with pytest.raises(RuntimeError, match="maximum trial count"):
        process.execute(state, 1.0)
    _same_state(state, before)


def _case(slots, mode, *, gamma=GAMMA, aging=False):
    state, original, columns = experiment("uptake", equal=True)
    record = original.bound.mechanism.to_dict()
    for reaction in record["reactions"]:
        fraction = 0.75 if reaction["id"] == "P" else 0.25
        reaction["rate"]["gamma"] = fraction * gamma
    if aging:
        record["reactions"].append(
            {
                "id": "age",
                "reactants": {"particle:P": 1},
                "products": {"particle:Q": 1},
                "rate": {"type": "constant", "k": 1 / DURATION, "units": "1/s"},
            }
        )
    state.environment.temperature[:] = 298
    state.gas.concentration[:, 1] = [0.006, 1.4e-11]
    p = state.particles
    p.volume[:] = [0.25, 4]
    p.population = np.zeros((2, slots))
    p.population[:, 0] = NUMBER * p.volume
    p.charge = np.zeros_like(p.population)
    p.charge[:, 0] = [-1, 2]
    p.masses = np.zeros((2, slots, 4))
    mass = 1000 * (4 * np.pi / 3) * RADIUS**3
    p.masses[0, 0, 0] = mass
    # Same radius with pre-existing products. Here even the individual
    # particle gains are smaller than half a spacing on each fine step.
    p.masses[1, 0] = mass * np.array([0.5, 0.125, 0, 0.375])
    h = DURATION / 512
    return state, ResolvedChemistry(
        ReactionMechanism(record).bind_resolved(state, columns),
        ChemistrySolver(first_step=h, max_step=h, rtol=1e-13, atol=1e-21),
        algorithm_mode=mode,
    )


def _run(state, process, device, *, duration=DURATION, independent=False):
    if device == "numpy":
        result = deepcopy(state)
        process.execute(result, duration)
        return result
    owner, _ = owner_for(
        state, process, device, duration, independent_bulk=independent
    )
    with owner as sim:
        sim.step()
        return sim.snapshot()


CASES = [
    ("numpy", "optimized", 2),
    ("cpu", "reference", 2),
    ("cpu", "optimized", 1),
    ("cpu", "optimized", 2),
    ("cuda:0", "reference", 2),
    ("cuda:0", "optimized", 1),
    ("cuda:0", "optimized", 2),
    ("cuda:0", "optimized", 1024),
]


@pytest.mark.parametrize("device,mode,slots", CASES)
def test_small_phase_transfers(device, mode, slots):
    """Bound gas and both products independently, including growing area."""
    state, process = _case(slots, mode)
    result = _run(state, process, device)
    _check_metadata(result, state)
    gas = state.gas.concentration[:, 1]
    before = state.particles.masses
    after = result.particles.masses
    assert_array_equal(
        result.gas.concentration[:, 0], state.gas.concentration[:, 0]
    )
    assert_array_equal(after[:, :, ::2], before[:, :, ::2])
    assert_array_equal(after[:, 1:], 0)

    # r' = gamma * speed * gas / (4 rho). Integrate the squared radius
    # between constant r0 and linear growth at the initial gas abundance.
    exposure = GAMMA * np.sqrt(8 * R * 298 / (np.pi * 0.04)) * DURATION
    x = exposure * gas / (4 * 1000 * RADIUS)
    z = NUMBER * np.pi * RADIUS**2 * exposure
    low = -gas * np.expm1(-z)
    high = -gas * np.expm1(-z * (1 + x + x**2 / 3))
    debit = gas - result.gas.concentration[:, 1]
    # Allow the round trip through molar units and final float64 storage.
    gas_error = 2 * np.spacing(gas)
    assert np.all((low - gas_error <= debit) & (debit <= high + gas_error))
    gain = np.zeros_like(gas)
    error = gas_error.copy()
    for lane, share in ((1, 0.25), (3, 0.75)):
        product = NUMBER * (after[:, 0, lane] - before[:, 0, lane])
        tol = 3 * NUMBER * np.spacing(after[:, 0, lane]) + high * 1e-13
        assert np.all(share * low - tol <= product)
        assert np.all(product <= share * high + tol)
        gain += product
        error += tol
    volume = state.particles.volume
    assert np.all(np.abs(gain - debit) * volume <= error * volume)

    state.gas.concentration[:, 1] = 0
    _same_state(_run(state, process, device), state)


@pytest.mark.parametrize("device,mode,slots", CASES)
def test_rejected_trial_roundoff(device, mode, slots):
    """A discarded lifetime trial must contribute no gas roundoff."""
    state, original = _case(slots, mode, gamma=GAMMA / 512, aging=True)
    state.particles.masses[0] = state.particles.masses[1]
    state.gas.concentration[:, 1] = 0.006

    def solve(first):
        return ResolvedChemistry(
            original.bound,
            ChemistrySolver(first_step=first, max_step=DURATION, rtol=0.003),
            algorithm_mode=mode,
        )

    # One lifetime of aging trips the midpoint guard. Its scaled
    # error is 1/(96 rtol), so the controller retries at half the step.
    # The whole interval consumes 0.412 gas spacings in molar units.
    # Including the discarded trial would move the gas by one ulp.
    process = solve(DURATION)
    result = _run(state, process, device)
    assert_array_equal(result.gas.concentration, state.gas.concentration)
    assert np.all(
        result.particles.masses[:, 0, 3] < state.particles.masses[:, 0, 3]
    )
    _same_state(result, _run(state, solve(0.5 * DURATION), device))
    if device != "numpy":
        # A reused workspace starts each interval like a fresh preparation.
        owner, _ = owner_for(state, process, device, DURATION)
        with owner as sim:
            sim.step()
            sim.step()
            _same_state(sim.snapshot(), _run(result, process, device))


def _bulk_case(slots, *, fast=False):
    """Convert A to B in remapped lanes, with optional fast C to D."""
    state, _, _ = experiment("bulk", equal=True)
    p = state.particles
    p.population = np.zeros((2, slots))
    p.population[:, 0] = NUMBER * p.volume
    p.charge = np.zeros_like(p.population)
    p.charge[:, 0] = [-1, 2]
    p.masses = np.zeros((2, slots, 4))
    p.masses[:, 0, 3] = 4e-15
    p.masses[1, 0, 0] = 1e-15  # inert material also contributes volume
    k, mw = 2e-15, 0.1
    lanes = {"particle:A": 3, "particle:B": 1}
    if fast:
        # Exact powers of two make the A inventory 4096 mol/m³.
        p.density[:] = 1024
        p.masses[:, 0, [0, 3]] = 2.0**-48
        k, mw = 0.4 * 2.0**-53, 0.125
        lanes.update({"particle:C": 0, "particle:D": 2})

    def conversion(source, target, rate):
        return {
            "id": source + target,
            "reactants": {f"particle:{source}": 1},
            "products": {f"particle:{target}": 1},
            "rate": {"type": "constant", "k": rate, "units": "1/s"},
        }

    reactions = [conversion("A", "B", k)]
    if fast:
        reactions.append(conversion("C", "D", 1.0))
    mechanism = ReactionMechanism(
        {
            "version": 2,
            "basis": "mol/m^3-phase",
            "species": {
                name: {"molar_mass_kg_per_mol": mw, "elements": {"X": 1}}
                for name in lanes
            },
            "reactions": reactions,
        }
    )
    return state, mechanism.bind_resolved(state, lanes)


BULK_CASES = [(*case, False) for case in CASES] + [
    (device, mode, 2, True)
    for device in ("cpu", "cuda:0")
    for mode in ("reference", "optimized")
]


@pytest.mark.parametrize("device,mode,slots,independent", BULK_CASES)
@pytest.mark.parametrize("steps", [1, 128, 16384])
def test_bulk_transfer_roundoff(device, mode, slots, independent, steps):
    """Close the particle budget even for sub-spacing reactant losses."""
    state, bound = _bulk_case(slots)
    h = 500.0 / steps
    process = ResolvedChemistry(
        bound,
        ChemistrySolver(first_step=h, max_step=h, rtol=1e-10, atol=1e-16),
        algorithm_mode=mode,
    )
    result = _run(
        state, process, device, duration=500.0, independent=independent
    )
    _check_metadata(result, state)
    assert_array_equal(result.gas.concentration, state.gas.concentration)
    before = state.particles.masses
    after = result.particles.masses
    assert_array_equal(after[:, :, ::2], before[:, :, ::2])
    assert_array_equal(after[:, 1:], 0)
    # First-order extent is independent of volume. Only A and the sum
    # need an allowance for the round trip through the large inventory.
    mass = before[:, 0, 3]
    loss = mass - after[:, 0, 3]
    gain = after[:, 0, 1]
    expected = -mass * np.expm1(-2e-15 * 500)
    assert np.all(np.abs(loss - expected) <= 2 * np.spacing(mass))
    np.testing.assert_allclose(gain, expected, rtol=3e-15, atol=0)
    assert np.all(np.abs(loss - gain) <= 2 * np.spacing(mass))


@pytest.mark.parametrize("device,mode,slots,independent", BULK_CASES)
def test_bulk_rejected_trial_roundoff(device, mode, slots, independent):
    """Discard the trial debit when fast decay forces a half-step retry."""
    state, bound = _bulk_case(slots, fast=True)

    def solve(first):
        return ResolvedChemistry(
            bound,
            ChemistrySolver(first_step=first, max_step=1.0, rtol=0.005),
            algorithm_mode=mode,
        )

    # One lifetime of C trips the midpoint guard. The accepted steps
    # consume 0.4 spacings below A. A leaked trial would double that.
    process = solve(1.0)
    result = _run(state, process, device, duration=1.0, independent=independent)
    assert_array_equal(
        result.particles.masses[:, :, 3], state.particles.masses[:, :, 3]
    )
    assert np.all(result.particles.masses[:, 0, 1] > 0)
    retry = _run(
        state, solve(0.5), device, duration=1.0, independent=independent
    )
    _same_state(result, retry)
    if device != "numpy":
        owner, registry = owner_for(
            state, process, device, 1.0, independent_bulk=independent
        )
        with owner as sim:
            sim.step()
            saved = sim.checkpoint()
            (counts,) = saved.extension_state
            work = np.frombuffer(counts.data, dtype=np.int64).reshape(
                counts.shape
            )
            assert_array_equal(work[0], [2, 1])
            sim.step()
            repeated = sim.snapshot()
        with process.resume(saved, process_registry=registry) as resumed:
            resumed.step()
            _same_state(resumed.snapshot(), repeated)


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda:0"])
def test_bulk_with_separate_gas_reaction(device):
    """Each uncoupled phase follows its own update in the shared solve."""
    state, bulk = _bulk_case(2)
    state.gas.molar_mass[:] = 0.04
    bulk = bulk.mechanism.bind_resolved(
        state, {"particle:A": 3, "particle:B": 1}
    )
    record = bulk.mechanism.to_dict()
    gas_species = {
        name: {"molar_mass_kg_per_mol": 0.04, "elements": {"X": 1}}
        for name in ("gas:spare", "gas:X")
    }
    gas = {
        "id": "gas",
        "reactants": {"gas:spare": 1},
        "products": {"gas:X": 1},
        "rate": {"type": "constant", "k": 2e-15, "units": "1/s"},
    }
    record["species"].update(gas_species)
    record["reactions"].append(gas)
    both = ReactionMechanism(record).bind_resolved(
        state, {"particle:A": 3, "particle:B": 1}
    )
    gas_only = ReactionMechanism(
        {**record, "species": gas_species, "reactions": [gas]}
    ).bind_resolved(state, {})
    h = 500 / 128

    def run(bound):
        process = ResolvedChemistry(
            bound, ChemistrySolver(first_step=h, max_step=h)
        )
        return _run(state, process, device, duration=500)

    result = run(both)
    assert_array_equal(result.particles.masses, run(bulk).particles.masses)
    assert_array_equal(
        result.gas.concentration, run(gas_only).gas.concentration
    )
