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


def _run(state, process, device):
    if device == "numpy":
        result = deepcopy(state)
        process.execute(result, DURATION)
        return result
    owner, _ = owner_for(state, process, device, DURATION)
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
