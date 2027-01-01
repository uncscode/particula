"""Resolve transfers much smaller than either initial phase inventory."""

from copy import deepcopy

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver
from particula.dynamics.chemistry.resolved import ResolvedChemistry
from particula.dynamics.chemistry.tests.resolved_test import (
    _check_metadata,
    _same_state,
    experiment,
    owner_for,
)
from scipy.constants import R

RADIUS = 1e-6
NUMBER = 1e4
GAMMA = 2e-10
DURATION = 500 / 32  # 512 steps at the fine step size in #2808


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
