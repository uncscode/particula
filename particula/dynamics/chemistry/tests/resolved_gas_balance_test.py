"""Closed gas transfers in the version-two resolved chemistry solver."""

from copy import deepcopy
from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula import Aerosol
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver
from particula.dynamics.chemistry.resolved import (
    ResolvedChemistry,
    _BoxKinetics,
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


def _case(order, fast, slots=1, *, boxes=1):
    """Map A to the last column and leave an inactive gas between D and C."""
    masses = np.zeros((boxes, slots, 2))
    masses[:, 0] = 2e-15
    population = np.zeros((boxes, slots))
    population[:, 0] = 1e4
    state = Aerosol(
        particles=ParticleData(
            masses=masses,
            population=population,
            charge=np.zeros_like(population),
            density=np.full(2, 1000.0),
            volume=np.ones(boxes),
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            ["D", "inert", "C", "precursor"],
            np.full(4, 0.04),
            np.tile([0.0, 1e-7, INITIAL, INITIAL], (boxes, 1)),
            np.zeros(4, bool),
        ),
        environment=EnvironmentData(
            np.full(boxes, 298.0),
            np.full(boxes, 101325.0),
            np.zeros((boxes, 4)),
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
    pytest.importorskip("warp")
    from particula.dynamics.chemistry.resolved_adapter import (
        ResolvedChemistryAdapter,
    )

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
    if device != "numpy":
        wp = pytest.importorskip("warp")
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


_LIMIT = float(np.finfo(float).max)
_EDGE = (_LIMIT, 2.0**969, 2.0**969, -(2.0**900))
_TINY = 2.0**-1074
_FAST = 1.5 * 2.0**1023 - 2.0**972
# An opposing pair can leave a leading subtotal of 2**1024. The
# residuals move the exact sum just below the overflow midpoint.
_PAIR = (
    -(2.0**970 + 2.0**918),
    _LIMIT - 2.0**971,
    -_FAST,
    _FAST,
    2.0**972,
)
# This lane sums to -DBL_MAX after rounding. The two signs encounter
# different subtotals because the adapter puts losses first.
_SEVEN = (
    float.fromhex("0x1.4p+1023"),
    -float.fromhex("0x1.fffffffffffffp+969"),
    -(2.0**1022),
    float.fromhex("0x1.7fffffffffffep+1022"),
    2.0**900,
    -float.fromhex("0x1.ffffffffffffep+1023"),
    -1.5 * 2.0**1023,
)


def _gas_lane_rates(device, net, fluxes):
    """Run one Warp gas lane per box without advancing RK23."""
    wp = pytest.importorskip("warp")
    from particula.dynamics.chemistry.resolved_device import (
        Network,
        Stages,
        _sum_gas_lane,
    )

    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")

    @wp.kernel
    def _read_rate(m: Network, w: Stages):
        """Read a gas derivative independently of RK23 and mass publication."""
        b = wp.tid()
        w.v[b, 0, 0] = _sum_gas_lane(m, w, b, 0)

    boxes, n = fluxes.shape
    m = Network()
    m.gas_offsets = wp.array([0, n], dtype=int, device=device)
    m.gas_rows = wp.array(np.arange(n), dtype=int, device=device)
    m.gas_net = wp.array(net, dtype=int, device=device)
    w = Stages()
    work = np.zeros((boxes, 2, n))
    work[:, 0] = fluxes
    w.gas_work = wp.array(work, dtype=wp.float64, device=device)
    w.v = wp.empty((boxes, 1, 1), dtype=wp.float64, device=device)
    wp.launch(_read_rate, dim=boxes, inputs=[m, w], device=device)
    return w.v.numpy().ravel()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("coefficient", [1, 3])
def test_nonfinite_gas_midpoint(device, coefficient):
    """An unconsumed NaN must not turn an overflow into a finite rate."""
    # The finite terms reach the negative overflow midpoint exactly.
    # The partials cancel before the third loss is read in the fallback.
    net = np.array([-coefficient, -1, -1, -1, 1, 1])
    fluxes = np.tile(
        [2.0**972 / coefficient, _LIMIT - 2.0**971, 0, _FAST, _FAST, 2.0**970],
        (3, 1),
    )
    fluxes[:2, 2] = [np.nan, np.inf]
    # A slightly larger opposing term makes the third box finite.
    fluxes[2, -1] = np.nextafter(2.0**970, np.inf)
    rates = _gas_lane_rates(device, net, fluxes)
    assert not np.isfinite(rates[:2]).any()
    assert rates[2] == -_LIMIT
    # Mirror the lane, keeping losses before gains.
    mirrored = _gas_lane_rates(device, -net[::-1], fluxes[:, ::-1])
    assert not np.isfinite(mirrored[:2]).any()
    assert mirrored[2] == _LIMIT


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize(
    "terms",
    [
        _EDGE,
        _PAIR,
        _SEVEN,
        _EDGE[:-1] + (-_TINY,),
        _EDGE[:-1],
        _EDGE[:-1] + (_TINY,),
        (-(2.0**970), *_PAIR[1:], -_TINY),
        (-(2.0**970), *_PAIR[1:]),
        (-(2.0**970), *_PAIR[1:], _TINY),
        (_LIMIT, 2.0**969, 2.0**969, -(2.0**950)),
        (_LIMIT, 2.0**970, -(2.0**916)),
        (_LIMIT, 2.0**970),
        (_LIMIT, 2.0**970, 2.0**900),
        (1.0, 2.0**-53, 2.0**-1074),
        (1.0, 2.0**-53),
    ],
)
def test_gas_midpoint(device, terms):
    """The least partial can decide a half-spacing tie, including overflow."""
    orders = sorted(set(permutations(terms)))
    for sign in (1, -1):
        # The adapter groups losses before gains, preserving order within
        # each group for unit stoichiometry. Use one box per permutation.
        rows = (
            np.array(
                [sorted(order, key=lambda x: sign * x > 0) for order in orders]
            )
            * sign
        )
        out = _gas_lane_rates(device, np.sign(rows[0]), np.abs(rows))
        exact = sign * sum(map(Fraction, terms))
        try:
            expected = float(exact)
        except OverflowError:
            assert_array_equal(out, np.inf if exact > 0 else -np.inf)
        else:
            assert_array_equal(out, expected)


@pytest.mark.parametrize(
    "device,slots",
    [("cpu", 1), ("cpu", 2), ("cuda:0", 1), ("cuda:0", 2), ("cuda:0", 1024)],
)
@pytest.mark.parametrize("terms", [_EDGE, _PAIR, _SEVEN])
def test_finite_gas_boundary(device, slots, terms):
    """A finite derivative at the upper limit can transfer a finite mass."""
    state, bound = _case((0, 1, 2), 0.0, slots)
    initial = 1e12
    state.gas.concentration[0, 2:] = initial
    record = bound.mechanism.to_dict()
    forward, _, reverse = record["reactions"]
    record["reactions"] = [
        {
            **(forward if k > 0 else reverse),
            "id": f"r{i}",
            "rate": {**forward["rate"], "k": abs(k)},
        }
        for i, k in enumerate(terms)
    ]
    bound = _rebind(state, record)
    kinetics = _BoxKinetics(bound, state)
    expected = float(sum(map(Fraction, terms)))
    assert_array_equal(
        kinetics.rate(0, kinetics.initial)[2:4], [-expected, expected]
    )
    h = 1e-300
    solver = ChemistrySolver(first_step=h, min_step=h, max_step=h, max_trials=1)
    result = _run(state, ResolvedChemistry(bound, solver), device, duration=h)
    delta = expected * h * 0.04
    gas = result.gas.concentration[0]
    assert_allclose(
        [initial - gas[2], gas[3] - initial],
        delta,
        rtol=0,
        atol=2 * np.spacing(initial),
    )
    assert_array_equal(gas[:2], state.gas.concentration[0, :2])
    assert_array_equal(result.particles.masses, state.particles.masses)

    batch, _ = _case((0, 1, 2), 0.0, slots, boxes=2)
    batch.gas.concentration[:, 2:] = initial
    if terms == _EDGE:
        # Without A the small opposing flux vanishes, leaving an exact tie.
        reverse = record["reactions"][-1]
        reverse["orders"] = {"gas:A": 1}
        reverse["rate"] = {
            "type": "constant",
            "k": -_EDGE[-1] * 0.04 / initial,
            "units": "1/s",
        }
    else:
        # One mol/m³ of D pushes the receiving gas past the midpoint.
        record["reactions"].append(
            {
                "id": "extra",
                "reactants": {"gas:D": 1},
                "products": {"gas:A" if expected > 0 else "gas:C": 1},
                "rate": {"type": "constant", "k": 2.0**971, "units": "1/s"},
            }
        )
    process = ResolvedChemistry(_rebind(batch, record), solver)
    healthy = _run(batch, process, device, duration=h)
    assert_array_equal(healthy.gas.concentration, np.tile(gas, (2, 1)))
    if terms == _EDGE:
        batch.gas.concentration[1, 3] = 0
    else:
        batch.gas.concentration[1, 0] = 0.04
    before = deepcopy(batch)
    owner, _ = owner_for(batch, process, device, h)
    with owner as sim:
        resident = sim._session
        with pytest.raises(ValueError, match="failure 110"):
            sim.step()
            sim.synchronize()
        assert_array_equal(
            resident.gas.concentration.numpy(), before.gas.concentration
        )
        assert_array_equal(
            resident.particles.masses.numpy(), before.particles.masses
        )
    _same_state(batch, before)
