"""Independent physical arithmetic and deterministic rollback checks."""
# ruff: noqa: S101  -- opt-in pytest assertions

import hashlib
import itertools
import json
import math
import resource
from fractions import Fraction
from time import perf_counter, process_time

import numpy as np
import pytest
import warp as wp
from matched import MASS, Clock, P, T, advance, box, brown, sd
from particula.dynamics import BrownianCoagulationStrategy
from particula.util import constants as c

BACKENDS = ("numpy", "cpu", "cuda:0")


def emit(**row):
    """Write a compact, flushed evidence row."""
    print(
        "G1",
        json.dumps(row, allow_nan=False, default=lambda x: x.item()),
        flush=True,
    )


def digest(*arrays):
    """Hash dtype, shape and bytes in field order."""
    sha = hashlib.sha256()
    for a in arrays:
        sha.update(str((a.shape, a.dtype)).encode())
        sha.update(np.ascontiguousarray(a).view(np.uint8))
    return sha.hexdigest()


def state_arrays(x):
    """List all owned physical arrays."""
    return (x.population, x.masses, x.charge, x.volume, x.density)


def same(x, y):
    """Require exact slot values and separate storage."""
    for a, b in zip(state_arrays(x), state_arrays(y), strict=True):
        np.testing.assert_array_equal(a, b)
        assert not np.shares_memory(a, b)


def scalar(r, m):
    """SI Fuchs inputs from Sutherland viscosity and kinetic theory."""
    t0 = c.REF_TEMPERATURE_STP
    mu = (
        c.REF_VISCOSITY_AIR_STP
        * (T / t0) ** 1.5
        * (t0 + c.SUTHERLAND_CONSTANT)
        / (T + c.SUTHERLAND_CONSTANT)
    )
    path = (
        mu
        / P
        * math.sqrt(math.pi * c.GAS_CONSTANT * T / (2 * c.MOLECULAR_WEIGHT_AIR))
    )
    kt = c.BOLTZMANN_CONSTANT * T
    np.testing.assert_allclose(
        [mu, path, kt],
        [1.8126042751588682e-5, 6.502269421801076e-8, 1.380649e-23 * 293],
        rtol=2e-15,
        atol=0,
    )
    kn = path / r
    d = (
        kt
        * (1 + kn * (1.257 + 0.4 * math.exp(-1.1 / kn)))
        / (6 * math.pi * mu * r)
    )
    v = math.sqrt(8 * kt / (math.pi * m))
    lmb = 8 * d / (math.pi * v)
    g = ((2 * r + lmb) ** 3 - math.hypot(2 * r, lmb) ** 3) / (
        6 * r * lmb
    ) - 2 * r
    return r, d, g, v


def fuchs(x, y):
    """Evaluate the transition expression in cubic metres per second."""
    r = x[0] + y[0]
    d = x[1] + y[1]
    return (
        4
        * math.pi
        * d
        * r
        / (
            r / (r + math.hypot(x[2], y[2]))
            + 4 * d / (r * math.hypot(x[3], y[3]))
        )
    )


class Fixed(np.random.Generator):
    """Inject a prescribed permutation and tickets into the pinned law."""

    def __init__(self, inputs):
        """Store the test draws."""
        super().__init__(np.random.PCG64(71603))
        self.inputs = inputs
        self.calls = 0

    def permutation(self, x):
        """Verify active IDs before returning a detached order."""
        self.calls += 1
        np.testing.assert_array_equal(x, np.sort(self.inputs[0]))
        return self.inputs[0].copy()

    def random(self, size):
        """Return one prescribed draw per pair."""
        self.calls += 1
        assert size == len(self.inputs[1])
        return self.inputs[1].copy()


def pinned(x, h, rng):
    """Use the merged proposal without publishing the result."""
    return brown._propose_brownian(
        x,
        temperature=T,
        pressure=P,
        h=h,
        rng=rng,
        certificate="grouped",
        ceiling=0.25,
        allow_passive_charge=True,
    )


def check_rates(x, h, out):
    """Check dense and scalar Fuchs rates and inclusion factors."""
    active = np.flatnonzero(x.population)
    n = len(active)
    tiny = box(
        x.population[0, active],
        x.volume[0],
        x.masses[0, active],
        x.charge[0, active],
    )
    tiny.density = x.density.copy()
    dense = BrownianCoagulationStrategy("particle_resolved").kernel(tiny, T, P)
    props = [
        scalar(r, m)
        for r, m in zip(tiny.radii[0], tiny.total_mass[0], strict=True)
    ]
    i, j = np.searchsorted(active, out.pairs).T
    k = np.array([fuchs(props[a], props[b]) for a, b in zip(i, j, strict=True)])
    np.testing.assert_allclose(out.data[:, 0], dense[i, j], rtol=2e-14, atol=0)
    np.testing.assert_allclose(out.data[:, 0], k, rtol=2e-14, atol=0)
    expected = (
        k
        * (n if n % 2 else n - 1)
        * np.max(x.population[0, out.pairs], axis=1)
        * h
        / x.volume[0]
    )
    np.testing.assert_allclose(out.data[:, 1], expected, rtol=2e-14, atol=0)
    return float(np.max(abs(out.data[:, 0] / k - 1)))


def verify(x, h, inputs, device):
    """Check a fixed matching against the original proposal."""
    key = digest(*state_arrays(x), *inputs)
    ref = pinned(x, h, Fixed(inputs))
    clock = Clock()
    out = advance(x, h, Fixed(inputs), device, clock, inputs)
    same(out.state, ref.particle)
    assert digest(*state_arrays(x), *inputs) == key
    assert out.data[:, 2].sum() == ref.diagnostics.represented_loss
    assert np.count_nonzero(out.data[:, 2]) == ref.diagnostics.accepted
    err = check_rates(x, h, out)
    return out, err, clock


def invalid(x, h, inputs, device, *, draw=False):
    """Require rejection with unchanged source, inputs and stream."""
    rng = Fixed(inputs)
    original = digest(*state_arrays(x), *inputs)
    checkpoint = rng.bit_generator.state
    with pytest.raises((ValueError, ArithmeticError, TypeError)) as error:
        advance(x, h, rng, device, Clock(), None if draw else inputs)
    assert (
        rng.bit_generator.state == checkpoint
        and digest(*state_arrays(x), *inputs) == original
    )
    return str(error.value), rng.calls


def controls(device):
    """Exercise the frozen fixtures and fault challenges."""
    # Hole 2, high slot first on both odd and even splits, odd idle 9.
    x = box(
        [7, 3, 0, 5, 5, 4, 4, 1, 1, 2],
        1e-12,
        charge=[1, -2, 0, 1, 2, -1, 2, 2, -2, 4],
    )
    x.masses[0, 1, 0] = MASS * 1e-14
    x.masses[0, 0, 0] *= 3
    x.masses[0, 3, 1] *= 2
    x.density[1] *= 2
    inputs = (np.array([0, 1, 4, 3, 6, 5, 8, 7, 9]), np.zeros(4))
    out, err, cold = verify(x, 0.25, inputs, device)
    emit(
        cold=device,
        seconds=cold,
        input=digest(*state_arrays(x), *inputs),
        K_relative=err,
    )
    np.testing.assert_array_equal(
        out.state.population[0], [4, 3, 0, 2, 3, 2, 2, 0, 1, 2]
    )
    np.testing.assert_array_equal(
        out.state.charge[0], [1, -1, 0, 3, 3, 1, 1, 0, 0, 4]
    )
    assert out.data[:, 2].sum() == 13 and np.count_nonzero(out.data[:, 2]) == 4
    bad = []
    for name, idx, scale in (
        ("min", 0, 3 / 7),
        ("odd", 1, 8 / 9),
        ("volume", 2, 1e12),
        ("suppressed", 3, 0),
    ):
        saved = out.data[idx, 1]
        out.data[idx, 1] *= scale
        with pytest.raises(AssertionError):
            check_rates(x, 0.25, out)
        out.data[idx, 1] = saved
        bad.append(name)
    for name in ("split", "bulk"):
        wrong = out.state.copy()
        if name == "split":
            wrong.population[0, 3:5] = 5
        else:
            wrong.masses[0, 1, 1] = 0
        with pytest.raises(AssertionError):
            same(wrong, out.state)
        bad.append(name)
    with pytest.raises(ArithmeticError):
        sd._check_conservation(sd._inventory(x), sd._inventory(out.state), 4)
    bad.append("events")
    trace = box([7, 3], 1e-12)
    trace.masses[0, :, 0] = MASS
    trace.masses[0, :, 1] = [0.0, MASS * 1e-16]
    product, _, _ = verify(trace, 0.25, (np.arange(2), np.zeros(1)), device)
    assert product.data[0, 2] == 3
    product.state.masses[0, 1, 1] = 0
    before = sd._inventory(trace)
    after = sd._inventory(product.state)
    assert before.species[0] == after.species[0]
    assert before.species[1] > 0 and after.species[1] == 0
    assert before.members - after.members == 3 and before.charge == after.charge
    np.testing.assert_allclose(after.volume, before.volume, rtol=2e-15, atol=0)
    with pytest.raises(ArithmeticError, match="species"):
        sd._check_conservation(before, after, 3)
    bad.append("trace_only")
    with pytest.raises(ArithmeticError, match="count"):
        sd._check_conservation(sd._inventory(x), sd._inventory(out.state), 17)
    bad.append("max_transfer")
    # K/V exactly one in the pinned implementation. Check adjacent doubles.
    y = box([1, 1], 1.0)
    pair = np.arange(2)
    k = brown._prepare(y, pair, T, P, "grouped").kernel(pair[:1], pair[1:])[0]
    y.volume[0] = k
    for u, loss in (
        (np.nextafter(0.125, 0), 1),
        (0.125, 0),
        (np.nextafter(0.125, 1), 0),
    ):
        edge, _, _ = verify(y, 0.125, (pair, np.array([u])), device)
        assert edge.data[0, 1] == 0.125 and edge.data[0, 2] == loss
    probs = []
    for volume in (0.25, 4.0):
        for w in (1.0, 2.0):
            other = box([w, w], volume * w)
            test, _, _ = verify(other, 1e11, (pair, np.array([0.99])), device)
            probs.append(test.data[0, 1] * volume)
    np.testing.assert_allclose(probs, probs[0], rtol=2e-14, atol=0)
    reason, calls = invalid(
        y, 0.25000001, (pair, np.zeros(1)), device, draw=True
    )
    assert "ceiling" in reason and calls == 0
    tiny = box([1, 1, 2**48, 2**48], 3 * k * 2**54)
    inj = (np.arange(4), np.zeros(2))
    with pytest.raises(ValueError, match="ticket"):
        pinned(tiny, 1.0, Fixed(inj))
    why, calls = invalid(tiny, 1.0, inj, device, draw=True)
    assert calls == 2
    rollback = np.random.default_rng(973)
    order = np.random.default_rng(973).permutation(4)
    arranged = tiny.copy()
    arranged.population[0, order] = tiny.population[0]
    before = rollback.bit_generator.state
    with pytest.raises(ValueError):
        advance(arranged, 1.0, rollback, device, Clock())
    assert rollback.bit_generator.state == before
    z = box([1, 1], k, charge=[2**53, 1])
    charge, _ = invalid(z, 0.125, (pair, np.zeros(1)), device)
    with pytest.raises(ValueError, match="charge"):
        pinned(z, 0.125, Fixed((pair, np.zeros(1))))
    for perm, u in (
        ([0, 0], 0.0),
        ([0, 2], 0.0),
        ([0, 1], 1.0),
        ([0, 1], np.nan),
    ):
        invalid(y, 0.125, (np.array(perm), np.array([u])), device)
    invalid(x, 0.25, (np.arange(9), np.zeros(4)), device)
    invalid(y, 0.125, (pair, np.ma.array([2.0], mask=[True])), device)
    huge = y.copy()
    huge.volume[0] = 1e300
    invalid(huge, 1e300, (pair, np.zeros(1)), device)
    alias = y.copy()
    alias.charge = alias.population
    invalid(alias, 0.125, (pair, np.zeros(1)), device)
    overflow = y.copy()
    overflow.masses[0, 0] = np.finfo(float).max
    with np.errstate(all="raise"):
        invalid(overflow, 0.125, (pair, np.zeros(1)), device)
    _owned_draws(device)
    _pass_controls(device)
    schedules = _schedules(x, device)
    emit(
        controls=device,
        ownership="owned pairs and tickets, source view, mutual isolation",
        admission="scalar, underflow, generator and no-draw checks",
        schedules=schedules,
        chained=_changed_pair(device),
        detected=bad,
        guard=reason,
        sub_ticket=why,
        charge=charge,
        threshold=0.125,
        K=k,
    )


def _owned_draws(device):
    """Check both directions of mutation, including source-backed tickets."""
    source = box([1, 1], 1e-12)
    original = source.copy()
    for tickets in (source.charge[0, :1], np.zeros(1)):
        order = np.arange(2)
        inputs = order, tickets
        out, _, _ = verify(source, np.float64(0.125), inputs, device)
        assert out.data[0, 2] == 1
        assert not np.shares_memory(out.pairs, out.tickets)
        for returned in (out.pairs, out.tickets):
            assert returned.flags.owndata and returned.flags.c_contiguous
            for other in (
                *inputs,
                *state_arrays(source),
                *state_arrays(out.state),
            ):
                assert not np.shares_memory(returned, other)

        order[:] = [1, 0]
        if not np.shares_memory(tickets, source.charge):
            tickets[0] = 0.5
        np.testing.assert_array_equal(out.pairs, [[0, 1]])
        np.testing.assert_array_equal(out.tickets, [0.0])
        saved = digest(*inputs)
        out.pairs[0, 0] = 9
        out.tickets[0] = 0.75
        assert digest(*inputs) == saved
        same(source, original)

    # Both values look legal if copied separately before checking overlap.
    order = np.arange(2)
    invalid(source, 0.125, (order, order.view(float)[:1]), device)
    invalid(source, 0.125, (np.ma.array(order), np.zeros(1)), device)
    same(source, original)


def _pass_controls(device):
    """Apply the pinned control guards even when there is no work."""
    for weights in ([1, 1], [1, 0]):
        source = box(weights, 1e-12)
        original = source.copy()
        rng = Fixed(None)
        checkpoint = rng.bit_generator.state
        for h in (
            True,
            False,
            np.bool_(True),
            np.bool_(False),
            np.array(0.0),
            np.array([0.0]),
            np.array(0.125),
            np.array([0.125]),
            -1.0,
            np.nan,
            np.inf,
            Fraction(1, 2**1075),
        ):
            with pytest.raises(ValueError) as expected:
                pinned(source, h, rng)
            with pytest.raises(ValueError) as actual:
                advance(source, h, rng, device, Clock())
            assert str(actual.value) == str(expected.value)
            same(source, original)
            assert not rng.calls and rng.bit_generator.state == checkpoint
        for h in (0.0, 0.125):
            with pytest.raises(TypeError, match="NumPy generator"):
                pinned(source, h, None)
            with pytest.raises(TypeError, match="NumPy generator"):
                advance(source, h, None, device, Clock())
            same(source, original)
            if h == 0 or sum(weights) < 2:
                no = advance(source, h, rng, device, Clock())
                assert (
                    not no.data.size
                    and not no.pairs.size
                    and not no.tickets.size
                )
                same(source, no.state)
                same(source, original)
                assert not rng.calls and rng.bit_generator.state == checkpoint


def resources(n):
    """Check host and device bounds before each size."""
    gpu = wp.get_device("cuda:0")
    free = gpu.free_memory
    reserve = 512 * 2**20
    host = reserve + 1536 * n
    device = reserve + 256 * n
    emit(
        N=n,
        free=free,
        device_bound=device,
        host_bound=host,
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cpu=process_time(),
        wall=perf_counter(),
    )
    if host > 4 * 2**30 or device > min(4 * 2**30, free // 2):
        raise RuntimeError("tier exceeds budget")


def matching_checks():
    """Enumerate small matching and idle marginals, including fault controls."""
    for n in (3, 5):
        orders = list(itertools.permutations(range(n)))

        def counts(draws, n=n):
            pairs = np.zeros((n, n), int)
            idle = np.zeros(n, int)
            for order in draws:
                idle[order[-1]] += 1
                for a, b in sd._matching(np.array(order)):
                    pairs[a, b] += 1
                    pairs[b, a] += 1
            return idle, pairs[np.triu_indices(n, 1)]

        def check(draws, n=n):
            idle, pairs = counts(draws)
            np.testing.assert_array_equal(idle, len(draws) // n)
            np.testing.assert_array_equal(pairs, len(draws) // n)

        check(orders)
        with pytest.raises(AssertionError):
            check([orders[0]] * len(orders))
        with pytest.raises(AssertionError):
            check([o for o in orders if o[-1] == 0])
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(np.bincount(np.arange(8) % 3), 8 / 3)
    emit(enumerated=[3, 5], detected=["replay", "fixed_idle", "modulo"])


def _changed_pair(device):
    """Re-evaluate a monomer and a known dimer on the second pass."""
    volume = 2e-13
    source = box([7, 3], volume)
    draws = np.arange(2), np.array([0.01])
    first, _, _ = verify(source, 1.0, draws, device)
    np.testing.assert_array_equal(first.state.population[0], [4, 3])
    np.testing.assert_array_equal(first.state.masses[0, 1], [MASS, MASS])
    second, _, _ = verify(first.state, 1.0, draws, device)

    # Derive both inputs from the prescribed spheres, independently of
    # the returned box and the host transport arrays.
    monomer = scalar(10e-9, MASS)
    dimer = scalar(10e-9 * math.cbrt(2), 2 * MASS)
    k = fuchs(monomer, dimer)
    p = 4 * k / volume
    np.testing.assert_allclose(second.data[0, :2], [k, p], rtol=2e-14, atol=0)
    assert draws[1][0] < p and first.data[0, 2] == second.data[0, 2] == 3
    np.testing.assert_array_equal(second.state.population[0], [1, 3])
    np.testing.assert_array_equal(second.state.masses[0, 1], [2 * MASS, MASS])
    # The stale first-pass rates predict the same acceptance and batch.
    with pytest.raises(AssertionError):
        check_rates(first.state, 1.0, first)
    return [first.data[0].tolist(), second.data[0].tolist()]


def _schedules(x, device):
    # Check independent box streams and fresh draws without relying on
    # data-dependent collisions to change a repeated schedule.
    schedules = []
    for seed in (14, 29):
        rng = np.random.default_rng(seed)
        expected = np.random.default_rng(seed)
        for _ in range(2):
            frozen = advance(x, 0.25, rng, device, Clock())
            order = expected.permutation(np.flatnonzero(x.population))
            np.testing.assert_array_equal(
                frozen.pairs, order[:-1].reshape(-1, 2)
            )
            np.testing.assert_array_equal(frozen.tickets, expected.random(4))
            schedules.append(digest(frozen.pairs))
    assert len(set(schedules)) == 4
    return schedules
