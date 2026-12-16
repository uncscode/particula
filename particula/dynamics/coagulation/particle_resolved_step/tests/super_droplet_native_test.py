"""Finite-population checks for one private, whole-box collection pass.

The synthetic kernels below are in m³/s. Shima et al. (2009), Eq. 20 and
§5.1.3, https://doi.org/10.1002/qj.441, supply the matching and batch law.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from math import comb, factorial, floor, fsum, sqrt
from mmap import mmap

import numpy as np
import pytest
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet as sd,
)
from particula.extension_fields import ExtensionFields, FieldSpec
from particula.particles.particle_data import ParticleData


def _box(counts, volume=1.0):
    """Make a sparse native box with dry, water and trace lanes [kg/member]."""
    weights = np.array([counts], dtype=np.float64)
    i = np.arange(1, weights.size + 1)
    masses = np.column_stack((i * 1e-18, i**2 * 1e-21, 1e-40 / i))
    masses[weights[0] == 0] = 0
    return ParticleData(
        masses=masses[None],
        population=weights,
        charge=np.zeros_like(weights),
        density=np.array([1800.0, 1000.0, 2200.0]),
        volume=np.array([volume], dtype=np.float64),
        distribution_type="particle_resolved",
    )


def _pass(box, rate=1.0, **options):
    """Supply a constant test kernel unless a selected-pair law is given."""
    defaults = dict(
        temperature=293.15,
        pressure=101325.0,
        h=1.0,
        kernel=lambda left, right: np.full(left.size, rate, dtype=float),
        kernel_bound=rate,
    )
    defaults.update(options)
    if "rng" not in defaults:
        defaults["rng"] = np.random.default_rng(42)
    return sd._propose(box, **defaults)


def _inventories(box):
    """Independently count members, each species, material volume and charge."""
    counts = list(map(int, box.population[0]))
    mass = box.masses[0]
    return (
        sum(counts),
        [
            fsum(w * m for w, m in zip(counts, lane, strict=True))
            for lane in mass.T
        ],
        fsum(
            w * fsum(row / box.density)
            for w, row in zip(counts, mass, strict=True)
        ),
        sum(w * int(q) for w, q in zip(counts, box.charge[0], strict=True)),
    )


def _check_transfer(before, proposal, loss):
    """Check all extensive physical quantities separately from occupancy."""
    initial, species, volume, charge = _inventories(before)
    final, new_species, new_volume, new_charge = _inventories(proposal.particle)
    assert initial - final == loss == proposal.diagnostics.represented_loss
    assert charge == new_charge
    np.testing.assert_allclose(new_species, species, rtol=2e-15, atol=0)
    np.testing.assert_allclose(new_volume, volume, rtol=2e-15, atol=0)
    assert proposal.diagnostics.deficit == 0
    assert proposal.diagnostics.charge_residual == 0


def _assert_uniform_idle(idle, slots, draws):
    """For odd n, every active slot must sit out exactly 1/n of the time."""
    assert set(idle) == set(slots)
    assert all(count * len(slots) == draws for count in idle.values())


@pytest.mark.parametrize("n", range(2, 7))
def test_matching_loss_moments_and_covariance(n):
    """Integrate all permutations and midpoint tickets, including odd idle.

    For M sampled edges among C, inclusion is M/C. Conditional on one
    inclusion, any disjoint edge has probability (M-1)/choose(n-2, 2).
    Shared endpoints exclude one another. Independent tickets let us
    integrate the joint law by multiplying hit counts within each matching.
    """
    slots = tuple(range(1, 2 * n, 2))
    weights = np.zeros(2 * n)
    weights[1::2] = np.arange(1, n + 1)
    edges = list(combinations(slots, 2))
    size = len(edges)
    index = {edge: k for k, edge in enumerate(edges)}
    grid = 512
    # Every edge has a distinct dyadic K, so all conditional probabilities
    # are exactly integer multiples of 1/grid at h = 1 s, V = 1 m³.
    rates = np.zeros((2 * n, 2 * n))
    for (i, j), k in index.items():
        rates[i, j] = rates[j, i] = (k + 1) / grid
    tickets = (np.arange(grid) + 0.5) / grid
    inclusions = Counter()
    idle = Counter()
    first = np.zeros(size, dtype=np.int64)
    second = np.zeros((size, size), dtype=np.int64)
    for order in permutations(slots):
        pairs = sd._matching(np.array(order))
        assert pairs.shape == (n // 2, 2)
        assert len(set(pairs.flat)) == 2 * (n // 2)
        idle.update(set(slots) - set(pairs.flat))
        probabilities = sd._selected_probabilities(
            pairs,
            weights,
            lambda i, j: rates[i, j],
            size / grid,
            sd._factor(n),
            1.0,
            1.0,
        )
        hits = sd._accepted(probabilities[:, None], tickets).sum(axis=1)
        losses = np.zeros(size, dtype=np.int64)
        for pair, count in zip(pairs, hits, strict=True):
            edge = tuple(sorted(pair))
            inclusions[edge] += 1
            k = index[edge]
            batch = int(min(weights[pair]))
            losses[k] = count * batch
            second[k, k] += count * (grid - count) * batch**2
        first += losses
        second += np.outer(losses, losses)

    draws = factorial(n)
    inclusion = Fraction(n // 2, comb(n, 2))
    if n % 2:
        _assert_uniform_idle(idle, slots, draws)
    else:
        assert not idle
    assert all(Fraction(inclusions[e], draws) == inclusion for e in edges)
    means = [
        Fraction((k + 1) * int(weights[i] * weights[j]), grid)
        for (i, j), k in index.items()
    ]
    assert [Fraction(int(x), draws * grid) for x in first] == means
    expected_second = Fraction()
    for edge, k in index.items():
        for other, j in index.items():
            if k == j:
                cross = means[k] * int(min(weights[list(edge)]))
            elif set(edge).intersection(other):
                cross = Fraction()
            else:
                conditional = Fraction(n // 2 - 1, comb(n - 2, 2))
                cross = means[k] * means[j] * conditional / inclusion
            expected_second += cross
            observed = Fraction(int(second[k, j]), draws * grid**2)
            covariance = observed - Fraction(
                int(first[k]) * int(first[j]), (draws * grid) ** 2
            )
            assert covariance == cross - means[k] * means[j]
    assert Fraction(int(first.sum()), draws * grid) == sum(means)
    assert Fraction(int(second.sum()), draws * grid**2) == expected_second


def test_modulo_negative_control():
    """Eight equiprobable integers reduced modulo three bias an odd idle."""
    biased = Counter(i % 3 for i in range(8))
    assert biased == {0: 3, 1: 3, 2: 2}
    with pytest.raises(AssertionError):
        _assert_uniform_idle(biased, range(3), 8)


@pytest.mark.parametrize(
    "counts,rate,mean,second,fourth",
    [
        ([1, 0, 2, 4], 1 / 16, 14 / 16, 22 / 16, 70 / 16),
        ([1, 1], 1.0, 1.0, 1.0, 1.0),
    ],
)
def test_seeded_loss_distribution(counts, rate, mean, second, fourth):
    """Check E[L] and E[L²] within five exact standard errors.

    For the odd box the losses 1 and 2 have probabilities 6/16 and 4/16.
    The unit pair always merges, so even one miss fails the second case.
    """
    rng = np.random.default_rng(132)
    box = _box(counts)
    samples = 1024 if len(counts) > 2 else 8
    losses = np.array(
        [
            _pass(box, rate, rng=rng).diagnostics.represented_loss
            for _ in range(samples)
        ]
    )
    for values, target, variance in (
        (losses, mean, second - mean**2),
        (losses**2, second, fourth - second**2),
    ):
        if variance == 0:
            assert np.all(values == target)
        else:
            assert abs(values.mean() - target) <= 5 * sqrt(variance / samples)


def test_additive_lookup_and_ticket_stream():
    """Replay adjacent pairs in slot order with one draw even at zero rate."""
    box = _box([2, 0, 3, 1, 0, 4, 5])
    # Frozen additive test coefficients [m³/s]. Reverse radius order so
    # radius sorting would change the seeded matching.
    box.masses[0, [0, 2, 3, 5, 6]] = box.masses[0, [6, 5, 3, 2, 0]]
    coefficient = np.array([1, 0, 0, 3, 0, 0, 6]) / 512
    rng = np.random.default_rng(87)
    reference = np.random.default_rng(87)
    seen = []

    def lookup(i, j):
        seen.append(np.column_stack((i, j)))
        return coefficient[i] + coefficient[j]

    for _ in range(5):
        expected = reference.permutation([0, 2, 3, 5, 6])[:4].reshape(2, 2)
        tickets = reference.random(2)
        seen.clear()
        proposal = _pass(box, 12 / 512, kernel=lookup, rng=rng)
        np.testing.assert_array_equal(seen, [expected])
        probabilities = []
        loss = 0
        for (i, j), ticket in zip(expected, tickets, strict=True):
            a, b = sorted(box.population[0, [i, j]], reverse=True)
            p = 5 * (coefficient[i] + coefficient[j]) * a
            probabilities.append(p)
            if ticket < p:
                loss += int(b)
        assert proposal.diagnostics.max_probability == max(probabilities)
        assert proposal.diagnostics.candidates == 2
        _check_transfer(box, proposal, loss)
        assert rng.bit_generator.state == reference.bit_generator.state


@pytest.mark.parametrize("side", [0, 1], ids=["left", "right"])
def test_lookup_cannot_swap_matched_slots(side):
    """An accidental swap must abort without changing products on retry."""
    box = _box([2] * 4)
    original = box.copy()
    rng = np.random.default_rng(8)
    before = rng.bit_generator.state

    def swap(left, right):
        indices = (left, right)[side]
        indices[0], indices[1] = indices[1], indices[0]
        return np.full(2, 1 / 6)

    with pytest.raises(ValueError, match="read-only"):
        _pass(box, 1 / 6, kernel=swap, rng=rng)
    assert rng.bit_generator.state == before
    for name in ("population", "masses", "charge", "density", "volume"):
        np.testing.assert_array_equal(
            getattr(box, name), getattr(original, name)
        )

    reference = np.random.default_rng(8)
    clean = _pass(original, 1 / 6, rng=reference)
    retry = _pass(box, 1 / 6, rng=rng)
    assert retry.diagnostics.accepted == 2
    assert retry.diagnostics == clean.diagnostics
    for name in ("population", "masses", "charge"):
        np.testing.assert_array_equal(
            getattr(retry.particle, name), getattr(clean.particle, name)
        )
    assert rng.bit_generator.state == reference.bit_generator.state


def test_strict_ticket_boundary():
    """Equality rejects, including U = p = 0."""
    p = 0.07
    tickets = np.array([0.0, np.nextafter(p, 0.0), p, np.nextafter(p, 1.0)])
    np.testing.assert_array_equal(
        sd._accepted(np.array([0.0, p, p, p]), tickets),
        [False, True, False, False],
    )
    summary = _pass(_box([7, 3]), 0.01).diagnostics
    assert summary.max_probability == p
    assert summary.max_probability * 3 == pytest.approx(0.21)


def test_independent_tickets_decide_each_pair():
    """At p = 3/8 the first pair merges and the second stays untouched."""
    box = _box([1, 0, 1, 1, 1])
    reference = np.random.default_rng(1)
    np.testing.assert_array_equal(
        reference.permutation([0, 2, 3, 4]), [0, 2, 3, 4]
    )
    first, second = reference.random(2)
    assert first < 3 / 8 < second
    rng = np.random.default_rng(1)
    result = _pass(box, 1 / 8, rng=rng)
    expected_mass = box.masses.copy()
    expected_mass[0, 2] += expected_mass[0, 0]
    expected_mass[0, 0] = 0
    np.testing.assert_array_equal(result.particle.population, [[0, 0, 1, 1, 1]])
    np.testing.assert_array_equal(result.particle.masses, expected_mass)
    assert result.diagnostics.accepted == 1
    _check_transfer(box, result, 1)
    assert rng.bit_generator.state == reference.bit_generator.state


@pytest.mark.parametrize("volume", [0.25, 4.0])
def test_volume_and_count_scaling(volume):
    """A larger mixing volume dilutes a fixed count exactly once."""
    result = _pass(_box([7, 3], volume), 1 / 32)
    assert result.diagnostics.max_probability == 7 / (32 * volume)
    scaled = _pass(_box([28 * volume, 12 * volume], volume), 1 / 32)
    assert scaled.diagnostics.max_probability == 28 / 32
    assert scaled.diagnostics.represented_loss == 12 * volume


@pytest.mark.parametrize("reverse", [False, True])
def test_partial_debit_holes_and_passive_charge(reverse):
    """Collect three 7/3 partners, leaving four smaller donors unchanged."""
    donor, collector = (3, 1) if reverse else (1, 3)
    box = _box([0, 3 if reverse else 7, 0, 7 if reverse else 3, 0])
    box.charge[0, [donor, collector]] = [1, -1]
    box.masses[0, donor] *= 0.01
    original = box.copy()
    proposal = _pass(box, 1 / 7, allow_passive_charge=True)
    after = proposal.particle
    _check_transfer(original, proposal, 3)
    for name in ("masses", "population", "charge", "density", "volume"):
        raw = getattr(box, name)
        np.testing.assert_array_equal(raw, getattr(original, name))
        assert not np.shares_memory(raw, getattr(after, name))
    for name in ("density", "volume"):
        np.testing.assert_array_equal(getattr(after, name), getattr(box, name))
    np.testing.assert_array_equal(
        after.population[0, [donor, collector]], [4, 3]
    )
    np.testing.assert_array_equal(after.charge[0, [donor, collector]], [1, 0])
    np.testing.assert_array_equal(after.masses[0, donor], box.masses[0, donor])
    np.testing.assert_array_equal(
        after.masses[0, collector], box.masses[0].sum(axis=0)
    )
    for values in (after.population, after.masses, after.charge):
        assert not values[0, ::2].any()
    d = proposal.diagnostics
    assert (d.active_before, d.active_after, d.accepted, d.freed, d.splits) == (
        2,
        2,
        1,
        0,
        0,
    )
    assert d.members == 10 and d.largest_share == 0.7
    assert d.effective_sample_size == 100 / 58


@pytest.mark.parametrize("count", [1, 2, 3, 2**53 - 1])
@pytest.mark.parametrize("seed", [0, 3])
def test_tie_by_slot_and_exhaustion(count, seed):
    """The lower slot receives floor(b/2), independent of pair orientation."""
    box = _box([count, 0, count])
    box.charge[0] = [2, 0, -1]
    result = _pass(
        box,
        np.nextafter(1 / count, 0.0),
        rng=np.random.default_rng(seed),
        allow_passive_charge=True,
    )
    _check_transfer(box, result, count)
    after = result.particle
    np.testing.assert_array_equal(
        after.population[0], [count // 2, 0, count - count // 2]
    )
    product = box.masses[0].sum(axis=0)
    for i in (0, 2):
        active = bool(after.population[0, i])
        np.testing.assert_array_equal(after.masses[0, i], product * active)
        assert after.charge[0, i] == int(active)
    assert result.diagnostics.splits == 1
    assert result.diagnostics.freed == int(count == 1)


def test_dominant_weight_and_large_ledger():
    """One debit remains visible when total count exceeds 2**53."""
    maximum = 2**53 - 1
    box = _box([maximum, 2])
    result = _pass(box, 2.0**-53)
    assert result.diagnostics.members == 2**53 + 1
    np.testing.assert_array_equal(
        result.particle.population, [[maximum - 2, 2]]
    )
    _check_transfer(box, result, 2)


def test_passive_charge_above_consecutive_fp64_range():
    """One accepted transfer leaves the integer ledger at 3 * maximum - 1."""
    maximum = 2**53 - 1
    box = _box([maximum, 1])
    box.charge[0] = [3, -1]
    result = _pass(box, 2.0**-53, allow_passive_charge=True)
    after = result.particle
    assert result.diagnostics.accepted == 1
    np.testing.assert_array_equal(after.population, [[maximum - 1, 1]])
    np.testing.assert_array_equal(after.charge, [[3, 2]])
    # Rounding each product before summing would falsely report a debit.
    assert (box.population * box.charge).sum() != (
        after.population * after.charge
    ).sum()
    assert _inventories(after)[3] == 3 * maximum - 1
    _check_transfer(box, result, 1)


def test_disjoint_events_with_large_combined_loss():
    """Two exact debits exceeding the consecutive fp64 range stay integral."""
    count = 2**53 - 1
    box = _box([count, count, 0, count, count])
    # A dyadic rate keeps the bound just below unity.
    proposal = _pass(box, (1 / 3) * 2**-53)
    assert proposal.diagnostics.accepted == 2
    assert proposal.diagnostics.splits == 2
    _check_transfer(box, proposal, 2 * count)


def _shima(a, b, p, ticket):
    """Literal §5.1.3 reference with two synthetic species and signed charge.

    Each member carries (dry mass, water mass, charge) in ag, ag and e.
    Only this test oracle allows repeated collections and a capped deficit.
    """
    donor, collector = (2, 0, 1), (0, 3, -2)
    gamma = floor(p) + int(ticket < p - floor(p))
    rounds = min(gamma, a // b)
    deficit = b * (gamma - rounds)
    remaining = a - rounds * b
    product = tuple(
        rounds * x + y for x, y in zip(donor, collector, strict=True)
    )
    if remaining:
        return gamma, deficit, (remaining, donor), (b, product)
    lower = b // 2
    return (
        gamma,
        deficit,
        (lower, product if lower else (0, 0, 0)),
        (b - lower, product),
    )


def test_multiple_rounds_and_deficit_control():
    """Check rounding, exhaustion and the lost physical collisions at a cap."""
    outcomes = [
        _shima(7, 3, Fraction(5, 4), Fraction(i, 8)) for i in (1, 3, 5, 7)
    ]
    assert outcomes.count((1, 0, (4, (2, 0, 1)), (3, (2, 3, -1)))) == 3
    assert outcomes.count((2, 0, (1, (2, 0, 1)), (3, (4, 3, 0)))) == 1
    assert _shima(6, 3, 2, 0) == (2, 0, (1, (4, 3, 0)), (2, (4, 3, 0)))
    assert _shima(2, 1, 2, 0) == (2, 0, (0, (0, 0, 0)), (1, (4, 3, 0)))
    assert _shima(5, 3, 2, 0) == (2, 3, (2, (2, 0, 1)), (3, (2, 3, -1)))
    assert _shima(7, 3, 0.25, 0.25)[0] == 0


@pytest.mark.parametrize("a,b", [(7, 3), (3, 3), (2, 2), (1, 1)])
def test_single_round_agrees_with_literal_reference(a, b):
    """Compare the bounded p = 1 pass with the independent round rule."""
    box = _box([a, b])
    box.masses[0] = np.array([[2, 0, 0], [0, 3, 0]]) * 1e-21
    box.charge[0] = [1, -2]
    after = _pass(box, 1 / a, allow_passive_charge=True).particle
    _, _, *records = _shima(a, b, 1, 0.5)
    for i, (count, (dry, water, charge)) in enumerate(records):
        assert after.population[0, i] == count
        np.testing.assert_array_equal(
            after.masses[0, i], np.array([dry, water, 0]) * 1e-21
        )
        assert after.charge[0, i] == charge


@pytest.mark.parametrize(
    "counts,rate,h",
    [
        ([], 1.0, 1.0),
        ([0, 0], 1.0, 1.0),
        ([0, 12], 1.0, 1.0),
        ([5, 2], 0.0, 1.0),
        ([2, 5], 1.0, 0.0),
    ],
)
def test_draw_free_identity(counts, rate, h):
    """Zero work still validates and returns a detached identity proposal."""
    rng = np.random.default_rng(71)
    before = rng.bit_generator.state
    box = _box(counts)
    proposal = _pass(
        box, rate, rng=rng, h=h, kernel=lambda *_: pytest.fail("lookup")
    )
    assert rng.bit_generator.state == before
    assert proposal.diagnostics.candidates == proposal.diagnostics.accepted == 0
    assert proposal.diagnostics.probability_bound == 0
    _check_transfer(box, proposal, 0)
    for name in ("masses", "charge", "population"):
        np.testing.assert_array_equal(
            getattr(box, name), getattr(proposal.particle, name)
        )
        assert getattr(box, name) is not getattr(proposal.particle, name)


class _NoDraw(np.random.Generator):
    """Fail even if a forbidden permutation would later be rolled back."""

    def permutation(self, *args, **kwargs):
        pytest.fail("unexpected permutation")

    def random(self, *args, **kwargs):
        pytest.fail("unexpected ticket")


def test_pre_draw_admission():
    """One ulp above the ceiling rejects before even a favorable shuffle."""
    box = _box([1, 2, 0, 4])
    bound = 1 / 16
    ok = _pass(box, bound, ceiling=0.75)
    assert ok.diagnostics.probability_bound == 0.75
    with pytest.raises(ValueError, match="maximum h"):
        _pass(
            box,
            np.nextafter(bound, 1.0),
            ceiling=0.75,
            rng=_NoDraw(np.random.PCG64(1)),
        )
    with pytest.raises(ValueError, match="maximum h = 0.5 s"):
        _pass(_box([2, 1]), 1.0, rng=_NoDraw(np.random.PCG64(2)))


def test_suggested_duration_is_admissible():
    """Correct a quotient that rounds upward on multiplication by the rate."""
    box = _box([3, 1])
    assert (0.23 / 3) * 3 > 0.23
    with pytest.raises(ValueError, match="maximum h") as exc:
        _pass(box, ceiling=0.23)
    h = float(str(exc.value).split()[-2])
    result = _pass(box, h=h, ceiling=0.23)
    assert result.diagnostics.probability_bound <= 0.23


_MIN_POSITIVE = float(np.nextafter(0.0, 1.0))


@pytest.mark.parametrize(
    "count,volume,k,h,ceiling",
    [
        (20, 1.0, 0.05, 1.0, 1.0),  # exact probability 1 + 2**-54
        (1, 1.5, 2 * _MIN_POSITIVE, 1e308, _MIN_POSITIVE * 1e308),
        (3, 1.5, 0.1, 1.0, 0.2),  # exact equality, rounded rate above ceiling
    ],
)
def test_certified_bound_and_safe_retry(count, volume, k, h, ceiling):
    """Enforce the ceiling for both exact input values and machine arithmetic."""
    box = _box([count, 1], volume)
    exact_rate = Fraction(k) * count / Fraction(volume)
    assert exact_rate * Fraction(h) >= Fraction(ceiling)
    with pytest.raises(ValueError, match="maximum h") as exc:
        _pass(box, k, h=h, ceiling=ceiling, rng=_NoDraw(np.random.PCG64(9)))
    safe = float(str(exc.value).split()[-2])
    assert 0 < safe < h
    exact = exact_rate * Fraction(safe)
    d = _pass(box, k, h=safe, ceiling=ceiling).diagnostics
    assert exact <= Fraction(d.probability_bound) <= Fraction(ceiling)
    assert 0 < d.max_probability <= d.probability_bound
    assert d.max_probability == pytest.approx(float(exact), rel=1e-15, abs=0)


@pytest.mark.parametrize("h", [1e307, 2e307])
def test_subnormal_selected_rate_with_normal_bound(h):
    """A long step must not amplify the rounding of a subnormal rate."""
    k = 2 * _MIN_POSITIVE
    box = _box([1, 1], 1.5)
    expected = Fraction(k) * Fraction(h) / Fraction(1.5)
    assert sd._exact_rate(k, 1, 1, 1.5) * Fraction(h) == expected

    def selected():
        return sd._selected_probabilities(
            np.array([[0, 1]]),
            box.population[0],
            lambda *_: np.array([k]),
            6e-308,
            1,
            h,
            1.5,
        )

    if expected < Fraction(1, 2**53):
        with pytest.raises(ValueError, match="ticket"):
            selected()
        with pytest.raises(ValueError, match="ticket"):
            _pass(box, k, h=h, kernel_bound=6e-308)
    else:
        assert selected()[0] == float(expected)
        result = _pass(box, k, h=h, kernel_bound=6e-308)
        assert result.diagnostics.max_probability == float(expected)


@pytest.mark.parametrize(
    "counts,k,h",
    [
        ([1, 1], np.nextafter(2.0**-53, 0.0), 1.0),
        ([2**53 - 1] * 2, _MIN_POSITIVE, 1.0),
        ([3, 1], np.nextafter(1 / 6, 1.0), _MIN_POSITIVE),
    ],
)
def test_subquantum_bound_rejects_before_permutation(counts, k, h):
    """A positive bound too small for one ticket must never be rounded up."""
    assert (
        0 < Fraction(float(k)) * max(counts) * Fraction(h) < Fraction(1, 2**53)
    )
    with pytest.raises(ValueError, match="ticket"):
        _pass(_box(counts), k, h=h, rng=_NoDraw(np.random.PCG64(1)))


@pytest.mark.parametrize("p", [0.0, 2.0**-53, np.nextafter(2.0**-53, 1.0)])
def test_ticket_quantum_boundary(p):
    """Zero and the first resolvable positive probabilities keep one ticket."""
    rng = np.random.default_rng(61)
    reference = np.random.default_rng(61)
    reference.permutation([0, 1])
    ticket = reference.random()
    result = _pass(_box([1, 1]), p, kernel_bound=max(p, 2.0**-53), rng=rng)
    assert result.diagnostics.max_probability == p
    assert result.diagnostics.accepted == int(ticket < p)
    assert rng.bit_generator.state == reference.bit_generator.state
    np.testing.assert_array_equal(
        sd._accepted(np.array([p, p]), np.array([0.0, 2.0**-53])),
        [p > 0, p > 2.0**-53],
    )


@pytest.mark.parametrize("count,volume", [(3, 1.0), (1, 49.0)])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_exact_ticket_threshold_and_neighbors(count, volume, direction):
    """Classify the represented inputs before rounding the final probability."""
    quantum = 2.0**-53
    k = quantum / count
    if direction:
        k = float(np.nextafter(k, 0.0 if direction < 0 else np.inf))
    # h = V cancels exactly. For count 3, nearest(q/3) * 3 rounds up to
    # q. For V = 49 the vector expression (q / V) * V rounds down.
    exact = Fraction(k) * count
    box = _box([count, 1], volume)
    bound = max(quantum, k)
    rng = np.random.default_rng(19)
    reference = np.random.default_rng(19)
    if exact < Fraction(1, 2**53):
        with pytest.raises(ValueError, match="ticket"):
            _pass(box, k, kernel_bound=bound, h=volume, rng=rng)
        assert rng.bit_generator.state == reference.bit_generator.state
        # A subsequent valid pass must see the same matching and ticket.
        k = quantum
        exact = Fraction(k) * count
    result = _pass(box, k, kernel_bound=bound, h=volume, rng=rng)
    assert result.diagnostics.max_probability == float(exact)
    clean = _pass(box, k, kernel_bound=bound, h=volume, rng=reference)
    assert result.diagnostics == clean.diagnostics
    assert rng.bit_generator.state == reference.bit_generator.state
    for name in ("population", "masses", "charge"):
        np.testing.assert_array_equal(
            getattr(result.particle, name), getattr(clean.particle, name)
        )


def test_mixed_subquantum_selection_rolls_back():
    """An unsupported edge aborts the matching, even beside a certain hit."""
    box = _box([1, 1, 1, 1])
    original = box.copy()
    rng = np.random.default_rng(57)
    before = rng.bit_generator.state
    calls = []

    def lookup(left, right):
        calls.append(np.column_stack((left, right)))
        return np.array([1 / 3, 2.0**-56])

    with pytest.raises(ValueError, match="ticket"):
        _pass(box, 1 / 3, rng=rng, kernel=lookup)
    assert len(calls) == 1
    assert rng.bit_generator.state == before
    for name in ("population", "masses", "charge"):
        np.testing.assert_array_equal(
            getattr(box, name), getattr(original, name)
        )


def test_intermediate_rate_overflow_rejects_before_draws():
    """Even a finite exact p = 1/2 cannot excuse an overflowing numerator."""
    with pytest.raises(FloatingPointError, match="intermediate"):
        _pass(
            _box([2, 1], 1e308), 1e308, h=0.25, rng=_NoDraw(np.random.PCG64(7))
        )


@pytest.mark.parametrize(
    "options",
    [
        {"h": -1},
        {"h": np.nan},
        {"temperature": 0.0},
        {"pressure": np.inf},
        {"ceiling": 0.0},
        {"ceiling": 1.01},
        {"ceiling": True},
        {"kernel_bound": np.nan},
        {"kernel_bound": -1},
        {"allow_passive_charge": 1},
        {"h": np.nextafter(0.0, 1.0), "kernel_bound": 0.25},
        {"h": Fraction(1, 2**1100)},
        {"kernel_bound": Fraction(1, 2**1100)},
        {"kernel_bound": np.finfo(float).max},
        {"kernel": None},
    ],
)
def test_invalid_controls(options):
    """Validate physical scalars, flags and representability before draws."""
    with pytest.raises((TypeError, ValueError, FloatingPointError)):
        _pass(_box([2, 1]), rng=_NoDraw(np.random.PCG64(3)), **options)


@pytest.mark.parametrize(
    "field,value",
    [
        ("distribution_type", "discrete"),
        ("radius_grid", np.array([1.0])),
        ("population", np.array([[0.5, 1.0]])),
        ("population", np.array([[2.0**53, 1.0]])),
        ("population", np.array([[np.nan, 1.0]])),
        ("population", np.array([[0.0, 1.0]])),  # stale mass
        ("population", np.ones((1, 2), dtype=np.float32)),
        ("masses", np.zeros((1, 2, 3))),
        ("masses", np.ones((1, 2, 3)) * -1.0),
        ("masses", np.full((1, 2, 3), 1e308)),
        ("volume", np.array([0.0])),
        ("volume", np.array([1e-308])),  # number density overflows
        ("density", np.array([1.0, 1.0])),
        ("density", np.array([1.0, 1.0, np.nan])),
        ("charge", np.array([[np.inf, 0.0]])),
        ("charge", np.array([[1.0, -1.0]])),  # no consent even at zero net
        ("charge", np.zeros(2)),
    ],
)
def test_invalid_even_at_zero_duration(field, value):
    """Reject malformed or unsupported native storage even for h = 0."""
    box = _box([1, 1])
    setattr(box, field, value)
    with pytest.raises((ValueError, FloatingPointError)):
        _pass(box, h=0.0, rng=_NoDraw(np.random.PCG64(4)))


@pytest.mark.parametrize("h", [0.0, 1.0])
@pytest.mark.parametrize(
    "field", ["population", "masses", "charge", "density", "volume"]
)
def test_masked_buffers_are_rejected_before_inventory(field, h):
    """Hidden payloads must never become visible in a detached copy."""
    box = _box([1, 1])
    values = np.ma.array(getattr(box, field), mask=False)
    values.data.flat[0] = 17.0 if field == "charge" else np.nan
    values.mask.flat[0] = True
    setattr(box, field, values)
    with pytest.raises(ValueError, match="masked"):
        _pass(box, h=h, rng=_NoDraw(np.random.PCG64(18)))
    assert values.mask.flat[0]


def test_memmap_buffers_and_lookup(tmp_path):
    """Ordinary disk-backed arrays retain the same native contract."""
    box = _box([1, 1])
    for field in ("population", "masses", "charge", "density", "volume"):
        original = getattr(box, field)
        data = np.memmap(
            tmp_path / field, dtype=float, mode="w+", shape=original.shape
        )
        data[:] = original
        setattr(box, field, np.asarray(data) if field == "charge" else data)
    # A read-only input can share a file with a destination because the
    # proposal consumes it before any commit to native storage.
    rates = np.memmap(
        tmp_path / "population", dtype=float, mode="r", shape=(1,)
    )
    result = _pass(box, kernel=lambda *_: rates)
    _check_transfer(box, result, 1)
    np.testing.assert_array_equal(box.population, [[1, 1]])


@pytest.mark.parametrize("view", [False, True])
@pytest.mark.parametrize("other", ["charge", "volume"])
def test_separate_mappings_of_same_store_reject_before_draws(
    tmp_path, view, other
):
    """Distinct virtual addresses may still write through to the same file."""
    box = _box([1, 1])
    path = tmp_path / "counts"
    counts = np.memmap(path, mode="w+", dtype=float, shape=(1, 2))
    counts[:] = 1.0
    alias = np.memmap(
        path, mode="r+", dtype=float, shape=getattr(box, other).shape
    )
    assert not np.shares_memory(counts, alias)
    box.population = np.asarray(counts) if view else counts
    setattr(box, other, np.asarray(alias) if view else alias)
    with pytest.raises(ValueError, match="mapped"):
        _pass(box, allow_passive_charge=True, rng=_NoDraw(np.random.PCG64(8)))
    np.testing.assert_array_equal(counts, [[1.0, 1.0]])


def test_hard_linked_mapping_through_memoryview(tmp_path):
    """Stable file identity also catches two names for one store."""
    box = _box([1, 1])
    path = tmp_path / "population"
    alias = tmp_path / "charge"
    box.population = np.memmap(path, mode="w+", dtype=float, shape=(1, 2))
    box.population[:] = 1.0
    alias.hardlink_to(path)
    charge = np.memmap(alias, mode="r+", dtype=float, shape=(1, 2))
    box.charge = np.asarray(memoryview(charge))
    with pytest.raises(ValueError, match="mapped"):
        _pass(box, allow_passive_charge=True, rng=_NoDraw(np.random.PCG64(8)))


@pytest.mark.parametrize("field", ["volume", "charge"])
def test_opaque_foreign_mapping_rejected_before_draws(tmp_path, field):
    """DLPack capsules and ctypes proxies can conceal a second mapping."""
    box = _box([1, 1])
    path = tmp_path / "counts"
    box.population = np.memmap(path, mode="w+", dtype=float, shape=(1, 2))
    box.population[:] = 1.0
    second = np.memmap(path, mode="r+", dtype=float, shape=(1, 2))
    if field == "volume":
        box.volume = np.from_dlpack(second[0, :1])
    else:
        box.charge = np.ctypeslib.as_array(np.ctypeslib.as_ctypes(second))
    assert not np.shares_memory(box.population, getattr(box, field))
    with pytest.raises(ValueError, match="opaque"):
        _pass(box, allow_passive_charge=True, rng=_NoDraw(np.random.PCG64(8)))
    np.testing.assert_array_equal(second, [[1.0, 1.0]])


def test_numpy_owned_views_allow_foreign_kernel_result():
    """Only native state needs traceable backing for a later commit."""
    box = _box([1, 1])
    box.population = np.ones((1, 4))[:, ::2]
    box.masses = box.masses[:, ::-1, :]
    box.charge = np.asarray(memoryview(box.charge))
    rates = np.from_dlpack(np.ones(1))
    rates.flags.writeable = False
    proposal = _pass(box, kernel=lambda *_: rates)
    _check_transfer(box, proposal, 1)
    np.testing.assert_array_equal(box.population, [[1.0, 1.0]])


def test_unidentifiable_mapping_rejects_before_draws(tmp_path):
    """Reject anonymous buffers and maps whose named file cannot be found."""
    box = _box([1, 1])
    rng = _NoDraw(np.random.PCG64(19))
    backing = mmap(-1, box.population.nbytes)
    box.population = np.ndarray((1, 2), dtype=float, buffer=backing)
    box.population[:] = 1.0
    with pytest.raises(ValueError, match="unnamed mapped"):
        _pass(box, rng=rng)
    counts = np.memmap(
        tmp_path / "counts", mode="w+", dtype=float, shape=(1, 2)
    )
    counts[:] = 1.0
    counts.filename = str(tmp_path / "missing")
    box.population = counts
    with pytest.raises(ValueError, match="identify mapped"):
        _pass(box, rng=rng)


def test_invalid_extension_container_rejected_before_draws():
    """Only native extension fields or None can accompany a box."""
    with pytest.raises(TypeError, match="ExtensionFields"):
        _pass(
            _box([1, 1]), extension_fields={}, rng=_NoDraw(np.random.PCG64(8))
        )


def test_box_and_extension_boundaries():
    """Do not discard stale charge, cross boxes or ignore a tracer."""
    rng = _NoDraw(np.random.PCG64(5))
    with pytest.raises(TypeError, match="ParticleData"):
        _pass(None, rng=rng)
    box = _box([0, 1])
    box.charge[0, 0] = -1.0
    with pytest.raises(ValueError, match="slot"):
        _pass(box, rng=rng, allow_passive_charge=True)
    box.charge.fill(0.0)
    fields = ExtensionFields({"box": 1, "particle": 2})
    fields.add(FieldSpec("test.tracer", ("box", "particle"), "kg"))
    with pytest.raises(ValueError, match="extension"):
        _pass(box, rng=rng, extension_fields=fields)
    for name in ("population", "charge", "masses", "volume"):
        setattr(box, name, np.repeat(getattr(box, name), 2, axis=0))
    with pytest.raises(ValueError, match="n_boxes"):
        _pass(box, rng=rng)


def test_box_field_is_preserved():
    """A field without a slot axis stays with the owner."""
    fields = ExtensionFields({"box": 1})
    fields.add(FieldSpec("test.scalar", ("box",), "K"), np.array([270.0]))
    held = fields["test.scalar"]
    _pass(_box([1, 1]), extension_fields=fields)
    assert fields["test.scalar"] is held
    np.testing.assert_array_equal(held, [270.0])


def test_unrepresentable_charge_and_radius():
    """Finite individual charges may overflow in sum, tiny radii may vanish."""
    box = _box([1, 1])
    box.charge.fill(1e308)
    rng = _NoDraw(np.random.PCG64(7))
    with pytest.raises(ValueError, match="box charge"):
        _pass(box, rng=rng, allow_passive_charge=True)
    box.charge.fill(0.0)
    box.density.fill(1.0)
    box.masses.fill(0.0)
    box.masses[0, :, 0] = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match="unrepresentable"):
        _pass(box, rng=rng)


@pytest.mark.parametrize("case", ["protected", "shared", "self", "readonly"])
def test_unsafe_destinations(case):
    """Protect immutable data and require independent writable elements."""
    box = _box([1, 1])
    if case == "protected":
        box.volume = box.population[0, :1]
    elif case == "shared":
        box.charge = box.population
    elif case == "self":
        box.population = np.lib.stride_tricks.as_strided(
            box.population, (1, 2), strides=(0, 0)
        )
    else:
        box.masses.flags.writeable = False
    with pytest.raises(ValueError, match="alias|writable|overlap"):
        _pass(box, rng=_NoDraw(np.random.PCG64(6)), allow_passive_charge=True)


@pytest.mark.parametrize(
    "values",
    [
        np.array([-0.1]),
        np.array([np.inf]),
        np.array([np.nan]),
        np.array([1.01]),
        np.array([1], dtype=np.int64),
        np.ones((1, 1)),
        np.ones(2),
        np.ma.array([np.nan], mask=[True]),
        np.ma.array([1.0], mask=[False]),
    ],
)
def test_invalid_selected_kernel_restores_rng(values):
    """A failed selected lookup cannot condition the next matching."""
    rng = np.random.default_rng(15)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="kernel"):
        _pass(_box([1, 1]), kernel=lambda *_: values, rng=rng)
    assert rng.bit_generator.state == state


@pytest.mark.parametrize("volume,h", [(2.0, 1.0), (1.0, 0.25)])
def test_selected_underflow_is_not_zero_rate(volume, h):
    """A small selected value may underflow even if the bound is normal."""
    rng = np.random.default_rng(73)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="underflow"):
        _pass(
            _box([1, 1], volume),
            np.nextafter(0.0, 1.0),
            h=h,
            kernel_bound=1.0,
            rng=rng,
        )
    assert rng.bit_generator.state == state


@pytest.mark.parametrize("field", ["masses", "population"])
def test_detect_corrupted_proposal(monkeypatch, field):
    """Losing a trace species or one debit must abort the whole proposal."""
    collect = sd._collect

    def corrupted(candidate, pairs):
        result = collect(candidate, pairs)
        if field == "masses":
            candidate.masses[0, :, 2] = 0.0
        else:
            candidate.population[0, 0] += 1.0
        return result

    monkeypatch.setattr(sd, "_collect", corrupted)
    rng = np.random.default_rng(74)
    state = rng.bit_generator.state
    with pytest.raises(ArithmeticError, match="inconsistent"):
        _pass(_box([7, 3]), 1 / 7, rng=rng)
    assert rng.bit_generator.state == state


@pytest.mark.parametrize("case", ["charge", "total_mass", "radius"])
def test_failed_product_restores_rng_and_box(case):
    """Reject an inexact charge sum or overflow after the acceptance draw."""
    box = _box([1, 1])
    if case == "charge":
        box.charge[0] = [2.0**53, 1.0]
    elif case == "total_mass":
        box.masses[0] = [[1e308, 0, 0], [0, 1e308, 0]]
    else:
        box.density.fill(1.0)
        box.masses[0] = [[4e307, 0, 0], [0, 4e307, 0]]
    original = box.copy()
    rng = np.random.default_rng(173)
    state = rng.bit_generator.state
    with pytest.raises((ValueError, FloatingPointError)):
        _pass(box, rng=rng, allow_passive_charge=True)
    assert rng.bit_generator.state == state
    for name in ("population", "charge", "masses"):
        np.testing.assert_array_equal(
            getattr(box, name), getattr(original, name)
        )


@pytest.mark.parametrize("ceiling", [2.0**-54, 2.0**-53])
def test_no_representable_retry(ceiling):
    """Even at q, rounding q/3 downward leaves the exact p below q."""
    with pytest.raises(ValueError, match="no representable h") as error:
        _pass(_box([3, 1]), ceiling=ceiling, rng=_NoDraw(np.random.PCG64(8)))
    assert "maximum h" not in str(error.value)


def test_upper_limit_does_not_guarantee_selected_resolution():
    """An admissible upper bound can still hide a subquantum selection."""
    box = _box([2, 1])
    rng = _NoDraw(np.random.PCG64(8))
    with pytest.raises(ValueError, match="selected ticket") as error:
        _pass(box, 0.5, kernel_bound=1, ceiling=2.0**-53, rng=rng)
    limit = float(str(error.value).split()[-2])
    assert limit == 2.0**-54
    with pytest.raises(ValueError, match="ticket"):
        _pass(box, 0.5, kernel_bound=1, ceiling=2.0**-53, h=limit)


def test_final_rate_overflow_rejects_before_draws():
    """A small h cannot rescue an overflowing rate after division by V."""
    with pytest.raises(FloatingPointError, match="and rate"):
        _pass(
            _box([1, 1], 0.25), 1e308, h=1e-310, rng=_NoDraw(np.random.PCG64(7))
        )
