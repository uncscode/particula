"""Count-weighted additive fields during nucleation pulses."""

from dataclasses import replace
from fractions import Fraction
from math import fsum

import numpy as np
import pytest
from particula import FieldSpec
from particula._cpu_batch import arrays
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.tests.native_nucleation_test import fixture, runnable
from particula.util.constants import AVOGADRO_NUMBER


@pytest.fixture(
    params=[None, "cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]
)
def device(request):
    """Keep native CPU coverage independent of Warp availability."""
    if request.param is not None:
        wp = pytest.importorskip("warp")
        if request.param != "cpu" and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
    return request.param


def _pulse(weights, tags=None, initial=0.0):
    """Fill all slots in size order and admit one event in one cubic metre."""
    state, config = fixture(volume=1.0, capacity=len(weights))
    state.particles.population[0] = weights
    state.particles.masses[0] = (
        np.arange(1, len(weights) + 1)[:, None] * state.particles.masses[0, 0]
    )
    state.gas.concentration[0, 2] = 8 * 0.2 / AVOGADRO_NUMBER
    process = runnable(state, config)
    # This fixed pulse tests tracer transport independently of saturation.
    strategy = process.source_config.strategy
    process.source_config = replace(
        process.source_config,
        strategy=replace(
            strategy,
            coefficient=0.125,
            validity_domain=replace(strategy.validity_domain, saturation=None),
        ),
    )
    process.commit_config = replace(
        process.commit_config,
        maximum_slot_weight=1.0,
        source_charge=0.0,
        radius_cubed_relative_error=1.0,
        mean_radius_relative_error=1.0,
        surface_relative_error=1.0,
        diversity_absolute_error=1.0,
    )
    if tags is None:
        return state, process
    scalar = np.array([tags], dtype=float)
    vector = np.stack([np.ones_like(scalar), scalar, scalar * 2], axis=-1)
    for name, values, axes in (
        ("lab.tag", scalar, ("box", "particle")),
        ("lab.vector", vector, ("box", "particle", "particle_species")),
    ):
        state.fields.add(
            FieldSpec(
                name,
                axes,
                "1",
                particle_policy="additive",
                initial_value=initial,
                minimum=initial,
                maximum=2.0,
            ),
            values,
        )
    return state, process


def _advance(state, process, device):
    if device is None:
        return process.execute(state, time_step=1.0)
    with process.prepare(state, device=device, time_step=1.0) as sim:
        sim.step()
        return sim.snapshot()


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [3, 1, 0, 2]])
@pytest.mark.parametrize(
    "charges,expected,net",
    [
        ([2, -3, 1, -4], [1.5, -1, -0.5], 0),
        ([-2, 3, -1, 4], [-1.5, 1, 0.5], 0),
        ([2, -3, 1, -3], [1.5, -1, -0.2], 1),
        ([2, 3, 1, 4], [2.1, 2, 1.9], 20),
    ],
)
def test_resampling_charge_with_tracer(device, order, charges, expected, net):
    """Split ten particles by size, preserving charge through a neutral birth."""
    weights = np.array([3, 2, 4, 1])
    state, process = _pulse(weights[order], np.array([0, 1, 0, 1])[order])
    p = state.particles
    p.masses[0] = 1e-18 * np.arange(1, 5)[order, None] * [[1, 0, 0]]
    p.charge[0] = np.array(charges)[order]
    result = _advance(state, process, device)
    p = result.particles
    counts = p.population[0]
    np.testing.assert_allclose(counts, [10 / 3] * 3 + [1], rtol=2e-15)
    np.testing.assert_allclose(p.charge[0], [*expected, 0], rtol=2e-15)
    np.testing.assert_allclose(
        counts[:3] @ p.masses[0, :3], [23e-18, 0, 0], rtol=2e-15
    )
    np.testing.assert_allclose(
        counts @ result.fields["lab.tag"][0], 3, rtol=2e-15
    )
    actual = sum(
        Fraction(w) * Fraction(q)
        for w, q in zip(counts, p.charge[0], strict=True)
    )
    assert abs(actual - net) <= 20 * np.finfo(float).eps


@pytest.mark.parametrize(
    "weights,charges",
    [
        ([1] * 4, [2**54, 1, -(2**54), 0]),
        ([1] * 4, [1e308, 1, -1e308, 0]),
        # The only net charge is in the third signed part or beyond it.
        ([1] * 6, [2**60, 1, 2**-60, -(2**60), -1, 0]),
        ([1] * 8, [2**120, 2**60, 1, 2**-60, -(2**120), -(2**60), -1, 0]),
        ([1 + 2**-27, 1, 1, 1 - 2**-27], [1 - 2**-27, -1, 0, 0]),
    ],
)
def test_resampling_rejects_lost_net_charge(device, weights, charges):
    """A unit charge or an unrounded product residual must not disappear."""
    state, process = _pulse(weights, [1] * len(weights))
    state.particles.charge[0] = charges
    _assert_atomic_rejection(state, process, device)


@pytest.mark.parametrize("large,small", [(100, 1), (1e16, 1), (1e8, 0.1)])
def test_rare_tags_survive_resampling(device, large, small):
    """Three rare donors carry all tags, even below the dominant count's ULP."""
    state, process = _pulse([large, small, small, small], [0, 1, 1, 1])
    result = _advance(state, process, device)
    counts = result.particles.population
    np.testing.assert_allclose(
        counts @ result.fields["lab.tag"].T, 3 * small, rtol=2e-14, atol=0
    )
    np.testing.assert_allclose(
        counts @ result.fields["lab.vector"][0],
        [[large + 3 * small, 3 * small, 6 * small]],
        rtol=2e-14,
        atol=0,
    )
    for name in result.fields.particle_names():
        np.testing.assert_array_equal(result.fields[name][0, -1], 0)
        for ledger in result.fields.inventory_changes(name).values():
            np.testing.assert_array_equal(ledger, 0)


def test_constant_at_bounds_survives_resampling(device):
    """Counts 1, 2, 3, 1 give three 7/3 survivors and a unit birth."""
    state, process = _pulse([1, 2, 3, 1], [1] * 4, initial=1.0)
    result = _advance(state, process, device)
    np.testing.assert_allclose(
        result.particles.population, [[7 / 3] * 3 + [1]], rtol=2e-15
    )
    np.testing.assert_array_equal(result.fields["lab.tag"], 1)
    np.testing.assert_array_equal(
        result.fields["lab.vector"], [[[1, 1, 2]] * 3 + [[1, 1, 1]]]
    )
    counts = result.particles.population
    np.testing.assert_allclose(
        counts @ result.fields["lab.tag"].T, 8, rtol=2e-15
    )
    np.testing.assert_allclose(
        counts @ result.fields["lab.vector"][0], [[8, 8, 15]], rtol=2e-15
    )
    for name in result.fields.particle_names():
        ledger = result.fields.inventory_changes(name)
        np.testing.assert_array_equal(ledger["source"], 1)
        np.testing.assert_array_equal(ledger["removal"], 0)


@pytest.mark.parametrize(
    "weights,tags,vector",
    [
        ([1e16, 1, 1, 1], [0, 1e-307, 1e-307, 1e-307], True),
        ([1e16, 0.25, 0.25, 0.25], [0, 5e-324, 5e-324, 5e-324], False),
        ([1, 1, 1, 1], [2**54, 1, -(2**54), 0], False),
        ([1, 1, 1, 3], [2**54, 1, -(2**54), 0], True),
        ([1, 1, 1, 1], [1, 1e-14, -1, 0], True),
        # The first product rounds to 1, but the exact net is -2**-54.
        ([1 + 2**-27, 1, 1, 1 - 2**-27], [1 - 2**-27, -1, 0, 0], False),
    ],
)
def test_unrepresentable_channel_rejects_before_commit(
    device, weights, tags, vector
):
    """Cancellation and underflow can hide a nonzero net on either side."""
    state, process = _pulse(weights, [1] * 4, initial=1.0)
    axes = ("box", "particle")
    values = np.array([tags], dtype=float)
    if vector:
        axes += ("particle_species",)
        values = np.stack([np.ones_like(values), values, -values], axis=-1)
    state.fields.add(
        FieldSpec("lab.net", axes, "1", particle_policy="additive"), values
    )
    exact = sum(
        Fraction(w) * Fraction(t) for w, t in zip(weights, tags, strict=True)
    )
    assert float(exact) != 0
    _assert_atomic_rejection(state, process, device)


def _assert_atomic_rejection(state, process, device):
    """Inspect resident buffers as well as the original host state."""
    before = {name: value.copy() for name, value in arrays(state).items()}
    if device is None:
        with pytest.raises(ValueError, match="resampling"):
            process.execute(state, time_step=1.0)
    else:
        with process.prepare(state, device=device, time_step=1.0) as sim:
            sim.step()
            with pytest.raises(ValueError, match="resampling"):
                sim.synchronize()
            fields = sim._extension_fields
            particles = sim._session.particles
            for name, value in {
                "particles.population": particles.population,
                "particles.masses": particles.masses,
                "particles.charge": particles.charge,
                "particles.volume": particles.volume,
                "gas.concentration": sim._session.gas.concentration,
                **fields.arrays,
                **fields.ledgers,
            }.items():
                np.testing.assert_array_equal(value.numpy(), before[name])
    for name, value in arrays(state).items():
        np.testing.assert_array_equal(value, before[name])


def test_invalid_donor_rejected_before_remap(device):
    """A real violation must not disappear into a weighted average."""
    state, process = _pulse([1, 2, 3, 1], [1] * 4, initial=1.0)
    state.fields["lab.tag"][0, 1] = np.nextafter(1.0, 0.0)
    before = {name: value.copy() for name, value in arrays(state).items()}
    with pytest.raises(ValueError, match="below its minimum"):
        if device is None:
            process.execute(state, time_step=1.0)
        else:
            process.prepare(state, device=device, time_step=1.0)
    for name, value in arrays(state).items():
        np.testing.assert_array_equal(value, before[name])


def _exact_net(state, name="lab.net"):
    """Compute the reference inventory from unrounded binary64 products."""
    return sum(
        Fraction(w) * Fraction(t)
        for w, t in zip(
            state.particles.population[0],
            state.fields[name][0],
            strict=True,
        )
    )


@pytest.mark.parametrize("tags", [[1, -1, 1, 0], [1, -1, -3, 1]])
def test_signed_channels_can_balance_exactly(device, tags):
    """A signed sum of one or zero remains representable after merging."""
    weights = [1, 1, 1, 3]
    state, process = _pulse(weights, [1] * 4, initial=1.0)
    state.fields.add(
        FieldSpec(
            "lab.net", ("box", "particle"), "1", particle_policy="additive"
        ),
        np.array([tags], dtype=float),
    )
    result = _advance(state, process, device)
    assert _exact_net(result) == sum(
        w * t for w, t in zip(weights, tags, strict=True)
    )
    np.testing.assert_array_equal(
        result.fields.inventory_changes("lab.tag")["source"], 1
    )
    for ledger in result.fields.inventory_changes("lab.net").values():
        np.testing.assert_array_equal(ledger, 0)


def _net_pulse(weights, tags, survivors=1):
    """Release all but the requested slots, with zero tracer at birth."""
    state, process = _pulse(weights)
    size = len(weights)
    state.particles.masses[:] = [2.0**-70] * 3
    state.gas.concentration[0, 2] = 2 * size * 0.2 / AVOGADRO_NUMBER
    process.source_config = replace(
        process.source_config,
        strategy=replace(
            process.source_config.strategy,
            coefficient=(size - survivors) / (2 * size),
        ),
    )
    state.fields.add(
        FieldSpec(
            "lab.net", ("box", "particle"), "1", particle_policy="additive"
        ),
        np.array([tags], dtype=float),
    )
    return state, process


@pytest.mark.parametrize(
    "small,small_first", [(0.5, True), (1.5, True), (2.0, True), (8.0, False)]
)
def test_many_small_overlaps(device, small, small_first):
    """Check both sides of a split donor against exact interval lengths."""
    # A power-of-two target also makes Warp's per-term divisions exact.
    count = 2**55
    half = int(256 * small)
    large = count - half
    weights = [small] * 512 + [large, large]
    origins = np.array([0] * 512 + [1, 2])
    # One species per origin, with increasing volume in the desired order.
    scale = np.array([1, 4, 16] if small_first else [16, 1, 4]) * 2.0**-70
    state, process = _net_pulse(weights, origins == 1, survivors=2)
    state.particles.masses[0] = np.diag(scale)[origins]
    state.particles.charge[0] = np.array([0, 2, -1])[origins]
    result = _advance(state, process, device)

    # Each survivor needs one large count plus half the small population.
    if small_first:
        overlaps = [[2 * half, large - half, 0], [0, half, large]]
    else:
        overlaps = [[0, large, half], [2 * half, 0, large - half]]
    means = np.array(overlaps, dtype=float) / count
    p = result.particles
    np.testing.assert_array_equal(p.population[0, :2], count)
    np.testing.assert_allclose(p.masses[0, :2], means * scale, rtol=2e-15)
    np.testing.assert_allclose(p.charge[0, :2], means @ [0, 2, -1], rtol=2e-15)
    np.testing.assert_allclose(
        result.fields["lab.net"][0, :2], means[:, 1], rtol=2e-15
    )


@pytest.mark.parametrize(
    "halves,large,rare,expected",
    [
        # The target needs (q - 4) + 0.5 or (q - 4) - 0.5 at the tie.
        (7, [2**55 - 4], 0.25, [0.25, 0]),
        (7, [2**55 - 4], 1, [0.5, 0.5]),
        (9, [2**55 - 4] * 2, 4, [0, 3.5, 0.5]),
        # A donor spanning the first boundary has q - 0.5 or q + 0.5 left.
        (15, [2**56 - 8], 0.25, [0, 0.25, 0]),
        (17, [2**56 - 8, 2**55 - 4], 4, [0, 0, 3.5, 0.5]),
    ],
)
def test_rounded_overlap_ties(device, halves, large, rare, expected):
    """Resolve a rare donor's interval even when the high counts tie."""
    q = 2**55
    # For the quarter-count cases the exact boundary falls after the
    # rare donor. For the split cases the total is an exact multiple of q.
    tail = [q] if rare == 0.25 else [q - 4, 3.5]
    prefix = [0.5] * halves + large
    _check_rare_donor(device, prefix, rare, tail, expected)


def test_exact_count_boundary(device):
    """Small counts interleaved with large ones complete exactly two strata."""
    q = 2**55
    prefix = [q - 8] + [0.5] * 15
    tail = [0.5] * 3 + [q - 8] + [0.5] * 13 + [0.25]
    start = sum(map(Fraction, prefix))
    end = start + Fraction(1, 4)
    assert start == q - Fraction(1, 2)
    assert end == q - Fraction(1, 4)
    assert end + sum(map(Fraction, tail)) == 2 * q
    _check_rare_donor(device, prefix, 0.25, tail, [0.25, 0])


@pytest.mark.parametrize(
    "offset,small",
    [
        (0, [6.75, 2.0**-51]),
        (0, [6.75]),
        (8, [5.75, 1 - 2.0**-52]),
        (8, [6.75]),
    ],
)
def test_count_midpoint(device, offset, small):
    """A residual below one ULP of the correction can break a count tie."""
    large = 2**55 + offset
    prefix = [large, 1]
    tail = small + [large]
    total = sum(map(Fraction, prefix + [0.25] + tail))
    count = float(total / 2)
    expected = [0.25, 0] if count > large else [0, 0.25]
    _check_rare_donor(device, prefix, 0.25, tail, expected, count=count)


def test_residual_precision_at_boundary(device):
    """A term smaller than the spacing at one puts the donor in stratum two."""
    q = 2**55
    r = 2.0**-53
    prefix = [r, 1, q - 4, 2, 1 - r]
    tail = [1 - r, q - 4, 3, r / 2]
    assert sum(map(Fraction, prefix)) == q
    assert Fraction(r / 2) + sum(map(Fraction, tail)) == q
    _check_rare_donor(device, prefix, r / 2, tail, [0, r / 2])


def _boundary_pulse(weights, tags, survivors):
    """Force the requested number of survivors on every backend."""
    state, process = _net_pulse(weights, tags, survivors=survivors)
    # Use a binary fraction so Warp admits exactly the requested births.
    state.gas.concentration[0, 2] = 64 * 0.2 / AVOGADRO_NUMBER
    process.source_config = replace(
        process.source_config,
        strategy=replace(
            process.source_config.strategy,
            coefficient=(len(weights) - survivors) / 64,
        ),
    )
    return state, process


def _check_rare_donor(device, prefix, rare, tail, expected, count=2**55):
    """Track the rare species, its charge and its label in every survivor."""
    weights = prefix + [rare] + tail
    origins = np.array([0] * len(prefix) + [1] + [2] * len(tail))
    survivors = len(expected)
    state, process = _boundary_pulse(weights, origins == 1, survivors)
    scale = np.array([1, 4, 16]) * 2.0**-70
    state.particles.masses[0] = np.diag(scale)[origins]
    state.particles.charge[0] = 4 * (origins == 1)
    result = _advance(state, process, device)
    p = result.particles
    counts = p.population[0, :survivors]
    np.testing.assert_array_equal(counts, count)
    np.testing.assert_array_equal(
        counts * p.masses[0, :survivors, 1] / scale[1], expected
    )
    np.testing.assert_array_equal(
        counts * p.charge[0, :survivors], 4 * np.array(expected)
    )
    np.testing.assert_array_equal(
        counts * result.fields["lab.net"][0, :survivors], expected
    )


def test_empty_last_target_with_fields(device):
    """Six minimum counts round to two per target and leave the fourth empty."""
    weights = [np.finfo(float).smallest_subnormal] * 6
    state, process = _boundary_pulse(weights, [0] * 6, survivors=4)
    state.particles.masses[0] = [1, 0, 0]
    _assert_atomic_rejection(state, process, device)


def test_charge_partial_sum_overflow(device):
    """A finite local mean can have an unrepresentable partial sum."""
    state, process = _boundary_pulse([1] * 6, [0] * 6, 2)
    state.particles.masses[0] *= np.arange(1, 7)[:, None]
    state.particles.charge[0] = [-1e308, 0, 0, 1e308, 1e308, -1e308]
    result = _advance(state, process, device)
    np.testing.assert_array_equal(result.particles.population[0, :2], 3)
    np.testing.assert_array_equal(
        result.particles.charge[0, :2], [-1e308 / 3, 1e308 / 3]
    )


@pytest.mark.parametrize("units,charge", [(1, 1e308), (3, -1e308)])
def test_scaled_charge_subnormal_overlap(device, units, charge):
    """Overflow recovery must retain even an odd subnormal correction."""
    tiny = units * np.finfo(float).smallest_subnormal
    weights = [1] * 6 + [tiny] + [1] * 6
    state, process = _boundary_pulse(weights, [0] * 13, 3)
    state.particles.masses[0] *= np.arange(1, 14)[:, None]
    state.particles.charge[0] = (
        np.array([-1, 0, 0, 0, 1, 1, 0, -1, -1, 1, 0, 0, 0]) * charge
    )
    result = _advance(state, process, device)
    # The middle survivor takes two like charges, a neutral tiny donor,
    # then 2 - tiny from the opposite sign. Its initial sum overflows.
    middle = float(Fraction(tiny) * Fraction(charge) / 4)
    np.testing.assert_array_equal(result.particles.population[0, :3], 4)
    np.testing.assert_array_equal(
        result.particles.charge[0, :3], [-charge / 4, middle, charge / 4]
    )


def test_scaled_charge_subnormal_value(device):
    """Scaling an ordinary overlap must also preserve a tiny charge."""
    tiny = np.finfo(float).smallest_subnormal
    weights = [1, 11, 1, 1, 8, 1, 1, 12]
    state, process = _boundary_pulse(weights, [0] * 8, 3)
    state.particles.masses[0] *= np.arange(1, 9)[:, None]
    state.particles.charge[0] = [
        -1e308,
        0,
        1e308,
        1e308,
        tiny,
        -1e308,
        -1e308,
        0,
    ]
    result = _advance(state, process, device)
    np.testing.assert_array_equal(result.particles.population[0, :3], 12)
    np.testing.assert_array_equal(
        result.particles.charge[0, :3], [-1e308 / 12, tiny, 0]
    )


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("residual", [1, np.finfo(float).smallest_subnormal])
def test_charge_final_rounding_overflow(device, sign, residual):
    """The last signed bit puts a subtotal just below the overflow midpoint."""
    high = sign * np.finfo(float).max
    gap = sign * 2.0**969
    tail = sign * residual
    charges = [-high, 0, 0, 0, high, gap, -tail, gap, -gap, -gap, tail, 0]
    _check_unit_charge_means(device, charges)


@pytest.mark.parametrize("sign", [1, -1])
def test_charge_fold_midpoint(device, sign):
    """Folding the two smaller parts can reach the overflow midpoint."""
    high = sign * np.finfo(float).max
    d = sign * 2.0**916
    b = sign * 2.0**970 - 2 * d
    s = d / 2
    charges = (
        [-high]
        + [0] * 7
        + [high, b, s, s, s, 0, 0, -sign]
        + [-b, -s, -s, -s, sign, 0, 0, 0]
    )
    _check_unit_charge_means(device, charges)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("units", [0, 1, -1, 2])
def test_charge_restoration_after_cancellation(device, sign, units):
    """The leading part alone overflows when restored before cancellation."""
    high = sign * np.finfo(float).max
    gap = sign * 2.0**971
    tiny = sign * units * np.finfo(float).smallest_subnormal
    charges = (
        [-high]
        + [0] * 7
        + [high, gap, -gap / 2, -gap / 2, tiny, 0, 0, 0]
        + [-tiny]
        + [0] * 7
    )
    _check_unit_charge_means(device, charges)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("divisor,pair", [(1, 1e308), (2, 1.5e308)])
def test_charge_restoration_at_midpoint(device, sign, divisor, pair):
    """A subnormal lost during scaling determines the final rounding sign."""
    high = sign * np.finfo(float).max / divisor
    gap = sign * 2.0**969 / divisor
    tiny = sign * np.finfo(float).smallest_subnormal
    charges = (
        [-high]
        + [0] * 7
        + [high, gap, -tiny, gap, sign * pair, -sign * pair, 0, 0]
        + [-gap, -gap, tiny]
        + [0] * 5
    )
    _check_unit_charge_means(device, charges)


@pytest.mark.parametrize("sign", [1, -1])
def test_charge_restoration_below_overflow_tie(device, sign):
    """A tiny term arriving after overflow still tips the midpoint down."""
    high = sign * np.finfo(float).max
    gap = sign * 2.0**971
    tiny = sign * np.finfo(float).smallest_subnormal
    charges = (
        [-high]
        + [0] * 7
        + [high, gap, -gap / 2, -tiny, 0, 0, 0, 0]
        + [-gap / 2, tiny]
        + [0] * 6
    )
    _check_unit_charge_means(device, charges)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    "pair,units,cancel_last",
    [
        (1.5e308, 0, False),
        (1.5e308, 1, False),
        (1.5e308, -1, False),
        (1.5e308, 2, False),
        (1.5e308, 1, True),
        (1.7e308, 1, False),
        (1.7e308, 1, True),
        (1.7e308, 2, True),
    ],
)
def test_charge_cancelled_pair_at_midpoint(
    device, sign, pair, units, cancel_last
):
    """Keep a tie breaker after local cancellation with and without scaling."""
    high = sign * 2.0**1021
    midpoint = sign * 2.0**968
    correction = sign * 2.0**915
    tiny = sign * units * np.finfo(float).smallest_subnormal
    # The corrections cancel exactly but can leave the midpoint spread
    # over two terms. Only the larger pair triggers overflow recovery.
    middle = [high, midpoint, sign * pair, -sign * pair, tiny, 0]
    position = 5 if cancel_last else 2
    middle[position:position] = [correction, -correction]
    charges = [-high] + [0] * 7 + middle + [-midpoint, -tiny] + [0] * 6
    _check_unit_charge_means(device, charges)


@pytest.mark.parametrize("units", [3, 9, -3, -9])
@pytest.mark.parametrize("position", [0, 2, 4])
def test_charge_overflow_residual(device, units, position):
    """Three or nine subnormal charge units divided by six round to even."""
    high = 1e308
    small = units * np.finfo(float).smallest_subnormal
    middle = [high, high, -high, -high, 0]
    middle.insert(position, small)
    charges = [-high, 0, 0, 0, 0, 0] + middle + [high, -small, 0, 0, 0, 0]
    _check_unit_charge_means(device, charges)


@pytest.mark.parametrize("path", ["direct", "nucleation"])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    "exponent,small,cancel",
    [(161, 1.0, True), (1021, 1e250, True), (1021, 2.0**861, False)],
)
def test_charge_cancelled_slots(device, path, sign, exponent, small, cancel):
    """Two exact cancellations leave room for the next pair of scales."""
    high = 2.0**exponent
    low = 2.0 ** (exponent - 53)
    next_high = 2.0 ** (exponent - 107)
    last = -next_high if cancel else small
    middle = [high, low, -high, -low, next_high, small, last, 0]
    # Use a neutral box for the cancelling pair. For the rounding case,
    # keep a large net so the independent product bound permits a commit.
    first = -high if cancel else 0.0
    source = np.array([first] + [0] * 7 + middle + [high, -small] + [0] * 6)
    source *= sign
    counts, means = _remap_unit_charges(source, 3, device, path)
    expected = [
        float(sum(map(Fraction, row)) / 8) for row in source.reshape(3, 8)
    ]
    np.testing.assert_array_equal(counts[:3], 8)
    np.testing.assert_array_equal(means[:3], expected)


@pytest.mark.parametrize("sign", [1, -1])
def test_charge_cancelled_slots_keep_residual(device, sign):
    """Freeing opposite leading terms must preserve an occupied third slot."""
    high, low = 2.0**161, 2.0**108
    middle = [high, low, 1.0, -high, -low, 0, 0, 0]
    charges = [-high] + [0] * 7 + middle + [high, -1.0] + [0] * 6
    _check_unit_charge_means(device, np.array(charges) * sign)


@pytest.mark.parametrize("path", ["direct", "nucleation"])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    "high_first,offset", [(True, 0), (True, 4), (False, 0)]
)
def test_charge_final_tail(device, path, sign, high_first, offset):
    """The last correction can survive full or partial cancellation."""
    high = 2.0**161 if high_first else 2.0**162
    low, tail = 2.0**108, 2.0**54
    if high_first:
        middle = [high, low, -high, tail, -low, -tail + offset, 1, 0]
    else:
        middle = [high, tail, -low, low, -high, -tail, 1, 0]
    source = (
        np.array([-high] + [0] * 7 + middle + [high, -1 - offset] + [0] * 6)
        * sign
    )
    counts, means = _remap_unit_charges(source, 3, device, path)
    expected = [
        float(sum(map(Fraction, row)) / 8) for row in source.reshape(3, 8)
    ]
    np.testing.assert_array_equal(counts[:3], 8)
    np.testing.assert_array_equal(means[:3], expected)


@pytest.mark.parametrize("path", ["direct", "nucleation"])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("terms", [8, 10, 12])
@pytest.mark.parametrize(
    "unit,last", [(1.0, 2.0**163), (1.0, 2.0**185), (0.0, 2.0**185)]
)
def test_charge_neutral_order(device, path, sign, terms, unit, last):
    """Check exact cancellation and the result with one unit removed."""
    a, b, c = 2.0**55, 2.0**163, 2.0**111
    middle = {
        8: [-2 * b, -c, c, -a, -1.0, 2 * b, unit, a],
        10: [-b, -b, -c, c, -a, -1.0, b, b, unit, a],
        12: [a, -b, -b, -c, c, -a, -1.0, -a, b, b, unit, a],
    }[terms]
    width = 8 if terms == 8 else 16
    source = np.zeros((3, width))
    source[1, :terms] = middle
    source[2, 0] = last
    source *= sign
    counts, means = _remap_unit_charges(source.ravel(), 3, device, path)
    expected = [sum(map(Fraction, group)) for group in source]
    assert expected[1] == sign * (unit - 1)
    np.testing.assert_array_equal(counts[:3], width)
    assert [Fraction(q) * width for q in means[:3]] == expected


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("position", [1, 15])
@pytest.mark.parametrize("survivors", [1, 3])
@pytest.mark.parametrize("path", ["direct", "nucleation"])
def test_charge_unit_order(device, sign, position, survivors, path):
    """Keep the uncancelled unit in its survivor and the full box ledger."""
    a = 1.5 * 2.0**105
    b = 2.0**105
    c = -1.5 * 2.0**158
    d = 1.75 * 2.0**107
    e = -1.5 * 2.0**53
    charges = [a, b, c, d, e, -a, -b, -e, -c, -d] + [0] * 5
    charges.insert(position, 1.0)
    if survivors == 3:
        # A neutral box can hide loss of the middle survivor's unit.
        charges = [0] * 16 + charges + [-1] + [0] * 15
    source = np.array(charges) * sign
    counts, means = _remap_unit_charges(source, survivors, device, path)

    expected = [sum(map(Fraction, row)) for row in source.reshape(-1, 16)]
    np.testing.assert_array_equal(counts[:survivors], 16)
    inventory = [
        Fraction(n) * Fraction(q) for n, q in zip(counts, means, strict=True)
    ]
    assert inventory[:survivors] == expected
    assert sum(inventory) == sum(expected)


def _remap_unit_charges(source, survivors, device, path):
    """Remap unit donors in increasing mass order on either entry point."""
    size = len(source)
    state, process = _boundary_pulse([1] * size, [0] * size, survivors)
    state.particles.masses[0] *= np.arange(1, size + 1)[:, None]
    state.particles.charge[0] = source
    if path == "direct":
        return _direct_charge_remap(state.particles, survivors, device)
    particles = _advance(state, process, device).particles
    return particles.population[0], particles.charge[0]


def _direct_charge_remap(particles, survivors, device):
    """Return committed counts and mean charges before any births."""
    size = particles.population.shape[1]
    release = size - survivors
    if device is None:
        from particula.particles.exhaustion import (
            ExhaustionControls,
            apply_resampling,
            plan_resampling,
            resolve_exhaustion,
        )
        from particula.particles.tests.exhaustion_test import _inputs

        policy = resolve_exhaustion(
            _inputs([release], [0], [size - 1], [[-1] * size]),
            ExhaustionControls(),
        )
        apply_resampling(particles, plan_resampling(particles, policy))
        return particles.population[0], particles.charge[0]

    from particula.gpu.kernels.exhaustion import resampling_step_gpu
    from particula.gpu.kernels.tests.exhaustion_test import _custom_state

    resident, requests, buffers = _custom_state(
        particles.masses,
        particles.population,
        particles.charge,
        particles.density,
        np.array([release], dtype=np.int32),
        device=device,
    )
    resampling_step_gpu(resident, requests, buffers)
    return resident.population.numpy()[0], resident.charge.numpy()[0]


def _check_unit_charge_means(device, charges):
    """Compare all three survivor means with exact sums of unit donors."""
    size = len(charges)
    width = size // 3
    state, process = _boundary_pulse([1] * size, [0] * size, 3)
    state.particles.masses[0] *= np.arange(1, size + 1)[:, None]
    state.particles.charge[0] = charges
    result = _advance(state, process, device)
    expected = [
        float(sum(map(Fraction, charges[i : i + width])) / width)
        for i in range(0, size, width)
    ]
    np.testing.assert_array_equal(result.particles.population[0, :3], width)
    np.testing.assert_array_equal(result.particles.charge[0, :3], expected)


@pytest.mark.parametrize("d", [2.0**-27, 2.0**-52])
def test_cancelling_charge_products(device, d):
    """Opposite local product residuals matter even with a neutral box."""
    weights = [1 - d, 1, d] * 2
    charges = [1 + d, -1, 0, -1 - d, 1, 0]
    state, process = _boundary_pulse(weights, charges, 2)
    state.particles.masses[0] *= np.arange(1, 7)[:, None]
    state.particles.charge[0] = charges
    result = _advance(state, process, device)
    # Each interval covers three whole donors. (1-d)(1+d) - 1 = -d².
    counts = result.particles.population[0, :2]
    np.testing.assert_array_equal(counts, 2)
    expected = [-d * d, d * d]
    np.testing.assert_array_equal(
        counts * result.fields["lab.net"][0, :2], expected
    )
    np.testing.assert_array_equal(
        counts * result.particles.charge[0, :2], expected
    )


@pytest.mark.parametrize("unit_charge", [True, False])
@pytest.mark.parametrize("reverse", [False, True])
def test_signed_overlap_products(device, unit_charge, reverse):
    """A zero box net must not hide a half-unit in any survivor."""
    q = 2**55
    if unit_charge:
        group = [0.5, q // 2, q // 2, q - 4, 3.5]
        tags = [0, 1, -1, 0, 0]
    else:
        group = [0.5, q, q - 4, 3.5]
        tags = [-2 * q, 1, 0, 0]
    weights = group * 2
    tags += [-value for value in tags]
    if reverse:
        # The corrected overlap now ends a donor instead of a target.
        weights.reverse()
        tags.reverse()
    state, process = _boundary_pulse(weights, tags, survivors=4)
    state.particles.masses[0] *= np.arange(1, len(weights) + 1)[:, None]
    state.particles.charge[0] = tags
    result = _advance(state, process, device)

    # Intersect exact donor prefixes with the four equal count intervals.
    expected = []
    for target in range(4):
        start = Fraction(0)
        total = Fraction(0)
        for count, tag in zip(weights, tags, strict=True):
            stop = start + Fraction(count)
            left = max(start, target * q)
            right = min(stop, (target + 1) * q)
            total += max(right - left, 0) * tag
            start = stop
        expected.append(float(total))
    assert sum(expected) == 0 and all(abs(v) == 0.5 for v in expected)
    p = result.particles
    counts = p.population[0, :4]
    np.testing.assert_array_equal(counts, q)
    np.testing.assert_array_equal(counts * p.charge[0, :4], expected)
    np.testing.assert_array_equal(
        counts * result.fields["lab.net"][0, :4], expected
    )


def test_repeated_split_corrections(device):
    """Fourteen intersections plus six residuals exceed the old 2N space."""
    q = 2**55
    weights = [0.5] + [q] * 7
    tags = [-2 * q, 1] + [0] * 6
    state, process = _boundary_pulse(weights, tags, survivors=7)
    state.particles.masses[0] *= np.arange(1, 9)[:, None]
    state.particles.charge[0] = tags
    result = _advance(state, process, device)
    p = result.particles
    counts = p.population[0, :7]
    np.testing.assert_array_equal(counts, q)
    expected = [-0.5, 0.5, 0, 0, 0, 0, 0]
    np.testing.assert_array_equal(counts * p.charge[0, :7], expected)
    np.testing.assert_array_equal(
        counts * result.fields["lab.net"][0, :7], expected
    )


def test_complementary_origins_across_dilution(device):
    """Two remaps preserve each survivor's partition and the removal budget."""
    births = 512
    weights = [2] * births + [2**54, 2**54]
    heavy = np.array([0] * births + [1, 1])
    state, process = _net_pulse(weights, heavy, survivors=2)
    state.particles.masses[0, -2:] *= 4
    for name, tags, initial in (
        ("lab.small", 1 - heavy, 0.0),
        ("lab.birth", np.zeros_like(heavy), 1.0),
    ):
        state.fields.add(
            FieldSpec(
                name,
                ("box", "particle"),
                "1",
                particle_policy="additive",
                initial_value=initial,
            ),
            tags[None].astype(float),
        )
    precursor = state.gas.concentration[0, 2]
    pipeline = process | Dilution(DilutionStrategy(np.log(2.0)))
    result = state
    for pulse, step in enumerate((pipeline, process), start=1):
        result.gas.concentration[0, 2] = precursor
        result = _advance(result, step, device)
        total = sum(result.fields[n] for n in result.fields.particle_names())
        np.testing.assert_allclose(total, 1, rtol=2e-15)
        for name, original, born in (
            ("lab.net", 2**55, 0),
            ("lab.small", 2 * births, 0),
            ("lab.birth", 0, births),
        ):
            ledger = result.fields.inventory_changes(name)
            np.testing.assert_array_equal(ledger["source"], pulse * born)
            removed = ledger["removal"][0]
            np.testing.assert_allclose(
                removed, (original + born) / 2, rtol=2e-15
            )
            remaining = _exact_net(result, name)
            expected = original + pulse * born
            assert (
                abs(remaining + Fraction(removed) - expected)
                <= 2e-15 * expected
            )


def test_product_residual_survives_when_signed_donors_stay_together(device):
    """The first pair has exact net -2**-54 despite rounded products ±1."""
    state, process = _pulse([1 + 2**-27, 1, 1, 6], [1] * 4, initial=1.0)
    state.fields.add(
        FieldSpec(
            "lab.net", ("box", "particle"), "1", particle_policy="additive"
        ),
        np.array([[1 - 2**-27, -1, 0, 0]]),
    )
    before = _exact_net(state)
    assert before == Fraction(-1, 2**54)
    result = _advance(state, process, device)
    assert abs(_exact_net(result) - before) * 10**12 <= abs(before)


@pytest.mark.parametrize(
    "weights,tags",
    [
        ([1] * 4, [1, 2**54, 1, 1]),
        ([1] * 4, [2**54, 1, -(2**54), 0]),
        ([1 + 2**-27, 1, 1, 1 - 2**-27], [1 - 2**-27, -1, 0, 0]),
        (
            [1] * 4,
            [
                1,
                float.fromhex("0x1.e666666666666p-55"),
                -1,
                float.fromhex("0x1.ba5dfe71c1920p-15"),
            ],
        ),
    ],
)
def test_one_survivor_retains_small_terms(device, weights, tags):
    """Round the donor group's net only after collecting small terms."""
    state, process = _net_pulse(weights, tags)
    exact = _exact_net(state)
    result = _advance(state, process, device)
    assert result.particles.population[0, 0] == 4
    np.testing.assert_array_equal(
        result.fields["lab.net"][0], [float(exact / 4), 0, 0, 0]
    )


@pytest.mark.parametrize(
    "powers", [(40, 20), (108, 54), (120, 60), (200, 100), (180, 120, 60)]
)
def test_opposite_survivors_preserve_local_inventories(device, powers):
    """A zero box net must not hide either survivor losing its unit tag."""
    terms = [2.0**power for power in powers]
    group = terms + [1.0] + [-term for term in terms]
    group.extend([0.0] * (8 - len(group)))
    # Opposite tags cancel pairwise in slot order. Sorting by mass puts
    # the even slots in the first survivor and the odd slots in the second.
    tags = np.array([tag for term in group for tag in (term, -term)])
    state, process = _net_pulse(np.ones(16), tags, survivors=2)
    order = np.arange(16).reshape(8, 2).T
    state.particles.masses[0, order.ravel()] = (
        np.arange(1, 17)[:, None] * 2.0**-70
    )
    expected = [sum(map(Fraction, tags[rows])) for rows in order]
    assert expected == [1, -1]
    if device is not None and len(powers) == 3:
        # A fourth separated scale exceeds Warp's local accumulator.
        _assert_atomic_rejection(state, process, device)
        return
    result = _advance(state, process, device)
    np.testing.assert_array_equal(result.particles.population[0, :2], [8, 8])
    np.testing.assert_array_equal(
        result.fields["lab.net"][0, :2], [0.125, -0.125]
    )
    np.testing.assert_array_equal(result.fields["lab.net"][0, 2:], 0)


@pytest.mark.parametrize("large", [1e14, 1e18])
def test_opposite_survivors_reject_underflowing_means(device, large):
    """Subnormal or zero means can lose both inventories at zero net."""
    state, process = _net_pulse(
        [1, large, 1, large], [1e-307, 0, -1e-307, 0], survivors=2
    )
    assert _exact_net(state) == 0
    _assert_atomic_rejection(state, process, device)


@pytest.mark.parametrize("scale", [0.99, 1.0])
def test_signed_net_at_relative_limit(device, scale):
    """Two survivors lose x, an error hidden by rounding each net first."""
    x = float.fromhex("0x1.e666666666666p-55") * scale
    y = float.fromhex("0x1.ba5dfe71c0000p-15")
    state, process = _net_pulse([1] * 4, [1, x, -1, y], survivors=2)
    before = Fraction(x) + Fraction(y)
    # The first pair rounds to 1. The second sums exactly to -1 + y.
    assert abs((x + y) - y) <= 1e-12 * (x + y)
    if Fraction(x) * 10**12 > before:
        _assert_atomic_rejection(state, process, device)
        return
    result = _advance(state, process, device)
    assert abs(_exact_net(result) - before) * 10**12 <= before


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)],
    indirect=True,
)
def test_warp_long_mean_retains_unit_donors(device):
    """Small terms following a large donor contribute to the survivor."""
    size = 32768
    tags = np.ones(size)
    tags[0] = 2**54
    state, process = _net_pulse(np.ones(size), tags)
    result = _advance(state, process, device)
    assert result.particles.population[0, 0] == size
    assert result.fields["lab.net"][0, 0] == float(
        Fraction(2**54 + size - 1, size)
    )
    np.testing.assert_array_equal(result.fields["lab.net"][0, 1:], 0)


def _last_group_pulse(tags):
    """Rounding equal counts leaves a slightly larger final overlap group."""
    size = len(tags)
    state, process = _pulse(np.ones(size))
    state.particles.masses[:] = [1e-21, 0, 0]
    state.fields.add(
        FieldSpec(
            "lab.net", ("box", "particle"), "1", particle_policy="additive"
        ),
        tags[None, :],
    )
    count = Fraction(size / (size - 1))
    weight = size - (size - 2) * count
    assert (weight - count) * 10**12 > count
    return state, process, count, weight


@pytest.mark.parametrize("size,delta", [(12000, -1e-13), (30000, 1e-13)])
def test_nearly_constant_last_group(device, size, delta):
    """A near-constant mean stays within its donors at equal slot counts."""
    tags = np.ones(size)
    tags[-1] += delta
    state, process, count, weight = _last_group_pulse(tags)
    before = _exact_net(state)
    expected = float((weight - 1 + Fraction(tags[-1])) / weight)
    result = _advance(state, process, device)
    np.testing.assert_array_equal(
        result.particles.population[0, :-1], float(count)
    )
    values = result.fields["lab.net"][0]
    np.testing.assert_array_equal(values[:-2], 1)
    assert min(1, tags[-1]) <= values[-2] <= max(1, tags[-1])
    np.testing.assert_allclose(values[-2], expected, rtol=4e-16, atol=0)
    assert values[-1] == 0
    assert abs(_exact_net(result) - before) * 10**12 <= before


def test_dominant_last_group_still_checks_represented_net(device):
    """The last group's weight cannot replace its count in the box budget."""
    tags = np.zeros(30000)
    tags[-2:] = [1, 1 + 1e-13]
    state, process, count, weight = _last_group_pulse(tags)
    # Even the largest admissible final mean loses too much inventory.
    loss = weight - 1 + Fraction(tags[-1]) * (1 - count)
    assert loss * 10**12 > _exact_net(state)
    _assert_atomic_rejection(state, process, device)


@pytest.mark.parametrize("dominant", [0, -1])
def test_long_sweep_without_tracers(device, dominant):
    """A donor spanning almost all targets preserves mass in either order."""
    _check_long_sweep(device, dominant, 1e-21, 0.0)


@pytest.mark.warp
@pytest.mark.parametrize(
    "mass,charge", [(1e-18, 0.0), (1e-21, 1.0), (1e-21, -1.0)]
)
def test_warp_long_sweep_diagnostics(mass, charge):
    """Repeated additions must not trigger false mass or charge failures."""
    pytest.importorskip("warp")
    _check_long_sweep("cpu", 0, mass, charge)


def _check_long_sweep(device, dominant, mass, charge):
    size = 65536
    counts = np.ones(size)
    counts[dominant] = 2e10
    state, process = _pulse(counts)
    state.particles.masses[:] = [mass, 0, 0]
    state.particles.charge[:] = charge
    result = _advance(state, process, device)
    # The final slot is the newborn. All original mass is in the survivors.
    weights = result.particles.population[0, :-1]
    masses = result.particles.masses[0, :-1, 0]
    expected = 2e10 + size - 1
    assert result.particles.population[0, -1] == 1
    np.testing.assert_allclose(fsum(weights), expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        fsum(weights * masses), expected * mass, rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        fsum(weights * result.particles.charge[0, :-1]),
        expected * charge,
        rtol=1e-12,
        atol=0,
    )
