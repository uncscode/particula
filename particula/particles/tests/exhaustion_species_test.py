"""Local species inventories through native and prepared slot exhaustion."""

from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from math import isfinite, ldexp, nextafter, ulp
from warnings import catch_warnings, simplefilter

import numpy as np
import pytest
from particula.dynamics.tests.nucleation_tracers_test import (
    _advance,
    _net_pulse,
)
from particula.particles import ParticleData
from particula.particles.exhaustion import (
    ExhaustionControls,
    apply_resampling,
    plan_resampling,
    resolve_exhaustion,
)
from particula.particles.tests.exhaustion_test import _inputs
from particula.util.constants import AVOGADRO_NUMBER


@pytest.fixture(
    params=[None, "cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]
)
def device(request):
    """Run native even when Warp or CUDA is unavailable."""
    device = request.param
    if device is not None:
        wp = pytest.importorskip("warp")
        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
    return device


def _remap(device, weights, masses, release, overflow, density=(1e307,)):
    """Run direct exhaustion and verify rollback for a rejected source."""
    outcome = (
        pytest.raises(ValueError, match="resampling")
        if overflow
        else nullcontext()
    )
    source = ParticleData(
        masses=masses.reshape(1, len(weights), -1).copy(),
        population=np.array([weights], dtype=float),
        charge=np.zeros((1, len(weights))),
        density=np.array(density),
        volume=np.ones(1),
        distribution_type="particle_resolved",
    )
    if device is None:
        policy = resolve_exhaustion(
            _inputs([release], [0], [release], [[-1] * len(weights)]),
            ExhaustionControls(),
        )
        with outcome:
            apply_resampling(source, plan_resampling(source, policy))
        result, population = source.masses, source.population
    else:
        from particula.gpu.kernels.exhaustion import resampling_step_gpu
        from particula.gpu.kernels.tests.exhaustion_test import _custom_state

        particles, requests, buffers = _custom_state(
            source.masses,
            source.population,
            source.charge,
            source.density,
            np.array([release], dtype=np.int32),
            device=device,
        )
        with outcome:
            resampling_step_gpu(particles, requests, buffers)
        result, population = (
            particles.masses.numpy(),
            particles.population.numpy(),
        )
    result = result.reshape(masses.shape)
    if overflow:
        np.testing.assert_array_equal(result, masses)
        np.testing.assert_array_equal(population[0], weights)
    return result, population[0]


@pytest.mark.parametrize(
    "weights,values",
    [
        # The exact total is float64 max. Its nearest mean overflows on
        # multiplication by three.
        ([1, 2], ["0x1.3ffffffffffffp+1023", "0x1.8p+1021"]),
        # A total 15/32 of a spacing below max rounds up before division.
        ([1, 1, 1], ["0x1.1p+970", "0x1p+1022", "0x1.7fffffffffffep+1023"]),
        # Exact reweighting at max and an unrepresentable numerator.
        ([1, 1], ["0x1.fffffffffffffp+1022"] * 2),
        ([1, 1, 1], ["0x1.8p+1022"] * 3),
    ],
)
def test_survivor_mass_range(device, weights, values):
    """Keep the closest mean with a finite product, or reject true overflow."""
    masses = np.array(list(map(float.fromhex, values)))
    total = sum(w * Fraction(m) for w, m in zip(weights, masses, strict=True))
    count = sum(weights)
    release = len(weights) - 1
    overflow = total > np.finfo(float).max
    result, population = _remap(device, weights, masses, release, overflow)
    if overflow:
        return
    expected = float(total / count)
    if not isfinite(expected * count):
        expected = nextafter(expected, 0.0)
    assert isfinite(expected * count)
    np.testing.assert_array_equal(population, [count] + [0] * release)
    np.testing.assert_array_equal(result, [expected] + [0] * release)


def test_native_rounded_products_overflow():
    """The products round up, but their exact sum still fits in binary64."""
    weights = [9.0, 7.0, 0.7]
    values = [
        "0x1.d85f252a5f510p+1017",
        "0x1.80d3f11a45dc4p+1020",
        "0x1.36fec64f9431dp+1022",
    ]
    masses = np.array(list(map(float.fromhex, values)))
    total = sum(
        Fraction(w) * Fraction(m) for w, m in zip(weights, masses, strict=True)
    )
    assert total < np.finfo(float).max
    assert float(total) == np.finfo(float).max
    count = float(sum(map(Fraction, weights)))
    result, population = _remap(None, weights, masses, 2, False)
    np.testing.assert_array_equal(population, [count, 0, 0])
    np.testing.assert_array_equal(
        result, [float(total / Fraction(count)), 0, 0]
    )


@pytest.mark.parametrize("divisor", [31, 243])
def test_subunit_maximum_mass(device, divisor):
    """Product rounding must not push a representable mean to infinity."""
    count = 1 / divisor
    first = count / 3
    weights = [first, count - first]
    if divisor == 243:
        weights = [count / 5, first, count - count / 5 - first]
    maximum = np.finfo(float).max
    total = sum(map(Fraction, weights)) * Fraction(maximum)
    assert float(total / Fraction(count)) == maximum
    release = len(weights) - 1
    result, population = _remap(
        device, weights, np.full(len(weights), maximum), release, False
    )
    np.testing.assert_array_equal(population, [count] + [0] * release)
    np.testing.assert_array_equal(result, [maximum] + [0] * release)


@pytest.mark.parametrize(
    "weights,steps",
    [
        ([1 / 7, 1 / 21, 1 / 21, float.fromhex("0x1.861861861861ap-5")], 2),
        ([1 / 7, 1 / 21, 1 / 21, float.fromhex("0x1.861861861861ap-5")], 1),
        ([1 / 11, 1 / 33, float.fromhex("0x1.f07c1f07c1f09p-5")], 1),
    ],
)
def test_mixed_last_survivor_mean(device, weights, steps):
    """One donor below the maximum can offset the final excess count."""
    maximum = float(np.finfo(float).max)
    masses = np.full(len(weights), maximum)
    masses[0] = 1e300
    for _ in range(steps):
        masses[1] = nextafter(masses[1], 0.0)
    count = weights[0]
    assert float(sum(map(Fraction, weights)) / 2) == count
    mean = sum(
        Fraction(w) * Fraction(m)
        for w, m in zip(weights[1:], masses[1:], strict=True)
    ) / Fraction(count)
    try:
        expected = float(mean)
    except OverflowError:
        _remap(device, weights, masses, len(weights) - 2, True)
        return
    assert expected == maximum
    result, population = _remap(
        device, weights, masses, len(weights) - 2, False
    )
    np.testing.assert_array_equal(population[:2], count)
    assert result[1] == expected


@pytest.mark.parametrize("bits,overflow", [(10, False), (14, True)])
def test_split_donor_at_overflow_midpoint(device, bits, overflow):
    """The low part of a split weight decides which side of the tie wins."""
    count = 1 / 11
    weights = [
        bits * 2**-63,
        count - ulp(count),
        1 / 33 + ulp(count),
        float.fromhex("0x1.f07c1f07c1f09p-5"),
    ]
    maximum = float(np.finfo(float).max)
    masses = np.array([1e299, 1e300, nextafter(maximum, 0.0), maximum])
    remaining = sum(map(Fraction, weights[:3])) - Fraction(count)
    assert float(remaining) == 1 / 33
    mean = (
        remaining * Fraction(masses[2])
        + Fraction(weights[3]) * Fraction(maximum)
    ) / Fraction(count)
    assert (mean >= Fraction(maximum) + 2**970) == overflow
    result, _ = _remap(device, weights, masses, 2, overflow)
    if not overflow:
        assert result[1] == float(mean)


@pytest.mark.parametrize(
    "weights,steps,side",
    [
        ([1 / 9, 2 / 3], 0, 1),
        ([1 / 19, 11 / 19], 0, 1),
        ([0.25, 0.25], 0, -1),
        ([1 / 3, 1 / 3], 0, -1),
        ([0.25 - 2**-54, 0.25 + 2**-53], 1, 0),
        ([0.25 - 2**-54, 0.25 + 2**-53], 2, -1),
    ],
)
def test_finite_division_near_overflow(device, weights, steps, side):
    """Identical rounded quotients can lie on either side of the true limit."""
    maximum = float(np.finfo(float).max)
    masses = np.array([maximum - steps * ulp(maximum), maximum])
    count = float(sum(map(Fraction, weights)))
    rounded = sum(weights * masses) / count
    assert rounded in (maximum, nextafter(maximum, 0.0))
    mean = sum(
        Fraction(w) * Fraction(m) for w, m in zip(weights, masses, strict=True)
    ) / Fraction(count)
    gap = mean - (2**1024 - 2**970)
    assert (gap > 0) - (gap < 0) == side
    result, population = _remap(device, weights, masses, 1, side >= 0)
    if side < 0:
        np.testing.assert_array_equal(population, [count, 0])
        np.testing.assert_array_equal(result, [rounded, 0])


@pytest.mark.parametrize("donors", [47, 1025])
def test_wide_mass_range_with_finite_mean(device, donors):
    """Small products across many exponents must not exhaust the comparison."""
    maximum = float(np.finfo(float).max)
    weights = [0.25] + [
        ldexp(1 + (k * 0.6180339887498949) % 1, -12 - (k * 7) % 24)
        for k in range(1, donors)
    ]
    masses = np.array(
        [maximum]
        + [
            ldexp(1 + (k * 0.41421356237309515) % 1, 1023 - (k * 101) % 1000)
            for k in range(1, donors)
        ]
    )
    count = float(sum(map(Fraction, weights)))
    mean = sum(
        Fraction(w) * Fraction(m) for w, m in zip(weights, masses, strict=True)
    ) / Fraction(count)
    assert maximum / 2 < mean < maximum
    result, population = _remap(device, weights, masses, donors - 1, False)
    assert population[0] == count
    assert abs(result[0] - float(mean)) <= ulp(float(mean))
    np.testing.assert_array_equal(result[1:], 0)
    np.testing.assert_array_equal(population[1:], 0)


@pytest.mark.parametrize("tiny", [False, True])
@pytest.mark.parametrize("overflow", [False, True])
def test_last_mass_after_deep_cancellation(device, overflow, tiny):
    """One step in the smallest count flips a gap below three-part precision."""
    weights = list(
        map(
            float.fromhex,
            [
                "0x1.ffffffffffffep-19",
                "0x1.0000000000002p-2",
                "0x1.fffdffffffffdp-3",
                "0x1.8000000003fffp-123",
                "0x1.8000000003fffp-70",
            ],
        )
    )
    if overflow:
        weights[3] = nextafter(weights[3], 1.0)
    maximum = float(np.finfo(float).max)
    masses = np.full(5, maximum)
    masses[0] = nextafter(maximum, 0.0)
    if tiny:
        # After scaling by 2^-64 one product rounds to zero and the
        # other loses bits from its residual. Both counts remain positive.
        factor = nextafter(1.0, 2.0)
        weights.extend([2.0**-700, ldexp(factor, -700)])
        masses = np.append(masses, [2.0**-350, ldexp(factor, -240)])
    count = float(sum(map(Fraction, weights)))
    assert count == 0.5
    mean = sum(
        Fraction(w) * Fraction(m) for w, m in zip(weights, masses, strict=True)
    ) / Fraction(count)
    assert (mean > 2**1024 - 2**970) == overflow
    release = len(weights) - 1
    result, population = _remap(
        device,
        weights,
        masses,
        release,
        overflow,
        density=(1000.0,) if tiny else (1e307,),
    )
    if not overflow:
        assert float(mean) == maximum
        np.testing.assert_array_equal(result, [maximum] + [0] * release)
        np.testing.assert_array_equal(population, [count] + [0] * release)


def test_last_survivor_mean_overflow(device):
    """Rounding one third down leaves too much mass for the last target."""
    maximum = np.finfo(float).max
    count = Fraction(1 / 3)
    with pytest.raises(OverflowError):
        float((1 - 2 * count) * Fraction(maximum) / count)
    masses = np.array([1e-10, 1e-10, maximum, maximum])
    _remap(device, [0.25] * 4, masses, 1, True)


def test_box_range_adjustment_is_species_local(device):
    """Only the first species overflows when the two groups recombine."""
    values = ["0x1.1p+969", "0x1p+1021", "0x1.7fffffffffffep+1022"]
    group = list(map(float.fromhex, values))
    inventory = sum(map(Fraction, group))
    assert 2 * inventory < np.finfo(float).max
    masses = np.array([[x, y] for y in (0, 1e200) for x in group])
    result, population = _remap(
        device, [1] * 6, masses, 4, False, density=(1e307, 1e198)
    )
    np.testing.assert_array_equal(population, [3, 3, 0, 0, 0, 0])
    np.testing.assert_array_equal(result[:, 1], [0, 1e200, 0, 0, 0, 0])
    represented = result[:, 0] * population
    assert np.isfinite(represented.sum())
    np.testing.assert_allclose(represented[:2], float(inventory), rtol=1e-15)


@pytest.mark.parametrize(
    "weights,values,kept",
    [
        # Exact inventories sit 1/8 and 1/16 spacing below the maximum.
        (
            [3, 1, 1],
            [
                "0x1.a000000000001p+1020",
                "0x1.3fffffffffffep+1021",
                "0x1.13fffffffffffp+1023",
            ],
            2,
        ),
        (
            [1, 3, 2, 3, 3, 1],
            [
                "0x1.54e4cef2def8bp+1019",
                "0x1.ad3d675570482p+1019",
                "0x1.ce8b4e031637ap+1019",
                "0x1.d3ea772f76ea6p+1019",
                "0x1.48786462d887cp+1020",
                "0x1.1af753e4e57a2p+1022",
            ],
            2,
        ),
        # Exact maximum. Reducing the largest mean one step is insufficient.
        (
            [1] * 6,
            [
                "0x1.a4ca65f95b7d5p+1020",
                "0x1.bbd00ceaa238fp+1020",
                "0x1.319de4a6ab58cp+1021",
                "0x1.6eae43e50e727p+1021",
                "0x1.9a8706fd27851p+1021",
                "0x1.0a6fcb828fea3p+1022",
            ],
            3,
        ),
        # Each target fits, but the source species total does not.
        ([1, 1, 1], [(7e307).hex()] * 3, 2),
    ],
)
def test_survivor_aggregate_range(device, weights, values, kept):
    """The whole box and each survivor must have representable inventories."""
    masses = np.array(list(map(float.fromhex, values)))
    total = sum(w * Fraction(m) for w, m in zip(weights, masses, strict=True))
    overflow = total > np.finfo(float).max
    result, population = _remap(
        device, weights, masses, len(weights) - kept, overflow
    )
    if overflow:
        return
    count = Fraction(sum(weights), kept)
    np.testing.assert_array_equal(population[:kept], float(count))
    represented = result * population
    assert np.isfinite(represented.sum())
    # Input masses are in volume order. Intersect each donor with each
    # target's interval independently of the production sweep.
    for target in range(kept):
        left = target * count
        right = left + count
        expected = Fraction(0)
        start = 0
        for w, m in zip(weights, masses, strict=True):
            overlap = max(0, min(start + w, right) - max(start, left))
            expected += overlap * Fraction(m)
            start += w
        assert (
            abs(Fraction(represented[target]) - expected) * 10**15 <= expected
        )


@pytest.mark.parametrize("action", ["default", "error"])
def test_nonfinite_species_ledgers_reject_before_writes(action):
    """Neither a detached proposal nor matching infinities may pass."""
    particles = ParticleData(
        masses=np.full((1, 3, 1), 1e307),
        population=np.ones((1, 3)),
        charge=np.zeros((1, 3)),
        density=np.array([1e307]),
        volume=np.ones(1),
        distribution_type="particle_resolved",
    )
    policy = resolve_exhaustion(
        _inputs([1], [0], [2], [[-1] * 3]), ExhaustionControls()
    )
    plan = plan_resampling(particles, policy)
    box = replace(
        plan.box_plans[0], replacement_masses=((np.float64(7e307),),) * 2
    )
    with catch_warnings(record=True) as caught:
        simplefilter(action, RuntimeWarning)
        for mass in (1e307, 7e307):
            particles.masses.fill(mass)
            proposal = replace(box, source_masses=((np.float64(mass),),) * 3)
            with pytest.raises(
                ValueError, match="resampling mass must be finite"
            ):
                apply_resampling(
                    particles, replace(plan, box_plans=(proposal,))
                )
            np.testing.assert_array_equal(particles.masses, mass)
            np.testing.assert_array_equal(particles.population, 1)
        with pytest.raises(ValueError, match="resampling mass must be finite"):
            plan_resampling(particles, policy)
        np.testing.assert_array_equal(particles.masses, 7e307)
        np.testing.assert_array_equal(particles.population, 1)
    assert not caught


@pytest.mark.parametrize("reverse", [False, True])
def test_survivor_species_inventory(device, reverse):
    """Small donors survive both the initial grouping and a later split."""
    # Two equal-count groups in volume order. Each dominant donor precedes
    # many contributions below half a spacing of one species' running sum.
    small = 1023
    count = 10**9 + small / 2
    weights = np.array(([1e9] + [0.5] * small) * 2)
    trace = 0.2 / AVOGADRO_NUMBER
    masses = np.empty((len(weights), 3))
    masses[0] = [0, 0, 6e-18]
    masses[1 : small + 1] = [9e-18, 0, trace]
    masses[small + 1] = [0, 6e-18, 3.35e-11]
    masses[small + 2 :] = [6e-11, trace, 0]
    expected = np.array(
        [
            [
                10**9 * Fraction(big) + Fraction(small, 2) * Fraction(tiny)
                for big, tiny in zip(group[0], group[1], strict=True)
            ]
            for group in np.split(masses, 2)
        ]
    )
    if reverse:
        weights, masses = weights[::-1], masses[::-1]
    # Species 2 and its additive copy get no mass from births.
    state, process = _net_pulse(weights, masses[:, 2], survivors=2)
    state.particles.masses[0] = masses
    precursor = state.gas.concentration[0, 2]
    for pulse in range(2):
        if pulse:
            # The 2 * small unit births sort first. Each has one A and
            # two B molecules, with equal mass in the two species. The
            # first survivor now contributes half the birth count to the
            # second survivor.
            moved = expected[0] * (small / Fraction(count))
            expected[0] -= moved
            expected[0, :2] += 2 * small * Fraction(trace)
            expected[1] += moved
            count += small
        state.gas.concentration[0, 2] = precursor
        state = _advance(state, process, device)
        inventory = expected.astype(float)
        np.testing.assert_array_equal(state.particles.population[0, :2], count)
        np.testing.assert_allclose(
            count * state.particles.masses[0, :2], inventory, rtol=1e-15, atol=0
        )
        np.testing.assert_allclose(
            count * state.fields["lab.net"][0, :2],
            inventory[:, 2],
            rtol=1e-15,
            atol=0,
        )
