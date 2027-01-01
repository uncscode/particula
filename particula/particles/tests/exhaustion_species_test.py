"""Local species inventories through native and prepared slot exhaustion."""

from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from math import isfinite, nextafter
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


def _remap(device, weights, masses, release, overflow):
    """Run direct exhaustion and verify rollback for a rejected source."""
    outcome = (
        pytest.raises(ValueError, match="resampling")
        if overflow
        else nullcontext()
    )
    source = ParticleData(
        masses=masses[None, :, None].copy(),
        population=np.array([weights], dtype=float),
        charge=np.zeros((1, len(weights))),
        density=np.array([1e307]),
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
    if overflow:
        np.testing.assert_array_equal(result[0, :, 0], masses)
        np.testing.assert_array_equal(population[0], weights)
    return result[0, :, 0], population[0]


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
