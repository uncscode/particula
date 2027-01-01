"""Local species inventories through native and prepared slot exhaustion."""

from contextlib import nullcontext
from fractions import Fraction
from math import isfinite, nextafter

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
        return
    expected = float(total / count)
    if not isfinite(expected * count):
        expected = nextafter(expected, 0.0)
    assert isfinite(expected * count)
    np.testing.assert_array_equal(population[0], [count] + [0] * release)
    np.testing.assert_array_equal(result[0, :, 0], [expected] + [0] * release)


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
