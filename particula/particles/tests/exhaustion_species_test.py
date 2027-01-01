"""Local species inventories through native and prepared slot exhaustion."""

from fractions import Fraction

import numpy as np
import pytest
from particula.dynamics.tests.nucleation_tracers_test import (
    _advance,
    _net_pulse,
)
from particula.util.constants import AVOGADRO_NUMBER


@pytest.mark.parametrize(
    "device", [None, "cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_survivor_species_inventory(device, reverse):
    """Small donors survive both the initial grouping and a later split."""
    if device is not None:
        wp = pytest.importorskip("warp")
        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")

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
