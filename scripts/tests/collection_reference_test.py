"""Manufactured checks for the deterministic collection reference.

Acceptance on the monomer trajectory at 0.25, 0.5 and 1 s:
* Relative inventory residuals below 2e-13 (initial scales).
* Absolute errors below 5e-4 in N/N0 and rain mass fraction on the
  aligned 32-pivot grid at dt=1/2048 s. Overflow fraction below 1e-8.
* Decreasing errors as time and mass resolution improve separately.

These bounds cover this control only. No weather law or particle sampling
is tested. Near zero all fraction comparisons are absolute.
"""

from itertools import product
from typing import Any

import numpy as np
import pytest
from scripts.bulk_cloud.collection_reference import Snapshot, solve_collection


def test_ordered_pair_derivative() -> None:
    """Sum ordered pairs independently on an additive grid, including i=j."""
    grid = np.arange(1.0, 7.0)
    bins = np.array([0.5, 2.0, 1.0, 0.0, 0.0, 0.0])
    kernel = np.add.outer(grid, grid) / 8
    (state,) = solve_collection(
        grid, bins, kernel, cutoff_kg=3, times_s=[0], max_step_s=1
    )
    expected = np.zeros_like(bins)
    for a, b in product(range(1, 4), repeat=2):
        rate = (a + b) * bins[a - 1] * bins[b - 1] / 16
        expected[a - 1] -= rate
        expected[b - 1] -= rate
        expected[a + b - 1] += rate
    np.testing.assert_array_equal(state.d_bins_dt, expected)
    assert state.rates.events == -expected.sum()
    assert expected @ grid == 0
    assert state.steps == 0
    assert not any(state.integral)


def test_nonuniform_split_and_cutoff() -> None:
    """A single 1+2 birth splits between 2 and 6 with weights 3/4, 1/4."""
    kernel = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]

    def run(cutoff: float) -> Snapshot:
        return solve_collection(
            [1, 2, 6],
            [1, 1, 0],
            kernel,
            cutoff_kg=cutoff,
            times_s=[0, 0.25],
            max_step_s=1,
        )[-1]

    at = run(3)
    above = run(np.nextafter(3.0, 4.0))
    np.testing.assert_array_equal(at.bins, [0.75, 0.9375, 0.0625])
    np.testing.assert_array_equal(at.bins, above.bins)
    assert at.liquid == above.liquid == 3
    assert at.number == 1.75
    assert at.rain_number == 0.0625
    assert at.rain_liquid == above.rain_liquid == 0.375
    assert at.integral.missed_rain_liquid == 0.375
    assert above.integral.spurious_rain_liquid == 0.375
    assert at.integral.spurious_rain_liquid == 0
    assert above.integral.missed_rain_liquid == 0


def test_overflow_and_donor_limit() -> None:
    """One pivot, two half-depletion steps and an inactive overflow pool."""
    # dn/dt = -2n². The first step at n=1 is 1/4 s, then 1/2 s.
    initial, final = solve_collection(
        [2], [1], [[2]], cutoff_kg=4, times_s=[0, 0.75], max_step_s=10
    )
    assert initial.d_bins_dt[0] == -2
    assert initial.rates.events == 1  # A one-drop finite box has zero pairs.
    assert final.steps == 2
    assert final.bins[0] == 0.25
    assert final.integral.events == final.integral.overflow_number == 0.375
    assert final.integral.overflow_liquid == final.rain_liquid == 1.5
    assert final.number == 0.625
    assert final.rain_number == 0.375
    assert final.liquid == 2
    assert final.rates.events == 0.0625


def test_overflow_classification_at_rounding_boundary() -> None:
    """A sum just above the last pivot can still be below the cutoff."""
    small = 2.0**-54
    _, state = solve_collection(
        [small, 1],
        [1, 1],
        [[0, 1], [1, 0]],
        cutoff_kg=np.nextafter(1.0, 2.0),
        times_s=[0, 0.5],
        max_step_s=1,
    )
    assert state.integral.overflow_number == 0.5
    assert state.rain_number == state.rain_liquid == 0


def test_product_rounded_up_to_cutoff() -> None:
    """Charge interpolation to spurious rain even when the sum rounds up."""
    (state,) = solve_collection(
        [np.nextafter(1.0, 0.0), 1, 2],
        [1, 1, 0],
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
        cutoff_kg=2,
        times_s=[0],
        max_step_s=1,
    )
    assert state.rates.spurious_rain_liquid == np.nextafter(2.0, 0.0)
    assert state.rates.overflow_number == 0


@pytest.mark.parametrize("initial, k", [([0, 0], 1), ([0.25, 2], 0)])
def test_zero_and_ownership(initial: list[float], k: int) -> None:
    """Empty air and a disabled kernel retain independent exact outputs."""
    bins = np.array(initial, dtype=float)
    history = solve_collection(
        [1, 2],
        bins,
        np.full((2, 2), k),
        cutoff_kg=2,
        times_s=[0, 0.3, 1],
        max_step_s=0.2,
    )
    for state in history:
        np.testing.assert_array_equal(state.bins, initial)
        np.testing.assert_array_equal(state.d_bins_dt, 0)
        assert not any(state.rates) and not any(state.integral)
    history[-1].bins[:] = 7
    np.testing.assert_array_equal(bins, initial)
    np.testing.assert_array_equal(history[0].bins, initial)


MASS = 2.0**-40  # kg per monomer
NUMBER = 2.0**20  # m^-3


def _monomers(
    grid: np.ndarray, steps: int = 2048, cutoff: float = 4
) -> list[Snapshot]:
    """Use K N0 = 2 s^-1 so dimensionless time equals seconds numerically."""
    initial = np.zeros(grid.size)
    initial[0] = NUMBER
    history = solve_collection(
        grid * MASS,
        initial,
        np.full((grid.size, grid.size), 2 / NUMBER),
        cutoff_kg=cutoff * MASS,
        times_s=[0, 0.25, 0.5, 1],
        max_step_s=1 / steps,
    )
    assert [s.time_s for s in history] == [0, 0.25, 0.5, 1]
    for state in history:
        assert np.all(state.bins >= 0)
        assert abs((state.number + state.integral.events) / NUMBER - 1) < 2e-13
        assert abs(state.liquid / (MASS * NUMBER) - 1) < 2e-13
    return history


def _errors(history: list[Snapshot]) -> np.ndarray:
    """Compare with the infinite monomer solution (Aldous, Table 2).

    With tau=K N0 t/2, summing the equation gives d(N/N0)/d tau=-(N/N0)²,
    hence q=N/N0=1/(1+tau). Substitution of n_k/N0=q² r^(k-1), r=1-q,
    gives k-1 identical birth terms and loss 2 q n_k/N0. Differentiating
    the geometric tail sum gives sum_{k>=4} k n_k/N0 = r³ (1+3q).
    """
    errors = []
    for state in history:
        q = 1 / (1 + state.time_s)
        tail = (1 - q) ** 3 * (1 + 3 * q)
        errors.append(
            (state.number / NUMBER - q, state.rain_liquid / state.liquid - tail)
        )
    return np.abs(errors)


def test_time_refinement() -> None:
    """At fixed aligned pivots, Euler errors shrink with the step cap."""
    previous = np.full(2, np.inf)
    for steps in (128, 512, 2048):
        history = _monomers(np.arange(1, 33), steps)
        assert history[-1].steps == steps
        errors = _errors(history).max(axis=0)
        assert np.all(errors < previous / 3)
        previous = errors
    assert np.all(previous < 5e-4)


def test_upper_bound_refinement() -> None:
    """Hold spacing and dt fixed while extending the active mass range."""
    previous = np.inf
    for limit in (4, 8, 16, 32):
        history = _monomers(np.arange(1, limit + 1))
        final = history[-1]
        overflow = final.integral.overflow_liquid / final.liquid
        assert 0 < overflow < previous
        previous = overflow
        if limit == 4:
            assert overflow > 0.1
            assert np.all(_errors(history)[-1] > 0.005)
    assert overflow < 1e-8
    assert np.all(_errors(history)[-1] < 5e-4)


def test_tail_diffusion_and_placement() -> None:
    """Refine around the missing trimer with fixed ceiling, dt and cutoff."""
    coarse = np.r_[1, 2, 4:33]
    split = np.r_[1, 2, 2.5, 3.5, 4:33]
    aligned = np.arange(1, 33)
    histories = [
        _monomers(grid, cutoff=3.5) for grid in (coarse, split, aligned)
    ]
    # At t=0.5 the exact fraction is 1/9. Coarse pivots count part of
    # each trimer as rain. Both cutoffs below select k>=4 analytically.
    errors = [_errors(h)[2, 1] for h in histories]
    assert errors[0] > errors[1] > 0.05
    assert errors[2] < 5e-4
    assert histories[0][2].integral.spurious_rain_liquid > 0.1 * MASS * NUMBER
    assert histories[2][2].integral.spurious_rain_liquid == 0
    shifted = _monomers(split, cutoff=4)
    np.testing.assert_array_equal(shifted[2].bins, histories[1][2].bins)
    assert (
        shifted[2].rain_liquid < MASS * NUMBER / 9 < histories[1][2].rain_liquid
    )
    assert _monomers(aligned)[2].rain_liquid == histories[2][2].rain_liquid


@pytest.mark.parametrize(
    "key,value",
    [
        ("mass_kg", []),
        ("mass_kg", [0, 1]),
        ("mass_kg", [1, 1]),
        ("mass_kg", [2, 1]),
        ("mass_kg", [1, np.inf]),
        ("number_m3", [1]),
        ("number_m3", [-1, 0]),
        ("number_m3", [0, np.nan]),
        ("number_m3", [1j, 0]),
        ("kernel_m3_s", [1, 2]),
        ("kernel_m3_s", [[1]]),
        ("kernel_m3_s", [[1, 2], [1, 1]]),
        ("kernel_m3_s", [[-1, 1], [1, 1]]),
        ("kernel_m3_s", np.full((2, 2), np.inf)),
        ("cutoff_kg", 0),
        ("cutoff_kg", np.nan),
        ("times_s", []),
        ("times_s", [1]),
        ("times_s", [0, 1, 1]),
        ("times_s", [0, -1]),
        ("max_step_s", -1),
        ("max_step_s", True),
    ],
)
def test_invalid_inputs(key: str, value: object) -> None:
    """Reject invalid controls even for an initial-only evaluation."""
    inputs: dict[str, Any] = dict(
        mass_kg=[1, 2],
        number_m3=[1, 0],
        kernel_m3_s=np.ones((2, 2)),
        cutoff_kg=2,
        times_s=[0],
        max_step_s=1,
    )
    inputs[key] = value
    with pytest.raises(ValueError):
        solve_collection(**inputs)


def test_range_error() -> None:
    """Distinguish invalid arithmetic from physical overflow off the grid."""
    with pytest.raises(FloatingPointError):
        solve_collection(
            [1], [1e200], [[1]], cutoff_kg=2, times_s=[0], max_step_s=1
        )


def test_stalled_time() -> None:
    """A newly occupied bin can force a step below the clock resolution."""
    with pytest.raises(RuntimeError, match="stalled time"):
        solve_collection(
            [1, 2],
            [1, 0],
            [[1.0, 0.0], [0.0, 1e20]],
            cutoff_kg=2,
            times_s=[0, 1],
            max_step_s=1,
        )
