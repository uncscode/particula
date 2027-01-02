"""Small NumPy reference for deterministic, well-mixed liquid collection.

For any single-drop property f, the Smoluchowski equation gives
d(sum n_i f_i)/dt = sum_{i<=j} R_ij [f(x_i+x_j) - f_i - f_j].
Here x is drop mass, n is number per air volume in each bin and
R_ij = K_ij n_i n_j / (1 + delta_ij). The half counts ordered pairs
once. Even a fractional n_i contributes n_i²/2 on the diagonal. A box
with C_i physical drops instead has C_i(C_i-1)/2 distinct pairs.
See Aldous (1999), Eqs. (1–3) and Table 2, for the deterministic equation
and the monomer control,
https://www.stat.berkeley.edu/users/aldous/Papers/me78.pdf.

Following Kumar & Ramkrishna (1996),
https://doi.org/10.1016/0009-2509(96)88489-2,
split a product x between pivots a <= x <= b. Requiring one birth and
mass x gives weights (b-x)/(b-a), (x-a)/(b-a). Thus f=1 loses one per
event and f=x is conserved, up to roundoff. A threshold indicator lacks
this guarantee. Track both directions of artificial liquid transfer at
birth. These diagnostics exclude subsequent changes in collision rates.

Products above the last pivot leave the active grid permanently. Retain
their number and liquid, classifying rain by actual product mass. Refine
the upper bound separately to test the effect of their missing collisions.
This private quadratic reference assumes ordinary float64 scales. Even
underflow in a tail rate can stop a run. No small-rate cutoff is used.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]


class Budget(NamedTuple):
    """Cumulative concentrations or their rates per second.

    Events and numbers use m^-3, liquid uses kg m^-3. Overflow rain is
    a subset of overflow. Spurious and missed rain are gross liquid
    contributions from opposite sides of the cutoff during interpolation.
    """

    events: float
    overflow_number: float
    overflow_liquid: float
    overflow_rain_number: float
    overflow_rain_liquid: float
    spurious_rain_liquid: float
    missed_rain_liquid: float


class Snapshot(NamedTuple):
    """State after accepted steps, with the instantaneous derivative.

    Bins (m^-3) and d_bins_dt (m^-3 s^-1) cover active pivots only.
    Total and rain concentrations (m^-3, kg m^-3) include overflow.
    Audit number + integral.events and liquid against their initial
    values. Compare rain_liquid / liquid only for positive liquid.
    """

    time_s: float
    steps: int
    bins: Vector
    number: float
    liquid: float
    rain_number: float
    rain_liquid: float
    integral: Budget
    d_bins_dt: Vector
    rates: Budget


def _real(values: ArrayLike, ndim: int) -> Vector:
    """Reject non-real inputs and nonfinite values before stepping."""
    raw = np.asarray(values)
    if raw.ndim != ndim or raw.dtype.kind not in "iuf":
        raise ValueError(f"expected real input of dimension {ndim}")
    with np.errstate(over="raise", under="raise"):
        result = raw.astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError("inputs must be finite")
    return result


def _pair_rates(
    mass: Vector, kernel: Vector, cutoff: float
) -> Callable[[Vector], tuple[Vector, Vector, Budget]]:
    """Cache pair destinations and return a rate evaluator for this grid."""
    i, j = np.triu_indices(mass.size)
    coefficient = kernel[i, j]
    coefficient[i == j] *= 0.5

    # Since mass[j] >= mass[i], the residual recovers the low part of
    # the sum. A sum rounded onto a pivot or cutoff can lie on either side.
    product = mass[j] + mass[i]
    residual = mass[i] - (product - mass[j])
    rain = (product > cutoff) | ((product == cutoff) & (residual >= 0))
    upper = mass.searchsorted(product)
    upper += (residual > 0) & (mass[upper.clip(max=mass.size - 1)] == product)
    outside = upper == mass.size
    inside = ~outside
    hi = upper[inside]
    lo = hi - 1
    width = mass[hi] - mass[lo]
    left = (mass[hi] - product[inside] - residual[inside]) / width
    right = (product[inside] - mass[lo] + residual[inside]) / width
    crosses = (mass[lo] < cutoff) & (mass[hi] >= cutoff)
    extra = crosses & ~rain[inside]
    missed = crosses & rain[inside]
    wet = outside & rain

    def evaluate(bins: Vector) -> tuple[Vector, Vector, Budget]:
        """Return gross removals, births and budget rates at one instant."""
        events = coefficient * bins[i] * bins[j]
        loss = np.zeros_like(bins)
        np.add.at(loss, i, events)
        np.add.at(loss, j, events)
        low = events[inside] * left
        high = events[inside] * right
        gain = np.zeros_like(bins)
        np.add.at(gain, lo, low)
        np.add.at(gain, hi, high)
        budget = Budget(
            events.sum(),
            events[outside].sum(),
            (events[outside] * product[outside]).sum(),
            events[wet].sum(),
            (events[wet] * product[wet]).sum(),
            (high[extra] * mass[hi[extra]]).sum(),
            (low[missed] * mass[lo[missed]]).sum(),
        )
        return loss, gain, budget

    return evaluate


def _step_size(bins: Vector, loss: Vector, cap: float) -> float:
    """Limit the step before returning any product to its donor bin."""
    active = loss > 0
    if not active.any():
        return cap
    return min(cap, 0.5 * np.min(bins[active] / loss[active]))


def solve_collection(
    mass_kg: ArrayLike,
    number_m3: ArrayLike,
    kernel_m3_s: ArrayLike,
    *,
    cutoff_kg: float,
    times_s: ArrayLike,
    max_step_s: float,
) -> list[Snapshot]:
    """Advance by forward Euler, limiting gross donor loss to half a bin.

    Args:
        mass_kg: Strictly increasing positive drop masses, shape (B,).
        number_m3: Nonnegative initial bin concentrations, shape (B,).
        kernel_m3_s: Constant-in-time symmetric nonnegative (B, B) matrix.
        cutoff_kg: Positive minimum rain mass, inclusive.
        times_s: Increasing output times starting at zero. Use [0] for
            the initial derivative. Steps end at each requested time.
        max_step_s: Positive cap in seconds, independent of donor limiting.

    Returns:
        Detached snapshots, one per output time. Inputs remain unchanged.

    Raises:
        ValueError: Invalid grid, concentrations, kernel or controls.
        FloatingPointError: Arithmetic outside the working precision.
        RuntimeError: Step cannot advance time or exceeds 100,000 steps.
    """
    mass = _real(mass_kg, 1)
    bins = _real(number_m3, 1)
    kernel = _real(kernel_m3_s, 2)
    times = _real(times_s, 1)
    cutoff = _real(cutoff_kg, 0).item()
    cap = _real(max_step_s, 0).item()
    if not mass.size or mass[0] <= 0 or np.any(mass[1:] <= mass[:-1]):
        raise ValueError("positive increasing mass grid required")
    if bins.shape != mass.shape or np.any(bins < 0):
        raise ValueError("nonnegative concentration per pivot required")
    if kernel.shape != (mass.size, mass.size) or np.any(kernel < 0):
        raise ValueError("nonnegative square kernel on this grid required")
    if not np.array_equal(kernel, kernel.T):
        raise ValueError("kernel must be symmetric")
    if cutoff <= 0 or cap <= 0:
        raise ValueError("cutoff and step cap must be positive")
    if not times.size or times[0] != 0 or np.any(times[1:] <= times[:-1]):
        raise ValueError("increasing times starting at zero required")

    rain = mass >= cutoff
    total = np.zeros(len(Budget._fields))
    history = []
    time = 0.0
    steps = 0
    with np.errstate(all="raise"):
        evaluate = _pair_rates(mass, kernel, cutoff)
        loss, gain, rates = evaluate(bins)
        for target in times:
            while time < target:
                remaining = target - time
                dt = _step_size(bins, loss, min(cap, remaining))
                if steps >= 100_000 or time + dt == time:
                    raise RuntimeError("collection step limit or stalled time")
                bins = (bins - dt * loss) + dt * gain
                total += dt * np.asarray(rates)
                time = target if dt == remaining else time + dt
                steps += 1
                loss, gain, rates = evaluate(bins)
            budget = Budget(*total)
            liquid = mass * bins
            history.append(
                Snapshot(
                    time,
                    steps,
                    bins.copy(),
                    bins.sum() + budget.overflow_number,
                    liquid.sum() + budget.overflow_liquid,
                    bins[rain].sum() + budget.overflow_rain_number,
                    liquid[rain].sum() + budget.overflow_rain_liquid,
                    budget,
                    gain - loss,
                    rates,
                )
            )
    return history
