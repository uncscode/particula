"""First arrival of a time-dependent race between individual pairs."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from math import isclose, isfinite, ulp

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class Stop:
    """An observation with unspent hazard, or an event with zero remaining."""

    time_s: float
    remaining: float
    pair: tuple[int, int] | None = None


def _integrate(
    total_rate: Callable[[float], float],
    start_s: float,
    end_s: float,
    threshold: float,
    rtol: float = 1e-13,
) -> tuple[float, float]:
    """Integrate dimensionless H from zero until H = threshold or end_s."""
    # Keep short waits resolvable even when the absolute clock is large.
    duration_s = end_s - start_s

    def absolute_time(elapsed_s):
        return end_s if elapsed_s == duration_s else start_s + elapsed_s

    def derivative(elapsed_s, state):
        return [total_rate(absolute_time(elapsed_s))]

    def crossing(elapsed_s, state):
        # At the observation, the accepted step and its dense interpolant
        # can round to opposite sides of an exact root. Give both the same tie.
        if elapsed_s == duration_s and isclose(
            state[0], threshold, rel_tol=1e-13
        ):
            return 0.0
        return state[0] - threshold

    crossing.terminal = True
    result = solve_ivp(
        derivative,
        (0.0, duration_s),
        [0.0],
        events=crossing,
        rtol=rtol,
        atol=rtol * 0.01 * min(1.0, threshold),
    )
    if not result.success:
        raise RuntimeError(result.message)
    hazard = result.y[0]
    elapsed_s = float(result.t[-1])
    time_s = absolute_time(elapsed_s)
    if (
        not np.isfinite(hazard).all()
        or hazard[0] != 0
        or (np.diff(hazard) < 0).any()
        or not start_s < time_s <= end_s
    ):
        raise RuntimeError("Invalid integrated hazard or stop time")

    spent = float(hazard[-1])
    if result.status == 1:
        # SciPy locates events with absolute and relative time
        # tolerances of four eps. Convert that resolution to hazard.
        resolution_s = 4 * ulp(1.0) * (1 + elapsed_s)
        limit = 1e-10 * threshold + total_rate(time_s) * resolution_s
        if not isfinite(limit) or abs(spent - threshold) > limit:
            raise RuntimeError("Unresolved hazard crossing")
        return time_s, 0.0
    if result.status != 0 or elapsed_s != duration_s or spent >= threshold:
        raise RuntimeError("Incomplete integration or missed crossing")
    return end_s, threshold - spent


def _cumulative_rates(pairs, kernel, volume_m3):
    """Accumulate one instantaneous individual-pair CDF in inverse seconds."""
    cumulative = []
    total = 0.0
    for i, j in pairs:
        value = float(kernel(i, j))
        rate = value / volume_m3
        updated = total + rate
        if (
            value < 0
            or not isfinite(updated)
            or (value > 0 and updated == total)
        ):
            raise ValueError("Invalid pair rate or total hazard rate")
        total = updated
        cumulative.append(total)
    return cumulative


def _select(pairs, cumulative, uniform):
    """Choose a distinct pair on right-open intervals at the crossing."""
    total = cumulative[-1]
    if total <= 0:
        raise RuntimeError("Cannot select a pair at zero total rate")
    index = next(k for k, c in enumerate(cumulative) if uniform < c / total)
    return pairs[index]


def advance(
    kernel: Callable[[float, int, int], float],
    *,
    members: int,
    volume_m3: float,
    start_s: float,
    end_s: float,
    threshold: float,
    uniform: float,
) -> Stop:
    """Stop at the first pair event in (start_s, end_s] or the observation.

    Supply a smooth kernel(time_s, i, j) in m³/s, a positive Exp(1) draw
    (or its remaining hazard) and an independent uniform draw in [0, 1).
    Keep both draws across observations until a pair is returned.
    """
    if members < 0 or not 0 <= start_s <= end_s or not isfinite(end_s):
        raise ValueError("Invalid member count or observation interval")
    if not isfinite(volume_m3) or volume_m3 <= 0:
        raise ValueError("Expected positive finite volume")
    if not isfinite(threshold) or threshold <= 0 or not 0 <= uniform < 1:
        raise ValueError("Invalid threshold or uniform draw")
    if members < 2 or start_s == end_s:
        return Stop(end_s, threshold)

    pairs = list(combinations(range(members), 2))

    def cumulative_rates(time_s: float) -> list[float]:
        return _cumulative_rates(
            pairs, lambda i, j: kernel(time_s, i, j), volume_m3
        )

    time_s, remaining = _integrate(
        lambda t: cumulative_rates(t)[-1], start_s, end_s, threshold
    )
    if remaining:
        return Stop(time_s, remaining)

    # Solver stages can sample beyond the root. Rebuild the CDF at the root.
    return Stop(time_s, 0.0, _select(pairs, cumulative_rates(time_s), uniform))
