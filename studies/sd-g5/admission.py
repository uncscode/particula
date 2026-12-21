"""Offline G5d7 budget check. See admission.md for scope and provenance."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil

from timing_budget import DRAWS, FILL, MARGIN, ROWS, S2, SIZES

LIMIT = 3600
SIMULTANEOUS = (220_575, 319_433)
# S2 seconds from the completed timing_budget.budget report. Controls,
# warmup and residual include compilation and teardown. Grace is inside O.
OVERHEAD = (
    max(30, 0.03692913055419922)
    + MARGIN * (35.92032224533614 + 17.075893430039287 + 3.489290763041936)
    + 60
    + 5
)
# Slowest 256 fits by schedule, after all excluded full/tail/pair checks.
WET = {
    "base": 1.0840846869396046,
    "growth": 1.7703742169542238,
    "hazard": 1.1676994720473886,
    "grid": 1.404480053926818,
}
# Separate fixed, fill and later maxima. Only for six synthetic groups
# of 128 alongside the indicated reference size. Never budget bounds.
FIXTURE = {
    52176: (0.03251670312602073, 0.07378167402930558, 0.007505740970373154),
    75560: (0.04200260108336806, 0.10749439802020788, 0.01074878394138068),
    220575: (0.1164152278797701, 0.4848761869361624, 0.04852207005023956),
    319433: (0.1614732330199331, 0.8036614840384573, 0.08050288702361286),
}


@dataclass(frozen=True)
class Bound:
    """Inclusive seconds for all four variants of each listed group."""

    sizes: tuple[int, ...]
    seconds: float


def _positive(value):
    return type(value) in (int, float) and 0 < value < float("inf")


def _sizes(values):
    return type(values) is tuple and all(
        type(n) is int and 128 <= n <= 350_000 for n in values
    )


def _valid(bound, groups):
    return (
        isinstance(bound, Bound)
        and _sizes(bound.sizes)
        and len(bound.sizes) == groups
        and _positive(bound.seconds)
    )


def decision(
    reference: Bound | None,
    *,
    required=None,
    candidate: Bound | None = None,
    scoring: Bound | None = None,
    draws=None,
    output_s=None,
    checks_passed=False,
):
    """Check the one-hour budget only, never authorize a freeze or score.

    Required sizes are independently justified simultaneous counts in scorer
    order. Use validated physical bounds only. checks_passed must cover all
    prediction, support, device, memory, progress and completion checks.
    Historical S2 evidence supplies only the reference and overhead.
    """
    if not _valid(reference, 1):
        return "unpriced"
    if reference.seconds > LIMIT:
        return "infeasible"
    if (
        checks_passed is not True
        or not _sizes(required)
        or len(required) != 7
        or required[0] not in SIMULTANEOUS
        or not _valid(candidate, 6)
        or not _valid(scoring, 7)
        or reference.sizes + candidate.sizes != required
        or scoring.sizes != required
        or type(draws) is not int
        or draws != DRAWS
        or not _positive(output_s)
        or not _positive(OVERHEAD)
    ):
        return "unpriced"
    costs = (reference.seconds, candidate.seconds, scoring.seconds, output_s)
    # Compare the supplied seconds without rounding away a small overrun.
    total = sum(map(Fraction, costs), start=Fraction(OVERHEAD))
    return "fits" if total <= LIMIT else "over budget"


def scenarios():
    """Reproduce the historical four rows from compact, validated maxima."""
    if WET.keys() != {"base", "growth", "hazard", "grid"} or not all(
        map(_positive, WET.values())
    ):
        raise ValueError("Incomplete wet schedules")
    for n in SIZES:
        batches = ceil(n / S2.batch)
        wet = batches * sum(MARGIN * t for t in WET.values())
        fixed, fill, later = FIXTURE[n]
        conditional = MARGIN * (
            fixed + fill + (ceil(DRAWS / ROWS) - FILL) * later
        )
        yield (
            n,
            batches,
            wet,
            LIMIT - OVERHEAD - wet,
            conditional,
            decision(Bound((n,), wet)),
        )


if __name__ == "__main__":
    print(f"S2 overhead {OVERHEAD:.3f} s including 5 s grace")
    print("family paths batches wet_s balance_s conditional_fixture_s budget")
    for n, batches, wet, balance, fixture, status in scenarios():
        family = 896 if n in SIMULTANEOUS else 1
        print(
            family,
            n,
            batches,
            f"{wet:.3f}",
            f"{balance:.3f}",
            f"{fixture:.3f}",
            status,
        )
