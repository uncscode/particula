"""Offline G5d7 budget check. See admission.md for scope and provenance."""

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


def _positive(value):
    return type(value) in (int, float) and 0 < value < float("inf")


def scenarios():
    """Replay only the four S2 scenarios, using validated wet schedules.

    A validated mandatory wet cost alone can reject a scenario. The
    synthetic projections never establish a full price, even with time
    left. There is no input for a prospective workload or budget.
    """
    if (
        SIZES != (52_176, 75_560, *SIMULTANEOUS)
        or (S2.batch, ROWS, FILL, DRAWS) != (256, 128, 10, 35_840_001)
        or FIXTURE.keys() != set(SIZES)
    ):
        raise ValueError("Unexpected S2 workload")
    if WET.keys() != {"base", "growth", "hazard", "grid"} or not all(
        map(_positive, WET.values())
    ):
        raise ValueError("Incomplete wet schedules")
    if not _positive(OVERHEAD) or any(
        len(times) != 3 or not all(map(_positive, times))
        for times in FIXTURE.values()
    ):
        raise ValueError("Invalid S2 timing summary")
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
            "infeasible" if wet > LIMIT else "unpriced",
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
