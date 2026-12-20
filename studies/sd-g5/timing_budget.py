"""Frozen G5d6 timing matrix and conservative screen, never a score."""

from math import ceil, isfinite
from statistics import median, stdev

from pilot import LEVELS

SIZES = (52_176, 75_560, 220_575, 319_433)
ROWS = 128
PATHS = 4096
FILL = ceil(1201 / ROWS)
DRAWS = 35_840_001
MARGIN = 1.5
REPEATS = 3
RAMP = (16, 32, 45)
FIT = 1536
CHECK = 1681
WET = 0x47353657
FIXTURE = 0x47353646
RESAMPLE = 0x47353642


def reference():
    """Yield size, repetition, chunk and consecutive paired IDs."""
    first = 52_600_000
    for size in (1, 8, *RAMP):
        for rep in range(1 if size < 16 else REPEATS):
            for offset in range(0, size, 32):
                count = min(32, size - offset)
                yield size, rep, offset, tuple(range(first, first + count))
                first += count


def scoring():
    """Yield reference size, draws, repetition, first ID and first draw."""
    path, draw = 53_000_000, 0
    for n in (128, *SIZES):
        for draws in (257,) if n == 128 else (FIT, CHECK):
            for rep in range(1 if n == 128 else REPEATS):
                yield n, draws, rep, path, draw
                path += n + 6 * 128
                draw += draws


def _summary(values):
    if len(values) != REPEATS or not all(isfinite(x) and x > 0 for x in values):
        raise ValueError("Invalid repeats")
    return dict(median=median(values), slow=max(values), sd=stdev(values))


def _wet(rows):
    plan = [
        (size, rep, offset, level, ids[0], len(ids))
        for size, rep, offset, ids in reference()
        for level in LEVELS
    ]
    if [tuple(r["key"]) for r in rows] != plan:
        raise ValueError("Missing, duplicate or reordered path batch")
    result = {}
    for level in LEVELS:
        stats = {}
        for size in RAMP:
            values = [
                sum(
                    r["total"]
                    for r in rows
                    if r["key"][:2] == [size, rep] and r["key"][3] == level
                )
                for rep in range(REPEATS)
            ]
            stats[size] = _summary(values)
        bound = MARGIN * stats[32]["slow"]
        result[level] = dict(
            stats=stats,
            bound=bound,
            prediction=2 * bound,
            valid=stats[45]["slow"] <= 2 * bound,
        )
    return result


def _score(rows):
    if [tuple(r["key"]) for r in rows] != list(scoring()):
        raise ValueError("Incomplete scoring matrix")
    result = {}
    for n in SIZES:
        fit = [r for r in rows if r["key"][:2] == [n, FIT]]
        check = [r["total"] for r in rows if r["key"][:2] == [n, CHECK]]
        fixed = _summary([r["total"] - sum(r["tiles"]) for r in fit])
        fill = _summary([sum(r["tiles"][:FILL]) for r in fit])
        post = _summary([max(r["tiles"][FILL:]) for r in fit])
        once = fixed["slow"] + fill["slow"]
        prediction = MARGIN * (
            once + (ceil(CHECK / ROWS) - FILL) * post["slow"]
        )
        result[n] = dict(
            fit=_summary([r["total"] for r in fit]),
            fixed=fixed,
            fill=fill,
            post=post,
            check=_summary(check),
            prediction=prediction,
            valid=max(check) <= prediction,
            scenario=MARGIN
            * (once + (ceil(DRAWS / ROWS) - FILL) * post["slow"]),
        )
    return result


def budget(wet, score, elapsed, admission):
    """Account once for each measured component, withholding admission."""
    times = [r["total"] for r in wet + score]
    other = elapsed - admission - sum(times)
    if not all(isfinite(t) and t > 0 for t in [*times, admission, other]):
        raise ValueError("Invalid elapsed time or overlapping charges")
    for row in score:
        tiles = row["tiles"]
        if (
            len(tiles) != ceil(row["key"][1] / ROWS)
            or any(not isfinite(t) or t <= 0 for t in tiles)
            or sum(tiles) >= row["total"]
        ):
            raise ValueError("Incomplete or overlapping tile times")
    levels, tables = _wet(wet), _score(score)
    controls = sum(r["total"] for r in wet if r["key"][0] == 1)
    warm = sum(r["total"] for r in wet if r["key"][0] == 8) + score[0]["total"]
    # Replace observed admission with the full queue allowance.
    overhead = max(30, admission) + MARGIN * (other + controls + warm) + 60 + 5
    scenarios = {}
    for n in SIZES:
        batches = ceil(n / 32)
        base = batches * levels["base"]["bound"]
        paired = batches * sum(level["bound"] for level in levels.values())
        valid = all(level["valid"] for level in levels.values())
        rejected = (levels["base"]["valid"] and base > 3600) or (
            valid and paired > 3600
        )
        scenarios[n] = dict(
            base=base if levels["base"]["valid"] else None,
            reference=paired if valid else None,
            remaining=3600 - overhead - paired if valid else None,
            decision="infeasible" if rejected else "unpriced",
        )
    return dict(
        levels=levels,
        scoring=tables,
        controls=controls,
        warm=warm,
        other=other,
        admission=admission,
        overhead=overhead,
        scenarios=scenarios,
    )
