"""Frozen G5d6 timing matrix and conservative screen, never a score."""

from dataclasses import dataclass, replace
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
SUSTAINED = 8193
WET = 0x47353657
FIXTURE = 0x47353646
RESAMPLE = 0x47353642


@dataclass(frozen=True)
class Protocol:
    """Keep stream allocations, fit sizes and dispatch choices together."""

    version: str
    mode: str
    batch: int
    ramp: tuple[int, ...]
    first_wet: int
    first_fixture: int
    wet: int
    fixture: int
    resample: int
    score_mode: str = "reference"

    def match(self, size, rep, offset):
        """Check the first full optimized fit against reference lanes."""
        return self.mode == "optimized" and (size, rep, offset) == (256, 0, 0)


ORIGINAL = Protocol(
    "original",
    "reference",
    32,
    RAMP,
    52_600_000,
    53_000_000,
    WET,
    FIXTURE,
    RESAMPLE,
)
B2 = Protocol(
    "g5d6-b2",
    "optimized",
    256,
    (32, 128, 256, 269),
    71_000_000,
    72_000_000,
    0x47354257,
    0x47354246,
    0x47354252,
)
QUIET = replace(
    B2,
    version="g5d6-b2-quiet",
    first_wet=81_000_000,
    first_fixture=82_000_000,
    wet=0x47355157,
    fixture=0x47355146,
    resample=0x47355152,
)
IDLE = replace(
    B2,
    version="g5d6-b2-idle",
    first_wet=91_000_000,
    first_fixture=92_000_000,
    wet=0x47354957,
    fixture=0x47354946,
    resample=0x47354952,
)
S2 = replace(
    IDLE,
    version="g5d6-s2",
    first_wet=101_000_000,
    first_fixture=102_000_000,
    wet=0x47354F57,
    fixture=0x47354F46,
    resample=0x47354F52,
    score_mode="optimized",
)


def reference(protocol=ORIGINAL):
    """Yield size, repetition, chunk and consecutive paired IDs."""
    first = protocol.first_wet
    for size in (1, 8, *protocol.ramp):
        for rep in range(1 if size < 16 else REPEATS):
            for offset in range(0, size, protocol.batch):
                count = min(protocol.batch, size - offset)
                yield size, rep, offset, tuple(range(first, first + count))
                first += count


def scoring(protocol=ORIGINAL):
    """Yield reference size, draws, repetition, first ID and first draw."""
    path, draw = protocol.first_fixture, 0
    for n in (128, *SIZES):
        for draws in (257,) if n == 128 else (FIT, CHECK):
            for rep in range(1 if n == 128 else REPEATS):
                yield n, draws, rep, path, draw
                path += n + 6 * 128
                draw += draws
    if protocol == S2:
        yield SIZES[0], SUSTAINED, 0, path, draw


def _seconds(value):
    """Exclude JSON booleans even where True would equal one second."""
    return type(value) in (int, float) and 0 < value < float("inf")


def _summary(values):
    if len(values) != REPEATS or not all(isfinite(x) and x > 0 for x in values):
        raise ValueError("Invalid repeats")
    return dict(median=median(values), slow=max(values), sd=stdev(values))


def _wet(rows, protocol):
    plan = [
        (size, rep, offset, level, ids[0], len(ids))
        for size, rep, offset, ids in reference(protocol)
        for level in LEVELS
    ]
    if [tuple(r["key"]) for r in rows] != plan:
        raise ValueError("Missing, duplicate or reordered path batch")
    result = {}
    for level in LEVELS:
        stats = {}
        for size in protocol.ramp:
            values = [
                sum(
                    r["total"]
                    for r in rows
                    if r["key"][:2] == [size, rep] and r["key"][3] == level
                )
                for rep in range(REPEATS)
            ]
            stats[size] = _summary(values)
        bound = MARGIN * stats[protocol.batch]["slow"]
        result[level] = dict(
            stats=stats,
            bound=bound,
            prediction=2 * bound,
            valid=stats[protocol.ramp[-1]]["slow"] <= 2 * bound,
        )
        if protocol.mode == "optimized":
            for offset, name in ((0, "full"), (256, "tail")):
                part = _summary(
                    [
                        r["total"]
                        for r in rows
                        if r["key"][0] == 269
                        and r["key"][2:4] == [offset, level]
                    ]
                )
                result[level][name] = part
                result[level]["valid"] &= part["slow"] <= bound
    return result


def _score(rows, protocol):
    if [tuple(r["key"]) for r in rows] != list(scoring(protocol)):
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
        if protocol == S2:
            if n == SIZES[0]:
                # The last call is a separate prediction, never a fit tile.
                limit = MARGIN * (
                    once + (ceil(SUSTAINED / ROWS) - FILL) * post["slow"]
                )
                observed = rows[-1]["total"]
                result[n]["sustained"] = dict(
                    prediction=limit, observed=observed, valid=observed <= limit
                )
                result[n]["valid"] &= observed <= limit
            if not result[n]["valid"]:
                result[n]["scenario"] = None
    return result


def budget(wet, score, elapsed, admission, protocol=ORIGINAL):
    """Account once for each measured component, withholding admission."""
    times = [r.get("total") for r in wet + score]
    if not all(_seconds(t) for t in [*times, admission, elapsed]):
        raise ValueError("Invalid timing measurement")
    other = elapsed - admission - sum(times)
    if not _seconds(other):
        raise ValueError("Invalid elapsed time or overlapping charges")
    for row in score:
        tiles = row["tiles"]
        if (
            len(tiles) != ceil(row["key"][1] / ROWS)
            or not all(map(_seconds, tiles))
            or sum(tiles) >= row["total"]
        ):
            raise ValueError("Incomplete or overlapping tile times")
    levels, tables = _wet(wet, protocol), _score(score, protocol)
    controls = sum(r["total"] for r in wet if r["key"][0] == 1)
    warm = sum(r["total"] for r in wet if r["key"][0] == 8) + score[0]["total"]
    # Replace observed admission with the full queue allowance.
    overhead = max(30, admission) + MARGIN * (other + controls + warm) + 60 + 5
    scenarios = {}
    for n in SIZES:
        batches = ceil(n / protocol.batch)
        base = batches * levels["base"]["bound"]
        paired = batches * sum(level["bound"] for level in levels.values())
        valid = all(level["valid"] for level in levels.values())
        rejected = (levels["base"]["valid"] and base > 3600) or (
            valid and paired > 3600
        )
        if protocol.mode == "optimized":
            # Even a subset of validated, mandatory schedules can rule out N.
            necessary = sum(v["bound"] for v in levels.values() if v["valid"])
            rejected = batches * necessary > 3600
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
