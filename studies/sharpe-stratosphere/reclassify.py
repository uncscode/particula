"""How many original particles would a soot-specific reclassification need?"""

from fractions import Fraction
from functools import lru_cache
from math import ceil, comb

import polars as pl


def frontier(small, positive_small, large, positive_large):
    """Smallest adverse counts under no larger soot fraction in large hosts.

    The first and third arguments count hosts in each size range.
    The second and fourth count their positive labels.
    For each possible loss among large positives, add enough soot labels to
    the small negatives to tie or reverse the ordering. Grant all unexamined
    small positives and large negatives their observed labels.
    """
    return [
        (
            a,
            max(
                0,
                ((positive_large - a) * small + large - 1) // large
                - positive_small,
            ),
        )
        for a in range(positive_large + 1)
    ]


@lru_cache(maxsize=16384)
def ways(n, bad, draw):
    """Number of samples with zero or one disagreement and number of samples."""
    return (
        comb(n - bad, draw),
        bad * comb(n - bad, draw - 1) if draw else 0,
        comb(n, draw),
    )


def risk(n, m, x, y, pairs, allowed=0):
    """Maximize the acceptance probability over adverse-label counts."""
    maximum = (-1, 0, 0)
    for a, b in pairs:
        a0, a1, ax = ways(n, a, x)
        b0, b1, by = ways(m, b, y)
        hit = a0 * b0
        if allowed:
            hit += a1 * b0 + a0 * b1
        if allowed == 2:
            hit += a1 * b1
        maximum = max(maximum, (hit, a, b))
    return maximum[0], ax * by, maximum[1], maximum[2]


def first(n, test):
    """Smallest admissible integer draw, or None for no feasible design."""
    if not test(n):
        return None
    low = -1
    while n - low > 1:
        mid = (low + n) // 2
        if test(mid):
            n = mid
        else:
            low = mid
    return n


def targeted(small, positive_small, positive_large, allowed, pairs):
    """Minimize the number of reference classifications at 5% worst risk."""
    designs = []
    n, m = positive_large, small - positive_small
    for x in range(n + 1):

        def qualifies(y, x=x):
            num, den, *_ = risk(n, m, x, y, pairs, allowed)
            return num * 20 <= den

        y = first(m, qualifies)
        if y is not None:
            designs.append((x + y, x, y))
    if not designs:
        return None
    _, x, y = min(designs)
    num, den, a, b = risk(n, m, x, y, pairs, allowed)
    p, q, *_ = risk(n, m, x, y, [(1, 1)], allowed)
    return dict(
        take_large=x,
        take_small=y,
        total=x + y,
        worst=num / den,
        adverse_large=a,
        adverse_small=b,
        one_each=p / q,
    )


def records(small, positive_small, large, positive_large):
    """Compare zero, at most one total, or one per audited group."""
    pairs = frontier(small, positive_small, large, positive_large)
    delta = min(a + b for a, b in pairs)
    base = dict(
        small=small,
        small_ec=positive_small,
        large=large,
        large_ec=positive_large,
        changes=delta,
        odds=(positive_large * (small - positive_small))
        / (positive_small * (large - positive_large))
        if positive_small and large > positive_large
        else None,
        ratio=positive_small * large / (positive_large * small)
        if positive_large
        else None,
    )
    if not delta:
        return []
    rows = []
    for allowed in [0, 1, 2]:

        def qualifies(nx, ny, x, y, pairs=pairs, k=allowed):
            num, den, *_ = risk(nx, ny, x, y, pairs, k)
            return num * 20 <= den

        solution = targeted(
            small, positive_small, positive_large, allowed, pairs
        )
        if solution is None:
            continue
        if allowed == 2:
            rows.append(dict(**base, allowed=allowed, **solution))
            continue
        uniform = first(
            small + large,
            lambda z, small=small, large=large, k=allowed: sum(
                ways(small + large, delta, z)[: 1 + k]
            )
            * 20
            <= comb(small + large, z),
        )
        rates = sorted(
            {
                Fraction(j, size)
                for size in [small, large]
                for j in range(size + 1)
            }
        )

        def balanced(i, rates=rates, qualifies=qualifies):
            f = rates[i]
            return qualifies(large, small, ceil(large * f), ceil(small * f))

        r = first(len(rates) - 1, balanced)
        z = rates[r]
        rows.append(
            dict(
                **base,
                allowed=allowed,
                **solution,
                uniform=uniform,
                balanced=ceil(large * z) + ceil(small * z),
            )
        )
    return rows


def design(counts):
    """Optimize tests for each flight in two complete integer solutions."""
    out = []
    for key, frame in counts.partition_by(
        ["flight", "side"], as_dict=True
    ).items():
        small = frame.filter(pl.col("j").is_between(-16, -9))
        large = frame.filter(pl.col("j").is_between(-8, -2))
        data = [x[c].sum() for x in (small, large) for c in ("count", "ec")]
        for result in records(*data):
            out.append(dict(flight=key[0], side=key[1], **result))
    return pl.DataFrame(out).sort("side", "allowed", "flight")


def rectangular(row, allowed):
    """Find one draw valid for all integer panels in a conservative box.

    At fixed small count the least favorable table has the fewest large
    positives and largest large count. For any larger number of large
    positives hold the number of true large positives fixed (or cap it at
    the new smaller label count). This removes potentially adverse labels
    in both audit groups. Then enumerate every possible small count.
    """
    n = row["large_ec_min"]
    e = row["ec"] - n
    large = row["large_max"]
    lo, hi = row["small_min"], row["small_max"]
    tables = [(s - e, frontier(s, e, large, n)) for s in range(lo, hi + 1)]
    delta = min(a + b for a, b in tables[0][1])
    valid = []
    for x in range(n + 1):

        def qualifies(y, x=x):
            for m, pairs in tables:
                num, den, _, _ = risk(n, m, x, min(y, m), pairs, allowed)
                if num * 20 > den:
                    return False
            return True

        y = first(hi - e, qualifies)
        if y is not None:
            valid.append((x + y, x, y))
    info = dict(
        **row,
        allowed=allowed,
        changes=delta,
        ratio=e * large / (n * lo),
        odds=n * (lo - e) / (e * (large - n)),
    )
    if valid:
        total, x, y = min(valid)
        worst = max(
            Fraction(*risk(n, m, x, min(y, m), pairs, allowed)[:2])
            for m, pairs in tables
        )
        info.update(total=total, take_large=x, take_small=y, worst=float(worst))
    return info


def audits(tables):
    """Price the test both with exact counts and on three count envelopes."""
    rows = [
        rectangular(row, allowed)
        for row in tables["count_limits"].iter_rows(named=True)
        for allowed in (0, 1, 2)
    ]
    return dict(
        relabel=design(tables["whole_counts"]),
        envelope=pl.DataFrame(rows, infer_schema_length=None),
    )
