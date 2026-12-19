"""Sharp bounds on the rank trend with unmeasured outcomes and response drift.

For a fixed volatility ranking, maximize agreement over every permissible
order of the abundance changes. Optimize the reverse ranking for the lower
bound. Ties at interval endpoints may be resolved either way, as a limit.
"""

from functools import lru_cache
from itertools import permutations
from math import comb

import numpy as np
import polars as pl
from sheridan import R


def signed_order(order):
    """Kendall numerator with items indexed in increasing volatility."""
    return sum(
        1 if a < b else -1 for i, a in enumerate(order) for b in order[i + 1 :]
    )


def maximize(changes, half_width):
    """Maximize the signed concordance count. Missing values are NaN."""
    n = len(changes)
    target = (1 << n) - 1
    required = []
    last = -1
    for i, x in enumerate(changes):
        if np.isnan(x):
            # Unconstrained items can always appear in index order. Swapping
            # an inverted pair improves agreement and changes no constraint.
            required.append(0 if last < 0 else 1 << last)
            last = i
        else:
            required.append(
                sum(
                    1 << j
                    for j, y in enumerate(changes)
                    if x - y > 2 * half_width + 1e-13
                )
            )

    @lru_cache(maxsize=500000)
    def best(done):
        if done == target:
            return 0, -1
        top = -n * n
        pick = -1
        for i, prev in enumerate(required):
            bit = 1 << i
            if done & bit or prev & ~done:
                continue
            gain = done.bit_count() - 2 * (done >> i).bit_count()
            now = gain + best(done | bit)[0]
            if now > top:
                top, pick = now, i
        return top, pick

    maximum = best(0)[0]
    order = []
    state = 0
    while state != target:
        i = best(state)[1]
        order.append(i)
        state |= 1 << i
    best.cache_clear()
    assert signed_order(order) == maximum
    floor = -np.inf
    for i in order:
        if np.isfinite(changes[i]):
            floor = max(floor, changes[i] - half_width)
            assert floor <= changes[i] + half_width + 1e-12
    return maximum, order


def brute_check():
    """Enumerate small cases including arbitrary missing entries."""
    for seed in range(6):
        y = np.random.default_rng(seed).normal(size=7)
        y[[1, 6]] = np.nan
        for width in (0.0, 0.2, 0.8):
            expected = max(
                signed_order(p)
                for p in permutations(range(len(y)))
                if not any(
                    y[a] - y[b] > 2 * width
                    for i, a in enumerate(p)
                    for b in p[i + 1 :]
                )
            )
            assert maximize(y, width)[0] == expected


def critical(values):
    """Find the smallest change to the order constraints allowing zero."""
    y = values[np.isfinite(values)]
    grid = np.unique(abs(y[:, None] - y[None, :]) / 2)
    base, order = maximize(values, 0.0)
    if base >= 0:
        return 0.0, base, base, order
    left = 0
    right = 1
    while maximize(values, grid[right])[0] < 0:
        left = right
        right = min(2 * right, len(grid) - 1)
        if right == left:
            raise ValueError("No feasible reversal.")
    while right - left > 1:
        mid = (left + right) // 2
        if maximize(values, grid[mid])[0] >= 0:
            right = mid
        else:
            left = mid
    before = maximize(values, grid[left])[0]
    after, order = maximize(values, grid[right])
    assert before < 0 <= after
    return grid[right], before, after, order


def audit(b1, shared):
    """Screen on B1 alone. The response is never used to define eligibility."""
    brute_check()
    response = {
        r["row1"]: np.log10(r["xi2"] / r["xi1"])
        for r in shared.iter_rows(named=True)
    }
    rows = []
    witness = []
    for subset in ("matched", "initial", "unfiltered"):
        keep = b1
        if subset != "unfiltered":
            keep = keep.filter(pl.col("within"))
        if subset == "matched":
            keep = keep.filter(pl.col("row").is_in(list(response)))
        for temp in (298, 423, 523, 623):
            for exponent in (0.0, 1.5):
                scores = (
                    keep["c"].to_numpy()
                    + keep["h"].to_numpy()
                    * 1e3
                    / R
                    / np.log(10)
                    * (1 / 298 - 1 / temp)
                    - exponent * np.log10(keep["mw"].to_numpy())
                )
                assert len(np.unique(scores)) == len(scores)
                ids = keep["row"].to_numpy()[np.argsort(scores)]
                obs = np.array([response.get(i, np.nan) for i in ids])
                top, _ = maximize(obs, 0.0)
                bottom = -maximize(obs[::-1], 0.0)[0]
                n = len(ids)
                pairs = comb(n, 2)
                delta, below, above, order = critical(obs)
                rows.append(
                    dict(
                        subset=subset,
                        n=n,
                        missing=int(np.isnan(obs).sum()),
                        temp=temp,
                        exponent=exponent,
                        low=bottom / pairs,
                        high=top / pairs,
                        delta=delta,
                        gain=10**delta,
                        below=below,
                        above=above,
                        pairs=pairs,
                    )
                )
                if temp == 623 and exponent == 0 and subset != "unfiltered":
                    # A feasible weak order at the threshold. Move each detected
                    # value to the first available point without leaving its band.
                    floor = min(obs[np.isfinite(obs)]) - delta - 0.1
                    for idx, i in enumerate(order):
                        if np.isfinite(obs[i]):
                            floor = max(floor, obs[i] - delta)
                        witness.append(
                            dict(
                                subset=subset,
                                position=idx + 1,
                                row=int(ids[i]),
                                rank=i + 1,
                                measured=obs[i],
                                limit=floor,
                            )
                        )
    return {
        "rank_bounds": pl.DataFrame(rows),
        "rank_witness": pl.DataFrame(witness),
    }
