"""Constrain candidate optical-depth scales with the published SI markers.

Pair only the first 28 entries by published rank (their area ratios are
nonzero). Vary energy registration coherently across all these materials.
The RMS comparisons are descriptive, without independently known errors.
"""

from pathlib import Path

import numpy as np
import polars as pl

KEYS = ["plotted", "peak", "four", "jump"]


def compare(t):
    """Evaluate fixed scales, then test a single recalibrated multiplier."""
    for q in t.partition_by("method", "offset"):
        q = q.sort("panel")
        np.testing.assert_array_equal(q["panel"], np.arange(1, 29))
        y = q["marked"].to_numpy()
        for k in KEYS:
            x = q[k].to_numpy()
            c = x @ y / (x @ x)
            leave = (x @ y - x * y) / (x @ x - x * x)
            yield dict(
                method=q["method"][0],
                offset=q["offset"][0],
                scale=k,
                n=len(x),
                rmse=np.mean((y - x) ** 2) ** 0.5,
                mae=np.mean(abs(y - x)),
                maxerr=abs(y - x).max(),
                gain=c,
                adjusted=np.mean((y - c * x) ** 2) ** 0.5,
                loo=np.mean((y - leave * x) ** 2) ** 0.5,
                changes=np.sum((y > 0.1) != (x > 0.1)),
            )


def profile(data):
    """Allow a different small energy shift for every plotted spectrum."""
    t = data.filter(method="fit")
    for k in KEYS:
        a, b, hits = [], [], 0
        for p in t.partition_by("panel"):
            v = p[k].to_numpy()
            y = p["marked"][0]
            a.append(np.min(abs(v - y)))
            b.append(np.ptp(v))
            hits += int(v.min() <= y <= v.max())
        yield dict(
            scale=k,
            median_span=np.median(b),
            covered=hits,
            nearest_rms=np.mean(np.square(a)) ** 0.5,
        )


def main(folder):
    """Keep common shifts separate from optimistic per-material tuning."""
    t = pl.read_csv(folder / "paper_scores.csv").filter(
        pl.col("marked").is_not_null(), loss=0.0
    )
    pl.DataFrame(list(compare(t))).write_csv(folder / "divisors.csv")
    pl.DataFrame(list(profile(t))).write_csv(folder / "divisor_shifts.csv")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
