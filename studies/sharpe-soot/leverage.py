"""Test dependence on individual calibration spectra and the template pair."""

from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from crossover import setup, si
from recalibrate import optimal
from scipy.optimize import brentq
from visibility import references, single


def leverage(folder):
    """Remove one fitted score or substitute the discrepant marker."""
    ref = (
        pl.read_csv(folder / "paper_scores.csv")
        .filter(method="fit", offset=0.0, loss=0.0)
        .filter(pl.col("panel") <= 37)
        .sort("panel")
    )
    v, h = setup(folder)
    score = si(0.1, v, h, 2.0)["peak"]
    for omitted in [-12, *range(38)]:
        t = ref.filter(pl.col("panel") != omitted)
        x = t["peak"].to_numpy().copy()
        if omitted == -12:
            x[11] = t["marked"][11]
        low, cut, high, n, _ = optimal(x, t["r_high"].to_numpy())
        f = brentq(
            lambda u, cut=cut: si(u, v, h, 2.0)["peak"] - cut, 1e-7, 1 - 1e-7
        )
        yield dict(
            omitted=omitted,
            low=low,
            cut=cut,
            high=high,
            errors=n,
            cross=f,
            detect=score > cut,
        )


def sweep(folder):
    """Repeat the map at fixed geometry for all labelled SC and BrC pairs."""
    refs = references(folder)
    t = pl.read_csv(folder / "panels.csv")
    ids = t.filter(group="SC")["panel"].to_list()
    organic = t.filter(group="BrC")["panel"].to_list()
    np.testing.assert_equal([len(ids), len(organic)], [8, 24])
    for pair in product(ids, organic):
        yield from single(200, 0.1, 2.0, "core", refs, pair)


def main(folder):
    """Retain both leverage diagnostics and all binary map outcomes."""
    pl.DataFrame(list(leverage(folder))).write_csv(folder / "leverage.csv")
    pl.DataFrame(list(sweep(folder))).write_csv(folder / "pairs.csv")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
