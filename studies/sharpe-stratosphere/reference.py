"""Check the legacy absorption proxy on a separate set of fitted spectra.

The inputs are pixel ordinates transcribed from Sharpe et al., Anal. Chem.,
10.1021/acs.analchem.6c04225.s001, Figs. S1 to S37. These checks have no
particle correspondence with the six stratosphere flights.
"""

from itertools import product

import numpy as np
import polars as pl
from evidence import DATA, read_table


def reference_spectra():
    """Normalize to SL-3 and vary axis, peak and endpoint readings."""
    data = read_table(DATA / "digitizations.zip", "spectra")
    assert data["panel"].to_list() == list(range(1, 38))
    assert data["label"][2] == "SL-3"

    def read(name):
        return data[name].to_numpy().astype(float)

    pre = np.where(read("start") - read("x0") > 2, read("y0"), read("pre"))
    post = read("post")
    peak = read("peak")

    def scaled(p, a, b, raw=False):
        assert (a > b).all()
        r = ((read("y0") if raw else a) - p) / (a - b)
        assert r[2] > 0
        return r / r[2]

    def residual(a, b):
        return ((8 * read("y301") + 6 * read("y315")) / 14 - read("y307")) / (
            a - b
        )

    # Independently perturb each ordinate, including the HOPG denominator.
    # Use a common energy shift for each spectrum and the standard.
    bounds = []
    for column in ["left", "peak", "right"]:
        trial = np.array(
            [
                (pre + da - read(column) - dp) / (pre + da - post - db)
                for da, db, dp in product([-1, 1], repeat=3)
            ]
        )
        bounds.extend(
            [trial.min(0) / trial[:, 2].max(), trial.max(0) / trial[:, 2].min()]
        )
    low = np.min(bounds, axis=0)
    high = np.max(bounds, axis=0)
    low[2] = high[2] = 1
    prominence = np.array(
        [
            (residual(pre, post) * (pre - post) + a) / (pre - post + b)
            for a, b in product([-2, 2], repeat=2)
        ]
    )
    return data.select("panel", "label", "group", "split").hstack(
        pl.DataFrame(
            dict(
                response=scaled(peak, pre, post),
                lower=low,
                upper=high,
                raw=scaled(peak, pre, post, True),
                nearest=scaled(peak, read("pre"), post),
                inner=scaled(peak, read("inner_pre"), read("inner_post")),
                prominence=residual(pre, post),
                prominence_low=prominence.min(0),
                prominence_high=prominence.max(0),
            )
        )
    )


def flight_spectra():
    """Apply three interpretations to Fig. S5B, using an external HOPG trace.

    All numbers are checks on visible mean spectra. The DCOTSS HOPG
    reference file and the masks used to construct these means are unknown.
    """
    data = DATA / "digitizations.zip"
    anchor = read_table(data, "spectra").row(2, named=True)
    assert anchor["label"] == "SL-3"
    scale = (anchor["pre"] - anchor["peak"]) / (anchor["pre"] - anchor["post"])
    rows = []

    def response(a, p, b):
        # Inputs are optical densities in arbitrary units.
        return np.array([p / (b - a), p / b, (p - a) / (b - a)])

    for row in read_table(data, "s5").iter_rows(named=True):
        pre, peak, post = (627 - row[k] for k in ("pre", "peak", "post"))
        raw, edge, diff = response(pre, peak, post) / scale
        values = []
        for key, pos in product(["left", "peak", "right"], ["", "inner_"]):
            for da, db, dp in product([-1, 1], repeat=3):
                ratios = response(
                    627 - row[pos + "pre"] + da,
                    627 - row[key] + dp,
                    627 - row[pos + "post"] + db,
                )
                # Independent one-pixel shifts in a different figure.
                for ref in ("left", "peak", "right"):
                    for ra, rb, rp in product([-1, 1], repeat=3):
                        value = (anchor["pre"] + ra - anchor[ref] - rp) / (
                            anchor["pre"] + ra - anchor["post"] - rb
                        )
                        values.append(ratios / value)
        lower, upper = np.min(values, axis=0), np.max(values, axis=0)
        rows.append(
            dict(
                flight=row["flight"],
                pre=pre / 557.5,
                peak=peak / 557.5,
                post=post / 557.5,
                hopg=scale,
                required_hopg=raw * scale / 0.35,
                raw=raw,
                edge=edge,
                difference=diff,
                raw_min=lower[0],
                raw_max=upper[0],
                edge_min=lower[1],
                edge_max=upper[1],
                diff_min=lower[2],
                diff_max=upper[2],
                cooh=(row["pre"] - row["cooh"]) / (post - pre) / scale,
                prominence=(
                    (8 * row["y301"] + 6 * row["y315"]) / 14 - row["y307"]
                )
                / (post - pre),
            )
        )
    return pl.DataFrame(rows)
