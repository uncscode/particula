"""Explore the direction of response after fixing the hot-rate fit."""

import numpy as np
import polars as pl
from heating import T_ROOM
from oracle import finite
from parcel import exchange


def sensitivity(number):
    """Vary properties independently. These runs do not refit any targets."""
    r = number.filter(pl.col("path") == "conversion").row(0, named=True)
    load = number["large_load"].filter(number["multiple"] == 1)[0] / 16
    h, e, factor, alpha = [
        v.ravel()
        for v in np.meshgrid(
            [80000.0, 100000.0, 120000.0, 140000.0, 160000.0],
            [100000.0, 120000.0, r["activation"], 160000.0],
            [0.01, 0.1, 0.25, 0.5, 1.0, 2.0],
            [0.01, 0.03, 0.1],
            indexing="ij",
        )
    ]
    f = np.full_like(h, r["inert"])
    k = factor * r["rate"]
    frames = []
    for duration in (3.1, 9.4):
        pair = []
        for peak, strip in ((508.15, 0.0), (573.15, 0.99)):
            result = exchange(
                f,
                400.0,
                alpha,
                k,
                load,
                capture=strip,
                diameter=400.0,
                small_nm=400.0,
                stretch=1.0,
                load_ratio=1.0,
                profile=[
                    (T_ROOM, peak, duration * 0.2),
                    (peak, peak, duration * 0.8),
                    (peak, T_ROOM, duration * 0.5),
                ],
                activation=e,
                enthalpy=h,
            )
            m, p = finite(
                (f, 400.0, alpha, k),
                np.full_like(h, 400.0),
                np.full_like(h, load),
                np.zeros_like(h),
                np.full_like(h, strip),
                np.full_like(h, duration / 0.9),
                spans=(0.18, 0.72, 0.45),
                activation=e,
                peak=peak,
                enthalpy=h,
            )
            error = np.maximum(
                abs(m - result["mass"][:, 0]), abs(p - result["product"][:, 0])
            )
            if not np.isfinite(error).all() or error.max() > 1e-7:
                raise ValueError(error.max())
            pair.append((result["mass"][:, 0], result["product"][:, 0], error))
        low, high = pair
        frames.append(
            pl.DataFrame(
                dict(
                    seconds=duration,
                    enthalpy=h,
                    activation=e,
                    multiple=factor,
                    alpha=alpha,
                    cooler=low[0],
                    hotter=high[0],
                    difference=high[0] - low[0],
                    share=high[1] / high[0],
                    ode_error=np.maximum(high[2], low[2]),
                )
            )
        )
    return pl.concat(frames)
