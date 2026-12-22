"""Refit the published total without one or the other post-edge feature.

The supplementary information, p. 8, describes the need for both features.
The inputs here are rasterized *fitted* spectra, not independent observations.
"""

import numpy as np
import polars as pl
from profiles import CENTRES, DELTA, HI, LO, _optimize, evaluate, fit
from spectra import read_panels


def solve(e, y, z, drop, wide):
    """Keep all S3 terms except the named one, freezing its unused shape."""
    low = np.r_[np.zeros(13), CENTRES - DELTA, LO, 0.0]
    high = np.r_[np.full(13, 4.0), CENTRES + DELTA, HI, 0.03]
    if wide:
        high[37:39] = 30
        high[-1] = 0.06
    active = np.ones(len(z), bool)
    z = np.clip(z, low, high)
    if drop:
        z[drop - 1] = 0
        active[[drop - 1, drop + 12, drop + 25]] = False
    return _optimize(e, y, z, low, high, active, None)


def fits(e, y, wide, starts):
    """Allow the remaining peaks to change and warm-start the full fit."""
    omitted = {}
    for drop in (12, 13):
        trials = [solve(e, y, z, drop, wide) for z in starts]
        omitted[drop] = min(trials, key=lambda q: q.cost)
    guesses = [*starts, *(q.x for q in omitted.values())]
    full = min((solve(e, y, z, 0, wide) for z in guesses), key=lambda q: q.cost)
    for drop in (12, 13):
        other = solve(e, y, full.x, drop, wide)
        if other.cost < omitted[drop].cost:
            omitted[drop] = other
        if omitted[drop].cost < full.cost:
            final = solve(e, y, omitted[drop].x, 0, wide)
            full = min(full, final, key=lambda q: q.cost)
    return {0: full, **omitted}


def run(data, out):
    """Express residuals in the vertical pixel units of each original panel."""
    results = []
    curves = []
    for i, (row, e, raw) in read_panels(data).items():
        total = raw["fit"].to_numpy()
        blue = raw["blue"].to_numpy()
        visible = (e >= 295) & np.isfinite(blue)
        scale = total[-1]
        y = total / scale
        starts = [fit(e, y, None, seed).x for seed in (0, 1)]
        for wide in (False, True):
            candidates = fits(e, y, wide, starts)
            starts = [v.x for v in candidates.values()]
            for drop, opt in candidates.items():
                fitted = evaluate(e, opt.x, None)[0] * scale
                err = fitted - total
                if drop and opt.x[drop - 1] != 0:
                    raise ArithmeticError("Excluded peak changed")
                results.append(
                    dict(
                        panel=i,
                        group=row["group"],
                        wide=wide,
                        drop=drop,
                        n=len(e),
                        success=opt.success,
                        steps=opt.nfev,
                        all_px=np.sqrt(np.mean(err**2)),
                        post_px=np.sqrt(np.mean(err[e >= 295] ** 2)),
                        max_post_px=np.abs(err[e >= 295]).max(),
                        h12=opt.x[11],
                        h13=opt.x[12],
                        width12=opt.x[37],
                        width13=opt.x[38],
                        decay=opt.x[-1],
                        blue_columns=int(visible.sum()),
                        blue_px=np.sqrt(
                            np.mean((fitted[visible] - blue[visible]) ** 2)
                        )
                        if visible.any()
                        else None,
                    )
                )
                if i in (2, 8, 9, 13, 33):
                    curves.extend(
                        dict(panel=i, wide=wide, drop=drop, ev=ev, model_px=m)
                        for ev, m in zip(e, fitted, strict=True)
                        if ev >= 295
                    )
    pl.DataFrame(results).write_csv(out / "omissions.csv")
    pl.DataFrame(curves).write_csv(out / "omission_curves.csv")
