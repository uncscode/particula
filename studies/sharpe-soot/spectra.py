"""Read fitted curves, quantify calibration sensitivity and test sparse fits."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import OptimizeWarning, linprog

FLAMES = (2, 5, 8, 9)
# Exclude all three Cheng panels from the BrC library. Includes laboratory
# and atmospheric alternatives and the pyrolysis-oil proxies.
BROWN = tuple(i for i in range(13, 37) if i not in (18, 33, 34))


def read_panels(folder):
    """Return curves in publication order with the printed axes."""
    info = pl.read_csv(folder / "panels.csv")
    raw = pl.read_csv(folder / "traces.csv")
    panels = {}
    for row in info.iter_rows(named=True):
        i = row["panel"]
        values = raw.filter(pl.col("panel") == i)
        x = values["x"].to_numpy()
        e = 278 + 42 * (x - row["x278"]) / (row["x320"] - row["x278"])
        panels[i] = (row, e, values)
    return panels


def normalized(panel, energy, curve="fit"):
    """Divide by the last visible fitted value. Fitted pre-edge is zero."""
    _, e, y = panel
    a = y[curve].to_numpy()
    return np.interp(energy, e, a, left=0) / a[-1]


def area(panel, floor=0.01):
    """Integrate visible envelopes above a height floor in plotted units."""
    row, e, y = panel
    peaks = []
    for name, region in [("aromatic", e <= 291), ("graphitic", e >= 295)]:
        u = y[name].to_numpy() / row["unit"]
        v = np.where(region & (u >= floor), u, 0)
        if v.max() < 0.020 or np.count_nonzero(v > 0.010) < 5:
            return None
        peaks.append(np.trapezoid(v, e))
    return peaks[1] / peaks[0]


def scores(panels, out):
    """Common shifts versus independent sample and graphite offsets."""
    offsets = np.arange(-30, 31) / 100
    y = np.stack([normalized(v, 285.4 + offsets) for v in panels.values()])
    score = y / y[2]
    rows, shifts = [], []
    for i, v in panels.items():
        row, e, raw = v
        ref = panels[3]
        mask = abs(offsets) <= 0.1
        j = i - 1
        a = y[j, mask]
        b = y[2, mask]
        points = raw["fit"].to_numpy()
        ep = ref[2]["fit"].to_numpy()

        def peak(u, grid):
            return u[(grid >= 284.7) & (grid <= 286)].max() / u[-1]

        def vertical(k, j=j, points=points, ep=ep):
            return (
                (y[j, 30] * points[-1] + k)
                / (points[-1] - k)
                / ((y[2, 30] * ep[-1] - k) / (ep[-1] + k))
            )

        rows.append(
            dict(
                panel=i,
                material=row["material"],
                group=row["group"],
                tag=row["figure"],
                temp_c=row["temp_c"],
                sp2=row["sp2"],
                q=y[j, 30],
                score=score[j, 30],
                low=a.min() / b.max() if i != 3 else 1.0,
                high=a.max() / b.min() if i != 3 else 1.0,
                pixel_low=vertical(-1) if i != 3 else 1.0,
                pixel_high=vertical(1) if i != 3 else 1.0,
                peak=peak(points, e) / peak(ep, ref[1]),
                with_dots=normalized(v, 285.4, "with_dots")
                / normalized(ref, 285.4, "with_dots"),
                area=area(v),
                floor_low=area(v, 0.005),
                floor_high=area(v, 0.015),
                graph_total=normalized(v, 307.0),
                carboxyl=normalized(v, 288.5),
            )
        )
        for dx, val in zip(offsets, score[j], strict=True):
            shifts.append(
                dict(panel=i, group=row["group"], shift=dx, score=val)
            )
    pl.DataFrame(rows).write_csv(out / "scores.csv")
    pl.DataFrame(shifts).write_csv(out / "shifts.csv")


def _solve(*args, **kwargs):
    """Request a single HiGHS worker. SciPy forwards this native option."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Unrecognized options detected: .*'threads': 1.*",
            category=OptimizeWarning,
        )
        return linprog(
            *args, **kwargs, method="highs-ds", options={"threads": 1}
        )


def mixture(y, matrix, keep, share=None, eps=None):
    """Return a minimum maximum residual or a maximum flame reference share.

    Each template is normalized by its carbon jump, so nonnegative weights
    sum to one. Fitting an edge signal is distinct from classifying a particle.
    """
    z = matrix[:, keep].T
    target = y[keep]
    n = z.shape[1]
    soot = (np.arange(n) < len(FLAMES)).astype(float)
    upper = np.vstack([z, -z])
    rhs = np.r_[target, -target]
    if eps is None:
        mat = np.c_[upper, -np.ones(len(upper))]
        eq = np.array([np.r_[np.ones(n), 0], np.r_[soot, 0]])
        opt = _solve(
            np.r_[np.zeros(n), 1], A_ub=mat, b_ub=rhs, A_eq=eq, b_eq=[1, share]
        )
        if not opt.success:
            raise ArithmeticError(opt.message)
        return opt.fun, opt.x[:-1]
    opt = _solve(
        -soot, A_ub=upper, b_ub=rhs + eps, A_eq=np.ones((1, n)), b_eq=[1]
    )
    if opt.status == 2:
        return None, None
    if not opt.success:
        raise ArithmeticError(opt.message)
    return -opt.fun, opt.x


def library(panels, e, host, mode, offset):
    """Interpolate templates onto the native energy grid, excluding Cheng."""
    labels = (*FLAMES, *BROWN)
    values = np.stack([normalized(panels[j], e + offset) for j in labels])
    values[:, 0] = 0
    values[:, -1] = 1
    if mode == "local":
        values = np.vstack([values, host])
        labels = (*labels, 0)
    return labels, values


def _save(components, curves, field, i, name, share, tags0, w, e, y, model):
    """Save the mixture weights and the resulting spectrum separately."""
    for j, v in zip(tags0, w, strict=True):
        if v > 0:
            components.append(
                dict(
                    field=field,
                    particle=i,
                    bands=name,
                    share=share,
                    panel=j,
                    weight=v,
                )
            )
    if field == 93 and i == 7:
        curves.extend(
            dict(
                bands=name,
                share=share,
                ev=x,
                observed=a,
                modeled=b,
            )
            for x, a, b in zip(e, y, model, strict=True)
        )


def unmix(data, panels, out):
    """Evaluate all full-stack carriers, retaining infeasible profiles."""
    fits, curves, components = [], [], []
    tags = (
        data.filter(pl.col("group") == "tag")
        .select("field", "particle")
        .unique()
        .sort("field", "particle")
    )
    for field, i in tags.rows():
        sel = data.filter(
            (pl.col("field") == field) & (pl.col("particle") == i)
        )
        tg, bg = [
            sel.filter(pl.col("group") == g).sort("ev")
            for g in ["tag", "other"]
        ]
        e = tg["ev"].to_numpy()
        np.testing.assert_array_equal(bg["ev"], e)

        def norm(a):
            v = a["od_sum"].to_numpy()
            return (v - v[0]) / (v[-1] - v[0])

        y = norm(tg)
        base = np.isin(e, [285.4, 306.778])
        bands = {"two": base, "extra": base | (e == 288.55), "scan": e >= 284.5}
        if [k.sum() for k in bands.values()] != [2, 3, 98]:
            raise ValueError("Unexpected native grid")
        for mode in ["local", "library"]:
            for shift in [0.0, -0.1, 0.1, -0.2, 0.2]:
                tags0, m = library(panels, e, norm(bg), mode, shift)
                for name, keep in bands.items():
                    row = dict(
                        field=field,
                        particle=i,
                        library=mode,
                        offset=shift,
                        bands=name,
                    )
                    for share in (0.0, 0.2, 1.0):
                        resid, w = mixture(y, m, keep, share=share)
                        model = w @ m
                        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-9)
                        np.testing.assert_allclose(
                            w[:4].sum(), share, atol=1e-9
                        )
                        np.testing.assert_allclose(
                            abs((model - y)[keep]).max(), resid, atol=1e-7
                        )
                        row[f"err_{int(share * 100)}"] = resid
                        if mode == "local" and shift == 0:
                            _save(
                                components,
                                curves,
                                field,
                                i,
                                name,
                                share,
                                tags0,
                                w,
                                e,
                                y,
                                model,
                            )
                    for eps in [0, 0.02, 0.05, 0.10, 0.15, 0.20]:
                        limit, _ = mixture(y, m, keep, eps=eps)
                        row[f"max_{round(100 * eps)}"] = limit
                    fits.append(row)
    pl.DataFrame(fits, infer_schema_length=None).write_csv(out / "fits.csv")
    pl.DataFrame(curves).write_csv(out / "witness.csv")
    pl.DataFrame(components).write_csv(out / "weights.csv")


def analyze(source, out):
    """Analyze the 57 plotted panels and four long-stack carriers."""
    panels = read_panels(source)
    scores(panels, out)
    unmix(pl.read_csv(source / "bands.csv"), panels, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    analyze(args.source, args.out)
