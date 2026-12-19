"""Separate tests on Wei et al. (2026) data, doi:10.6084/m9.figshare.31131391.v1.

The field response and the known-model exercises have separate targets.
No urban values calibrate the stratospheric population.
"""

import numpy as np
import polars as pl
from design import liu_fraction
from eccentric import cross_sections
from evidence import DATA, read_table
from particula.optics import get_mie_efficiencies
from scipy.optimize import linprog

CASES = (1, 2, 3)
MASSES = (4.35, 9.38)
INTERVALS = ((0.5, 1.0), (2.0, 4.0), (6.0, 8.0))


def geometry(mass, ratio):
    """Total mass in fg, coating/core mass ratio, diameters in nm."""
    bc = mass / (1 + ratio)
    c = np.cbrt(6e6 * bc / (1.8 * np.pi))
    d = np.cbrt(6e6 * bc * (1 / 1.8 + ratio / 1.5) / np.pi)
    return bc, c, d


def mac(mass, ratio):
    """630 nm, area per mass of BC in m²/g. Last column is a hybrid proxy."""
    bc, c, d = geometry(mass, ratio)
    core = 1.85 + 0.71j
    u = np.linspace(0, 0.995, 21) * (1 - c / d)
    optical = (
        cross_sections(d, 630, c / d, u, 1.5, core, 28, 14)[:, 2] * 0.001 / bc
    )
    bare = (
        get_mie_efficiencies(c * 5e-10, 630e-9, core).absorption
        * np.pi
        * c
        * c
        * 0.00025
        / bc
    )
    hybrid = bare + liu_fraction(ratio) * (optical[0] - bare)
    return np.r_[optical, hybrid]


def extrema(keys, truth, values):
    """Range of linear functional for fixed keys, allowing any state mix."""

    def minimum(x):
        result = linprog(x, A_eq=keys, b_eq=keys @ truth)
        if not result.success:
            raise ArithmeticError(result.message)
        return result.fun

    lo = minimum(values.min(axis=1))
    hi = -minimum(-values.max(axis=1))
    assert lo - 1e-6 <= truth @ values[:, 0] <= hi + 1e-6
    return lo, hi


def affine(keys, values):
    """Fit a uniform bound on any distribution, before using case weights."""
    design = keys.T
    mat = np.vstack([design, -design])
    target = np.r_[values.min(axis=1), -values.max(axis=1)]
    result = linprog(
        np.r_[np.zeros(keys.shape[0]), 1],
        A_ub=np.column_stack([mat, -np.ones(len(target))]),
        b_ub=target,
        bounds=(None, None),
    )
    if not result.success:
        raise ArithmeticError(result.message)
    center = design @ result.x[:-1]
    assert abs(np.max(abs(values - center[:, None])) - result.fun) < 1.0e-6
    return center, result.fun


def blocks(mass, bc, c):
    """Mean BC and mass shares in each total mass group, and global D43."""
    group = np.array([mass == v for v in np.unique(mass)], float)
    return np.vstack([group, group / bc, c / 100.0])


def transfer(source):
    table = read_table(source, "wei_weights")
    mass, ratio = table.select("mp_fg", "ratio").to_numpy().T
    bc, c, d = geometry(mass, ratio)
    values = np.array([mac(m, r) for m, r in zip(mass, ratio, strict=True)])
    keys = blocks(mass, bc, c)
    estimates = {}
    models = {
        "center": values[:, :1],
        "offset": values[:, :-1],
        "hybrid": values[:, [-1]],
        "uncertain": values,
    }
    for tag, model in models.items():
        estimates[tag] = affine(keys, model)
    ranges = []
    predictions = []
    for case in CASES:
        counts = table[f"case{case}"].to_numpy().copy()
        uniform = np.zeros_like(values)
        for m in MASSES:
            s = mass == m
            assert abs(counts[s].sum() - 1) < 1e-6 and np.all(counts[s] >= 0)
            counts[s] /= counts[s].sum()
            mean_mass = counts[s] @ bc[s]
            uniform[s] = mac(m, m / mean_mass - 1)
        # Equal numbers per mass group is an experiment, not a measured ratio.
        for m in (*MASSES, 0.0):
            s = (mass == m) | (m == 0)
            w = counts[s] * bc[s]
            w /= w.sum()
            a = blocks(mass[s], bc[s], c[s])
            for tag, model in models.items():
                lo, hi = extrema(a[:-1], w, model[s])
                lo2, hi2 = extrema(a, w, model[s])
                assert lo <= lo2 + 1.0e-6 and hi >= hi2 - 1.0e-6
                ranges.append(
                    dict(
                        case=case,
                        mp_fg=m,
                        mode=tag,
                        d43_nm=w @ c[s],
                        base_low=lo,
                        base_high=hi,
                        base_width=hi - lo,
                        low=lo2,
                        high=hi2,
                        width=hi2 - lo2,
                        retained=(hi2 - lo2) / (hi - lo),
                    )
                )
        for tag, (fit, radius) in estimates.items():
            for actual, j in (("center", 0), ("edge", -2), ("hybrid", -1)):
                observed = w @ values[:, j]
                if (
                    tag == actual
                    or tag == "uncertain"
                    or (tag == "offset" and actual != "hybrid")
                ):
                    assert abs(w @ fit - observed) <= radius + 1e-6
                predictions.append(
                    dict(
                        case=case,
                        assumed=tag,
                        truth=actual,
                        modeled=observed,
                        estimate=w @ fit,
                        limit=radius,
                        uniform_center=w @ uniform[:, 0],
                        uniform_liu=w @ uniform[:, -1],
                    )
                )
    return dict(
        transfer=pl.DataFrame(ranges), predictions=pl.DataFrame(predictions)
    )


def hourly(source):
    """Measured enhancements, then comparisons only on co-present hours."""
    t = read_table(source, "wei_time")
    assert t.height == 979 and t["measured"].count() == 733
    rows = []
    all_keys = [
        "measured",
        "uniform",
        "resolved",
        "empirical",
        "mean_limits",
        "liu17",
        "liu20",
    ]
    for case in (0, *CASES):
        group = t.filter(pl.col("case") == case) if case else t
        for k in (1, 4, 7):
            subset = group.drop_nulls((["mr"] if k > 1 else []) + all_keys[:k])
            for key in all_keys[:k]:
                delta = (subset[key] - subset["measured"]).to_numpy()
                rows.append(
                    dict(
                        case=case,
                        selection=k,
                        n=subset.height,
                        series=key,
                        mean=subset[key].mean(),
                        mae=np.abs(delta).mean(),
                        bias=delta.mean(),
                    )
                )
    return pl.DataFrame(rows)


def scatter(mass, ratio, host=1.48, core=2.26 + 1.26j, offsets=None):
    """1064 nm total scattering over the entire solid angle."""
    _, c, d = geometry(mass, ratio)
    u = np.linspace(0, 0.995, 21) if offsets is None else offsets
    sca = cross_sections(d, 1064, c / d, u * (1 - c / d), host, core, 28, 14)[
        :, 1
    ]
    return sca


def scattering(source):
    """Check absolute denominator and contrast among cases at fixed setpoints."""
    table = read_table(source, "wei_scatter")
    rows = []
    for group in table.partition_by(["mp_fg", "ratio"]):
        if len(group) != 3:
            continue
        a = group.sort("case")
        m, r = a.select("mp_fg", "ratio").row(0)
        values = a["sheet_ratio"].to_numpy()
        raw = a["sheet_cross"].to_numpy()
        y = scatter(m, r)
        assert np.all(values > 0) and np.all(raw > 0)
        # Contrast among depositions at the same tabulated setpoint.
        mr = next(
            (left for left, right in INTERVALS if left <= r < right), None
        )
        if mr is None:
            continue
        variant = np.r_[
            y,
            scatter(m, r, 1.42),
            scatter(m, r, 1.55),
            scatter(m, r, 1.48, 1.95 + 0.79j),
        ]
        band = np.r_[y, scatter(m, r - 0.1), scatter(m, r + 0.1)]
        rows.append(
            dict(
                mp_fg=m,
                ratio=r,
                start=mr,
                case1=values[0],
                case2=values[1],
                case3=values[2],
                rel_min=y.min() / y[0],
                rel_max=y.max() / y[0],
                contrast=values.max() / values.min(),
                implied_scale=np.median(raw / values / y[0]),
                spread_denominator=np.ptp(raw / values) / np.mean(raw / values),
                raw_contrast=raw.max() / raw.min(),
                model=y.max() / y.min(),
                indices=variant.max() / variant.min(),
                subbin=band.max() / band.min(),
            )
        )
    t = pl.DataFrame(rows)
    medians = []
    for m in MASSES:
        for left, right in INTERVALS:
            sub = t.filter((pl.col("mp_fg") == m) & (pl.col("start") == left))
            for case in CASES:
                obs = sub[f"case{case}"].to_numpy()
                lo = sub["rel_min"].to_numpy()
                hi = sub["rel_max"].to_numpy()
                medians.append(
                    dict(
                        mp_fg=m,
                        start=left,
                        stop=right,
                        case=case,
                        n=len(obs),
                        median=np.median(obs),
                        low=np.median(lo),
                        high=np.median(hi),
                        within=np.mean((0.9 * lo <= obs) & (obs <= 1.1 * hi)),
                        below=np.median(obs) < 0.9 * np.median(lo),
                    )
                )
    angular = []
    phase = read_table(source, "phase")
    for block in phase.partition_by(["mp_fg", "ratio"]):
        m, r = block.select("mp_fg", "ratio").row(0)
        _, _, d = geometry(m, r)
        target = scatter(m, r, offsets=block["relative"].to_numpy()) / (
            np.pi * d * d / 4
        )
        q = block["q_sca"].to_numpy()
        for angle in (45, 135):
            for sign in (-1, 0, 1):
                y = (
                    q
                    * block[f"s{angle}"].to_numpy()
                    * (1 + sign * block[f"p{angle}"].to_numpy())
                )
                angular.append(
                    dict(
                        mp_fg=m,
                        ratio=r,
                        angle=angle,
                        sign=sign,
                        spread=y.max() / y.min(),
                        q_error=np.max(abs(q / target - 1)),
                        previous_error=np.max(
                            abs(block["q_previous"].to_numpy() / target - 1)
                        ),
                    )
                )
    return dict(
        scatter=t,
        scatter_bins=pl.DataFrame(medians),
        angular=pl.DataFrame(angular),
    )


def evaluate(source=DATA / "digitizations.zip"):
    return {**transfer(source), **scattering(source), "hourly": hourly(source)}
