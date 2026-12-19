"""Explicit populations with integer carriers and identical 3D displacements."""

from itertools import product

import numpy as np
import polars as pl
from constraints import RHO_EC, RHO_HOST, projection
from eccentric import cross_sections
from evidence import DATA, read_table
from inverse import counts
from scipy.optimize import brentq


def integer_carriers(source=DATA / "digitizations.zip"):
    """Use both extrema of the shaded count subject to the OVF check."""

    def read(key):
        return read_table(source, key)

    bars = read("bars").filter(
        (pl.col("occupied") == 1) & (pl.col("flight") > 0)
    )
    for key in ("classes", "ovf2"):
        bars = bars.join(
            read(key), on=["flight", "j"], how="left", validate="1:1"
        )
    records = (
        read("flights")
        .join(read("frame"), on="flight")
        .join(read("s2"), on="flight")
    )
    results = []
    ranges = []
    for f in records.sort("flight").iter_rows(named=True):
        panel = bars.filter(flight=f["flight"]).sort("j")
        width = f["inset_bottom"] - f["inset_top"]
        target = np.array([f[f"b{k}"] for k in range(6)])
        assert panel["j"].max() <= -2
        for pixels, margin in ((3, 8), (3, 0), (4, 0)):
            row = dict(
                flight=f["flight"], pixels=pixels, ovf=margin, ec=f["ec"]
            )
            for key in ("small", "large", "large_ec"):
                for sign, edge in ((1, "min"), (-1, "max")):
                    value = counts(
                        panel,
                        f,
                        width,
                        sign=sign,
                        pixels=pixels,
                        ovf=(target, margin) if margin else None,
                        quantity=key,
                    )
                    row[key + "_" + edge] = round(value)
            ranges.append(row)
        for sign in (1, -1):
            x = counts(
                panel, f, width, sign=sign, ovf=(target, 8), return_classes=True
            )
            assert x is not None and x[:, 3].sum() == f["ec"]
            for j, bins in zip(panel["j"], x, strict=True):
                assert j >= -16 or bins[3] == 0
                results.append(
                    dict(
                        flight=f["flight"],
                        side="minimum" if sign == 1 else "maximum",
                        j=j,
                        d_nm=1000 * 10 ** ((float(j) + 0.5) / 16),
                        count=int(bins.sum()),
                        oc=int(bins[0]),
                        ocin=int(bins[1]),
                        inorganic=int(bins[2]),
                        ec=int(bins[3]),
                    )
                )
    return pl.DataFrame(results), pl.DataFrame(ranges)


def load(d, c):
    """EC mass fraction in each host, including the displaced matrix."""
    e = RHO_EC * c**3
    return e / (e + RHO_HOST * (d**3 - c**3))


def placement(d, a, b, y):
    """Use exactly the same radial offset on corresponding whole carriers."""
    limit = 0.975 - np.maximum(a, b) / d
    assert min(limit) >= 0.1 - 1e-10
    fractions = np.arange(1, 1001) / 1000
    edges = np.arange(1, 10) / 10
    predicted = projection((limit[None, :] * fractions[:, None]).ravel(), edges)
    predicted = predicted.reshape(9, len(fractions), len(d)).mean(axis=2)
    errors = np.max(abs(predicted - y[:, None]), axis=0)
    k = np.argmin(errors)
    return limit * fractions[k], fractions[k], errors[k]


def areas(d, c, u):
    """550 nm orientation-averaged absorption for each whole carrier in nm²."""
    out = np.zeros(len(d))
    for D, C in np.unique(np.column_stack([d, c]), axis=0):
        select = (d == D) & (c == C)
        out[select] = cross_sections(
            D, 550, C / D, u[select], order=28, inner=14
        )[:, 2]
    return out


def inverse(g):
    """Convert the observed mass fraction to an equivalent radius ratio."""
    return np.cbrt(
        np.maximum(g, 0) * RHO_HOST / (RHO_EC - (RHO_EC - RHO_HOST) * g)
    )


def assign(d, heights, hidden, order, minimum, power, target, rounding):
    """Fit each flight before looking at positions or cross sections.

    The two samples share each visible stripe and all corresponding core
    masses. On hidden carriers, redistribute EC within each host cell from
    equal load to filling each core to capacity in turn.
    """
    n = len(d)
    m = len(heights)
    if hidden == "largest":
        ids = np.arange(m)
    elif hidden == "smallest":
        ids = np.arange(n - m, n)
    else:
        ids = np.floor((np.arange(m) + 0.5) * n / m).astype(int)
    assert len(np.unique(ids)) == m
    free = np.ones(n, bool)
    free[ids] = False
    heights = np.sort(heights)[::order]
    caps = np.minimum(300, d * np.where(free, 0.75, 0.875))
    if np.any(caps < minimum):
        return "floor"
    low = np.full(n, float(minimum))
    low[ids] = np.maximum(minimum, d[ids] * inverse(heights - 0.025))
    high = caps.copy()
    high[ids] = np.minimum(high[ids], d[ids] * inverse(heights + 0.025))
    if np.any(low > high + 1e-8):
        return "stripe"

    def fixed(delta):
        return np.clip(d[ids] * inverse(heights + delta), low[ids], high[ids])

    def av(x):
        return np.mean(load(d, x))

    if av(low) > target + rounding or av(high) < target - rounding:
        return "S4"

    def mean_fixed(delta, base):
        c = base.copy()
        c[ids] = fixed(delta)
        return av(c) - target

    delta = 0.0
    if mean_fixed(0.0, low) > 0:
        delta = (
            -0.025
            if mean_fixed(-0.025, low) > 0
            else brentq(mean_fixed, -0.025, 0, args=(low,))
        )
    if mean_fixed(0.0, high) < 0:
        delta = (
            0.025
            if mean_fixed(0.025, high) < 0
            else brentq(mean_fixed, 0, 0.025, args=(high,))
        )
    high[ids] = low[ids] = fixed(delta)
    strata = [np.flatnonzero(free & (d == size)) for size in np.unique(d[free])]

    def pair(scale):
        a = np.clip(scale * (d / 300) ** power, low, high)
        b = low.copy()
        for group in strata:
            capacity = high[group] ** 3 - low[group] ** 3
            v = np.sum(a[group] ** 3 - low[group] ** 3)
            b[group] = np.cbrt(
                low[group] ** 3
                + np.clip(v - np.r_[0, np.cumsum(capacity)[:-1]], 0, capacity)
            )
        return a, b

    def residual(scale):
        a, b = pair(scale)
        return 0.5 * (av(a) + av(b)) - target

    if residual(0) >= 0:
        scale = 0
    elif residual(3000) <= 0:
        scale = 3000
    else:
        scale = brentq(residual, 0, 3000)
    a, b = pair(scale)
    bounds = np.zeros(n)
    bounds[ids] = heights
    for c in (a, b):
        assert abs(av(c) - target) <= rounding + 1e-8
        assert np.max(abs(load(d[ids], c[ids]) - heights)) <= 0.025 + 1e-8
        assert np.all(c >= minimum - 1e-8) and np.all(c <= caps + 1e-8)
    for group in strata:
        assert np.isclose(sum(a[group] ** 3), sum(b[group] ** 3), rtol=1e-9)
    return np.column_stack([d, a, b, bounds])


def tail(u, h):
    """Smaller of two exact Poisson-binomial tails at each radial edge."""
    # Allow for the one extra mark in the more favorable direction.
    result = []
    for j in range(1, 10):
        count = round(136 * (1 - h[j - 1]))
        y = np.sqrt(np.maximum(0, 1 - (j / (10 * u)) ** 2))
        pv = [1.0]
        for t in y:
            pv = np.convolve(pv, [1 - t, t])
        result.append(min(sum(pv[max(0, count - 1) :]), sum(pv[: count + 1])))
    return np.array(result)


def whole(tables, source=DATA / "digitizations.zip"):
    """Evaluate 48 allocation scenarios, screening before optics."""
    rows = []
    states = []
    counts, ranges = integer_carriers(source)
    flights = read_table(source, "flights").sort("flight")
    stripes = read_table(source, "stripes")
    h = tables["offset"]["p"].to_numpy().cumsum()[:-1]
    for side, hidden, order, minimum, power in product(
        ("minimum", "maximum"),
        ("largest", "smallest", "even"),
        (-1, 1),
        (40, 80),
        (0, 1),
    ):
        info = dict(
            side=side, hidden=hidden, order=order, minimum=minimum, power=power
        )
        data = []
        fails = []
        for row in flights.iter_rows(named=True):
            f = row["flight"]
            x = counts.filter(flight=f, side=side)
            d = np.repeat(x["d_nm"].to_numpy(), x["ec"].to_numpy())
            heights = stripes.filter(flight=f)["ec_px"].to_numpy() / 313
            scale = row["n_stxm"] / row["ec"]
            t = assign(
                d,
                heights,
                hidden,
                order,
                minimum,
                power,
                scale * row["ec_pct"] / 100,
                scale * 0.0005,
            )
            if isinstance(t, str):
                fails.append(str(f) + t)
            else:
                data.append(np.column_stack([np.full(len(t), f), t]))
        key = len(rows)
        rows.append(dict(index=key, **info, fail=" ".join(fails)))
        if fails:
            continue
        flight, d, a, b, g = np.vstack(data).T
        u, r, err = placement(d, a, b, h)
        tests = tail(u, h)
        mu = np.pi / 4 * u.mean()
        rows[-1].update(
            fraction=r,
            error=err,
            mean=mu,
            worst=tests.min(),
            edge=(tests.argmin() + 1) / 10,
        )
        if tests.min() >= 0.005 and err <= 0.116 and abs(mu - 0.40) <= 0.02:
            m = RHO_EC * np.pi / 6 * sum(a**3) * 1e-3
            aa, bb = areas(d, a, u), areas(d, b, u)
            rows[-1].update(
                mac_a=aa.sum() / m,
                mac_b=bb.sum() / m,
                d43_a=sum(a**4) / sum(a**3),
                d43_b=sum(b**4) / sum(b**3),
                gap=sum(aa - bb) / m,
            )
            states.append(
                pl.DataFrame(
                    dict(
                        flight=flight.astype(int),
                        d_nm=d,
                        c_a=a,
                        c_b=b,
                        observed_fraction=g,
                        u=u,
                        area_a=aa,
                        area_b=bb,
                    )
                ).with_columns(index=pl.lit(key))
            )
    return dict(
        whole_counts=counts,
        count_limits=ranges,
        whole=pl.DataFrame(rows, infer_schema_length=None),
        whole_carriers=pl.concat(states),
    )
