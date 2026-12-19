"""A pair of indistinguishable isotope histories with different accessible masses.

The vapor conductance for the full population is k. A tracer sees a*k
and k*K/M. Relative to a unit particle dose, the initial accessible
inventory b may differ from the mobile host fraction a.
"""

import numpy as np
import polars as pl
from exposure import integrated
from matrix import Host, conductance, match_mixture
from scipy.optimize import brentq


def matching_alpha(c, diameter=200.0, diffusivity=1.0e-5):
    """Accommodation for K=13 that gives the same release coefficient as c."""
    target = c / 13 * conductance(1.0, diameter, diffusivity=diffusivity)

    def gap(alpha):
        return (
            conductance(1.0, diameter, alpha, diffusivity=diffusivity) - target
        )

    return brentq(gap, 1.0e-7, 1.0)


def experiment(host, b, m, d, wall, times):
    """Measure both phases in both runs, including absolute losses."""
    k = conductance(m, d, host.alpha)
    loss = 0.0 if not wall else 1 / (wall * 60)
    e, u, p = host.transfer(times, mass=m, diameter=d, wall=loss)
    e *= b / host.mobile
    p = 1 - b + (p - 1 + host.mobile) * b / host.mobile
    # Independent analytic propagator for P_mobile and G.
    x = k * host.mobile
    y = k * host.c / m
    f = (x + y + loss + np.sqrt((x + y + loss) ** 2 - 4 * y * loss)) / 2
    s = y * loss / f
    z = np.exp(-s * times)
    rate = (z - np.exp(-f * times)) / (f - s)
    g = z + (s - x - loss) * rate
    assert np.max(abs(e - b * y * rate)) < 1e-8
    assert np.max(abs(u - x * rate)) < 1e-8
    assert np.max(abs(p - (1 - b + b * (z + (s - y) * rate)))) < 1e-8
    return np.vstack([e, p, u, g])


def study(source):
    """Stress the symmetry against particle size, walls and the source split."""
    c = (
        10
        ** source["mixtures"].filter(pl.col("sample") == "W1c")["log_c"].item()
    )
    a = match_mixture(c).mobile
    b = a * c / 13
    first = Host(c, b, 1.0)
    second = Host(13.0, a, matching_alpha(c))
    times = np.unique(
        np.r_[np.geomspace(1, 10800, 121), 30.0, 300.0, 900.0, 1200.0, 3600.0]
    )
    rows = []
    windows = []
    for d in (80.0, 100.0, 150.0, 200.0, 300.0, 400.0, 600.0, 800.0, 1000.0):
        alpha = matching_alpha(c, d)
        third = Host(13.0, a, alpha)
        for mass in (2.5, 5.0, 10.0, 20.0, 50.0):
            for wall in (0.0, 10.0, 30.0):
                left, right, retuned = [
                    experiment(h, b, mass, d, wall, times)
                    for h in (first, second, third)
                ]
                err = abs(right - left)
                assert np.max(abs(retuned - left)) < 1.0e-8
                if d == 200.0:
                    assert err.max() < 1.0e-8
                i = int(err[2].argmax())
                ix = int(np.where(times == 900.0)[0][0])
                rows.append(
                    dict(
                        d=d,
                        mass=mass,
                        wall=wall,
                        a_low=b,
                        a_high=a,
                        initial=b,
                        alpha=second.alpha,
                        retuned=alpha,
                        retuned_max=abs(retuned - left).max(),
                        e_max=err[0].max(),
                        u_max=err[2].max(),
                        max_all=err.max(),
                        u_time=times[i],
                        e1=left[0, ix],
                        e2=right[0, ix],
                        u1=left[2, ix],
                        u2=right[2, ix],
                    )
                )
                if mass != 10:
                    continue
                for lo, hi in [
                    (0.0, 5.0),
                    (5.0, 15.0),
                    (15.0, 30.0),
                    (30.0, 60.0),
                ]:
                    x, y = [
                        integrated(h, hi * 60, lo * 60, mass, wall, diameter=d)[
                            :2
                        ]
                        for h in (first, second)
                    ]
                    windows.append(
                        dict(
                            d=d,
                            mass=mass,
                            wall=wall,
                            lo=lo,
                            hi=hi,
                            p1=x[0],
                            p2=y[0],
                            g1=x[1],
                            g2=y[1],
                            delta_p=y[0] - x[0],
                            delta_g=y[1] - x[1],
                        )
                    )
    plume = []
    for mass in (5.0, 50.0):
        for host in (first, second):
            for steps in (120, 480, 1920):
                p = host.plume(mass, steps=steps)[-1, 2]
                ref = first.plume(mass, steps=steps)[-1, 2]
                assert abs((1 - p) / host.mobile - (1 - ref) / b) < 1e-9
                plume.append(
                    dict(
                        k=host.c,
                        a=host.mobile,
                        alpha=host.alpha,
                        mass=mass,
                        steps=steps,
                        particle=p,
                        total=p / (1 + host.c / mass),
                        gas_start=host.c / mass,
                    )
                )
    return {
        "indistinguishable": pl.DataFrame(rows),
        "size_windows": pl.DataFrame(windows),
        "accessible_plumes": pl.DataFrame(plume),
    }


def leaky(host, b, times, wall, n):
    """Uniform within each size class, biased between classes at particle start."""
    from transport import evolve

    mass = 5.0
    k = conductance(mass, alpha=host.alpha)
    gas, operator = host.operator(mass, k, 1.0e-7, n, wall)
    p = operator[0] ** 2
    p[gas] = 0
    p[-1] = b
    p[:gas] *= (1 - b) / (1 - host.mobile)
    v = np.zeros_like(p)
    v[gas] = 1.0
    assert abs(p.sum() - 1) < 1.0e-12
    left, right = [evolve(i, times, operator) for i in (p, v)]
    for dist in [left, right]:
        assert dist.min() > -1.0e-8
        assert np.max(dist.sum(axis=1)) < 1 + 1.0e-7
        if wall == 0:
            assert np.min(dist.sum(axis=1)) > 1 - 1.0e-7
    return np.vstack(
        [
            left[:, gas],
            left.sum(axis=1) - left[:, gas],
            right.sum(axis=1) - right[:, gas],
            right[:, gas],
        ]
    )


def viscosity_stress(source):
    """Sensitivity to finite mobility, using external viscosity scales."""
    from mobility import proxy

    c = (
        10
        ** source["mixtures"].filter(pl.col("sample") == "W1c")["log_c"].item()
    )
    a = match_mixture(c).mobile
    b = a * c / 13
    alpha = matching_alpha(c)
    times = np.unique(
        np.r_[np.geomspace(1, 3600, 120), 300.0, 900.0, 1200.0, 3600.0]
    )
    rows = []
    for eta in (1.0e3, 1.0e4, 1.0e7, 3.0e8, 1.0e10):
        db = proxy() / eta
        models = Host(c, b, 1.0, db, 2.0), Host(13.0, a, alpha, db, 2.0)
        for n, steps in [(32, 120), (64, 240), (96, 480)]:
            low, high = [h.plume(5.0, n=n, steps=steps)[-1, 2] for h in models]
            for wall in (0.0, 1 / 600):
                pulses = [leaky(h, b, times, wall, 2 * n) for h in models]
                diff = abs(pulses[1] - pulses[0])
                rows.append(
                    dict(
                        eta=eta,
                        db=db,
                        plume_n=n,
                        steps=steps,
                        pulse_n=2 * n,
                        wall_rate=wall,
                        release=diff[0].max(),
                        uptake=diff[2].max(),
                        max15=diff[:, times <= 900.0].max(),
                        max60=diff.max(),
                        time=times[diff.max(axis=0).argmax()],
                        low=low,
                        high=high,
                        gap=low - high,
                    )
                )
    return pl.DataFrame(rows)
