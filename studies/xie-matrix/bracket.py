"""Finite-time test of a transfer scale using opposite-phase tracer pulses."""

import numpy as np
import particula as par
import polars as pl
from matrix import Host
from scipy.constants import Avogadro
from selection import screen
from transport import evolve


def transfer_rate(mass, alpha):
    """Gas removal coefficient by the entire 200 nm population at 298 K."""
    r = 1e-7
    v = par.particles.get_mean_thermal_speed(
        particle_mass=0.15412 / Avogadro, temperature=298.0
    )
    kn = par.particles.get_knudsen_number(
        mean_free_path=3e-5 / v, particle_radius=r
    )
    beta = par.particles.get_vapor_transition_correction(
        knudsen_number=kn, mass_accommodation=alpha
    )
    single = par.dynamics.get_first_order_mass_transport_k(
        particle_radius=r, vapor_transition=beta, diffusion_coefficient=1.0e-5
    )
    return single * mass * 1e-9 / ((4 * np.pi / 3) * r**3 * 1300)


def homogeneous(mass, k, t, alpha, life):
    """Fraction transferred to the opposite phase, per initial dose."""
    g = transfer_rate(mass, alpha)
    r = g * k / mass
    wall = 1 / (60 * life) if life > 0 else 0.0
    total = g + r + wall
    fast = 0.5 * (total + np.sqrt(total**2 - 4 * r * wall))
    slow = r * wall / fast
    area = np.exp(-slow * t) * (-np.expm1(-(fast - slow) * t)) / (fast - slow)
    return area * g, area * r


def nonuniform(mass, k, t, alpha, life, db, n, profile):
    """Paired pulses with an explicit core and a finite reservoir."""
    host = Host(k, 0.0, alpha, db, 2.0)
    gas, system = host.operator(
        mass,
        transfer_rate(mass, alpha),
        1e-7,
        n,
        1 / (60 * life) if life > 0 else 0.0,
    )
    assert gas == n
    x = system[0] ** 2
    x[gas] = 0
    if profile != "uniform":
        centers = 1 - (1 - (np.arange(n) + 0.5) / n) ** 2
        x[:n] *= (centers > 0.9) if profile == "skin" else (centers <= 0.9)
        x /= x.sum()
    v = np.zeros_like(x)
    v[gas] = 1.0
    e = evolve(x, t, system)[..., gas]
    u = evolve(v, t, system)[..., :gas].sum(axis=-1)
    assert np.all(u <= mass / (mass + k) + 1e-7)
    if profile == "uniform":
        assert np.max(abs(mass * e - k * u)) < 1.0e-6
    return u, e


def gap_bounds(u, e):
    """Axis zero is the host, W1c first. Bounds before instrument error."""
    return u[0] + e[1] - 1, 1 - e[0] - u[1]


def describe(source):
    names, all_k = screen(source)
    raw = 10 ** all_k[:, names.index("C7H6O4")]
    scales = np.logspace(-3, 0, 301)
    loads = np.array([2.5, 50.0])
    k = raw[:, None, None] * scales
    equilibrium = loads[:, None] / (loads[:, None] + k)
    expected = equilibrium[0] - equilibrium[1]
    rows = []
    traces = []
    for test, alpha, life, identical in [
        ("closed", 1.0, 0.0, False),
        ("slower", 0.1, 0.0, False),
        ("slow", 0.01, 0.0, False),
        ("wall90", 1.0, 90.0, False),
        ("wall30", 1.0, 30.0, False),
        ("wall10", 1.0, 10.0, False),
        ("slow_wall90", 0.1, 90.0, False),
        ("same", 1.0, 0.0, True),
        ("same_slow", 0.01, 0.0, True),
        ("same_wall30", 1.0, 30.0, True),
    ]:
        values = np.full_like(k, 13.0) if identical else k
        for minutes in (2.0, 5.0, 10.0, 20.0, 60.0, 180.0):
            u, e = homogeneous(
                loads[:, None], values, 60 * minutes, alpha, life
            )
            lower_gap, h = gap_bounds(u, e)
            assert np.min((0.0 if identical else expected) - lower_gap) > -1e-8
            assert np.min(h - (0.0 if identical else expected)) > -1e-8
            # Lower bound from the more informative of two loadings.
            best = lower_gap.max(axis=0)
            upper = h.max(axis=0)
            rows.append(
                dict(
                    test=test,
                    alpha=alpha,
                    life=life,
                    minutes=minutes,
                    lower=best.min(),
                    worst_scale=scales[best.argmin()],
                    upper=upper.max(),
                    min_true=0.0 if identical else expected.max(axis=0).min(),
                    conservative_low=best.min() - 0.06,
                    conservative_high=upper.max() + 0.06,
                )
            )
            if minutes == 20 and test in ("closed", "slower", "wall30"):
                for j, mass in enumerate(loads):
                    for ix, s in enumerate(scales):
                        traces.append(
                            dict(
                                test=test,
                                mass=mass,
                                scale=s,
                                uw=u[0, j, ix],
                                uf=u[1, j, ix],
                                ew=e[0, j, ix],
                                ef=e[1, j, ix],
                                gap=expected[j, ix],
                                low=lower_gap[j, ix],
                                high=h[j, ix],
                            )
                        )
    return {
        "bounds_grid": pl.DataFrame(traces),
        "bounds_summary": pl.DataFrame(rows),
    }


def diffusion(source):
    names, all_k = screen(source)
    raw = 10 ** all_k[:, names.index("C7H6O4")]
    rows = []
    times = np.array([120.0, 300.0, 600.0, 1200.0, 3600.0, 10800.0])
    for n in (48, 96, 192):
        for mass in (2.5, 50.0):
            for db in (1e-17, 1e-19, 1e-21):
                for s in (0.0, 0.001, 0.01, 0.1, 1.0):
                    k = s * raw if s else np.full(2, 13.0)
                    f = mass / (mass + k)
                    for profile in (
                        ("uniform",) if s else ("uniform", "skin", "core")
                    ):
                        u, e = np.array(
                            [
                                nonuniform(
                                    mass, c, times, 1.0, 0.0, db, n, profile
                                )
                                for c in k
                            ]
                        ).transpose(1, 0, 2)
                        fast, _ = homogeneous(mass, k[0], times, 1.0, 0.0)
                        lo, hi = gap_bounds(u, e)
                        if profile == "uniform":
                            assert np.all(
                                lo <= f[0] - f[1] + 1.0e-7
                            ) and np.all(hi >= f[0] - f[1] - 1.0e-7)
                        for i, t in enumerate(times):
                            rows.append(
                                dict(
                                    n=n,
                                    mass=mass,
                                    db=db,
                                    scale=s,
                                    profile=profile,
                                    minutes=t / 60,
                                    u_w=u[0, i],
                                    e_w=e[0, i],
                                    u_f=u[1, i],
                                    e_f=e[1, i],
                                    low=lo[i],
                                    high=hi[i],
                                    fast_w_lower=fast[i] + e[1, i] - 1,
                                    truth=f[0] - f[1],
                                )
                            )
    return pl.DataFrame(rows)


def odds(source):
    """Pair release from one host with uptake in the other to bound K ratios."""
    names, all_k = screen(source)
    raw = 10 ** all_k[:, names.index("C7H6O4")]
    factors = np.logspace(-3, 0, 301)
    common = np.unique(np.r_[np.logspace(-2, 4, 601), 13.0])
    ratio = raw[1] / raw[0]
    rows = []
    for recipe, alpha, life in [
        ("fast", 1.0, 0.0),
        ("slow", 0.1, 0.0),
        ("very_slow", 0.01, 0.0),
        ("wall90", 1.0, 90.0),
        ("wall30", 1.0, 30.0),
        ("wall10", 1.0, 10.0),
        ("slow_wall30", 0.1, 30.0),
    ]:
        for strategy, m in [
            ("one", [14.0]),
            ("two", [2.5, 50.0]),
            ("low", [2.5]),
            ("high", [50.0]),
        ]:
            m = np.array(m)[:, None]
            for minutes in (5.0, 10.0, 20.0, 60.0):
                u_w, _ = homogeneous(
                    m, raw[0] * factors, minutes * 60, alpha, life
                )
                _, e_f = homogeneous(
                    m, raw[1] * factors, minutes * 60, alpha, life
                )
                u, e = homogeneous(m, common, minutes * 60, alpha, life)
                for error in (0.0, 0.03, 0.06):

                    def lower(uptake, escape):
                        u0 = np.maximum(uptake - error, 0.0)
                        e0 = np.maximum(escape - error, 0.0)
                        lo = (m * e0 / (1 - e0)).max(axis=0)
                        inv = (u0 / (m * (1 - u0))).max(axis=0)
                        return lo * inv

                    bound = lower(u_w, e_f)
                    inv_r = lower(u, e)
                    idx = int(bound.argmin())
                    assert max(bound) < ratio + 1e-6 and max(inv_r) < 1.0 + 1e-8
                    reject = inv_r * ratio > 1
                    i = int(np.argmin(abs(common - 13)))
                    rows.append(
                        dict(
                            model=recipe,
                            strategy=strategy,
                            minutes=minutes,
                            correction=error,
                            low_ratio=bound[idx],
                            scale=factors[idx],
                            best_ratio=bound.max(),
                            at13=1 / inv_r[i] if inv_r[i] > 0 else np.inf,
                            test13=bool(reject[i]),
                            reject_count=int(reject.sum()),
                            k_first=common[reject][0] if reject.any() else None,
                            k_last=common[reject][-1] if reject.any() else None,
                            disjoint=bool(
                                (np.diff(np.where(reject)[0]) > 1).any()
                            ),
                        )
                    )
    return pl.DataFrame(rows)


def lower_cross(uw, ew, uf, ef, err):
    """Bound K_F/K_W at the same loading with matched opposite pulses."""
    num = np.maximum(uw - err, 0.0) * np.maximum(ef - err, 0.0)
    den = np.minimum(1.0, ew + err) * np.minimum(1.0, uf + err)
    return num / den


def reciprocal(source):
    """Four pulses at one mass, sharing a transfer operator within each host."""
    names, all_k = screen(source)
    raw = 10 ** all_k[:, names.index("C7H6O4")]
    factors = np.logspace(-3, 0, 301)
    masses = np.unique(
        np.r_[np.linspace(1.0, 50.0, 99), np.arange(2.0, 50.0, 1.0)]
    )
    m = masses[:, None]
    rows = []
    for case, alpha, life in [
        ("closed", 1.0, 0.0),
        ("wall90", 1.0, 90.0),
        ("wall30", 1.0, 30.0),
        ("wall10", 1.0, 10.0),
        ("slow_wall30", 0.1, 30.0),
        ("slow", 0.01, 0.0),
    ]:
        for minutes in (5.0, 10.0, 20.0, 60.0):
            uw, ew = homogeneous(m, raw[0] * factors, minutes * 60, alpha, life)
            uf, ef = homogeneous(m, raw[1] * factors, minutes * 60, alpha, life)
            assert (
                np.max(abs(lower_cross(uw, ew, uf, ef, 0.0) - raw[1] / raw[0]))
                < 1.0e-8
            )
            u, e = homogeneous(m, 13.0, minutes * 60, alpha, life)
            for err in (0.03, 0.06, 0.1):
                scores = lower_cross(uw, ew, uf, ef, err)
                inv = lower_cross(u, e, u, e, err).ravel()
                minima = scores.min(axis=1)
                top = int(minima.argmax())
                for i in np.unique(
                    np.r_[
                        np.where(np.isin(masses, [2.5, 5.0, 10.0, 14.0, 50.0]))[
                            0
                        ],
                        top,
                    ]
                ):
                    j = int(scores[i].argmin())
                    rows.append(
                        dict(
                            case=case,
                            alpha=alpha,
                            life=life,
                            minutes=minutes,
                            err=err,
                            mass=masses[i],
                            best=bool(i == top),
                            scale=factors[j],
                            lower=minima[i],
                            upper_equal=1 / inv[i] if inv[i] else np.inf,
                            uw=uw[i, j],
                            ew=ew[i, j],
                            uf=uf[i, j],
                            ef=ef[i, j],
                        )
                    )
    return pl.DataFrame(rows)


def access(pulses, fits):
    """A wrong partition coefficient can still look constant throughout a pulse."""
    host = fits.filter(pl.col("sample") == "W1c")
    a = host.filter(pl.col("model") == "blocked")["mobile"].item()
    low = host.filter(pl.col("model") == "literal")["k"].item()
    rows = []
    times = pulses.filter(
        (pl.col("sample") == "W1c")
        & (pl.col("model") == "blocked")
        & (pl.col("mass") == 5)
        & (pl.col("t_s").is_in([30.0, 300.0, 900.0, 3600.0]))
    )
    for mobile in [a, 1.0, a * low / 13.0]:
        for t in times.iter_rows(named=True):
            e = t["escape"] * mobile / a
            u = t["uptake"]
            inferred = 5 * e / u
            assert abs(inferred - 13 * mobile / a) < 1e-9
            rows.append(
                dict(
                    mobile=mobile,
                    t_s=t["t_s"],
                    a=a,
                    escape=e,
                    uptake=u,
                    inferred=inferred,
                )
            )
    assert len(rows) >= 6
    return pl.DataFrame(rows)
