"""Can a pair of particle-only experiments bound the gas partition capacity?"""

from dataclasses import dataclass

import numpy as np
import polars as pl
from matrix import Host, conductance, evolve
from oracle import paired_window
from scenarios import references
from scipy.stats import norm


@dataclass(frozen=True)
class Start:
    """Normalized to the initial particle tracer amount. Vapor is extra."""

    vapor: float = 0.0
    profile: str = "uniform"


def particle_starts(
    host, mass, end, wall=0.0, start=Start(), diameter=200.0, n=96
):
    """Exact integrals over [0,end]. wall=0 is closed and -1 is a perfect sink."""
    k = conductance(mass, diameter, host.alpha)
    if wall == -1:
        if host.db or host.mobile != 1:
            raise ValueError(
                "Use the exact perfect-sink case for homogeneous particles."
            )
        rate = k * host.c / mass
        return (-np.expm1(-rate * end) / (rate * end), 0.0, np.exp(-rate * end))
    loss = 1 / (wall * 60) if wall else 0.0
    gas, system = host.operator(mass, k, diameter * 0.5e-9, n, loss)
    root, lam, v = system
    x = root**2
    x[gas] = start.vapor
    frozen = (1 - host.mobile) if host.db == 0 else 0.0
    if start.profile != "uniform":
        assert (
            gas == n and start.profile in ("skin", "core") and host.mobile == 0
        )
        centers = 1 - (1 - (np.arange(n) + 0.5) / n) ** host.grid_power
        x[:n] *= (
            (centers > 0.9) if start.profile == "skin" else (centers <= 0.9)
        )
        x[:n] /= x[:n].sum()
    z = lam * end
    w = np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
    avg = root * (v @ (w * (v.T @ (x / root))))
    final = evolve(x, end, system)
    assert min(np.min(avg), np.min(final)) >= -1e-8
    assert (
        abs(final.sum() + loss * end * avg[gas] + frozen - 1 - start.vapor)
        < 1e-7
    )
    return (
        avg.sum() - avg[gas] + frozen,
        avg[gas],
        final.sum() - final[gas] + frozen,
    )


def mean_particle(model, mass, wall, end, window, start=Start()):
    """Last window or whole interval, in minutes, common to both vessels."""
    if window > end or window <= 0:
        raise ValueError("The sampling window must lie in the trial.")
    integral = end * particle_starts(model, mass, end * 60, wall, start)[0]
    if end > window:
        integral -= (end - window) * particle_starts(
            model, mass, (end - window) * 60, wall, start
        )[0]
    return integral / window


def ideal_power(signal, cap, n=16, shared=0.01):
    """Pointwise, no selection correction. Three channels with independent errors."""
    sd = np.linalg.norm([1 + cap, 1, cap]) * np.hypot(shared, 0.05 / np.sqrt(n))
    return norm.cdf((signal - 0.06) / sd - norm.isf(0.04))


def contrast(model, mass, wall_a, wall_b, end, window, start=Start()):
    """Score increases as the receiving aerosol gains more tracer than allowed."""
    a, b = (
        mean_particle(model, mass, w, end, window, start)
        for w in (wall_a, wall_b)
    )
    dose = 1 + start.vapor
    assert a - b <= mass / model.c * (dose - a) + 1e-7
    cap = mass * 1.1 / 11
    score = (1 + cap) * a - b - cap * dose
    return dict(
        mass=mass,
        alpha=model.alpha,
        wall_a=wall_a,
        wall_b=wall_b,
        minutes=end,
        window=window,
        k=model.c,
        cap=cap,
        mean_a=a,
        mean_b=b,
        vapor=start.vapor,
        profile=start.profile,
        signal=score,
        gain_15=score + 0.15 * ((1 + cap) * a + b),
        missing_b10=score + 0.1 * b,
        missing_g=score + cap * start.vapor,
        power8=ideal_power(score, cap, 8, 0.02),
        power16=ideal_power(score, cap),
    )


def paired_grid(x):
    """First integrated over the full run, then over the final five minutes."""
    rows = []
    values = {name: hosts["literal"].c for name, hosts in references(x)}
    values.update(color=2.598, threshold=11.0, liquid=13.0)
    for name, c in values.items():
        for alpha in (0.1, 1.0):
            model = Host(c, alpha=alpha)
            for m in (5.0, 10.0):
                for wa in (0.0, 90.0, 30.0, 10.0):
                    for wb in (5.0, 1.0, -1.0):
                        for t in (15.0, 30.0, 60.0, 120.0, 180.0):
                            for window in (t, 5.0):
                                row = contrast(model, m, wa, wb, t, window)
                                for w, key in [(wa, "mean_a"), (wb, "mean_b")]:
                                    exact = paired_window(
                                        c,
                                        m,
                                        w,
                                        (t - window) * 60,
                                        t * 60,
                                        alpha,
                                    )
                                    assert abs(row[key] - exact) < 1.0e-9
                                rows.append(dict(sample=name, **row))
    return pl.DataFrame(rows)


def stress(x):
    """Use 15 and 60 minute snapshots for fixed-model checks at the match mass."""
    cheaper = []
    tests = []
    for name, hosts in references(x):
        for key, host in hosts.items():
            for profile in (
                ["uniform", "skin", "core"] if host.db else ["uniform"]
            ):
                for vapor in (0.0, 0.05):
                    start = Start(vapor, profile)
                    for wall in (0.0, 5.0, 10.0, 30.0, 90.0):
                        for t in (15.0, 30.0, 60.0, 120.0, 180.0):
                            _, _, p = particle_starts(
                                host, 5.0, t * 60, wall, start
                            )
                            cheaper.append(
                                dict(
                                    sample=name,
                                    model=key,
                                    profile=profile,
                                    vapor=vapor,
                                    wall=wall,
                                    minutes=t,
                                    p=p,
                                    lower=0.85 * p,
                                    upper=1.15 * p,
                                )
                            )
                    for wa in (90.0, 30.0, 0.0):
                        for m in (5.0, 10.0):
                            for t in (15.0, 30.0, 60.0):
                                row = contrast(host, m, wa, 5.0, t, 5.0, start)
                                tests.append(
                                    dict(sample=name, model=key, **row)
                                )
    # A differential loss specific to chamber B can violate the comparison.
    # A frozen pool is exact. Only a fraction of its signal reaches detector B.
    frozen = Host(11.0, 0.0)
    b = contrast(frozen, 10.0, 90.0, 5.0, 30.0, 5.0)
    assert abs(b["signal"]) < 1e-12 and b["missing_b10"] > 0.09
    tests.append(dict(sample="threshold", model="frozen", **b))
    return {
        "later": pl.DataFrame(cheaper),
        "paired_faults": pl.DataFrame(tests),
    }
