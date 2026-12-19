"""Measure recondensation by collecting vapor from one of two identical streams."""

import numpy as np
import polars as pl
from matrix import Host, conductance, match_mixture
from transport import evolve


def observe(host, wall, wait=900.0, strip=2.0, efficiency=0.99, mass=5.0, n=96):
    """Start uniformly in particles. Integrate cartridge vapor loss during transit."""
    rate = conductance(mass, 200.0, host.alpha)
    base = 1 / (wall * 60) if wall else 0.0
    extra = -np.log(1 - efficiency) / strip
    gas, op = host.operator(mass, rate, 1.0e-7, n, base)
    _, den = host.operator(mass, rate, 1.0e-7, n, base + extra)
    seed = op[0] ** 2
    seed[gas] = 0
    trapped = 1.0 - seed.sum()
    split = evolve(seed, wait, op)
    uncut = evolve(split, strip, op)
    cut = evolve(split, strip, den)
    q = (split.sum() - cut.sum()) * extra / (base + extra)
    times = np.array([0.0, 60.0, 180.0, 300.0, 600.0, 900.0])
    pa, pb = [
        trapped + np.delete(evolve(x, times, op), gas, axis=1).sum(axis=1)
        for x in [uncut, cut]
    ]
    cap = mass / (mass + host.c)
    assert (pa - pb).min() > -1.0e-7 and (pa - pb).max() <= cap * q + 1.0e-7
    # Independent convolution over the finite denuder with Gaussian quadrature.
    z, w = np.polynomial.legendre.leggauss(20)
    t = strip * (1 + z) / 2
    flux = extra * evolve(split, t, den)[:, gas] * w * strip / 2
    pulse = np.eye(len(uncut))[gas]
    lag = (times[:, None] + strip - t).reshape(-1)
    signals = np.delete(evolve(pulse, lag, op), gas, axis=1).sum(axis=1)
    assert abs(q - flux.sum()) < 1.0e-7
    assert max(abs(pa - pb - signals.reshape(len(times), -1) @ flux)) < 1.0e-7
    limit = 1.1 * mass / (1.1 * mass + 11)
    # Loss of dry host alone after stripping: conserve tracer and particle number.
    # Shrink the radius and update both the sink and the equilibrium capacity.
    loss_scores = []
    for retained in (0.90, 0.75):
        new_mass = mass * retained
        size = 200.0 * retained ** (1 / 3)
        new_rate = conductance(new_mass, size, host.alpha)
        _, shrunk = host.operator(new_mass, new_rate, size * 0.5e-9, n, base)
        fewer = trapped + np.delete(
            evolve(cut, times, shrunk), gas, axis=1
        ).sum(axis=1)
        loss_scores.append(pa - fewer - limit * q)
    for time, a, b, loss10, loss25 in zip(
        times, pa, pb, *loss_scores, strict=True
    ):
        yield dict(
            wall=wall,
            wait=wait,
            mass=mass,
            strip=strip,
            seconds=time,
            pre_gas=split[gas],
            collected=q,
            untreated=a,
            treated=b,
            return_fraction=(a - b) / q,
            score=a - b - limit * q,
            loss10=loss10,
            loss25=loss25,
            score_bias=a - 0.95 * b - limit * 0.95 * q,
            score_unmeasured=a
            - b
            - limit * (1 - (split.sum() - split[gas] + trapped)),
        )


def split_test(low, diffusion):
    """Compare finite removal with a blank, and challenge host matching."""
    rows = []
    for name, h in [
        ("W1c", Host(low)),
        ("blocked", match_mixture(low)),
        ("K11", Host(11)),
        ("slow", Host(13, 0, 1, diffusion, 2)),
    ]:
        for wall in (0.0, 5.0, 10.0, 30.0, 90.0):
            for duration in (0.1, 2.0, 10.0):
                for row in observe(h, wall, strip=duration):
                    rows.append(dict(model=name, **row))
    result = pl.DataFrame(rows)
    null = result.filter(pl.col("model") == "K11")
    assert null["score"].max() < 0 and null["score_bias"].max() > 0
    return result
