"""Independent dilution check using analytic modes of a diffusion sphere.

For a unit step in surface concentration the sphere average responds as
1 − sum_n [6/(π n)^2] exp[−D(π n/r)^2 t]. Linearity permits applying
this response to an unknown, time-dependent surface value. Backward
Euler couples the surface to gas and a second population without shells.
"""

import numpy as np
import polars as pl
from oracle import collision
from scipy.optimize import brentq


def simulate(c, a, alpha, initial_b, switch, count, steps):
    """Return total particle tracer per unit of initial particle tracer."""
    dt = 10800 / steps
    mode = (np.pi * np.arange(1, count + 1)) ** 2
    weights = 6 / mode
    tail = 1 - weights.sum()
    ratio = c / 5
    # Dry and permeable limits in the conditioning experiment.
    rates = {}
    for d in (2.0787828470290444e-21, 6.236348541087133e-16):
        lamb = dt * mode * d / 1e-14
        response = lamb / (1 + lamb)
        rates[d] = response, weights * response, weights @ response + tail
    total = 1 + 10**0.68 / 5
    mobile = initial_b / a
    bulk = (1 - initial_b) / (1 - a)
    y = np.full(count, bulk)
    memory = bulk
    k = collision(5.0, alpha=alpha)
    for i in range(1, steps + 1):
        frac = np.exp(-0.43 * i * dt / 3600)
        rate = k * frac * dt
        q = ratio / frac
        d = (
            6.236348541087133e-16
            if (i - 0.5) * dt > switch
            else 2.0787828470290444e-21
        )
        step, w, h = rates[d]
        z = w @ y + tail * memory
        # Implicit boundary flux: h*S-z = rate*(G-q*S).
        gain = rate / (h + rate * q)
        fast = rate / (1 + rate * q)
        # Solve total inventory for gas after both simultaneous exchanges.
        g = (
            total
            - a * mobile * (1 - fast * q)
            - (1 - a) * (bulk - gain * z * q)
        ) / (1 + a * fast + (1 - a) * gain * h)
        memory = (z + rate * g) / (h + rate * q)
        y += step * (memory - y)
        bulk = weights @ y + tail * memory
        mobile += fast * (g - q * mobile)
        assert abs(total - g - a * mobile - (1 - a) * bulk) < 1e-10
    return total - g


def verify(table):
    """Check both histories and both hypotheses without fitting to their outputs."""
    low = 10**0.68
    high = 13.0
    a = 1 / (1 + 5 * (1 / low - 1 / high))
    b = a * low / high
    alpha = brentq(
        lambda x: collision(alpha=x) * high - collision() * low, 0.001, 1.0
    )
    rows = []
    for name, t in (("late", 7200.0), ("dry", 20000.0)):
        ref = table.filter(
            (pl.col("case") == name)
            & (pl.col("start") == "equal")
            & (pl.col("n") == 96)
        ).row(0, named=True)
        for model, c, access, accom in (
            ("low", low, b, 1.0),
            ("high", high, a, alpha),
        ):
            for count, steps in (
                (64, 540),
                (256, 1080),
                (1024, 2160),
                (2048, 4320),
            ):
                p = simulate(c, access, accom, b, t, count, steps)
                rows.append(
                    dict(
                        case=name,
                        model=model,
                        count=count,
                        steps=steps,
                        particle=p,
                        reference=ref[model],
                        error=p - ref[model],
                    )
                )
            assert abs(rows[-1]["error"]) < 0.0002
    return pl.DataFrame(rows)
