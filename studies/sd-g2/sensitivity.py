"""Independent SI arithmetic and manufactured rate/mixing challenges."""
# ruff: noqa: S101 -- opt-in controls only

import math
from decimal import Decimal, localcontext

import controls
import matched
import numpy as np
from finite_box import kernel
from observables import grouped


def precision(i, j):
    """Evaluate the unrearranged Fuchs equations at 60 decimal digits."""
    with localcontext() as ctx:
        ctx.prec = 60
        pi = Decimal(
            "3.14159265358979323846264338327950288419716939937510582097494459"
        )
        t = Decimal(293)
        t0, shift = Decimal("273.15"), Decimal("110.4")
        kb = Decimal("1.380649e-23")
        gas = kb * Decimal("6.02214076e23")
        mu = (
            Decimal("1.716e-5")
            * (t / t0) ** Decimal("1.5")
            * (t0 + shift)
            / (t + shift)
        )
        path = mu / 101325 * (pi * gas * t / (2 * Decimal("0.0289644"))).sqrt()

        def particle(n):
            r = Decimal("1e-8") * Decimal(n) ** (Decimal(1) / 3)
            mass = 4 * pi * r**3 * 1400 / 3
            kn = path / r
            slip = 1 + kn * (
                Decimal("1.257") + Decimal("0.4") * (-Decimal("1.1") / kn).exp()
            )
            diff = kb * t * slip / (6 * pi * mu * r)
            speed = (8 * kb * t / (pi * mass)).sqrt()
            length = 8 * diff / (pi * speed)
            g = (
                (2 * r + length) ** 3
                - (4 * r * r + length**2) ** Decimal("1.5")
            ) / (6 * r * length) - 2 * r
            return r, diff, g, speed

        x, y = particle(i), particle(j)
        r, d = x[0] + y[0], x[1] + y[1]
        g = (x[2] ** 2 + y[2] ** 2).sqrt()
        v = (x[3] ** 2 + y[3] ** 2).sqrt()
        return float(4 * pi * r * d / (r / (r + g) + 4 * d / (r * v)))


def arithmetic():
    """Include unequal radii, chained products and the mass ceiling."""
    pairs = [(1, 1), (1, 2), (2, 3), (3, 7), (1, 12287), (6144, 6144)]
    errors = [abs(kernel(i, j) / precision(i, j) - 1) for i, j in pairs]
    assert max(errors) < 2e-14
    controls.emit(precision_pairs=pairs, max_relative=max(errors))


def expected_mixed(n, p):
    """Mean mixed fraction after one unit-weight equal-size pass.

    Conditional on k acceptances the mean number of mixed products is
    k times the cross-tag probability of a uniform unordered pair.
    """
    half = n // 2
    cross = half / (n - 1)
    prob = (1 - p) ** half
    total = prob
    mean = 0.0
    for k in range(1, half + 1):
        prob *= (half - k + 1) / k * p / (1 - p)
        mean += prob * cross * k / (n - k)
        total += prob
    assert abs(total - 1) < 1e-12
    return mean


def challenge():
    """Independent one-step target on equal radii. No physical scores."""
    n, p, trials = 2048, 0.08, 256
    initial = matched.box(np.ones(n), (n - 1) * precision(1, 1) / p)
    start = grouped(initial, matched.MASS, 1)
    target_loss = n * p / 2
    expected = np.array(
        [
            target_loss,
            start[1] / n * (2 - 2 ** (2 / 3)) * target_loss,
            start[2] / n * 2 * target_loss,
            expected_mixed(n, p),
        ]
    )
    for label, scale in (
        ("clean", 1.0),
        ("slow", 0.9),
        ("fast", 1.1),
        ("no_cross", 1.0),
    ):
        # Common permutations and tickets across faults. Changing h scales
        # every p exactly as a uniform kernel multiplier in one frozen pass.
        rows = []
        for idx in range(trials):
            rng = np.random.default_rng([0x47324104, idx])
            order = rng.permutation(n)
            tickets = rng.random(n // 2)
            if label == "no_cross":
                a, b = order.reshape(-1, 2).T
                tickets[a % 2 != b % 2] = 0.99
            out = matched.advance(
                initial,
                scale,
                rng,
                "cuda:0",
                matched.Clock(),
                injected=(order, tickets),
            )
            sample = grouped(out.state, matched.MASS, 1)
            rows.append(
                [
                    start[0] - sample[0],
                    start[1] - sample[1],
                    sample[2] - start[2],
                    sample[3],
                ]
            )
        relative = np.array(rows) / expected - 1
        center = relative.mean(axis=0)
        radius = 4 * relative.std(axis=0, ddof=1) / math.sqrt(trials)
        inside = abs(center) + radius < 0.10
        controls.emit(
            challenge=label,
            n=trials,
            relative=center.tolist(),
            four_se=radius.tolist(),
            inside=inside.tolist(),
        )
        if label == "clean":
            assert inside.all()
        elif label == "no_cross":
            assert not inside[3] and center[3] == -1
        else:
            assert not inside[0] and abs(center[0]) > radius[0]
