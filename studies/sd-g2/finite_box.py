"""Direct continuous-time simulation of all individual Brownian pairs.

The box is neutral and isothermal. Each key counts A and B monomers
inside one particle. Only identical compositions share a count.
"""

from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement
from math import cbrt, exp, fsum, hypot, isfinite, pi, sqrt

# Fixed SI air properties at 293 K and 101325 Pa. No candidate imports.
MU = 1.8126042751588682e-5
PATH = 6.502269421801076e-8
KT = 1.380649e-23 * 293
A, B = (1, 0), (0, 1)


@lru_cache(maxsize=512)
def transport(size):
    """Return radius, diffusivity, collection length and thermal speed in SI."""
    radius = 1e-8 * cbrt(size)
    mass = size * (4 * pi / 3 * 1400 * 1e-24)
    kn = PATH / radius
    slip = 1 + kn * (1.257 + 0.4 * exp(-1.1 / kn))
    diff = KT * slip / (6 * pi * MU * radius)
    speed = sqrt(8 * KT / (pi * mass))
    length = 8 * diff / (pi * speed)
    diameter = 2 * radius
    diagonal = hypot(diameter, length)
    # Rationalize the cube difference and the final subtraction.
    total = diameter + length + diagonal
    gap = 2 * diameter * length / total
    g = (length + length**2 / (diagonal + diameter)) / 2 + gap**2 / (6 * total)
    return radius, diff, g, speed


@lru_cache(maxsize=4096)
def kernel(i, j):
    """Return the Fuchs pair rate in m^3/s using two resistances in series."""
    r, d, g, v = transport(i)
    s, e, h, u = transport(j)
    continuum = 4 * pi * (d + e) * (r + s + hypot(g, h))
    ballistic = pi * (r + s) ** 2 * hypot(v, u)
    return 1 / (1 / continuum + 1 / ballistic)


def channels(counts, ratio, volume, rate=kernel):
    """Build unordered composition channels with propensities in 1/s."""
    sizes = {key: key[0] + ratio * key[1] for key in counts}
    result = []
    for x, y in combinations_with_replacement(counts, 2):
        nx = counts[x]
        pairs = nx * (nx - 1) // 2 if x == y else nx * counts[y]
        if pairs:
            hazard = pairs * rate(sizes[x], sizes[y]) / volume
            if not (0 < hazard < float("inf")):
                raise ArithmeticError("invalid channel")
            result.append((x, y, hazard))
    return result


def select(options, ticket):
    """Use right-open intervals, rejecting a ticket past the total."""
    cumulative = 0.0
    for x, y, hazard in options:
        cumulative += hazard
        if ticket < cumulative:
            return x, y
    raise ArithmeticError("unresolved channel ticket")


def merge(counts, x, y):
    """Consume two individuals and add one, including pre-existing products."""
    for reactant in (x, y):
        counts[reactant] -= 1
        if counts[reactant] == 0:
            del counts[reactant]
    counts[(x[0] + y[0], x[1] + y[1])] += 1


def inventory(counts):
    """Return the two integer totals of starting monomers."""
    return tuple(sum(k[i] * n for k, n in counts.items()) for i in (0, 1))


def simulate(initial, ratio, volume, times, rng, rate=kernel):
    """Return right-continuous snapshots from one direct-method path."""
    if (
        not initial
        or not all(type(n) is int and n > 0 for n in initial.values())
        or not all(
            len(k) == 2 and all(type(i) is int and i >= 0 for i in k) and sum(k)
            for k in initial
        )
        or type(ratio) is not int
        or ratio < 1
        or not isfinite(volume)
        or volume <= 0
        or not times
        or not all(
            isfinite(t) and t > last
            for t, last in zip(times, (0, *times[:-1]), strict=True)
        )
    ):
        raise ValueError("invalid finite box or clock")
    counts = Counter(initial)
    expected = inventory(counts)
    observations = []
    now = 0.0
    for _ in range(counts.total() - 1):
        options = channels(counts, ratio, volume, rate)
        total = fsum(row[2] for row in options)
        jump = now + rng.exponential(1 / total)
        if not isfinite(jump) or jump <= now:
            raise ArithmeticError("clock did not advance")
        while (
            len(observations) < len(times) and times[len(observations)] < jump
        ):
            observations.append(counts.copy())
        if len(observations) == len(times):
            break
        ticket = rng.random() * total
        if not 0 <= ticket < total:
            raise ArithmeticError("invalid ticket")
        merge(counts, *select(options, ticket))
        now = jump
    if inventory(counts) != expected:
        raise ArithmeticError("tag imbalance")
    observations.extend(
        counts.copy() for _ in range(len(times) - len(observations))
    )
    return observations
