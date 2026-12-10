"""Seeded, inventory-balanced diagnostic materialization."""

import numpy as np

from particula.particles._statistical import composition


def row_info(p):
    row = np.repeat(p["row"].astype(int), p["count"])
    start = np.r_[0, 1 + np.flatnonzero(np.diff(row))]
    return row, start


def entropy(m, start):
    mass = m.sum(1)
    f = m / mass[:, None]
    h = -(f * np.log(np.maximum(f, 1.0e-300))).sum(1)
    return np.add.reduceat(h * mass, start) / np.add.reduceat(mass, start)


def selections(p, seed, draws):
    row, start = row_info(p)
    h = np.stack([entropy(y[0], start) for y in draws])
    goal = p["row_entropy"].astype(float)
    residual = h - goal
    lower = np.where(residual <= 0, residual, -np.inf).argmax(axis=0)
    upper = np.where(residual >= 0, residual, np.inf).argmin(axis=0)
    j = np.arange(len(start))
    a, b = h[lower, j], h[upper, j]
    inside = (h.min(0) <= goal) & (goal <= h.max(0))
    prob = np.divide(
        goal - a, b - a, out=np.zeros_like(goal), where=(b > a) & inside
    )
    rng = np.random.default_rng([seed, 31845])
    u = rng.random(len(j))
    choice = np.where(
        inside, np.where(u < prob, upper, lower), np.abs(residual).argmin(0)
    )
    pick = choice[row]
    result = tuple(np.empty_like(x) for x in draws[0])
    for k, values in enumerate(draws):
        mask = pick == k
        for out, value in zip(result, values, strict=True):
            out[mask] = value[mask]
    return result


def draw(p, seed, gain=1.0):
    samples = []
    for clock in (
        seed,
        *np.random.SeedSequence([seed, 10247]).generate_state(3),
    ):
        observed = {}

        def capture(stage, mass, water, observed=observed):
            if stage == "rank_corrected":
                observed[stage] = mass.copy()

        mass, water, charge = composition.balanced(p, int(clock), capture)
        samples.append(
            (
                (1 - gain) * observed["rank_corrected"] + gain * mass,
                water,
                charge,
            )
        )
    return selections(p, seed, samples)
