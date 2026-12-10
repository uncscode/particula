"""Analytic integrals of a compact mixture of chemistry ranks and mass
triangles.
"""

import numpy as np

from particula.particles._statistical import composition, mass_triangle


def partial(t, mode, low, span):
    """Return P(X <= t) and E[X 1(X <= t)] for a unit-mean triangular
    variate.
    """
    point = span == 0
    y = np.clip((t - low) / np.where(point, 1.0, span), 0.0, 1.0)
    left = y < mode
    lower = y * y / np.maximum(mode, 1e-100)
    upper = (1 - y) ** 2 / np.maximum(1 - mode, 1e-100)
    prob = np.where(left, lower, 1 - upper)
    # The truncated triangle on each outer tail has centroid 2/3 into that tail.
    moment = np.where(
        left,
        lower * (low + span * (2 * y / 3)),
        1 - upper * (low + span * (1 - 2 * (1 - y) / 3)),
    )
    return np.where(point, t >= 1.0, prob), np.where(point, t >= 1.0, moment)


def below(a, b, mode, low, span):
    """Integrate over a*X <= b; handle decreasing, constant and point cases."""
    t = b / np.where(a != 0, a, 1.0)
    p, m = partial(t, mode, low, span)
    return tuple(
        np.where(
            span == 0,
            a <= b,
            np.where(a == 0, b >= 0, np.where(a > 0, z, 1 - z)),
        )
        for z in (p, m)
    )


def basis(packet):
    p = composition.adapt(packet)
    f = mass_triangle.expand(p["free"], p["dom"], 1.0)
    slope = mass_triangle.expand(p["slopes"], p["dom"], 0.0)
    mode = p["mode"].astype(float)[:, None]
    span = p["cv"].astype(float)[:, None] / np.sqrt((1 - mode + mode**2) / 18)
    span = np.minimum(span, 0.98 * 3 / (1 + mode))
    low = 1 - span * (1 + mode) / 3
    high = low + span
    # Nine equally likely local ranks. Center the clipped offsets so their
    # expectation is the slot inventory and their individual fractions sum to
    # one.
    raw = np.maximum(f[:, None, :] + p["residual"][p["row"]], 0)
    raw = np.where(f[:, None, :] > 0, raw, 0)
    raw /= np.maximum(raw.sum(axis=2, keepdims=True), 1e-200)
    delta = raw - raw.mean(axis=1, keepdims=True)
    floor = delta.min(axis=1)
    scale = np.min(
        np.divide(f, -floor, out=np.ones_like(f), where=floor < 0), axis=1
    ).clip(0, 1)
    centers = f[:, None, :] + delta * scale[:, None, None]
    minstep = np.minimum(slope * (1 - 1 / low), slope * (1 - 1 / high))
    scale = (
        np.divide(
            centers,
            -minstep[:, None, :],
            out=np.ones_like(centers),
            where=minstep[:, None, :] < 0,
        )
        .min(axis=2)
        .clip(0, 1)
    )
    slopes = slope[:, None, :] * scale[:, :, None]
    return p, mode, low, span, centers, slopes


def direct(packet, grid, *, species_weighted=False):
    """Return cumulative extensive contributions for each statistical row.

    Chemistry thresholds use dry-mass weights for fit calibration. When
    species_weighted is true they instead integrate the selected species' kg.
    """
    p, mode, low, span, centers, slopes = basis(packet)
    cnt = p["count"][:, None]
    mass = p["total"][:, None]
    mean = mass / cnt
    diameter, fc = grid
    vol = (np.pi / 6) * diameter**3 / mean
    nd = len(diameter)
    nf = fc.shape[1]
    ns = fc.shape[0]
    slots = len(cnt)
    out = np.zeros((slots, 2 * nd + ns * nd + ns * nf))
    size = out[:, 2 * nd : (2 + ns) * nd].reshape(slots, ns, nd)
    comp = out[:, (2 + ns) * nd :].reshape(slots, ns, nf)
    for center, slope in zip(
        centers.transpose(1, 0, 2), slopes.transpose(1, 0, 2), strict=True
    ):
        # Species mass / slot mean mass = (center+slope)*X - slope.
        h = center + slope
        a = (h @ (1 / p["rho"]))[:, None]
        b = (slope @ (1 / p["rho"]))[:, None]
        prob, mom = below(a, vol + b, mode, low, span)
        out[:, :nd] += cnt * prob / 9
        out[:, nd : 2 * nd] += mass * mom / 9
        for j, cuts in enumerate(fc):
            size[:, j, :] += (
                mass * (h[:, j, None] * mom - slope[:, j, None] * prob) / 9
            )
            fraction_prob, chem = below(
                h[:, j, None] - cuts, slope[:, j, None], mode, low, span
            )
            if species_weighted:
                chem = h[:, j, None] * chem - slope[:, j, None] * fraction_prob
            comp[:, j, :] += mass * chem / 9
    start = np.r_[0, np.flatnonzero(np.diff(p["row"])) + 1]
    return np.add.reduceat(out, start, axis=0)


def reference(data, order, counts, grid, rho):
    m = data[0][order]
    mass = m.sum(1)
    f = m / mass[:, None]
    diam = np.cbrt(6 / np.pi * (m @ (1 / rho)))
    ids = np.repeat(np.arange(len(counts)), counts)

    def summed(x, w, cuts):
        b = np.searchsorted(cuts, x, side="left")
        n = len(cuts) + 1
        return (
            np.bincount(ids * n + b, weights=w, minlength=len(counts) * n)
            .reshape(len(counts), n)
            .cumsum(1)[:, :-1]
        )

    d, fc = grid
    return np.column_stack(
        [
            summed(diam, None, d),
            summed(diam, mass, d),
            *[summed(diam, mj, d) for mj in m.T],
            *[summed(f[:, j], mass, cuts) for j, cuts in enumerate(fc)],
        ]
    )


def objective(error, grid):
    """Equal weight for each of four curve families; species averaged
    within family.
    """
    n = len(grid[0])
    s = len(grid[1])
    return np.stack(
        [
            np.abs(t).mean(axis=-1)
            for t in np.split(error, [n, 2 * n, (2 + s) * n], axis=-1)
        ],
        axis=-1,
    )
