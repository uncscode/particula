"""Stratified per-member dry mass and conditional composition. All
material quantities are kg.
"""

import numpy as np

MODES = np.linspace(1, 0, 1001)
SKEWS = (
    np.sqrt(2)
    * (1 - 2 * MODES)
    * (1 + MODES)
    * (2 - MODES)
    / (5 * (1 - MODES + MODES**2) ** 1.5)
)


def group_ids(count):
    return np.repeat(np.arange(len(count)), count.astype(int))


def totals(values, starts):
    return np.add.reduceat(values, starts, axis=0)


def fractions(m):
    return m / m.sum(axis=1, keepdims=True)


def free_columns(full, dom):
    return full[np.arange(full.shape[1]) != dom[:, None]].reshape(len(full), -1)


def expand(free, dom, total):
    a = np.zeros((len(dom), free.shape[1] + 1))
    a[np.arange(a.shape[1]) != dom[:, None]] = free.ravel()
    a[np.arange(len(a)), dom] = total - a.sum(1)
    return a


def draw(p, seed):
    ns = p["count"].astype(int)
    g = group_ids(ns)
    starts = np.r_[0, ns.cumsum()[:-1]]
    i = np.arange(len(g)) - starts[g]
    rng = np.random.default_rng(seed)
    # Stratified triangular quantiles, independently rotated within every
    # stratum.
    u = (i + rng.random(len(ns))[g]) / ns[g]
    mode = p["mode"].astype(float)
    q = np.where(
        u < mode[g], np.sqrt(u * mode[g]), 1 - np.sqrt((1 - u) * (1 - mode[g]))
    )
    q -= (totals(q, starts) / ns)[g]
    q /= np.maximum(np.sqrt(totals(q * q, starts) / ns), 1e-12)[g]
    mean = p["total"] / ns
    f = expand(p["free"], p["dom"], 1.0)
    slopes = expand(p["slopes"], p["dom"], 0.0)
    row = p["row"][g]
    # Shuffle stratified chemistry ranks independently of the size coordinate.
    perm = np.lexsort((rng.random(len(g)), row))
    rc = np.bincount(row)
    rank = (
        np.arange(len(g)) - np.repeat(np.r_[0, rc.cumsum()[:-1]], rc) + 0.5
    ) / rc[row]
    slots = np.empty(len(g), int)
    slots[perm] = np.minimum((9 * rank).astype(int), 8)
    base = f[g] + p["residual"][row, slots]
    base = np.maximum(base, 0.0)
    static = base.sum(1) < 1e-30
    base[static] = f[g[static]]
    base /= base.sum(1)[:, None]
    # Match the mass-weighted dry diameter on a positive mass triangle. Account
    # for chemistry-dependent density in the width solve before inventory
    # closure.
    invrho = 1 / p["rho"]
    v0, vs = base @ invrho, slopes @ invrho
    lo = np.zeros(len(ns))
    cap = np.minimum(
        3 * p["cv"], 0.98 / np.maximum(-np.minimum.reduceat(q, starts), 1e-8)
    )
    hi = cap.copy()

    def centroid(width):
        x = width[g] * q
        volume = np.maximum((1 + x) * v0 + vs[g] * x, 1e-30)
        return (
            totals((1 + x) * np.cbrt((6 / np.pi) * mean[g] * volume), starts)
            / ns
        )

    # Choose the closest endpoint for unbracketed targets.
    start, end = centroid(lo), centroid(hi)
    increasing = end >= start
    for _ in range(10):
        mid = (lo + hi) * 0.5
        lower = (centroid(mid) < p["target"]) == increasing
        lo = np.where(lower, mid, lo)
        hi = np.where(lower, hi, mid)
    width = np.where(
        (start - p["target"]) * (end - p["target"]) <= 0,
        (lo + hi) * 0.5,
        np.where(abs(start - p["target"]) < abs(end - p["target"]), 0.0, cap),
    )
    x = width[g] * q
    result = np.maximum((1 + x[:, None]) * base + slopes[g] * x[:, None], 0.0)
    predicted = totals(result, starts)
    # Populate any species clipped to zero throughout a stratum at its fitted
    # mean.
    missing = (predicted == 0) & (f > 0)
    if np.any(missing):
        result += missing[g] * f[g]
        predicted = totals(result, starts)
    inventory = p["total"][:, None] * f
    result *= np.divide(
        inventory, predicted, out=np.zeros_like(f), where=predicted > 0
    )[g]
    dry = result.sum(1)
    product = p["water"][g] * dry
    water = product / p["total"][g]
    # Evaporated slots can have representable water but an underflowing kg-
    # squared product.
    risky = (product < np.finfo(float).tiny) & (p["water"][g] > 0) & (dry > 0)
    if np.any(risky):
        water[risky] = p["water"][g[risky]] * (
            dry[risky] / p["total"][g[risky]]
        )
        # At the last binary64 quanta, independently rounded member shares may
        # no longer add up. Apportion the available integer quanta by largest
        # remainder.
        total_water = p["water"]
        tiny = (total_water > 0) & (total_water < np.finfo(float).tiny)
        if np.any(tiny):
            units = np.zeros(len(ns))
            units[tiny] = np.ldexp(total_water[tiny], 1074)
            ideal = units[g] * (dry / p["total"][g])
            whole = np.floor(ideal)
            remainder = units - totals(whole, starts)
            order = np.lexsort((-(ideal - whole), g))
            rank = np.empty_like(g)
            rank[order] = np.arange(len(g)) - starts[g]
            add = rank < remainder[g]
            water[tiny[g]] = np.ldexp((whole + add)[tiny[g]], -1074)

    return result, water, p["charge"][g]


def regroup(m, w, q, p):
    """Select low-cost disjoint within-stratum pairs to match the eight-
    state live budget.
    """
    ns = p["count"].astype(int)
    g = group_ids(ns)
    nmass = m.sum(1)
    d = np.cbrt(m @ (1 / p["rho"]))
    frac = m / nmass[:, None]
    xyz = np.column_stack((2 * np.log(d), np.sqrt(frac)))
    ordered = np.lexsort(
        (frac @ np.cos((p["registry"].astype(int) + 1) * 2.39996323), g)
    )
    starts = np.r_[0, ns.cumsum()[:-1]]
    k = np.arange(len(g)) - starts[g]
    ix = np.flatnonzero((k % 2 == 0) & (k + 1 < ns[g]))
    a, b = ordered[ix], ordered[ix + 1]
    needed = max(0, len(m) - 8 * np.minimum(2, ns).sum())
    if needed > len(a):
        # At lower row budgets one disjoint-pair pass cannot reach the target.
        # Split each ordered stratum into equal-count weighted clusters.
        k = np.minimum(ns, 8 * np.minimum(2, ns))
        sizes = np.concatenate(
            [
                np.diff(np.arange(target + 1) * int(n) // target)
                for n, target in zip(ns, k, strict=True)
            ]
        )
        begin = np.r_[0, sizes.cumsum()[:-1]]
        return (
            np.repeat(
                totals(m[ordered], begin) / sizes[:, None], sizes, axis=0
            ),
            np.repeat(totals(w[ordered], begin) / sizes, sizes),
            np.repeat(q[ordered[begin]], sizes),
        )
    costs = (nmass[a] * nmass[b] / (nmass[a] + nmass[b])) * (
        (xyz[a] - xyz[b]) ** 2
    ).sum(1)
    select = np.argsort(costs, kind="stable")[:needed]
    a, b = a[select], b[select]
    v = m.copy()
    z = w.copy()
    v[a] = v[b] = (m[a] + m[b]) * 0.5
    z[a] = z[b] = (w[a] + w[b]) * 0.5
    return v, z, q.copy()


PROBS = np.linspace(0, 1, 65)
