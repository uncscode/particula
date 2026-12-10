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


def _get_subgroup_indices(count):
    """Expand consecutive subgroup counts into a member-to-subgroup index.

    Args:
        count: Member counts for consecutive nonempty subgroups.

    Returns:
        Integer subgroup index for every member, in input group order.
    """
    return np.repeat(np.arange(len(count)), count.astype(int))


def _get_group_totals(values, starts):
    """Sum contiguous groups along the member axis.

    Args:
        values: Member-first array ordered by group.
        starts: Indices of the first members in consecutive nonempty groups.

    Returns:
        Group totals with the input units and trailing axes preserved.
    """
    return np.add.reduceat(values, starts, axis=0)


def _get_dry_mass_fractions(m):
    """Normalize each member by its own dry mass.

    Args:
        m: Dry mass (kg) by member and species, with positive member totals.

    Returns:
        Dimensionless (members, species) array whose rows sum to one.
    """
    return m / m.sum(axis=1, keepdims=True)


def _get_independent_columns(full, dom):
    """Omit one dependent species coordinate from each row.

    Args:
        full: Dense row-by-species fractions or slopes.
        dom: Index of the omitted species in each row.

    Returns:
        Independent coordinates with shape (rows, species minus one).
    """
    return full[np.arange(full.shape[1]) != dom[:, None]].reshape(len(full), -1)


def _get_closed_species_columns(free, dom, total):
    """Restore the omitted species coordinate by closure.

    Args:
        free: Independent species coordinates in original column order.
        dom: Index of the omitted species in each row.
        total: Required row sum, one for fractions or zero for slopes.

    Returns:
        Dense row-by-species coordinates with the requested row sum.
    """
    a = np.zeros((len(dom), free.shape[1] + 1))
    a[np.arange(a.shape[1]) != dom[:, None]] = free.ravel()
    a[np.arange(len(a)), dom] = total - a.sum(1)
    return a


def _draw_mass_triangles(p, seed):
    """Draw stratified mass triangles and restore each subgroup inventory.

    Args:
        p: Decoded subgroup packet with means, nine chemistry ranks,
            composition slopes and dry diameter targets.
        seed: Nonnegative seed for this diagnostic draw, independent of physics
            counters.

    Returns:
        Dry species masses (members, species) in kg, water mass (kg) and signed
        elementary charges per member.
    """
    ns = p["count"].astype(int)
    g = _get_subgroup_indices(ns)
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
    q -= (_get_group_totals(q, starts) / ns)[g]
    q /= np.maximum(np.sqrt(_get_group_totals(q * q, starts) / ns), 1e-12)[g]
    mean = p["total"] / ns
    f = _get_closed_species_columns(p["free"], p["dom"], 1.0)
    slopes = _get_closed_species_columns(p["slopes"], p["dom"], 0.0)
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

    def _get_diameter_centroid(width):
        """Evaluate the dry-mass-weighted diameter for a trial triangle width.

        Args:
            width: Trial dimensionless mass amplitude per subgroup.

        Returns:
            Dry-mass-weighted mean diameter (m) for each subgroup.
        """
        x = width[g] * q
        volume = np.maximum((1 + x) * v0 + vs[g] * x, 1e-30)
        return (
            _get_group_totals(
                (1 + x) * np.cbrt((6 / np.pi) * mean[g] * volume), starts
            )
            / ns
        )

    # Choose the closest endpoint for unbracketed targets.
    start, end = _get_diameter_centroid(lo), _get_diameter_centroid(hi)
    increasing = end >= start
    for _ in range(10):
        mid = (lo + hi) * 0.5
        lower = (_get_diameter_centroid(mid) < p["target"]) == increasing
        lo = np.where(lower, mid, lo)
        hi = np.where(lower, hi, mid)
    width = np.where(
        (start - p["target"]) * (end - p["target"]) <= 0,
        (lo + hi) * 0.5,
        np.where(abs(start - p["target"]) < abs(end - p["target"]), 0.0, cap),
    )
    x = width[g] * q
    result = np.maximum((1 + x[:, None]) * base + slopes[g] * x[:, None], 0.0)
    predicted = _get_group_totals(result, starts)
    # Populate any species clipped to zero throughout a stratum at its fitted
    # mean.
    missing = (predicted == 0) & (f > 0)
    if np.any(missing):
        result += missing[g] * f[g]
        predicted = _get_group_totals(result, starts)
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
            remainder = units - _get_group_totals(whole, starts)
            order = np.lexsort((-(ideal - whole), g))
            rank = np.empty_like(g)
            rank[order] = np.arange(len(g)) - starts[g]
            add = rank < remainder[g]
            water[tiny[g]] = np.ldexp((whole + add)[tiny[g]], -1074)

    return result, water, p["charge"][g]


def _regroup_for_rank_calibration(m, w, q, p):
    """Average nearby compositions within each subgroup for rank calibration.

    Args:
        m: Dry mass (kg) by member and species, with positive member totals.
        w: Liquid water mass (kg) per member.
        q: Signed charge per member in elementary-charge units.
        p: Fitted box packet with row and subgroup arrays.

    Returns:
        Dry species masses (kg), water (kg) and charge with the original member
        count. Merged states are repeated according to their counts.
    """
    ns = p["count"].astype(int)
    g = _get_subgroup_indices(ns)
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
                _get_group_totals(m[ordered], begin) / sizes[:, None],
                sizes,
                axis=0,
            ),
            np.repeat(_get_group_totals(w[ordered], begin) / sizes, sizes),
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
