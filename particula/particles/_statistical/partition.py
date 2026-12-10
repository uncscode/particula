"""Species-aware partitioning with hard per-member dry-mass windows."""

import numpy as np

LEVELS = np.r_[
    0,
    1e-10,
    1e-8,
    1e-6,
    1e-4,
    0.001,
    0.01,
    0.025,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.99,
    1.0,
]


def _get_fraction_priority(mass, frac, levels):
    """Weight members by how rarely other dry mass shares their threshold
    states.

    Args:
        mass: Total dry mass (kg) per member.
        frac: Dimensionless dry fractions by member and species.
        levels: Ordered dimensionless thresholds from zero to one.

    Returns:
        Normalized priority per member. If all threshold states coincide, the
        priorities reduce to dry mass shares.
    """
    z = np.zeros(len(mass))
    w = mass / mass.sum()
    for f in frac.T:
        for t in levels:
            passed = f <= t
            p = w @ passed
            z += np.where(passed, 1 - p, p)
    z *= w
    return z / z.sum() if z.sum() else w


def _get_sort_coordinates(mass_by_species, densities):
    """Get reproducible coordinates for dry-mass and volume ordering.

    Args:
        mass_by_species: Dry mass (kg) by member and species, with positive
            member totals.
        densities: Dry material densities (kg/m³) in species-column order.

    Returns:
        Member total dry mass (kg) and dry volume (m³). The volume sort key
        rounds away 12 significand bits to stabilize ties; the source masses
        retain full precision.
    """
    total = np.zeros(len(mass_by_species), dtype=np.float64)
    volume = np.zeros_like(total)
    for j in range(mass_by_species.shape[1]):
        value = mass_by_species[:, j]
        total += value
        volume += value / densities[j]
    bits = volume.view(np.uint64)
    rounded = ((bits + np.uint64(2048)) >> np.uint64(12)) << np.uint64(12)
    return total, rounded.view(np.float64)


def _get_row_indices(counts):
    """Map contiguous row counts to their expanded member indices.

    Args:
        counts: Member counts for consecutive nonempty rows.

    Returns:
        Integer row index for each member.
    """
    return np.searchsorted(
        counts.cumsum(), np.arange(int(counts.sum())), side="right"
    )


def _get_class_allocations(m, w, q, rho, blend, nrows):
    """Allocate rows among charge, size and composition classes.

    Args:
        m: Dry mass (kg) by member and species, with positive member totals.
        w: Liquid water mass (kg) per member.
        q: Signed charge per member in elementary-charge units.
        rho: Dry material densities (kg/m³) in species-column order.
        blend: Dimensionless cloud allocation blend from zero to one.
        nrows: Available statistical rows in this box.

    Returns:
        Class index per member, normalized member priorities and row count per
        class.

    Raises:
        ValueError: The row budget is below the class count or above the member
            count.
    """
    n, s = m.shape
    mass, volume = _get_sort_coordinates(m, rho)
    d = np.cbrt(volume * 6 / np.pi)
    wet = np.cbrt((volume + w / 1000) * 6 / np.pi)
    label = (
        q.astype("i8") * 3
        + ((wet >= 2e-6).astype(int) + (wet >= 1e-4)) * (w > 0)
    ) * s + m.argmax(1)
    side = max(2, int(np.ceil(0.001 * n)))
    ds = np.sort(d)
    ratios = ds[side : n - side + 1] / ds[side - 1 : n - side]
    j = int(ratios.argmax()) + side if len(ratios) else 0
    if ratios.size and ds[j] >= 1.5 * ds[j - 1]:
        label = label * 2 + (d > np.sqrt(ds[j] * ds[j - 1]))
    hosts = (m > 0).sum(0)
    for j in np.lexsort(np.stack((np.arange(s), hosts))):
        if 0 < int(hosts[j]) < n:
            cand = label * 2 + (m[:, j] > 0)
            if np.unique(cand).size <= nrows:
                label = np.unique(cand, return_inverse=True)[1]
    _, group, sizes = np.unique(label, return_inverse=True, return_counts=True)
    dry = 0.25 - 0.20 * blend
    water = 0.05 * blend if float(w.sum()) > 0 else 0.0
    totals = m.sum(0)
    present = totals > 0
    channels = m[:, present] / totals[present]
    chemistry = channels.mean(1)
    priority = (
        (1 - 2 * dry - water) / n + dry * mass / mass.sum() + dry * chemistry
    )
    if water:
        priority += water * w / w.sum()
    priority = 0.8 * priority + 0.2 * _get_fraction_priority(
        mass, m / mass[:, None], LEVELS
    )
    importance = np.bincount(group, weights=priority)
    rows = np.ones(len(sizes), dtype=int)
    if len(rows) > nrows or n < nrows:
        raise ValueError("insufficient row budget or members")
    for _ in range(nrows - len(rows)):
        j = np.argmax(np.where(rows < sizes, importance / rows, -1))
        rows[j] += 1
    return group, priority, rows


def _get_chemistry_split(segment, x, weight, row, counts, st):
    """Find a two-population split along each row’s most variable coordinate.

    Args:
        segment: Grouped sum callable accepting values and group start indices.
        x: Square roots of the dry species fractions by member.
        weight: Positive dry mass weight (kg) per member.
        row: Owning statistical row index per member.
        counts: Member counts for consecutive nonempty rows.
        st: Indices of the first members in consecutive rows.

    Returns:
        Boolean upper-population assignment per member and weighted variance
        reduction per row. A negative score marks an ineligible split.
    """
    n = len(x)
    r = len(counts)
    total = segment(weight, st)
    mean = segment(x * weight[:, None], st) / total[:, None]
    var = segment((x - mean[row]) ** 2 * weight[:, None], st) / total[:, None]
    dim = var.argmax(1)
    v = x[np.arange(n), dim[row]]
    ix = np.lexsort(np.stack((np.arange(n), v, row)))
    ordered = v[ix]
    wt = weight[ix] / total[row]
    dv = wt * (ordered - mean[row, dim[row]])

    def _get_row_cumulative_sum(values):
        """Accumulate values while resetting the sum at each row boundary.

        Args:
            values: Weights or weighted deviations ordered within each row.

        Returns:
            Inclusive cumulative sums in row and member order.
        """
        scan = np.r_[0.0, values.cumsum()]
        return scan[1:] - scan[st[row]]

    cum = _get_row_cumulative_sum(wt)
    sums = _get_row_cumulative_sum(dv)
    i = np.arange(n) - st[row] + 1
    gain = np.where(
        (i >= 2) & (i <= counts[row] - 2) & (ordered < np.roll(ordered, -1)),
        sums * sums / np.where((cum > 0) & (cum < 1), cum * (1 - cum), np.inf),
        -1,
    )
    best = np.lexsort(np.stack((np.arange(n), -gain, row)))[st]
    use = (
        (counts >= 8)
        & (var[np.arange(r), dim] > 1e-12)
        & (gain[best] >= 0.5 * var[np.arange(r), dim])
    )
    return (v > ordered[best[row]]) & use[row], np.where(
        use, gain[best] * total, -1.0
    )


def _get_chemistry_subgroups(segment, m, rho, order, counts, split):
    """Allocate up to four diameter-ordered subgroups per statistical row.

    Args:
        segment: Grouped sum callable accepting values and group start indices.
        m: Dry mass (kg) by member and species, with positive member totals.
        rho: Dry material densities (kg/m³) in species-column order.
        order: Source member indices in fitted row and subgroup order.
        counts: Member counts for consecutive nonempty rows.
        split: Whether to consider dividing a row into two chemistry
            populations.

    Returns:
        Reordered source indices, member counts per occupied subgroup and
        owning row indices. A chemistry split shares the four positions between
        populations.
    """
    a = m[order]
    row = _get_row_indices(counts)
    weight, volume = _get_sort_coordinates(a, rho)
    dia = np.cbrt((6 / np.pi) * volume) * 1e9
    n = len(a)
    r = len(counts)
    st = np.r_[0, counts.cumsum()[:-1]]
    group = 2 * row
    if split:
        x = np.sqrt(a / weight[:, None])
        right, _ = _get_chemistry_split(segment, x, weight, row, counts, st)
        group += right
    ix = np.lexsort(np.stack((np.arange(n), volume, group)))
    g, first, lens = np.unique(group[ix], return_index=True, return_counts=True)
    sub = _get_row_indices(lens)
    pos = np.arange(n) - first[sub]
    k = np.minimum(4, lens)
    if split:
        costs = []
        for num in (1, 2, 3):
            # Ceil partition inverse for edges floor(j*n/k).
            b = sub * num + ((pos + 1) * num - 1) // lens[sub]
            cnt = len(lens) * num
            w = weight[ix]
            d = dia[ix] - dia[ix[first[sub]]]
            ws = np.bincount(b, weights=w, minlength=cnt)
            mu = np.bincount(b, weights=w * d, minlength=cnt) / np.where(
                ws > 0, ws, 1
            )
            err = (
                np.bincount(b, weights=w * (d - mu[b]) ** 2, minlength=cnt)
                .reshape(-1, num)
                .sum(1)
            )
            costs.append(np.where(lens >= num, err, np.inf))
        allcost = np.full((r, 2, 3), np.inf)
        allcost[g // 2, g % 2] = np.stack(costs, axis=1)
        a, b = allcost[:, 0], allcost[:, 1]
        paired = np.isfinite(b[:, 0])
        choice = np.stack(
            (a[:, 1] + b[:, 1], a[:, 0] + b[:, 2], a[:, 2] + b[:, 0])
        ).argmin(0)
        nk = np.where(
            g % 2,
            np.asarray([2, 3, 1])[choice[g // 2]],
            np.asarray([2, 1, 3])[choice[g // 2]],
        )
        k = np.where(paired[g // 2], nk, k)
    bucket = sub * 4 + ((pos + 1) * k[sub] - 1) // lens[sub]
    _, first, ns = np.unique(bucket, return_index=True, return_counts=True)
    return order[ix], ns, row[ix][first]


def _allocate_window_rows(weight, minimum, capacity, total):
    """Assign an integer row budget within per-window bounds.

    Args:
        weight: Priority per mass window.
        minimum: Minimum number of rows in each window.
        capacity: Maximum row count per window.
        total: Total row budget to distribute.

    Returns:
        Integer allocation per window, starting at each minimum and
        distributing by priority per allocated row.

    Raises:
        ValueError: The total lies outside the combined minimum and capacity.
    """
    num = np.array(minimum, dtype=int)
    if num.sum() > total or sum(capacity) < total:
        raise ValueError(
            f"Infeasible minimum row count {num.sum()} for {total}"
        )
    for _ in range(total - num.sum()):
        num[np.argmax(np.where(num < capacity, weight / num, -1))] += 1
    return num


def _partition_members(data, rho, blend, ratio, ranks, budget):
    """Partition a resolved box into species-aware rows bounded in dry mass.

    Args:
        data: Resolved member arrays: dry masses (members, species) in kg,
            water masses (kg), and signed elementary charges.
        rho: Dry material densities (kg/m³) in species-column order.
        blend: Dimensionless cloud allocation blend from zero to one.
        ratio: Maximum allowed ratio of largest to smallest dry member mass
            within a row.
        ranks: Per-species empirical mass ranks, shaped (members, species).
        budget: Number of available statistical rows.

    Returns:
        Concatenated source member indices, member count per fitted row and the
        class label of each source member.

    Raises:
        ValueError: The requested rows cannot accommodate the classes or hard
            mass windows.
    """
    group, priority, original_rows = _get_class_allocations(
        *data, rho, blend, budget
    )
    coord = data[0].sum(1)
    # Each greedy contiguous window supplies a mandatory row and fits within
    # the ratio.
    # Treat physical and chemistry classes as hard boundaries.
    windows = []
    for k in range(len(original_rows)):
        idx = np.flatnonzero(group == k)
        idx = idx[np.argsort(coord[idx], kind="stable")]
        x = coord[idx]
        lo = 0
        blocks = []
        while lo < len(idx):
            hi = np.searchsorted(x, x[lo] * ratio, side="right")
            blocks.append(idx[lo:hi])
            lo = hi
        windows.append(blocks)
    minrows = np.array([len(blocks) for blocks in windows])
    original_rows = np.array(original_rows)
    # Keep production class allocations whenever feasible. Move only the
    # mandatory shortfall.
    rows = np.maximum(minrows, original_rows)
    weights = np.bincount(group, weights=priority)
    while rows.sum() > budget:
        donors = np.where(rows > minrows)[0]
        if not len(donors):
            raise ValueError(
                f"Infeasible mass windows require {minrows.sum()} rows"
            )
        rows[donors[np.argmin(weights[donors] / (rows[donors] - 1))]] -= 1
    result = []

    def _split_window(idx, n):
        """Append priority-balanced leaves of a mass window to the row list.

        Args:
            idx: Source indices in the current window or subpartition.
            n: Number of output rows to form from these members.
        """
        if n == 1:
            result.append(idx)
            return
        axis = np.argmax(np.var(ranks[idx], axis=0))
        idx = idx[np.argsort(ranks[idx, axis], kind="stable")]
        nleft = n // 2
        cum = priority[idx].cumsum()
        cut = int(
            np.clip(
                np.searchsorted(cum, cum[-1] * nleft / n) + 1,
                nleft,
                len(idx) - (n - nleft),
            )
        )
        _split_window(idx[:cut], nleft)
        _split_window(idx[cut:], n - nleft)

    for blocks, num in zip(windows, rows, strict=True):
        ns = _allocate_window_rows(
            np.array([priority[b].sum() for b in blocks]),
            np.ones(len(blocks)),
            np.array([len(b) for b in blocks]),
            num,
        )
        for b, n in zip(blocks, ns, strict=True):
            _split_window(b, n)
    return np.concatenate(result), np.array([len(ix) for ix in result]), group
