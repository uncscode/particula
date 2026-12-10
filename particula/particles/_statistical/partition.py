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


def fraction_priority(mass, frac, levels):
    """Weight dry mass by its mean threshold-state discrepancy from other
    dry mass.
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


def sort_coordinates(mass_by_species, densities):
    """Fixed species order removes BLAS-dependent reductions. Round the
    volume coordinate used for partition decisions.

    Rounding away the lowest 12 significand bits merges relative differences
    of order 1e-12. Ties then use total dry mass and input member index.
    All inventory, physical size and triangle fits retain the original masses.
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


def ids(counts):
    return np.searchsorted(
        counts.cumsum(), np.arange(int(counts.sum())), side="right"
    )


def layout(m, w, q, rho, blend, nrows):
    n, s = m.shape
    mass, volume = sort_coordinates(m, rho)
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
    priority = 0.8 * priority + 0.2 * fraction_priority(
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


def split_candidate(segment, x, weight, row, counts, st):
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

    def cumulative(values):
        scan = np.r_[0.0, values.cumsum()]
        return scan[1:] - scan[st[row]]

    cum = cumulative(wt)
    sums = cumulative(dv)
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


def chemistry_slots(segment, m, rho, order, counts, split):
    a = m[order]
    row = ids(counts)
    weight, volume = sort_coordinates(a, rho)
    dia = np.cbrt((6 / np.pi) * volume) * 1e9
    n = len(a)
    r = len(counts)
    st = np.r_[0, counts.cumsum()[:-1]]
    group = 2 * row
    if split:
        x = np.sqrt(a / weight[:, None])
        right, _ = split_candidate(segment, x, weight, row, counts, st)
        group += right
    ix = np.lexsort(np.stack((np.arange(n), volume, group)))
    g, first, lens = np.unique(group[ix], return_index=True, return_counts=True)
    sub = ids(lens)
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


def distribute(weight, minimum, capacity, total):
    num = np.array(minimum, dtype=int)
    if num.sum() > total or sum(capacity) < total:
        raise ValueError(
            f"Infeasible minimum row count {num.sum()} for {total}"
        )
    for _ in range(total - num.sum()):
        num[np.argmax(np.where(num < capacity, weight / num, -1))] += 1
    return num


def partition(data, rho, blend, ratio, ranks, budget):
    group, priority, original_rows = layout(*data, rho, blend, budget)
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

    def split(idx, n):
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
        split(idx[:cut], nleft)
        split(idx[cut:], n - nleft)

    for blocks, num in zip(windows, rows, strict=True):
        ns = distribute(
            np.array([priority[b].sum() for b in blocks]),
            np.ones(len(blocks)),
            np.array([len(b) for b in blocks]),
            num,
        )
        for b, n in zip(blocks, ns, strict=True):
            split(b, n)
    return np.concatenate(result), np.array([len(ix) for ix in result]), group
