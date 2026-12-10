"""Variable-S row archive, conservative quartile shares, chemistry spread
and parcel balance.
"""

import numpy as np

from particula.particles._statistical import mass_triangle as mc

regroup = mc.regroup
QMAX = 65535


def pack_rows(p, m, w):
    row = p["row"].astype(int)
    nrow = int(row[-1]) + 1
    s = len(p["registry"])
    # Reconstruct the original unrounded stratum inventory using the fit
    # ordering.
    volume = m @ (1 / p["rho"])
    # The caller supplies the same physical class labels used by the initial
    # fit.
    order = p.pop("_order")
    start = np.r_[0, p["count"].cumsum()[:-1]]
    anchor = mc.totals(m[order], start)
    by = np.column_stack((anchor, p.pop("water")))
    starts = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
    # Omitted empty strata are placed after the last occupied stratum per row.
    offset = np.arange(len(row)) - starts[row]
    slots = np.zeros((nrow, 4, s + 1))
    slots[row, offset] = by
    tot = slots.sum(1)
    row_total = tot[:, :s].sum(1)
    frac = tot[:, :s] / row_total[:, None]
    dom = frac.argmax(1)
    props = np.divide(
        slots,
        tot[:, None, :],
        out=np.zeros_like(slots),
        where=tot[:, None, :] > 0,
    )
    occupied = slots > 0
    scaled = props * (QMAX - occupied.sum(1)[:, None, :])
    parts = np.floor(scaled).astype("i4") + occupied
    remaining = np.where(tot > 0, QMAX - parts.sum(1), 0)
    ranks = np.argsort(
        np.argsort(-(scaled - np.floor(scaled)), axis=1, kind="stable"), axis=1
    )
    parts += ranks < remaining[:, None, :]
    if not np.array_equal(
        parts.sum(1), np.where(tot > 0, QMAX, 0)
    ) or not np.array_equal(parts > 0, occupied):
        raise ArithmeticError(
            "could not conservatively apportion subgroup shares"
        )
    encoded = mc.free_columns(frac, dom).astype("f4")
    if np.any((encoded == 0) & (mc.free_columns(frac, dom) > 0)):
        raise ValueError("a nonzero dry species fraction underflows float32")
    p.update(
        total=row_total,
        free=encoded,
        dom=dom.astype("u1"),
        water=tot[:, -1],
        shares=parts[:, :3, :].astype("u2"),
        slope_dom=p["dom"].copy(),
    )
    p["version"] = np.uint8(3)
    p["parcel_d"] = np.average(np.cbrt(6 / np.pi * volume), weights=m.sum(1))
    return row, order


def unpack(p):
    s = len(p["rho"])
    inv = np.column_stack(
        (p["total"][:, None] * mc.expand(p["free"], p["dom"], 1.0), p["water"])
    )
    parts = p["shares"].astype("i4")
    last = np.where(inv > 0, QMAX - parts.sum(1), 0)
    parts = np.concatenate((parts, last[:, None, :]), axis=1)
    row = p["row"].astype(int)
    starts = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
    vals = inv[row] * parts[row, np.arange(len(row)) - starts[row]] / QMAX
    t = vals[:, :s].sum(1)
    f = vals[:, :s] / t[:, None]
    # The dominant slope coordinate is independent of quantized row and stratum
    # fractions.
    dom = p["slope_dom"]
    return dict(
        p, total=t, free=mc.free_columns(f, dom), dom=dom, water=vals[:, -1]
    )


def weighted_quantiles(x, mass):
    out = np.empty((65, x.shape[1]))
    for j in range(x.shape[1]):
        ix = np.argsort(x[:, j], kind="stable")
        w = mass[ix]
        u = (np.cumsum(w) - 0.5 * w) / w.sum()
        out[:, j] = np.interp(mc.PROBS, u, x[ix, j])
    return out


def calibrate_layout(m, w, reg, p, order, rank_delta=None):
    """Apply the format-3 chemistry and parcel calibration to the fitted
    partition.
    """
    p["_order"] = order
    row, order = pack_rows(p, m, w)
    # A shared covariance for the S-1 independent mass-fraction residuals.
    # Estimate unexplained covariance after the nine joint local chemistry
    # ranks.
    n = p["count"]
    g = mc.group_ids(n)
    r = row[g]
    st = np.r_[0, n.cumsum()[:-1]]
    fd = mc.fractions(m[order])
    avg = mc.totals(fd, st) / n[:, None]
    dev = fd - avg[g]
    axis = np.cos((np.argsort(np.argsort(reg)) + 1) * 2.39996323)
    ix = np.lexsort((dev @ axis, r))
    cnt = np.bincount(r)
    beg = np.r_[0, cnt.cumsum()[:-1]]
    ranks = (np.arange(len(r)) - beg[r] + 0.5) / cnt[r]
    slot = np.minimum((ranks * 9).astype(int), 8)
    err = np.empty_like(dev)
    err[ix] = dev[ix] - p["residual"][r, slot]
    spread = np.sqrt(mc.totals(err[:, :-1] ** 2, beg) / cnt[:, None])
    z = np.divide(
        err[:, :-1],
        spread[r],
        out=np.zeros_like(err[:, :-1]),
        where=spread[r] > 0,
    )
    cov = z.T @ z / len(z)
    vals, vecs = np.linalg.eigh(cov)
    p["cov_factor"] = (vecs * np.sqrt(np.maximum(vals, 0))).astype("f4")
    p["row_sd"] = spread.astype("f4")
    # Scale the nine jointly sampled residual vectors to signed byte codes.
    knots = p.pop("residual")[:, :, :-1]
    scale = np.maximum(abs(knots).max(1), 1e-32) / 127
    p["rank_scale"] = scale.astype("f4")
    p["rank_codes"] = (
        np.rint(knots / scale[:, None, :]).clip(-127, 127).astype("i1")
    )
    if rank_delta is not None:
        p["rank_delta"] = rank_delta.copy()
        return p
    local = adapt(p)
    y, ww, qq = raw(local, 7101)
    y, _, _ = regroup(y, ww, qq, local)
    p["rank_delta"] = (
        weighted_quantiles(mc.fractions(m), m.sum(1))
        - weighted_quantiles(mc.fractions(y), y.sum(1))
    ).astype("f4")
    return p


def adapt(p):
    local = unpack(p)
    residual = p["rank_codes"] * p["rank_scale"][:, None, :]
    local["residual"] = np.concatenate(
        (residual, -residual.sum(2, keepdims=True)), axis=2
    )
    return local


def repair_empty(y, inventory, g, starts, count):
    """Give an emptied member its stratum mean, then restore the stratum
    inventory.
    """
    bad = (y.sum(1) <= 0) | (y.min(1) < 0)
    if bad.any():
        affected = np.unique(g[bad])
        y[bad] = inventory[g[bad]] / count[g[bad], None]
        summed = mc.totals(y, starts)
        factors = np.ones_like(inventory)
        factors[affected] = np.divide(
            inventory[affected],
            summed[affected],
            out=np.zeros_like(summed[affected]),
            where=summed[affected] > 0,
        )
        y *= factors[g]
    return y


def raw(p, seed):
    m, w, q = mc.draw(p, seed)
    g = mc.group_ids(p["count"])
    row = p["row"][g]
    starts = np.r_[0, p["count"].cumsum()[:-1]]
    inventory = mc.totals(m, starts)
    m = repair_empty(m, inventory, g, starts, p["count"])
    rng = np.random.default_rng([seed, 9141])
    noise = (
        rng.standard_normal((len(m), m.shape[1] - 1)) @ p["cov_factor"].T
    ) * p["row_sd"][row]
    noise = np.column_stack((noise, -noise.sum(1)))
    f = mc.fractions(m)
    # Contract a proposed residual at the simplex boundary, preserving
    # structural zeros.
    noise = np.where((f > 0) | (noise >= 0), noise, 0)
    cap = (
        np.divide(f, -noise, out=np.ones_like(f), where=noise < 0)
        .min(1)
        .clip(0, 1)
    )
    y = m.sum(1)[:, None] * np.maximum(f + noise * cap[:, None], 0)
    total = mc.totals(y, starts)
    y += np.where(((total == 0) & (inventory > 0))[g], m, 0)
    y *= np.divide(
        inventory,
        mc.totals(y, starts),
        out=np.zeros_like(inventory),
        where=inventory > 0,
    )[g]
    return repair_empty(y, inventory, g, starts, p["count"]), w, q


def balanced(p, seed, observe=None):
    local = adapt(p)
    y, w, q = raw(local, seed)
    if observe is not None:
        observe("raw", y, w)
    g = mc.group_ids(p["count"])
    starts = np.r_[0, p["count"].cumsum()[:-1]]
    inv = mc.totals(y, starts)
    m = y.sum(1)
    f = mc.fractions(y)
    for j in range(f.shape[1]):
        ix = np.argsort(f[:, j], kind="stable")
        val, first, cnt = np.unique(
            f[ix, j], return_index=True, return_counts=True
        )
        wt = np.add.reduceat(m[ix], first)
        prob = (wt.cumsum() - 0.5 * wt) / wt.sum()
        delta = np.interp(prob, mc.PROBS, p["rank_delta"][:, j])
        delta[val == 0] = 0.0
        f[ix, j] = np.repeat(np.maximum(0, val + delta), cnt)
    z = m[:, None] * f
    missing = (mc.totals(z, starts) == 0) & (inv > 0)
    z += np.where(missing[g], y, 0.0)
    z[z.sum(1) == 0] = y[z.sum(1) == 0]
    z *= np.divide(
        inv, mc.totals(z, starts), out=np.zeros_like(inv), where=inv > 0
    )[g]
    if observe is not None:
        observe("rank_corrected", z, w)
    # Parcel diameter balance interpolates between inventory-closed
    # perturbations.
    # The zero-width anchor is a lower-spread endpoint. Stretch around this mean
    # until hitting the first species positivity boundary within each stratum.
    avg = inv / p["count"][:, None]
    diff = z - avg[g]
    stretch = np.minimum.reduceat(
        np.divide(
            avg[g], -diff, out=np.full_like(diff, 4.0), where=diff < 0
        ).min(1),
        starts,
    )
    high = np.maximum(1.0, np.minimum(stretch, 4.0))
    # Retain calibrated chemistry wherever the base redraw already balances, or
    # move only along its feasible direction toward the target.
    target = float(p["parcel_d"])

    def signed(v):
        return (
            np.average(
                np.cbrt(6 / np.pi * (v @ (1 / p["rho"]))), weights=v.sum(1)
            )
            - target
        )

    e = signed(z)
    other = avg[g] if e > 0 else np.maximum(0, avg[g] + diff * high[g, None])
    e1 = signed(other)
    if e * e1 <= 0 and e != 0:
        lo, hi = 0.0, 1.0
        delta = other - z
        for _ in range(7):
            mid = (lo + hi) * 0.5
            if signed(z + mid * delta) * e > 0:
                lo = mid
            else:
                hi = mid
        el, eh = signed(z + lo * delta), signed(z + hi * delta)
        prob = np.clip(el / (el - eh), 0, 1) if el != eh else 0.0
        a = hi if np.random.default_rng([seed, 79213]).random() < prob else lo
        z += a * delta
    elif abs(e1) < abs(e):
        z = other
    z = repair_empty(z, inv, g, starts, p["count"])
    return z, w, q
