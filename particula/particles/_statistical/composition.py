"""Variable-S row archive, conservative quartile shares, chemistry spread
and parcel balance.
"""

import numpy as np

from particula.particles._statistical import mass_triangle as mc

QMAX = 65535


def _pack_row_inventories(p, m):
    """Encode row inventories and apportion each species among its subgroups.

    Args:
        p: Mutable subgroup packet containing the source ordering in _order.
        m: Dry mass (kg) by member and species, with positive member totals.

    Returns:
        Subgroup-to-row indices and the original fit ordering. The packet is
        updated in place.

    Raises:
        ArithmeticError: Integer shares lose mass or alter species occupancy.
        ValueError: A positive independent mass fraction underflows float32.
    """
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
    anchor = mc._get_group_totals(m[order], start)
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
    encoded = mc._get_independent_columns(frac, dom).astype("f4")
    if np.any((encoded == 0) & (mc._get_independent_columns(frac, dom) > 0)):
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


def _get_subgroup_inventories(p):
    """Recover subgroup inventories from row totals and integer mass shares.

    Args:
        p: Fitted box packet with row and subgroup arrays.

    Returns:
        Packet view with subgroup dry totals (kg), free species fractions,
        slope reference indices and water masses (kg). Other fields are shared.
    """
    s = len(p["rho"])
    inv = np.column_stack(
        (
            p["total"][:, None]
            * mc._get_closed_species_columns(p["free"], p["dom"], 1.0),
            p["water"],
        )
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
        p,
        total=t,
        free=mc._get_independent_columns(f, dom),
        dom=dom,
        water=vals[:, -1],
    )


def _get_mass_weighted_quantiles(x, mass):
    """Interpolate fraction quantiles at mass-weighted cumulative midpoints.

    Args:
        x: Dimensionless values by member and species.
        mass: Total dry mass (kg) per member.

    Returns:
        Array of 65 quantiles per species, with shape (65, species).
    """
    out = np.empty((65, x.shape[1]))
    for j in range(x.shape[1]):
        ix = np.argsort(x[:, j], kind="stable")
        w = mass[ix]
        u = (np.cumsum(w) - 0.5 * w) / w.sum()
        out[:, j] = np.interp(mc.PROBS, u, x[ix, j])
    return out


def _calibrate_composition(m, reg, p, order, rank_delta=None):
    """Encode composition ranks and fit the remaining covariance and quantile
    error.

    Args:
        m: Dry mass (kg) by member and species, with positive member totals.
        reg: Stable integer material IDs in dry-species order.
        p: Mutable subgroup fit containing nine chemistry residuals per row.
        order: Source member indices in fitted row and subgroup order.
        rank_delta: Optional previously calibrated fraction-quantile
            corrections (65, species).

    Returns:
        The same packet, updated with row inventories, quantized chemistry
        ranks, covariance and parcel fraction-quantile corrections.
    """
    p["_order"] = order
    row, order = _pack_row_inventories(p, m)
    # A shared covariance for the S-1 independent mass-fraction residuals.
    # Estimate unexplained covariance after the nine joint local chemistry
    # ranks.
    n = p["count"]
    g = mc._get_subgroup_indices(n)
    r = row[g]
    st = np.r_[0, n.cumsum()[:-1]]
    fd = mc._get_dry_mass_fractions(m[order])
    avg = mc._get_group_totals(fd, st) / n[:, None]
    dev = fd - avg[g]
    axis = np.cos((np.argsort(np.argsort(reg)) + 1) * 2.39996323)
    ix = np.lexsort((dev @ axis, r))
    cnt = np.bincount(r)
    beg = np.r_[0, cnt.cumsum()[:-1]]
    ranks = (np.arange(len(r)) - beg[r] + 0.5) / cnt[r]
    slot = np.minimum((ranks * 9).astype(int), 8)
    err = np.empty_like(dev)
    err[ix] = dev[ix] - p["residual"][r, slot]
    spread = np.sqrt(mc._get_group_totals(err[:, :-1] ** 2, beg) / cnt[:, None])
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
    local = _get_decoded_composition(p)
    y, ww, qq = _draw_conditional_composition(local, 7101)
    y, _, _ = mc._regroup_for_rank_calibration(y, ww, qq, local)
    p["rank_delta"] = (
        _get_mass_weighted_quantiles(mc._get_dry_mass_fractions(m), m.sum(1))
        - _get_mass_weighted_quantiles(mc._get_dry_mass_fractions(y), y.sum(1))
    ).astype("f4")
    return p


def _get_decoded_composition(p):
    """Recover subgroup masses and decode the nine joint composition ranks.

    Args:
        p: Fitted box packet with row and subgroup arrays.

    Returns:
        Subgroup packet with a full zero-sum species residual vector at each
        row and rank.
    """
    local = _get_subgroup_inventories(p)
    residual = p["rank_codes"] * p["rank_scale"][:, None, :]
    local["residual"] = np.concatenate(
        (residual, -residual.sum(2, keepdims=True)), axis=2
    )
    return local


def _repair_member_masses(y, inventory, g, starts, count):
    """Repair invalid members and restore affected subgroup inventories.

    Args:
        y: Writable member-by-species dry mass array (kg), repaired in place.
        inventory: Target dry species masses (kg) by subgroup.
        g: Subgroup index for each member.
        starts: Indices of the first members in consecutive nonempty groups.
        count: Member counts for consecutive nonempty subgroups.

    Returns:
        The updated member-by-species array in kg.
    """
    bad = (y.sum(1) <= 0) | (y.min(1) < 0)
    if bad.any():
        affected = np.unique(g[bad])
        y[bad] = inventory[g[bad]] / count[g[bad], None]
        summed = mc._get_group_totals(y, starts)
        factors = np.ones_like(inventory)
        factors[affected] = np.divide(
            inventory[affected],
            summed[affected],
            out=np.zeros_like(summed[affected]),
            where=summed[affected] > 0,
        )
        y *= factors[g]
    return y


def _draw_conditional_composition(p, seed):
    """Draw conditional composition noise and restore dry species inventories.

    Args:
        p: Decoded packet with subgroup inventories, covariance factor and row
            spread.
        seed: Nonnegative seed for this diagnostic draw, independent of physics
            counters.

    Returns:
        Dry species masses (members, species) in kg, water (kg) and signed
        elementary charges per member.
    """
    m, w, q = mc._draw_mass_triangles(p, seed)
    g = mc._get_subgroup_indices(p["count"])
    row = p["row"][g]
    starts = np.r_[0, p["count"].cumsum()[:-1]]
    inventory = mc._get_group_totals(m, starts)
    m = _repair_member_masses(m, inventory, g, starts, p["count"])
    rng = np.random.default_rng([seed, 9141])
    noise = (
        rng.standard_normal((len(m), m.shape[1] - 1)) @ p["cov_factor"].T
    ) * p["row_sd"][row]
    noise = np.column_stack((noise, -noise.sum(1)))
    f = mc._get_dry_mass_fractions(m)
    # Contract a proposed residual at the simplex boundary, preserving
    # structural zeros.
    noise = np.where((f > 0) | (noise >= 0), noise, 0)
    cap = (
        np.divide(f, -noise, out=np.ones_like(f), where=noise < 0)
        .min(1)
        .clip(0, 1)
    )
    y = m.sum(1)[:, None] * np.maximum(f + noise * cap[:, None], 0)
    total = mc._get_group_totals(y, starts)
    y += np.where(((total == 0) & (inventory > 0))[g], m, 0)
    y *= np.divide(
        inventory,
        mc._get_group_totals(y, starts),
        out=np.zeros_like(inventory),
        where=inventory > 0,
    )[g]
    return _repair_member_masses(y, inventory, g, starts, p["count"]), w, q


def _draw_balanced_composition(p, seed, observe=None):
    """Correct composition quantiles and balance the parcel mean dry diameter.

    Args:
        p: Fitted box packet with row and subgroup arrays.
        seed: Nonnegative seed for this diagnostic draw, independent of physics
            counters.
        observe: Optional callback receiving stage name, dry masses and water
            after the raw draw and after quantile correction.

    Returns:
        Member dry species masses (kg), liquid water masses (kg) and signed
        elementary charges.
    """
    local = _get_decoded_composition(p)
    y, w, q = _draw_conditional_composition(local, seed)
    if observe is not None:
        observe("raw", y, w)
    g = mc._get_subgroup_indices(p["count"])
    starts = np.r_[0, p["count"].cumsum()[:-1]]
    inv = mc._get_group_totals(y, starts)
    m = y.sum(1)
    f = mc._get_dry_mass_fractions(y)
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
    missing = (mc._get_group_totals(z, starts) == 0) & (inv > 0)
    z += np.where(missing[g], y, 0.0)
    z[z.sum(1) == 0] = y[z.sum(1) == 0]
    z *= np.divide(
        inv,
        mc._get_group_totals(z, starts),
        out=np.zeros_like(inv),
        where=inv > 0,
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

    def _get_diameter_residual(v):
        """Measure the signed error in parcel mean dry diameter.

        Args:
            v: Trial dry species masses (kg) by member.

        Returns:
            Dry-mass-weighted mean diameter minus the stored target, in metres.
        """
        return (
            np.average(
                np.cbrt(6 / np.pi * (v @ (1 / p["rho"]))), weights=v.sum(1)
            )
            - target
        )

    e = _get_diameter_residual(z)
    other = avg[g] if e > 0 else np.maximum(0, avg[g] + diff * high[g, None])
    e1 = _get_diameter_residual(other)
    if e * e1 <= 0 and e != 0:
        lo, hi = 0.0, 1.0
        delta = other - z
        for _ in range(7):
            mid = (lo + hi) * 0.5
            if _get_diameter_residual(z + mid * delta) * e > 0:
                lo = mid
            else:
                hi = mid
        el, eh = (
            _get_diameter_residual(z + lo * delta),
            _get_diameter_residual(z + hi * delta),
        )
        prob = np.clip(el / (el - eh), 0, 1) if el != eh else 0.0
        a = hi if np.random.default_rng([seed, 79213]).random() < prob else lo
        z += a * delta
    elif abs(e1) < abs(e):
        z = other
    z = _repair_member_masses(z, inv, g, starts, p["count"])
    return z, w, q
