"""Fit conditional dry mass, composition and diameter to occupied subgroups."""

import numpy as np

from particula.particles._statistical.mass_triangle import (
    MODES,
    SKEWS,
    _get_dry_mass_fractions,
    _get_group_totals,
    _get_independent_columns,
    _get_subgroup_indices,
)


def _fit_subgroup_triangles(
    m, water, charge, rho, registry, order, count, ns, row
):
    """Fit dry-mass triangles and conditional chemistry to ordered subgroups.

    Args:
        m: Dry mass (kg) by member and species, with positive member totals.
        water: Liquid water mass (kg) per member.
        charge: Signed charge per member in elementary-charge units.
        rho: Dry material densities (kg/m³) in species-column order.
        registry: Stable integer material IDs in dry-species order.
        order: Source member indices in fitted row and subgroup order.
        count: Source member count per statistical row.
        ns: Source member count per occupied subgroup.
        row: Owning row index for each occupied subgroup.

    Returns:
        Subgroup packet with mass and water inventories (kg), dry diameter
        targets (m), relative triangle modes, slopes and nine chemistry ranks
        per row.
    """
    mass = m.sum(1)
    dry_vol = m @ (1 / rho)
    nrows = len(count)
    starts = np.r_[0, ns.cumsum()[:-1]]
    g = _get_subgroup_indices(ns)
    m, mass, water = m[order], mass[order], water[order]
    inventory = _get_group_totals(m, starts)
    total = inventory.sum(1)
    frac = inventory / total[:, None]
    dominant = frac.argmax(1)
    mean = total / ns
    x = mass / mean[g] - 1
    var = _get_group_totals(x * x, starts) / ns
    cv = np.sqrt(var)
    skew = _get_group_totals(x**3, starts) / (ns * np.maximum(cv, 1e-12) ** 3)
    mode = np.interp(skew, SKEWS, MODES)
    slope = _get_group_totals(
        x[:, None] * (m / mean[g, None] - (1 + x[:, None]) * frac[g]), starts
    )
    slope /= (ns * np.maximum(var, 1e-20))[:, None]
    residual = (
        _get_dry_mass_fractions(m) - frac[g] - slope[g] * (x / (1 + x))[:, None]
    )
    # Nine joint residual vectors per row, ranked by a deterministic
    # composition contrast.
    member_row = row[g]
    component_order = np.argsort(np.argsort(registry))
    projection = np.cos((component_order + 1) * 2.39996323)
    ranked = np.lexsort((residual @ projection, member_row))
    row_starts = np.r_[0, count.cumsum()[:-1]]
    rank = (np.arange(len(m)) - row_starts[member_row] + 0.5) / count[
        member_row
    ]
    bucket = 9 * member_row + np.minimum((rank * 9).astype(int), 8)
    unique, first, sizes = np.unique(
        bucket, return_index=True, return_counts=True
    )
    knots = np.zeros((nrows * 9, len(rho)))
    knots[unique] = _get_group_totals(residual[ranked], first) / sizes[:, None]
    diameter = np.cbrt(6 / np.pi * dry_vol[order])
    return dict(
        version=np.uint8(2),
        registry=np.asarray(registry, dtype="i4"),
        rho=np.asarray(rho),
        count=ns.astype("i4"),
        row=row.astype("i4"),
        charge=charge[order[starts]].astype("i4"),
        total=total,
        dom=dominant.astype("u1"),
        free=_get_independent_columns(frac, dominant).astype("f4"),
        cv=cv.astype("f4"),
        mode=mode.astype("f4"),
        slopes=_get_independent_columns(slope, dominant).astype("f4"),
        target=_get_group_totals(mass * diameter, starts) / total,
        water=_get_group_totals(water, starts),
        residual=knots.reshape(nrows, 9, -1).astype("f4"),
    )
