"""Fit conditional dry mass, composition and diameter to occupied subgroups."""

import numpy as np

from particula.particles._statistical.mass_triangle import (
    TRIANGLE_MODES,
    TRIANGLE_SKEWNESS,
    _get_dry_mass_fractions,
    _get_group_totals,
    _get_independent_columns,
    _get_subgroup_indices,
)


def _fit_subgroup_triangles(
    species_masses,
    water,
    charge,
    species_density,
    registry,
    order,
    row_counts,
    subgroup_counts,
    subgroup_rows,
):
    """Fit dry-mass triangles and conditional chemistry to ordered subgroups.

    Args:
        species_masses: Dry mass (kg) by member and species, with positive
            member totals.
        water: Liquid water mass (kg) per member.
        charge: Signed charge per member in elementary-charge units.
        species_density: Dry material densities (kg/m³) in species-column order.
        registry: Stable integer material IDs in dry-species order.
        order: Source member indices in fitted row and subgroup order.
        row_counts: Source member count per statistical row.
        subgroup_counts: Source member count per occupied subgroup.
        subgroup_rows: Owning row index for each occupied subgroup.

    Returns:
        Subgroup packet with mass and water inventories (kg), dry diameter
        targets (m), relative triangle modes, slopes and nine chemistry ranks
        per row.
    """
    mass = species_masses.sum(1)
    dry_volume = species_masses @ (1 / species_density)
    row_count = len(row_counts)
    starts = np.r_[0, subgroup_counts.cumsum()[:-1]]
    member_subgroup = _get_subgroup_indices(subgroup_counts)
    species_masses, mass, water = (
        species_masses[order],
        mass[order],
        water[order],
    )
    inventory = _get_group_totals(species_masses, starts)
    total = inventory.sum(1)
    subgroup_fractions = inventory / total[:, None]
    dominant = subgroup_fractions.argmax(1)
    mean_dry_mass = total / subgroup_counts
    relative_mass_offset = mass / mean_dry_mass[member_subgroup] - 1
    mass_variance = (
        _get_group_totals(relative_mass_offset * relative_mass_offset, starts)
        / subgroup_counts
    )
    relative_spread = np.sqrt(mass_variance)
    skew = _get_group_totals(relative_mass_offset**3, starts) / (
        subgroup_counts * np.maximum(relative_spread, 1e-12) ** 3
    )
    mode = np.interp(skew, TRIANGLE_SKEWNESS, TRIANGLE_MODES)
    slope = _get_group_totals(
        relative_mass_offset[:, None]
        * (
            species_masses / mean_dry_mass[member_subgroup, None]
            - (1 + relative_mass_offset[:, None])
            * subgroup_fractions[member_subgroup]
        ),
        starts,
    )
    slope /= (subgroup_counts * np.maximum(mass_variance, 1e-20))[:, None]
    residual = (
        _get_dry_mass_fractions(species_masses)
        - subgroup_fractions[member_subgroup]
        - slope[member_subgroup]
        * (relative_mass_offset / (1 + relative_mass_offset))[:, None]
    )
    # Nine joint residual vectors per row, ranked by a deterministic
    # composition contrast.
    member_row = subgroup_rows[member_subgroup]
    component_order = np.argsort(np.argsort(registry))
    projection = np.cos((component_order + 1) * 2.39996323)
    ranked = np.lexsort((residual @ projection, member_row))
    row_starts = np.r_[0, row_counts.cumsum()[:-1]]
    rank = (
        np.arange(len(species_masses)) - row_starts[member_row] + 0.5
    ) / row_counts[member_row]
    bucket = 9 * member_row + np.minimum((rank * 9).astype(int), 8)
    unique, first, sizes = np.unique(
        bucket, return_index=True, return_counts=True
    )
    knots = np.zeros((row_count * 9, len(species_density)))
    knots[unique] = _get_group_totals(residual[ranked], first) / sizes[:, None]
    diameter = np.cbrt(6 / np.pi * dry_volume[order])
    return dict(
        version=np.uint8(2),
        registry=np.asarray(registry, dtype="i4"),
        rho=np.asarray(species_density),
        count=subgroup_counts.astype("i4"),
        row=subgroup_rows.astype("i4"),
        charge=charge[order[starts]].astype("i4"),
        total=total,
        dom=dominant.astype("u1"),
        free=_get_independent_columns(subgroup_fractions, dominant).astype(
            "f4"
        ),
        cv=relative_spread.astype("f4"),
        mode=mode.astype("f4"),
        slopes=_get_independent_columns(slope, dominant).astype("f4"),
        target=_get_group_totals(mass * diameter, starts) / total,
        water=_get_group_totals(water, starts),
        residual=knots.reshape(row_count, 9, -1).astype("f4"),
    )
