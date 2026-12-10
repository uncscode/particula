"""Stratified per-member dry mass and conditional composition. All
material quantities are kg.
"""

import numpy as np

TRIANGLE_MODES = np.linspace(1, 0, 1001)
TRIANGLE_SKEWNESS = (
    np.sqrt(2)
    * (1 - 2 * TRIANGLE_MODES)
    * (1 + TRIANGLE_MODES)
    * (2 - TRIANGLE_MODES)
    / (5 * (1 - TRIANGLE_MODES + TRIANGLE_MODES**2) ** 1.5)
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


def _get_dry_mass_fractions(species_masses):
    """Normalize each member by its own dry mass.

    Args:
        species_masses: Dry mass (kg) by member and species, with positive
            member totals.

    Returns:
        Dimensionless (members, species) array whose rows sum to one.
    """
    return species_masses / species_masses.sum(axis=1, keepdims=True)


def _get_independent_columns(species_columns, dependent_species):
    """Omit one dependent species coordinate from each row.

    Args:
        species_columns: Dense row-by-species fractions or slopes.
        dependent_species: Index of the omitted species in each row.

    Returns:
        Independent coordinates with shape (rows, species minus one).
    """
    return species_columns[
        np.arange(species_columns.shape[1]) != dependent_species[:, None]
    ].reshape(len(species_columns), -1)


def _get_closed_species_columns(
    independent_columns, dependent_species, row_sum
):
    """Restore the dependent species coordinate by closure.

    Args:
        independent_columns: Independent species coordinates in original column
            order.
        dependent_species: Index of the omitted species in each row.
        row_sum: Required row sum, one for fractions or zero for slopes.

    Returns:
        Dense row-by-species coordinates with the requested row sum.
    """
    species_columns = np.zeros(
        (len(dependent_species), independent_columns.shape[1] + 1)
    )
    species_columns[
        np.arange(species_columns.shape[1]) != dependent_species[:, None]
    ] = independent_columns.ravel()
    species_columns[np.arange(len(species_columns)), dependent_species] = (
        row_sum - species_columns.sum(1)
    )
    return species_columns


def _draw_mass_triangles(packet, seed):
    """Draw stratified mass triangles and restore each subgroup inventory.

    Args:
        packet: Decoded subgroup packet with means, nine chemistry ranks,
            composition slopes and dry diameter targets.
        seed: Nonnegative seed for this diagnostic draw, independent of physics
            counters.

    Returns:
        Dry species masses (members, species) in kg, water mass (kg) and signed
        elementary charges per member.
    """
    subgroup_counts = packet["count"].astype(int)
    member_subgroup = _get_subgroup_indices(subgroup_counts)
    starts = np.r_[0, subgroup_counts.cumsum()[:-1]]
    index_in_subgroup = (
        np.arange(len(member_subgroup)) - starts[member_subgroup]
    )
    rng = np.random.default_rng(seed)
    # Stratified triangular quantiles, independently rotated within every
    # stratum.
    cumulative_probability = (
        index_in_subgroup + rng.random(len(subgroup_counts))[member_subgroup]
    ) / subgroup_counts[member_subgroup]
    mode = packet["mode"].astype(float)
    mass_quantile = np.where(
        cumulative_probability < mode[member_subgroup],
        np.sqrt(cumulative_probability * mode[member_subgroup]),
        1 - np.sqrt((1 - cumulative_probability) * (1 - mode[member_subgroup])),
    )
    mass_quantile -= (
        _get_group_totals(mass_quantile, starts) / subgroup_counts
    )[member_subgroup]
    mass_quantile /= np.maximum(
        np.sqrt(
            _get_group_totals(mass_quantile * mass_quantile, starts)
            / subgroup_counts
        ),
        1e-12,
    )[member_subgroup]
    mean_dry_mass = packet["total"] / subgroup_counts
    subgroup_fractions = _get_closed_species_columns(
        packet["free"], packet["dom"], 1.0
    )
    slopes = _get_closed_species_columns(packet["slopes"], packet["dom"], 0.0)
    row = packet["row"][member_subgroup]
    # Shuffle stratified chemistry ranks independently of the size coordinate.
    rank_order = np.lexsort((rng.random(len(member_subgroup)), row))
    row_counts = np.bincount(row)
    chemistry_rank = (
        np.arange(len(member_subgroup))
        - np.repeat(np.r_[0, row_counts.cumsum()[:-1]], row_counts)
        + 0.5
    ) / row_counts[row]
    rank_bins = np.empty(len(member_subgroup), int)
    rank_bins[rank_order] = np.minimum((9 * chemistry_rank).astype(int), 8)
    member_fractions = (
        subgroup_fractions[member_subgroup] + packet["residual"][row, rank_bins]
    )
    member_fractions = np.maximum(member_fractions, 0.0)
    empty_fractions = member_fractions.sum(1) < 1e-30
    member_fractions[empty_fractions] = subgroup_fractions[
        member_subgroup[empty_fractions]
    ]
    member_fractions /= member_fractions.sum(1)[:, None]
    # Match the mass-weighted dry diameter on a positive mass triangle. Account
    # for chemistry-dependent density in the width solve before inventory
    # closure.
    inverse_density = 1 / packet["rho"]
    base_specific_volume, slope_specific_volume = (
        member_fractions @ inverse_density,
        slopes @ inverse_density,
    )
    lower_width = np.zeros(len(subgroup_counts))
    maximum_width = np.minimum(
        3 * packet["cv"],
        0.98 / np.maximum(-np.minimum.reduceat(mass_quantile, starts), 1e-8),
    )
    upper_width = maximum_width.copy()

    def _get_diameter_centroid(width):
        """Evaluate the dry-mass-weighted diameter for a trial triangle width.

        Args:
            width: Trial dimensionless mass amplitude per subgroup.

        Returns:
            Dry-mass-weighted mean diameter (m) for each subgroup.
        """
        relative_mass_offset = width[member_subgroup] * mass_quantile
        volume = np.maximum(
            (1 + relative_mass_offset) * base_specific_volume
            + slope_specific_volume[member_subgroup] * relative_mass_offset,
            1e-30,
        )
        return (
            _get_group_totals(
                (1 + relative_mass_offset)
                * np.cbrt(
                    (6 / np.pi) * mean_dry_mass[member_subgroup] * volume
                ),
                starts,
            )
            / subgroup_counts
        )

    # Choose the closest endpoint for unbracketed targets.
    lower_centroid, upper_centroid = (
        _get_diameter_centroid(lower_width),
        _get_diameter_centroid(upper_width),
    )
    increasing = upper_centroid >= lower_centroid
    for _ in range(10):
        trial_width = (lower_width + upper_width) * 0.5
        raise_lower_bound = (
            _get_diameter_centroid(trial_width) < packet["target"]
        ) == increasing
        lower_width = np.where(raise_lower_bound, trial_width, lower_width)
        upper_width = np.where(raise_lower_bound, upper_width, trial_width)
    width = np.where(
        (lower_centroid - packet["target"])
        * (upper_centroid - packet["target"])
        <= 0,
        (lower_width + upper_width) * 0.5,
        np.where(
            abs(lower_centroid - packet["target"])
            < abs(upper_centroid - packet["target"]),
            0.0,
            maximum_width,
        ),
    )
    relative_mass_offset = width[member_subgroup] * mass_quantile
    species_masses = np.maximum(
        (1 + relative_mass_offset[:, None]) * member_fractions
        + slopes[member_subgroup] * relative_mass_offset[:, None],
        0.0,
    )
    subgroup_totals = _get_group_totals(species_masses, starts)
    # Populate any species clipped to zero throughout a stratum at its fitted
    # mean.
    missing = (subgroup_totals == 0) & (subgroup_fractions > 0)
    if np.any(missing):
        species_masses += (
            missing[member_subgroup] * subgroup_fractions[member_subgroup]
        )
        subgroup_totals = _get_group_totals(species_masses, starts)
    inventory = packet["total"][:, None] * subgroup_fractions
    species_masses *= np.divide(
        inventory,
        subgroup_totals,
        out=np.zeros_like(subgroup_fractions),
        where=subgroup_totals > 0,
    )[member_subgroup]
    member_dry_mass = species_masses.sum(1)
    water_mass_product = packet["water"][member_subgroup] * member_dry_mass
    water = water_mass_product / packet["total"][member_subgroup]
    # Evaporated slots can have representable water but an underflowing kg-
    # squared product.
    underflow_risk = (
        (water_mass_product < np.finfo(float).tiny)
        & (packet["water"][member_subgroup] > 0)
        & (member_dry_mass > 0)
    )
    if np.any(underflow_risk):
        water[underflow_risk] = packet["water"][
            member_subgroup[underflow_risk]
        ] * (
            member_dry_mass[underflow_risk]
            / packet["total"][member_subgroup[underflow_risk]]
        )
        # At the last binary64 quanta, independently rounded member shares may
        # no longer add up. Apportion the available integer quanta by largest
        # remainder.
        subgroup_water_mass = packet["water"]
        subnormal_water = (subgroup_water_mass > 0) & (
            subgroup_water_mass < np.finfo(float).tiny
        )
        if np.any(subnormal_water):
            water_quanta = np.zeros(len(subgroup_counts))
            water_quanta[subnormal_water] = np.ldexp(
                subgroup_water_mass[subnormal_water], 1074
            )
            ideal_quanta = water_quanta[member_subgroup] * (
                member_dry_mass / packet["total"][member_subgroup]
            )
            whole_quanta = np.floor(ideal_quanta)
            remainder = water_quanta - _get_group_totals(whole_quanta, starts)
            order = np.lexsort(
                (-(ideal_quanta - whole_quanta), member_subgroup)
            )
            remainder_rank = np.empty_like(member_subgroup)
            remainder_rank[order] = (
                np.arange(len(member_subgroup)) - starts[member_subgroup]
            )
            receives_extra_quantum = remainder_rank < remainder[member_subgroup]
            water[subnormal_water[member_subgroup]] = np.ldexp(
                (whole_quanta + receives_extra_quantum)[
                    subnormal_water[member_subgroup]
                ],
                -1074,
            )

    return species_masses, water, packet["charge"][member_subgroup]


def _regroup_for_rank_calibration(
    species_masses, water_mass, member_charge, packet
):
    """Average nearby compositions within each subgroup for rank calibration.

    Args:
        species_masses: Dry mass (kg) by member and species, with positive
            member totals.
        water_mass: Liquid water mass (kg) per member.
        member_charge: Signed charge per member in elementary-charge units.
        packet: Fitted box packet with row and subgroup arrays.

    Returns:
        Dry species masses (kg), water (kg) and charge with the original member
        count. Merged states are repeated according to their counts.
    """
    subgroup_counts = packet["count"].astype(int)
    member_subgroup = _get_subgroup_indices(subgroup_counts)
    member_dry_mass = species_masses.sum(1)
    volume_length_scale = np.cbrt(species_masses @ (1 / packet["rho"]))
    mass_fractions = species_masses / member_dry_mass[:, None]
    merge_coordinates = np.column_stack(
        (2 * np.log(volume_length_scale), np.sqrt(mass_fractions))
    )
    ordered = np.lexsort(
        (
            mass_fractions
            @ np.cos((packet["registry"].astype(int) + 1) * 2.39996323),
            member_subgroup,
        )
    )
    starts = np.r_[0, subgroup_counts.cumsum()[:-1]]
    index_in_subgroup = (
        np.arange(len(member_subgroup)) - starts[member_subgroup]
    )
    pair_starts = np.flatnonzero(
        (index_in_subgroup % 2 == 0)
        & (index_in_subgroup + 1 < subgroup_counts[member_subgroup])
    )
    first_member, second_member = ordered[pair_starts], ordered[pair_starts + 1]
    needed = max(
        0, len(species_masses) - 8 * np.minimum(2, subgroup_counts).sum()
    )
    if needed > len(first_member):
        # At lower row budgets one disjoint-pair pass cannot reach the target.
        # Split each ordered stratum into equal-count weighted clusters.
        clusters_per_subgroup = np.minimum(
            subgroup_counts, 8 * np.minimum(2, subgroup_counts)
        )
        sizes = np.concatenate(
            [
                np.diff(
                    np.arange(cluster_count + 1)
                    * int(member_count)
                    // cluster_count
                )
                for member_count, cluster_count in zip(
                    subgroup_counts, clusters_per_subgroup, strict=True
                )
            ]
        )
        begin = np.r_[0, sizes.cumsum()[:-1]]
        return (
            np.repeat(
                _get_group_totals(species_masses[ordered], begin)
                / sizes[:, None],
                sizes,
                axis=0,
            ),
            np.repeat(
                _get_group_totals(water_mass[ordered], begin) / sizes, sizes
            ),
            np.repeat(member_charge[ordered[begin]], sizes),
        )
    costs = (
        member_dry_mass[first_member]
        * member_dry_mass[second_member]
        / (member_dry_mass[first_member] + member_dry_mass[second_member])
    ) * (
        (merge_coordinates[first_member] - merge_coordinates[second_member])
        ** 2
    ).sum(1)
    select = np.argsort(costs, kind="stable")[:needed]
    first_member, second_member = first_member[select], second_member[select]
    regrouped_species_masses = species_masses.copy()
    regrouped_water_mass = water_mass.copy()
    regrouped_species_masses[first_member] = regrouped_species_masses[
        second_member
    ] = (species_masses[first_member] + species_masses[second_member]) * 0.5
    regrouped_water_mass[first_member] = regrouped_water_mass[second_member] = (
        water_mass[first_member] + water_mass[second_member]
    ) * 0.5
    return regrouped_species_masses, regrouped_water_mass, member_charge.copy()


QUANTILE_PROBABILITIES = np.linspace(0, 1, 65)
