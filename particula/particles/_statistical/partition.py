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


def _get_fraction_priority(mass, mass_fractions, levels):
    """Weight members by how rarely other dry mass shares their threshold
    states.

    Args:
        mass: Total dry mass (kg) per member.
        mass_fractions: Dimensionless dry fractions by member and species.
        levels: Ordered dimensionless thresholds from zero to one.

    Returns:
        Normalized priority per member. If all threshold states coincide, the
        priorities reduce to dry mass shares.
    """
    priority = np.zeros(len(mass))
    mass_weights = mass / mass.sum()
    for species_fraction in mass_fractions.T:
        for threshold in levels:
            passed = species_fraction <= threshold
            mass_below_threshold = mass_weights @ passed
            priority += np.where(
                passed, 1 - mass_below_threshold, mass_below_threshold
            )
    priority *= mass_weights
    return priority / priority.sum() if priority.sum() else mass_weights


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
    for species_index in range(mass_by_species.shape[1]):
        value = mass_by_species[:, species_index]
        total += value
        volume += value / densities[species_index]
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


def _get_class_allocations(
    species_masses,
    water_mass,
    member_charge,
    species_density,
    blend,
    row_budget,
    *,
    include_charge=True,
):
    """Allocate rows among charge, size and composition classes.

    Args:
        species_masses: Dry mass (kg) by member and species, with positive
            member totals.
        water_mass: Liquid water mass (kg) per member.
        member_charge: Signed charge per member in elementary-charge units.
        species_density: Dry material densities (kg/m³) in species-column order.
        blend: Dimensionless cloud allocation blend from zero to one.
        row_budget: Available statistical rows in this box.
        include_charge: Include exact member charge in row class labels. When
            False, distinct charge states share a size/composition row and are
            separated into charge-pure subgroups.

    Returns:
        Class index per member, normalized member priorities and row count per
        class.

    Raises:
        ValueError: The row budget is below the class count or above the member
            count.
    """
    member_count, species_count = species_masses.shape
    mass, volume = _get_sort_coordinates(species_masses, species_density)
    dry_diameter = np.cbrt(volume * 6 / np.pi)
    wet_diameter = np.cbrt((volume + water_mass / 1000) * 6 / np.pi)
    wet_tier = ((wet_diameter >= 2e-6).astype(int) + (wet_diameter >= 1e-4)) * (
        water_mass > 0
    )
    if include_charge:
        label = (
            member_charge.astype("i8") * 3 + wet_tier
        ) * species_count + species_masses.argmax(1)
    else:
        label = wet_tier * species_count + species_masses.argmax(1)
    side = max(2, int(np.ceil(0.001 * member_count)))
    sorted_diameters = np.sort(dry_diameter)
    ratios = (
        sorted_diameters[side : member_count - side + 1]
        / sorted_diameters[side - 1 : member_count - side]
    )
    gap_index = int(ratios.argmax()) + side if len(ratios) else 0
    if (
        ratios.size
        and sorted_diameters[gap_index] >= 1.5 * sorted_diameters[gap_index - 1]
    ):
        label = label * 2 + (
            dry_diameter
            > np.sqrt(
                sorted_diameters[gap_index] * sorted_diameters[gap_index - 1]
            )
        )
    hosts = (species_masses > 0).sum(0)
    for species_index in np.lexsort(
        np.stack((np.arange(species_count), hosts))
    ):
        if 0 < int(hosts[species_index]) < member_count:
            candidate_labels = label * 2 + (
                species_masses[:, species_index] > 0
            )
            if np.unique(candidate_labels).size <= row_budget:
                label = np.unique(candidate_labels, return_inverse=True)[1]
    _, group, sizes = np.unique(label, return_inverse=True, return_counts=True)
    dry_priority_weight = 0.25 - 0.20 * blend
    water_priority_weight = 0.05 * blend if float(water_mass.sum()) > 0 else 0.0
    totals = species_masses.sum(0)
    present = totals > 0
    channels = species_masses[:, present] / totals[present]
    chemistry = channels.mean(1)
    priority = (
        (1 - 2 * dry_priority_weight - water_priority_weight) / member_count
        + dry_priority_weight * mass / mass.sum()
        + dry_priority_weight * chemistry
    )
    if water_priority_weight:
        priority += water_priority_weight * water_mass / water_mass.sum()
    priority = 0.8 * priority + 0.2 * _get_fraction_priority(
        mass, species_masses / mass[:, None], LEVELS
    )
    importance = np.bincount(group, weights=priority)
    rows = np.ones(len(sizes), dtype=int)
    if len(rows) > row_budget or member_count < row_budget:
        raise ValueError("insufficient row budget or members")
    for _ in range(row_budget - len(rows)):
        selected_class = np.argmax(
            np.where(rows < sizes, importance / rows, -1)
        )
        rows[selected_class] += 1
    return group, priority, rows


def _get_chemistry_split(
    segment, fraction_coordinates, weight, row, counts, row_starts
):
    """Find a two-population split along each row’s most variable coordinate.

    Args:
        segment: Grouped sum callable accepting values and group start indices.
        fraction_coordinates: Square roots of the dry species fractions by
            member.
        weight: Positive dry mass weight (kg) per member.
        row: Owning statistical row index per member.
        counts: Member counts for consecutive nonempty rows.
        row_starts: Indices of the first members in consecutive rows.

    Returns:
        Boolean upper-population assignment per member and weighted variance
        reduction per row. A negative score marks an ineligible split.
    """
    member_count = len(fraction_coordinates)
    row_count = len(counts)
    total = segment(weight, row_starts)
    mean = (
        segment(fraction_coordinates * weight[:, None], row_starts)
        / total[:, None]
    )
    variance = (
        segment(
            (fraction_coordinates - mean[row]) ** 2 * weight[:, None],
            row_starts,
        )
        / total[:, None]
    )
    split_axis = variance.argmax(1)
    split_coordinate = fraction_coordinates[
        np.arange(member_count), split_axis[row]
    ]
    sort_order = np.lexsort(
        np.stack((np.arange(member_count), split_coordinate, row))
    )
    ordered = split_coordinate[sort_order]
    normalized_weights = weight[sort_order] / total[row]
    weighted_deviations = normalized_weights * (
        ordered - mean[row, split_axis[row]]
    )

    def _get_row_cumulative_sum(values):
        """Accumulate values while resetting the sum at each row boundary.

        Args:
            values: Weights or weighted deviations ordered within each row.

        Returns:
            Inclusive cumulative sums in row and member order.
        """
        scan = np.r_[0.0, values.cumsum()]
        return scan[1:] - scan[row_starts[row]]

    cumulative_weight = _get_row_cumulative_sum(normalized_weights)
    sums = _get_row_cumulative_sum(weighted_deviations)
    left_count = np.arange(member_count) - row_starts[row] + 1
    gain = np.where(
        (left_count >= 2)
        & (left_count <= counts[row] - 2)
        & (ordered < np.roll(ordered, -1)),
        sums
        * sums
        / np.where(
            (cumulative_weight > 0) & (cumulative_weight < 1),
            cumulative_weight * (1 - cumulative_weight),
            np.inf,
        ),
        -1,
    )
    best = np.lexsort(np.stack((np.arange(member_count), -gain, row)))[
        row_starts
    ]
    use = (
        (counts >= 8)
        & (variance[np.arange(row_count), split_axis] > 1e-12)
        & (gain[best] >= 0.5 * variance[np.arange(row_count), split_axis])
    )
    return (split_coordinate > ordered[best[row]]) & use[row], np.where(
        use, gain[best] * total, -1.0
    )


def _get_chemistry_subgroups(
    segment,
    species_masses,
    species_density,
    order,
    counts,
    split,
    *,
    charge=None,
    max_subgroups_per_row=4,
):
    """Allocate diameter-ordered and charge-pure subgroups per statistical row.

    Args:
        segment: Grouped sum callable accepting values and group start indices.
        species_masses: Dry mass (kg) by member and species, with positive
            member totals.
        species_density: Dry material densities (kg/m³) in species-column order.
        order: Source member indices in fitted row and subgroup order.
        counts: Member counts for consecutive nonempty rows.
        split: Whether to consider dividing a row into two chemistry
            populations.
        charge: Optional signed elementary charges by source member. When a row
            contains multiple distinct charge states, subgroups are partitioned
            by exact charge state so net charge and charge-class counts are
            preserved without exhausting core rows.
        max_subgroups_per_row: Upper bound on subgroups per row (at least 4).

    Returns:
        Reordered source indices, member counts per occupied subgroup and
        owning row indices.
    """
    ordered_masses = species_masses[order]
    row = _get_row_indices(counts)
    weight, volume = _get_sort_coordinates(ordered_masses, species_density)
    if charge is not None:
        ordered_charge = np.asarray(charge[order], dtype=np.int64)
        row_min = np.full(len(counts), np.iinfo(np.int64).max, dtype=np.int64)
        row_max = np.full(len(counts), np.iinfo(np.int64).min, dtype=np.int64)
        np.minimum.at(row_min, row, ordered_charge)
        np.maximum.at(row_max, row, ordered_charge)
        if np.any(row_min != row_max):
            # Multi-charge rows: keep every distinct charge state as a pure
            # subgroup within its owning size/composition row.
            sort_order = np.lexsort(
                (np.arange(len(ordered_masses)), volume, ordered_charge, row)
            )
            sorted_rows = row[sort_order]
            sorted_charges = ordered_charge[sort_order]
            pair_keys = np.column_stack((sorted_rows, sorted_charges))
            _, first, members_per_subgroup = np.unique(
                pair_keys, axis=0, return_index=True, return_counts=True
            )
            # np.unique with axis=0 sorts rows lexicographically; sort_order is
            # already lexicographically ordered by (row, charge).
            subgroup_rows = sorted_rows[first]
            by_row = np.bincount(subgroup_rows, minlength=len(counts))
            if np.any(by_row > max_subgroups_per_row):
                raise ValueError(
                    f"row charge states ({int(by_row.max())}) exceed "
                    f"max_subgroups_per_row ({max_subgroups_per_row})"
                )
            return order[sort_order], members_per_subgroup, subgroup_rows
    dry_diameter = np.cbrt((6 / np.pi) * volume) * 1e9
    member_count = len(ordered_masses)
    row_count = len(counts)
    row_starts = np.r_[0, counts.cumsum()[:-1]]
    group = 2 * row
    if split:
        fraction_coordinates = np.sqrt(ordered_masses / weight[:, None])
        right, _ = _get_chemistry_split(
            segment, fraction_coordinates, weight, row, counts, row_starts
        )
        group += right
    sort_order = np.lexsort(np.stack((np.arange(member_count), volume, group)))
    population_labels, first, population_counts = np.unique(
        group[sort_order], return_index=True, return_counts=True
    )
    member_population = _get_row_indices(population_counts)
    position_in_population = np.arange(member_count) - first[member_population]
    subgroup_counts = np.minimum(4, population_counts)
    if split:
        costs = []
        for trial_count in (1, 2, 3):
            # Assign sorted members to equal-count trial bins within each
            # chemistry population.
            bin_indices = (
                member_population * trial_count
                + ((position_in_population + 1) * trial_count - 1)
                // population_counts[member_population]
            )
            bin_count = len(population_counts) * trial_count
            sorted_mass = weight[sort_order]
            diameter_offsets = (
                dry_diameter[sort_order]
                - dry_diameter[sort_order[first[member_population]]]
            )
            bin_masses = np.bincount(
                bin_indices, weights=sorted_mass, minlength=bin_count
            )
            mean_offsets = np.bincount(
                bin_indices,
                weights=sorted_mass * diameter_offsets,
                minlength=bin_count,
            ) / np.where(bin_masses > 0, bin_masses, 1)
            diameter_loss = (
                np.bincount(
                    bin_indices,
                    weights=sorted_mass
                    * (diameter_offsets - mean_offsets[bin_indices]) ** 2,
                    minlength=bin_count,
                )
                .reshape(-1, trial_count)
                .sum(1)
            )
            costs.append(
                np.where(
                    population_counts >= trial_count, diameter_loss, np.inf
                )
            )
        allocation_costs = np.full((row_count, 2, 3), np.inf)
        allocation_costs[population_labels // 2, population_labels % 2] = (
            np.stack(costs, axis=1)
        )
        first_population_costs, second_population_costs = (
            allocation_costs[:, 0],
            allocation_costs[:, 1],
        )
        paired = np.isfinite(second_population_costs[:, 0])
        choice = np.stack(
            (
                first_population_costs[:, 1] + second_population_costs[:, 1],
                first_population_costs[:, 0] + second_population_costs[:, 2],
                first_population_costs[:, 2] + second_population_costs[:, 0],
            )
        ).argmin(0)
        selected_counts = np.where(
            population_labels % 2,
            np.asarray([2, 3, 1])[choice[population_labels // 2]],
            np.asarray([2, 1, 3])[choice[population_labels // 2]],
        )
        subgroup_counts = np.where(
            paired[population_labels // 2], selected_counts, subgroup_counts
        )
    bucket = (
        member_population * 4
        + (
            (position_in_population + 1) * subgroup_counts[member_population]
            - 1
        )
        // population_counts[member_population]
    )
    _, first, members_per_subgroup = np.unique(
        bucket, return_index=True, return_counts=True
    )
    return order[sort_order], members_per_subgroup, row[sort_order][first]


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
    allocated_rows = np.array(minimum, dtype=int)
    if allocated_rows.sum() > total or sum(capacity) < total:
        raise ValueError(
            f"Infeasible minimum row count {allocated_rows.sum()} for {total}"
        )
    for _ in range(total - allocated_rows.sum()):
        allocated_rows[
            np.argmax(
                np.where(allocated_rows < capacity, weight / allocated_rows, -1)
            )
        ] += 1
    return allocated_rows


def _partition_members(
    data,
    species_density,
    blend,
    ratio,
    ranks,
    budget,
    *,
    include_charge=True,
):
    """Partition a resolved box into species-aware rows bounded in dry mass.

    Args:
        data: Resolved member arrays: dry masses (members, species) in kg,
            water masses (kg), and signed elementary charges.
        species_density: Dry material densities (kg/m³) in species-column order.
        blend: Dimensionless cloud allocation blend from zero to one.
        ratio: Maximum allowed ratio of largest to smallest dry member mass
            within a row.
        ranks: Per-species empirical mass ranks, shaped (members, species).
        budget: Number of available statistical rows.
        include_charge: Include exact member charge in row class labels.

    Returns:
        Concatenated source member indices, member count per fitted row and the
        class label of each source member.

    Raises:
        ValueError: The requested rows cannot accommodate the classes or hard
            mass windows.
    """
    group, priority, original_rows = _get_class_allocations(
        *data,
        species_density,
        blend,
        budget,
        include_charge=include_charge,
    )
    dry_masses = data[0].sum(1)
    # Each greedy contiguous window supplies a mandatory row and fits within
    # the ratio.
    # Treat physical and chemistry classes as hard boundaries.
    windows = []
    for class_index in range(len(original_rows)):
        class_members = np.flatnonzero(group == class_index)
        class_members = class_members[
            np.argsort(dry_masses[class_members], kind="stable")
        ]
        sorted_masses = dry_masses[class_members]
        window_start = 0
        blocks = []
        while window_start < len(class_members):
            window_end = np.searchsorted(
                sorted_masses, sorted_masses[window_start] * ratio, side="right"
            )
            blocks.append(class_members[window_start:window_end])
            window_start = window_end
        windows.append(blocks)
    minimum_rows = np.array([len(blocks) for blocks in windows])
    original_rows = np.array(original_rows)
    # Keep production class allocations whenever feasible. Move only the
    # mandatory shortfall.
    rows = np.maximum(minimum_rows, original_rows)
    weights = np.bincount(group, weights=priority)
    while rows.sum() > budget:
        donors = np.where(rows > minimum_rows)[0]
        if not len(donors):
            raise ValueError(
                f"Infeasible mass windows require {minimum_rows.sum()} rows"
            )
        rows[donors[np.argmin(weights[donors] / (rows[donors] - 1))]] -= 1
    result = []

    def _split_window(window_members, requested_rows):
        """Append priority-balanced leaves of a mass window to the row list.

        Args:
            window_members: Source indices in the current window or
                subpartition.
            requested_rows: Number of output rows to form from these members.
        """
        if requested_rows == 1:
            result.append(window_members)
            return
        axis = np.argmax(np.var(ranks[window_members], axis=0))
        window_members = window_members[
            np.argsort(ranks[window_members, axis], kind="stable")
        ]
        left_rows = requested_rows // 2
        cumulative_priority = priority[window_members].cumsum()
        cut = int(
            np.clip(
                np.searchsorted(
                    cumulative_priority,
                    cumulative_priority[-1] * left_rows / requested_rows,
                )
                + 1,
                left_rows,
                len(window_members) - (requested_rows - left_rows),
            )
        )
        _split_window(window_members[:cut], left_rows)
        _split_window(window_members[cut:], requested_rows - left_rows)

    for blocks, class_row_count in zip(windows, rows, strict=True):
        rows_per_window = _allocate_window_rows(
            np.array(
                [priority[window_members].sum() for window_members in blocks]
            ),
            np.ones(len(blocks)),
            np.array([len(window_members) for window_members in blocks]),
            class_row_count,
        )
        for window_members, row_count in zip(
            blocks, rows_per_window, strict=True
        ):
            _split_window(window_members, row_count)
    return (
        np.concatenate(result),
        np.array([len(members) for members in result]),
        group,
    )
