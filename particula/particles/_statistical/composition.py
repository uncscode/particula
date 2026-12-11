"""Variable-S row archive, conservative quartile shares, chemistry spread
and parcel balance.
"""

import numpy as np

from particula.particles._statistical import mass_triangle

SHARE_DENOMINATOR = 65535


def _pack_row_inventories(packet, species_masses):
    """Encode row inventories and apportion each species among its subgroups.

    Args:
        packet: Mutable subgroup packet containing the source ordering in
            _order.
        species_masses: Dry mass (kg) by member and species, with positive
            member totals.

    Returns:
        Subgroup-to-row indices and the original fit ordering. The packet is
        updated in place.

    Raises:
        ArithmeticError: Integer shares lose mass or alter species occupancy.
        ValueError: A positive independent mass fraction underflows float32.
    """
    row = packet["row"].astype(int)
    row_count = int(row[-1]) + 1
    species_count = len(packet["registry"])
    # Reconstruct the original unrounded stratum inventory using the fit
    # ordering.
    volume = species_masses @ (1 / packet["rho"])
    # The caller supplies the same physical class labels used by the initial
    # fit.
    order = packet.pop("_order")
    subgroup_starts = np.r_[0, packet["count"].cumsum()[:-1]]
    subgroup_dry_inventory = mass_triangle._get_group_totals(
        species_masses[order], subgroup_starts
    )
    subgroup_inventory = np.column_stack(
        (subgroup_dry_inventory, packet.pop("water"))
    )
    row_starts = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
    # Omitted empty strata are placed after the last occupied stratum per row.
    offset = np.arange(len(row)) - row_starts[row]
    max_subgroups = max(4, int(np.bincount(row, minlength=row_count).max()))
    slots = np.zeros((row_count, max_subgroups, species_count + 1))
    slots[row, offset] = subgroup_inventory
    row_inventory = slots.sum(1)
    row_total = row_inventory[:, :species_count].sum(1)
    row_fractions = row_inventory[:, :species_count] / row_total[:, None]
    dominant_species = row_fractions.argmax(1)
    inventory_shares = np.divide(
        slots,
        row_inventory[:, None, :],
        out=np.zeros_like(slots),
        where=row_inventory[:, None, :] > 0,
    )
    occupied = slots > 0
    scaled = inventory_shares * (
        SHARE_DENOMINATOR - occupied.sum(1)[:, None, :]
    )
    parts = np.floor(scaled).astype("i4") + occupied
    remaining = np.where(row_inventory > 0, SHARE_DENOMINATOR - parts.sum(1), 0)
    ranks = np.argsort(
        np.argsort(-(scaled - np.floor(scaled)), axis=1, kind="stable"), axis=1
    )
    parts += ranks < remaining[:, None, :]
    if not np.array_equal(
        parts.sum(1), np.where(row_inventory > 0, SHARE_DENOMINATOR, 0)
    ) or not np.array_equal(parts > 0, occupied):
        raise ArithmeticError(
            "could not conservatively apportion subgroup shares"
        )
    encoded = mass_triangle._get_independent_columns(
        row_fractions, dominant_species
    ).astype("f4")
    if np.any(
        (encoded == 0)
        & (
            mass_triangle._get_independent_columns(
                row_fractions, dominant_species
            )
            > 0
        )
    ):
        raise ValueError("a nonzero dry species fraction underflows float32")
    packet.update(
        total=row_total,
        free=encoded,
        dom=dominant_species.astype("u1"),
        water=row_inventory[:, -1],
        shares=parts[:, : max_subgroups - 1, :].astype("u2"),
        slope_dom=packet["dom"].copy(),
    )
    packet["version"] = np.uint8(3)
    packet["parcel_d"] = np.average(
        np.cbrt(6 / np.pi * volume), weights=species_masses.sum(1)
    )
    return row, order


def _get_subgroup_inventories(packet):
    """Recover subgroup inventories from row totals and integer mass shares.

    Args:
        packet: Fitted box packet with row and subgroup arrays.

    Returns:
        Packet view with subgroup dry totals (kg), free species fractions,
        slope reference indices and water masses (kg). Other fields are shared.
    """
    species_count = len(packet["rho"])
    row_inventory = np.column_stack(
        (
            packet["total"][:, None]
            * mass_triangle._get_closed_species_columns(
                packet["free"], packet["dom"], 1.0
            ),
            packet["water"],
        )
    )
    parts = packet["shares"].astype("i4")
    last = np.where(row_inventory > 0, SHARE_DENOMINATOR - parts.sum(1), 0)
    parts = np.concatenate((parts, last[:, None, :]), axis=1)
    row = packet["row"].astype(int)
    starts = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
    subgroup_inventory = (
        row_inventory[row]
        * parts[row, np.arange(len(row)) - starts[row]]
        / SHARE_DENOMINATOR
    )
    subgroup_dry_mass = subgroup_inventory[:, :species_count].sum(1)
    subgroup_fractions = (
        subgroup_inventory[:, :species_count] / subgroup_dry_mass[:, None]
    )
    # The dominant slope coordinate is independent of quantized row and stratum
    # fractions.
    dependent_species = packet["slope_dom"]
    return dict(
        packet,
        total=subgroup_dry_mass,
        free=mass_triangle._get_independent_columns(
            subgroup_fractions, dependent_species
        ),
        dom=dependent_species,
        water=subgroup_inventory[:, -1],
    )


def _get_mass_weighted_quantiles(fractions, member_dry_mass):
    """Interpolate fraction quantiles at mass-weighted cumulative midpoints.

    Args:
        fractions: Dimensionless values by member and species.
        member_dry_mass: Total dry mass (kg) per member.

    Returns:
        Array of 65 quantiles per species, with shape (65, species).
    """
    quantiles = np.empty((65, fractions.shape[1]))
    for species_index in range(fractions.shape[1]):
        sort_order = np.argsort(fractions[:, species_index], kind="stable")
        sorted_mass = member_dry_mass[sort_order]
        mass_probabilities = (
            np.cumsum(sorted_mass) - 0.5 * sorted_mass
        ) / sorted_mass.sum()
        quantiles[:, species_index] = np.interp(
            mass_triangle.QUANTILE_PROBABILITIES,
            mass_probabilities,
            fractions[sort_order, species_index],
        )
    return quantiles


def _calibrate_composition(
    species_masses, registry, packet, order, rank_delta=None
):
    """Encode composition ranks and fit the remaining covariance and quantile
    error.

    Args:
        species_masses: Dry mass (kg) by member and species, with positive
            member totals.
        registry: Stable integer material IDs in dry-species order.
        packet: Mutable subgroup fit containing nine chemistry residuals per
            row.
        order: Source member indices in fitted row and subgroup order.
        rank_delta: Optional previously calibrated fraction-quantile
            corrections (65, species).

    Returns:
        The same packet, updated with row inventories, quantized chemistry
        ranks, covariance and parcel fraction-quantile corrections.
    """
    packet["_order"] = order
    row, order = _pack_row_inventories(packet, species_masses)
    # A shared covariance for the S-1 independent mass-fraction residuals.
    # Estimate unexplained covariance after the nine joint local chemistry
    # ranks.
    subgroup_counts = packet["count"]
    member_subgroup = mass_triangle._get_subgroup_indices(subgroup_counts)
    member_row = row[member_subgroup]
    subgroup_starts = np.r_[0, subgroup_counts.cumsum()[:-1]]
    member_fractions = mass_triangle._get_dry_mass_fractions(
        species_masses[order]
    )
    mean_fractions = (
        mass_triangle._get_group_totals(member_fractions, subgroup_starts)
        / subgroup_counts[:, None]
    )
    fraction_deviations = member_fractions - mean_fractions[member_subgroup]
    axis = np.cos((np.argsort(np.argsort(registry)) + 1) * 2.39996323)
    rank_order = np.lexsort((fraction_deviations @ axis, member_row))
    row_counts = np.bincount(member_row)
    row_starts = np.r_[0, row_counts.cumsum()[:-1]]
    ranks = (
        np.arange(len(member_row)) - row_starts[member_row] + 0.5
    ) / row_counts[member_row]
    slot = np.minimum((ranks * 9).astype(int), 8)
    rank_residuals = np.empty_like(fraction_deviations)
    rank_residuals[rank_order] = (
        fraction_deviations[rank_order] - packet["residual"][member_row, slot]
    )
    spread = np.sqrt(
        mass_triangle._get_group_totals(rank_residuals[:, :-1] ** 2, row_starts)
        / row_counts[:, None]
    )
    standardized_residuals = np.divide(
        rank_residuals[:, :-1],
        spread[member_row],
        out=np.zeros_like(rank_residuals[:, :-1]),
        where=spread[member_row] > 0,
    )
    covariance = (
        standardized_residuals.T
        @ standardized_residuals
        / len(standardized_residuals)
    )
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    packet["cov_factor"] = (
        eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))
    ).astype("f4")
    packet["row_sd"] = spread.astype("f4")
    # Scale the nine jointly sampled residual vectors to signed byte codes.
    knots = packet.pop("residual")[:, :, :-1]
    scale = np.maximum(abs(knots).max(1), 1e-32) / 127
    packet["rank_scale"] = scale.astype("f4")
    packet["rank_codes"] = (
        np.rint(knots / scale[:, None, :]).clip(-127, 127).astype("i1")
    )
    if rank_delta is not None:
        packet["rank_delta"] = rank_delta.copy()
        return packet
    local = _get_decoded_composition(packet)
    drawn_species_masses, drawn_water_mass, drawn_charge = (
        _draw_conditional_composition(local, 7101)
    )
    drawn_species_masses, _, _ = mass_triangle._regroup_for_rank_calibration(
        drawn_species_masses, drawn_water_mass, drawn_charge, local
    )
    packet["rank_delta"] = (
        _get_mass_weighted_quantiles(
            mass_triangle._get_dry_mass_fractions(species_masses),
            species_masses.sum(1),
        )
        - _get_mass_weighted_quantiles(
            mass_triangle._get_dry_mass_fractions(drawn_species_masses),
            drawn_species_masses.sum(1),
        )
    ).astype("f4")
    return packet


def _get_decoded_composition(packet):
    """Recover subgroup masses and decode the nine joint composition ranks.

    Args:
        packet: Fitted box packet with row and subgroup arrays.

    Returns:
        Subgroup packet with a full zero-sum species residual vector at each
        row and rank.
    """
    decoded_packet = _get_subgroup_inventories(packet)
    residual = packet["rank_codes"] * packet["rank_scale"][:, None, :]
    decoded_packet["residual"] = np.concatenate(
        (residual, -residual.sum(2, keepdims=True)), axis=2
    )
    return decoded_packet


def _repair_member_masses(
    species_masses, inventory, member_subgroup, starts, count
):
    """Repair invalid members and restore affected subgroup inventories.

    Args:
        species_masses: Writable member-by-species dry mass array (kg),
            repaired in place.
        inventory: Target dry species masses (kg) by subgroup.
        member_subgroup: Subgroup index for each member.
        starts: Indices of the first members in consecutive nonempty groups.
        count: Member counts for consecutive nonempty subgroups.

    Returns:
        The updated member-by-species array in kg.
    """
    invalid_members = (species_masses.sum(1) <= 0) | (species_masses.min(1) < 0)
    if invalid_members.any():
        affected = np.unique(member_subgroup[invalid_members])
        species_masses[invalid_members] = (
            inventory[member_subgroup[invalid_members]]
            / count[member_subgroup[invalid_members], None]
        )
        summed = mass_triangle._get_group_totals(species_masses, starts)
        factors = np.ones_like(inventory)
        factors[affected] = np.divide(
            inventory[affected],
            summed[affected],
            out=np.zeros_like(summed[affected]),
            where=summed[affected] > 0,
        )
        species_masses *= factors[member_subgroup]
    return species_masses


def _draw_conditional_composition(decoded_packet, seed):
    """Draw conditional composition noise and restore dry species inventories.

    Args:
        decoded_packet: Decoded packet with subgroup inventories, covariance
            factor and row spread.
        seed: Nonnegative seed for this diagnostic draw, independent of physics
            counters.

    Returns:
        Dry species masses (members, species) in kg, water (kg) and signed
        elementary charges per member.
    """
    triangle_masses, water_mass, member_charge = (
        mass_triangle._draw_mass_triangles(decoded_packet, seed)
    )
    member_subgroup = mass_triangle._get_subgroup_indices(
        decoded_packet["count"]
    )
    row = decoded_packet["row"][member_subgroup]
    starts = np.r_[0, decoded_packet["count"].cumsum()[:-1]]
    inventory = mass_triangle._get_group_totals(triangle_masses, starts)
    triangle_masses = _repair_member_masses(
        triangle_masses,
        inventory,
        member_subgroup,
        starts,
        decoded_packet["count"],
    )
    rng = np.random.default_rng([seed, 9141])
    noise = (
        rng.standard_normal(
            (len(triangle_masses), triangle_masses.shape[1] - 1)
        )
        @ decoded_packet["cov_factor"].T
    ) * decoded_packet["row_sd"][row]
    noise = np.column_stack((noise, -noise.sum(1)))
    mass_fractions = mass_triangle._get_dry_mass_fractions(triangle_masses)
    # Contract a proposed residual at the simplex boundary, preserving
    # structural zeros.
    noise = np.where((mass_fractions > 0) | (noise >= 0), noise, 0)
    noise_limit = (
        np.divide(
            mass_fractions,
            -noise,
            out=np.ones_like(mass_fractions),
            where=noise < 0,
        )
        .min(1)
        .clip(0, 1)
    )
    perturbed_masses = triangle_masses.sum(1)[:, None] * np.maximum(
        mass_fractions + noise * noise_limit[:, None], 0
    )
    total = mass_triangle._get_group_totals(perturbed_masses, starts)
    perturbed_masses += np.where(
        ((total == 0) & (inventory > 0))[member_subgroup], triangle_masses, 0
    )
    perturbed_masses *= np.divide(
        inventory,
        mass_triangle._get_group_totals(perturbed_masses, starts),
        out=np.zeros_like(inventory),
        where=inventory > 0,
    )[member_subgroup]
    return (
        _repair_member_masses(
            perturbed_masses,
            inventory,
            member_subgroup,
            starts,
            decoded_packet["count"],
        ),
        water_mass,
        member_charge,
    )


def _draw_balanced_composition(packet, seed, observe=None):
    """Correct composition quantiles and balance the parcel mean dry diameter.

    Args:
        packet: Fitted box packet with row and subgroup arrays.
        seed: Nonnegative seed for this diagnostic draw, independent of physics
            counters.
        observe: Optional callback receiving stage name, dry masses and water
            after the raw draw and after quantile correction.

    Returns:
        Member dry species masses (kg), liquid water masses (kg) and signed
        elementary charges.
    """
    local = _get_decoded_composition(packet)
    drawn_masses, water_mass, member_charge = _draw_conditional_composition(
        local, seed
    )
    if observe is not None:
        observe("raw", drawn_masses, water_mass)
    member_subgroup = mass_triangle._get_subgroup_indices(packet["count"])
    starts = np.r_[0, packet["count"].cumsum()[:-1]]
    subgroup_inventory = mass_triangle._get_group_totals(drawn_masses, starts)
    member_dry_mass = drawn_masses.sum(1)
    mass_fractions = mass_triangle._get_dry_mass_fractions(drawn_masses)
    for species_index in range(mass_fractions.shape[1]):
        sort_order = np.argsort(mass_fractions[:, species_index], kind="stable")
        unique_fractions, first, fraction_counts = np.unique(
            mass_fractions[sort_order, species_index],
            return_index=True,
            return_counts=True,
        )
        fraction_weights = np.add.reduceat(member_dry_mass[sort_order], first)
        mass_probabilities = (
            fraction_weights.cumsum() - 0.5 * fraction_weights
        ) / fraction_weights.sum()
        fraction_adjustment = np.interp(
            mass_probabilities,
            mass_triangle.QUANTILE_PROBABILITIES,
            packet["rank_delta"][:, species_index],
        )
        fraction_adjustment[unique_fractions == 0] = 0.0
        mass_fractions[sort_order, species_index] = np.repeat(
            np.maximum(0, unique_fractions + fraction_adjustment),
            fraction_counts,
        )
    corrected_masses = member_dry_mass[:, None] * mass_fractions
    missing = (
        mass_triangle._get_group_totals(corrected_masses, starts) == 0
    ) & (subgroup_inventory > 0)
    corrected_masses += np.where(missing[member_subgroup], drawn_masses, 0.0)
    corrected_masses[corrected_masses.sum(1) == 0] = drawn_masses[
        corrected_masses.sum(1) == 0
    ]
    corrected_masses *= np.divide(
        subgroup_inventory,
        mass_triangle._get_group_totals(corrected_masses, starts),
        out=np.zeros_like(subgroup_inventory),
        where=subgroup_inventory > 0,
    )[member_subgroup]
    if observe is not None:
        observe("rank_corrected", corrected_masses, water_mass)
    # Parcel diameter balance interpolates between inventory-closed
    # perturbations.
    # The zero-width anchor is a lower-spread endpoint. Stretch around this mean
    # until hitting the first species positivity boundary within each stratum.
    mean_masses = subgroup_inventory / packet["count"][:, None]
    mass_deviations = corrected_masses - mean_masses[member_subgroup]
    stretch = np.minimum.reduceat(
        np.divide(
            mean_masses[member_subgroup],
            -mass_deviations,
            out=np.full_like(mass_deviations, 4.0),
            where=mass_deviations < 0,
        ).min(1),
        starts,
    )
    high = np.maximum(1.0, np.minimum(stretch, 4.0))
    # Retain calibrated chemistry wherever the base redraw already balances, or
    # move only along its feasible direction toward the target.
    target = float(packet["parcel_d"])

    def _get_diameter_residual(trial_masses):
        """Measure the signed error in parcel mean dry diameter.

        Args:
            trial_masses: Trial dry species masses (kg) by member.

        Returns:
            Dry-mass-weighted mean diameter minus the stored target, in metres.
        """
        return (
            np.average(
                np.cbrt(6 / np.pi * (trial_masses @ (1 / packet["rho"]))),
                weights=trial_masses.sum(1),
            )
            - target
        )

    diameter_error = _get_diameter_residual(corrected_masses)
    alternative_masses = (
        mean_masses[member_subgroup]
        if diameter_error > 0
        else np.maximum(
            0,
            mean_masses[member_subgroup]
            + mass_deviations * high[member_subgroup, None],
        )
    )
    alternative_error = _get_diameter_residual(alternative_masses)
    if diameter_error * alternative_error <= 0 and diameter_error != 0:
        lower_blend, upper_blend = 0.0, 1.0
        mass_adjustment = alternative_masses - corrected_masses
        for _ in range(7):
            trial_blend = (lower_blend + upper_blend) * 0.5
            if (
                _get_diameter_residual(
                    corrected_masses + trial_blend * mass_adjustment
                )
                * diameter_error
                > 0
            ):
                lower_blend = trial_blend
            else:
                upper_blend = trial_blend
        lower_error, upper_error = (
            _get_diameter_residual(
                corrected_masses + lower_blend * mass_adjustment
            ),
            _get_diameter_residual(
                corrected_masses + upper_blend * mass_adjustment
            ),
        )
        upper_probability = (
            np.clip(lower_error / (lower_error - upper_error), 0, 1)
            if lower_error != upper_error
            else 0.0
        )
        blend = (
            upper_blend
            if np.random.default_rng([seed, 79213]).random() < upper_probability
            else lower_blend
        )
        corrected_masses += blend * mass_adjustment
    elif abs(alternative_error) < abs(diameter_error):
        corrected_masses = alternative_masses
    corrected_masses = _repair_member_masses(
        corrected_masses,
        subgroup_inventory,
        member_subgroup,
        starts,
        packet["count"],
    )
    return corrected_masses, water_mass, member_charge
