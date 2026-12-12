"""Fit species-aware mass windows and calibrate independent diagnostic draws."""

import numpy as np
from scipy.stats import rankdata

from particula.particles._statistical import composition, mass_triangle
from particula.particles._statistical.optimize import _DirectFitObjective
from particula.particles._statistical.partition import (
    LEVELS,
    _get_chemistry_subgroups,
    _partition_members,
)
from particula.particles._statistical.redraw import (
    _draw_statistical_members,
    _get_row_mixing_entropy,
)
from particula.particles._statistical.subgroups import _fit_subgroup_triangles

WINDOWS = (1.05**3, 1.10**3, 1.20**3)
FINE_LEVELS = np.r_[0, np.geomspace(1e-10, 1, 121)]


def _get_dry_mass_fraction_cdfs(mass, levels):
    """Compute dry-mass-weighted CDFs of each dry species fraction.

    Args:
        mass: Dry mass (kg) by member and species, with positive member totals.
        levels: Ordered dimensionless thresholds from zero to one.

    Returns:
        Array (species, thresholds) of percentages of total dry mass carried by
        members at or below each fraction threshold.
    """
    total = mass.sum(1)
    curves = []
    for species in mass.T:
        bins = np.searchsorted(levels, species / total)
        weights = np.bincount(bins, weights=total, minlength=len(levels) + 1)
        curves.append(100 * weights.cumsum()[:-1] / weights.sum())
    return np.asarray(curves)


def _fit_member_groups(
    data,
    density,
    registry,
    groups,
    split,
    rank_delta=None,
    *,
    max_subgroups_per_row=4,
):
    """Fit subgroup mass triangles and calibrate composition within each row.

    Args:
        data: Resolved member arrays: dry masses (members, species) in kg,
            water masses (kg), and signed elementary charges.
        density: Dry material densities (kg/m³) in species-column order.
        registry: Stable integer material IDs in dry-species order.
        groups: Ordered sequence of arrays of source member indices, one per
            fitted row.
        split: Whether to consider dividing a row into two chemistry
            populations.
        rank_delta: Optional previously calibrated fraction-quantile
            corrections (65, species).
        max_subgroups_per_row: Upper bound on subgroups per row (at least 4).

    Returns:
        Calibrated row packet with subgroup membership, composition ranks,
        mixing entropies and dry-diameter targets.
    """
    mass, water, charge = data
    counts = np.asarray([len(group) for group in groups])
    order, subgroup_counts, subgroup_rows = _get_chemistry_subgroups(
        mass_triangle._get_group_totals,
        mass,
        density,
        np.concatenate(groups),
        counts,
        split,
        charge=charge,
        max_subgroups_per_row=max_subgroups_per_row,
    )
    packet = _fit_subgroup_triangles(
        mass,
        water,
        charge,
        density,
        registry,
        order,
        counts,
        subgroup_counts,
        subgroup_rows,
    )
    composition._calibrate_composition(
        mass, registry, packet, order, rank_delta
    )
    packet["row_entropy"] = _get_row_mixing_entropy(
        mass[order], np.r_[0, counts.cumsum()[:-1]]
    ).astype("f4")
    return packet


def _adjust_member_groups(
    data,
    density,
    registry,
    groups,
    split,
    packet,
    ranks,
    labels,
    ratio,
    attempts,
    *,
    include_charge=True,
    max_subgroups_per_row=4,
):
    """Refit accepted split/merge proposals while guarding the diameter CDFs.

    Args:
        data: Resolved member arrays: dry masses (members, species) in kg,
            water masses (kg), and signed elementary charges.
        density: Dry material densities (kg/m³) in species-column order.
        registry: Stable integer material IDs in dry-species order.
        groups: Ordered sequence of arrays of source member indices, one per
            fitted row.
        split: Whether to consider dividing a row into two chemistry
            populations.
        packet: Fitted box packet with row and subgroup arrays.
        ranks: Per-species empirical mass ranks, shaped (members, species).
        labels: Source member class labels that merges must preserve.
        ratio: Maximum allowed ratio of largest to smallest dry member mass
            within a row.
        attempts: Maximum number of direct split/merge attempts per feasible
            candidate.
        include_charge: Whether rows are charge-pure boundaries.
        max_subgroups_per_row: Upper bound on subgroups per row.

    Returns:
        The accepted packet after the attempt budget, or the input packet when
        no proposal improves the score.
    """
    score = _DirectFitObjective(
        data, packet, ranks, labels, ratio, include_charge=include_charge
    )
    metrics, error, observed, _ = score._get_curve_residuals(packet, groups)
    diameter_count = len(score.grid[0])
    sections = [
        slice(0, diameter_count),
        slice(diameter_count, 2 * diameter_count),
        slice(2 * diameter_count, (2 + len(density)) * diameter_count),
    ]

    def _get_diameter_curve_gaps(curves):
        """Measure the worst parcel discrepancy in each diameter curve family.

        Args:
            curves: Signed fitted-minus-resolved residuals by row and cutoff
                (pp).

        Returns:
            Three maximum absolute errors (pp) for number, dry mass and species
            by diameter.
        """
        return np.array(
            [np.max(abs(curves.sum(0)[section])) for section in sections]
        )

    diameter_error_limits = _get_diameter_curve_gaps(error) + 0.5
    stalls = 0
    for _ in range(attempts):
        options = []
        for budget in (4, 16):
            proposed, moves = score._propose_group_moves(
                groups, error, observed, budget, rank_offset=stalls
            )
            if moves:
                try:
                    trial = _fit_member_groups(
                        data,
                        density,
                        registry,
                        proposed,
                        split,
                        packet["rank_delta"],
                        max_subgroups_per_row=max_subgroups_per_row,
                    )
                except ValueError as exc:
                    if "exceed max_subgroups_per_row" in str(exc):
                        continue
                    raise
                trial_metrics, trial_errors, trial_observations, _ = (
                    score._get_curve_residuals(trial, proposed)
                )
                loss = score._get_selection_score(trial_metrics)
                if loss < score._get_selection_score(metrics) - 1e-8 and np.all(
                    _get_diameter_curve_gaps(trial_errors)
                    <= diameter_error_limits
                ):
                    options.append(
                        (
                            loss,
                            proposed,
                            trial,
                            trial_metrics,
                            trial_errors,
                            trial_observations,
                        )
                    )
        if options:
            _, groups, packet, metrics, error, observed = min(
                options, key=lambda candidate: candidate[0]
            )
            stalls = 0
        else:
            stalls += 1
    return packet


def _get_calibration_loss(packet, truth, gain, seeds, select_window):
    """Score seeded reconstructions against resolved fraction spectra.

    Args:
        packet: Fitted box packet with row and subgroup arrays.
        truth: Resolved dry-mass-weighted fraction CDFs (%) on the fine grid.
        gain: Diameter correction strength from zero to one.
        seeds: Independent integer seeds for the diagnostic draws.
        select_window: True to use the window score, False to score the
            diameter gain.

    Returns:
        Mean loss over seeds in percentage points. Window selection uses mean
        absolute error; diameter calibration sums RMS and peak absolute errors.
    """
    errors = []
    for seed in seeds:
        delta = (
            _get_dry_mass_fraction_cdfs(
                _draw_statistical_members(packet, seed, gain)[0], FINE_LEVELS
            )
            - truth
        )
        errors.append(
            abs(delta).mean()
            if select_window
            else np.sqrt(np.mean(delta[:, 1:] ** 2)) + abs(delta).max()
        )
    return np.mean(errors)


def _fit_statistical_box(
    data,
    density,
    registry,
    budget,
    windows,
    attempts,
    *,
    max_subgroups_per_row=None,
):
    """Select the mass window and diameter correction for one resolved box.

    Args:
        data: Resolved member arrays: dry masses (members, species) in kg,
            water masses (kg), and signed elementary charges.
        density: Dry material densities (kg/m³) in species-column order.
        registry: Stable integer material IDs in dry-species order.
        budget: Number of available statistical rows.
        windows: Candidate hard upper ratios of largest to smallest grouping
            mass.
        attempts: Maximum number of direct split/merge attempts per feasible
            candidate.
        max_subgroups_per_row: Optional explicit upper bound on subgroups per
            row (in ``4..256``). Defaults to 4 for neutral/bipolar fits that
            separate charge by row, or expands automatically to keep
            multi-charge ladders within the row budget.

    Returns:
        Fitted packet, selected maximum mass ratio and diameter correction
        gain. Independent redraws score candidate windows, with narrower
        windows winning ties.

    Raises:
        ValueError: No candidate mass window fits the available rows.
    """
    mass, water, charge = data
    wet_diameter = np.cbrt(6 / np.pi * (mass @ (1 / density) + water / 1000))
    fraction = min(np.mean((wet_diameter >= 2e-6) & (water > 0)) / 0.08, 1.0)
    blend = fraction**2 * (3 - 2 * fraction)
    ranks = rankdata(mass, method="average", axis=0) / len(mass)
    coarse_reference = _get_dry_mass_fraction_cdfs(mass, LEVELS)
    fine_reference = _get_dry_mass_fraction_cdfs(mass, FINE_LEVELS)

    n_charges = int(np.unique(charge).size)
    # Multi-charge ladders (>3 distinct charge states) or explicit >4 subgroup
    # budgets separate charge states into pure subgroups inside each size row
    # so core row capacity (e.g. 512) is not multiplied by the charge ladder.
    prefer_subgroup_charge = n_charges > 3 or (
        max_subgroups_per_row is not None and max_subgroups_per_row > 4
    )
    effective_max_subgroups = (
        int(max_subgroups_per_row)
        if max_subgroups_per_row is not None
        else max(4, min(256, n_charges))
    )
    charge_modes = (
        (False, True)
        if prefer_subgroup_charge
        else ((True, False) if n_charges > 1 else (True,))
    )
    candidates = []
    for include_charge in charge_modes:
        mode_max_subgroups = 4 if include_charge else effective_max_subgroups
        for ratio in windows:
            try:
                order, counts, labels = _partition_members(
                    data,
                    density,
                    blend,
                    ratio,
                    ranks,
                    budget,
                    include_charge=include_charge,
                )
            except ValueError as error:
                if "Infeasible mass windows" in str(
                    error
                ) or "insufficient row budget" in str(error):
                    continue
                raise
            groups = np.split(order, counts.cumsum()[:-1])
            variants = []
            try:
                for split in (False, True):
                    candidate = _fit_member_groups(
                        data,
                        density,
                        registry,
                        groups,
                        split,
                        max_subgroups_per_row=mode_max_subgroups,
                    )
                    errors = [
                        np.abs(
                            _get_dry_mass_fraction_cdfs(
                                _draw_statistical_members(candidate, draw_seed)[
                                    0
                                ],
                                LEVELS,
                            )
                            - coarse_reference
                        ).mean()
                        for draw_seed in (27811, 58687)
                    ]
                    variants.append((np.mean(errors), split, candidate))
            except ValueError as error:
                if "exceed max_subgroups_per_row" in str(error):
                    continue
                raise
            _, split, packet = min(variants, key=lambda candidate: candidate[0])
            packet = _adjust_member_groups(
                data,
                density,
                registry,
                groups,
                split,
                packet,
                ranks,
                labels,
                ratio,
                attempts,
                include_charge=include_charge,
                max_subgroups_per_row=mode_max_subgroups,
            )

            gain = (
                min(
                    (
                        _get_calibration_loss(
                            packet,
                            fine_reference,
                            trial_gain,
                            (29473, 37241),
                            False,
                        ),
                        -trial_gain,
                    )
                    for trial_gain in (0, 0.25, 0.5, 0.75, 1)
                )[1]
                * -1
            )
            candidates.append(
                (
                    _get_calibration_loss(
                        packet,
                        fine_reference,
                        gain,
                        (801011, 801017, 801019, 801029),
                        True,
                    ),
                    ratio,
                    packet,
                    gain,
                )
            )
        if candidates:
            break
    if not candidates:
        raise ValueError("No feasible mass window for the requested row budget")
    _, ratio, packet, gain = min(
        candidates, key=lambda candidate: candidate[:2]
    )
    return packet, ratio, gain
