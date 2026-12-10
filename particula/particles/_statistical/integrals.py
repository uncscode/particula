"""Analytic integrals of a compact mixture of chemistry ranks and mass
triangles.
"""

import numpy as np

from particula.particles._statistical import composition, mass_triangle


def _get_truncated_triangle_moments(mass_cutoff, mode, low, span):
    """Integrate a unit-mean mass triangle through a cutoff.

    Args:
        mass_cutoff: Upper threshold in units of mean member mass.
        mode: Triangle peak as a fraction of its support width, in [0, 1].
        low: Lower support bound in units of the mean member mass.
        span: Support width in units of mean member mass; zero denotes a point.

    Returns:
        Cumulative probability and truncated first moment E[X 1(X ≤
        mass_cutoff)], both dimensionless, broadcast over subgroups and
        thresholds.
    """
    point = span == 0
    support_fraction = np.clip(
        (mass_cutoff - low) / np.where(point, 1.0, span), 0.0, 1.0
    )
    left = support_fraction < mode
    lower = support_fraction * support_fraction / np.maximum(mode, 1e-100)
    upper = (1 - support_fraction) ** 2 / np.maximum(1 - mode, 1e-100)
    probability = np.where(left, lower, 1 - upper)
    # The truncated triangle on each outer tail has centroid 2/3 into that tail.
    moment = np.where(
        left,
        lower * (low + span * (2 * support_fraction / 3)),
        1 - upper * (low + span * (1 - 2 * (1 - support_fraction) / 3)),
    )
    return np.where(point, mass_cutoff >= 1.0, probability), np.where(
        point, mass_cutoff >= 1.0, moment
    )


def _get_linear_threshold_moments(coefficient, bound, mode, low, span):
    """Integrate a linear threshold over a unit-mean mass triangle.

    Args:
        coefficient: Broadcastable coefficient multiplying dimensionless
            relative mass X.
        bound: Right-hand bound, in the same units as the coefficient.
        mode: Triangle peak as a fraction of its support width, in [0, 1].
        low: Lower support bound in units of the mean member mass.
        span: Support width in units of mean member mass; zero denotes a point.

    Returns:
        Probability and first moment on the region coefficient × X ≤ bound,
        including point masses and either sign of the slope.
    """
    mass_cutoff = bound / np.where(coefficient != 0, coefficient, 1.0)
    probability, first_moment = _get_truncated_triangle_moments(
        mass_cutoff, mode, low, span
    )
    return tuple(
        np.where(
            span == 0,
            coefficient <= bound,
            np.where(
                coefficient == 0,
                bound >= 0,
                np.where(coefficient > 0, integral, 1 - integral),
            ),
        )
        for integral in (probability, first_moment)
    )


def _get_triangle_basis(packet):
    """Decode a positive mass triangle and its conditional chemistry ranks.

    Args:
        packet: Fitted box packet with row and subgroup arrays.

    Returns:
        Decoded packet, relative mode, lower bound, width, rank centers and
        slopes. Centers and slopes have axes (subgroup, rank, species).
    """
    decoded_packet = composition._get_decoded_composition(packet)
    subgroup_fractions = mass_triangle._get_closed_species_columns(
        decoded_packet["free"], decoded_packet["dom"], 1.0
    )
    slope = mass_triangle._get_closed_species_columns(
        decoded_packet["slopes"], decoded_packet["dom"], 0.0
    )
    mode = decoded_packet["mode"].astype(float)[:, None]
    span = decoded_packet["cv"].astype(float)[:, None] / np.sqrt(
        (1 - mode + mode**2) / 18
    )
    span = np.minimum(span, 0.98 * 3 / (1 + mode))
    low = 1 - span * (1 + mode) / 3
    high = low + span
    # Nine equally likely local ranks. Center the clipped offsets so their
    # expectation is the slot inventory and their individual fractions sum to
    # one.
    raw = np.maximum(
        subgroup_fractions[:, None, :]
        + decoded_packet["residual"][decoded_packet["row"]],
        0,
    )
    raw = np.where(subgroup_fractions[:, None, :] > 0, raw, 0)
    raw /= np.maximum(raw.sum(axis=2, keepdims=True), 1e-200)
    delta = raw - raw.mean(axis=1, keepdims=True)
    floor = delta.min(axis=1)
    scale = np.min(
        np.divide(
            subgroup_fractions,
            -floor,
            out=np.ones_like(subgroup_fractions),
            where=floor < 0,
        ),
        axis=1,
    ).clip(0, 1)
    centers = subgroup_fractions[:, None, :] + delta * scale[:, None, None]
    minimum_fraction_change = np.minimum(
        slope * (1 - 1 / low), slope * (1 - 1 / high)
    )
    scale = (
        np.divide(
            centers,
            -minimum_fraction_change[:, None, :],
            out=np.ones_like(centers),
            where=minimum_fraction_change[:, None, :] < 0,
        )
        .min(axis=2)
        .clip(0, 1)
    )
    slopes = slope[:, None, :] * scale[:, :, None]
    return decoded_packet, mode, low, span, centers, slopes


def _get_fitted_row_cdfs(packet, grid, *, species_weighted=False):
    """Integrate count, dry mass and chemistry over the fitted rows.

    Args:
        packet: Fitted box packet with row and subgroup arrays.
        grid: Dry diameter thresholds (m) and a matrix of fraction thresholds,
            one row per species.
        species_weighted: Use species mass for fraction cutoffs. The default
            weights each fraction cutoff by total dry mass for fit calibration.

    Returns:
        Matrix (rows, cutoffs) concatenating counts, dry kg, species kg by
        diameter, then kg by species fraction. Multiply by source weights to
        obtain physical inventories.
    """
    curves = _get_subgroup_cdfs(packet, grid, species_weighted=species_weighted)
    starts = np.r_[0, np.flatnonzero(np.diff(packet["row"])) + 1]
    return np.add.reduceat(curves, starts, axis=0)


def _get_subgroup_cdfs(packet, grid, *, species_weighted):
    """Integrate each occupied subgroup before applying its parcel weight.

    Args:
        packet: Source fit containing the subgroup and chemistry rank data.
        grid: Dry diameter (m) and per-species mass-fraction cutoffs.
        species_weighted: Weight fraction curves by species kg when true.

    Returns:
        Per-subgroup counts and kg in the column order of the row integrals.
    """
    decoded_packet, mode, low, span, centers, slopes = _get_triangle_basis(
        packet
    )
    subgroup_counts = decoded_packet["count"][:, None]
    mass = decoded_packet["total"][:, None]
    mean_dry_mass = mass / subgroup_counts
    diameter, fraction_cutoffs = grid
    specific_volume_cutoff = (np.pi / 6) * diameter**3 / mean_dry_mass
    diameter_count = len(diameter)
    fraction_count = fraction_cutoffs.shape[1]
    species_count = fraction_cutoffs.shape[0]
    subgroup_count = len(subgroup_counts)
    curves = np.zeros(
        (
            subgroup_count,
            2 * diameter_count
            + species_count * diameter_count
            + species_count * fraction_count,
        )
    )
    species_by_size = curves[
        :, 2 * diameter_count : (2 + species_count) * diameter_count
    ].reshape(subgroup_count, species_count, diameter_count)
    species_by_fraction = curves[
        :, (2 + species_count) * diameter_count :
    ].reshape(subgroup_count, species_count, fraction_count)
    for center, slope in zip(
        centers.transpose(1, 0, 2), slopes.transpose(1, 0, 2), strict=True
    ):
        # Species mass / slot mean mass = (center+slope)*X - slope.
        species_mass_coefficient = center + slope
        volume_coefficient = (
            species_mass_coefficient @ (1 / decoded_packet["rho"])
        )[:, None]
        volume_offset = (slope @ (1 / decoded_packet["rho"]))[:, None]
        probability, mass_moment = _get_linear_threshold_moments(
            volume_coefficient,
            specific_volume_cutoff + volume_offset,
            mode,
            low,
            span,
        )
        curves[:, :diameter_count] += subgroup_counts * probability / 9
        curves[:, diameter_count : 2 * diameter_count] += mass * mass_moment / 9
        for species_index, cuts in enumerate(fraction_cutoffs):
            species_by_size[:, species_index, :] += (
                mass
                * (
                    species_mass_coefficient[:, species_index, None]
                    * mass_moment
                    - slope[:, species_index, None] * probability
                )
                / 9
            )
            fraction_probability, fraction_moment = (
                _get_linear_threshold_moments(
                    species_mass_coefficient[:, species_index, None] - cuts,
                    slope[:, species_index, None],
                    mode,
                    low,
                    span,
                )
            )
            if species_weighted:
                fraction_moment = (
                    species_mass_coefficient[:, species_index, None]
                    * fraction_moment
                    - slope[:, species_index, None] * fraction_probability
                )
            species_by_fraction[:, species_index, :] += (
                mass * fraction_moment / 9
            )
    return curves


def _get_resolved_row_cdfs(data, order, counts, grid, species_density):
    """Accumulate the resolved counterpart of the four fitted curve families.

    Args:
        data: Resolved member arrays: dry masses (members, species) in kg,
            water masses (kg), and signed elementary charges.
        order: Source member indices in fitted row and subgroup order.
        counts: Member counts for consecutive nonempty rows.
        grid: Dry diameter thresholds (m) and a matrix of fraction thresholds,
            one row per species.
        species_density: Dry material densities (kg/m³) in species-column order.

    Returns:
        Row-by-cutoff matrix of counts, dry and species masses by diameter, and
        dry mass (kg) by species fraction, in fitted-curve order.
    """
    species_masses = data[0][order]
    mass = species_masses.sum(1)
    mass_fractions = species_masses / mass[:, None]
    dry_diameter = np.cbrt(6 / np.pi * (species_masses @ (1 / species_density)))
    member_row = np.repeat(np.arange(len(counts)), counts)

    def _get_cumulative_row_sums(values, weights, cuts):
        """Accumulate all members at or below each cutoff within each row.

        Args:
            values: Per-member diameter (m) or dry mass fraction.
            weights: Optional per-member mass (kg); None counts members.
            cuts: Ordered thresholds in the same units as the member values.

        Returns:
            Row-by-cutoff cumulative counts or sums in the units of the
            weights.
        """
        bin_indices = np.searchsorted(cuts, values, side="left")
        bin_count = len(cuts) + 1
        return (
            np.bincount(
                member_row * bin_count + bin_indices,
                weights=weights,
                minlength=len(counts) * bin_count,
            )
            .reshape(len(counts), bin_count)
            .cumsum(1)[:, :-1]
        )

    diameter_cutoffs, fraction_cutoffs = grid
    return np.column_stack(
        [
            _get_cumulative_row_sums(dry_diameter, None, diameter_cutoffs),
            _get_cumulative_row_sums(dry_diameter, mass, diameter_cutoffs),
            *[
                _get_cumulative_row_sums(
                    dry_diameter, species_mass, diameter_cutoffs
                )
                for species_mass in species_masses.T
            ],
            *[
                _get_cumulative_row_sums(
                    mass_fractions[:, species_index], mass, cuts
                )
                for species_index, cuts in enumerate(fraction_cutoffs)
            ],
        ]
    )


def _get_curve_family_errors(error, grid):
    """Average absolute CDF errors within each of the four curve families.

    Args:
        error: Signed percentage-point residuals along the final cutoff axis.
        grid: Dry diameter thresholds (m) and a matrix of fraction thresholds,
            one row per species.

    Returns:
        Mean absolute errors for number, dry mass, species by diameter and dry
        mass by species fraction, in percentage points.
    """
    diameter_count = len(grid[0])
    species_count = len(grid[1])
    return np.stack(
        [
            np.abs(family_errors).mean(axis=-1)
            for family_errors in np.split(
                error,
                [
                    diameter_count,
                    2 * diameter_count,
                    (2 + species_count) * diameter_count,
                ],
                axis=-1,
            )
        ],
        axis=-1,
    )
