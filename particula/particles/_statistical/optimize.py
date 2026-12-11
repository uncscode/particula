"""Move and refit compact rows using integrated CDF residuals."""

import numpy as np

from particula.particles._statistical.integrals import (
    _get_curve_family_errors,
    _get_fitted_row_cdfs,
    _get_resolved_row_cdfs,
)
from particula.particles._statistical.partition import LEVELS


def _get_dry_coordinates(data, species_density):
    """Compute the dry coordinates used to score candidate partitions.

    Args:
        data: Resolved member arrays: dry masses (members, species) in kg,
            water masses (kg), and signed elementary charges.
        species_density: Dry material densities (kg/m³) in species-column order.

    Returns:
        Member dry masses (kg), dimensionless species fractions and
        volume-equivalent dry diameters (m).
    """
    species_masses = data[0]
    mass = species_masses.sum(1)
    return (
        mass,
        species_masses / mass[:, None],
        np.cbrt((6 / np.pi) * (species_masses @ (1 / species_density))),
    )


def _get_weighted_quantiles(values, weight, levels):
    """Select empirical quantiles by cumulative weight in stable sorted order.

    Args:
        values: One-dimensional member values.
        weight: Nonnegative weights with positive finite sum.
        levels: Cumulative probabilities in [0, 1].

    Returns:
        Observed values at the requested probabilities, in the input units.
    """
    sort_order = np.argsort(values, kind="stable")
    cumulative_weight = weight[sort_order].cumsum()
    return values[
        sort_order[
            np.minimum(
                np.searchsorted(
                    cumulative_weight, levels * cumulative_weight[-1]
                ),
                len(values) - 1,
            )
        ]
    ]


class _DirectFitObjective:
    """Score direct group moves against the original resolved distribution."""

    def __init__(
        self, data, packet, ranks, classes, ratio, *, include_charge=True
    ):
        """Build comparison grids and normalization from one resolved box.

        Args:
            data: Resolved member arrays: dry masses (members, species) in kg,
                water masses (kg), and signed elementary charges.
            packet: Fitted box packet with row and subgroup arrays.
            ranks: Per-species empirical mass ranks, shaped (members, species).
            classes: Partition label per source member, retained as a hard
                merge boundary.
            ratio: Maximum allowed ratio of largest to smallest dry member mass
                within a row.
            include_charge: Include exact member charge in row merge labels.
        """
        self.data = data
        mass, self.mass_fractions, self.dry_diameters = _get_dry_coordinates(
            data, packet["rho"]
        )
        self.species_density = packet["rho"]
        self.grid = (
            np.unique(
                np.r_[
                    *[
                        _get_weighted_quantiles(
                            self.dry_diameters,
                            quantile_weights,
                            np.arange(1, 40) / 40,
                        )
                        for quantile_weights in (mass, np.ones(len(mass)))
                    ],
                    self.dry_diameters.max() * 1.01,
                ]
            ),
            np.array(
                [
                    _get_weighted_quantiles(
                        species_fractions, mass, np.arange(1, 20) / 20
                    )
                    for species_fractions in self.mass_fractions.T
                ]
            ),
        )
        diameter_cutoffs, cuts = self.grid
        cuts = np.sort(
            np.column_stack((cuts, np.tile(LEVELS, (len(cuts), 1)))), axis=1
        )
        self.grid = (diameter_cutoffs, cuts)
        self.curve_normalization = np.r_[
            np.full(len(diameter_cutoffs), len(mass)),
            np.full(len(diameter_cutoffs), mass.sum()),
            np.repeat(data[0].sum(0), len(diameter_cutoffs)),
            np.full(cuts.size, mass.sum()),
        ]
        self.curve_normalization[self.curve_normalization == 0] = 1
        wet_diameter = np.cbrt(
            self.dry_diameters**3 + 6 / np.pi * data[1] / 1000
        )
        mask = data[0] > 0
        label_columns = (
            (
                data[2],
                data[0].argmax(1),
                np.digitize(wet_diameter, [2e-6, 1e-4]) * (data[1] > 0),
                mask,
            )
            if include_charge
            else (
                data[0].argmax(1),
                np.digitize(wet_diameter, [2e-6, 1e-4]) * (data[1] > 0),
                mask,
            )
        )
        self.label = np.unique(
            np.column_stack(label_columns),
            axis=0,
            return_inverse=True,
        )[1]
        self.mass = mass
        self.ranks = ranks
        self.classes = classes
        self.ratio = ratio

    def _get_curve_residuals(self, packet, groups):
        """Compare the analytic packet and resolved population on the same
        cutoffs.

        Args:
            packet: Fitted box packet with row and subgroup arrays.
            groups: Ordered sequence of arrays of source member indices, one
                per fitted row.

        Returns:
            Four family losses (pp), signed row-by-cutoff residuals (pp), and
            the resolved and fitted extensive matrices (counts or kg).
        """
        resolved_curves = _get_resolved_row_cdfs(
            self.data,
            np.concatenate(groups),
            [len(group) for group in groups],
            self.grid,
            self.species_density,
        )
        fitted_curves = _get_fitted_row_cdfs(packet, self.grid)
        curve_errors = (fitted_curves - resolved_curves) * (
            100 / self.curve_normalization
        )
        metrics = _get_curve_family_errors(curve_errors.sum(0), self.grid)
        return metrics, curve_errors, resolved_curves, fitted_curves

    def _get_threshold_weights(self):
        """Allocate comparison weight across diameter and species thresholds.

        Returns:
            One weight per concatenated cutoff. Fraction-spectrum thresholds
            receive twice the weight of each other curve family.
        """
        diameter_count = len(self.grid[0])
        species_count, fraction_count = self.grid[1].shape
        return np.r_[
            np.ones(2 * diameter_count) / diameter_count,
            np.ones(species_count * diameter_count)
            / (species_count * diameter_count),
            2
            * np.ones(species_count * fraction_count)
            / (species_count * fraction_count),
        ]

    def _get_selection_score(self, metrics):
        """Combine the four CDF losses with double weight on chemistry
        fractions.

        Args:
            metrics: Four family mean absolute errors in percentage points.

        Returns:
            Scalar weighted mean loss in percentage points.
        """
        return (metrics.sum() + metrics[-1]) / 5

    def _propose_group_moves(
        self, groups, curve_errors, resolved_curves, budget, rank_offset=0
    ):
        """Pair a low-cost adjacent merge with a split that targets signed
        error.

        Args:
            groups: Ordered sequence of arrays of source member indices, one
                per fitted row.
            curve_errors: Signed fitted-minus-resolved error (pp) by row and
                cutoff.
            resolved_curves: Resolved cumulative counts and kg by row and
                cutoff.
            budget: Maximum number of paired moves in this proposal.
            rank_offset: Number of eligible donors and recipients to rotate
                past after stalls.

        Returns:
            Updated groups and number of disjoint split/merge moves. The total
            row count stays fixed.
        """
        # Identify which local errors reinforce each signed parcel-wide
        # discrepancy.
        diameter_count = len(self.grid[0])
        species_count = len(self.grid[1])
        fraction_count = self.grid[1].shape[1]
        weights = self._get_threshold_weights()
        aligned = curve_errors * np.sign(curve_errors.sum(0)) * weights
        benefit = aligned.sum(1)
        candidates = []
        for donor_row, (left_members, right_members) in enumerate(
            zip(groups[:-1], groups[1:], strict=True)
        ):
            combined_members = np.r_[left_members, right_members]
            if (
                np.ptp(self.label[combined_members])
                or self.mass[combined_members].max()
                > self.ratio * self.mass[combined_members].min()
                or np.ptp(self.classes[combined_members])
            ):
                continue
            # Marginal merge cost proxy: conserved inventory times the distance
            # between the two normalized curves. Suppress noisy divisions for
            # absent species.
            mass_a = resolved_curves[donor_row, diameter_count * 2 - 1]
            mass_b = resolved_curves[donor_row + 1, diameter_count * 2 - 1]
            scales = np.repeat(
                [len(left_members) / len(right_members), mass_a / mass_b],
                [diameter_count, len(weights) - diameter_count],
            )
            cost = (
                (
                    abs(
                        resolved_curves[donor_row]
                        - resolved_curves[donor_row + 1] * scales
                    )
                    / self.curve_normalization
                    * weights
                ).sum()
                * 100
                / (1 + mass_a / mass_b)
            )
            candidates.append(
                (
                    max(benefit[donor_row], 0)
                    + max(benefit[donor_row + 1], 0)
                    + cost,
                    donor_row,
                )
            )
        busy = set()
        merges = {}
        splits = {}
        moves = 0
        order = np.argsort(-benefit, kind="stable")
        candidates.sort()
        if rank_offset:
            # Preserve the priority order but try the next eligible donors and
            # recipients.
            eligible = [
                donor_row
                for donor_row in order
                if len(groups[donor_row]) >= 8 and benefit[donor_row] > 0
            ]
            order = eligible[rank_offset:] + eligible[:rank_offset]
            candidates = candidates[rank_offset:] + candidates[:rank_offset]
        for recipient_row in order:
            member_indices = groups[recipient_row]
            if (
                len(member_indices) < 8
                or recipient_row in busy
                or benefit[recipient_row] <= 0
            ):
                continue
            selected_donor = None
            for _, donor_row in candidates:
                if (
                    donor_row not in busy
                    and donor_row + 1 not in busy
                    and donor_row != recipient_row
                    and donor_row + 1 != recipient_row
                ):
                    selected_donor = donor_row
                    break
            if selected_donor is None:
                break
            axis = (
                aligned[recipient_row, (2 + species_count) * diameter_count :]
                .reshape(species_count, fraction_count)
                .sum(1)
                .argmax()
            )
            split_by_fraction = (
                aligned[
                    recipient_row, (2 + species_count) * diameter_count :
                ].sum()
                > max(
                    0,
                    aligned[
                        recipient_row, : (2 + species_count) * diameter_count
                    ].sum(),
                )
                and np.ptp(self.mass_fractions[member_indices, axis]) > 0
            )
            key = (
                self.mass_fractions[member_indices, axis]
                if split_by_fraction
                else self.ranks[
                    member_indices,
                    np.argmax(np.var(self.ranks[member_indices], axis=0)),
                ]
            )
            ordered_members = member_indices[np.argsort(key, kind="stable")]
            splits[recipient_row] = np.array_split(ordered_members, 2)
            merges[selected_donor] = np.r_[
                groups[selected_donor], groups[selected_donor + 1]
            ]
            busy.update((recipient_row, selected_donor, selected_donor + 1))
            moves += 1
            if moves == budget:
                break
        return _apply_moves(groups, merges, splits), moves


def _apply_moves(groups, merges, splits):
    """Apply disjoint donor merges and recipient splits in row order.

    Args:
        groups: Ordered sequence of arrays of source member indices, one per
            fitted row.
        merges: Map from the first donor row to the combined members of two
            rows.
        splits: Map from a recipient row to its two replacement member groups.

    Returns:
        New ordered list of source member groups.
    """
    updated_groups = []
    for row_index, members in enumerate(groups):
        if row_index in merges:
            updated_groups.append(merges[row_index])
        elif row_index in splits:
            updated_groups.extend(splits[row_index])
        elif row_index - 1 not in merges:
            updated_groups.append(members)
    return updated_groups
