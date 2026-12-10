"""Move and refit compact rows using integrated CDF residuals."""

import numpy as np

from particula.particles._statistical.integrals import (
    _get_curve_family_errors,
    _get_fitted_row_cdfs,
    _get_resolved_row_cdfs,
)
from particula.particles._statistical.partition import LEVELS


def _get_dry_coordinates(data, rho):
    """Compute the dry coordinates used to score candidate partitions.

    Args:
        data: Resolved member arrays: dry masses (members, species) in kg,
            water masses (kg), and signed elementary charges.
        rho: Dry material densities (kg/m³) in species-column order.

    Returns:
        Member dry masses (kg), dimensionless species fractions and
        volume-equivalent dry diameters (m).
    """
    m = data[0]
    mass = m.sum(1)
    return mass, m / mass[:, None], np.cbrt((6 / np.pi) * (m @ (1 / rho)))


def _get_weighted_quantiles(x, weight, levels):
    """Select empirical quantiles by cumulative weight in stable sorted order.

    Args:
        x: One-dimensional member values.
        weight: Nonnegative weights with positive finite sum.
        levels: Cumulative probabilities in [0, 1].

    Returns:
        Observed values at the requested probabilities, in the units of x.
    """
    ix = np.argsort(x, kind="stable")
    cum = weight[ix].cumsum()
    return x[ix[np.minimum(np.searchsorted(cum, levels * cum[-1]), len(x) - 1)]]


class _DirectFitObjective:
    """Score direct group moves against the original resolved distribution."""

    def __init__(self, data, p, ranks, classes, ratio):
        """Build comparison grids and normalization from one resolved box.

        Args:
            data: Resolved member arrays: dry masses (members, species) in kg,
                water masses (kg), and signed elementary charges.
            p: Fitted box packet with row and subgroup arrays.
            ranks: Per-species empirical mass ranks, shaped (members, species).
            classes: Partition label per source member, retained as a hard
                merge boundary.
            ratio: Maximum allowed ratio of largest to smallest dry member mass
                within a row.
        """
        self.data = data
        mass, self.f, self.d = _get_dry_coordinates(data, p["rho"])
        self.rho = p["rho"]
        self.grid = (
            np.unique(
                np.r_[
                    *[
                        _get_weighted_quantiles(
                            self.d, w, np.arange(1, 40) / 40
                        )
                        for w in (mass, np.ones(len(mass)))
                    ],
                    self.d.max() * 1.01,
                ]
            ),
            np.array(
                [
                    _get_weighted_quantiles(col, mass, np.arange(1, 20) / 20)
                    for col in self.f.T
                ]
            ),
        )
        d, cuts = self.grid
        cuts = np.sort(
            np.column_stack((cuts, np.tile(LEVELS, (len(cuts), 1)))), axis=1
        )
        self.grid = (d, cuts)
        self.norm = np.r_[
            np.full(len(d), len(mass)),
            np.full(len(d), mass.sum()),
            np.repeat(data[0].sum(0), len(d)),
            np.full(cuts.size, mass.sum()),
        ]
        self.norm[self.norm == 0] = 1
        wet = np.cbrt(self.d**3 + 6 / np.pi * data[1] / 1000)
        mask = data[0] > 0
        self.label = np.unique(
            np.column_stack(
                (
                    data[2],
                    data[0].argmax(1),
                    np.digitize(wet, [2e-6, 1e-4]) * (data[1] > 0),
                    mask,
                )
            ),
            axis=0,
            return_inverse=True,
        )[1]
        self.mass = mass
        self.ranks = ranks
        self.classes = classes
        self.ratio = ratio

    def _get_curve_residuals(self, p, groups):
        """Compare the analytic packet and resolved population on the same
        cutoffs.

        Args:
            p: Fitted box packet with row and subgroup arrays.
            groups: Ordered sequence of arrays of source member indices, one
                per fitted row.

        Returns:
            Four family losses (pp), signed row-by-cutoff residuals (pp), and
            the resolved and fitted extensive matrices (counts or kg).
        """
        obs = _get_resolved_row_cdfs(
            self.data,
            np.concatenate(groups),
            [len(g) for g in groups],
            self.grid,
            self.rho,
        )
        pred = _get_fitted_row_cdfs(p, self.grid)
        err = (pred - obs) * (100 / self.norm)
        metrics = _get_curve_family_errors(err.sum(0), self.grid)
        return metrics, err, obs, pred

    def _get_threshold_weights(self):
        """Allocate comparison weight across diameter and species thresholds.

        Returns:
            One weight per concatenated cutoff. Fraction-spectrum thresholds
            receive twice the weight of each other curve family.
        """
        nd = len(self.grid[0])
        nsp, nf = self.grid[1].shape
        return np.r_[
            np.ones(2 * nd) / nd,
            np.ones(nsp * nd) / (nsp * nd),
            2 * np.ones(nsp * nf) / (nsp * nf),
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

    def _propose_group_moves(self, groups, err, obs, budget, rank_offset=0):
        """Pair a low-cost adjacent merge with a split that targets signed
        error.

        Args:
            groups: Ordered sequence of arrays of source member indices, one
                per fitted row.
            err: Signed fitted-minus-resolved error (pp) by row and cutoff.
            obs: Resolved cumulative counts and kg by row and cutoff.
            budget: Maximum number of paired moves in this proposal.
            rank_offset: Number of eligible donors and recipients to rotate
                past after stalls.

        Returns:
            Updated groups and number of disjoint split/merge moves. The total
            row count stays fixed.
        """
        # Identify which local errors reinforce each signed parcel-wide
        # discrepancy.
        nd = len(self.grid[0])
        nsp = len(self.grid[1])
        nf = self.grid[1].shape[1]
        weights = self._get_threshold_weights()
        aligned = err * np.sign(err.sum(0)) * weights
        benefit = aligned.sum(1)
        candidates = []
        for i, (a, b) in enumerate(zip(groups[:-1], groups[1:], strict=True)):
            ix = np.r_[a, b]
            if (
                np.ptp(self.label[ix])
                or self.mass[ix].max() > self.ratio * self.mass[ix].min()
                or np.ptp(self.classes[ix])
            ):
                continue
            # Marginal merge cost proxy: conserved inventory times the distance
            # between the two normalized curves. Suppress noisy divisions for
            # absent species.
            mass_a = obs[i, nd * 2 - 1]
            mass_b = obs[i + 1, nd * 2 - 1]
            scales = np.repeat(
                [len(a) / len(b), mass_a / mass_b], [nd, len(weights) - nd]
            )
            cost = (
                (abs(obs[i] - obs[i + 1] * scales) / self.norm * weights).sum()
                * 100
                / (1 + mass_a / mass_b)
            )
            candidates.append(
                (max(benefit[i], 0) + max(benefit[i + 1], 0) + cost, i)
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
                i for i in order if len(groups[i]) >= 8 and benefit[i] > 0
            ]
            order = eligible[rank_offset:] + eligible[:rank_offset]
            candidates = candidates[rank_offset:] + candidates[:rank_offset]
        for j in order:
            ix = groups[j]
            if len(ix) < 8 or j in busy or benefit[j] <= 0:
                continue
            dnr = None
            for _, i in candidates:
                if (
                    i not in busy
                    and i + 1 not in busy
                    and i != j
                    and i + 1 != j
                ):
                    dnr = i
                    break
            if dnr is None:
                break
            axis = aligned[j, (2 + nsp) * nd :].reshape(nsp, nf).sum(1).argmax()
            use_chem = (
                aligned[j, (2 + nsp) * nd :].sum()
                > max(0, aligned[j, : (2 + nsp) * nd].sum())
                and np.ptp(self.f[ix, axis]) > 0
            )
            key = (
                self.f[ix, axis]
                if use_chem
                else self.ranks[ix, np.argmax(np.var(self.ranks[ix], axis=0))]
            )
            perm = ix[np.argsort(key, kind="stable")]
            splits[j] = np.array_split(perm, 2)
            merges[dnr] = np.r_[groups[dnr], groups[dnr + 1]]
            busy.update((j, dnr, dnr + 1))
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
    new = []
    for i, ix in enumerate(groups):
        if i in merges:
            new.append(merges[i])
        elif i in splits:
            new.extend(splits[i])
        elif i - 1 not in merges:
            new.append(ix)
    return new
