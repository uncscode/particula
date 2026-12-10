"""Move and refit compact rows using integrated CDF residuals."""

import numpy as np

from particula.particles._statistical.integrals import (
    direct,
    objective,
    reference,
)
from particula.particles._statistical.partition import LEVELS


def coordinates(data, rho):
    m = data[0]
    mass = m.sum(1)
    return mass, m / mass[:, None], np.cbrt((6 / np.pi) * (m @ (1 / rho)))


def quantiles(x, weight, levels):
    ix = np.argsort(x, kind="stable")
    cum = weight[ix].cumsum()
    return x[ix[np.minimum(np.searchsorted(cum, levels * cum[-1]), len(x) - 1)]]


class DirectFitObjective:
    """Score direct group moves against the original resolved distribution."""

    def __init__(self, data, p, ranks, classes, ratio):
        self.data = data
        mass, self.f, self.d = coordinates(data, p["rho"])
        self.rho = p["rho"]
        self.grid = (
            np.unique(
                np.r_[
                    *[
                        quantiles(self.d, w, np.arange(1, 40) / 40)
                        for w in (mass, np.ones(len(mass)))
                    ],
                    self.d.max() * 1.01,
                ]
            ),
            np.array(
                [
                    quantiles(col, mass, np.arange(1, 20) / 20)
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

    def curves(self, p, groups):
        obs = reference(
            self.data,
            np.concatenate(groups),
            [len(g) for g in groups],
            self.grid,
            self.rho,
        )
        pred = direct(p, self.grid)
        err = (pred - obs) * (100 / self.norm)
        metrics = objective(err.sum(0), self.grid)
        return metrics, err, obs, pred

    def threshold_weights(self, err):
        nd = len(self.grid[0])
        nsp, nf = self.grid[1].shape
        return np.r_[
            np.ones(2 * nd) / nd,
            np.ones(nsp * nd) / (nsp * nd),
            2 * np.ones(nsp * nf) / (nsp * nf),
        ]

    def selection_score(self, metrics, err):
        return (metrics.sum() + metrics[-1]) / 5

    def propose(self, groups, err, obs, budget, rank_offset=0):
        # Identify which local errors reinforce each signed parcel-wide
        # discrepancy.
        nd = len(self.grid[0])
        nsp = len(self.grid[1])
        nf = self.grid[1].shape[1]
        weights = self.threshold_weights(err)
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
    """Apply disjoint donors and recipients with the original row order."""
    new = []
    for i, ix in enumerate(groups):
        if i in merges:
            new.append(merges[i])
        elif i in splits:
            new.extend(splits[i])
        elif i - 1 not in merges:
            new.append(ix)
    return new
