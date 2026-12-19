"""Pair BC mass across the independent ADDA library of soot aggregates.

These calculations ask which records would be worth keeping together.
A coupling variable refers to two library rows in one flight and host band.
No aggregate positions or phase shifts come from the DCOTSS images.
"""

import numpy as np
import polars as pl
from constraints import projection
from design import BANDS
from eccentric import cross_sections
from evidence import DATA, read_table
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, hstack, vstack

FLIGHTS = (15, 17, 18, 19, 21, 23)


class Library:
    """Cross sections for the published states and matched compact controls."""

    def __init__(self, study, source=DATA / "digitizations.zip"):
        t = read_table(source, "adda")
        mass, ratio, mac, df, phase = (
            t.select("mass", "Rbc", "MAC", "Df", "PSP").to_numpy().T
        )
        mass = mass * 1.0e15
        c = np.cbrt(6.0e6 * mass / (1.8 * np.pi))
        d = c * np.cbrt(1 + 1.5 * ratio)
        use = (
            (c >= 40)
            & (c <= 300)
            & (d >= 100)
            & (d < 866)
            & (c / d <= 0.875)
            & (ratio > 0)
        )
        self.row = 2 + np.flatnonzero(use)
        self.c, self.d, self.mass, self.r, self.y, self.df, self.shift = [
            v[use] for v in (c, d, mass, ratio, mac, df, phase)
        ]
        self.shape = (self.df == 3).astype(float)
        self.band = np.digitize(self.d, BANDS)
        group = np.digitize(study.p.diameter, BANDS)
        self.frequency = np.array(
            [
                np.bincount(group, values, minlength=5)
                for values in study.obs.by_size
            ]
        )
        self.means, self.rounding = study.obs.mean, study.obs.rounding
        self.separation = np.maximum(relative(self.c), relative(self.d))
        # Centered and displaced controls for exactly the same mass states.
        absorption = []
        for a, b, m in zip(self.c, self.d, self.mass, strict=True):
            u = np.linspace(0, 1 - a / b - 0.025, 21)
            optical = cross_sections(
                b, 532, a / b, u, 1.55, 1.95 + 0.79j, 38, 18
            )
            absorption.append(0.001 * optical[:, 2] / m)
        self.control = np.array(absorption)
        self.dual = []
        self.witness = []
        self.rows = []
        self.positions_out = []
        self.projected = study.p.projected.cumsum()[:-1]

    def solve(
        self,
        tol=0.02,
        test="none",
        case="range",
        mode="flight",
        select=None,
        mask=None,
        budget=None,
        record=False,
        null=None,
        share=None,
        ordered=False,
        fixed=None,
    ):
        """Maximize a difference over the joint distribution of BC mass."""
        r, c, m = self.r, self.c, self.mass
        freq = self.frequency
        valid = (self.band[:, None] == self.band[None, :]) & (
            self.separation <= tol
        )
        if mask is not None:
            valid &= mask[:, None] & mask[None, :]
        if select is not None:
            valid &= select[:, None] == select[None, :]
        f, a, b = np.where(valid[None, :, :] & (freq[:, self.band, None] > 0))
        group = selector(self.band[a], 5)
        flight = selector(f, 6)
        strata = selector(f * 5 + self.band[a], 30)
        n = len(f)
        eq = [
            csr_matrix(np.ones(n)),
            group.multiply(r[a] - r[b]),
            group.multiply(1 / m[a] - 1 / m[b]),
            csr_matrix((c[a] - c[b]) / 100),
        ]
        ub = []
        for x in (a, b):
            if mode != "free":
                eq.append(
                    strata.multiply(1 / m[x])
                    - csr_matrix(freq.reshape(-1, 1) / m[x])
                )
            if mode == "flight":
                for sign in (1, -1):
                    delta = (
                        sign * (1 / (1 + r[x]) - self.means[f])
                        - self.rounding[f]
                    )
                    ub.append(flight.multiply(delta / m[x]))
        change = self.shape[a] - self.shape[b]
        if test == "pooled":
            eq.append(csr_matrix(change))
        if test == "per_band":
            eq.append(group.multiply(change))
        if test == "by_core":
            eq.append(
                selector(
                    np.digitize(
                        (c[a] + c[b]) / 2, [125, 150, 175, 200, 225, 250]
                    ),
                    7,
                ).multiply(change)
            )
        if test == "by_ratio":
            eq.append(
                selector(
                    np.digitize((r[a] + r[b]) / 2, [3, 5, 8, 11, 13, 20, 40]), 8
                ).multiply(change)
            )
        if test == "phase":
            eq.append(csr_matrix(self.shift[a] - self.shift[b]))
        if budget is not None:
            ub.append(csr_matrix(abs(change) - budget))
        if share is not None:
            for x in (a, b):
                eq.append(csr_matrix(self.shape[x] - share))
                if ordered:
                    # Positive association across the gaps between the
                    # coating levels in the source archive.
                    tail = np.greater.outer(
                        r[x], [3.0, 5.0, 8.0, 11.0, 13.0, 20.0, 40.0]
                    )
                    ub.append(csr_matrix(tail.T * (share - self.shape[x])))
        if fixed is not None:
            eq.append(csr_matrix(1 / m[a] - 1 / fixed["mean_bc_fg"]))
            eq.append(csr_matrix((c[a] - fixed["d43_nm"]) / 100))
        lhs = vstack(eq, format="csr")
        rhs = np.zeros(lhs.shape[0])
        rhs[0] = 1
        limit = vstack(ub, format="csr") if ub else None
        zeros = np.zeros(limit.shape[0]) if ub else None

        def solve(y, method="highs"):
            result = linprog(
                -y, A_eq=lhs, b_eq=rhs, A_ub=limit, b_ub=zeros, method=method
            )
            if not result.success:
                if result.status == 2:
                    return None
                raise ArithmeticError(result.message)
            assert np.max(abs(lhs @ result.x - rhs)) < 3e-7
            assert np.min(result.x) > -3e-7
            assert not ub or np.max(limit @ result.x) < 3e-7
            assert abs(result.eqlin.marginals[0] - result.fun) < 1.0e-6
            return result

        objective = self.y[a] - self.y[b]
        sol = solve(objective)
        info = dict(
            case=case,
            tol=tol,
            test=test,
            n_pairs=n,
            feasible=sol is not None,
            max_mismatch=budget,
            shuffle=null,
            fixed_share=share,
        )
        if sol is None:
            self.rows.append(info)
            return
        x = sol.x
        ctr = self.control[:, 0]
        info.update(
            width=-sol.fun,
            mac_a=x @ self.y[a],
            mac_b=x @ self.y[b],
            centered_same=x @ (ctr[a] - ctr[b]),
            unlike=x @ abs(change),
            share_a=x @ self.shape[a],
            share_b=x @ self.shape[b],
            d43_nm=x @ c[a],
            mean_bc_fg=1 / (x @ (1 / m[a])),
        )
        if null is None and budget is None and share is None:
            info["center_width"] = -solve(ctr[a] - ctr[b]).fun
            info["offset_width"] = -solve(
                self.control[a].max(axis=1) - self.control[b].min(axis=1)
            ).fun
        self.rows.append(info)
        if record:
            self.positions(a, b, lhs, rhs, limit, zeros, test)
            ipm = solve(objective, "highs-ipm")
            assert abs(ipm.fun - sol.fun) < 1.0e-6
            multipliers = -np.r_[ipm.eqlin.marginals, ipm.ineqlin.marginals]
            self.dual.extend(
                dict(test=test, index=k, value=v)
                for k, v in enumerate(multipliers)
            )
            for k in np.flatnonzero(x > 1e-12):
                self.witness.append(
                    dict(
                        test=test,
                        flight=FLIGHTS[f[k]],
                        row_a=self.row[a[k]],
                        row_b=self.row[b[k]],
                        bc_share=x[k],
                        gap_share=x[k] * objective[k],
                        center_share=x[k] * (ctr[a[k]] - ctr[b[k]]),
                    )
                )

    def positions(self, a, b, lhs, rhs, limit, zeros, test):
        """Additional control only for compact spheres on the same support.

        Allocate every library row's BC mass to the 21 offsets for each
        member of the pair. Apply number-weighted projected CDF constraints.
        """
        n = len(a)
        m, k = self.control.shape
        allocate = selector(np.repeat(np.arange(m), k), m)
        none = csr_matrix((m, m * k))
        balance = [
            hstack([lhs, csr_matrix((len(rhs), 2 * m * k))]),
            hstack([-selector(a, m), allocate, none]),
            hstack([-selector(b, m), none, allocate]),
        ]
        targets = np.r_[rhs, np.zeros(2 * m)]
        cap = hstack([limit, csr_matrix((len(zeros), 2 * m * k))])
        u = (1 - self.c / self.d - 0.025)[:, None] * np.linspace(0, 1, k)
        proj = projection(u.ravel(), np.arange(1, 10) / 10)
        measure = proj / np.repeat(self.mass, k)
        loss = np.r_[np.zeros(n), -self.control.ravel(), self.control.ravel()]
        match = csr_matrix((9, n))
        cdf = hstack([match, csr_matrix(measure), csr_matrix(-measure)])
        moment = selector(np.repeat(self.band, k), 5).multiply(
            (2 / 3) * u.ravel() ** 2
        )
        radial = hstack([csr_matrix((5, n)), moment, -moment])
        for name, tol, extra in [
            ("image", 0.116, None),
            ("image_tight", 0.04, None),
            ("exact", 0.0, None),
            ("same_hist", 0.116, cdf),
            ("mass_moment", 0.116, radial),
        ]:
            diff = measure - self.projected[:, None] / np.repeat(self.mass, k)
            single = vstack(
                [
                    csr_matrix((v * diff - tol / np.repeat(self.mass, k)))
                    for v in (1.0, -1.0)
                ]
            )
            bounds = vstack(
                [
                    cap,
                    hstack([csr_matrix((36, n)), block_diag([single, single])]),
                ]
            )
            eq = vstack(balance if extra is None else [*balance, extra])
            result = linprog(
                loss,
                bounds,
                np.zeros(bounds.shape[0]),
                eq,
                np.r_[targets, np.zeros(eq.shape[0] - len(targets))],
            )
            if not result.success and result.status != 2:
                raise ArithmeticError(result.message)
            self.positions_out.append(
                dict(
                    test=test,
                    location=name,
                    tolerance=tol,
                    feasible=result.success,
                    width=-result.fun if result.success else None,
                )
            )

    def stress(self):
        """Sort by coating and hold the fraction of collapsed BC mass fixed."""
        for share in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
            for ordered in (False, True):
                for key in ("pooled", "linked"):
                    self.solve(
                        test=key,
                        case="sorted" if ordered else "fixed",
                        select=self.shape if key == "linked" else None,
                        share=share,
                        ordered=ordered,
                    )
        winner = next(
            r
            for r in self.rows
            if r["test"] == "pooled"
            and r["case"] == "range"
            and r["tol"] == 0.02
        )
        for key in ("pooled", "linked"):
            self.solve(
                test=key,
                case="same_means",
                select=self.shape if key == "linked" else None,
                share=winner["share_a"],
                fixed=winner,
            )

    def thinning(self):
        """Match the number of eligible pair variables in a label control.

        Preserve the number of generator families at each label. Within
        independent batches choose the closest match by eligibility, without
        looking at absorption. Equal phase shifts keep the same label.
        """
        rng = np.random.default_rng(328)
        _, j, ix = np.unique(self.shift, return_index=True, return_inverse=True)
        assert np.array_equal(self.df[j][ix], self.df)
        valid = (self.band[:, None] == self.band[None, :]) & (
            self.separation <= 0.02
        )
        u, v = np.where(valid)
        adjacency = np.zeros((len(j), len(j)), int)
        np.add.at(
            adjacency,
            (ix[u], ix[v]),
            (self.frequency[:, self.band[u]] > 0).sum(axis=0),
        )
        a, b = np.where(adjacency > 0)

        def counts(x):
            return (x[..., a] == x[..., b]) @ adjacency[a, b]

        for name, labels in [
            ("two", self.shape),
            ("threshold", self.df >= 2.2),
            ("three", np.digitize(self.df, [1.97, 3.0])),
            ("exact", self.df),
        ]:
            self.solve(test=name, case="classes", select=labels, null=-1)
            target = self.rows[-1]["n_pairs"]
            tags = labels[j]
            assert target == counts(tags)
            # The exact individual dimensions approach a row identifier.
            if name in ("threshold", "exact"):
                continue
            for it in range(99):
                batch = rng.permuted(np.tile(tags, (512, 1)), axis=1)
                k = np.argmin(abs(counts(batch) - target))
                self.solve(
                    test=name, case="classes", select=batch[k][ix], null=it
                )

    def evaluate(self):
        """Compare global labels, linked labels, censoring and random partitions."""
        same = self.shape
        for tol in (0.005, 0.01, 0.02, 0.05, 0.1):
            for key in ("none", "pooled", "linked"):
                self.solve(
                    tol,
                    key,
                    select=same if key == "linked" else None,
                    record=tol == 0.02,
                )
            print(f"matched diameter {tol:g}", flush=True)
        for key in ("by_core", "by_ratio", "per_band", "phase"):
            self.solve(test=key)
        self.solve(test="phase_class", select=self.shift > 1)
        for case, mask in [
            ("ratio15", self.r < 15),
            ("below700", self.d < 700),
            ("open", same == 0),
            ("aged", (self.r < 10) | (self.df >= 2)),
            ("forced", (self.r < 10) | (same == 1)),
        ]:
            for key in ("none", "pooled", "linked"):
                self.solve(
                    test=key,
                    case=case,
                    mask=mask,
                    select=same if key == "linked" else None,
                )
        for mode in ("hist", "free"):
            for key in ("none", "pooled", "linked"):
                self.solve(
                    test=key,
                    case=mode,
                    mode=mode,
                    select=same if key == "linked" else None,
                )
        for budget in (0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 1.0):
            self.solve(test="relaxed", budget=budget)
        rng = np.random.default_rng(127)
        clusters, ix = np.unique(self.shift, return_inverse=True)
        label = np.array([same[self.shift == k][0] for k in clusters])
        assert np.array_equal(label[ix], same)
        for j in range(99):
            self.solve(
                test="shuffle", select=rng.permutation(label)[ix], null=j
            )
        self.stress()
        self.thinning()
        return dict(
            positions=pl.DataFrame(self.positions_out),
            linkage=pl.DataFrame(self.rows, infer_schema_length=None),
            coupling=pl.DataFrame(self.witness),
            dual=pl.DataFrame(self.dual),
        )


def selector(labels, n):
    return csr_matrix(
        (np.ones(len(labels)), (labels, np.arange(len(labels)))),
        shape=(n, len(labels)),
    )


def relative(v):
    return 2 * abs(v[:, None] - v[None, :]) / (v[:, None] + v[None, :])
