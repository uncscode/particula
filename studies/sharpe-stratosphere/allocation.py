"""Price alternative allocations of EC labels at fixed counts by flight."""

from dataclasses import replace

import numpy as np
import polars as pl
from constraints import population
from flight import assign
from scipy.optimize import brentq


def allocations(tables, side):
    """Return measured or hypothetical positives in each flight and bin."""
    frame = tables["whole_counts"].filter(
        (pl.col("side") == side) & (pl.col("j") >= -16)
    )
    d = 1000 * 10 ** ((np.arange(-16, -1) + 0.5) / 16)
    hosts = np.zeros((6, 15))
    active = np.zeros_like(hosts)
    for k, f in enumerate([15, 17, 18, 19, 21, 23]):
        t = frame.filter(flight=f)
        idx = t["j"].to_numpy() + 16
        hosts[k, idx] = t["count"].to_numpy()
        active[k, idx] = t["ec"].to_numpy()
    assert active.sum() == 135
    yield "bars", hosts, active
    for label, w in [
        ("cap", (d / 100) ** 3 - 1),
        ("disk", (d / 100) ** 2),
        ("volume", (d / 100) ** 3),
        ("number", np.ones_like(d)),
    ]:
        fitted = []
        for n, y in zip(hosts, active, strict=True):

            def mismatch(a, n=n, y=y, w=w):
                return -np.expm1(-a * w) @ n - y.sum()

            a = brentq(mismatch, 0, 100, xtol=1e-15)
            fitted.append(-np.expm1(-a * w) * n)
        fitted = np.array(fitted)
        assert np.allclose(fitted.sum(1), active.sum(1))
        pred = (
            tables["opportunities"]
            .filter(side=side, kind=label, flight=0)["expected"]
            .item()
        )
        assert abs(pred - fitted[:, 8:].sum()) < 1e-6
        yield label, hosts, fitted


def compare_allocations(study, tables):
    """Use identical optics, host population and flight composition within each test."""
    for side in ["minimum", "maximum"]:
        for label, n, y in allocations(tables, side):
            obs = replace(study.obs, by_size=y / 135)
            assert np.allclose(obs.by_size.sum(1), study.obs.by_size.sum(1))
            frame = pl.DataFrame(
                dict(d_nm=study.p.diameter, count=n.sum(0), ec=y.sum(0))
            )
            for frac in (None, 0.01):
                p = population(frame, tables["offset"], frac or 0.005)
                assert np.all(p.weights <= p.capacity + 1e-9)
                extra = assign(p, study.grid, obs)
                scaled = (
                    study.spectra[550]
                    * (study.p.equivalent / p.equivalent) ** 3
                )
                case = f"allocation_{side}_{label}" + ("_fixed" if frac else "")
                study.run(
                    case,
                    scaled,
                    ("images", "mass", "mass_d43", "five_d43"),
                    p=p,
                    extra=extra,
                    fixed=bool(frac),
                )
            print(side, label, flush=True)


def crossed(study, tables):
    """Match an observed allocation against the area prediction.

    Unlike the width tests, the two sides have distinct equality targets.
    Each flight keeps its EC count and both sides share the host spectrum.
    """
    from constraints import Constraints, matched, system
    from design import TESTS
    from flight import embed, profile
    from scipy.sparse import block_diag, hstack

    def evaluate(side):
        source = list(allocations(tables, side))
        (_, n, observed), (_, n2, predicted) = source[:2]
        assert np.array_equal(n, n2)
        p = replace(
            study.p, capacity=n.sum(0) / 135, weights=observed.sum(0) / 135
        )
        q = replace(p, weights=predicted.sum(0) / 135)
        grid = study.grid
        a = system(p, grid, tolerance=0.116)
        b = system(q, grid, tolerance=0.116)
        assert (a.eq - b.eq).nnz == 0 and (a.ub - b.ub).nnz == 0
        assert np.allclose(a.limit, b.limit)
        left = assign(p, grid, replace(study.obs, by_size=observed / 135))
        right = assign(q, grid, replace(study.obs, by_size=predicted / 135))
        size = len(grid[0])

        def couple(first, second):
            return hstack(
                [
                    block_diag([x.tocsr()[:, :size] for x in [first, second]]),
                    block_diag([x.tocsr()[:, size:] for x in [first, second]]),
                ]
            )

        extra = Constraints(
            couple(left.eq, right.eq),
            np.r_[left.target, right.target],
            couple(left.ub, right.ub),
            np.r_[left.limit, right.limit],
        )
        for key in ("images", "mass", "five_mass", "five_d43", "d43_only"):
            kind, options = TESTS[key]
            pair = matched(p, grid, a, kind, **options)
            nrows = len(a.target)
            pair.target[nrows : 2 * nrows] = b.target
            model = profile(embed(pair, extra), [0, nrows])
            cost = study.spectra[550][:, 0]
            objective = np.r_[
                -cost, cost, np.zeros(model.eq.shape[1] - 2 * size)
            ]
            report = dict(side=side, test=key)
            try:
                lo, hi = model.solve(objective), model.solve(-objective)
            except ValueError as exc:
                if str(exc) != "infeasible population":
                    raise
                yield dict(**report, feasible=False)
                continue
            for sol in (lo, hi):
                assert sol[-1] > 0
                for index, pop in enumerate([p, q]):
                    v = sol[index * size : (index + 1) * size] / sol[-1]
                    assert np.allclose(
                        np.bincount(grid[0], weights=v), pop.weights, atol=1e-7
                    )
            yield dict(
                **report,
                feasible=True,
                upper=-objective @ lo,
                lower=-objective @ hi,
            )

    return pl.DataFrame(
        [r for side in ["minimum", "maximum"] for r in evaluate(side)],
        infer_schema_length=None,
    )


def allocation_checks(study, tables):
    """Package the separate and cross-allocation comparisons."""
    from copy import copy

    trial = copy(study)
    trial.rows = []
    compare_allocations(trial, tables)
    return dict(
        allocation=pl.DataFrame(trial.rows, infer_schema_length=None),
        crossed=crossed(study, tables),
    )
