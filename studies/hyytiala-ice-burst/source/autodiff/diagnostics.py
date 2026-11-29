# %% Mechanism discrimination and stability of the AD inversion.
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from fit import (
    HERE,
    altitude,
    design,
    events,
    masked,
    predict_numpy,
    quantiles,
    write_rows,
)
from scipy.optimize import linprog, lsq_linear
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr


def pars(result, family, split="blocked", setting="central"):
    rows = list(csv.DictReader((result / "parameters.csv").open()))
    row = next(
        r
        for r in rows
        if (r["model"], r["split"], r["setting"]) == (family, split, setting)
    )
    return np.array(json.loads(row["parameters"]))


def bases(tau):
    return np.stack(
        [np.interp(tau, np.arange(16) * 10, np.eye(16)[i]) for i in range(16)], 1
    )


def challenges(out):
    settings = [
        ("central", 1.0, 64, 1.0, 1.0),
        ("refined", 0.5, 128, 1.0, 1.0),
        ("half_depth", 1.0, 64, 0.5, 1.0),
        ("slow", 1.0, 64, 1.0, 1.4),
    ]
    ev = events()
    t, k, v, f, d = ev
    small = np.load(HERE.parent / "small-input.npz")
    tiny = np.nansum(small["number"] * np.maximum(small["v"], 0), axis=1)
    size_rows = []
    budget = []
    boot = []
    heights = []
    rank = []
    metrics = []
    probe = np.load(HERE.parent / "spectra" / "slow-echo-fields.npz")
    for name, dt, nq, depth, stretch in settings:
        tau, supply, op, obs, hold = design("blocked", dt, nq, depth, stretch)
        starts, train, test = masked(hold)
        unit = op[1].sum((0, 2))
        total_observed = obs.sum(0)
        for fam in ["flex_source", "flex_arrival", "flex_routing", "constant"]:
            p = pars(out, fam, setting=name)
            Y = predict_numpy(fam, p, tau, op)
            block = Y[:, :205].reshape(3, -1, 5).mean(2)
            truth = obs[:, :205].reshape(3, -1, 5).mean(2)
            for g in range(3):
                size_rows.append(
                    dict(
                        setting=name,
                        model=fam,
                        size_class=g,
                        held_flux_rmse=np.mean((truth[g, test] - block[g, test]) ** 2)
                        ** 0.5,
                        held_observed_fraction=truth[g, test].sum()
                        / truth[:, test].sum(),
                        held_predicted_fraction=block[g, test].sum()
                        / block[:, test].sum(),
                    )
                )
            # Whole burst shape, with training and held intervals together.
            for tag, series in [("observed", truth.sum(0)), ("model", block.sum(0))]:
                idx = np.where(
                    (train | test) & (series >= 0.5 * max(series[train | test]))
                )[0]
                metrics.append(
                    dict(
                        setting=name,
                        family=fam,
                        series=tag,
                        first_half_peak_start=starts[idx[0]],
                        last_half_peak_end=starts[idx[-1]] + 5,
                        minutes_above_half_peak=len(idx) * 5,
                    )
                )
        for b in range(20, 160, 10):
            sl = slice(b, b + 10)
            u = unit[sl].mean()
            obsflux = total_observed[sl].mean()
            sm = tiny[sl].mean()
            budget.append(
                dict(
                    setting=name,
                    start=b,
                    end=b + 10,
                    unit_pair_response=u,
                    classified=obsflux,
                    unclassified=sm,
                    minimum_yield=obsflux / u,
                    maximum_yield=(obsflux + sm) / u,
                )
            )
        knots = bases(tau)
        xx = (op[1].sum(0) @ knots * 55)[:205].reshape(-1, 5, 16).mean(1) / 1000
        yy = total_observed[:205].reshape(-1, 5).mean(1) / 1000
        # Independent convex solution and blocked reweighting for the source knots.
        ids = np.unique(starts[train] // 10)
        rng = np.random.default_rng(916816)
        for rep in range(201):
            sample = ids if rep == 0 else rng.choice(ids, len(ids), replace=True)
            ix = np.concatenate(
                [np.flatnonzero(train & (starts // 10 == b)) for b in sample]
            )
            a = np.vstack(
                (
                    xx[ix] / np.sqrt(len(ix)),
                    np.sqrt(0.055) * np.diff(np.eye(16), 2, axis=0),
                )
            )
            b = np.r_[yy[ix] / np.sqrt(len(ix)), np.zeros(14)]
            coef = lsq_linear(a, b, bounds=(0.0, 1.0), tol=1e-11).x
            if rep == 0:
                np.testing.assert_allclose(
                    (xx @ coef)[train],
                    (xx @ pars(out, "flex_source", setting=name))[train],
                    rtol=1e-4,
                    atol=2e-5,
                )
            primary = np.argmax(coef[3:9]) + 3
            secondary = np.argmax(coef[9:12]) + 9
            boot.append(
                dict(
                    setting=name,
                    replicate=rep,
                    main_time=primary * 10,
                    main_yield=55 * coef[primary],
                    later_time=secondary * 10,
                    later_yield=55 * coef[secondary],
                    valley_yield=55 * min(coef[7:10]),
                    training_draw=int(len(ix)),
                )
            )
        # Observation-independent crossing flux at actual radar gates. The
        # downstream gate acts below these levels. Setting its maximum
        # transmission to one gives its smallest possible upstream amplitude.
        train_arr = (k == 1) & (t >= 20) & (t < 160)
        for b in hold:
            train_arr &= ~((t >= b) & (t < b + 10))
        q = quantiles(v[train_arr], f[train_arr], (np.arange(nq) + 0.5) / nq)
        h = altitude("central_m", tau) * depth
        ps = pars(out, "flex_source", setting=name)
        pa = pars(out, "flex_arrival", setting=name)
        for target in [255.5, 408.85, 511.06]:
            gi = np.argmin(abs(probe["height_m"] - target))
            z = probe["height_m"][gi]
            keep = h >= z
            crossing = tau[keep, None] + (h[keep, None] - z) / (60 * q) * stretch
            for fam, amp in [
                ("release", knots @ ps * 55),
                ("ground_gate", np.full(len(tau), max(pa) * 55)),
            ]:
                flux = np.broadcast_to((supply * amp)[keep, None] / nq, crossing.shape)
                y = np.bincount(
                    np.floor(crossing).astype(int).ravel(),
                    weights=flux.ravel(),
                    minlength=209,
                )
                values = []
                for b in range(20, 150, 5):
                    use = (probe["minute"] >= 870 + b) & (probe["minute"] < 875 + b)
                    values.append(
                        [
                            y[b : b + 5].mean(),
                            probe["detected"][use, gi].mean(),
                            probe["excess_h"][use, gi].mean(),
                        ]
                    )
                    heights.append(
                        dict(
                            setting=name,
                            model=fam,
                            gate=z,
                            start=b,
                            predicted=values[-1][0],
                            detected_fraction=values[-1][1],
                            excess_cross_power=values[-1][2],
                        )
                    )
                a = np.array(values)
                if np.std(a[:, 0]) > 0:
                    rank.append(
                        dict(
                            setting=name,
                            model=fam,
                            gate=z,
                            spearman_occurrence=spearmanr(a[:, 0], a[:, 1]).statistic,
                            spearman_power=spearmanr(a[:, 0], a[:, 2]).statistic,
                        )
                    )
    for file, rows in [
        ("size-check", size_rows),
        ("small-pool-budget", budget),
        ("block-stability", boot),
        ("aloft", heights),
        ("aloft-order", rank),
        ("width", metrics),
    ]:
        write_rows(out / (file + ".csv"), rows)


def routing_envelope(out):
    # Constant true yield, arbitrary independent choices of flight time at
    # each source minute; no smoothing penalty. Minimize largest 5-min error.
    tau, supply, _, obs, _ = design("all")
    ev = events()
    t, k, v, f, _ = ev
    selected = (k == 1) & (t >= 20) & (t < 160)
    speeds = quantiles(v[selected], f[selected], (np.arange(128) + 0.5) / 128)
    h = altitude("central_m", tau)
    target = obs.sum(0)[20:160].reshape(-1, 5).mean(1)
    results = []
    for lo, hi in [(0.5, 1.5), (0.25, 2.5)]:
        ratios = np.linspace(lo, hi, 7)
        n = len(tau)
        nr = len(ratios)
        A = np.zeros((28, n, nr))
        for j, scale in enumerate(ratios):
            ix = np.floor(
                (tau[:, None] + scale * h[:, None] / (60 * speeds) - 20) / 5
            ).astype(int)
            use = (ix >= 0) & (ix < 28)
            cols = np.broadcast_to(np.arange(n)[:, None], ix.shape)
            np.add.at(
                A[:, :, j],
                (ix[use], cols[use]),
                np.broadcast_to(supply[:, None] / (5 * len(speeds)), ix.shape)[use],
            )
        D = A.reshape(28, -1)
        constraint = np.c_[np.repeat(np.eye(n), nr, axis=1), -np.ones(n), np.zeros(n)]
        upper = np.r_[
            np.c_[D, np.zeros(28), -np.ones(28)], np.c_[-D, np.zeros(28), -np.ones(28)]
        ]
        fit = linprog(
            np.r_[np.zeros(n * nr + 1), 1],
            A_ub=csr_matrix(upper),
            b_ub=np.r_[target, -target],
            A_eq=csr_matrix(constraint),
            b_eq=np.zeros(n),
            bounds=(0, None),
            method="highs",
        )
        assert fit.success
        pred = D @ fit.x[:-2]
        np.testing.assert_allclose(abs(pred - target).max(), fit.fun, atol=1e-5)
        for i, (y, yhat) in enumerate(zip(target, pred)):
            results.append(
                dict(
                    min_scale=lo,
                    max_scale=hi,
                    common_yield=fit.x[-2],
                    minimum_worst_error=fit.fun,
                    start=20 + 5 * i,
                    observed=y,
                    predicted=yhat,
                )
            )
    write_rows(out / "routing-envelope.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=HERE)
    out = p.parse_args().dest
    challenges(out)
    routing_envelope(out)
