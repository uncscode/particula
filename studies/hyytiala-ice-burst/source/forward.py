# %% Predict ground arrival flux from inferred complete-breakup supply.
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from study import HERE, altitude, cases, cpu_one, events, quantiles, write_rows

BLOCK = np.arange(30, 140, 10)
HOLD = np.isin(BLOCK, [30, 70, 100, 130])


def sample_speeds(ev, hold, n, by_phase):
    t, k, v, f, _ = ev
    selected = (k == 1) & (t >= 30) & (t < 140)
    for b in BLOCK[hold]:
        selected &= ~((t >= b) & (t < b + 10))
    q = (np.arange(n) + 0.5) / n
    if by_phase:
        return [
            quantiles(v[selected & (t < 60)], f[selected & (t < 60)], q),
            quantiles(v[selected & (t >= 60)], f[selected & (t >= 60)], q),
        ]
    s = quantiles(v[selected], f[selected], q)
    return [s, s]


def forward_basis(ev, c, hold, nq, phase_speed=False, earlier=False):
    t, k, v, f, diam = ev
    source, _ = cpu_one(c, ev)
    keep = (k == 0) & np.isfinite(source)
    tau, w, size = source[keep], f[keep] / 2, diam[keep]

    def hs(t):
        return altitude(c["track"], t) * c["depth"]

    # Pre-14:30 source sensitivity: a 30-min constant supply at the first
    # observed 10-min mean (with its measured parent size distribution).
    if earlier:
        near = tau < 10
        tau = np.r_[tau, *[tau[near] - shift for shift in [10, 20, 30]]]
        w = np.r_[w, w[near], w[near], w[near]]
        size = np.r_[size, size[near], size[near], size[near]]
    speeds = sample_speeds(ev, hold, nq, phase_speed)
    design = np.zeros((209, 4))
    for phase in range(2):
        for large in range(2):
            use = ((tau >= 60) == phase) & ((size >= 0.0005) == large)
            # Synthetic visible output per supplied hemisphere pair. The
            # transport kernel is normalized by construction for each source.
            arrival = (
                tau[use, None]
                + hs(tau[use])[:, None] / (60 * c["speed_scale"] * speeds[phase])
                + c["delay"]
            )
            bins = np.floor(arrival).astype(int)
            ww = np.broadcast_to(w[use, None] / nq, bins.shape)
            mask = (bins >= 0) & (bins < 209)
            design[:, 2 * phase + large] = np.bincount(
                bins[mask], weights=ww[mask], minlength=209
            )
            np.testing.assert_allclose(ww.sum(), w[use].sum(), rtol=1e-12)
    observed = np.bincount(t[k == 1].astype(int), weights=f[k == 1], minlength=209)
    return design, observed


def score(design, obs, hold, case):
    observed = np.array([obs[b : b + 10].mean() for b in BLOCK])
    scores = []
    predictions = []
    for model, x in (
        ("common", design.sum(1)[:, None]),
        ("phase", design.reshape(-1, 2, 2).sum(2)),
        ("size", design.reshape(-1, 2, 2).sum(1)),
        ("common_background", np.c_[design.sum(1), np.ones(len(design))]),
    ):
        xx = np.stack([x[b : b + 10].mean(0) for b in BLOCK])
        beta = nnls(xx[~hold], observed[~hold])[0]
        pred = xx @ beta
        error = pred[hold] - observed[hold]
        scores.append(
            dict(
                case=case,
                model=model,
                beta1=beta[0],
                beta2=beta[1] if len(beta) > 1 else "",
                held_rmse=np.mean(error**2) ** 0.5,
                held_mae=np.mean(abs(error)),
                held_bias=np.mean(error),
                train_rmse=np.mean((pred[~hold] - observed[~hold]) ** 2) ** 0.5,
            )
        )
        for i, b in enumerate(BLOCK):
            predictions.append(
                dict(
                    case=case,
                    model=model,
                    start=b,
                    end=b + 10,
                    held=int(hold[i]),
                    observed=observed[i],
                    predicted=pred[i],
                    error=pred[i] - observed[i],
                )
            )
    return scores, predictions


def main(dest):
    c = cases(True)[-1]
    ev = events()
    scores = []
    hist = []
    settings = [
        ("radar", {}, 128, False, False),
        ("ground", {"track": "fixed_0"}, 128, False, False),
        ("low", {"track": "low_m"}, 128, False, False),
        ("high", {"track": "high_m"}, 128, False, False),
        ("mid_depth", {"depth": 0.5}, 128, False, False),
        ("delay_5", {"delay": 5.0}, 128, False, False),
        ("delay_10", {"delay": 10.0}, 128, False, False),
        ("slow", {"speed_scale": 0.75}, 128, False, False),
        ("phase_speeds", {}, 128, True, False),
        ("pre_event", {}, 128, False, True),
        ("64_speeds", {}, 64, False, False),
        ("256_speeds", {}, 256, False, False),
    ]
    for case, delta, n, phase, pre in settings:
        design, obs = forward_basis(ev, c | delta, HOLD, n, phase, pre)
        s, p = score(design, obs, HOLD, case)
        scores += s
        hist += p
    # Repeat the frozen model forms across other contiguous ten-minute
    # blocks. Speed distributions refit only from the remaining blocks.
    loo = []
    for b in BLOCK:
        hold = BLOCK == b
        design, obs = forward_basis(ev, c, hold, 128)
        s, p = score(design, obs, hold, "leave_one_out")
        loo += [r for r in p if r["held"]]
    write_rows(dest / "forward-scores.csv", scores)
    write_rows(dest / "forward-blocks.csv", hist)
    write_rows(dest / "forward-leave-one-out.csv", loo)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=HERE)
    main(p.parse_args().dest)
