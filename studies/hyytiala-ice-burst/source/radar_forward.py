# %% Compare measured radar slow-echo occurrence to later classified arrivals.
import argparse
from pathlib import Path

import numpy as np
from forward import BLOCK, HOLD, forward_basis, sample_speeds
from scipy.optimize import nnls
from study import HERE, cases, events, write_rows


def proxy(minute, z, field, available, band, speeds, use_delay):
    gates = (z >= band[0]) & (z <= band[1])
    accum = np.zeros(209)
    support = np.zeros(209)
    ideal = np.zeros(209)
    for j in np.where(gates)[0]:
        # Fractional arrivals split between neighboring minute centers.
        # Both the signal and the observing mask are transported identically.
        a = (minute - 870)[:, None] + (
            z[j] / (60 * speeds) if use_delay else np.zeros_like(speeds)
        )
        left = np.floor(a).astype(int)
        right = a - left
        for ibin, weight in [(left, 1 - right), (left + 1, right)]:
            valid = (ibin >= 0) & (ibin < 209)
            ix = ibin[valid]
            ideal += np.bincount(ix, weights=weight[valid], minlength=209)
            avail = available[:, j] & np.isfinite(field[:, j])
            support += np.bincount(
                ix, weights=(weight * avail[:, None])[valid], minlength=209
            )
            values = np.where(avail, field[:, j], 0.0)
            accum += np.bincount(
                ix, weights=(weight * values[:, None])[valid], minlength=209
            )
    with np.errstate(invalid="ignore", divide="ignore"):
        return accum / support, support / ideal


def evaluate(dest, inputs):
    d = np.load(inputs / "spectra" / "slow-echo-fields.npz")
    minute = d["minute"]
    z = d["height_m"]
    avail = d["available"].astype(bool)
    ev = events()
    speeds = sample_speeds(ev, HOLD, 128, False)[0]
    basis, obs = forward_basis(ev, cases(True)[-1], HOLD, 128)

    def avg(x):
        return np.array([np.mean(x[b : b + 10]) for b in BLOCK])

    ob = avg(obs)
    parent = avg(basis.sum(1))
    rows = []
    scores = []
    for key in ["detected", "excess_h"]:
        for band in [(102, 205), (250, 500), (510, 720)]:
            for lag in [False, True]:
                signal, coverage = proxy(minute, z, d[key], avail, band, speeds, lag)
                sig, cov = avg(signal), avg(coverage)
                for model in ["radar", "radar_and_pairs"]:
                    X = sig[:, None] if model == "radar" else np.c_[sig, parent]
                    usable = np.all(np.isfinite(X), axis=1) & (cov >= 0.8)
                    fit = ~HOLD & usable
                    test = HOLD & usable
                    if sum(fit) < 3 or not test.any():
                        continue
                    scale = X[fit].max(0)
                    scale[scale == 0] = 1
                    beta = nnls(X[fit] / scale, ob[fit])[0] / scale
                    pred = X @ beta
                    err = pred[test] - ob[test]
                    case = dict(
                        field=key,
                        low_gate=band[0],
                        high_gate=band[1],
                        transport=int(lag),
                        model=model,
                    )
                    scores.append(
                        dict(
                            **case,
                            train=int(fit.sum()),
                            test=int(test.sum()),
                            coefficient=beta[0],
                            pair_coefficient=beta[1] if len(beta) > 1 else "",
                            held_rmse=np.mean(err**2) ** 0.5,
                            held_mae=abs(err).mean(),
                            held_bias=err.mean(),
                        )
                    )
                    for i, b in enumerate(BLOCK):
                        rows.append(
                            dict(
                                **case,
                                start=b,
                                end=b + 10,
                                held=int(HOLD[i]),
                                usable=int(usable[i]),
                                coverage=cov[i],
                                signal=sig[i],
                                observed=ob[i],
                                predicted=pred[i],
                            )
                        )
    write_rows(dest / "spectral-predictions.csv", rows)
    write_rows(dest / "spectral-scores.csv", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, default=HERE)
    p.add_argument("--dest", type=Path, default=HERE)
    args = p.parse_args()
    evaluate(args.dest, args.inputs)
