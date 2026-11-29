# %% Fit mixtures of transit times at a constant effective yield, then count the late arrivals.
import argparse

import numpy as np
from diagnostics import bases
from fit import HERE, F, altitude, design, events, quantiles, wp, write_rows
from scipy.optimize import linprog, minimize
from scipy.sparse import csr_matrix


@wp.kernel
def transport_mix(
    x: wp.array(dtype=F), design: wp.array2d(dtype=F), pred: wp.array(dtype=F)
):
    i, j = wp.tid()
    wp.atomic_add(pred, i, design[i, j] * x[j])


@wp.kernel
def loss_ad(
    pred: wp.array(dtype=F),
    obs: wp.array(dtype=F),
    use: wp.array(dtype=F),
    loss: wp.array(dtype=F),
):
    i = wp.tid()
    diff = pred[i] - obs[i]
    wp.atomic_add(loss, 0, use[i] * diff * diff)


@wp.kernel
def penalty(x: wp.array(dtype=F), loss: wp.array(dtype=F)):
    i, j = wp.tid()
    d = x[i * 7 + j] - wp.float64(2.0) * x[(i + 1) * 7 + j] + x[(i + 2) * 7 + j]
    wp.atomic_add(loss, 0, wp.float64(1.0) / wp.float64(20.0) * d * d)


def run(out):
    wp.init()
    dev = "cuda:0"

    def gpu(x):
        return wp.array(np.ascontiguousarray(x), dtype=F, device=dev)

    scores = []
    weights = []
    hist = []
    alloc = []
    fdmax = 0.0
    for split in ["blocked", "peak_gap", "all"]:
        tau, supply, _, obs, hold = design(split)
        ev = events()
        t, k, v, f, _ = ev
        selected = (k == 1) & (t >= 20) & (t < 160)
        for b in hold:
            selected &= ~((t >= b) & (t < b + 10))
        speeds = quantiles(v[selected], f[selected], (np.arange(128) + 0.5) / 128)
        h = altitude("central_m", tau)
        starts = np.arange(0, 205, 5)
        y = obs.sum(0)[:205].reshape(-1, 5).mean(1)
        for lo, hi in [(0.5, 1.5), (0.25, 2.5)]:
            scales = np.linspace(lo, hi, 7)
            n = len(tau)
            nr = 7
            A = np.zeros((41, n, nr))
            late = np.zeros((n, nr))
            for j, scale in enumerate(scales):
                a = tau[:, None] + h[:, None] * scale / (60 * speeds)
                ix = np.floor(a / 5).astype(int)
                ok = ix < 41
                s = np.broadcast_to(np.arange(n)[:, None], ix.shape)
                mass = np.broadcast_to(supply[:, None] / (5 * 128), a.shape)
                np.add.at(A[:, :, j], (ix[ok], s[ok]), mass[ok])
                late[:, j] = np.where(ok, 0.0, mass).sum(1) * 5
            np.testing.assert_allclose(
                A.sum(0) * 5 + late,
                np.broadcast_to(supply[:, None], late.shape),
                rtol=1e-12,
                atol=1e-10,
            )
            X = np.einsum("asr,sk->akr", A, bases(tau)).reshape(41, 112)
            xd = gpu(X * 20 / 1000)
            yd = gpu(y / 1000)
            for horizon in [160, 205]:
                active = (starts >= 20) & (starts < horizon)
                test = np.isin(starts, hold) | np.isin(starts - 5, hold)
                train = active & ~test
                index = dict(split=split, min_scale=lo, max_scale=hi, fit_end=horizon)
                if split == "all":
                    D = A.reshape(41, -1)[train]
                    target = y[train]
                    eq = np.c_[
                        np.repeat(np.eye(n), nr, axis=1), -np.ones(n), np.zeros(n)
                    ]
                    L = len(target)
                    ub = np.r_[
                        np.c_[D, np.zeros(L), -np.ones(L)],
                        np.c_[-D, np.zeros(L), -np.ones(L)],
                    ]
                    sol = linprog(
                        np.r_[np.zeros(n * nr + 1), 1],
                        A_ub=csr_matrix(ub),
                        b_ub=np.r_[target, -target],
                        A_eq=csr_matrix(eq),
                        b_eq=np.zeros(n),
                        bounds=(0, None),
                        method="highs",
                    )
                    assert sol.success
                    w = sol.x[:-2].reshape(n, 7)
                    Y = sol.x[-2]
                    report(
                        index,
                        "free_minimax",
                        A,
                        w,
                        Y,
                        starts,
                        y,
                        train,
                        test,
                        tau,
                        supply,
                        scales,
                        late,
                        scores,
                        hist,
                        weights,
                        alloc,
                    )
                mask = gpu(train / train.sum())

                def objective(p):
                    param = wp.array(p, dtype=F, device=dev, requires_grad=True)
                    val = wp.zeros(1, dtype=F, device=dev, requires_grad=True)
                    pred = wp.zeros(41, dtype=F, device=dev, requires_grad=True)
                    with wp.Tape() as tape:
                        wp.launch(
                            transport_mix,
                            dim=(41, 112),
                            inputs=[param, xd, pred],
                            device=dev,
                        )
                        wp.launch(
                            loss_ad, dim=41, inputs=[pred, yd, mask, val], device=dev
                        )
                        wp.launch(penalty, dim=(14, 7), inputs=[param, val], device=dev)
                    tape.backward(val)
                    return val.numpy()[0], param.grad.numpy()

                if not scores:
                    p0 = np.full(112, 0.06)
                    _, grad = objective(p0)
                    e = np.random.default_rng(71).normal(size=112)
                    e /= np.linalg.norm(e)
                    fd = (
                        objective(p0 + 1e-5 * e)[0] - objective(p0 - 1e-5 * e)[0]
                    ) / 2e-5
                    fdmax = abs(e @ grad - fd)
                    assert fdmax < 1e-7, (fd, e @ grad, grad[:7])
                eq = np.diff(np.repeat(np.eye(16), 7, axis=1), axis=0)
                sol = minimize(
                    objective,
                    np.full(112, 0.07),
                    jac=True,
                    method="SLSQP",
                    bounds=[(0, 2.0)] * 112,
                    constraints=[
                        dict(type="eq", fun=lambda p: eq @ p, jac=lambda p: eq)
                    ],
                    options={"maxiter": 350, "ftol": 1e-10},
                )
                assert sol.success, sol.message
                knots = sol.x.reshape(16, 7) * 20
                w = bases(tau) @ knots
                Y = w[0].sum()
                report(
                    index,
                    "AD_smooth",
                    A,
                    w,
                    Y,
                    starts,
                    y,
                    train,
                    test,
                    tau,
                    supply,
                    scales,
                    late,
                    scores,
                    hist,
                    weights,
                    alloc,
                )
    for key, rows in [
        ("timing-scores", scores),
        ("timing-flux", hist),
        ("timing-weights", weights),
        ("timing-allocation", alloc),
    ]:
        write_rows(out / (key + ".csv"), rows)
    print("AD directional gradient error", fdmax)


def report(
    index,
    model,
    A,
    w,
    Y,
    starts,
    y,
    train,
    test,
    tau,
    supply,
    scales,
    late,
    scores,
    hist,
    weights,
    alloc,
):
    np.testing.assert_allclose(w.sum(1), Y, atol=1e-7)
    pred = np.einsum("asr,sr->a", A, w)
    err = pred - y
    ix = starts >= 160
    tail = late * w
    counts = supply * Y
    np.testing.assert_allclose(5 * pred.sum() + tail.sum(), counts.sum(), rtol=1e-10)
    key = dict(**index, model=model)
    scores.append(
        dict(
            **key,
            common_yield=Y,
            train_rmse=np.mean(err[train] ** 2) ** 0.5,
            worst_fit_error=max(abs(err[train])),
            held_rmse=np.mean(err[test] ** 2) ** 0.5 if test.any() else "",
            tail_observed=y[ix].mean(),
            tail_predicted=pred[ix].mean(),
            late_1640=pred[(starts >= 130) & (starts < 140)].mean(),
            beyond_1755_fraction=tail.sum() / counts.sum(),
        )
    )
    for b, a, e in zip(starts, pred, y):
        hist.append(dict(**key, start=b, predicted=a, observed=e))
    for b in range(0, 150, 10):
        select = (tau >= b) & (tau < b + 10)
        routing = (supply[select, None] * w[select]).sum(0) / counts[select].sum()
        weights.append(
            dict(
                **key,
                source_start=b,
                mean_transit_multiplier=routing @ scales,
                fraction_below_0p5=routing[scales < 0.5].sum(),
                fraction_above_1p5=routing[scales > 1.5].sum(),
            )
        )
    wgt = (supply[:, None] * w).sum(0) / counts.sum()
    for d, frac in zip(scales, wgt):
        alloc.append(dict(**key, transit_multiplier=d, fraction=frac))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=type(HERE), default=HERE)
    run(p.parse_args().dest)
