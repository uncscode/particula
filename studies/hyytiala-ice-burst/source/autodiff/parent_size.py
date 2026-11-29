# %% Can a constant yield for each observed hemisphere size produce the burst?
import argparse

import numpy as np
from fit import HERE, F, cases, cpu_one, design, events, masked, wp, write_rows
from routing import loss_ad, transport_mix
from scipy.optimize import lsq_linear, minimize


def run(out):
    wp.init()
    dev = "cuda:0"

    def gpu(x):
        return wp.array(np.ascontiguousarray(x), dtype=F, device=dev)

    rows = []
    pars = []
    for split in ["all", "blocked", "peak_gap"]:
        tau, supply, op, obs, hold = design(split)
        ev = events()
        src, _ = cpu_one(cases(True)[-1], ev)
        t, k, v, f, d = ev
        keep = (k == 0) & np.isfinite(src)
        edges = np.array([0, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0, np.inf])
        group = np.searchsorted(edges[1:-1], d[keep] * 1000)
        by = np.zeros((len(tau), len(edges) - 1))
        np.add.at(by, (src[keep].astype(int), group), f[keep] / 2)
        np.testing.assert_allclose(by.sum(1), supply, atol=1e-9)
        weights = np.divide(
            by, supply[:, None], where=supply[:, None] > 0, out=np.zeros_like(by)
        )
        A = (op[1].sum(0) @ weights)[:205].reshape(41, 5, -1).mean(1)
        y = obs.sum(0)[:205].reshape(41, 5).mean(1)
        starts, train, test = masked(hold)
        X = gpu(A * 50 / 1000)
        truth = gpu(y / 1000)
        mask = gpu(train / train.sum())

        def objective(x):
            param = wp.array(x, dtype=F, device=dev, requires_grad=True)
            yh = wp.zeros(41, dtype=F, device=dev, requires_grad=True)
            loss = wp.zeros(1, dtype=F, device=dev, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(transport_mix, dim=A.shape, inputs=[param, X, yh], device=dev)
                wp.launch(loss_ad, dim=41, inputs=[yh, truth, mask, loss], device=dev)
            tape.backward(loss)
            return loss.numpy()[0], param.grad.numpy()

        for cap in [55.0, 500.0]:
            fit = minimize(
                objective,
                np.full(A.shape[1], 0.15),
                method="L-BFGS-B",
                jac=True,
                bounds=[(0.0, cap / 50)] * A.shape[1],
                options=dict(maxiter=400, maxls=64, ftol=1e-15, gtol=1e-10),
            )
            if not fit.success:
                raise RuntimeError(
                    f"Parent-size fit failed for split={split}, cap={cap}: {fit.message}"
                )
            b = fit.x * 50
            oracle = lsq_linear(A[train], y[train], bounds=(0, cap), tol=1e-12)
            np.testing.assert_allclose(A @ b, A @ oracle.x, atol=0.1)
            pred = A @ b
            rows.append(
                dict(
                    split=split,
                    max_allowed_yield=cap,
                    train_rmse=np.mean((y[train] - pred[train]) ** 2) ** 0.5,
                    held_rmse=np.mean((y[test] - pred[test]) ** 2) ** 0.5
                    if test.any()
                    else "",
                    late_flux=pred[(starts >= 130) & (starts < 140)].mean(),
                    peak_flux=max(pred[train | test]),
                )
            )
            for j, p in enumerate(b):
                pars.append(
                    dict(
                        split=split,
                        max_allowed_yield=cap,
                        lower_mm=edges[j],
                        upper_mm=edges[j + 1],
                        pair_fraction=by[:, j].sum() / supply.sum(),
                        effective_yield=p,
                    )
                )
    write_rows(out / "parent-size-scores.csv", rows)
    write_rows(out / "parent-size-parameters.csv", pars)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=type(HERE), default=HERE)
    run(ap.parse_args().dest)
