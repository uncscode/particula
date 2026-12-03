"""Fit native water–alkyl interaction energies to phase-equilibrated C7 calibrations."""

import csv
import numpy as np
import warp as wp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from common import HERE, save
from native_tail import OBS

F = wp.float64
C7 = np.array([r["chain"] == "C7" for r in OBS])
TARGET = np.array([float(r["observed"]) for r in OBS])
SD = np.array([float(r["sd"]) for r in OBS])


@wp.kernel
def score(
    x: wp.array(dtype=F),
    origin: F,
    co: wp.array2d(dtype=F),
    obs: wp.array(dtype=F),
    sd: wp.array(dtype=F),
    out: wp.array(dtype=F),
):
    t = x[0] - origin
    l = F(0.0)
    for i in range(6):
        val = ((co[i, 0] * t + co[i, 1]) * t + co[i, 2]) * t + co[i, 3]
        err = (val - obs[i]) / sd[i]
        l = l + err * err
    out[0] = l


def main():
    rows = list(csv.DictReader((HERE / "tail_refine_summary.csv").open()))
    multipliers = np.unique([float(r["z"]) for r in rows])
    table = np.array(
        [[float(r["mean_k"]) for r in rows if float(r["z"]) == u] for u in multipliers]
    )
    assert np.isfinite(table).all()
    spline = PchipInterpolator(multipliers, table, axis=0)
    wp.init()
    wp.set_device("cuda:0")
    results = []
    for label, target in [
        ("primary", 0.24),
        ("primary_upper", 0.26),
        ("primary_lower", 0.22),
        ("joint", 0.24),
    ]:
        obs = TARGET[C7].copy()
        obs[1] = target
        sd = SD[C7].copy()
        if label != "joint":
            sd[[0, 2, 3, 4, 5]] = 1e12
        og = wp.array(obs, dtype=F)
        sg = wp.array(sd, dtype=F)

        def evaluate(x):
            j = np.clip(np.searchsorted(multipliers, x[0]) - 1, 0, len(multipliers) - 2)
            coeff = wp.array(spline.c[:, j, :].T.copy(), dtype=F)
            xx = wp.array(x, dtype=F, requires_grad=True)
            val = wp.zeros(1, dtype=F, requires_grad=True)
            tape = wp.Tape()
            with tape:
                wp.launch(score, 1, inputs=[xx, multipliers[j], coeff, og, sg, val])
            tape.backward(loss=val)
            grad = xx.grad.numpy()[0]
            ref = 2 * np.sum((spline(x[0]) - obs) * spline.derivative()(x[0]) / sd**2)
            assert np.isclose(grad, ref, rtol=1e-7, atol=1e-8)
            return val.numpy()[0], np.array([grad])

        search = np.linspace(multipliers[0], multipliers[-1], 1000)
        start = search[np.argmin(np.sum(((spline(search) - obs) / sd) ** 2, axis=1))]
        fit = minimize(
            evaluate,
            [start],
            jac=True,
            bounds=[(search[0], search[-1])],
            method="L-BFGS-B",
        )
        z = float(fit.x[0])
        results.append(
            dict(
                fit=label,
                multiplier=z,
                water_to_alkyl_K=300 * z,
                alkyl_to_water_K=1318 * z,
                sulfate70=spline(z)[1],
                objective=fit.fun,
            )
        )
    save("tail_fit.csv", results)


if __name__ == "__main__":
    main()
