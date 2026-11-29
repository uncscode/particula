"""Fit a steady inlet tracer to paired lidar gates; run from any directory."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scripts.pi_chamber_lidar.data import ROOT, SOURCE_DATA, member

from flow import ChamberFlow, chamber_grid

DATA = SOURCE_DATA
WORK = ROOT / ".artifacts/pi-chamber-flow-replay"
FAMILIES = {
    "inlet only": (1, 0),
    "single roll": (1, 1),
    "central downdraft": (2, 1),
    "central updraft": (2, -1),
}


def observations(data):
    """Pair only observed heights in each loading and reserve height bands."""
    markers = pd.read_csv(member(data, "observations/lidar_profiles.csv"))
    markers[["loading", "state"]] = markers["case"].str.split("-", expand=True)
    pairs = (
        markers.pivot(
            index=["loading", "height_m"],
            columns="state",
            values="range_corrected_signal_m2",
        )
        .dropna()
        .reset_index()
    )
    # Reserve height bands to keep neighboring gates together.
    pairs["fit"] = np.floor((pairs.height_m + 1e-9) / 0.15).astype(int) % 2 == 0
    pairs["scale"] = pairs.loading.map(
        pairs[pairs.fit & (pairs.height_m <= 0.7)].groupby("loading").B.mean()
    )
    return pairs


def tracer(grid, flow, diffusivity, lifetime):
    """Steady first-order upwind finite volumes with internal Fickian exchange.

    Inlet scalar=1, initial ambient reference=0. Outflow uses donor values.
    Recovery removes concentration at c/tau throughout the fluid.
    """
    q = flow.face_rates(grid)
    neighbor = grid.neighbors
    active = neighbor >= 0
    row, side = np.where(active)
    volume = grid.volume
    exchange = diffusivity * volume[row] / grid.spacing[side // 2] ** 2
    diag = volume / lifetime + np.maximum(q, 0).sum(axis=1)
    np.add.at(diag, row, exchange)
    operator = (
        diags(diag, format="csc")
        + coo_matrix(
            (
                np.minimum(q[row, side], 0) - exchange,
                (row, neighbor[row, side]),
            ),
            shape=(len(volume), len(volume)),
        ).tocsc()
    )
    external = np.where(active, 0, q)
    source = -np.minimum(external, 0).sum(axis=1)
    c = spsolve(operator, source)
    loss = (volume @ c) / lifetime + np.maximum(external, 0).sum(axis=1) @ c
    np.testing.assert_allclose([source.sum(), loss], flow.inflow, rtol=2e-9)
    np.testing.assert_allclose(q.sum(axis=1), 0, atol=2e-16)
    if not np.isfinite(c).all() or c.min() < -1e-12 or c.max() > 1 + 1e-12:
        raise ValueError("invalid unit tracer")
    return c.reshape(grid.shape[0], grid.shape[2])


def gate_samples(grid, field, heights, beam_x=0):
    """Average over 1.5 cm gates clipped at the chamber walls."""
    x, _, z = grid.edges
    xc, zc = (x[1:] + x[:-1]) / 2, (z[1:] + z[:-1]) / 2
    column = np.array([np.interp(beam_x, xc, layer) for layer in field.T])
    nodes, weights = np.polynomial.legendre.leggauss(8)
    lo, hi = np.maximum(0, heights - 0.0075), np.minimum(1, heights + 0.0075)
    levels = (lo + hi)[:, None] / 2 + (hi - lo)[:, None] * nodes / 2
    return np.interp(levels, zc, column), weights / 2


def optical_response(b, e, c, weights, use, optics, loading):
    """Calibrate or replay the concentration-dependent optical response."""

    def response(s):
        return b * (np.exp(-s * c) @ weights)

    def amplitude(y):
        return y[use] @ e[use] / (y[use] @ y[use])

    def objective(s):
        y = response(s)
        return np.mean((amplitude(y) * y[use] - e[use]) ** 2)

    if optics is not None:
        s, a = optics[f"{loading}_s"], optics[f"{loading}_a"]
    else:
        # Numeric search in log(1+s); a uniform multiplier is nested at s=0.
        result = minimize_scalar(
            lambda v: objective(np.expm1(v)),
            bounds=(0, np.log1p(1e4)),
            method="bounded",
        )
        s = (
            np.expm1(result.x)
            if objective(np.expm1(result.x)) < objective(0)
            else 0
        )
        a = amplitude(response(s))
    pred = a * response(s)
    return s, a, pred


def score(pairs, samples, weights, optics=None):
    """E = B A <exp(-s c)>. Fit one amplitude and sensitivity per loading."""
    predicted = np.empty(len(pairs))
    stats = {}
    for loading, g in pairs.groupby("loading"):
        use = g.fit.to_numpy()
        c = samples[g.index]
        b, e = g.B.to_numpy(), g.E.to_numpy()

        s, a, pred = optical_response(b, e, c, weights, use, optics, loading)
        predicted[g.index] = pred
        stats[f"{loading}_s"], stats[f"{loading}_a"] = s, a
        for name, mask in [("train", use), ("check", ~use)]:
            err = (
                np.sqrt(np.mean((pred[mask] - e[mask]) ** 2))
                if mask.any()
                else np.nan
            )
            stats[f"{loading}_{name}_m2"] = err
            stats[f"{loading}_{name}"] = err / g.scale.iloc[0]
    for key in ["train", "check"]:
        stats[key] = np.sqrt(
            np.mean(
                [
                    stats[f"{loading}_{key}"] ** 2
                    for loading in ("clean", "polluted")
                ]
            )
        )
    return stats, predicted


def model(row):
    """Construct the selected chamber kinematics."""
    modes, sign = FAMILIES[row["family"]]
    return ChamberFlow(modes, sign * row["speed"], row["length"], row["width"])


def evaluate(grid, pairs, row, optics=None, beam_x=0):
    """Advance a candidate and score its conditional lidar prediction."""
    field = tracer(grid, model(row), row["K"], row["tau"])
    c, weights = gate_samples(grid, field, pairs.height_m.to_numpy(), beam_x)
    metrics, pred = score(pairs, c, weights, optics)
    return dict(row, **metrics), pred, field


def sweep(pairs, out):
    """Search flow parameters on the fitting gates and refine finalists."""
    coarse, fine = chamber_grid(24), chamber_grid(48)
    rows = []
    for family, (_, sign) in FAMILIES.items():
        speeds = [0.015, 0.05, 0.12] if sign else [0.0]
        for speed, length, k, tau in product(
            speeds,
            [0.05, 0.15, 0.35],
            [0.0001, 0.0005, 0.002],
            [3.0, 15.0, 60.0],
        ):
            row = dict(
                family=family,
                speed=speed,
                length=length,
                K=k,
                tau=tau,
                width=0.16,
            )
            rows.append(evaluate(coarse, pairs, row)[0])
    ranking = pd.DataFrame(rows).sort_values("train")
    ranking.to_csv(out / "screen.csv", index=False)
    names = ["family", "speed", "length", "K", "tau", "width"]
    finalists = ranking.groupby("family", sort=False).head(5)[names]
    fine_rows = [
        evaluate(fine, pairs, row)[0] for row in finalists.to_dict("records")
    ]
    fine_scores = pd.DataFrame(fine_rows).sort_values("train")
    fine_scores.to_csv(out / "finalists.csv", index=False)
    selected = fine_scores.groupby("family", sort=False).head(1)
    controls, predictions = [], pairs.copy()
    baseline, predictions["uniform"] = score(
        pairs, np.zeros((len(pairs), 1)), np.ones(1)
    )
    controls.append(dict(family="uniform", nz=0, beam_x=0, width=0, **baseline))
    for row in selected.to_dict("records"):
        params = {k: row[k] for k in names}
        for nz, width, beam in [
            (48, 0.16, 0),
            (80, 0.16, 0),
            (120, 0.16, 0),
            (80, 0.08, 0),
            (80, 0.24, 0),
            (80, 0.16, 0.08),
        ]:
            test = dict(params, width=width)
            stats, pred, _ = evaluate(chamber_grid(nz), pairs, test, row, beam)
            controls.append(dict(stats, nz=nz, beam_x=beam))
            if nz == 120:
                predictions[row["family"]] = pred
    pd.DataFrame(controls).to_csv(out / "checks.csv", index=False)
    predictions.to_csv(out / "profiles.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=WORK)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    sweep(observations(args.data), args.out)
