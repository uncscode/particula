"""Constrain the large-droplet tail with measured liquid water."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fit import DATA, WORK
from joint import (
    CASES,
    Instruments,
    errors,
    gate_signal,
    paired_response,
    source_fit,
)
from scipy.optimize import least_squares
from scripts.pi_chamber_lidar.data import member


def forward(inst, responses, feed, target, gain):
    """Map one steady wet source to both instruments and the export ledger."""
    local, signals, usage = [], [], []
    for i, g in enumerate(target):
        col, counter, export = responses[i % 2]
        local.append(counter * g)
        alpha, beta = ((col * g) @ inst.areas).T
        signals.append(gain * gate_signal(alpha, beta, inst.z[i]))
        usage.append(g @ export / feed[i])
    return np.stack(local), signals, np.array(usage)


def calibrate(
    inst, water, row, nz, nodes, frozen=None, counter_x=0.0, *, fit_water=True
):
    """Fit wet sources, optical gain and tails, optionally using water."""
    responses = paired_response(inst, row, nz, nodes, counter_x)
    mass = np.pi * 998.2e-6 * (inst.d**3 - 0.13**3) / 6
    feed = np.repeat(np.array([25000.0, 200000.0]) * 0.002 / (60 * np.pi), 2)
    if frozen is None:
        modes = np.array(
            [
                source_fit(inst.obs[i], responses[i % 2][1], inst)
                for i in range(4)
            ]
        )
        pivot = np.array(
            [
                inst.d[np.argmax(m[1] / np.diff(np.log(inst.edges)))]
                for m in modes
            ]
        )
        tail = np.maximum(0.0, np.log(inst.d / pivot[:, None])) ** 2

        def amplitudes(p):
            raw = p[:-1].reshape(4, 3)
            fractions = np.exp(np.c_[raw[:, :2], np.zeros(4)])
            fractions /= fractions.sum(axis=1, keepdims=True)
            adjusted = modes.copy()
            adjusted[:, 1] *= np.exp(-raw[:, 2, None] * tail)
            costs = np.stack(
                [m @ responses[i % 2][2] for i, m in enumerate(adjusted)]
            )
            return (
                adjusted
                * (feed[:, None] * fractions[:, :2] / costs)[:, :, None]
            ).sum(axis=1)

        def residual(p):
            local, signal, _ = forward(
                inst, responses, feed, amplitudes(p), np.exp(p[-1])
            )
            rows = []
            for i in range(4):
                m, g = inst.keep, inst.gates[i]
                rows.extend(
                    [
                        (local[i, m] - inst.obs[i, m])
                        / np.linalg.norm(inst.obs[i, m]),
                        (signal[i][g] - inst.lidar[i][g])
                        / np.linalg.norm(inst.lidar[i][g]),
                    ]
                )
            if fit_water:
                rows.append((local @ mass - water) / water)
            return np.concatenate(rows)

        init = np.r_[np.tile([0.0, 1.0, 1.0], 4), np.log(1e6)]
        opt = least_squares(
            residual,
            init,
            bounds=(
                np.r_[np.tile([-20.0, -20.0, 0.0], 4), 0.0],
                np.r_[np.tile([20.0, 20.0, 12.0], 4), 30.0],
            ),
            max_nfev=200,
        )
        if not opt.success:
            raise RuntimeError(opt.message)
        target, gain = amplitudes(opt.x), np.exp(opt.x[-1])
    else:
        target, gain = frozen
    local, signals, usage = forward(inst, responses, feed, target, gain)
    water_err = np.sqrt(np.mean(((local @ mass - water) / water) ** 2))
    stats = dict(
        row, water_relative_rms=water_err, max_export_over_feed=usage.max()
    )
    for status, train in [("fit", True), ("check", False)]:
        sp, li = errors(inst, local, signals, train)
        for name, values in [
            ("size", sp),
            ("lidar", li),
            ("both", np.r_[sp, li]),
            ("with_water", np.r_[sp, li, (local @ mass - water) / water]),
        ]:
            stats[f"joint_{status}_{name}"] = np.sqrt(np.mean(values**2))
    for i, case in enumerate(CASES):
        stats[f"joint_{case}_export_over_feed"] = usage[i]
    return stats, (target, gain), local, signals


def run(data, out):
    """Test each finalist with water-constrained fits and fixed refinements."""
    inst = Instruments(data)
    water = (
        pd.read_csv(member(data, "observations/microphysics.csv"))
        .set_index("case")
        .loc[list(CASES), "liquid_water_mg_m3"]
        .to_numpy()
    )
    keys = [
        "idx",
        "family",
        "speed",
        "length",
        "K",
        "tau",
        "width",
        "renewal",
        "gradient",
        "lid",
        "strength",
        "floor_rate",
    ]
    rows = (
        pd.read_csv(out / "joint_refinement.csv")
        .query("nz == 32")[keys]
        .to_dict("records")
    )
    scores, spec, profiles, sources = [], [], [], []
    for row in rows:
        stats, pars, _, _ = calibrate(inst, water, row, 32, 22)
        scores.append(dict(stats, nz=32, nodes=22, counter_x=0.0))
        for n, nodes, offset in [(48, 36, 0.0), (48, 36, 0.15), (72, 50, 0.0)]:
            stats, _, pred, light = calibrate(
                inst, water, row, n, nodes, pars, offset
            )
            scores.append(dict(stats, nz=n, nodes=nodes, counter_x=offset))
            if n != 48 or offset != 0:
                continue
            for i, c in enumerate(CASES):
                spec.extend(
                    dict(
                        idx=row["idx"],
                        case=c,
                        diameter_um=d,
                        fit=m,
                        observed_cm3=o,
                        predicted_cm3=p,
                    )
                    for d, m, o, p in zip(
                        inst.d, inst.keep, inst.obs[i], pred[i], strict=True
                    )
                )
                profiles.extend(
                    dict(
                        idx=row["idx"],
                        case=c,
                        height_m=z,
                        fit=m,
                        observed_m2=o,
                        predicted_m2=p,
                    )
                    for z, m, o, p in zip(
                        inst.z[i],
                        inst.gates[i],
                        inst.lidar[i],
                        light[i],
                        strict=True,
                    )
                )
                sources.extend(
                    dict(
                        idx=row["idx"],
                        case=c,
                        diameter_um=d,
                        effective_source_cm3_s=s / row["renewal"],
                        gain=pars[1],
                    )
                    for d, s in zip(inst.d, pars[0][i], strict=True)
                )
    for name, records in [
        ("refinement", scores),
        ("spectra", spec),
        ("profiles", profiles),
        ("sources", sources),
    ]:
        pd.DataFrame(records).to_csv(out / f"water_{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=WORK)
    args = parser.parse_args()
    run(args.data, args.out)
