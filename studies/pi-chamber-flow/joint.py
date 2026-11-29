"""Steady size-resolved chamber transport, WELAS spectra and 515 nm lidar."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from fit import DATA, WORK, chamber_grid, model, tracer
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity_via_system_state,
)
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.special import ndtr
from scripts.pi_chamber_lidar.data import member

CASES = ("clean-B", "clean-E", "polluted-B", "polluted-E")


class Instruments:
    """Matched wet-diameter bins, Mie areas, range gates, and fixed split."""

    def __init__(self, data):
        """Load observations and visible-bin optical coefficients."""
        spec = pd.read_csv(member(data, "observations/spectra_bins.csv"))
        lidar = pd.read_csv(member(data, "observations/lidar_profiles.csv"))
        first = spec[spec["case"] == CASES[0]]
        self.edges = np.r_[
            first.diameter_lower_um, first.diameter_upper_um.iloc[-1]
        ]
        self.d = np.sqrt(self.edges[:-1] * self.edges[1:])
        self.obs = np.stack([spec[spec["case"] == c].number_cm3 for c in CASES])
        self.z = [lidar[lidar["case"] == c].height_m.to_numpy() for c in CASES]
        self.lidar = [
            lidar[lidar["case"] == c].range_corrected_signal_m2.to_numpy()
            for c in CASES
        ]
        # Hold out contiguous four-bin groups across the full wet-size range.
        self.keep = np.arange(len(self.d)) // 4 % 3 != 1
        self.gates = [
            np.floor((z + 1e-9) / 0.15).astype(int) % 2 == 0 for z in self.z
        ]
        with np.load(
            member(data, "reference/optics-coefficients-finest.npz")
        ) as a:
            source = np.log(a["edges_um"])
            target = np.log(self.edges)
            overlap = np.maximum(
                0,
                np.minimum(target[1:, None], source[None, 1:])
                - np.maximum(target[:-1, None], source[None, :-1]),
            )
            weights = overlap / np.diff(target)[:, None]
            np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-8)
            self.areas = (
                weights @ a["cross_sections"] * 1e6
            )  # per cm⁻³ -> m⁻¹ or m⁻¹ sr⁻¹


def wet_response(
    grid,
    flow,
    k,
    dry_tau,
    renewal,
    gradient,
    lid_scale,
    dry_strength,
    diameters,
    floor_rate,
    counter_x=0.0,
):
    """Response to unit wet-mode supply; drops settle and exit at the floor.

    Mode renewal supplies a prescribed size spectrum throughout the interior.
    Top and dry-contact losses deactivate visible droplets. The lost cores
    and vapor are outside this effective visible-population model.
    """
    xedge, _, zedge = grid.edges
    dx, _, dz = grid.spacing
    xc, zc = xedge[:-1] + dx / 2, zedge[:-1] + dz / 2
    nx, _, nz = grid.shape
    vol = grid.volume
    z = grid.centers[:, 2]
    wet_source = np.exp(gradient * (z - 0.5))
    wet_source /= wet_source.mean()
    forcing = wet_source * vol / renewal
    dry = (
        tracer(grid, flow, k, dry_tau).ravel()
        if flow.inflow
        else np.zeros_like(z)
    )
    q_air = flow.face_rates(grid)
    nb = grid.neighbors
    row, face = np.where(nb >= 0)
    exch = k * vol[row] / grid.spacing[face // 2] ** 2
    slip = get_particle_settling_velocity_via_system_state(
        diameters * 0.5e-6, 998.2, 293.15, 101325.0
    )
    responses, counters, exports = [], [], []
    for d, v in zip(diameters, slip, strict=True):
        q = q_air.copy()
        q[:, 4] += v * vol / dz
        q[:, 5] -= v * vol / dz
        # Incoming air and downward slip at the lid carry zero visible droplets.
        loss = (
            1 / renewal
            + (0.35 * np.exp((z - 1) / lid_scale) + dry_strength * dry)
            * (8 / d) ** 0.65
            + floor_rate * np.exp(-z / 0.055)
        )
        diag = vol * loss + np.maximum(q, 0).sum(axis=1)
        np.add.at(diag, row, exch)
        matrix = (
            diags(diag, format="csc")
            + coo_matrix(
                (np.minimum(q[row, face], 0) - exch, (row, nb[row, face])),
                shape=(len(z), len(z)),
            ).tocsc()
        )
        n = spsolve(matrix, forcing)
        exit_flow = np.where(nb < 0, np.maximum(q, 0), 0).sum(axis=1)
        np.testing.assert_allclose(
            n @ (vol * loss + exit_flow), forcing.sum(), rtol=2e-9
        )
        if not np.isfinite(n).all() or n.min() < 0:
            raise ArithmeticError("invalid wet-bin inventory")
        exports.append(n @ exit_flow / vol.sum())
        field = n.reshape(nx, nz)
        responses.append([np.interp(0.0, xc, layer) for layer in field.T])
        counters.append(
            np.interp(
                0.65, zc, [np.interp(counter_x, xc, layer) for layer in field.T]
            )
        )
    return np.array(responses).T, np.array(counters), np.array(exports)


def mode_weights(params, edges):
    """Integrated number in two lognormal wet *source* modes per bin."""
    values = np.exp(params.reshape(2, 3))
    modes = []
    for number, center, log_width in values:
        cdf = ndtr(np.log(edges / center) / log_width)
        modes.append(number * np.diff(cdf))
    return np.asarray(modes)


def source_fit(obs, counter, inst):
    """Fit the visible source to the training bins at the counter only."""
    keep = inst.keep
    weight = np.sum(obs[keep])
    bounds = np.log(
        [[0.001, 0.28, 0.12, 0.001, 2.0, 0.12], [1e7, 3.5, 1.4, 1e7, 35.0, 1.4]]
    )

    def resid(p):
        counts = mode_weights(p, inst.edges).sum(axis=0) * counter
        return (counts[keep] - obs[keep]) / weight

    best = None
    for med in [4.5, 13.0]:
        initial = np.log(
            [max(5.0, weight / 2), 1.3, 0.5, max(10.0, weight * 2), med, 0.5]
        )
        trial = least_squares(resid, initial, bounds=bounds, max_nfev=130)
        if best is None or trial.cost < best.cost:
            best = trial
    return mode_weights(best.x, inst.edges)


def gate_signal(alpha, beta, heights):
    """Exact top-down two-way attenuation and return averaged over each gate."""
    dz = 1 / len(alpha)
    above = np.r_[np.cumsum(alpha[:0:-1])[::-1], 0.0] * dz
    top = np.arange(1, len(alpha) + 1)[:, None] * dz
    hi, lo = np.minimum(1, heights + 0.0075), np.maximum(0, heights - 0.0075)
    right = np.minimum(top, hi)
    width = np.maximum(0, right - np.maximum(top - dz, lo))
    optical_depth = 2 * alpha[:, None] * width
    avg = np.divide(
        -np.expm1(-optical_depth),
        optical_depth,
        out=np.ones_like(width),
        where=optical_depth > 0,
    )
    atten = np.exp(
        -2 * (above[:, None] + alpha[:, None] * np.maximum(top - right, 0))
    )
    return (beta[:, None] * atten * width * avg).sum(axis=0) / (hi - lo)


def errors(inst, spec, signals, train):
    """Return per-condition spectrum and lidar errors on the chosen split."""
    spectrum, lidar = [], []
    mask = inst.keep if train else ~inst.keep
    for i in range(4):
        m = inst.gates[i] if train else ~inst.gates[i]
        spectrum.append(
            np.abs(spec[i, mask] - inst.obs[i, mask]).sum()
            / inst.obs[i, mask].sum()
        )
        lidar.append(
            np.sqrt(np.mean((signals[i][m] - inst.lidar[i][m]) ** 2))
            / inst.lidar[i][m].mean()
        )
    return np.array(spectrum), np.array(lidar)


def paired_response(inst, row, nz, nodes, counter_x):
    """Interpolate background and entrained responses to the observed bins."""
    grid = chamber_grid(nz)
    base = model(row)
    centers = np.geomspace(inst.d[0], inst.d[-1], nodes)
    responses = []
    for entrained in (False, True):
        flow = base if entrained else replace(base, inflow=0.0)
        column, counter, export = wet_response(
            grid,
            flow,
            row["K"],
            row["tau"],
            row["renewal"],
            row["gradient"],
            row["lid"],
            row["strength"],
            centers,
            row["floor_rate"],
            counter_x,
        )

        def interpolate(values):
            return np.interp(np.log(inst.d), np.log(centers), values)

        responses.append(
            (
                np.stack([interpolate(v) for v in column]),
                interpolate(counter),
                interpolate(export),
            )
        )
    return responses


def compute(inst, row, nz, nodes, counter_x=0.0, frozen=None):
    """Solve wet transport and calibrate the modal sources and detector gain."""
    fields, counters, exports = zip(
        *paired_response(inst, row, nz, nodes, counter_x), strict=True
    )
    modes = (
        np.stack(
            [
                source_fit(obs, counters[i % 2], inst)
                for i, obs in enumerate(inst.obs)
            ]
        )
        if frozen is None
        else frozen[0]
    )
    local = modes * np.array([counters[i % 2] for i in range(4)])[:, None, :]
    optics = np.stack(
        [
            (fields[i % 2][None, :, :] * modes[i, :, None, :]) @ inst.areas
            for i in range(4)
        ]
    )

    def predict(params):
        scales = np.exp(params[:-1]).reshape(4, 2)
        count = (local * scales[:, :, None]).sum(axis=1)
        optical = (optics * scales[:, :, None, None]).sum(axis=1)
        signals = [
            np.exp(params[-1]) * gate_signal(*o.T, z)
            for o, z in zip(optical, inst.z, strict=True)
        ]
        return count, signals

    def residual(params):
        pred, light = predict(params)
        parts = []
        for i in range(4):
            m, g = inst.keep, inst.gates[i]
            # Relative RMS in number per size bin and return at each height.
            parts.extend(
                [
                    (pred[i, m] - inst.obs[i, m])
                    / np.linalg.norm(inst.obs[i, m]),
                    (light[i][g] - inst.lidar[i][g])
                    / np.linalg.norm(inst.lidar[i][g]),
                ]
            )
        return np.concatenate(parts)

    p0 = np.zeros(9)
    _, initial = predict(p0)
    amp_num = amp_den = 0.0
    for y, obs, g in zip(initial, inst.lidar, inst.gates, strict=True):
        scale = obs[g] @ obs[g]
        amp_num += y[g] @ obs[g] / scale
        amp_den += y[g] @ y[g] / scale
    p0[-1] = np.log(amp_num / amp_den)
    # Irreversible floor and outlet loss must fit inside the gross salt feed.
    # Other sinks return visible droplets to an unresolved seed reservoir.
    feed = np.repeat(np.array([25000.0, 200000.0]) * 0.002 / (60 * np.pi), 2)
    unit_export = np.stack([modes[i] @ exports[i % 2] for i in range(4)])

    def bounded_params(raw):
        logits = np.c_[raw[:-1].reshape(4, 2), np.zeros(4)]
        logits -= logits.max(axis=1, keepdims=True)
        fractions = np.exp(logits)
        fractions /= fractions.sum(axis=1, keepdims=True)
        return np.r_[
            np.log(feed[:, None] * fractions[:, :2] / unit_export).ravel(),
            raw[-1],
        ]

    if frozen is None:
        opt = least_squares(
            residual,
            p0,
            bounds=([-5.0] * 8 + [0.0], [5.0] * 8 + [30.0]),
            max_nfev=80,
        )
        if not opt.success:
            raise RuntimeError(opt.message)
        free = opt.x
        fractions = (
            np.exp(free[:-1].reshape(4, 2)) * unit_export / feed[:, None]
        )
        fractions /= np.maximum(
            1.0, fractions.sum(axis=1, keepdims=True) / 0.95
        )
        slack = 1 - fractions.sum(axis=1, keepdims=True)
        raw = np.r_[
            np.clip(np.log(fractions / slack), -24, 24).ravel(), free[-1]
        ]
        bounded = least_squares(
            lambda p: residual(bounded_params(p)),
            raw,
            bounds=([-25.0] * 8 + [0.0], [25.0] * 8 + [30.0]),
            max_nfev=150,
        )
        if not bounded.success:
            raise RuntimeError(bounded.message)
        params = bounded_params(bounded.x)
    else:
        params, free, p0 = frozen[1:]
    record = instrument_scores(
        inst, row, predict, unit_export, feed, p0, free, params
    )
    return record, predict(params), (modes, params, free, p0)


def instrument_scores(inst, row, predict, unit_export, feed, p0, free, params):
    """Score spectrum-only, unconstrained and feed-bounded calibrations."""
    record = dict(row)
    for method, par in [
        ("spectrum", p0),
        ("unbounded", free),
        ("joint", params),
    ]:
        pred, signals = predict(par)
        fraction = (np.exp(par[:-1].reshape(4, 2)) * unit_export).sum(
            axis=1
        ) / feed
        record.update(
            {
                f"{method}_{case}_export_over_feed": f
                for case, f in zip(CASES, fraction, strict=True)
            }
        )
        for status, train in [("fit", True), ("check", False)]:
            sp, li = errors(inst, pred, signals, train)
            for name, vals in [("size", sp), ("lidar", li)]:
                record[f"{method}_{status}_{name}"] = np.sqrt(np.mean(vals**2))
            record[f"{method}_{status}_both"] = np.sqrt(
                np.mean(np.r_[sp, li] ** 2)
            )
    return record


def extend_flow_search(inst, rows, scores, ks):
    """Rescreen mixing and roll speeds around the two joint fits per family."""
    seen = {tuple(r[k] for k in ks) for r in rows}
    for row in (
        scores.sort_values("joint_fit_both")
        .groupby("family")
        .head(2)[ks]
        .to_dict("records")
    ):
        speeds = [0.0] if row["family"] == "inlet only" else [0.015, 0.05, 0.12]
        for speed, k in product(speeds, [0.0001, 0.0005, 0.002]):
            case = dict(row, speed=speed, K=k)
            key = tuple(case[k] for k in ks)
            if key not in seen:
                seen.add(key)
                rows.append(compute(inst, case, 18, 12)[0])


def run(data, out):
    """Search candidates on the fit split and test them on finer grids."""
    inst = Instruments(data)
    fields = (
        pd.read_csv(out / "finalists.csv")
        .sort_values("train")
        .groupby("family", sort=False)
        .head(1)
    )
    rows = []
    keys = ["family", "speed", "length", "K", "tau", "width"]
    for field in fields[keys].to_dict("records"):
        for renewal, gradient, lid, strength, floor_rate in product(
            [15.0, 90.0], [0.0, 1.8], [0.025, 0.06], [0.5, 5.0], [0.0, 0.25]
        ):
            row = dict(
                field,
                renewal=renewal,
                gradient=gradient,
                lid=lid,
                strength=strength,
                floor_rate=floor_rate,
            )
            rows.append(compute(inst, row, 18, 12)[0])
    scores = pd.DataFrame(rows)
    # Rescan speed and mixing with both instruments.
    ks = keys + ["renewal", "gradient", "lid", "strength", "floor_rate"]
    extend_flow_search(inst, rows, scores, ks)
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "joint_screen.csv", index=False)
    selected = (
        scores.sort_values("joint_fit_both")
        .groupby("family", sort=False)
        .head(1)
    )
    selected = pd.concat(
        [
            selected,
            scores.nsmallest(1, "spectrum_fit_size"),
            scores.nsmallest(1, "joint_fit_lidar"),
        ]
    ).drop_duplicates(subset=ks)
    checks, profiles, spectra, sources = [], [], [], []
    for idx, row in enumerate(selected[ks].to_dict("records")):
        _, _, calib = compute(inst, row, 32, 22)
        for nz, nodes, offset in [(32, 22, 0.0), (48, 36, 0.0), (48, 36, 0.15)]:
            stats, (pred, signal), _ = compute(
                inst, row, nz, nodes, offset, calib
            )
            checks.append(
                dict(stats, idx=idx, nz=nz, nodes=nodes, counter_x=offset)
            )
            if nz != 48 or offset != 0:
                continue
            for i, case in enumerate(CASES):
                spectra.extend(
                    dict(
                        idx=idx,
                        case=case,
                        diameter_um=d,
                        fit=bool(mask),
                        observed_cm3=o,
                        predicted_cm3=p,
                    )
                    for d, mask, o, p in zip(
                        inst.d, inst.keep, inst.obs[i], pred[i], strict=True
                    )
                )
                profiles.extend(
                    dict(
                        idx=idx,
                        case=case,
                        height_m=z,
                        fit=bool(mask),
                        observed_m2=o,
                        predicted_m2=p,
                    )
                    for z, mask, o, p in zip(
                        inst.z[i],
                        inst.gates[i],
                        inst.lidar[i],
                        signal[i],
                        strict=True,
                    )
                )
                injection = (
                    np.exp(calib[1][2 * i : 2 * i + 2])
                    @ calib[0][i]
                    / row["renewal"]
                )
                sources.extend(
                    dict(
                        idx=idx,
                        case=case,
                        diameter_um=d,
                        effective_source_cm3_s=v,
                        gain=np.exp(calib[1][-1]),
                    )
                    for d, v in zip(inst.d, injection, strict=True)
                )
    for name, records in [
        ("refinement", checks),
        ("profiles", profiles),
        ("spectra", spectra),
        ("sources", sources),
    ]:
        pd.DataFrame(records).to_csv(out / f"joint_{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=WORK)
    args = parser.parse_args()
    run(args.data, args.out)
