"""Regenerate the embedded frame data for the polluted Π Chamber overview."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fit import DATA, chamber_grid, model, tracer
from joint import (
    CASES,
    Instruments,
    gate_signal,
    get_particle_settling_velocity_via_system_state,
)
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu, spsolve
from scripts.pi_chamber_lidar.data import DOWNLOADS, FIGURE_DATA, member
from water import calibrate


def arr(v, n=3):
    """Round plotted values before encoding the browser payload."""
    return np.round(v, n).tolist()


def settling(d):
    """Terminal fall speed in m/s for wet diameters in µm."""
    return get_particle_settling_velocity_via_system_state(
        np.asarray(d) * 0.5e-6, 998.2, 293.15, 101325.0
    )


def fit_endpoints(inst, counter_x, nz, nodes):
    """Refit the published offset case and check its reserved errors."""
    inst = Instruments(DATA)
    r = (
        pd.read_csv(member(FIGURE_DATA, "water_refinement.csv"))
        .query("family == 'central updraft' and speed == 0.05 and nz == 32")
        .iloc[0]
    )
    water = (
        pd.read_csv(member(DATA, "observations/microphysics.csv"))
        .set_index("case")
        .loc[list(CASES), "liquid_water_mg_m3"]
        .to_numpy()
    )
    _, params, _, _ = calibrate(
        inst, water, r.to_dict(), 32, 22, counter_x=counter_x
    )
    stats, _, reference, profiles = calibrate(
        inst, water, r.to_dict(), nz, nodes, params, counter_x
    )
    saved = (
        pd.read_csv(member(FIGURE_DATA, "counter_placement.csv"))
        .query("idx==@r.idx and counter_x_m==@counter_x")
        .iloc[0]
    )
    np.testing.assert_allclose(
        [stats["joint_check_size"], stats["joint_check_lidar"]],
        [saved.reserved_size_error, saved.reserved_lidar_error],
        rtol=2e-5,
    )
    supply, gain = params[0][2:], params[1]
    return r, supply, gain, reference, profiles


def dry_history(dt, protocols, vol, dry_steady, solvers, inlet):
    """Advance the inlet tracer and blend the two fitted wet supplies."""
    substeps = round(1 / dt)
    mass = vol / dt
    dry_hist = {}
    blend = {}
    for key, stop in protocols.items():
        c = np.zeros((180 * substeps + 1, len(vol)))
        for k in range(1, len(c)):
            active = int((k - 1) * dt < stop)
            c[k] = solvers[active].solve(mass * c[k - 1] + inlet[active])
        if not (c.min() >= 0 and c.max() <= 1):
            raise ValueError("Dry-air tracer concentration outside [0, 1]")
        dry_hist[key] = c
        # Total dry-air inventory controls the wet supply interpolation.
        blend[key] = np.clip((c @ vol) / (dry_steady @ vol), 0, 1)
    maximum = np.maximum.reduce(
        [dry_steady, *[c.max(axis=0) for c in dry_hist.values()]]
    )
    return dry_hist, blend, maximum


def transport(dt, protocols, grid, r, size, counter_x, counter_z):
    """Advance the wet populations and sample the beam and counter."""
    on = model(r)
    flows = [replace(on, inflow=0), on]
    nz = grid.shape[2]
    nodes = len(size)
    vol = grid.volume
    z = grid.centers[:, 2]
    xc, zc = [np.unique(grid.centers[:, axis]) for axis in (0, 2)]
    q_air = [f.face_rates(grid) for f in flows]
    nb = grid.neighbors
    ir, side = np.where(nb >= 0)
    exchange = r.K * vol[ir] / grid.spacing[side // 2] ** 2
    wet = np.exp(r.gradient * (z - 0.5))
    source = wet / wet.mean() * vol / r.renewal
    substeps = round(1 / dt)
    times = np.arange(181)

    def operator(q, loss):
        diagonal = vol * loss + np.maximum(q, 0).sum(axis=1)
        np.add.at(diagonal, ir, exchange)
        return (
            diags(diagonal, format="csc")
            + coo_matrix(
                (np.minimum(q[ir, side], 0) - exchange, (ir, nb[ir, side])),
                shape=(len(z), len(z)),
            ).tocsc()
        )

    def at_counter(field):
        # Linear interpolation in x and z, matching joint.wet_response.
        xi, zi = np.searchsorted(xc, counter_x), np.searchsorted(zc, counter_z)
        fx = (counter_x - xc[xi - 1]) / (xc[xi] - xc[xi - 1])
        fz = (counter_z - zc[zi - 1]) / (zc[zi] - zc[zi - 1])
        return (1 - fz) * (
            (1 - fx) * field[xi - 1, zi - 1] + fx * field[xi, zi - 1]
        ) + fz * ((1 - fx) * field[xi - 1, zi] + fx * field[xi, zi])

    def sample(state):
        field = state.reshape(2 * nz, nz, -1)
        beam = field[nz - 1 : nz + 1].mean(axis=0)
        return np.vstack([beam, at_counter(field)]).T

    mass = vol / dt
    mass_matrix = diags(mass, format="csc")
    dry_steady = tracer(grid, on, r.K, r.tau).ravel()
    solvers = [splu(operator(q, 1 / r.tau) + mass_matrix) for q in q_air]
    inlet = [-np.where(nb < 0, np.minimum(q, 0), 0).sum(axis=1) for q in q_air]
    dry_hist, blend, maximum = dry_history(
        dt, protocols, vol, dry_steady, solvers, inlet
    )
    columns = {k: np.empty((len(times), 2, nz + 1, nodes)) for k in protocols}
    limits = np.empty((2, nz + 1, nodes))
    for j, (d, slip) in enumerate(zip(size, settling(size), strict=True)):
        loc = (8 / d) ** 0.65
        loss = (
            1 / r.renewal
            + 0.35 * np.exp((z - 1) / r.lid) * loc
            + r.floor_rate * np.exp(-z / 0.055)
        )
        sensitivity = r.strength * loc
        ops = []
        for q in q_air:
            rates = q.copy()
            rates[:, 4] += slip * vol / grid.spacing[2]
            rates[:, 5] -= slip * vol / grid.spacing[2]
            ops.append(operator(rates, loss))
        bg = spsolve(ops[0], source)
        end = spsolve(ops[1] + diags(vol * dry_steady * sensitivity), source)
        limits[:, :, j] = sample(np.stack([bg, end], axis=1))
        # Bound deactivation implicitly and correct it explicitly so both
        # steady equilibria are preserved.
        bound = diags(vol * maximum * sensitivity, format="csc")
        step = [splu(op + mass_matrix + bound) for op in ops]
        for key, stop in protocols.items():
            state = np.stack([bg, np.zeros_like(bg)], axis=1)
            columns[key][0, :, :, j] = sample(state)
            for k in range(1, len(dry_hist[key])):
                active = int((k - 1) * dt < stop)
                correct = mass + vol * sensitivity * (
                    maximum - dry_hist[key][k]
                )
                w = blend[key][k]
                state = step[active].solve(
                    correct[:, None] * state + source[:, None] * [1 - w, w]
                )
                if k % substeps == 0:
                    columns[key][k // substeps, :, :, j] = sample(state)

    return limits, columns, flows, q_air


def map_flow(f, q, grid):
    """Trace air streamlines and recover the velocity for particle paths."""
    nz = grid.shape[2]
    vol = grid.volume
    xc, zc = [np.unique(grid.centers[:, axis]) for axis in (0, 2)]
    axis = np.linspace(0, 1, 151)
    xx, zz = np.meshgrid(axis, axis)
    psi = f.streamfunction(xx, zz)
    contour = plt.contour(
        axis, axis, psi, levels=np.linspace(psi.min(), psi.max(), 16)[1:-1]
    )
    lines = [
        arr(s[::2], 4) for group in contour.allsegs for s in group if len(s) > 5
    ]
    plt.close()
    vel = np.column_stack(
        [
            (q[:, 2 * i + 1] - q[:, 2 * i]) * grid.spacing[i] / (2 * vol)
            for i in (0, 2)
        ]
    )
    wind = RegularGridInterpolator(
        (xc, zc),
        vel.reshape(2 * nz, nz, 2),
        bounds_error=False,
        fill_value=None,
    )
    arrows = []
    for pos in [
        [0.16, 0.52],
        [0.48, 0.88],
        [0.87, 0.46],
        [0.46, 0.14],
        [0.65, 0.67],
        [0.32, 0.35],
    ]:
        v = wind(pos)[0]
        arrows.append([*pos, *(v / np.linalg.norm(v))])
    return wind, dict(lines=lines, arrows=arrows)


def tracks(stop, winds, times):
    """Integrate three settling drops and six air markers across the pulse."""
    starts = [
        [0.18, 0.30],
        [0.50, 0.78],
        [0.76, 0.48],
        [0.23, 0.55],
        [0.7, 0.72],
        [0.5, 0.19],
        [0.37, 0.60],
        [0.82, 0.58],
        [0.26, 0.35],
    ]
    result = []
    for initial, slip in zip(
        starts, [*settling([4, 8, 14]), *([0] * 6)], strict=True
    ):
        positions = [initial]
        for a, b, active in [
            (0, min(180, stop), 1),
            (min(180, stop), 180, 0),
        ]:
            if a == b:
                continue
            sol = solve_ivp(
                lambda t, y, wind, v: wind(y)[0] - [0, v],
                (a, b),
                positions[-1],
                args=(winds[active], slip),
                t_eval=times[a + 1 : b + 1],
                rtol=1e-8,
                atol=1e-9,
                max_step=0.5,
            )
            positions.extend(sol.y.T)
        if not (np.min(positions) >= 0 and np.max(positions) <= 1):
            raise ValueError("Particle path left the plotted chamber section")
        result.append(arr(positions, 5))
    return result[:3], result[3:]


def simulate(dt):
    """Calculate the counter spectrum, lidar return and droplet trajectories."""
    inst = Instruments(DATA)
    counter_x, counter_z = 0.135, 0.65
    nz, nodes = 48, 36
    r, supply, gain, reference, profiles = fit_endpoints(
        inst, counter_x, nz, nodes
    )
    protocols = {"pulse": 60, "continuous": 181}
    times = np.arange(181)
    grid = chamber_grid(nz)
    size = np.geomspace(inst.d[0], inst.d[-1], nodes)
    limits, columns, flows, q_air = transport(
        dt, protocols, grid, r, size, counter_x, counter_z
    )
    common = np.intersect1d(inst.z[2], inst.z[3])
    gates = common[(common >= 0.30 - 1e-10) & (common <= 0.70 + 1e-10)]
    np.testing.assert_equal(len(gates), 27)

    def interpolate(values):
        return np.apply_along_axis(
            lambda x: np.interp(np.log(inst.d), np.log(size), x), -1, values
        )

    def instruments(field):
        alpha, beta = (field[:-1] @ inst.areas).T
        return field[-1], gain * gate_signal(alpha, beta, gates).mean()

    observed = []
    for i in range(2):
        counts, signal = instruments(interpolate(limits[i]) * supply[i])
        keep = np.isin(inst.z[i + 2], gates)
        np.testing.assert_allclose(
            counts, reference[i + 2], rtol=1e-9, atol=1e-12
        )
        np.testing.assert_allclose(
            signal, profiles[i + 2][keep].mean(), rtol=1e-9
        )
        observed.append(inst.lidar[i + 2][keep].mean())

    winds, maps = zip(
        *(map_flow(f, q, grid) for f, q in zip(flows, q_air, strict=True)),
        strict=True,
    )

    width = np.diff(np.log10(inst.edges))
    data = dict(
        d=arr(inst.d, 5),
        obs=arr(inst.obs[2:] / width),
        measured=arr(observed),
        maps=maps,
        counterX=counter_x,
        runs={},
    )
    for key, stop in protocols.items():
        spectra, light = [], []
        for frame in columns[key]:
            field = (interpolate(frame) * supply[:, None, :]).sum(axis=0)
            if not field.min() >= 0:
                raise ValueError("Negative wet-droplet concentration")
            counts, signal = instruments(field)
            spectra.append(counts / width)
            light.append(signal)
        paths, marks = tracks(stop, winds, times)
        data["runs"][key] = dict(
            spectra=arr(spectra),
            lidar=arr(light),
            tracks=paths,
            air_marks=marks,
            stop=stop,
        )
    np.testing.assert_equal(
        data["runs"]["pulse"]["spectra"][:61],
        data["runs"]["continuous"]["spectra"][:61],
    )
    np.testing.assert_equal(
        data["runs"]["pulse"]["lidar"][:61],
        data["runs"]["continuous"]["lidar"][:61],
    )
    np.testing.assert_array_less(
        data["runs"]["continuous"]["lidar"][-1],
        data["runs"]["pulse"]["lidar"][-1],
    )
    return data


if __name__ == "__main__":
    figure = DOWNLOADS / "flow-animation" / "index.html"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=figure)
    parser.add_argument(
        "--step",
        type=float,
        default=0.5,
        help="Integration step (s), an integer subdivision of one second",
    )
    args = parser.parse_args()
    if not (0 < args.step <= 1) or not np.isclose(
        round(1 / args.step) * args.step, 1
    ):
        parser.error("--step must divide one second into equal steps")
    html = figure.read_text()
    opening = '<script id="simulation" type="application/json">'
    before, marker, tail = html.partition(opening)
    _, close, after = tail.partition("</script>")
    if not marker or not close:
        raise ValueError(
            "Cannot locate the animation data in the published figure"
        )
    payload = json.dumps(
        simulate(args.step), separators=(",", ":"), allow_nan=False
    )
    args.output.write_text(before + marker + payload + close + after)
