"""Test within-cell aerosol placement and horizontal motion on CASS forcing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from particula.coupling.eamxx_split import (
    LENGTH,
    advance_positions,
    cell_ids,
    mix_positions,
    release,
)
from scripts.eamxx.density_replay import SEEDS, STEPS, case_name

PLACEMENTS = ("uniform", "gaussian", "limited", "central_half")


def limited_slope(q, axis):
    """Monotone centered-cell slope in mixing ratio per cell width."""
    a = q - np.roll(q, 1, axis)
    b = np.roll(q, -1, axis) - q
    return np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)


def placement_weights(p, w, cells, air):
    """Reweight the same quadrature points, holding each parent total fixed."""
    shape = air.shape
    dx = LENGTH / np.array(shape[:2])
    offset = (p[:, :2] / dx) % 1 - 0.5
    local = np.unravel_index(cells, shape)
    target = np.bincount(cells, weights=w, minlength=air.size)
    q = target.reshape(shape) / air
    # Positive, piecewise linear reconstruction of parent mixing ratios.
    linear = q[local] + sum(
        offset[:, i] * limited_slope(q, i)[local] for i in (0, 1)
    )
    x = (p[:, 0] - 45000 + LENGTH / 2) % LENGTH - LENGTH / 2
    y = p[:, 1] - 25000
    profiles = [
        np.exp(-(x * x + y * y) / (2 * 6000**2)),
        linear,
        np.all(abs(offset) < 0.25, axis=1),
    ]
    result = [w]
    for profile in profiles:
        weighted = w * profile
        sums = np.bincount(cells, weights=weighted, minlength=air.size)
        if np.any(weighted < 0) or np.any(sums[cells] <= 0):
            raise ValueError("invalid within-cell release")
        adjusted = weighted * (target[cells] / sums[cells])
        np.testing.assert_allclose(
            np.bincount(cells, weights=adjusted, minlength=air.size),
            target,
            rtol=2e-13,
            atol=0,
        )
        result.append(adjusted)
    return result


def replay(task):
    """Track source-to-destination column amounts and 3D cell inventories."""
    root, out, seed = task
    previous = None
    all_number, all_routes = [], []
    paths = sorted((root / "state-live").glob("split-*.npz"))
    if len(paths) != STEPS:
        raise ValueError("incomplete CASS forcing")
    for i, path in enumerate(paths):
        with np.load(path) as f:
            stamp = str(f["timestamp"])
            dt = float(f["dt"])
            if stamp != f"2000-07-24-{61200 + 100 * i}" or dt != 100:
                raise ValueError("invalid forcing clock")
            pm, vel, edges = f["pressure"], f["velocity"], f["interfaces"]
            nx, ny, nz = pm.shape
            if seed is None:
                vel[..., 2] = 0
            if previous is None:
                p, w, _ = release(edges, f["air"], 1e8, 12, 4)
                cells = cell_ids(p, edges)
                origins, labels = np.unique(cells // nz, return_inverse=True)
                weights = placement_weights(p, w, cells, f["air"])
                if seed is None:
                    weights = weights[:1]
                initial = w.sum()
                p0 = p[:, 2].copy()
            else:
                p = advance_positions(p, previous, (pm, vel), dt, 25.0)
                if seed is not None:
                    mix_positions(
                        p, pm, edges, f["pressure_diffusivity"], dt, seed, stamp
                    )
                else:
                    np.testing.assert_array_equal(p[:, 2], p0)
                cells = cell_ids(p, edges)
            routes = labels * nx * ny + cells // nz
            number = np.stack(
                [
                    np.bincount(cells, weights=v, minlength=pm.size).reshape(
                        pm.shape
                    )
                    for v in weights
                ]
            )
            transfers = np.stack(
                [
                    np.bincount(
                        routes, weights=v, minlength=len(origins) * nx * ny
                    ).reshape(len(origins), nx, ny)
                    for v in weights
                ]
            )
            np.testing.assert_allclose(
                number.sum(axis=(1, 2, 3)), initial, rtol=2e-14
            )
            np.testing.assert_allclose(
                number.sum(axis=3), transfers.sum(axis=1), rtol=2e-13, atol=0
            )
            all_number.append(number)
            all_routes.append(transfers)
            previous = (pm, vel)
    if seed is not None:
        with np.load(
            root / "replays" / (case_name(12, 4, seed) + ".npz")
        ) as old:
            np.testing.assert_array_equal(
                np.array(all_number)[:, 0], old["inventory"]
            )
    name = f"seed-{seed}" if seed is not None else "fixed-pressure"
    np.savez_compressed(
        out / f"{name}.npz",
        number=all_number,
        routes=all_routes,
        origins=origins,
    )
    return name


def main():
    """Run four paired trajectory sets and a fixed-pressure control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(
            replay, [(args.root, args.output, s) for s in (*SEEDS, None)]
        ):
            print(result, flush=True)


if __name__ == "__main__":
    main()
