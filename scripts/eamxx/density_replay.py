"""Replay a passive CASS release at increasing particle densities."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from particula.coupling.eamxx_split import (
    advance_positions,
    cell_ids,
    mix_positions,
    release,
)

SEEDS = (11, 29, 47, 83)
# Per occupied EAMxx cell, use h x h horizontal sites and z pressure sites.
LAYOUTS = ((2, 2), (4, 2), (8, 2), (8, 4), (12, 4), (12, 8))
STEPS = 31


def case_name(horizontal, vertical, seed):
    """Distinguish the two refinement directions and the stochastic stream."""
    return f"h{horizontal}-z{vertical}-seed{seed}"


def replay(task):
    """Advance one member and verify available live trajectories."""
    root, baseline, output, h, z, seed = task
    name = case_name(h, z, seed)
    frames = sorted((root / "state-live").glob("split-*.npz"))
    if len(frames) != STEPS:
        raise ValueError("expected 31 live exchanges")
    reference = None
    if (h, z) == (4, 2):
        reference = baseline / f"state-mix-{seed}"
    elif (h, z, seed) == (8, 2, 11):
        reference = root / "state-live"
    inventories = []
    previous = None
    for i, path in enumerate(frames):
        with np.load(path) as f:
            stamp = str(f["timestamp"])
            dt = float(f["dt"])
            if stamp != f"2000-07-24-{61200 + 100 * i}" or dt != 100:
                raise ValueError("unexpected exchange clock")
            np.testing.assert_array_equal(f["config"][:4], [0, 8, 1e8, 25])
            if (
                str(f["feedback"]) != "off"
                or int(f["vertical_mixing_seed"]) != 11
            ):
                raise ValueError("expected the passive seeded live control")
            pm, velocity, interfaces = (
                f["pressure"],
                f["velocity"],
                f["interfaces"],
            )
            if previous is None:
                position, count, _ = release(interfaces, f["air"], 1e8, h, z)
                initial = count.sum()
            else:
                position = advance_positions(
                    position, previous, (pm, velocity), dt, 25
                )
                mix_positions(
                    position,
                    pm,
                    interfaces,
                    f["pressure_diffusivity"],
                    dt,
                    seed,
                    stamp,
                )
            cells = cell_ids(position, interfaces)
            inventory = np.bincount(
                cells, weights=count, minlength=pm.size
            ).reshape(pm.shape)
            np.testing.assert_allclose(
                inventory.sum(), initial, rtol=1e-14, atol=0
            )
            inventories.append(inventory)
            if reference is not None:
                with np.load(reference / path.name) as live:
                    for recorded, result in (
                        ("position", position),
                        ("cells", cells),
                        ("count", count),
                        ("velocity", velocity),
                    ):
                        np.testing.assert_array_equal(live[recorded], result)
            previous = (pm, velocity)
    result = output / f"{name}.npz"
    with result.with_suffix(".partial").open("wb") as out:
        np.savez_compressed(
            out,
            inventory=inventories,
            particles=count.size,
            layout=(h, z),
            seed=seed,
            live_steps=STEPS if reference else 0,
        )
    result.with_suffix(".partial").replace(result)
    return name


def main():
    """Save extensive time-by-cell inventories for the density comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("root", "baseline", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = [
        (args.root, args.baseline, args.output, h, z, seed)
        for h, z in LAYOUTS
        for seed in SEEDS
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(replay, tasks):
            print(name, flush=True)


if __name__ == "__main__":
    main()
