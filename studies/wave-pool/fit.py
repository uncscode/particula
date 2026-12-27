"""Refit the plume kernels, check numerical transfer and report downwind changes."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis import GRADIENTS, RADII, design, laws, score, transport


def load(path):
    """Materialize each compressed block once."""
    with np.load(path) as data:
        return data["air"], data["dep"]


def candidates(bands):
    """Match the historical grid order, then test uniform airborne spray."""
    for name, composition, offset in laws():
        yield name, composition, offset, 0.10
    if bands:
        for fraction in np.arange(0.034, 0.05601, 0.00025):
            for error in (0.10, 0.125, 0.15, 0.175, 0.20):
                yield f"uniform-{error}", np.full(31, fraction), 0.0, error


def fit_case(air, flux, replays, bands, splash, splits):
    """Choose a common launch scale. Keep replay spectra frozen."""
    best = {}
    for h, (a, d) in enumerate(zip(air, flux)):
        system = design(a, d, bands, splash)
        checks = [design(x[h], y[h], bands, splash) for x, y in replays]
        for name, composition, offset, error in candidates(bands):
            if splash != 0.0351 and bands and not name.startswith("uniform"):
                continue
            cost, w = score(system, composition, offset, splash, error)
            if cost >= 9.5:
                continue
            is_split = (
                bands
                and splash == 0.0351
                and len(checks) == 2
                and name in ("interval", "tail")
            )
            improve = name not in best or cost < best[name][0]
            if not improve and not is_split:
                continue
            retained = [
                score(other, composition, offset, splash, error, w)[0] < 9.5
                for other in checks
            ]
            if is_split and all(retained):
                salt = w[:-1] * a[:, 1]
                fine = RADII <= 5e-6

                def share(mask):
                    """Compute a mass-weighted airborne fraction."""
                    return (salt[mask] @ composition[mask]) / salt[mask].sum()

                splits.append(100 * (share(~fine) - share(fine)))
            if improve:
                best[name] = cost, h, w, composition, retained
    return best


def run(folder):
    """Compare training counts, matched replays and layer-depth scenarios."""
    hits = defaultdict(int)
    changes = defaultdict(list)
    splits = []
    for beta in GRADIENTS:
        air, flux = load(folder / f"main_{beta}.npz")
        for start in range(0, 64, 8):
            runs = []
            for prefix in ("seed", "fine"):
                if prefix == "fine" and start >= 24:
                    continue
                if prefix == "seed" and beta == ".75" and start == 56:
                    continue
                runs.append(load(folder / f"{prefix}_{beta}_{start // 8}.npz"))
            for j in range(8):
                a, d = air[start + j], flux[start + j]
                for bands, splash in [
                    (False, 0.0),
                    (False, 0.0351),
                    (True, 0.0351),
                    (True, 0.0344),
                    (True, 0.036),
                ]:
                    checks = (
                        [(x[j], y[j]) for x, y in runs]
                        if bands and splash == 0.0351
                        else []
                    )
                    best = fit_case(a, d, checks, bands, splash, splits)
                    for key, (_, h, w, f, retained) in best.items():
                        hits[bands, splash, key, "fit"] += 1
                        if not bands or splash != 0.0351:
                            continue
                        if retained and retained[0]:
                            hits[bands, splash, key, "seed"] += 1
                        if len(retained) == 2:
                            hits[bands, splash, key, "fine subset"] += 1
                            hits[bands, splash, key, "fine"] += int(
                                retained[1]
                            )
                            hits[bands, splash, key, "both"] += int(
                                all(retained)
                            )
                        if key.startswith("uniform"):
                            continue
                        for depth in (10, 50, 200):
                            changes[key, depth].append(
                                transport(a[h, :, 1], d[h, :, 1], w, f, depth)
                            )
            print("Completed", beta, start + 8, flush=True)
    for key, count in sorted(hits.items()):
        print(key, count)
    for key, values in sorted(changes.items()):
        change, loss = np.array(values).T
        print(
            key,
            len(change),
            np.quantile(change, [0.1, 0.5, 0.9]),
            np.median(loss),
        )
    print(
        "Split count and median (percentage points)",
        len(splits),
        np.median(splits),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
