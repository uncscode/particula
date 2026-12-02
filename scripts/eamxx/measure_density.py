"""Measure CASS particle-density convergence in cells and liquid cloud."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scripts.eamxx.density_replay import LAYOUTS, SEEDS, STEPS, case_name
from scripts.eamxx.transport_accuracy import (
    DOMAIN,
    GRAVITY,
    NHOST,
    read_frames,
    total,
)


def reference_fields(root, baseline):
    """Align native signed tracer and end-of-step clouds with the traced run."""
    from scripts.eamxx.measure import model

    frames = read_frames(baseline / "state-native-mixed", signed_native=True)
    native = np.stack([total(f)[..., 0] for f in frames])
    clouds = []
    for folder, name in ((baseline, "native-mixed"), (root, "live")):
        with model(folder, name) as history:
            expected = 100 * np.arange(1, STEPS + 1)
            np.testing.assert_allclose(
                history["time"][1:] * 86400, expected, atol=1e-7, rtol=0
            )
            xy = np.meshgrid(
                (np.arange(NHOST) + 0.5) * DOMAIN / NHOST,
                (np.arange(NHOST) + 0.5) * DOMAIN / NHOST,
                indexing="ij",
            )
            x, y = history["lon"][:], history["lat"][:]
            order = np.lexsort((y, x))
            np.testing.assert_array_equal(
                [x[order], y[order]], [g.ravel() for g in xy]
            )
            clouds.append(
                history["cldfrac_liq"][1:][:, order].reshape(native.shape)
            )
    np.testing.assert_array_equal(*clouds)
    cloud = clouds[0].astype(float)
    if not np.isfinite(cloud).all() or np.any((cloud < 0) | (cloud > 1)):
        raise ValueError("nonphysical cloud fraction")
    for i, f in enumerate(frames):
        with np.load(
            root / "state-live" / f"split-2000-07-24-{61200 + 100 * i}.npz"
        ) as run:
            np.testing.assert_array_equal(run["velocity"][..., :2], f["winds"])
            np.testing.assert_array_equal(run["pressure"], f["pressure"])
            np.testing.assert_allclose(
                run["air"],
                f["dp"] * ((DOMAIN / NHOST) ** 2 / GRAVITY),
                rtol=2e-15,
                atol=0,
            )
    return native, cloud


def integrate_weights(cloud):
    """Weight cloud fractions for a time mean over equal intervals."""
    weights = np.ones(len(cloud))
    weights[[0, -1]] = 0.5
    return cloud * (weights / weights.sum())[:, None, None, None]


def differences(a, b, weight, *, symmetric=False):
    """Use extensive counts and normalize by the indicated reference field."""
    delta = a - b
    reference = (a + b) / 2 if symmetric else b
    denom = reference[-1].sum()
    exposure = (weight * reference).sum()
    if min(denom, exposure) <= 0:
        raise ValueError("reference needs positive domain and cloud exposure")
    return dict(
        cell_l1=float(abs(delta[-1]).sum() / denom),
        column_l1=float(abs(delta[-1].sum(axis=2)).sum() / denom),
        profile_l1=float(abs(delta[-1].sum(axis=(0, 1))).sum() / denom),
        cloud_cell_time_l1=float((weight * abs(delta)).sum() / exposure),
        cloud_time_signed_bias=float((weight * delta).sum() / exposure),
    )


def independent_squared_bias(deltas, reference, weight):
    """Cross independent seeds to estimate the squared systematic difference."""
    norm = np.sum(reference**2 * weight)
    return float(
        np.mean(
            [np.sum(a * b * weight) / norm for a, b in combinations(deltas, 2)]
        )
    )


def measure(root, baseline, output):
    """Compare ensembles, individual members and successive refinements."""
    native, cloud = reference_fields(root, baseline)
    w = integrate_weights(cloud)
    release = native[0].sum()
    previous = None
    rows = []
    for h, z in LAYOUTS:
        members, replay_steps = [], []
        for seed in SEEDS:
            with np.load(output / (case_name(h, z, seed) + ".npz")) as f:
                np.testing.assert_equal(int(f["seed"]), seed)
                np.testing.assert_array_equal(f["layout"], [h, z])
                number = f["inventory"]
                np.testing.assert_allclose(
                    number[0], native[0], rtol=2e-13, atol=0
                )
                np.testing.assert_allclose(
                    number.sum(axis=(1, 2, 3)), release, rtol=2e-14, atol=0
                )
                if not np.isfinite(number).all() or np.any(number < 0):
                    raise ValueError("invalid particle inventory")
                particles = int(f["particles"])
                np.testing.assert_equal(
                    particles, np.count_nonzero(native[0]) * h * h * z
                )
                replay_steps.append(int(f["live_steps"]))
                members.append(number)
        members = np.stack(members)
        mean = members.mean(axis=0)
        member_exposure = (w * members).sum(axis=(1, 2, 3, 4)) / release
        scatter = [
            differences(a, b, w, symmetric=True)
            for a, b in combinations(members, 2)
        ]
        row = dict(
            layout=[h, h, z],
            particles=particles,
            seeds=list(SEEDS),
            exact_live_steps=replay_steps,
            native=differences(mean, native, w),
            member_native=[differences(a, native, w) for a in members],
            exposure_fraction_by_seed=member_exposure.tolist(),
            exposure_fraction_ensemble_se=float(
                member_exposure.std(ddof=1) / np.sqrt(len(SEEDS))
            ),
            seed_pair_cell_l1=float(np.mean([a["cell_l1"] for a in scatter])),
            seed_pair_cloud_l1=float(
                np.mean([a["cloud_cell_time_l1"] for a in scatter])
            ),
            final_cell_squared_bias=independent_squared_bias(
                members[:, -1] - native[-1], native[-1], 1.0
            ),
            cloud_exposure_series_fraction=(
                (cloud * mean).sum(axis=(1, 2, 3)) / release
            ).tolist(),
        )
        if previous is not None:
            row["change_from_coarser"] = differences(
                mean, previous.mean(axis=0), w
            )
            # Paired between layouts, independent across seeds.
            row["cell_layout_change_squared"] = independent_squared_bias(
                members[:, -1] - previous[:, -1],
                previous[:, -1].mean(axis=0),
                1.0,
            )
        previous = members
        rows.append(row)
    return dict(
        seconds_since_release=(100 * np.arange(STEPS)).tolist(),
        represented_number=release,
        cloud_fraction_max=float(cloud.max()),
        native_time_mean_exposure_fraction=float((w * native).sum() / release),
        native_exposure_series_fraction=(
            (native * cloud).sum(axis=(1, 2, 3)) / release
        ).tolist(),
        native_final_number_relative_change=float(
            native[-1].sum() / release - 1
        ),
        layouts=rows,
    )


def main():
    """Emit checked, compact metrics suitable for plotting."""
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "baseline", "replays"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            measure(args.root, args.baseline, args.replays),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
