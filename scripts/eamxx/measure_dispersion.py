"""Measure the SHOC-driven particle ensemble against native scalar transport."""

import argparse
import json
from pathlib import Path

import numpy as np
from scripts.eamxx.dispersion_columns import gradient_plume, puff, well_mixed
from scripts.eamxx.measure_split import (
    active_budget,
    check_feedback,
    inventory,
    snapshot,
)
from scripts.eamxx.transport_accuracy import read_frames, total

SEEDS = (11, 29, 47, 83)


def profile_error(number, native_profile):
    """Return number-weighted layer L1 relative to native domain number."""
    return float(
        abs(number.sum(axis=(0, 1)) - native_profile).sum()
        / native_profile.sum()
    )


def compare(root):
    """Match release, forcing and inventory at every passive exchange."""
    frames = read_frames(root / "state-native-mixed", signed_native=True)
    first = snapshot(root, "dense", 0)
    represented = first["count"].sum()
    series = []
    for i, frame in enumerate(frames):
        native = total(frame)[..., 0]
        control = snapshot(root, "dense", i)
        np.testing.assert_array_equal(
            control["velocity"][..., :2], frame["winds"]
        )
        if i == 0:
            np.testing.assert_allclose(
                inventory(control)[0], native, rtol=1e-14, atol=0
            )
        unmixed = inventory(control)[0]
        members = []
        for seed in SEEDS:
            state = snapshot(root, f"mix-{seed}", i)
            np.testing.assert_equal(int(state["vertical_mixing_seed"]), seed)
            for key in ("velocity", "pressure", "air", "gas_in", "gas_out"):
                np.testing.assert_array_equal(state[key], control[key])
            for key in ("count", "mass"):
                np.testing.assert_array_equal(state[key], first[key])
            if i == 0:
                np.testing.assert_array_equal(
                    state["position"], first["position"]
                )
            number, _ = inventory(state)
            np.testing.assert_allclose(number.sum(), represented, rtol=1e-14)
            members.append(number)
        mean = np.mean(members, axis=0)
        native_profile = native.sum(axis=(0, 1))
        denom = native.sum()

        series.append(
            dict(
                seconds=i * 100,
                unmixed=profile_error(unmixed, native_profile),
                ensemble_mean=profile_error(mean, native_profile),
                per_seed=[profile_error(a, native_profile) for a in members],
            )
        )
    if series[-1]["ensemble_mean"] >= series[-1]["unmixed"]:
        raise AssertionError(
            "ensemble failed to improve final native-profile agreement"
        )
    return dict(
        seeds=SEEDS,
        particles_per_seed=len(first["mass"]),
        profile_relative_l1=series,
        final_cell_relative_l1_unmixed=float(
            abs(unmixed - native).sum() / denom
        ),
        final_cell_relative_l1_ensemble=float(abs(mean - native).sum() / denom),
        final_pressure_hpa=(
            control["pressure"].mean(axis=(0, 1)) / 100
        ).tolist(),
        final_layer_fraction={
            name: (a.sum(axis=(0, 1)) / denom).tolist()
            for name, a in zip(
                ("native", "unmixed", *(str(s) for s in SEEDS)),
                (native, unmixed, *members),
                strict=True,
            )
        },
    )


def restart(root):
    """Demand bitwise equality across the 17 resumed two-rank exchanges."""
    for step in range(14, 31):
        continuous = snapshot(root, "active", step)
        resumed = snapshot(root, "restart", step)
        np.testing.assert_equal(sorted(continuous), sorted(resumed))
        for key, value in continuous.items():
            np.testing.assert_array_equal(
                resumed[key], value, err_msg=f"{step} {key}"
            )
    return {"exact_resumed_intervals": 17, "mpi_ranks": 2}


def main():
    """Emit compact values and per-seed results after all checks pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    active = active_budget(root)
    for key in ("series_seconds_particle_kg_gain_kg", "sample_paths"):
        active.pop(key)
    print(
        json.dumps(
            dict(
                puff=puff(),
                gradient_plume=gradient_plume(),
                well_mixed=well_mixed(),
                passive=compare(root),
                active=active,
                feedback=check_feedback(root, "mix-11"),
                restart=restart(root),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
