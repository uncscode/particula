"""Compare horizontal plume and single-origin transport on the CASS grid."""

import argparse
import json
from pathlib import Path

import numpy as np
from particula.coupling.eamxx_split import LENGTH, advance_positions
from scripts.eamxx.density_replay import SEEDS, STEPS
from scripts.eamxx.horizontal_replay import PLACEMENTS
from scripts.eamxx.measure_density import (
    differences,
    integrate_weights,
    reference_fields,
)
from scripts.eamxx.transport_accuracy import read_frames, total


def relative_l1(a, b):
    """Absolute inventory difference relative to the reference domain total."""
    return float(abs(a - b).sum() / b.sum())


def moment(field, axis):
    """Return the first circular moment of one horizontal marginal."""
    n = field.shape[axis]
    phase = np.exp(2j * np.pi * (np.arange(n) + 0.5) / n)
    return (phase @ field.sum(axis=1 - axis)) / field.sum()


def horizontal_metrics(a, b):
    """Compare centroid and circular width along each axis, in metres."""
    z = np.array([moment(a, i) for i in (0, 1)])
    ref = np.array([moment(b, i) for i in (0, 1)])
    scale = LENGTH / (2 * np.pi)

    def width(value):
        return scale * np.sqrt(-2 * np.log(np.minimum(1.0, abs(value))))

    return dict(
        column_l1=relative_l1(a, b),
        centroid_difference_xy_m=(scale * np.angle(z / ref)).tolist(),
        width_difference_xy_m=(width(z) - width(ref)).tolist(),
        particle_width_xy_m=width(z).tolist(),
        reference_width_xy_m=width(ref).tolist(),
    )


def exact_translation(initial, shift):
    """Integrate a translated piecewise-constant periodic field over cells."""
    result = initial.copy()
    for axis, displacement in enumerate(shift):
        whole = int(np.floor(displacement))
        fraction = displacement - whole
        result = (1 - fraction) * np.roll(
            result, whole, axis
        ) + fraction * np.roll(result, whole + 1, axis)
    return result


def translation_control(initial):
    """Check particle stepping against exact uniform-wind cell overlaps."""
    n = initial.shape[0]
    step = LENGTH / n
    i, j = np.where(initial > 0)
    sub = (np.arange(12) + 0.5) / 12
    x, y = np.meshgrid(sub, sub, indexing="ij")
    p = np.column_stack(
        (
            ((i[:, None] + x.ravel()) * step).ravel(),
            ((j[:, None] + y.ravel()) * step).ravel(),
            np.full(i.size * 144, 60000.0),
        )
    )
    start = p.copy()
    count = np.repeat(initial[i, j] / 144, 144)
    pressure = np.broadcast_to([50000.0, 70000.0], (n, n, 2))
    uv = np.array([2.25, 4 / 3]) * step / 3000
    wind = np.broadcast_to([*uv, 0.0], (*pressure.shape, 3))
    previous = (pressure, wind)
    errors = []
    for tick in range(1, 31):
        p = advance_positions(p, previous, previous, 100, 25)
        ij = np.floor(p[:, :2] / step).astype(int) % n
        predicted = np.bincount(
            ij[:, 0] * n + ij[:, 1], weights=count, minlength=n * n
        ).reshape(n, n)
        exact = exact_translation(initial, uv * tick * 100 / step)
        errors.append(relative_l1(predicted, exact))
    path_error = float(abs((p[:, :2] - start[:, :2]) - uv * 3000).max())
    np.testing.assert_array_less(path_error, 1e-7)
    np.testing.assert_array_less(errors[-1], 1e-12)
    return dict(
        velocity_xy_m_s=uv.tolist(),
        final_displacement_xy_m=(uv * 3000).tolist(),
        max_final_path_error_m=path_error,
        final_column_l1=errors[-1],
        max_sampled_time_column_l1=max(errors),
    )


def native_tags(root, mixed_dir, origins, native):
    """Check each one-column native run against the common release and winds."""
    shared = read_frames(mixed_dir, signed_native=True)
    tagged = []
    drift = []
    for col in origins:
        frames = read_frames(
            root / f"state-column-{col:02d}", signed_native=True
        )
        inventories = []
        for i, frame in enumerate(frames):
            for key in ("winds", "pressure", "dp"):
                np.testing.assert_array_equal(frame[key], shared[i][key])
            number = total(frame)[..., 0]
            if i == 0:
                expected = np.zeros_like(number)
                ix, iy = divmod(int(col), number.shape[1])
                expected[ix, iy] = native[0, ix, iy]
                np.testing.assert_allclose(number, expected, rtol=5e-14, atol=0)
            inventories.append(number.sum(axis=2))
        tagged.append(inventories)
        drift.append(float(inventories[-1].sum() / inventories[0].sum() - 1))
    return np.swapaxes(tagged, 0, 1), drift


def short_controls(root, origins, tags):
    """Verify the short-step matrix and match its 100 s native controls."""
    short = json.loads((root / "short-step" / "results.json").read_text())
    if {
        (r["origin"], r["dt_seconds"], r["initial_background"]) for r in short
    } != (
        {(o, dt, "standard") for o in (3, 95) for dt in (1, 10, 100)}
        | {(3, dt, "zero") for dt in (1, 100)}
    ):
        raise ValueError("incomplete short-time control matrix")
    for row in short:
        row.pop("outside_source_time_series", None)  # Single transfer.
        if row["dt_seconds"] == 100 and row["initial_background"] == "standard":
            idx = list(origins).index(row["origin"])
            tagged = tags[1, idx].ravel()
            np.testing.assert_allclose(
                row["fraction_outside_origin"],
                1 - tagged[row["origin"]] / tagged.sum(),
                rtol=0,
                atol=1e-10,
            )
    continued = json.loads((root / "short-step" / "continued.json").read_text())
    np.testing.assert_equal(
        sorted((c["origin"], c["dt_seconds"]) for c in continued),
        [(3, 1), (3, 10)],
    )
    for case in continued:
        dt = case["dt_seconds"]
        (control,) = [
            r
            for r in short
            if r["origin"] == 3
            and r["dt_seconds"] == dt
            and r["initial_background"] == "standard"
        ]
        series = case["outside_source_time_series"]
        np.testing.assert_equal(len(series), 1 + 100 // dt)
        np.testing.assert_allclose(
            series[:2],
            [0, control["fraction_outside_origin"]],
            atol=1e-12,
            rtol=0,
        )
    return {"first_transfers": short, "continued": continued}


def measure(root, density, mixed, dynamics):
    """Compare full plumes and independently advected source tags."""
    native, cloud = reference_fields(density, mixed)
    weight = integrate_weights(cloud)
    native_cols = native.sum(axis=-1)
    origins = None
    numbers = []
    routes = []
    for seed in SEEDS:
        with np.load(root / "particles" / f"seed-{seed}.npz") as f:
            if origins is not None:
                np.testing.assert_array_equal(origins, f["origins"])
            origins = f["origins"]
            numbers.append(f["number"])
            routes.append(f["routes"])
    mean = np.mean(numbers, axis=0)
    route_mean = np.mean(routes, axis=0)
    tags, drift = native_tags(
        root, mixed / "state-native-mixed", origins, native
    )
    with np.load(root / "particles" / "fixed-pressure.npz") as f:
        fixed = f["number"][:, 0].sum(axis=-1)
    frames = read_frames(dynamics / "state-native", signed_native=True)
    reference = read_frames(mixed / "state-native-mixed", signed_native=True)
    for a, b in zip(frames, reference, strict=True):
        for key in ("winds", "pressure", "dp"):
            np.testing.assert_array_equal(a[key], b[key])
    dyn = np.stack([total(f)[..., 0].sum(axis=-1) for f in frames])
    np.testing.assert_allclose(dyn[0], native_cols[0], rtol=5e-14, atol=0)
    out = {}
    for k, name in enumerate(PLACEMENTS):
        col = mean[:, k].sum(axis=-1)
        np.testing.assert_allclose(mean[0, k], native[0], rtol=3e-13, atol=0)
        conditional = route_mean[-1, k]
        per_origin = [
            horizontal_metrics(a, b)
            for a, b in zip(conditional, tags[-1], strict=True)
        ]
        weights = tags[0].sum(axis=(1, 2))
        summary = {}
        for key in (
            "centroid_difference_xy_m",
            "width_difference_xy_m",
            "particle_width_xy_m",
            "reference_width_xy_m",
        ):
            summary[key] = np.average(
                [d[key] for d in per_origin], axis=0, weights=weights
            ).tolist()
        out[name] = dict(
            final=horizontal_metrics(col[-1], native_cols[-1]),
            full=differences(mean[:, k], native, weight),
            final_pair_change_from_uniform=relative_l1(
                col[-1], mean[-1, 0].sum(axis=-1)
            ),
            per_seed_final_column_l1=[
                relative_l1(a[-1, k].sum(axis=-1), native_cols[-1])
                for a in numbers
            ],
            conditional_l1=relative_l1(conditional, tags[-1]),
            conditional_weighted_metrics=summary,
            per_origin=per_origin,
            time_column_l1=[
                relative_l1(a, b) for a, b in zip(col, native_cols, strict=True)
            ],
            final_columns_release_fraction=(
                col[-1] / native_cols[0].sum()
            ).tolist(),
        )

    def outside_source(field):
        retained = field.reshape(len(origins), -1)[
            np.arange(len(origins)), origins
        ]
        return float(1 - retained.sum() / field.sum())

    return dict(
        seeds=SEEDS,
        particles_per_seed=101376,
        layout=[12, 12, 4],
        seconds=(np.arange(STEPS) * 100).tolist(),
        placements=out,
        reference_final_columns_release_fraction=(
            native_cols[-1] / native_cols[0].sum()
        ).tolist(),
        origin_columns=origins.tolist(),
        first_step_outside_source_native=outside_source(tags[1]),
        first_step_outside_source_particles=outside_source(route_mean[1, 0]),
        short_step=short_controls(root, origins, tags),
        native_tag_relative_number_drift=drift,
        native_sum_of_tags_vs_whole_time_column_l1=[
            relative_l1(t.sum(axis=0), n)
            for t, n in zip(tags, native_cols, strict=True)
        ],
        fixed_pressure_vs_native=horizontal_metrics(fixed[-1], native_cols[-1]),
        fixed_pressure_vs_full_particle=horizontal_metrics(
            fixed[-1], mean[-1, 0].sum(axis=-1)
        ),
        native_dynamics_only_vs_native_mixed=horizontal_metrics(
            dyn[-1], native_cols[-1]
        ),
        translation=translation_control(native_cols[0]),
    )


def main():
    """Save compact comparisons of whole plumes and their source columns."""
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "density", "mixed", "dynamics"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    print(
        json.dumps(
            measure(a.root, a.density, a.mixed, a.dynamics),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
