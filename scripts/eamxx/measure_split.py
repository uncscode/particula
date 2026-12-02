"""Qualify the split live EAMxx loop against budgets and matched controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from particula.coupling.eamxx_split import LENGTH, advance_positions
from scripts.eamxx.measure import model
from scripts.eamxx.transport_accuracy import displacement, read_frames, total


def snapshot(root, variant, step):
    """Read one globally ordered exchange following the release."""
    sec = 61200 + step * 100
    path = root / f"state-{variant}" / f"split-2000-07-24-{sec:05d}.npz"
    with np.load(path, allow_pickle=False) as data:
        if (
            str(data["timestamp"]) != f"2000-07-24-{sec:05d}"
            or data["dt"] != 100
        ):
            raise ValueError("unexpected exchange time")
        return {k: data[k] for k in data.files}


def inventory(s):
    """Return extensive count and kg dry particle material by native cell."""
    cells, count, mass = (s[k] for k in ("cells", "count", "mass"))

    def collect(a):
        return np.bincount(cells, weights=a, minlength=s["air"].size).reshape(
            s["air"].shape
        )

    return collect(count), collect(count * mass)


def active_budget(root):
    """Close budgets each step and check the actual atmosphere history."""
    start = snapshot(root, "active", 0)
    initial_mass = start["count"] @ start["mass"]
    material = initial_mass
    previous = start
    closure, local_closure, total_gain, gas_transport = 0.0, 0.0, 0.0, 0.0
    series, tracks = [], []
    sample = np.sort(
        np.random.default_rng(42).choice(len(start["count"]), 16, replace=False)
    )
    shift = (
        45000
        + (start["position"][sample, 0] - 45000 + LENGTH / 2) % LENGTH
        - LENGTH / 2
        - start["position"][sample, 0]
    )

    with model(root, "active") as history:
        order = np.lexsort((history["lat"][:], history["lon"][:]))
        for step in range(31):
            now = snapshot(root, "active", step)
            np.testing.assert_array_equal(now["count"], start["count"])
            num, solid = inventory(now)
            for name, amount in (
                ("particula_num", num),
                ("particula_mass", solid),
                ("particula_vapor", now["gas_out"]),
            ):
                data = history[name][step + 1][order].reshape(num.shape)
                np.testing.assert_allclose(
                    data, amount / now["air"], rtol=1e-7, atol=0
                )
            np.testing.assert_allclose(
                history["time"][step + 1] * 86400,
                (step + 1) * 100,
                atol=1e-7,
                rtol=0,
            )
            if step:
                gas_transport += now["gas_in"].sum() - previous["gas_out"].sum()
            gain = now["gain"].sum()
            total_gain += gain
            observed = np.bincount(
                now["cells"],
                weights=now["count"] * (now["mass"] - previous["mass"]),
                minlength=num.size,
            ).reshape(num.shape)
            err = abs(observed - (now["gas_in"] - now["gas_out"])).sum()
            local_closure = max(local_closure, err / max(gain, 1e-30))
            closure = max(
                closure, abs(solid.sum() - material - gain) / initial_mass
            )
            material = solid.sum()
            series.append([step * 100, float(material), float(gain)])
            if step % 5 == 0:
                point = now["position"][sample].copy()
                point[:, 0] += shift
                tracks.append(point.tolist())

            previous = now
        peak_tau = float(history["aero_tau_sw"][1:].max())
        peak_ccn = float(history["nccn"][1:].max())
    np.testing.assert_array_less([closure, local_closure], [1e-12, 1e-11])
    if min(peak_tau, peak_ccn, total_gain) <= 0:
        raise ValueError("missing particle response")
    combined = (
        material
        + now["gas_out"].sum()
        - initial_mass
        - start["gas_out"].sum()
        - gas_transport
    )
    np.testing.assert_allclose(combined, 0, atol=1e-8, rtol=0)
    return {
        "superparticles": len(now["count"]),
        "represented_number": float(num.sum()),
        "initial_particle_kg": float(initial_mass),
        "final_particle_kg": float(material),
        "integrated_vapor_uptake_kg": float(total_gain),
        "native_net_vapor_transport_kg": float(gas_transport),
        "max_step_particle_budget_relative_to_initial": float(closure),
        "max_cell_summed_phase_mismatch_relative_to_step_gain": float(
            local_closure
        ),
        "closed_particle_plus_gas_residual_kg": float(combined),
        "peak_sw_layer_tau": peak_tau,
        "peak_ccn_per_kg_dry_air": peak_ccn,
        "series_seconds_particle_kg_gain_kg": series,
        "sample_paths": {
            "ids": sample.tolist(),
            "seconds": list(range(0, 3001, 500)),
            "coordinates": "unwrapped east m, north m, pressure Pa",
            "positions": tracks,
        },
    }


def track_motion(root):
    """Compare time refinement on identical host winds and sampling density."""
    start = snapshot(root, "passive", 0)
    finer = start["position"].copy()
    previous = (start["pressure"], start["velocity"])
    for step in range(1, 31):
        now = snapshot(root, "passive", step)
        current = (now["pressure"], now["velocity"])
        finer = advance_positions(finer, previous, current, 100, 12.5)
        previous = current
    error = now["position"] - finer
    delta = now["position"] - start["position"]
    weight = now["count"] / now["count"].sum()
    dense = snapshot(root, "dense", 30)
    np.testing.assert_array_equal(dense["velocity"], now["velocity"])
    a, _ = inventory(now)
    b, _ = inventory(dense)
    np.testing.assert_allclose(a.sum(), b.sum(), rtol=1e-14)
    np.testing.assert_array_equal(now["mass"], start["mass"])

    # Unwrap around the 45 km source before calculating spatial moments.
    def plume(s, first):
        x = (
            45000
            + (first["position"][:, 0] - 45000 + LENGTH / 2) % LENGTH
            - LENGTH / 2
        )
        x = x + (s["position"][:, 0] - first["position"][:, 0])
        centre = np.average(x, weights=s["count"])
        return float(centre), float(
            np.sqrt(np.average((x - centre) ** 2, weights=s["count"]))
        )

    cx, width = plume(now, start)
    dense_start = snapshot(root, "dense", 0)
    cxd, wd = plume(dense, dense_start)
    uptake_runs = [snapshot(root, k, 30) for k in ("uptake", "uptake-dense")]
    gained = [
        float(s["count"] @ (s["mass"] - initial["mass"]))
        for s, initial in zip(uptake_runs, (start, dense_start), strict=True)
    ]
    np.testing.assert_array_equal(uptake_runs[1]["position"], dense["position"])
    occupied_gains = []
    for name, first in (("occupied", start), ("occupied-dense", dense_start)):
        final = snapshot(root, name, 30)
        occupied_gains.append(
            float(final["count"] @ (final["mass"] - first["mass"]))
        )

    return {
        "base_dense_surface_uptake_kg_without_feedback": gained,
        "base_dense_occupied_uptake_kg_without_feedback": occupied_gains,
        "dense_superparticles": len(dense["count"]),
        "mean_displacement_x_y_m_p_pa": (weight @ delta).tolist(),
        "max_abs_displacement_x_y_m_p_pa": abs(delta).max(axis=0).tolist(),
        "number_fraction_crossed_periodic_x_by_end": float(
            weight
            @ (
                np.floor(now["position"][:, 0] / LENGTH)
                != np.floor(start["position"][:, 0] / LENGTH)
            )
        ),
        "number_fraction_in_different_vertical_layer_at_end": float(
            weight @ (now["cells"] % a.shape[2] != start["cells"] % a.shape[2])
        ),
        "max_25_vs_12_5s_horizontal_distance_m": float(
            np.linalg.norm(error[:, :2], axis=1).max()
        ),
        "max_25_vs_12_5s_pressure_error_pa": float(abs(error[:, 2]).max()),
        "base_dense_initial_x_moments_m": [
            plume(start, start),
            plume(dense_start, dense_start),
        ],
        "base_dense_final_x_centres_m": [cx, cxd],
        "base_dense_final_x_widths_m": [width, wd],
        "base_dense_final_cell_number_relative_l1": float(
            abs(a - b).sum() / b.sum()
        ),
    }


def native_reference(root):
    """Compare identical release totals with native Eulerian no-uptake runs."""
    initial, _ = inventory(snapshot(root, "passive", 0))
    final = snapshot(root, "passive", 30)
    predicted, _ = inventory(final)
    dense, _ = inventory(snapshot(root, "dense", 30))
    result = {}
    for variant in ("native", "native-mixed"):
        frames = read_frames(root / f"state-{variant}", signed_native=True)
        # The native tracer can undershoot zero at the edge of a compact
        # release. Retain signed values in every spatial and budget metric.
        minima = np.min(
            [f["ratios"].min(axis=(0, 1, 2)) for f in frames], axis=0
        )
        maxima = np.max(
            [f["ratios"].max(axis=(0, 1, 2)) for f in frames], axis=0
        )
        np.testing.assert_array_less(np.maximum(-minima, 0) / maxima, 1e-13)
        baseline = total(frames[0])[..., 0]
        np.testing.assert_allclose(baseline, initial, rtol=1e-14, atol=0)
        native = total(frames[-1])[..., 0]
        dx, dw = displacement(predicted[..., None], native[..., None])
        wind_error = max(
            float(
                abs(
                    f["winds"]
                    - snapshot(root, "passive", i)["velocity"][..., :2]
                ).max()
            )
            for i, f in enumerate(frames)
        )
        result[variant] = {
            "min_native_number_per_kg": float(minima[0]),
            "max_abs_wind_difference_m_s": wind_error,
            "initial_relative_l1": float(
                abs(initial - baseline).sum() / initial.sum()
            ),
            "final_cell_number_relative_l1": float(
                abs(predicted - native).sum() / native.sum()
            ),
            "dense_final_cell_number_relative_l1": float(
                abs(dense - native).sum() / native.sum()
            ),
            "x_centroid_difference_m": float(dx[0]),
            "x_width_difference_m": float(dw[0]),
            "vertical_profile_relative_l1": float(
                abs((predicted - native).sum(axis=(0, 1))).sum() / native.sum()
            ),
            "native_domain_number_relative_change": float(
                native.sum() / initial.sum() - 1
            ),
        }
    return result


def check_feedback(root, passive_variant="passive"):
    """Detect vapor redistribution and the next atmosphere response."""
    first = snapshot(root, "uptake", 1)
    next_step = snapshot(root, "uptake", 2)
    passive = snapshot(root, passive_variant, 2)
    np.testing.assert_array_equal(next_step["velocity"], passive["velocity"])
    deficit = passive["gas_in"] - next_step["gas_in"]
    outside = deficit[first["gain"] == 0].clip(min=0).sum()
    np.testing.assert_allclose(deficit.sum(), first["gain"].sum(), rtol=1e-4)
    if outside <= 0:
        raise ValueError("no native vapor redistribution detected")
    with model(root, "active") as active, model(root, "uptake") as control:
        np.testing.assert_array_equal(control["aero_tau_sw"][1:], 0)
        np.testing.assert_array_equal(control["nccn"][1:], 0)
        changes = {}
        for name in ("SW_flux_dn", "T_mid", "qv", "nc"):
            a, b = active[name][1:], control[name][1:]
            trajectory = abs(a - b).reshape(len(a), -1).max(axis=1)
            changed = np.flatnonzero(trajectory > 0)
            changes[name] = {
                "max_abs_output_difference": float(trajectory.max()),
                "first_changed_atmosphere_step": int(changed[0] + 1)
                if changed.size
                else None,
            }
        if changes["SW_flux_dn"]["max_abs_output_difference"] <= 0:
            raise ValueError("missing radiative response")
    a = snapshot(root, "active", 1)
    delta = abs(a["temperature"] - first["temperature"]).max()
    if delta <= 0:
        raise ValueError("missing next-step temperature response")
    return {
        "first_uptake_kg": float(first["gain"].sum()),
        "next_incoming_host_vapor_deficit_kg": float(deficit.sum()),
        "positive_deficit_outside_prior_uptake_cells_kg": float(outside),
        "next_callback_max_abs_temperature_difference_k": float(delta),
        "model_output_differences": changes,
    }


def check_restart(root, variant):
    """Test restart parity and replay motion on the received winds."""
    staged = snapshot(root, variant, 13)
    continuous = snapshot(root, "active", 13)
    for field in (
        "position",
        "count",
        "mass",
        "pressure",
        "velocity",
        "gas_out",
    ):
        np.testing.assert_array_equal(staged[field], continuous[field])
    previous = staged
    maximum = np.zeros(6)
    for i in range(14, 31):
        ref = snapshot(root, "active", i)
        r = snapshot(root, variant, i)
        np.testing.assert_array_equal(ref["count"], r["count"])
        prediction = advance_positions(
            previous["position"],
            (previous["pressure"], previous["velocity"]),
            (r["pressure"], r["velocity"]),
            r["dt"],
            r["config"][3],
        )
        np.testing.assert_array_equal(prediction, r["position"])
        d = abs(ref["position"] - r["position"])
        wind = abs(ref["velocity"][..., :2] - r["velocity"][..., :2]).max()
        maximum = np.maximum(
            maximum,
            [
                d[:, :2].max(),
                d[:, 2].max(),
                abs(r["mass"] / ref["mass"] - 1).max(),
                abs(r["gas_out"] / ref["gas_out"] - 1).max(),
                np.count_nonzero(ref["cells"] != r["cells"]),
                wind,
            ],
        )
        previous = r
    parity = bool(
        np.all(maximum[:4] < [1e-6, 1e-6, 1e-10, 1e-10]) and maximum[4] == 0
    )
    if variant == "restart-same" and not parity:
        raise ValueError("same-layout restart lost coupled parity")
    return {
        "continued_intervals": 17,
        "particle_replay_exact_on_received_winds": True,
        "continuous_run_parity": parity,
        "max_horizontal_component_difference_m": float(maximum[0]),
        "max_pressure_difference_pa": float(maximum[1]),
        "max_relative_particle_mass_difference": float(maximum[2]),
        "max_relative_host_vapor_difference": float(maximum[3]),
        "max_different_particle_cell_ids": int(maximum[4]),
        "max_horizontal_wind_component_difference_m_s": float(maximum[5]),
    }


def main():
    """Emit JSON only after every live qualification has completed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    print(
        json.dumps(
            {
                "budget": active_budget(root),
                "motion": track_motion(root),
                "native_tracer_comparison": native_reference(root),
                "feedback": check_feedback(root),
                "same_layout_restart": check_restart(root, "restart-same"),
                "repartitioned_restart": check_restart(root, "restart"),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
