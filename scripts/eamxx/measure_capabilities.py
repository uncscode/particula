"""Measure the five qualification experiments and their independent controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from particula.coupling.eamxx import activation_mask
from particula.coupling.eamxx_split import (
    DENSITY,
    LENGTH,
    advance_positions,
    exchange_material,
    mix_positions,
)
from scripts.eamxx.capability_columns import (
    cloud_crossing,
    removal,
    vapor_crossing,
)
from scripts.eamxx.capability_horizontal import horizontal_dispersion
from scripts.eamxx.measure import model
from scripts.eamxx.measure_split import snapshot


def live_cloud(root):
    """Compare CCN suppression and two possible cloud layouts."""
    series = []
    max_abs = {name: 0.0 for name in ("nc", "qc", "nccn")}
    with model(root, "active") as h, model(root, "no-ccn") as ctrl:
        order = np.lexsort((h["lat"][:], h["lon"][:]))
        np.testing.assert_array_equal(h["lon"][:], ctrl["lon"][:])
        np.testing.assert_array_equal(h["lat"][:], ctrl["lat"][:])
        np.testing.assert_array_equal(h["time"][:], ctrl["time"][:])
        for name in ("aero_tau_sw", "aero_tau_lw"):
            np.testing.assert_array_equal(h[name][1], ctrl[name][1])
        for i in range(61):
            f = snapshot(root, "active", i)
            np.testing.assert_allclose(
                h["time"][i + 1] * 86400, (i + 1) * 100, atol=1e-6, rtol=0
            )
            cells, w, dry = f["cells"], f["count"], f["dry_air"]
            radius = np.cbrt(3 * f["mass"] / (4 * np.pi * DENSITY))
            eligible = activation_mask(radius, f["temperature"].ravel()[cells])
            expected = (
                np.bincount(cells, weights=w * eligible, minlength=dry.size)
                / dry.ravel()
            )
            np.testing.assert_allclose(
                h["nccn"][i + 1][order].ravel(), expected, rtol=1e-7, atol=0
            )
            np.testing.assert_array_equal(ctrl["nccn"][i + 1], 0)
            cloud = h["cldfrac_liq"][i + 1][order].astype(float).ravel()
            np.testing.assert_array_equal((0 <= cloud) & (cloud <= 1), True)
            fraction = cloud[cells]
            x = (f["position"][:, 0] / (LENGTH / dry.shape[0])) % 1
            # Both stripes occupy exactly the host-reported fractional area.
            masks = np.stack([x < fraction, x >= 1 - fraction, fraction])
            if i == 0:
                residence = np.zeros_like(masks)
                elig_seconds = np.zeros(3)
                first_nc = None
            factor = 50 if i in (0, 60) else 100
            residence += factor * masks
            elig_seconds += factor * (masks @ (w * eligible))
            deltas = {}
            for key in max_abs:
                delta = np.abs(h[key][i + 1].astype(float) - ctrl[key][i + 1])
                deltas[key] = float(delta.max())
                max_abs[key] = max(max_abs[key], deltas[key])
            if first_nc is None and deltas["nc"] > 0:
                first_nc = i * 100
            series.append(
                [
                    i * 100,
                    int(np.count_nonzero((cloud > 0) & (cloud < 1))),
                    float(np.average(fraction, weights=w)),
                    deltas["nc"],
                    deltas["qc"],
                ]
            )
        if max_abs["nc"] <= 0 or not any(r[1] for r in series):
            raise ValueError("missing live cloud or droplet-number response")
        return dict(
            frames=61,
            release_to_end_s=6000,
            seconds_first_nc_difference_since_release=first_nc,
            max_abs_active_minus_zero_ccn=max_abs,
            max_abs_units={k: h[k].units for k in max_abs},
            ccn_verified_every_frame=True,
            series_columns=[
                "s_since_release",
                "partially_cloudy_cells",
                "number_weighted_liquid_fraction",
                "max_abs_nc_difference",
                "max_abs_qc_difference",
            ],
            series=series,
            layout_order=["left", "right", "fractional expectation"],
            mean_sampled_cloud_residence_s=(residence @ w / w.sum()).tolist(),
            mean_eligible_cloud_seconds_per_represented_particle=(
                elig_seconds / w.sum()
            ).tolist(),
            left_right_ever_encountered_number_fraction=(
                np.asarray(residence[:2] > 0, float) @ w / w.sum()
            ).tolist(),
            left_right_mean_abs_per_particle_residence_difference_s=float(
                np.average(abs(residence[0] - residence[1]), weights=w)
            ),
        )


def live_restart(root, ranks):
    """Replay each particle step on its own live restart forcing."""
    name = f"resume-{ranks}"
    prev = snapshot(root, name, 13)
    ref0 = snapshot(root, "active", 13)
    for k in ref0:
        np.testing.assert_array_equal(ref0[k], prev[k])
    pos_diff = np.zeros(3)
    vel_diff = np.zeros(3)
    max_mass = 0.0
    max_replay_mass = 0.0
    for i in range(14, 61):
        f = snapshot(root, name, i)
        base = snapshot(root, "active", i)
        np.testing.assert_array_equal(f["count"], ref0["count"])
        if ranks == 2:
            for k in base:
                np.testing.assert_array_equal(f[k], base[k])
        wind = (f["pressure"], f["velocity"])
        p = advance_positions(
            prev["position"],
            (prev["pressure"], prev["velocity"]),
            wind,
            100,
            25,
        )
        mix_positions(
            p,
            wind[0],
            f["interfaces"],
            f["pressure_diffusivity"],
            100,
            11,
            str(f["timestamp"]),
        )
        np.testing.assert_array_equal(p, f["position"])
        m, _, gain = exchange_material(
            f["cells"],
            f["count"],
            prev["mass"],
            f["gas_in"] / f["air"],
            f["air"],
            100,
            float(f["config"][0]),
            str(f["uptake_basis"]),
        )
        np.testing.assert_allclose(m, f["mass"], rtol=1e-14, atol=0)
        np.testing.assert_allclose(gain, f["gain"], rtol=1e-14, atol=0)
        max_replay_mass = max(
            max_replay_mass, float(np.max(abs(m / f["mass"] - 1)))
        )
        pos_diff = np.maximum(
            pos_diff, abs(f["position"] - base["position"]).max(axis=0)
        )
        vel_diff = np.maximum(
            vel_diff, abs(f["velocity"] - base["velocity"]).max(axis=(0, 1, 2))
        )
        max_mass = max(
            max_mass, float(np.max(abs(f["mass"] / base["mass"] - 1)))
        )
        prev = f
    return dict(
        restart_after_callback=14,
        subsequent_frames=47,
        restored_snapshot_exact=True,
        per_step_position_replay_exact=True,
        max_relative_step_replay_mass_error=max_replay_mass,
        max_abs_position_delta_x_m_y_m_p_Pa=pos_diff.tolist(),
        max_abs_wind_delta_u_v_m_s_omega_Pa_s=vel_diff.tolist(),
        max_relative_mass_delta_vs_uninterrupted=max_mass,
        final_particle_cell_mismatches=int(
            np.count_nonzero(f["cells"] != base["cells"])
        ),
    )


def main():
    """Summarize the experiments from archived runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--migration", type=Path)
    args = parser.parse_args()
    root = args.root
    migration = args.migration or root / "mpi-pending"
    records = {}
    for case in ("continuous-2", "resume-1", "resume-3"):
        records[case] = json.loads((migration / f"{case}.json").read_text())
    report = dict(
        vapor=vapor_crossing(),
        cloud_strip=cloud_crossing(),
        cloud_strip_randomized=cloud_crossing(412),
        removal=removal(),
        horizontal=horizontal_dispersion(),
        fixed_flow_mpi=records,
        live_cloud=live_cloud(root),
        live_restart={str(r): live_restart(root, r) for r in (2, 1)},
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
