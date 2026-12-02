"""Measure closed-loop feedback, checkpoint agreement and tracer transport."""

import argparse
import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from particula.coupling.eamxx import GRAVITY, advance_ratios
from particula.coupling.eamxx_grid import (
    advect,
    air_transfers,
    overlap,
    project,
)


def model(root, name):
    """Open the atmosphere history file."""
    files = list((root / name).glob("*_output.INSTANT.*.nc"))
    if len(files) != 1:
        raise ValueError(f"expected one history in {name}")
    data = Dataset(files[0])
    data.set_auto_mask(False)
    return data


def maximum(a, b):
    """Return the largest absolute difference."""
    return float(np.max(np.abs(np.asarray(a, dtype=float) - b)))


def pulse_center(ratios, air, x):
    """Return the periodic x centroid (metres) of particles above background."""
    weights = np.maximum(ratios - 1e8, 0) * air
    angle = 2 * np.pi * x / 50000
    return float(
        np.angle(np.sum(np.exp(1j * angle) * weights.sum(axis=(1, 2))))
        % (2 * np.pi)
        * 50000
        / (2 * np.pi)
    )


def transport(root, variant):
    """Compare independent and native carriers on a common physical grid."""
    files = sorted((root / f"state-{variant}").glob("plane-*.npz"))
    with (
        model(root, variant) as history,
        np.load(files[0]) as first,
        np.load(files[-1]) as last,
    ):
        count = last["ratios"][..., 0]
        coarse_shape = (len(last["x"]), len(last["y"]))
        refinement = int(last["refinement"])
        offset = float(last["offset"])
        weights = [
            overlap(n, refinement, offset).T / refinement for n in coarse_shape
        ]
        approx = project(*weights, count * last["air"]) / project(
            *weights, last["air"]
        )
        x = history["lon"][:]
        y = history["lat"][:]
        order = np.lexsort((y, x))
        q = history["particula_num"][-1][order].reshape(approx.shape)
        ctx_air = history["pseudo_density"][-1][order].reshape(approx.shape)
        fine_x = (np.arange(count.shape[0]) + 0.5 + offset) * (
            50000 / count.shape[0]
        )

        def total(z):
            mass = z["ratios"] * z["air"][..., None]
            return np.array([mass[..., 0].sum(), mass[..., 1:].sum()])

        boundary = np.zeros(3)
        for path in files[1:]:
            with np.load(path) as saved:
                boundary += saved["boundary"]
        imbalance = (
            total(last) - total(first) - [boundary[0], sum(boundary[1:])]
        )
        center = pulse_center(approx, ctx_air, last["x"])
        host_center = pulse_center(q, ctx_air, last["x"])
        p_mid = history["p_mid"][-1][order].reshape(q.shape)

        def shape_metrics(values, centroid):
            weight = np.maximum(values - 1e8, 0) * ctx_air
            delta = (last["x"] - centroid + 25000) % 50000 - 25000
            return [
                float(
                    np.sqrt(
                        np.average(
                            np.broadcast_to(
                                delta[:, None, None] ** 2, weight.shape
                            ),
                            weights=weight,
                        )
                    )
                ),
                float(np.average(p_mid, weights=weight)),
            ]

        return {
            "coarsened_width_m_and_pressure_centroid_Pa": shape_metrics(
                approx, center
            ),
            "host_width_m_and_pressure_centroid_Pa": shape_metrics(
                q, host_center
            ),
            "shape": list(count.shape),
            "number_and_material_relative_budget_residual": (
                imbalance / total(first)
            ).tolist(),
            "independent_initial_x_m": pulse_center(
                first["ratios"][..., 0], first["air"], fine_x
            ),
            "independent_final_x_m": pulse_center(count, last["air"], fine_x),
            "host_final_x_m": pulse_center(q, ctx_air, last["x"]),
            "relative_L1_excess_number_error": float(
                (abs(approx - q) * ctx_air).sum()
                / (abs(q - 1e8) * ctx_air).sum()
            ),
            "max_fractional_difference_from_background": float(
                np.max(abs(approx - q)) / 1e8
            ),
        }


def replay_plane(root):
    """Replay accepted winds, air masses and uptake without running EAMxx."""
    files = sorted((root / "state-fine").glob("plane-*.npz"))
    with np.load(files[0]) as first:
        predicted, air, wind = (first[k] for k in ("ratios", "air", "winds"))
        spacing = [
            np.diff(first[key])[0] / first["refinement"] for key in ("x", "y")
        ]
    for file in files[1:]:
        with np.load(file) as new:
            dt = float(new["dt"])
            flux = air_transfers(
                air, new["air"], (wind + new["winds"]) / 2, spacing, dt
            )
            predicted, _ = advect(predicted, air, new["air"], flux)
            predicted[..., 1], predicted[..., 2] = advance_ratios(
                *np.moveaxis(predicted, -1, 0), new["rate"], dt
            )
            air, wind = new["air"], new["winds"]
            truth = new["ratios"]
    return (
        abs(predicted - truth).max(axis=(0, 1, 2)) / truth.max(axis=(0, 1, 2))
    ).tolist()


def compare_gpu(root):
    """Contrast device exchange, repeat controls and grid-mean cloud runs."""
    report = {}
    fields = (
        "particula_num",
        "particula_mass",
        "particula_vapor",
        "nccn",
        "aero_tau_sw",
        "aero_ssa_sw",
        "aero_g_sw",
        "aero_tau_lw",
        "T_mid",
        "nc",
        "SW_flux_dn_dir",
        "LW_flux_dn",
    )
    for a, b in (
        ("column-active", "column-device"),
        ("dp-active", "dp-device"),
        ("dp-device", "dp-device-repeat"),
        ("dp-active", "dp-active-repeat"),
        ("dp-active-gridmean", "dp-device-gridmean"),
    ):
        with model(root, a) as first, model(root, b) as second:
            report[f"{a} vs {b}"] = {
                k: [
                    maximum(first[k][1], second[k][1]),
                    maximum(first[k][-1], second[k][-1]),
                ]
                for k in fields
            }
    return report


def radiation_and_inventory(root):
    """Check layer heating against net flux convergence on radiation steps."""
    data = {}
    with model(root, "both") as run, model(root, "clear") as clear:
        residual = []
        for t in (1, 4, 7):
            sw_dn, sw_up, lw_dn, lw_up = (
                run[name][t].astype(float)
                for name in (
                    "SW_flux_dn",
                    "SW_flux_up",
                    "LW_flux_dn",
                    "LW_flux_up",
                )
            )
            flux = sw_dn - sw_up + lw_dn - lw_up
            implied = -np.diff(flux, axis=-1) * GRAVITY / 1004.64
            residual.append(maximum(implied, run["rad_heating_pdel"][t]))
        data["max_abs_heating_closure_Pa_K_per_s_on_solves"] = residual
        for k in ("particula_num", "particula_mass", "particula_vapor"):
            data[k + "_air_mass_weighted_mean"] = [
                float(np.average(run[k][t], weights=run["pseudo_density"][t]))
                for t in (0, 1, 7)
            ]
        for k in ("SW_flux_dn", "SW_flux_up", "LW_flux_dn", "LW_flux_up"):
            difference = np.asarray(run[k][-1], dtype=float) - clear[k][-1]
            data[k + "_mean_toa_and_surface_change_W_m2"] = [
                float(difference[:, i].mean()) for i in (0, -1)
            ]
    return data


def incoming_forcing(root):
    """Read thermodynamics at the actual callback on the two controlled runs."""
    report = {}
    for ts in (61200, 61300, 61400):
        values = []
        for rank in (0, 1):
            file = f"forcing-2000-07-24-{ts}-r{rank}.npz"
            with (
                np.load(root / "trace-empty" / file) as a,
                np.load(root / "trace-seeded" / file) as b,
            ):
                values.append([maximum(a[k], b[k]) for k in ("T_mid", "qv")])
        report[str(ts)] = np.max(values, axis=0).tolist()
    return report


def main():
    """Report measurements with replay and conservation assertions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--gpu", type=Path)
    args = parser.parse_args()
    root = args.results
    report = {}
    with (
        model(root, "column-stock") as stock,
        model(root, "column-record") as rec,
        model(root, "column-replay") as replay,
    ):
        unequal = [
            k
            for k in stock.variables
            if not np.array_equal(stock[k][:], replay[k][:])
            or not np.array_equal(stock[k][:], rec[k][:])
        ]
        report["replay"] = {
            "variables": len(stock.variables),
            "unequal": unequal,
            "rank_substep_files": len(list((root / "recorded").glob("*.npz"))),
        }
        if unequal or report["replay"]["rank_substep_files"] != 24:
            raise ValueError("SPA control differs")
    diagnostics = (
        "nccn",
        "nc",
        "LiqWaterPath",
        "precip_liq_surf_mass",
        "SW_flux_dn_dir",
        "LW_flux_dn",
        "rad_heating_pdel",
        "T_mid",
        "qv",
    )
    with model(root, "clear") as clear:
        for variant in ("both", "ccn", "optics", "sw", "lw"):
            with model(root, variant) as active:
                report[variant] = {
                    k: [maximum(active[k][i], clear[k][i]) for i in (1, -1)]
                    for k in diagnostics
                }
    report["transport"] = {
        k: transport(root, k)
        for k in ("aligned", "fine", "rank1", "crossing", "dynamics-only")
    }
    with model(root, "resumed") as resumed, model(root, "fine") as fine:
        # Match all five post-restart times, not the initial record.
        times = list(fine["time"][:])
        idx = [times.index(t) for t in resumed["time"][:]]
        report["restart_max"] = {
            k: maximum(fine[k][idx], resumed[k][:]) for k in diagnostics
        }
    for target, reference in (
        ("resumed", "fine"),
        ("rank1", "fine"),
        ("repartitioned", "crossing"),
    ):
        f = sorted((root / f"state-{reference}").glob("plane-*.npz"))[-1].name
        with (
            np.load(root / f"state-{reference}" / f) as base,
            np.load(root / f"state-{target}" / f) as other,
        ):
            report[f"{target}_inventory_max_relative"] = [
                maximum(base["ratios"][..., i], other["ratios"][..., i])
                / float(np.max(base["ratios"][..., i]))
                for i in range(3)
            ]
    report["radiation_and_inventory"] = radiation_and_inventory(root)
    report["replayed_final_ratios_relative"] = replay_plane(root)
    report["incoming_temperature_humidity_max_difference"] = incoming_forcing(
        root
    )
    if args.gpu:
        report["gpu"] = compare_gpu(args.gpu)
        report["gpu_host_staged_refined_plane"] = transport(args.gpu, "fine")
    print(json.dumps(report, indent=2))
    check_report(report)


def check_report(report):
    """Enforce the local demonstration acceptance checks."""
    if (
        max(report["restart_max"].values())
        or max(report["resumed_inventory_max_relative"]) > 1e-12
    ):
        raise ValueError("restart differs from the uninterrupted reference")
    if max(report["replayed_final_ratios_relative"]) > 1e-12:
        raise ValueError("transport replay disagrees with online evolution")
    if not report["incoming_temperature_humidity_max_difference"]["61300"][0]:
        raise ValueError("following callback missed changed host temperature")
    if report["transport"]["crossing"]["independent_final_x_m"] >= 25000:
        raise ValueError("pulse did not cross the periodic seam")
    if (
        max(
            abs(v)
            for result in report["transport"].values()
            for v in result["number_and_material_relative_budget_residual"]
        )
        > 1e-12
    ):
        raise ValueError("periodic transport budget did not close")
    if (
        report["both"]["T_mid"][-1] <= 0
        or report["sw"]["SW_flux_dn_dir"][0] <= 0
        or report["lw"]["LW_flux_dn"][0] <= 0
    ):
        raise ValueError("missing downstream atmosphere response")


if __name__ == "__main__":
    main()
