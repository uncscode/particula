"""Extract coupled budget, transport, optics and repeatability evidence."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from particula.coupling.eamxx import activation_mask
from particula.coupling.eamxx_donors import wet_geometry
from particula.coupling.eamxx_wet_optics import WetBandOptics
from scipy.io import netcdf_file
from scripts.eamxx.measure import model


def checkpoints(root, name):
    """List completed post-callback snapshots in chronological order."""
    return sorted((root / f"state-{name}").glob("split-*.npz"))


def prescribed(root):
    """Recover P3 input from its end-state diagnostics and native tendencies."""
    rows = []
    last_carried = 0.0
    with model(root, "prescribed") as h:
        order = np.lexsort((h["lat"][:], h["lon"][:]))
        for step, path in enumerate(checkpoints(root, "prescribed"), 1):
            with np.load(path) as f:

                def field(name, step=step):
                    return h[name][step, :, :][order].reshape(f["air"].shape)

                errors = []
                deltas = []
                for key, start, prev, scale in (
                    ("qv", "qv", "qv_prev_micro_step", -1.0),
                    (
                        "T_mid",
                        "temperature",
                        "T_prev_micro_step",
                        2501000.0 / 1004.64,
                    ),
                ):
                    after = f[start] + scale * f["donor"] / f["air"]
                    prefix = (
                        "external_aerosol"
                        if "external_aerosol_qv_tend" in h.variables
                        else "particula"
                    )
                    host = field(prefix + "_" + key + "_tend") * 100.0
                    entry = field(prev) - 100 * field("p3_" + key + "_tend")
                    deltas.append(host)
                    abs_tol = 2e-17 if key == "qv" else 3e-12
                    np.testing.assert_allclose(
                        host, after - f[start], rtol=0, atol=abs_tol
                    )
                    # P3 applies its invariant before recording tendencies.
                    if key == "qv":
                        after = np.clip(after, 1e-13, 0.2)
                    np.testing.assert_allclose(
                        entry, after, rtol=0, atol=abs_tol
                    )
                    errors.append(float(abs(entry - after).max()))
                rows.append(
                    dict(
                        step=step,
                        cell=f["cell"].tolist(),
                        transfer_kg=float(f["donor"].sum()),
                        liquid_kg=float(f["carried"].sum()),
                        p3_qv_error=errors[0],
                        p3_temperature_error_K=errors[1],
                    )
                )
                # P3/EAMxx energy uses ice as its latent enthalpy reference.
                # The prescribed crossing transports all 8 kg with the particle.
                lateral = np.zeros_like(f["air"])
                if step == 3:
                    lateral[4, 4, 55], lateral[5, 4, 55] = -8.0, 8.0
                particle_change = f["carried"] - last_carried - lateral
                last_carried = f["carried"]
                vapor_change = deltas[0] * f["air"]
                heat = deltas[1] * 1004.64 * f["air"]
                water_error = abs(vapor_change + particle_change).max()
                energy_error = abs(
                    heat
                    + (2501000.0 + 333700.0) * vapor_change
                    + 333700.0 * particle_change
                ).max()
                np.testing.assert_array_less(water_error, 1e-8)
                # Subtracting two ~290 K binary64 states quantizes sensible
                # heat by M*cp*ulp(T). Bound it separately in every host cell.
                rounding = f["air"] * (
                    1004.64 * np.spacing(f["temperature"])
                    + (2501000.0 + 333700.0) * np.spacing(f["qv"])
                )
                residual = (
                    heat
                    + (2501000.0 + 333700.0) * vapor_change
                    + 333700.0 * particle_change
                )
                np.testing.assert_array_less(abs(residual), rounding)
                rows[-1].update(
                    max_cell_water_residual_kg=float(water_error),
                    max_cell_energy_residual_J=float(energy_error),
                )
                if step == 2:
                    columns = (f["b_in"] * f["air"]).sum(axis=-1)
                    exported = columns.copy()
                    exported[4, 4] = 0.0
                    fraction = float(exported.sum() / columns.sum())
                    np.testing.assert_array_less(0.0, fraction)
                    rows[-1]["gas_pulse_fraction_in_other_columns"] = fraction
    return rows


def restarts(root, name):
    """Check checkpoint contents and downstream atmosphere fields."""
    expected = {p.name: p for p in checkpoints(root, name)}
    actual = [
        p for p in checkpoints(root, name + "-restart") if not p.is_symlink()
    ]
    if len(actual) != {"wet": 47, "prescribed": 2}[name]:
        raise ValueError("incomplete restarted record")
    for path in actual:
        with np.load(path) as a, np.load(expected[path.name]) as b:
            np.testing.assert_array_equal(sorted(a.files), sorted(b.files))
            for key in a.files:
                np.testing.assert_array_equal(
                    a[key], b[key], err_msg=f"{path.name}: {key}"
                )
    with model(root, name) as a, model(root, name + "-restart") as b:
        # Restart histories can include a record for the checkpoint time.
        for i, day in enumerate(b["time"][:]):
            j = np.flatnonzero(np.isclose(a["time"][:], day, rtol=0, atol=1e-9))
            if len(j) != 1:
                raise ValueError("unpaired host timestamp")
            if i == 0 and len(b["time"]) > len(actual):
                continue
            for key in (
                "qv",
                "T_mid",
                "nc",
                "SW_flux_dn",
                "nccn",
                "aero_tau_sw",
                "particula_water",
                "particula_vapor",
                "particula_precursor",
            ):
                np.testing.assert_array_equal(
                    a[key][j[0]], b[key][i], err_msg=key
                )
    return len(actual)


def passive_controls(root):
    """Check the unselected tracers and the zero-rate control."""
    last = checkpoints(root, "chem")[-1]
    with np.load(last) as f:
        catalog = json.loads(str(f["catalog"]))
    # Read the independent group listing produced by the host driver DAG.
    dag = (
        (root / "chem" / "scream_atm_initProc_dag.np2.dot")
        .read_text()
        .splitlines()
    )
    group = next(
        i for i, line in enumerate(dag) if "  tracers [physics_pg2]" in line
    )
    names = re.findall(
        r'<font color="black">([a-z0-9_]+)</font>', dag[group + 1]
    )
    np.testing.assert_array_equal(sorted(names), sorted(catalog))
    untouched = sorted(
        set(catalog) - {"particula_vapor", "particula_precursor"}
    )
    with model(root, "chem") as active, model(root, "zero") as zero:
        for name in untouched:
            np.testing.assert_array_equal(active[name][:], zero[name][:])
    for p in checkpoints(root, "zero"):
        with np.load(p) as f:
            np.testing.assert_array_equal(f["a_in"], f["a_out"])
            np.testing.assert_array_equal(f["b_in"], f["b_out"])
            np.testing.assert_array_equal(f["gain"], 0.0)
    return dict(
        catalog=catalog,
        unchanged=untouched,
        steps=len(checkpoints(root, "zero")),
    )


def budgets(root, name):
    """Compare particle inventories, carried mass and donor records."""
    maxima = np.zeros(4)
    series = []
    previous = None
    for i, path in enumerate(checkpoints(root, name)):
        with np.load(path) as f:
            water_before = f["water_before"]
            after = f["water_after"]
            donor = f["donor_water"]
            weight = f["count"]
            dry = f["mass"]
            liquid = f["liquid"]
            gain = f["gain"]
            errors = [
                abs(
                    (f["a_in"] - f["a_out"]) + (f["b_in"] - f["b_out"]) - gain
                ).max(),
                abs(weight @ (dry - previous) - gain.sum())
                if previous is not None
                else 0.0,
                abs((after - water_before).sum() - donor.sum()),
                abs(
                    after - water_before - f["transported_water"] - donor
                ).max(),
            ]
            maxima = np.maximum(maxima, errors)
            np.testing.assert_allclose(
                f["heat"], 2501000.0 * donor, rtol=0, atol=0
            )
            wet, _ = wet_geometry(dry, liquid)
            series.append(
                [
                    i * 100,
                    float(weight @ liquid),
                    float(np.maximum(donor, 0).sum()),
                    float(np.maximum(-donor, 0).sum()),
                    float(1e9 * np.average(wet, weights=weight)),
                    float(abs(donor / f["air"] * 2501000.0 / 1004.64).max()),
                    float(f["saturated_number_seconds"]),
                ]
            )
            previous = dry
    if len(series) != 61:
        raise ValueError("incomplete water history")
    np.testing.assert_array_less(maxima, 1e-8)
    return dict(
        maxima_kg=dict(
            zip(
                (
                    "cell_gas_reaction",
                    "weighted_particle_dry",
                    "domain_water",
                    "cell_water_including_transport",
                ),
                maxima,
                strict=True,
            )
        ),
        series_columns=[
            "s",
            "particle_water_kg",
            "net_condensing_cells_kg",
            "net_evaporating_cells_kg",
            "number_mean_wet_radius_nm",
            "peak_abs_heating_K",
            "saturated_number_seconds",
        ],
        series=series,
    )


def radiation(root, coefficients):
    """Compute comparable live histories and a fixed-state optics contrast."""
    optics = WetBandOptics(coefficients)
    with netcdf_file(
        coefficients / "rrtmgp-data-sw-g112-210809.nc", mmap=False
    ) as c:
        limits = c.variables["bnd_limits_wavenumber"].data.copy()
    (band,) = np.where(
        (limits[:, 0] <= 1e7 / 550) & (limits[:, 1] > 1e7 / 550)
    )[0]
    series = {}
    for case in ("spa", "dry", "water", "wet"):
        with model(root, case) as h:
            rows = []
            for j in range(1, 62):
                tau = np.asarray(h["aero_tau_sw"][j, :, band, :], dtype=float)
                rows.append(
                    [
                        (j - 1) * 100,
                        tau.sum(axis=1).mean(),
                        np.mean(h["SW_flux_dn"][j, :, -1], dtype=float),
                        float(h["nc"][j].max()),
                    ]
                )
            series[case] = rows
    same = []
    for index in (0, 30, 60):
        with np.load(checkpoints(root, "wet")[index]) as f:
            dry = f["mass"]
            count = f["count"] / 25e6
            wet, frac = wet_geometry(dry, f["liquid"])
            r, _ = wet_geometry(dry, np.zeros_like(dry))
            cells = f["cells"]
            eligible = activation_mask(r, f["temperature"].ravel()[cells])
            ccn = (
                np.bincount(
                    cells, f["count"] * eligible, minlength=f["air"].size
                )
                / f["dry_air"].ravel()
            )
            with model(root, "wet") as host:
                order = np.lexsort((host["lat"][:], host["lon"][:]))
                np.testing.assert_allclose(
                    host["nccn"][index + 1, :, :][order].ravel(),
                    ccn,
                    rtol=7e-8,
                    atol=0.0,
                )
            dry_tau = (
                optics.layer_properties(r[:, None], count[:, None])[0][
                    :, band, 0
                ].sum()
                / 100
            )
            wet_tau = (
                optics.wet_properties(wet, count, frac)[0][:, band, 0].sum()
                / 100
            )
            np.testing.assert_allclose(
                wet_tau, series["wet"][index][1], rtol=1e-7
            )
            same.append([index * 100, dry_tau, wet_tau])
    np.testing.assert_array_less(same[-1][1], same[-1][2])
    return dict(
        band_one_based=int(band + 1),
        band_nm=(1e7 / limits[band, ::-1]).tolist(),
        columns=[
            "s",
            "domain_mean_AOD",
            "surface_SW_down_W_m2",
            "max_nc_per_kg",
        ],
        online=series,
        frozen_columns=["s", "dry_AOD", "wet_AOD"],
        frozen=same,
    )


def main():
    """Verify coupled cases and emit figure values."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--coefficients",
        type=Path,
        default=Path("/work/inputdata/atm/scream/init"),
    )
    args = p.parse_args()
    root = args.root
    print(
        json.dumps(
            dict(
                prescribed=prescribed(root),
                chemistry=passive_controls(root),
                matched_restart_steps={
                    k: restarts(root, k) for k in ("wet", "prescribed")
                },
                water=budgets(root, "water"),
                wet=budgets(root, "wet"),
                radiation=radiation(root, args.coefficients),
                frozen_replay=[
                    json.loads(
                        (root / f"frozen-{n}/comparison.json").read_text()
                    )
                    for n in (1, 3)
                ],
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
