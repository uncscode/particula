"""Extract comparable SPA and Particula fields from two CASS histories."""

import argparse
import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from particula.coupling.eamxx import GRAVITY
from scripts.eamxx.measure import model


def measure(history, band):
    """Use the physics grid and index t=1 as the first aerosol exchange."""
    x, y = (np.asarray(history[k][:], dtype=float) for k in ("lon", "lat"))
    east, north = np.unique(x), np.unique(y)
    np.testing.assert_array_equal(east, np.arange(2500, 50000, 5000))
    np.testing.assert_array_equal(north, east)
    order = np.lexsort((x, y))
    np.testing.assert_array_equal(x[order], np.tile(east, len(north)))
    np.testing.assert_array_equal(y[order], np.repeat(north, len(east)))
    t = np.asarray(history["time"][1:]) * 86400
    np.testing.assert_allclose(t, np.arange(1, 62) * 100, atol=1e-6, rtol=0)
    rows, maps = [], {}
    for i in range(61):
        j = i + 1
        dry_dp = np.asarray(history["pseudo_density_dry"][j], dtype=float)
        number = np.asarray(history["nccn"][j], dtype=float)
        tau = np.asarray(history["aero_tau_sw"][j, :, band, :], dtype=float)
        nc = np.asarray(history["nc"][j], dtype=float)
        sw = np.asarray(history["SW_flux_dn"][j, :, -1], dtype=float)
        if not (dry_dp > 0).all() or not (number >= 0).all():
            raise ValueError("invalid layer mass or CCN")
        col_ccn = (number * dry_dp / GRAVITY).sum(axis=1)
        rows.append([i * 100, tau.sum(axis=1).mean(), nc.max(), sw.mean()])
        if i in (0, 30, 60):
            maps[str(i * 100)] = col_ccn[order].reshape(10, 10).tolist()
    return dict(ccn_column_per_m2=maps, series=rows)


def main():
    """Check the initial atmosphere and extract plotted values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("sw_coefficients", type=Path)
    args = parser.parse_args()
    with Dataset(args.sw_coefficients) as c:
        limits = np.asarray(c["bnd_limits_wavenumber"][:])
    target = 1e7 / 550  # cm^-1
    (band,) = np.flatnonzero((limits[:, 0] <= target) & (target < limits[:, 1]))
    with model(args.root, "spa") as spa, model(args.root, "active") as active:
        for key in ("lon", "lat", "time"):
            np.testing.assert_array_equal(spa[key][:], active[key][:])
        for key in ("T_mid", "qv", "qc", "nc", "horiz_winds", "p_mid"):
            np.testing.assert_array_equal(spa[key][0], active[key][0])
        for h in (spa, active):
            if h["aero_tau_sw"].dimensions != ("time", "ncol", "swband", "lev"):
                raise ValueError("unexpected aerosol optics layout")
            if not np.all(np.diff(h["p_mid"][1], axis=-1) > 0):
                raise ValueError("expected surface at last vertical interface")
        result = dict(
            model="CASS doubly periodic CPU, 2 ranks, 100 s between exchanges",
            e3sm_revision="133ed82653f5505db0f6ccccddecbb2e52f25278",
            band_one_based=int(band + 1),
            band_range_nm=(1e7 / limits[band, ::-1]).tolist(),
            raster="5 km cells; rows south to north; columns west to east",
            series_columns=[
                "seconds_since_first_callback",
                "mean_column_aerosol_optical_depth",
                "max_gridcell_droplets_per_kg",
                "mean_surface_downward_SW_W_m2",
            ],
            spa=measure(spa, band),
            particula=measure(active, band),
        )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
