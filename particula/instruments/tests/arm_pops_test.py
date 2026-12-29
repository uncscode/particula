"""Exercise both ARM microaospops1m.b1 calibrations on synthetic NetCDF."""

import numpy as np
import pytest
from scipy.io import netcdf_file

pytest.importorskip("polars")
pytest.importorskip("jsonschema")
from particula.data import save_measurement  # noqa: E402
from particula.instruments import (  # noqa: E402
    ARM_AEROSOL_INSTRUMENTS,
    read_arm_aerosol,
)

_PSL = "Calibrated with polystyrene latex spheres (PSL)"
_AS = (
    "Based on calibration with size-selected ammonium sulfate (AS) "
    "n = 1.55 + 0i and a scaled Mie model"
)


def _write_pops(path, *, omit=None, wrong_bounds=False, wrong_axis=False):
    """Give detector bin 8 the two diameter ranges in ARM-TR-328 §1.1.6."""
    with netcdf_file(path, "w") as ds:
        ds.datastream = "sgpmicroaospops1mE13.b1"
        ds.dod_version = "microaospops1m-b1-1.0"
        ds.createDimension("time", 1)
        ds.createDimension("bound", 2)

        def put(name, dims, data, units=None, **attrs):
            if name == omit:
                return
            var = ds.createVariable(name, "d", dims)
            if units:
                var.units = units
            for key, value in attrs.items():
                setattr(var, key, value)
            var[:] = data

        put("time", ("time",), [30], "seconds since 2024-01-01 00:00:00 0:00")
        put("total_N_conc", ("time",), [20], "1/cm^3")
        put("qc_total_N_conc", ("time",), [0], "1")
        for tag, low, high, note in (
            ("", 250, 350, _PSL),
            ("_AS", 469, 540, _AS),
        ):
            axis = "diameter_optical" + tag
            bounds = "diameter_optical_bounds" + tag
            ds.createDimension(axis, 1)
            put(
                axis,
                (axis,),
                [np.sqrt(low * high)],
                "nm",
                bounds="diameter_optical_bounds" if wrong_bounds else bounds,
                calibration="Midpoint: " + note,
            )
            # The PSL bounds inherit nm from the coordinate in ARM DOD 1.0.
            put(
                bounds,
                (axis, "bound"),
                [[low, high]],
                "nm" if tag else None,
                calibration="Bounds: " + note,
            )
            put(
                "dN_dlogDp" + tag,
                ("time", "diameter_optical" if wrong_axis else axis),
                [[20 / np.log10(high / low)]],
                "1/cm^3",
                calibration=note,
            )


def test_pops_calibration_round_trip(tmp_path):
    """The same detector count has different densities on the two grids."""
    path = tmp_path / "pops.nc"
    _write_pops(path)
    pops = next(
        p for p in ARM_AEROSOL_INSTRUMENTS if p.stream == "microaospops1m.b1"
    )
    latex = read_arm_aerosol(path)
    sulfate = pops.read(path, pops_calibration="ammonium_sulfate")
    assert (
        latex.product_id == pops.read(path, pops_calibration="psl").product_id
    )
    assert latex.product_id != sulfate.product_id
    assert latex.manifest["source_sha256"] == sulfate.manifest["source_sha256"]
    for product, selection, tag, low, high, note in (
        (latex, "psl", "", 250, 350, _PSL),
        (sulfate, "ammonium_sulfate", "_AS", 469, 540, _AS),
    ):
        saved = save_measurement(product, tmp_path / selection)
        assert saved.product_id == product.product_id
        assert saved.frame.equals(product.frame)
        profile = saved.manifest["profile"]
        assert profile["pops_calibration"]["material"] == selection
        name = "dN_dlogDp" + tag
        axis = "diameter_optical" + tag
        bounds = "diameter_optical_bounds" + tag
        assert profile["spectrum"]["name"] == name
        assert profile["pops_calibration"]["source"] == {
            name: note,
            axis: "Midpoint: " + note,
            bounds: "Bounds: " + note,
        }
        (grid,) = saved.grids.values()
        assert grid["source_coordinate"] == axis
        assert grid["source_bounds"] == bounds
        np.testing.assert_allclose(
            np.array(grid["bounds_m"]) * 1e9, [[low, high]]
        )
        density = saved.frame[name][0][0]
        assert density * np.log10(high / low) == pytest.approx(20e6)
        bins = saved.bin_number_concentration().collect()
        np.testing.assert_allclose(bins[0, -1], [20e6])
        assert saved.frame["total_N_conc"][0] == 20e6


@pytest.mark.parametrize(
    "missing",
    ["dN_dlogDp_AS", "diameter_optical_AS", "diameter_optical_bounds_AS"],
)
def test_missing_pops_alternative(tmp_path, missing):
    """An incomplete alternative cannot replace or disrupt the PSL default."""
    path = tmp_path / "pops.nc"
    _write_pops(path, omit=missing)
    total = read_arm_aerosol(path).integrated_number().collect()
    assert total[0, -1] == pytest.approx(20e6)
    with pytest.raises(ValueError, match=missing):
        read_arm_aerosol(path, pops_calibration="ammonium_sulfate")


@pytest.mark.parametrize("error", ["wrong_bounds", "wrong_axis"])
def test_pops_mixed_calibrations(tmp_path, error):
    """Equal bin counts cannot justify substituting the PSL grid."""
    path = tmp_path / "pops.nc"
    _write_pops(path, **{error: True})
    with pytest.raises(
        ValueError, match="diameter_optical_bounds_AS|dN_dlogDp_AS"
    ):
        read_arm_aerosol(path, pops_calibration="ammonium_sulfate")
