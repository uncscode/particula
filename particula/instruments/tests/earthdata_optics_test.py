"""Verify native AOD window layout, time support, masking and packing."""

from datetime import datetime, timezone

import numpy as np
import pytest
from particula import citations
from particula.instruments.earthdata_optics import (
    read_maiac_aod,
    read_merra2_aod,
    read_merra2_diagnostic,
)


@pytest.mark.parametrize(
    ("product", "support"),
    [("M2TMNXAER", "monthly_mean"), ("M2T1NXAER", "hourly_mean")],
)
def test_merra2_aod(tmp_path, product, support):
    """Decode each model period and keep native axes and fill masks."""
    nc = pytest.importorskip("netCDF4")
    path = tmp_path / "renamed.nc4"
    with nc.Dataset(path, "w") as f:
        f.ShortName = product
        f.VersionID = "5.12.4"
        for key, values in (
            ("time", [0, 60]),
            ("lat", [-5, 5]),
            ("lon", [3, 4, 5]),
        ):
            f.createDimension(key, len(values))
            axis = f.createVariable(
                key, "i4" if key == "time" else "f8", (key,)
            )
            axis[:] = values
        f["time"].setncatts(
            {"valid_range": np.array([-1e15, 1e15], dtype="f4")}
        )
        f["time"].units = "minutes since 2000-01-01 00:30:00"
        v = f.createVariable(
            "TOTEXTTAU", "i2", ("time", "lat", "lon"), fill_value=-9999
        )
        v[:] = [[[1, 2, 3], [4, 5, 6]], [[7, 8, -9999], [10, 11, 12]]]
        v.scale_factor = 0.01
        v.units = "1"
        for name, units in (("SO4CMASS", "kg m-2"), ("SO4SMASS", "kg m-3")):
            mass = f.createVariable(name, "f8", ("time", "lat", "lon"))
            mass.units = units
            mass[1, 0, 0] = 1.5e-7
    for name, units in (("SO4CMASS", "kg m-2"), ("SO4SMASS", "kg m-3")):
        field = read_merra2_diagnostic(
            path,
            variable=name,
            time_index=1,
            rows=slice(0, 1),
            columns=slice(0, 1),
        )
        assert field.units == units and field.variable == name
        np.testing.assert_array_equal(field.values, [[1.5e-7]])
    result = read_merra2_aod(path, time_index=1, columns=slice(1, 3))
    np.testing.assert_allclose(result.values, [[0.08, np.nan], [0.11, 0.12]])
    np.testing.assert_array_equal(result.y, [-5, 5])
    np.testing.assert_array_equal(result.x, [4, 5])
    assert result.time_support == support and result.quality_flags is None
    assert result.time_utc == datetime(2000, 1, 1, 1, 30, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="index"):
        read_merra2_aod(path, time_index=-1)
    with pytest.raises(ValueError, match="empty"):
        read_merra2_aod(path, time_index=0, rows=slice(5, 6))
    with nc.Dataset(path, "a") as f:
        f.VersionID = "unqualified"
    with pytest.raises(ValueError, match="5.12.4"):
        read_merra2_aod(path, time_index=0)


def test_maiac_window(tmp_path):
    """Keep only in-range clear-land best retrievals from the tile window."""
    hdf = pytest.importorskip("pyhdf.SD")
    path = tmp_path / "tile.hdf"
    f = hdf.SD(str(path), hdf.SDC.WRITE | hdf.SDC.CREATE)
    f.attr("CoreMetadata.0").set(
        hdf.SDC.CHAR8,
        'OBJECT = LOCALGRANULEID\nNUM_VAL = 1\nVALUE = "MCD19A2.A2025001.h08v05.061.12345.hdf"',
    )
    f.attr("StructMetadata.0").set(hdf.SDC.CHAR8, "test grid")
    f.Orbit_time_stamp = "20250011655T"
    raw = [[10, -10, 15, 99], [10, -999, 111, 112], [10, 20, 30, 40]]
    flags = [[1, 1, 0, 1], [1, 1, 1, 1], [1, 9, 257, 1]]
    for field, dtype, array in [
        ("AOD_QA", hdf.SDC.UINT16, np.array([flags], dtype=np.uint16)),
        ("Optical_Depth_055", hdf.SDC.INT16, np.array([raw], dtype=np.int16)),
    ]:
        var = f.create(field, dtype, (1, 3, 4))
        for i, name in enumerate(
            ("Orbits:grid1km", "YDim:grid1km", "XDim:grid1km")
        ):
            var.dim(i).setname(name)
        var[:] = array
        if field == "Optical_Depth_055":
            var.attr("_FillValue").set(dtype, -999)
            var.attr("valid_range").set(dtype, [-10, 110])
            var.scale_factor = 0.001
            var.add_offset = 0.0
        var.endaccess()
    f.end()
    with citations.collect() as run:
        result = read_maiac_aod(path, orbit=0, columns=slice(1, 4))
    assert run.cite().snapshots()[0].data()["observed"] == ["instrument.maiac"]
    uses = run.cite().data()["works"]["NASA.MCD19A2.061"]["uses"]
    assert [(u["category"], u["priority"]) for u in uses] == [("Dataset", "P1")]
    np.testing.assert_allclose(
        result.values,
        [
            [-0.01, np.nan, 0.099],
            [np.nan, np.nan, np.nan],
            [np.nan, np.nan, 0.04],
        ],
    )
    np.testing.assert_array_equal(result.quality_flags, np.array(flags)[:, 1:])
    np.testing.assert_array_equal(result.x, [1, 2, 3])
    assert result.time_utc == datetime(2025, 1, 1, 16, 55, tzinfo=timezone.utc)
    assert result.time_support == "overpass" and result.wavelength_nm == 550


@pytest.mark.parametrize(
    ("product", "var", "unit", "level", "support"),
    [
        ("M2I3NVAER", "SO4", "kg kg-1", 0, "instantaneous"),
        ("M2T1NXADG", "BCEM001", "kg m-2 s-1", None, "hourly_mean"),
    ],
)
def test_merra_native_level_and_flux(
    tmp_path, product, var, unit, level, support
):
    """Retain the archive level, unit and sign across distinct times and cells."""
    nc = pytest.importorskip("netCDF4")
    path = tmp_path / "model.nc4"
    dims = ("time", "lat", "lon")
    if level is not None:
        dims = ("time", "lev", "lat", "lon")
    with nc.Dataset(path, "w") as f:
        f.ShortName, f.VersionID = product, "5.12.4"
        coords = {
            "time": [0, 3],
            "lev": [71, 72],
            "lat": [-3, 4],
            "lon": [5, 6, 7],
        }
        for dim in dims:
            f.createDimension(dim, len(coords[dim]))
            f.createVariable(dim, "f8", (dim,))[:] = coords[dim]
        f["time"].units = "hours since 1980-01-01"
        field = f.createVariable(var, "f8", dims, fill_value=-9999)
        field.units = unit
        field[:] = 7e-12
        # A signed sentinel checks that the budget reader preserves polarity.
        target = (1, 1) if level is not None else (1,)
        field[target] = [
            [1e-12, -9999, 2e-12],
            [3e-12, 4e-12, 5e-12 if level is not None else -5e-12],
        ]
    got = read_merra2_diagnostic(
        path, variable=var, time_index=0, level_index=level
    )
    assert got.units == unit and got.time_support == support
    assert got.model_level == (71 if level is not None else None)
    np.testing.assert_array_equal(got.values, np.full((2, 3), 7e-12))
    selected = read_merra2_diagnostic(
        path,
        variable=var,
        time_index=1,
        level_index=1 if level is not None else None,
        columns=slice(1, 3),
    )
    assert selected.model_level == (72 if level is not None else None)
    np.testing.assert_array_equal(selected.latitude, [-3, 4])
    np.testing.assert_array_equal(selected.longitude, [6, 7])
    assert selected.time_utc == datetime(1980, 1, 1, 3, tzinfo=timezone.utc)
    np.testing.assert_array_equal(
        selected.values,
        [[np.nan, 2e-12], [4e-12, 5e-12 if level is not None else -5e-12]],
    )
    with pytest.raises(ValueError, match="level"):
        read_merra2_diagnostic(path, variable=var, time_index=0, level_index=2)


def test_maiac_edition_citations(monkeypatch):
    """Exercise the collection gate even without the optional HDF4 library."""
    import sys
    from unittest.mock import MagicMock

    hdf = MagicMock()
    monkeypatch.setitem(sys.modules, "pyhdf.SD", hdf)
    tile = hdf.SD.return_value
    metadata = {"Orbit_time_stamp": "20250011655T", "StructMetadata.0": "grid"}
    tile.attributes.return_value = metadata
    field = tile.select.return_value
    field.info.return_value = ("grid", 3, (1, 1, 1))
    field.dimensions.return_value = [
        "Orbits:grid1km",
        "YDim:grid1km",
        "XDim:grid1km",
    ]
    field.__getitem__.return_value = np.array([[1]])
    field.attributes.return_value = {
        "_FillValue": -999,
        "valid_range": (-10, 110),
        "scale_factor": 0.001,
        "add_offset": 0.0,
    }
    metadata["CoreMetadata.0"] = (
        'OBJECT = LOCALGRANULEID NUM_VAL = 1 VALUE = "MCD19A2.A2025001.h08v05.006.12345.hdf"'
    )
    with (
        citations.collect() as rejected,
        pytest.raises(ValueError, match="MCD19A2"),
    ):
        read_maiac_aod("tile.hdf", orbit=0)
    assert not rejected.cite().data()["works"]
    metadata["CoreMetadata.0"] = metadata["CoreMetadata.0"].replace(
        ".006.", ".061."
    )
    with citations.collect() as run:
        read_maiac_aod("tile.hdf", orbit=0)
    works = run.cite().data()["works"]
    assert {
        (key, use["category"], use["priority"])
        for key, work in works.items()
        for use in work["uses"]
    } == {
        ("NASA.MCD19A2.061", "Dataset", "P1"),
        ("Particula", "Software", "P1"),
        ("LyapustinWangMAIAC61", "Definition", "P2"),
    }
