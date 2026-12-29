"""Exercise ARM SP2 bin, calibration and interval retention offline."""

import hashlib
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from scipy.io import netcdf_file

pl = pytest.importorskip("polars")
pytest.importorskip("jsonschema")
from particula.data import MeasurementCollection, save_measurement  # noqa: E402
from particula.instruments import read_arm_aerosol  # noqa: E402

_EPOCH = "seconds since 2024-01-01 00:00:00 0:00"


def _write(path, *, writer=netcdf_file, medians=True):
    """Use ARM DOD 1.2 dimensions, unequal bins and independent QC codes."""
    with writer(path, "w") as ds:
        ds.datastream = "sgpaossp2bc60sE13.b1"
        ds.dod_version = "aossp2bc60s-b1-1.2"
        ds.Calibration = "Fullerene equivalent AquaDag"
        ds.cal_values = np.array([0.25, 1.5])
        for name, length in (("time", 3), ("bin", 2), ("bound", 2)):
            ds.createDimension(name, length)

        def put(name, dims, values, units=None, **attributes):
            kind = "i" if name.startswith("qc_") else "d"
            v = ds.createVariable(name, kind, dims)
            if units:
                v.units = units
            for key, value in attributes.items():
                setattr(v, key, value)
            v[:] = values

        put("time", ("time",), [30, 90, 210], _EPOCH, bounds="time_bounds")
        put(
            "time_bounds",
            ("time", "bound"),
            [[0, 60], [60, 120], [180, 240]],
            None if medians else "s",
            bound_offsets=np.array([-30.0, 30.0]),
        )
        if medians:
            put(
                "bin",
                ("bin",),
                [0.12, 0.29],
                "um",
                bounds="bin_bounds",
                long_name="SP2 bin size median",
            )
        put(
            "bin_bounds",
            ("bin", "bound"),
            [[0.08, 0.2], [0.2, 0.5]],
            None if medians else "um",
            long_name="SP2 size bin bounds",
        )
        put("sp2_rbc_conc", ("time",), [100, 200, 300], "ng m-3")
        put("qc_sp2_rbc_conc", ("time",), [0, 2, 0], "1")
        put(
            "sp2_cnts",
            ("time", "bin"),
            [[5e7, 1e6], [3e7, 2e6], [-9999, 3e6]],
            "m-3",
            missing_value=-9999.0,
        )
        put(
            "qc_sp2_cnts",
            ("time", "bin"),
            [[0, 0], [0, 2], [0, -9999]],
            "1",
            missing_value=-9999,
        )


@pytest.mark.parametrize("medians", [True, False])
@pytest.mark.parametrize("storage", ["classic", "netcdf4"])
def test_sp2_round_trip(tmp_path, storage, medians):
    """Retain per-bin numbers, original limits, timing and calibration."""
    path = tmp_path / "sp2.nc"
    writer = (
        netcdf_file
        if storage == "classic"
        else pytest.importorskip("netCDF4").Dataset
    )
    _write(path, writer=writer, medians=medians)
    product = read_arm_aerosol(path)
    saved = save_measurement(product, tmp_path / "saved")
    assert saved.product_id == product.product_id
    assert saved.frame.equals(product.frame)
    assert saved.grids == product.grids
    manifest = saved.manifest
    assert (
        manifest["source_sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert manifest["dod_version"] == "aossp2bc60s-b1-1.2"
    profile = manifest["profile"]
    assert profile["sp2_calibration"] == {
        "Calibration": "Fullerene equivalent AquaDag",
        "cal_values": [0.25, 1.5],
    }
    assert profile["averaging"] == {
        "time_unit": _EPOCH,
        "bound_offsets": [-30, 30],
    }
    frame = saved.frame
    assert frame["time_utc"].dt.epoch("s").to_list() == [
        1704067230,
        1704067290,
        1704067410,
    ]
    assert frame["time_bounds_start"].to_list() == [0, 60, 180]
    assert frame["time_bounds_end"].to_list() == [60, 120, 240]
    for index, key in enumerate(("time_bounds_start", "time_bounds_end")):
        assert manifest["context_variables"][key] == {
            "source_variable": "time_bounds",
            "source_index": index,
            "source_unit": _EPOCH if medians else "s",
        }
    assert frame["sp2_rbc_conc"].to_list() == [1e-10, None, 3e-10]
    assert frame["qc_sp2_rbc_conc"].to_list() == [0, 2, 0]
    assert frame["sp2_cnts"].to_list() == [
        [5e7, 1e6],
        [3e7, None],
        [None, None],
    ]
    assert frame["qc_sp2_cnts"].to_list() == [[0, 0], [0, 2], [0, None]]
    spec = profile["spectrum"]
    assert spec["quantity"] == spec["source_quantity"] == "number_per_bin"
    assert spec["source_unit"] == "m-3" and spec["output_unit"] == "1/m^3"
    assert spec["qc_variable"] == "qc_sp2_cnts" and spec["qc_per_bin"]
    assert "integrated_number" not in saved.available_operations()
    grid = saved.grids[frame["grid_id"][0]]
    assert grid["source_bounds"] == "bin_bounds"
    assert grid["bounds_long_name"] == "SP2 size bin bounds"
    np.testing.assert_allclose(
        grid["bounds_m"], [[8e-8, 2e-7], [2e-7, 5e-7]], atol=0
    )
    axis = spec["axis"]
    assert axis["name"] == "bin" and "basis" not in axis
    assert axis["source_unit"] == "um" and axis["output_unit"] == "m"
    if medians:
        assert axis["long_name"] == "SP2 bin size median"
        np.testing.assert_allclose(
            grid["coordinates"]["bin"], [1.2e-7, 2.9e-7], atol=0
        )
    else:
        assert grid["coordinates"] == {} and grid["source_coordinate"] is None

    start = datetime(2024, 1, 1, tzinfo=UTC)
    means = (
        MeasurementCollection({"sp2": saved})
        .select_time(start, start + timedelta(hours=1))
        .average(
            every="1h",
            origin=start,
            weighting="sample",
            fields={"sp2": ["sp2_cnts"]},
        )
        .align_windows(how="grid")
        .collect()
    )
    assert means["sp2.sp2_cnts"].to_list() == [[4e7, 1e6]]
    assert means["sp2.sp2_cnts.n"].to_list() == [[2, 1]]


@pytest.mark.parametrize(
    "revision, name", [("1.0", "SP2_cnts"), ("1.1", "sp2_cnts")]
)
def test_sp2_legacy_counts(tmp_path, revision, name):
    """Earlier revisions can omit QC but any supplied codes still apply."""
    path = tmp_path / "sp2.nc"
    _write(path)
    with netcdf_file(path, "a") as ds:
        ds.dod_version = revision
        ds.cal_values = "source coefficients"
        ds.variables[name] = ds.variables.pop("sp2_cnts")
        del ds.variables["qc_sp2_cnts"]
        del ds.variables["qc_sp2_rbc_conc"]
        if revision == "1.0":
            ds.variables["SP2_rBC_conc"] = ds.variables.pop("sp2_rbc_conc")
    product = read_arm_aerosol(path)
    profile = product.manifest["profile"]
    assert profile["sp2_calibration"]["cal_values"] == "source coefficients"
    assert profile["spectrum"]["qc_variable"] is None
    assert product.frame[name].to_list()[-1] == [None, 3e6]
    with netcdf_file(path, "a") as ds:
        qc = ds.createVariable("qc_" + name, "i", ("time", "bin"))
        qc[:] = [[0, 2], [0, 0], [0, 0]]
    assert read_arm_aerosol(path).frame[name].to_list()[0] == [5e7, None]


@pytest.mark.parametrize("revision", ["1.2", "1.3", ""])
def test_sp2_requires_bin_qc(tmp_path, revision):
    """A valid mass flag cannot stand in for missing bin flags."""
    path = tmp_path / "sp2.nc"
    _write(path)
    with netcdf_file(path, "a") as ds:
        ds.dod_version = revision
        del ds.variables["qc_sp2_cnts"]
    with pytest.raises(
        ValueError, match="Missing required quality flag qc_sp2_cnts"
    ):
        read_arm_aerosol(path)


@pytest.mark.parametrize(
    "bad", ["limits", "overlap", "median", "units", "quantity", "flags"]
)
def test_sp2_invalid_spectrum(tmp_path, bad):
    """Reject incompatible units, malformed grids and mismatched QC."""
    path = tmp_path / "sp2.nc"
    _write(path)
    with netcdf_file(path, "a") as ds:
        v = ds.variables
        if bad == "limits":
            del v["bin_bounds"]
        elif bad == "overlap":
            v["bin_bounds"][1, 0] = 0.19
        elif bad == "median":
            v["bin"][0] = 0.3
        elif bad == "units":
            v["bin_bounds"].units = "nm"
        elif bad == "quantity":
            v["sp2_cnts"].units = "ng m-3"
        else:
            v["qc_sp2_cnts"] = v["qc_sp2_rbc_conc"]
    with pytest.raises(ValueError, match="bin|sp2_cnts"):
        read_arm_aerosol(path)


def test_sp2_mass_only_context(tmp_path):
    """Calibration and timing belong to mass even in a file without bins."""
    path = tmp_path / "mass.nc"
    _write(path)
    with netcdf_file(path, "a") as ds:
        for name in ("sp2_cnts", "qc_sp2_cnts", "bin", "bin_bounds"):
            del ds.variables[name]
        ds.variables["time_bounds"].missing_value = -9999.0
        ds.variables["time_bounds"][1, 0] = -9999
    product = read_arm_aerosol(path)
    profile = product.manifest["profile"]
    assert "spectrum" not in profile and not product.grids
    assert (
        profile["sp2_calibration"]["Calibration"]
        == "Fullerene equivalent AquaDag"
    )
    assert product.frame["time_bounds_start"].to_list() == [0, None, 180]
    assert product.frame["sp2_rbc_conc"].to_list() == [1e-10, None, 3e-10]


@pytest.mark.parametrize("medians", [True, False])
def test_sp2_process_bin_coordinates(tmp_path, medians):
    """Processes can select a valid channel but cannot mix different limits."""
    pytest.importorskip("pint")
    from particula.data import FieldContract, MeasurementProcess

    path = tmp_path / "sp2.nc"
    _write(path, medians=medians)
    product = read_arm_aerosol(path)
    bins = FieldContract("number_per_bin", "1/m^3", axes=("bin",))
    process = MeasurementProcess(
        "example.sp2.first_bin_mean",
        "1",
        inputs={"left": bins, "right": bins},
        output=FieldContract("number_concentration", "1/m^3"),
        output_field="first_bin_mean",
        implementation=lambda left, right: (left.arr.get(0) + right.arr.get(0))
        / 2,
    )
    result = process.execute(left=product, right=product)
    assert result.frame["first_bin_mean"].to_list() == [5e7, 3e7, None]
    assert (
        result.manifest["lineage"]["parents"]["left"]["field"]["grids"]
        == product.grids
    )
    with netcdf_file(path, "a") as ds:
        ds.variables["bin_bounds"][0, 0] = 0.09
    with pytest.raises(ValueError, match="common coordinate grid"):
        process.execute(left=product, right=read_arm_aerosol(path))


def test_sp2_absent_context(tmp_path):
    """Missing calibration and interval metadata stay unknown."""
    path = tmp_path / "sp2.nc"
    _write(path)
    with netcdf_file(path, "a") as ds:
        del ds.variables["time_bounds"]
        for key in ("Calibration", "cal_values", "dod_version"):
            del ds._attributes[key]
    product = read_arm_aerosol(path)
    profile = product.manifest["profile"]
    assert profile["sp2_calibration"] == {}
    assert profile["averaging"] == {"time_unit": _EPOCH}
    assert "time_bounds_start" not in product.frame.columns
    assert "time_bounds_end" not in product.frame.columns
    assert product.frame["sp2_cnts"].to_list()[1] == [3e7, None]
