"""Offline decoding tests for named dimensions and aerosol science fields."""

import numpy as np
import pytest
from particula.instruments.earthdata_array import (
    earthdata_array_dimensions,
    read_earthdata_array,
)


def test_pace_scaled_aod_and_original_qa(tmp_path):
    """Separate the spectral AOD packing from the categorical OCI QA channel."""
    nc = pytest.importorskip("netCDF4")
    path = tmp_path / "PACE_OCI.20240101T120000.L2.AER_UAA.V3_1.nc"
    with nc.Dataset(path, "w") as f:
        axes = ("number_of_lines", "pixels_per_line", "Wavelength_Used_all")
        for name, size in zip(axes, (1, 2, 3), strict=True):
            f.createDimension(name, size)
        bands = f.createVariable(axes[2], "f4", (axes[2],))
        bands[:] = [550, 670, 865]
        bands.units = "nm"
        geo = f.createGroup("geolocation_data")
        for name in ("latitude", "longitude"):
            geo.createVariable(name, "f4", axes[:2])[:] = [[10, 11]]
        scan = f.createGroup("scan_line_attributes")
        scan.createVariable("scantime", "f8", axes[:1])[:] = [20]
        science = f.createGroup("geophysical_data")
        aod = science.createVariable(
            "Aerosol_Optical_Depth", "i2", axes, fill_value=-9999
        )
        aod[:] = [[[10, 11, 12], [-9999, 21, 22]]]
        aod.scale_factor = 0.001
        aod.units = "1"
        qa = science.createVariable(
            "Quality_flag_Aerosol_Optical_Depth", "i2", axes[:2]
        )
        qa[:] = [[2, 3]]
        qa.scale_factor = 0.001
        qa.units = "km"
    assert earthdata_array_dimensions(path) == dict(
        zip(axes, (1, 2, 3), strict=True)
    )
    window = {"pixels_per_line": slice(1, 2)}
    result = read_earthdata_array(path, window=window)
    depth = result.fields["geophysical_data/Aerosol_Optical_Depth"]
    assert depth.dimensions == axes and depth.values.mask[0, 0, 0]
    assert depth.values[0, 0, 1] == pytest.approx(0.021)
    flag = result.fields["geophysical_data/Quality_flag_Aerosol_Optical_Depth"]
    assert flag.values.item() == 3 and flag.units == "archive_code"
    np.testing.assert_equal(
        result.fields["geolocation_data/latitude"].values, [[11]]
    )
    # NetCDF adds the offset after scaling. The fill code stays masked.
    with nc.Dataset(path, "a") as f:
        f["geophysical_data/Aerosol_Optical_Depth"].add_offset = 0.1
    full = read_earthdata_array(path)
    depth = full.fields["geophysical_data/Aerosol_Optical_Depth"]
    assert depth.dimensions == axes and depth.units == "1"
    np.testing.assert_allclose(
        depth.values.filled(np.nan),
        [[[0.110, 0.111, 0.112], [np.nan, 0.121, 0.122]]],
        atol=0,
        rtol=1e-14,
    )
    bands = full.fields["Wavelength_Used_all"]
    assert bands.dimensions == (axes[2],) and bands.units == "nm"
    np.testing.assert_array_equal(bands.values, [550, 670, 865])
    with pytest.raises(ValueError, match="dimension"):
        read_earthdata_array(path, window={"unknown": slice(1)})
    with pytest.raises(ValueError, match="contiguous"):
        read_earthdata_array(
            path, window={"pixels_per_line": slice(None, None, 2)}
        )
    with pytest.raises(ValueError, match="Empty"):
        read_earthdata_array(path, window={"pixels_per_line": slice(3, 4)})
    with pytest.raises(ValueError, match="variables"):
        read_earthdata_array(path, variables=("absent",))


def test_modis_offset_convention(tmp_path):
    """HDF4 offsets are subtracted in the packed domain before scaling."""
    hdf = pytest.importorskip("pyhdf.SD")
    path = tmp_path / "MOD04_L2.A2023001.1200.061.123.hdf"
    f = hdf.SD(str(path), hdf.SDC.WRITE | hdf.SDC.CREATE)
    for name in (
        "Optical_Depth_Land_And_Ocean",
        "Latitude",
        "Longitude",
        "Land_Ocean_Quality_Flag",
        "Scan_Start_Time",
    ):
        var = f.create(name, hdf.SDC.INT16, (1, 3))
        var.dim(0).setname("along")
        var.dim(1).setname("across")
        var[:] = np.array([[13, -999, 200]], dtype="i2")
        var.attr("_FillValue").set(hdf.SDC.INT16, -999)
        var.attr("valid_range").set(hdf.SDC.INT16, [-10, 100])
        var.scale_factor = 0.01
        var.add_offset = 3.0
        var.endaccess()
    f.end()
    out = read_earthdata_array(path)
    depth = out.fields["Optical_Depth_Land_And_Ocean"].values
    np.testing.assert_allclose(depth.filled(np.nan), [[0.1, np.nan, np.nan]])


def test_array_profile_coverage():
    """Give every profiled collection a public granule and reference cell."""
    import csv
    from pathlib import Path

    from particula.data.sources.earthdata_catalog import aerosol_products
    from particula.instruments._earthdata_profiles import _PROFILES

    folder = Path(__file__).parent
    with (folder / "earthdata_array_cells.csv").open() as f:
        cells = list(csv.DictReader(f))
    assert {cell["collection"] for cell in cells} == set(_PROFILES)
    with (folder / "earthdata_archive_files.csv").open() as f:
        files = list(csv.DictReader(f))
    assert {row["collection_id"] for row in files} == {
        product.collection_id for product in aerosol_products()
    }
    assert {row["granule"] for row in cells} <= {f["granule_id"] for f in files}


def test_cpl_layer_window(tmp_path):
    """Apply each profile's layer count at the original column offset."""
    nc = pytest.importorskip("netCDF4")
    path = tmp_path / "FIREXAQ-CPL-L2-LAY_ER2_20190815_R0.h5"
    with nc.Dataset(path, "w") as f:
        f.createDimension("scan", 2)
        f.createDimension("slots", 4)
        f.createDimension("points", 3)
        f.createGroup("metadata_parameters").createVariable("File_Year", "i4")[
            ...
        ] = 2019
        geo = f.createGroup("geolocation")
        track = ("scan", "points")
        geo.createVariable("CPL_Latitude", "f4", track)[:] = 45
        geo.createVariable("CPL_Longitude", "f4", track)[:] = -105
        layers = f.createGroup("layer_descriptor")
        layers.createVariable("Profile_Decimal_Julian_Day", "f8", track)[:] = (
            227
        )
        layers.createVariable("Number_Layers", "i4", ("scan",))[:] = [2, 4]
        axes = ("scan", "slots")
        layers.createVariable("Extinction_QC_Flag_532", "i4", axes)[:] = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
        ]
        top = layers.createVariable(
            "Layer_Top_Altitude", "f4", axes, fill_value=-9999
        )
        top.units = "km"
        top[:] = [[6, 4, 3, 2], [8, 7, -9999, 1]]
    field = "layer_descriptor/Layer_Top_Altitude"
    result = read_earthdata_array(
        path, variables=(field,), window={"layer": slice(1, 4)}
    )
    altitude = result.fields[field]
    assert altitude.dimensions == ("profile", "layer") and altitude.units == "m"
    np.testing.assert_array_equal(
        altitude.values.filled(np.nan),
        [[4000, np.nan, np.nan], [7000, np.nan, 1000]],
    )
    flags = result.fields["layer_descriptor/Extinction_QC_Flag_532"]
    np.testing.assert_array_equal(
        flags.values.filled(-1), [[1, -1, -1], [5, 6, 7]]
    )
