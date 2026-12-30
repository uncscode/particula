"""Small archive fixtures for geophysical units and sampling fidelity."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.io import netcdf_file

pytest.importorskip("polars")

import polars as pl
from particula import citations
from particula.instruments._arm_netcdf import _decoded, _file_times
from particula.instruments._icartt import read_flight_table
from particula.instruments.earthdata_array import _decode, _raw_window
from particula.instruments.earthdata_intercomparison import (
    read_atom_intercomparison,
)
from particula.instruments.earthdata_station import read_safari_aeronet
from particula.instruments.earthdata_surface import (
    read_gfed_emissions,
    read_sedac_component,
    read_sedac_pm25,
)


class _Variable:
    """In-memory array with the metadata used by the reader under test."""

    def __init__(self, values, **attrs):
        self._values = values
        self.shape = values.shape
        self.dtype = values.dtype
        self.__dict__.update(attrs)
        self.auto_maskandscale = True

    def __getitem__(self, key):
        return self._values[key]

    def set_auto_maskandscale(self, enabled):
        """Record whether the reader explicitly requests packed samples."""
        self.auto_maskandscale = enabled


class _Dataset(dict):
    """Small map of named variables and NetCDF groups."""


def test_sedac_global_pm_mass_concentration_on_native_grid(
    tmp_path, monkeypatch
):
    """Preserve asymmetric degrees, one missing cell, and µg/m³ to kg/m³."""
    dataset = _Dataset(
        GWRPM25=_Variable(
            np.ma.array(
                [[50, 5, 10], [80, 20, 30]],
                mask=[[False, True, False], [False, False, False]],
            ),
            dimensions=("lat", "lon"),
            units=r"[\mug/m^3]",
        ),
        lat=np.array([-18.0, 13.0]),
        lon=np.array([23.0, 45.0, 67.0]),
    )
    dataset.Filename = "test.V5GL04.annual"
    dataset.Start_Date = "2016-01-01"
    monkeypatch.setitem(
        sys.modules,
        "netCDF4",
        SimpleNamespace(Dataset=lambda _: nullcontext(dataset)),
    )
    output = read_sedac_pm25(tmp_path / "test.nc", columns=slice(1, 3))
    assert_allclose(
        output.values, [[np.nan, 1e-8], [2e-8, 3e-8]], rtol=1e-14, atol=0
    )
    assert_array_equal(output.latitude, [-18, 13])
    assert_array_equal(output.longitude, [45, 67])
    assert (output.year, output.species) == (2016, "PM2.5")


def test_sedac_component_uses_selected_species_and_mass_units(
    tmp_path, monkeypatch
):
    """Use the organic-carbon lane with its own geolocation and SI conversion."""
    table = pl.DataFrame(
        {
            "lat": [20.0, 21.0, 24.0],
            "lon": [-115.0, -110.0, -105.0],
            "final.predicted.oc": [25.0, 0.5, 2.5],
            "final.predicted.ec": [5.0, 1.0, 4.0],
        }
    )

    def read_r(_path, *, output_format, row_offset, row_limit):
        assert output_format == "polars"
        return {None: table.slice(row_offset, row_limit)}

    monkeypatch.setitem(sys.modules, "pyreadr", SimpleNamespace(read_r=read_r))
    output = read_sedac_component(
        tmp_path / "aqdh_pm25component_oc_2018_non_urban.rds",
        start_row=1,
        row_count=2,
    )
    assert_allclose(output.values, [5e-10, 2.5e-9], rtol=1e-14, atol=0)
    assert_array_equal(output.latitude, [21, 24])
    assert_array_equal(output.longitude, [-110, -105])
    assert (output.species, output.year, output.resolution) == (
        "OC",
        2018,
        "1 km",
    )


def test_gfed_monthly_species_mass_closes_across_unequal_cells(
    tmp_path, monkeypatch
):
    """Use the fire-type mixture per cell before converting g/kg to kg/kg."""
    factors = tmp_path / "factors.csv"
    factors.write_text(
        "Species,SAVA,BORF,TEMF,DEFO,PEAT,AGRI\nCO,100,200,400,800,1200,1600\n"
    )
    biomes = {
        "SAVA": [1, 0.25, 0],
        "BORF": [0, 0, 0.10],
        "TEMF": [0, 0.75, 0],
        "DEFO": [0, 0, 0.25],
        "PEAT": [0, 0, 0.50],
        "AGRI": [0, 0, 0.15],
    }
    dataset = {
        "emissions/03": {
            "DM": _Variable(
                np.array([[0.5, 2.0, 4.0]]), units="kg DM / m^2 / month"
            ),
            **{
                f"partitioning/DM_{key}": np.array([shares])
                for key, shares in biomes.items()
            },
        },
        "ancill/grid_cell_area": np.array([[1e6, 2e6, 5e6]]),
        "ancill/basis_regions": np.array([[1, 4, 7]]),
        "lat": np.array([[37, 37, 37]]),
        "lon": np.array([[11, 12, 13]]),
    }
    monkeypatch.setitem(
        sys.modules,
        "netCDF4",
        SimpleNamespace(Dataset=lambda _: nullcontext(dataset)),
    )
    result = read_gfed_emissions(
        tmp_path / "GFED4.1s_2005.hdf5",
        factors,
        species="CO",
        month=3,
        columns=slice(1, 3),
    )
    # The two mixtures give 325 and 1060 grams per kg of dry matter.
    assert_allclose(result.mass_per_area, [[0.65, 4.24]], rtol=1e-14, atol=0)
    assert_allclose(
        np.sum(result.mass_per_area * result.cell_area_m2),
        22.5e6,
        rtol=1e-14,
        atol=0,
    )
    assert_array_equal(result.basis_region, [[4, 7]])
    assert_array_equal(result.longitude, [[12, 13]])


def test_safari_retains_band_labels_and_zero_column_optical_depth(tmp_path):
    """AOD is dimensionless, with a distinct missing code in each band."""
    path = tmp_path / "safari.zip"
    member = "station.csv"
    with ZipFile(path, "w") as archive:
        archive.writestr(
            member,
            "SAFARI 2000 AERONET data\n"
            "Site : Test,Lat=-18.5,Long=34.2\n"
            "Level 2.0. Quality Assured Data.\n"
            "Date,Time,AOT_870,Water,AOT_440,AOT_675\n"
            "2000-09-22,12:04:00,0.00,2.1,-100,0.22\n"
            "2000-09-22,12:09:00,0.29,2.5,0.41,-100\n",
        )
    with citations.collect() as run:
        result = read_safari_aeronet(path, member=member)
    assert run.cite().snapshots()[0].data()["observed"] == ["instrument.safari"]
    assert_array_equal(result.wavelength_nm, [870, 440, 675])
    assert_array_equal(result.values, [[0, np.nan, 0.22], [0.29, 0.41, np.nan]])
    assert_array_equal(
        result.time_utc,
        np.array(
            ["2000-09-22T12:04:00", "2000-09-22T12:09:00"], "datetime64[s]"
        ),
    )


def test_arm_numeric_decode_keeps_packed_quality_domain(tmp_path):
    """Reject both declared missing codes before translating to SI values."""
    path = tmp_path / "packed.cdf"
    with netcdf_file(path, "w") as dataset:
        dataset.createDimension("sample", 7)
        var = dataset.createVariable("sample", "h", ("sample",))
        var[:] = [-32767, -2, 0, 3, 4, 8, 9]
        var.missing_value = np.array([3, 4], dtype="i2")
        var.valid_range = np.array([0, 8], dtype="i2")
        var.scale_factor, var.add_offset = 0.25, 11.0
    with netcdf_file(path, "r", mmap=False) as dataset:
        got = _decoded(dataset.variables["sample"])
    assert_array_equal(got, [np.nan, np.nan, 11, np.nan, np.nan, 13, np.nan])


def test_arm_clock_origin_with_offset_preserves_subsecond_utc(tmp_path):
    """Convert the reference epoch to UTC before applying signed offsets."""
    path = tmp_path / "clock.cdf"
    with netcdf_file(path, "w") as dataset:
        dataset.createDimension("time", 3)
        var = dataset.createVariable("time", "d", ("time",))
        var.units = "seconds since 2025-01-01 00:00:00+05:30"
        var[:] = [-1.25, 0, 0.125]
    with netcdf_file(path, "r", mmap=False) as dataset:
        got = _file_times(dataset.variables["time"])
    assert_array_equal(
        got,
        np.array(
            [
                "2024-12-31T18:29:58.750",
                "2024-12-31T18:30",
                "2024-12-31T18:30:00.125",
            ],
            dtype="datetime64[ns]",
        ),
    )


def test_flight_quality_codes_are_raw_not_calibrated_values(tmp_path):
    """A valid signed observation may numerically equal a raw flag after scaling."""
    path = tmp_path / "flight.ict"
    header = [
        "PI",
        "NASA",
        "test aircraft",
        "test flight",
        "1,1",
        "2025,1,1,2025,1,2",
        "1",
        "utc, seconds since midnight",
        "2",
        "2,0.5",
        "-90,-99",
        "w, m/s",
        "T, K",
        "0",
        "4",
        "LLOD_FLAG:-8",
        "ULOD_FLAG:-7",
        "DATA_INFO:test",
        "REVISION:R0",
        "utc,w,T",
    ]
    path.write_text(
        f"{len(header) + 1},1001\n"
        + "\n".join(header)
        + "\n0,-4,560\n0.125,-8,-99\n0.25,-7,562\n"
    )
    result = read_flight_table(path)
    assert_array_equal(
        result.values, [[-8, 280], [np.nan, np.nan], [np.nan, 281]]
    )
    assert_array_equal(result.flags, [[0, 0], [2, 1], [3, 0]])


def test_atom_comparison_integrates_nonuniform_log_diameter_bins(tmp_path):
    """Convert both nonuniform dry-size bins from dN/dlog10 D per cm³."""
    table = tmp_path / "ATom1_final_dndlogd.txt"
    table.write_text("final_dndlogd\n50\t100\n")
    params = tmp_path / "ATom1_SDparams.txt"
    params.write_text("Time_UTC\tG_LAT\tg_long_360\tPW\n3600\t57\t251\t580\n")
    grid = tmp_path / "diameters.txt"
    # Bin edges follow 10**(1, 1.1, 1.4) in nm, with widths 0.1 and 0.3.
    grid.write_text(
        "final_dlogd\tfinal_diam_image_nm\tfinal_diam_nm\n"
        "0.1\t10.0\t11.2\n"
        "0.3\t12.589254118\t17.8\n"
        "0\t25.118864315\t0\n"
    )
    with citations.collect() as run:
        result = read_atom_intercomparison(
            table, diameters=grid, rows=slice(0, 1), flight_parameters=params
        )
    assert run.cite().snapshots()[0].data()["observed"] == [
        "instrument.atom.observed"
    ]
    assert_allclose(result.number_per_bin_m3, [[5e6, 30e6]], rtol=1e-14, atol=0)
    assert_allclose(
        result.edges_m,
        [10e-9, 12.589254118e-9, 25.118864315e-9],
        rtol=1e-14,
        atol=0,
    )
    assert_array_equal(result.pressure_pa, [58000])


def test_earthdata_unsigned_packing_preserves_sample_and_attribute_byte_order():
    """Reinterpret legacy signed words without swapping bits in metadata."""
    order = ">" if np.little_endian else "<"
    raw = _Variable(np.array([[128, 256, -256, -2]], dtype=f"{order}i2"))
    attrs = {
        "_Unsigned": "true",
        "_FillValue": np.int16(-2),
        "valid_range": np.array([0, -256], dtype=f"{order}i2"),
    }
    values, metadata = _raw_window(
        raw, attrs, False, (slice(None), slice(1, 4))
    )
    assert raw.auto_maskandscale is False
    assert values.dtype.kind == "u"
    assert_array_equal(values, [[256, 65280, 65534]])
    assert metadata["_FillValue"] == 65534
    assert_array_equal(metadata["valid_range"], [0, 65280])


def test_earthdata_extinction_unpacks_each_convention_before_unit_conversion():
    """HDF4 offset precedes scale, while CF offset follows it."""
    attrs = {"scale_factor": 0.5, "add_offset": 4.0, "units": "1/km"}
    raw = np.array([6, 14], dtype="i2")
    modis, modis_unit = _decode(raw, attrs, True, "Extinction")
    netcdf, netcdf_unit = _decode(raw, attrs, False, "Extinction")
    assert (modis_unit, netcdf_unit) == ("m^-1", "m^-1")
    assert_allclose(modis, [1e-3, 5e-3], rtol=1e-14, atol=0)
    assert_allclose(netcdf, [7e-3, 11e-3], rtol=1e-14, atol=0)


def test_atom_model_preserves_native_counts(tmp_path):
    """Model columns are counts per bin, even when adjacent labels repeat."""
    grid = tmp_path / "diameters.txt"
    grid.write_text(
        "DryDiam_nm\tDryDiamK_nm\n"
        + "".join(f"{k + 5}\t{k}\n" for k in range(10, 420, 10))
    )
    path = tmp_path / "ATom1GEOSsize20160729.txt"
    labels = [f"bin{i:02}" for i in range(1, 41)]
    labels[3] = "bin03"
    counts = np.arange(40)
    counts[17] = -9999
    path.write_text(
        "month day hour minute second latitude longitude pressure(hPa) "
        + " ".join(labels)
        + "\n7 29 12 0 0 57 251 580 "
        + "0 " * 40
        + "\n7 29 12 0 1 58 252 600 "
        + " ".join(map(str, counts))
        + "\n"
    )
    result = read_atom_intercomparison(path, diameters=grid, rows=slice(1, 2))
    assert_array_equal(result.pressure_pa, [60000])
    assert_array_equal(result.time_utc, [np.datetime64("2016-07-29T12:00:01")])
    expected = np.arange(40) * 1e6
    expected[17] = np.nan
    assert_array_equal(result.number_per_bin_m3, expected[None, :])
    assert_allclose(result.diameter_m[[0, 3, 39]], [15e-9, 45e-9, 405e-9])


def test_earthdata_mass_masks_fill_before_conversion():
    """A packed missing concentration must stay missing after SI conversion."""
    mass, units = _decode(
        np.array([5, -9999, 0]),
        {"units": "ug_m-3", "_FillValue": -9999},
        False,
        "BC_SP2",
    )
    assert units == "kg/m^3"
    assert_allclose(mass.filled(np.nan), [5e-9, np.nan, 0], rtol=1e-14, atol=0)
