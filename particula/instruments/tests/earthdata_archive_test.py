"""Archive checks on original NASA assets in PARTICULA_EARTHDATA_SAMPLES."""

import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from particula.instruments.earthdata_optics import (
    read_merra2_aod,
    read_merra2_diagnostic,
)
from particula.instruments.earthdata_station import read_safari_aeronet


def _archive(basename):
    """Locate an optional NASA sample by its original archive basename."""
    directory = os.getenv("PARTICULA_EARTHDATA_SAMPLES")
    if not directory:
        pytest.skip("Set PARTICULA_EARTHDATA_SAMPLES to original NASA files")
    path = Path(directory) / basename
    if not path.is_file():
        pytest.skip(f"Missing optional Earthdata archive sample {basename}")
    return path


@pytest.mark.parametrize(
    ("basename", "index", "aod", "closure_atol"),
    [
        ("MERRA2_100.tavgM_2d_aer_Nx.198001.nc4", 0, 0.0622825734317, 8e-7),
        ("MERRA2_100.tavg1_2d_aer_Nx.19800101.nc4", 23, 0.03881103545, 1.4e-5),
    ],
)
def test_merra_extinction_and_mass_archive(basename, index, aod, closure_atol):
    """Check an AOD cell, component closure and ten species grid windows."""
    path = _archive(basename)
    nc = pytest.importorskip("netCDF4")
    rows, columns = slice(245, 255), slice(112, 122)
    window = dict(time_index=index, rows=rows, columns=columns)
    result = read_merra2_aod(path, **window)
    assert (result.y[0], result.x[0]) == (32.5, -110)
    assert result.values[0, 0] == pytest.approx(aod, abs=1e-10)
    with nc.Dataset(path) as f:
        select = index, rows, columns
        components = sum(
            f[name + "EXTTAU"][select].astype(float)
            for name in ("DU", "BC", "OC", "SU", "SS")
        )
        np.testing.assert_allclose(
            result.values, components, atol=closure_atol, rtol=0
        )
        for prefix in ("DU", "BC", "OC", "SO4", "SS"):
            for suffix in ("CMASS", "SMASS"):
                name = prefix + suffix
                field = read_merra2_diagnostic(path, variable=name, **window)
                np.testing.assert_array_equal(field.values, f[name][select])


def test_merra_budget_archive():
    """Compare black-carbon emission species bins to independent source totals."""
    path = _archive("MERRA2_100.tavg1_2d_adg_Nx.19800101.nc4")
    pytest.importorskip("netCDF4")

    def flux(name):
        """Read the named mass flux on the common budget comparison window."""
        return read_merra2_diagnostic(
            path,
            time_index=0,
            rows=slice(245, 255),
            columns=slice(112, 122),
            variable=name,
        ).values

    np.testing.assert_allclose(
        flux("BCEM001") + flux("BCEM002"),
        flux("BCEMAN") + flux("BCEMBB") + flux("BCEMBF"),
        rtol=0,
        atol=1.2e-15,
    )


def test_merra_model_level_archive():
    """Verify sulfate, air density and layer pressure thickness at level 72."""
    path = _archive("MERRA2_100.inst3_3d_aer_Nv.19800101.nc4")
    pytest.importorskip("netCDF4")
    for field, expected in (
        ("SO4", 1.03003095e-9),
        ("AIRDENS", 1.04931402),
        ("DELP", 1304.85608),
    ):
        diagnostic = read_merra2_diagnostic(
            path,
            time_index=0,
            level_index=71,
            variable=field,
            rows=slice(245, 246),
            columns=slice(112, 113),
        )
        assert diagnostic.model_level == 72
        assert diagnostic.values.item() == float(np.float32(expected))


def test_safari_station_archive():
    """Verify all station files and a valid and missing band at Ascension."""
    path = _archive("aeronet_2000.zip")
    with ZipFile(path) as archive:
        series = [
            read_safari_aeronet(path, member=m) for m in archive.namelist()
        ]
    assert len(series) == 17 and sum(s.values.shape[0] for s in series) == 36753
    site = next(s for s in series if s.site == "Ascension_Island")
    assert site.time_utc[0] == np.datetime64("2000-01-01T12:47:10")
    assert site.values[0, site.wavelength_nm == 500].item() == 0.095303
    assert np.isnan(site.values[0, site.wavelength_nm == 380].item())


@pytest.mark.parametrize(
    ("basename", "rows", "index", "channel", "expected_si"),
    [
        (
            "ACTIVATE-LARGE-AMS_HU25_20200214_R2.ict",
            350,
            182,
            "Org_Ave_IsoK_STP",
            8.37e-10,
        ),
        (
            "ACTIVATE-LARGE-CCN_HU25_20200214_R0.ict",
            10978,
            5424,
            "N_CCN_stdPT",
            438700000.0,
        ),
        (
            "ACTIVATE-LARGE-LAS_HU25_20200214_R3.ict",
            10978,
            5747,
            "nLAS_AmmSO4",
            475330000.0,
        ),
        (
            "ACTIVATE-LARGE-MICROPHYSICAL_HU25_20200214_R3.ict",
            10978,
            5549,
            "CNgt3nm",
            3587200000.0,
        ),
        (
            "ACTIVATE-LARGE-OPTICAL_HU25_20200214_R2.ict",
            10978,
            5459,
            "Sc550_total",
            8.04e-06,
        ),
        (
            "ACTIVATE-LARGE-PILS_HU25_20200214_R1.ict",
            21,
            10,
            "Sodium",
            1.88e-09,
        ),
        (
            "ACTIVATE-LARGE-SMPS_HU25_20200214_R4.ict",
            182,
            104,
            "nSMPS",
            2174670000.0,
        ),
        (
            "CAMP2EX-LARGE-APS_P3B_20190824_R0.ict",
            26085,
            15271,
            "nAPS",
            8620000.0,
        ),
        (
            "KORUSAQ-LARGE-APS_DC8_20160418_R2.ict",
            12292,
            7084,
            "nAPS_stdPT",
            1650000.0,
        ),
        (
            "ORACLES-UND-PCASP_P3_20160824_R0.ict",
            21372,
            10886,
            "SPP200_CH1",
            1141640000.0,
        ),
        (
            "FIREXAQ-AOP-OPTICAL_DC8_20190715_R2.ict",
            12694,
            7482,
            "ext_dry_532",
            1.5799999999999999e-07,
        ),
        (
            "FIREXAQ-AOP-UHSAS-TD_DC8_20190722_R0.ict",
            24746,
            12501,
            "dNdlogDp_UHSAS_1_TD",
            1355000000.0,
        ),
        (
            "PALMS-Chem-Mass_DC8_20160729_R1.ict",
            33840,
            17370,
            "OrgMass_PALMS",
            3.5242000000000004e-11,
        ),
        (
            "PALMS-PartType-Mass_DC8_20160729_R1.ict",
            33840,
            17370,
            "SulfOrgNitMass_PALMS",
            6.0793e-11,
        ),
        (
            "PALMS_DC8_20160729_R4.ict",
            33840,
            17820,
            "SulfOrgNitFrac_PALMS",
            0.81081,
        ),
        (
            "SP2-BC_DC8_20160729_R3.ict",
            33820,
            13348,
            "BC_mass_90_550_nm",
            1.476e-11,
        ),
    ],
)
def test_flight_archive_field(
    basename, rows, index, channel, expected_si, tmp_path
):
    """Compare a scan with the source CSV and round-trip a portable snapshot."""
    path = _archive(basename)
    pytest.importorskip("polars")
    from particula.data import save_measurement
    from particula.instruments import read_earthdata_flight

    flight = save_measurement(
        read_earthdata_flight(path), tmp_path / "snapshot"
    )
    assert flight.frame.height == rows
    if channel == "SPP200_CH1":
        # PCASP supplies actual number per bin.
        values = flight.bin_number_concentration().collect()
        actual = values["bin_number_concentration"][index][0]
    elif channel == "dNdlogDp_UHSAS_1_TD":
        actual = flight.frame["dNdlogDp"][index][0]
    else:
        actual = flight.frame[channel][index]
    np.testing.assert_allclose(actual, expected_si, rtol=1e-12, atol=0)


def _array_cases():
    """Load the reference cells and expected values for the windowed readers."""
    import csv

    with Path(__file__).with_name("earthdata_array_cells.csv").open() as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize(
    "case", _array_cases(), ids=lambda case: case["granule"]
)
def test_array_archive_neighborhood(case):
    """Match an independently unpacked science cell and its valid neighbors."""
    import json

    from particula.instruments.earthdata_array import (
        earthdata_array_dimensions,
        read_earthdata_array,
    )

    path = _archive(case["filename"])
    pytest.importorskip("pyhdf.SD" if path.suffix == ".hdf" else "netCDF4")
    indices = json.loads(case["indices"])
    dimensions = earthdata_array_dimensions(path)
    window = {k: slice(max(0, i - 1), i + 2) for k, i in indices.items()}
    result = read_earthdata_array(path, window=window)
    assert result.product.short_name == case["collection"]
    assert set(indices) <= dimensions.keys()
    target = result.fields[case["variable"]]
    assert target.dimensions == tuple(indices)
    assert target.values.count() == int(case["valid_neighbors"])
    middle = tuple(i - window[k].start for k, i in indices.items())
    np.testing.assert_allclose(
        target.values[middle], float(case["expected_value"]), rtol=1e-6, atol=0
    )
    for field in result.fields.values():
        shape = tuple(
            result.window[k].stop - result.window[k].start
            for k in field.dimensions
        )
        assert field.values.shape == shape


def test_maiac_archive_cell():
    """Verify one independent packed AOD and quality word on the New Mexico tile."""
    from particula.instruments.earthdata_optics import read_maiac_aod

    path = _archive("MCD19A2.A2025001.h08v05.061.2025003005257.hdf")
    pytest.importorskip("pyhdf.SD")
    grid = read_maiac_aod(
        path, orbit=0, rows=slice(825, 826), columns=slice(300, 301)
    )
    assert grid.quality_flags.item() == 1
    np.testing.assert_allclose(grid.values.item(), 0.064, rtol=1e-6)


def test_atom_amp_archive_integration():
    """Compare complete spectra with the independent fine and coarse integrals."""
    path = _archive("SDAerosol_DC8_20160729_R1.ict")
    companion = _archive("NAerosol_DC8_20160729_R3.ict")
    pl = pytest.importorskip("polars")
    from particula.instruments import read_atom_amp

    spec, modes = read_atom_amp(path), read_atom_amp(companion)
    reference = modes.lazy_frame.select(
        "time_utc",
        (pl.col("N_fine_AMP") + pl.col("N_coarse_AMP")).alias("reported"),
    )
    match = spec.integrated_number().join(
        reference, on="time_utc", validate="1:1"
    )
    error = (pl.col("integrated_number") - pl.col("reported")).abs() / 1e6
    count, median = (
        match.select(error.count().alias("n"), error.median().alias("median"))
        .collect()
        .row(0)
    )
    assert count == 30572 and median == pytest.approx(0.0025, abs=1e-7)


@pytest.mark.parametrize(
    ("file", "origin", "first_bin", "bins"),
    [
        ("ATom1CAM5size20160729.txt", "CAM5-APM", 2.330e-13, 40),
        ("ATom1GEOSsize20160729.txt", "GEOS-APM", 5.861e-13, 40),
        (
            "ATom1_final_dndlogd.txt",
            "ATom observations",
            6369.9141 * 0.050000001 * 1e6,
            66,
        ),
    ],
)
def test_atom_comparison_archive(file, origin, first_bin, bins):
    """Keep measured dN/dlogD and model bin populations on their own grids."""
    from particula.instruments.earthdata_intercomparison import (
        read_atom_intercomparison,
    )

    path = _archive(file)
    observed = bins == 66
    diameters = _archive(
        "ATom_diameters.txt" if observed else "APM_diameters.txt"
    )
    params = _archive("ATom1_SDparams.txt") if observed else None
    # GEOS reference at scan 4; both other references are the first scan.
    i = 4 if origin == "GEOS-APM" else 0
    result = read_atom_intercomparison(
        path,
        diameters=diameters,
        flight_parameters=params,
        rows=slice(i, i + 1),
    )
    assert result.origin == origin and result.edges_m.shape == (bins + 1,)
    assert result.number_per_bin_m3.shape == (1, bins)
    np.testing.assert_allclose(
        result.number_per_bin_m3[0, 0], first_bin, rtol=1e-10, atol=0
    )
    if observed:
        assert result.time_utc[0] == np.datetime64("2016-07-29T14:33:17.500")


def test_global_pm25_archive():
    """Decode the annual PM mass at one coastal Baja California grid cell."""
    from particula.instruments.earthdata_surface import read_sedac_pm25

    path = _archive(
        "sdei-global-annual-gwr-pm2-5-modis-misr-seawifs-viirs-aod-v5-gl-04-1998-netcdf.zip"
    )
    pytest.importorskip("netCDF4")
    pm = read_sedac_pm25(
        path, rows=slice(8000, 8001), columns=slice(6878, 6879)
    )
    assert pm.year == 1998
    np.testing.assert_allclose(pm.values, [[9.8e-9]], rtol=1e-6, atol=0)
    np.testing.assert_allclose(
        [pm.latitude[0], pm.longitude[0]], [25.005, -111.215]
    )


@pytest.mark.parametrize(
    ("species", "area", "value"),
    [
        ("ec", "non-urban", 0.206353946),
        ("nh4", "non-urban", 0.341773614),
        ("no3", "non-urban", 0.41610588),
        ("oc", "non-urban", 1.18317838),
        ("so4", "non-urban", 1.35210694),
        ("no3", "urban", 1.12854980),
    ],
)
def test_us_components_archive(species, area, value):
    """Match a published RDS row on the source grid for each PM component."""
    from particula.instruments.earthdata_surface import read_sedac_component

    stem = (
        "aqdh-pm2-5-component-ec-nh4-no3-oc-so4-50m-1km-contiguous-us-2000-2019"
    )
    path = _archive(f"{stem}-{species}-2016-{area}-rds.zip")
    pytest.importorskip("pyreadr")
    pytest.importorskip("polars")
    pm = read_sedac_component(path, row_count=1)
    assert pm.species == species.upper() and pm.year == 2016
    assert pm.resolution == ("50 m" if area == "urban" else "1 km")
    np.testing.assert_allclose(pm.values, [value * 1e-9], rtol=1e-6, atol=0)


def test_gfed_archive_annual_total():
    """Aggregate monthly PM₂.₅ grids and compare with GFED's published total."""
    from particula.instruments.earthdata_surface import read_gfed_emissions

    path = _archive("GFED4.1s_1997.hdf5")
    factors = _archive("GFED4_Emission_Factors_Summary.csv")
    totals = _archive("GFED4.1s_PM2.5.txt")
    pytest.importorskip("netCDF4")
    regions = (
        "BONA TENA CEAM NHSA SHSA EURO MIDE NHAF SHAF BOAS TEAS SEAS EQAS AUST"
    )
    region_names = regions.split()
    reference = {}
    with totals.open() as stream:
        header = next(line for line in stream if line.startswith("Region "))
        year_column = header.split().index("1997")
        for line in stream:
            cells = line.split()
            if cells and cells[0] in [*region_names, "Global"]:
                reference[cells[0]] = float(cells[year_column])
                if cells[0] == "Global":
                    break

    kg_by_region = np.zeros(len(region_names) + 1)
    for month in range(1, 13):
        field = read_gfed_emissions(path, factors, species="PM2.5", month=month)
        kg_by_region += np.bincount(
            field.basis_region.ravel().astype(int),
            weights=(field.cell_area_m2 * field.mass_per_area).ravel(),
            minlength=len(kg_by_region),
        )
    # The archive reports annual totals in whole units of 10^10 g.
    assert kg_by_region.sum() / 1e7 == pytest.approx(
        reference["Global"], abs=0.5
    )
    np.testing.assert_allclose(
        kg_by_region[1:] / 1e7,
        [reference[name] for name in region_names],
        rtol=0,
        atol=1,
    )


def test_flight_humidification_and_absorption_archive():
    """Screen humidity and absorption separately from low-RH nephelometry."""
    path = _archive("ACTIVATE-LARGE-OPTICAL_HU25_20200227_R2.ict")
    pytest.importorskip("polars")
    from particula.instruments import read_earthdata_flight

    frame = read_earthdata_flight(path).frame
    row = frame.select(
        "Abs532_total", "Sc550_total_amb", "fRH550_RH20to80"
    ).row(0)
    np.testing.assert_allclose(row, [3.28e-6, 6.08e-6, 0.98], rtol=1e-12)
    firex = _archive("FIREXAQ-AOP-OPTICAL_DC8_20190715_R2.ict")
    assert read_earthdata_flight(firex).frame["abs_dry_532"][
        3
    ] == pytest.approx(2.997e-6)


def test_pcasp_archive_number_closure():
    """Sum all 30 optical bins and compare with the matching all-channel total."""
    path = _archive("ORACLES-UND-PCASP_P3_20160824_R0.ict")
    pytest.importorskip("polars")
    from particula.instruments import read_earthdata_flight

    flight = read_earthdata_flight(path)
    reference = flight.frame["SPP200TotIn"].to_numpy()
    total = flight.integrated_number().collect()["integrated_number"].to_numpy()
    valid = (reference > 0) & np.isfinite(total)
    assert np.sum(valid) == 20954
    # Channels and independent totals are rounded to two decimals in cm⁻³.
    assert np.max(np.abs(total[valid] - reference[valid])) < 0.075e6
