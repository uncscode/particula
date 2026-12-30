"""Exercise the ARM instrument schemas with offline NetCDF files."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from scipy.io import netcdf_file

pl = pytest.importorskip("polars")
pytest.importorskip("jsonschema")
from particula.data import (  # noqa: E402
    MeasurementCollection,
    correct_clock,
    save_measurement,
)
from particula.instruments import (  # noqa: E402
    ARM_AEROSOL_INSTRUMENTS,
    read_arm_aerosol,
)

_FIXTURE = Path(__file__).with_name("fixtures") / "arm_aerosol_dods.txt"
_SCHEMAS: dict[str, dict] = {}
for line in _FIXTURE.read_text().splitlines():
    if line.startswith("#"):
        continue
    stream, revision, variable, dimensions, unit, bounds = line.split("|")
    _SCHEMAS.setdefault(stream, {})[variable] = (
        dimensions.split(","),
        unit,
        bounds,
    )


def _write(path, stream, writer=netcdf_file):
    schema = _SCHEMAS[stream]
    with writer(path, "w") as ds:
        ds.datastream = "sgp" + stream.replace(".", "E13.")
        dims = {d for coordinates, _, _ in schema.values() for d in coordinates}
        for dim in dims | {"time"}:
            ds.createDimension(dim, 2)
        time = ds.createVariable("time", "d", ("time",))
        time.units = "seconds since 2024-01-01 00:00:00 0:00"
        time[:] = [0, 60]
        for name, (axes, unit, bounds) in schema.items():
            qc = name.startswith("qc_")
            v = ds.createVariable(name, "i" if qc else "d", tuple(axes))
            if unit:
                v.units = unit
            if bounds:
                v.bounds = bounds
            if qc:
                v[:] = 0
                v[-1] = 4
            elif name == "wavelength":
                v[:] = [470, 880]
            elif name.endswith("_bounds"):
                v[:] = [[1, 10], [10, 20]]
            elif bounds:
                v[:] = [3, 15]
            else:
                v[:] = 2
                if name == "equivalent_black_carbon":
                    v[:, 0] = 999


@pytest.mark.parametrize("stream", list(_SCHEMAS))
def test_instrument_source_contract(tmp_path, stream):
    """Decode a small file whose variables and units come from the ARM DOD."""
    path = tmp_path / "local.nc"
    _write(path, stream)
    m = read_arm_aerosol(path)
    f = m.frame
    assert f.height == 2
    assert f["time_utc"].dt.epoch("s").to_list() == [1704067200, 1704067260]
    assert m.manifest["profile"]["id"] == stream
    scales = {
        "1/cm^3": 1e6,
        "%": 0.01,
        "ug/m^3": 1e-9,
        "ng/m^3": 1e-12,
        "ng m-3": 1e-12,
        "1/Mm": 1e-6,
        "Mm-1": 1e-6,
        "unitless": 1.0,
        "nm": 1e-9,
        "s": 1.0,
        "1": 1.0,
    }
    for name, (dims, unit, _) in _SCHEMAS[stream].items():
        if name.startswith("qc_") or dims[0] != "time":
            continue
        if name in ("dN_dlogDp", "size_distribution"):
            widths = np.array([1, np.log10(2)])
            expected = (
                [2e6, 2e6] if name == "size_distribution" else 2e6 * widths
            )
            np.testing.assert_allclose(
                m.bin_number_concentration().collect()[0, -1], expected
            )
            assert m.integrated_number().collect()[0, -1] == pytest.approx(
                sum(expected)
            )
            if "qc_" + name in f.columns:
                assert m.integrated_number().collect()[1, -1] is None
        elif name == "number_concentration" and stream == "aaffims.b1":
            np.testing.assert_allclose(f[name][0], [2e6, 2e6])
            assert "integrated_number" not in m.available_operations()
            grid = next(iter(m.grids.values()))
            assert grid["axes"][0]["basis"] == "geometric"
            np.testing.assert_allclose(
                grid["bounds_m"], [[1e-9, 1e-8], [1e-8, 2e-8]]
            )
            saved = save_measurement(m, tmp_path / "saved")
            assert saved.frame.equals(f)
        else:
            assert f[name][0] == pytest.approx(2 * scales[unit], abs=1e-20)
            if "qc_" + name in _SCHEMAS[stream]:
                assert f[name][1] is None and f["qc_" + name][1] == 4


def test_legacy_pops_and_calibration_scope(tmp_path):
    """Legacy PSL has no calibration attributes or sulfate variables."""
    path = tmp_path / "pops.nc"
    _write(path, "microaospops1m.b1")
    profile = read_arm_aerosol(path).manifest["profile"]
    assert profile["pops_calibration"]["material"] == "psl"
    assert profile["pops_calibration"]["source"] == {}
    with pytest.raises(ValueError, match="ammonium_sulfate"):
        read_arm_aerosol(path, pops_calibration="ammonium_sulfate")
    with pytest.raises(ValueError, match="pops_calibration"):
        read_arm_aerosol(path, pops_calibration="unknown")
    _write(path, "aosuhsas.b1")
    with pytest.raises(ValueError, match="requires microaospops1m"):
        read_arm_aerosol(path, pops_calibration="psl")


def test_catalog_and_spectral_persistence(tmp_path):
    """File hashes, filtered rows, variable-width bins and basis survive storage."""
    assert {p.stream for p in ARM_AEROSOL_INSTRUMENTS} == set(_SCHEMAS)
    path = tmp_path / "aps.nc"
    _write(path, "aosaps.b1")
    m = read_arm_aerosol(path)
    subset = m.filter(pl.col("scan_id") == 0)
    restored = save_measurement(subset, tmp_path / "saved")
    assert type(restored).__name__ == "AerodynamicNumberSpectrum"
    assert restored.product_id == subset.product_id
    assert restored.grids == subset.grids
    assert (
        restored.integrated_number()
        .collect()
        .equals(subset.integrated_number().collect())
    )
    with pytest.raises(ValueError, match="contains"):
        read_arm_aerosol(path, stream="aossmps.b1")


def test_process_uses_aerodynamic_axis_and_per_bin_qc(tmp_path):
    """A recipe can select a usable APS channel and retain its measured grid."""
    pytest.importorskip("pint")
    from particula.data import FieldContract, MeasurementProcess

    path = tmp_path / "aps.nc"
    _write(path, "aosaps.b1")
    with netcdf_file(path, "a") as ds:
        ds.variables["dN_dlogDp"][:] = [[2, 3], [5, 7]]
        ds.variables["qc_dN_dlogDp"][:] = [[0, 4], [0, 0]]
    aps = next(p for p in ARM_AEROSOL_INSTRUMENTS if p.stream == "aosaps.b1")
    m = aps.read(path)
    assert m.frame["dN_dlogDp"][0].to_list() == [2e6, None]
    assert m.frame["dN_dlogDp"][1].to_list() == [5e6, 7e6]
    assert m.frame["qc_dN_dlogDp"].to_list() == [[0, 4], [0, 0]]
    assert m.integrated_number().collect()["integrated_number"][0] is None
    process = MeasurementProcess(
        "example.aps.first_channel",
        "1",
        inputs={
            "spectrum": FieldContract(
                "number_per_log10_diameter",
                "1/m^3",
                axes=("diameter",),
                basis="aerodynamic",
            )
        },
        output=FieldContract("number_per_log10_diameter", "1/m^3"),
        output_field="first_channel",
        implementation=lambda spectrum: spectrum.arr.get(0),
    )
    result = process.execute(spectrum=m)
    assert result.frame["first_channel"].to_list() == [2e6, 5e6]
    parent = result.manifest["lineage"]["parents"]["spectrum"]
    assert parent["field"]["grids"] == m.grids


def test_packing_before_conversion_and_qc(tmp_path):
    """Mask raw fill and QC independently and apply the packed-value scale once."""
    path = tmp_path / "cpc.nc"
    _write(path, "aoscpcf.b1")
    with netcdf_file(path, "a") as ds:
        v = ds.variables["concentration"]
        v.scale_factor = 0.5
        v.add_offset = 1.0
        v.missing_value = -9999.0
        v[:] = [10, -9999]
        ds.variables["qc_concentration"][:] = 0
    f = read_arm_aerosol(path).frame
    assert f["concentration"].to_list() == [6e6, None]
    with netcdf_file(path, "a") as ds:
        ds.variables["concentration"].units = "counts/s"
    with pytest.raises(ValueError, match="units"):
        read_arm_aerosol(path)


def test_missing_qc_and_overlapping_bins(tmp_path):
    """Reject missing required QC, ambiguous grids and incompatible products."""
    path = tmp_path / "smps.nc"
    _write(path, "aossmps.b1")
    with netcdf_file(path, "a") as ds:
        ds.variables["diameter_mobility_bounds"][1] = [8, 20]
    with pytest.raises(ValueError, match="grid"):
        read_arm_aerosol(path)
    with netcdf_file(path, "a") as ds:
        del ds.variables["qc_dN_dlogDp"]
    with pytest.raises(ValueError, match="quality flag"):
        read_arm_aerosol(path)


def test_hdf5_input(tmp_path):
    """NetCDF-4 yields the same SI values and retains acquisition context."""
    nc = pytest.importorskip("netCDF4")
    path = tmp_path / "renamed.nc"
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("time", 2)
        time = ds.createVariable("time", "d", ("time",))
        time.units = "seconds since 2024-07-01 00:00:00"
        time[:] = [0, 30]
        v = ds.createVariable("concentration", "f", ("time",))
        v.units = "1/cm^3"
        v[0] = 3
        ds.createVariable("qc_concentration", "i", ("time",))[:] = 0
        ds.createVariable("impactor_state", "i", ("time",))[:] = [1, 2]
    m = read_arm_aerosol(path, stream="aoscpcf.b1")
    assert m.frame["concentration"].to_list() == [3e6, None]
    assert m.frame["impactor_state"].to_list() == [1, 2]


def test_cimel_band_identity_and_product_screening(tmp_path):
    """Use the actual wavelength for each observation and the QA product ID."""
    path = tmp_path / "cimel.nc"
    _write(path, "csphotaodfiltqav3.a1")
    with netcdf_file(path, "a") as ds:
        ds.variables["wavelength_500"][:] = [499.5, 500.2]
        ds.variables["aod_500"][:] = [0.17, -9999]
        ds.variables["aod_500"].missing_value = -9999
    result = read_arm_aerosol(path)
    profile = result.manifest["profile"]
    assert profile["screening_level"] == "AERONET V3 Level 2.0"
    fields = {field["name"]: field for field in profile["fields"]}
    aod = fields["aod_500"]
    assert aod["nominal_wavelength_nm"] == 500
    assert result.frame["aod_500"].to_list() == [0.17, None]
    np.testing.assert_allclose(
        result.frame[aod["wavelength_variable"]], [499.5e-9, 500.2e-9]
    )
    with netcdf_file(path, "a") as ds:
        ds.datastream = "sgpcsphotaodfiltv3C1.a1"
    with pytest.raises(ValueError, match="contains"):
        read_arm_aerosol(path, stream="csphotaodfiltqav3.a1")


def test_htdma_growth_factor_and_kappa_keep_independent_qc(tmp_path):
    """Select a dry size and RH even if only one retrieved quantity is usable."""
    path = tmp_path / "htdma.nc"
    _write(path, "aoshtdmakappa.c1")
    with netcdf_file(path, "a") as ds:
        ds.variables["dry_diameter_setting"][:] = [100, 200]
        ds.variables["dma_rh_avg"][:] = [85, 90]
        ds.variables["qc_dma_rh_avg"][:] = 0
        ds.variables["growth_factor_calculated"][:] = [1.4, 1.5]
        ds.variables["qc_growth_factor_calculated"][:] = [0, 0]
        ds.variables["kappa_calculated"][:] = [0.2, 0.4]
    frame = read_arm_aerosol(path).frame
    np.testing.assert_allclose(frame["dry_diameter_setting"], [100e-9, 200e-9])
    np.testing.assert_allclose(frame["dma_rh_avg"], [0.85, 0.90])
    assert frame["growth_factor_calculated"].to_list() == [1.4, 1.5]
    assert frame["kappa_calculated"].to_list() == [0.2, None]


@pytest.mark.parametrize("storage", ["classic", "netcdf4"])
def test_optical_reference_conditions(tmp_path, storage):
    """Undo the synthetic density change explicitly after saving each scan."""
    writer = (
        netcdf_file
        if storage == "classic"
        else pytest.importorskip("netCDF4").Dataset
    )
    caps_note = (
        "Values are reported at ambient internal temperature and pressure"
    )
    neph_note = "Corrected for density at 0 degrees C and 1013.25 hPa"
    factor = (1013.25 / 975) * (298.15 / 273.15)
    green = {}
    for stream, revision, name, attr, note, value in (
        ("aoscaps3w.b1", "1.2", "Bext_G", "comment_conditions", caps_note, 30),
        (
            "aosnephdry.b1",
            "3.5",
            "Bs_G_Dry_Neph3W",
            "density_correction_comment",
            neph_note,
            27 * factor,
        ),
    ):
        path = tmp_path / f"{stream}.nc"
        _write(path, stream, writer)
        with writer(path, "a") as ds:
            ds.dod_version = stream.replace(".", "-") + "-" + revision
            ds.variables[name][:] = value
            ds.variables["qc_" + name][:] = 0
            setattr(ds.variables[name], attr, note)
            red = name.replace("_G", "_R")
            setattr(ds.variables[red], attr, "Separate red channel note")
            if stream == "aoscaps3w.b1":
                pressure = ds.createVariable(
                    "internal_pressure", "f", ("time",)
                )
                pressure.units = "torr"
                pressure[:] = 731.3
            else:
                pressure = ds.createVariable("P_Neph_Dry", "f", ("time",))
                pressure.units = "hPa"
                pressure[:] = 975
                ds.createVariable("qc_P_Neph_Dry", "i", ("time",))[:] = [0, 4]
                temp = ds.createVariable("T_Neph_Dry", "f", ("time",))
                temp.units = "degC"
                temp[:] = 25
        product = read_arm_aerosol(path)
        saved = save_measurement(product, tmp_path / stream)
        assert saved.product_id == product.product_id
        fields = {f["name"]: f for f in saved.manifest["profile"]["fields"]}
        assert fields[name][attr] == note
        assert fields[red][attr] == "Separate red channel note"
        assert attr not in fields[name.replace("_G", "_B")]
        frame = saved.frame
        np.testing.assert_allclose(frame[name], value * 1e-6, rtol=1e-7)
        green[stream] = frame[name][0] * 1e6
        if stream == "aoscaps3w.b1":
            assert fields["internal_pressure"]["source_unit"] == "torr"
            assert fields["internal_pressure"]["output_unit"] == "Pa"
            assert frame["internal_pressure"][0] == pytest.approx(
                731.3 * 101325 / 760
            )
            assert "ambient_temperature" not in fields
        else:
            assert frame["P_Neph_Dry"].to_list() == [97500, None]
            assert frame["qc_P_Neph_Dry"].to_list() == [0, 4]
            assert frame["T_Neph_Dry"].to_list() == [298.15, 298.15]
            assert fields["T_Neph_Dry"]["output_unit"] == "K"
            assert "density_correction_factor" not in fields
            to_standard = (101325 / frame["P_Neph_Dry"][0]) * (
                frame["T_Neph_Dry"][0] / 273.15
            )
    extinction, scattering = green["aoscaps3w.b1"], green["aosnephdry.b1"]
    assert round(extinction - scattering, 1) == -0.6
    assert extinction - scattering / to_standard == pytest.approx(3, abs=2e-6)


@pytest.mark.parametrize(
    "stream, pressure, unit, value",
    [
        ("aoscaps.b1", "caps_pressure", "Pa", 101325),
        ("aoscaps3w.b1", "internal_pressure", "torr", 760),
    ],
)
def test_caps_ambient_temperature(tmp_path, stream, pressure, unit, value):
    """The nearby thermometer and pressure sensor have independent QC."""
    path = tmp_path / "caps.nc"
    _write(path, stream)
    with netcdf_file(path, "a") as ds:
        p = ds.createVariable(pressure, "d", ("time",))
        p.units = unit
        p[:] = value
        t = ds.createVariable("ambient_temperature", "d", ("time",))
        t.units = "K"
        t.long_name = "Ambient temperature near instrument"
        t[:] = 290
        ds.createVariable("qc_ambient_temperature", "i", ("time",))[:] = [4, 0]
    product = read_arm_aerosol(path)
    fields = {f["name"]: f for f in product.manifest["profile"]["fields"]}
    assert (
        fields["ambient_temperature"]["long_name"]
        == "Ambient temperature near instrument"
    )
    assert product.frame["ambient_temperature"].to_list() == [None, 290]
    assert product.frame[pressure].to_list() == pytest.approx([101325, 101325])
    assert product.frame["Bext_R"].to_list() == [2e-6, None]
    assert "comment_conditions" not in fields["Bext_R"]


@pytest.mark.parametrize("condition", ["Dry", "Wet"])
def test_neph_backscatter(tmp_path, condition):
    """Save the reported hemispheric fraction inputs with independent QC."""
    path = tmp_path / "neph.nc"
    _write(path, f"aosneph{condition.lower()}.b1")
    bands = {"B": "450 nm", "G": "550 nm", "R": "700 nm"}
    with netcdf_file(path, "a") as ds:
        for color, wavelength in bands.items():
            suffix = f"{color}_{condition}_Neph3W"
            ds.variables["Bs_" + suffix][:] = 50
            ds.variables["qc_Bs_" + suffix][:] = 0
            back = ds.createVariable("Bbs_" + suffix, "f", ("time",))
            back.units = "1/Mm"
            back.measured_wavelength = wavelength
            back.density_correction_comment = f"{color} at 0 C, 1013.25 hPa"
            back[:] = 6
            qc = ds.createVariable("qc_Bbs_" + suffix, "i", ("time",))
            qc[:] = [0, 4 if color == "G" else 0]

    saved = save_measurement(read_arm_aerosol(path), tmp_path / "saved")
    fields = {f["name"]: f for f in saved.manifest["profile"]["fields"]}
    frame = saved.frame
    for color, wavelength in bands.items():
        suffix = f"{color}_{condition}_Neph3W"
        name = "Bbs_" + suffix
        field = fields[name]
        assert field["quantity"] == "hemispheric_backscattering_coefficient"
        assert field["source_unit"] == "1/Mm"
        assert field["output_unit"] == "1/m"
        assert field["measured_wavelength"] == wavelength
        assert (
            field["density_correction_comment"]
            == f"{color} at 0 C, 1013.25 hPa"
        )
        assert field["qc_variable"] == "qc_" + name
        total = frame["Bs_" + suffix]
        np.testing.assert_allclose(total, 5e-5, rtol=1e-14)
        assert frame[name][0] == pytest.approx(6e-6, abs=1e-20)
        assert frame[name][0] / total[0] == pytest.approx(0.12)
        if color == "G":
            assert frame[name][1] is None
            assert frame["qc_" + name].to_list() == [0, 4]
        else:
            assert frame[name][1] == pytest.approx(6e-6, abs=1e-20)
            assert frame["qc_" + name].to_list() == [0, 0]


def test_neph_optional_backscatter_requires_own_qc(tmp_path):
    """Allow absent bands but reject a supplied band without its QC."""
    path = tmp_path / "wet.nc"
    _write(path, "aosnephwet.b1")
    original = read_arm_aerosol(path).frame
    assert not any("Bbs_" in name for name in original.columns)
    with netcdf_file(path, "a") as ds:
        back = ds.createVariable("Bbs_R_Wet_Neph3W", "f", ("time",))
        back.units = "1/Mm"
        back.missing_value = -9999
        back[:] = [-9999, 6]
    with pytest.raises(ValueError, match="qc_Bbs_R_Wet_Neph3W"):
        read_arm_aerosol(path)
    with netcdf_file(path, "a") as ds:
        ds.createVariable("qc_Bbs_R_Wet_Neph3W", "i", ("time",))[:] = 0
    frame = read_arm_aerosol(path).frame
    channels = [name for name in original.columns if "Neph" in name]
    assert frame.select(channels).equals(original.select(channels))
    assert set(frame.columns) - set(original.columns) == {
        "Bbs_R_Wet_Neph3W",
        "qc_Bbs_R_Wet_Neph3W",
    }
    assert frame["Bbs_R_Wet_Neph3W"].to_list() == [None, 6e-6]


@pytest.mark.parametrize("condition, unit", [("Wet", "unitless"), ("Dry", "1")])
def test_neph_density_factor(tmp_path, condition, unit):
    """Keep supplied factors independently of temperature and scattering."""
    path = tmp_path / "neph.nc"
    _write(path, f"aosneph{condition.lower()}.b1")
    pressure, temp = f"P_Neph_{condition}", f"T_Neph_{condition}"
    equation = f"(1013.25 / {pressure}) * ({temp} + 273.15) / 273.15"
    with netcdf_file(path, "a") as ds:
        p = ds.createVariable(pressure, "d", ("time",))
        p.units = "hPa"
        p[:] = 975
        t = ds.createVariable(temp, "d", ("time",))
        t.units = "degC"
        t[:] = [-5, 25]
        ds.createVariable("qc_" + temp, "i", ("time",))[:] = [0, 4]
        factor = ds.createVariable("density_correction_factor", "d", ("time",))
        factor.units = unit
        factor.correction_equation = equation
        factor[:] = 1.13
        ds.createVariable("qc_density_correction_factor", "i", ("time",))[:] = [
            1,
            0,
        ]
    saved = save_measurement(read_arm_aerosol(path), tmp_path / "saved")
    fields = {f["name"]: f for f in saved.manifest["profile"]["fields"]}
    assert (
        fields["density_correction_factor"]["correction_equation"] == equation
    )
    frame = saved.frame
    assert frame[pressure].to_list() == [97500, 97500]
    assert frame[temp].to_list() == [268.15, None]
    assert frame["density_correction_factor"].to_list() == [None, 1.13]
    assert frame[f"Bs_G_{condition}_Neph3W"].to_list() == [2e-6, None]


def test_neph_legacy_comment_encoding(tmp_path):
    """An invalid UTF-8 byte in a classic file need not lose the scan."""
    path = tmp_path / "wet.nc"
    _write(path, "aosnephwet.b1")
    name = "Bs_G_Wet_Neph3W"
    with netcdf_file(path, "a") as ds:
        ds.variables[name].density_correction_comment = b"0 \xb0C, 1013.25 hPa"
    saved = save_measurement(read_arm_aerosol(path), tmp_path / "saved")
    fields = {f["name"]: f for f in saved.manifest["profile"]["fields"]}
    assert (
        fields[name]["density_correction_comment"] == "0 \ufffdC, 1013.25 hPa"
    )
    assert saved.frame[name].to_list() == [2e-6, None]


@pytest.mark.parametrize("unit, dims", [("K", ("time",)), ("degC", ("other",))])
def test_reject_malformed_neph_temperature(tmp_path, unit, dims):
    """Do not silently convert a field outside the DOD contract."""
    path = tmp_path / "wet.nc"
    _write(path, "aosnephwet.b1")
    with netcdf_file(path, "a") as ds:
        ds.createDimension("other", 2)
        t = ds.createVariable("T_Neph_Wet", "d", dims)
        t.units = unit
        t[:] = 25
    with pytest.raises(ValueError, match="T_Neph_Wet"):
        read_arm_aerosol(path)


def test_clap_size_cut_survives_snapshot(tmp_path):
    """Keep each cut and the transition beside the measured absorption."""
    path = tmp_path / "clap.nc"
    with netcdf_file(path, "w") as ds:
        ds.datastream = "sgpaosclap3wE13.c1"
        ds.dod_version = "aosclap3w-c1-1.3"
        ds.createDimension("time", 3)
        time = ds.createVariable("time", "d", ("time",))
        time.units = "seconds since 2024-01-01 00:00:00 0:00"
        time[:] = [0, 60, 120]
        for color in "BGR":
            name = f"Ba_{color}_CLAP3W_1"
            absorption = ds.createVariable(name, "f", ("time",))
            absorption.units = "1/Mm"
            absorption[:] = [2, 5, 3]
            ds.createVariable("qc_" + name, "i", ("time",))[:] = 0

    original = read_arm_aerosol(path)
    assert "impactor_setting" not in original.frame.columns
    assert "impactor_setting" not in original.manifest["context_variables"]
    with netcdf_file(path, "a") as ds:
        cut = ds.createVariable("impactor_setting", "f", ("time",))
        cut.units = "um"
        cut.valid_min = 0
        cut.valid_max = 10
        cut.flag_values = np.array([0, 1, 10], dtype=np.int32)
        cut.flag_meanings = "transition_between_particle_size 1um 10um"
        cut[:] = [1, 10, 0]

    clap = read_arm_aerosol(path)
    assert (
        clap.manifest["parser_version"] != original.manifest["parser_version"]
    )
    for product in (clap, save_measurement(clap, tmp_path / "saved")):
        frame = product.frame
        assert frame["impactor_setting"].to_list() == [1, 10, 0]
        for color in "BGR":
            name = f"Ba_{color}_CLAP3W_1"
            np.testing.assert_allclose(frame[name], [2e-6, 5e-6, 3e-6])
            assert frame[name].equals(original.frame[name])
        assert "qc_impactor_setting" not in frame.columns
        context = product.manifest["context_variables"]["impactor_setting"]
        assert context["source_unit"] == "um"
        assert context["flag_values"] == [0, 1, 10]
        assert context["flag_meanings"] == (
            "transition_between_particle_size 1um 10um"
        )
        assert context["qc_variable"] is None


@pytest.mark.parametrize("storage", ["classic", "netcdf4"])
@pytest.mark.parametrize("stream", ["aospsap3w.b1", "aostaprgb.b1"])
def test_photometer_snapshot(tmp_path, storage, stream):
    """One litre through a 17.81 mm² spot gives 19.8 Mm⁻¹ raw attenuation."""
    psap = stream == "aospsap3w.b1"
    writer = (
        netcdf_file
        if storage == "classic"
        else pytest.importorskip("netCDF4").Dataset
    )
    path = tmp_path / "photometer.nc"
    _write(path, stream, writer)
    legacy = read_arm_aerosol(path)
    assert "sample_flow_rate" not in legacy.frame.columns
    assert "spot_size_area" not in legacy.manifest["profile"]
    unit = "L/min" if psap else "liter/min"
    conditions = "0 degC, 1013.25 hPa" if psap else "0 deg C, 1013.25 Pa"
    extra = "dilution_correction_factor" if psap else "active_spot_number"
    with writer(path, "a") as ds:
        ds.variables["transmittance_green"][:] = [0.900, 0.899]
        ds.variables["qc_transmittance_green"][:] = 0
        flow = ds.createVariable("sample_flow_rate", "d", ("time",))
        flow.units = unit
        flow.flow_type = "mass flow"
        flow.reference_conditions = conditions
        flow[:] = 1
        ds.createVariable("qc_sample_flow_rate", "i", ("time",))[:] = 0
        for name, units, value in (
            ("filter_id", "count", 7),
            (extra, "unitless" if psap else "count", 1.5 if psap else 3),
        ):
            v = ds.createVariable(name, "d", ("time",))
            v.units = units
            v[:] = value
        # Synthetic TAP with explicit square metres, unlike the 1.1 DOD.
        area = ds.createVariable("spot_size_area", "d", ())
        area.units = "mm^2" if psap else "m^2"
        area[()] = 17.81 if psap else 1.781e-5

    product = read_arm_aerosol(path)
    saved = save_measurement(product, tmp_path / "saved")
    assert saved.product_id == product.product_id
    assert saved.frame.equals(product.frame)
    profile = saved.manifest["profile"]
    fields = {f["name"]: f for f in profile["fields"]}
    flow_field = fields["sample_flow_rate"]
    assert flow_field["source_unit"] == unit
    assert flow_field["output_unit"] == "m^3/s"
    assert flow_field["quantity"] == "volumetric_flow"
    assert flow_field["flow_type"] == "mass flow"
    assert flow_field["reference_conditions"] == conditions
    assert flow_field["qc_variable"] == "qc_sample_flow_rate"
    assert fields["filter_id"]["qc_variable"] is None
    assert fields[extra]["qc_variable"] is None
    frame = saved.frame
    assert frame["filter_id"].to_list() == [7, 7]
    assert frame[extra].to_list() == ([1.5, 1.5] if psap else [3, 3])
    assert frame["transmittance_blue"][1] is None
    assert "spot_size_area" not in frame.columns
    spot = profile["spot_size_area"]
    assert spot["source_unit"] == ("mm^2" if psap else "m^2")
    assert spot["output_unit"] == "m^2"
    assert spot["value"] == pytest.approx(1.781e-5, rel=1e-14)
    np.testing.assert_allclose(
        frame["sample_flow_rate"], [1 / 60000] * 2, rtol=1e-14, atol=0
    )
    first, last = frame["transmittance_green"]
    seconds = (frame["time_utc"][1] - frame["time_utc"][0]).total_seconds()
    volume = frame["sample_flow_rate"][0] * seconds
    raw = spot["value"] / volume * np.log(first / last)
    assert raw * 1e6 == pytest.approx(19.8, abs=0.01)


@pytest.mark.parametrize("stream", ["aospsap3w.b1", "aostaprgb.b1"])
def test_photometer_missing_and_flagged(tmp_path, stream):
    """Flow flags leave every transmittance and filter reading intact."""
    path = tmp_path / "photometer.nc"
    _write(path, stream)
    original = read_arm_aerosol(path).frame
    with netcdf_file(path, "a") as ds:
        flow = ds.createVariable("sample_flow_rate", "d", ("time",))
        flow.units = "liter/min"
        flow[:] = 1
        qc = ds.createVariable("qc_sample_flow_rate", "i", ("time",))
        qc.missing_value = -9999
        qc[:] = [2, -9999]
        field = ds.createVariable("filter_id", "i", ("time",))
        field.units = "count"
        field.missing_value = -9999
        field[:] = [7, -9999]
        area = ds.createVariable("spot_size_area", "i", ())
        area.units = "mm^2"
        area.missing_value = -9999
        area.scale_factor = np.float64(0.01)
        area[()] = -9999
    saved = save_measurement(read_arm_aerosol(path), tmp_path / "saved")
    bands = [key for key in original.columns if "transmittance" in key]
    assert saved.frame.select(bands).equals(original.select(bands))
    assert saved.frame["sample_flow_rate"].to_list() == [None, None]
    assert saved.frame["qc_sample_flow_rate"].to_list() == [2, None]
    assert saved.frame["filter_id"].to_list() == [7, None]
    assert saved.manifest["profile"]["spot_size_area"]["value"] is None
    with netcdf_file(path, "a") as ds:
        ds.variables["spot_size_area"][()] = 1781
        ds.variables["qc_sample_flow_rate"][:] = 0
        ds.variables["sample_flow_rate"].missing_value = -9999.0
        ds.variables["sample_flow_rate"][:] = [-9999, 1]
    m = read_arm_aerosol(path)
    assert m.frame["sample_flow_rate"][0] is None
    assert m.manifest["profile"]["spot_size_area"]["value"] == pytest.approx(
        1.781e-5, rel=1e-14
    )


def test_tap_ambiguous_area(tmp_path):
    """The length in TAP 1.1 cannot establish a spot area."""
    path = tmp_path / "tap.nc"
    _write(path, "aostaprgb.b1")
    original = read_arm_aerosol(path)
    with netcdf_file(path, "a") as ds:
        area = ds.createVariable("spot_size_area", "f", ())
        area.units = "m"
        area[()] = 17.81
    with pytest.warns(UserWarning, match="spot_size_area.*'m'"):
        tap = read_arm_aerosol(path)
    bands = [key for key in original.frame.columns if "transmittance" in key]
    assert tap.frame.select(bands).equals(original.frame.select(bands))
    spot = tap.manifest["profile"]["spot_size_area"]
    assert spot["source_unit"] == "m"
    assert spot["value"] is None


@pytest.mark.parametrize(
    "name, dims, unit, value, error",
    [
        ("spot_size_area", ("time",), "mm^2", 1, "scalar spot_size_area"),
        ("spot_size_area", (), "mm", 1, "units for spot_size_area"),
        ("spot_size_area", (), "mm^2", 0, "positive spot_size_area"),
        ("filter_id", (), "count", 7, "dimensions for filter_id"),
        ("sample_flow_rate", (), "L/min", 1, "dimensions for sample_flow"),
        ("sample_flow_rate", ("time",), "L/s", 1, "units or dimensions"),
        ("sample_flow_rate", ("time",), "L/min", 1, "Missing.*qc_sample_flow"),
    ],
)
def test_invalid_photometer_field(tmp_path, name, dims, unit, value, error):
    """A supplied field must satisfy its unit, dimension and QC contract."""
    path = tmp_path / "psap.nc"
    _write(path, "aospsap3w.b1")
    with netcdf_file(path, "a") as ds:
        v = ds.createVariable(name, "d", dims)
        v.units = unit
        v[...] = value
    with pytest.raises(ValueError, match=error):
        read_arm_aerosol(path)


@pytest.mark.parametrize("bad_code", [4, -9999])
@pytest.mark.parametrize("key", ["impactor_state", "impactor_setting"])
def test_context_quality_survives_snapshot(tmp_path, bad_code, key):
    """A usable science value can have an unusable inlet selection."""
    path = tmp_path / "psap.nc"
    _write(path, "aospsap3w.b1")
    with netcdf_file(path, "a") as ds:
        ds.variables["qc_transmittance_blue"][:] = 0
        state = ds.createVariable(key, "i", ("time",))
        state.units = "1"
        state.flag_values = np.array([1, 10], dtype=np.int32)
        state.flag_meanings = "1um 10um"
        state[:] = [1, 10]
        qc = ds.createVariable(f"qc_{key}", "i", ("time",))
        qc.missing_value = -9999
        qc[:] = [0, bad_code]
    product = save_measurement(read_arm_aerosol(path), tmp_path / "saved")
    context = product.manifest["context_variables"][key]
    assert context["source_unit"] == "1"
    assert context["flag_values"] == [1, 10]
    assert context["flag_meanings"] == "1um 10um"
    assert product.frame[key].to_list() == [1, None]
    assert product.frame[context["qc_variable"]].to_list() == [
        0,
        None if bad_code == -9999 else bad_code,
    ]
    assert product.frame["transmittance_blue"].null_count() == 0


def test_context_text_flag_values_survive_snapshot(tmp_path):
    """Retain a text attribute without guessing its numeric encoding."""
    path = tmp_path / "psap.nc"
    _write(path, "aospsap3w.b1")
    with netcdf_file(path, "a") as ds:
        state = ds.createVariable("impactor_state", "i", ("time",))
        state.flag_values = "1, 10"
        state[:] = [1, 10]
    product = save_measurement(read_arm_aerosol(path), tmp_path / "saved")
    context = product.manifest["context_variables"]["impactor_state"]
    assert context["flag_values"] == ["1, 10"]


@pytest.mark.parametrize("storage", ["i4", "f8"])
def test_reject_unwritten_time_without_fill_attribute(tmp_path, storage):
    """NetCDF default fill in the time axis must fail before epoch conversion."""
    nc = pytest.importorskip("netCDF4")
    path = tmp_path / "partial.nc"
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("time", 2)
        t = ds.createVariable("time", storage, ("time",))
        t.units = "seconds since 2024-01-01"
        t[0] = 60
        assert "_FillValue" not in t.ncattrs()
        v = ds.createVariable("concentration", "d", ("time",))
        v.units = "1/cm^3"
        v[:] = [1, 2]
        ds.createVariable("qc_concentration", "i", ("time",))[:] = 0
    with pytest.raises(ValueError, match="Invalid ARM time coordinate"):
        read_arm_aerosol(path, stream="aoscpcf.b1")


@pytest.mark.parametrize(
    ("revision", "variable"),
    [
        ("1.0", "SP2_rBC_conc"),
        ("aossp2bc60s-b1-1.0", "sp2_rbc_conc"),
        ("1.1", "sp2_rbc_conc"),
        ("aossp2bc60s-b1-1.1", "sp2_rbc_conc"),
    ],
)
def test_sp2_revision_quality_contract(tmp_path, revision, variable):
    """Legacy data can lack QC, and any reported QC is still enforced."""
    path = tmp_path / "sp2.nc"
    stream = "aossp2bc60s.b1"
    _write(path, stream)
    with netcdf_file(path, "a") as ds:
        ds.dod_version = revision
        del ds.variables["qc_sp2_rbc_conc"]
        ds.variables[variable] = ds.variables.pop("sp2_rbc_conc")
    product = read_arm_aerosol(path)
    assert product.manifest["profile"]["fields"][0]["qc_variable"] is None
    np.testing.assert_allclose(product.frame[variable], [2e-12, 2e-12], atol=0)
    with netcdf_file(path, "a") as ds:
        ds.createVariable("qc_" + variable, "i", ("time",))[:] = [0, 2]
    assert read_arm_aerosol(path).frame[variable].to_list() == [2e-12, None]


@pytest.mark.parametrize("revision", ["aossp2bc60s-b1-1.2", "1.3", ""])
def test_sp2_requires_qc_for_current_or_unknown_revision(tmp_path, revision):
    """Missing QC in a current or unidentified schema must fail closed."""
    path = tmp_path / "sp2.nc"
    _write(path, "aossp2bc60s.b1")
    with netcdf_file(path, "a") as ds:
        ds.dod_version = revision
        del ds.variables["qc_sp2_rbc_conc"]
    with pytest.raises(ValueError, match="Missing required quality flag"):
        read_arm_aerosol(path)


@pytest.mark.parametrize("storage", ["classic", "netcdf4"])
@pytest.mark.parametrize("stream", ["aosacsm.b1", "aosacsmtofspec.b1"])
def test_acsm_efficiencies_and_interval_ends(tmp_path, stream, storage):
    """Retain scan context through filtering, storage and window selection."""
    path = tmp_path / "acsm.nc"
    writer = (
        netcdf_file
        if storage == "classic"
        else pytest.importorskip("netCDF4").Dataset
    )
    rie = ["RIE_ORG", "RIE_SO4", "RIE_NH4", "RIE_NO3", "RIE_CL"]
    with writer(path, "w") as ds:
        ds.datastream = "sgp" + stream.replace(".", "E13.")
        ds.averaging_interval = "30 minutes"
        ds.averaging_interval_comment = "Average over the previous interval"
        ds.createDimension("time", 4)
        ds.createDimension("bound", 2)
        time = ds.createVariable("time", "d", ("time",))
        time.units = "seconds since 2024-01-01 00:00:00 0:00"
        time.bounds = "time_bounds"
        time[:] = [1800, 3600, 5400, 7200]
        bounds = ds.createVariable("time_bounds", "d", ("time", "bound"))
        bounds.bound_offsets = np.array([-1800.0, 0.0])
        bounds[:] = [[0, 1800], [1800, 3600], [3600, 5400], [5400, 7200]]
        for name, (_, unit, _) in _SCHEMAS[stream].items():
            qc = name.startswith("qc_")
            v = ds.createVariable(name, "i" if qc else "f", ("time",))
            v.units = unit
            v[:] = 0 if qc else [1, 1, 3, 3]
        ce = ds.createVariable("CE", "f", ("time",))
        ce.units = "1"
        ce.long_name = "Collection efficiency"
        ce.missing_value = -9999
        ce[:] = [0.5, 0.75, -9999, 1]
        if stream == "aosacsm.b1":
            for index, name in enumerate(rie):
                v = ds.createVariable(name, "f", ("time",))
                v.units = "1"
                v[:] = np.arange(4) + index + 1

    product = read_arm_aerosol(path)
    assert product.product_id == read_arm_aerosol(path).product_id
    frame = product.frame
    assert frame["CE"].to_list() == [0.5, 0.75, None, 1]
    np.testing.assert_allclose(frame["sulfate"] * 1e9, [1, 1, 3, 3])
    context = product.manifest["context_variables"]
    assert context["CE"]["source_unit"] == "1"
    assert context["CE"]["long_name"] == "Collection efficiency"
    timing = product.manifest["profile"]["averaging"]
    assert timing["timestamp"] == "end"
    assert timing["averaging_interval"] == "30 minutes"
    assert timing["averaging_interval_comment"].endswith("previous interval")
    assert timing["bound_offsets"] == [-1800, 0]
    assert context["time_bounds_start"]["source_unit"] == (
        "seconds since 2024-01-01 00:00:00 0:00"
    )
    subset = product.filter(pl.col("scan_id").is_in([1, 3]))
    saved = save_measurement(subset, tmp_path / "saved")
    assert saved.product_id == subset.product_id != product.product_id
    assert saved.manifest == subset.manifest
    assert saved.frame["CE"].to_list() == [0.75, 1]
    assert saved.frame["time_bounds_start"].to_list() == [1800, 5400]
    assert saved.frame["time_bounds_end"].to_list() == [3600, 7200]
    for index, name in enumerate(rie):
        if stream == "aosacsm.b1":
            assert saved.frame[name].to_list() == [index + 2, index + 4]
            assert context[name]["source_unit"] == "1"
        else:
            assert name not in frame.columns

    start = datetime(2024, 1, 1, tzinfo=UTC)
    stop = start + timedelta(hours=2)

    def hourly(acsm):
        return (
            MeasurementCollection({"acsm": acsm})
            .select_time(start, stop)
            .average(
                every="1h",
                origin=start,
                weighting="sample",
                fields={"acsm": ["sulfate"]},
            )
            .align_windows(how="grid")
            .collect()["acsm.sulfate"]
            * 1e9
        )

    shifted = correct_clock(
        product,
        offset_seconds=-1800,
        start=start,
        stop=stop + timedelta(minutes=30),
        source="Synthetic ACSM interval ends to starts",
    )
    assert shifted.product_id != product.product_id
    assert shifted.frame["reported_time_utc"].equals(frame["time_utc"])
    assert shifted.frame["time_utc"].to_list() == [
        start + timedelta(seconds=s) for s in frame["time_bounds_start"]
    ]
    np.testing.assert_allclose(hourly(product), [1, 2])
    np.testing.assert_allclose(hourly(shifted), [1, 3])


def test_acsm_optional_context_and_quality(tmp_path):
    """A comment alone supplies no duration and CE flags never mask mass."""
    path = tmp_path / "acsm.nc"
    _write(path, "aosacsm.b1")
    bare = read_arm_aerosol(path)
    assert "CE" not in bare.frame.columns
    assert "time_bounds_start" not in bare.frame.columns
    with netcdf_file(path, "a") as ds:
        ds.averaging_interval_comment_1 = "previous averaging interval"
        ds.averaging_interval_comment_2 = "See site log"
        ce = ds.createVariable("CE", "f", ("time",))
        ce.units = "1"
        ce[:] = [0.5, 0.75]
        qc = ds.createVariable("qc_CE", "i", ("time",))
        qc.bit_4_assessment = "Indeterminate"
        qc[:] = [8, 0]
    product = read_arm_aerosol(path, keep_indeterminate=True)
    timing = product.manifest["profile"]["averaging"]
    assert (
        timing["averaging_interval_comment_1"] == "previous averaging interval"
    )
    assert timing["averaging_interval_comment_2"] == "See site log"
    assert "averaging_interval" not in timing
    assert "time_bounds_start" not in product.frame.columns
    assert product.frame["time_utc"].equals(bare.frame["time_utc"])
    assert product.frame["CE"].to_list() == [None, 0.75]
    assert product.frame["qc_CE"].to_list() == [8, 0]
    assert product.frame["sulfate"].equals(bare.frame["sulfate"])


def test_acsm_bounds_follow_source_even_when_intervals_vary(tmp_path):
    """Separate variable-length intervals from gaps in the record."""
    path = tmp_path / "acsm.nc"
    _write(path, "aosacsmtofspec.b1")
    with netcdf_file(path, "a") as ds:
        ds.createDimension("bound", 2)
        ds.variables["time"].bounds = "edges"
        edges = ds.createVariable("edges", "d", ("time", "bound"))
        edges.units = "seconds since 2023-12-31 23:59:00 UTC"
        edges[:] = [[30, 60], [110, 120]]
    product = read_arm_aerosol(path)
    context = product.manifest["context_variables"]["time_bounds_start"]
    assert context["source_variable"] == "edges"
    assert context["source_unit"] == "seconds since 2023-12-31 23:59:00 UTC"
    assert product.frame["time_bounds_start"].to_list() == [30, 110]
    assert product.frame["time_bounds_end"].to_list() == [60, 120]


def test_acsm_context_is_scoped_and_requires_scan_alignment(tmp_path):
    """Reject malformed ACSM context without changing other ARM streams."""
    path = tmp_path / "local.nc"
    for stream in ("aoscpcf.b1", "aosacsm.b1"):
        _write(path, stream)
        with netcdf_file(path, "a") as ds:
            ds.averaging_interval = "30 minutes"
            ds.createDimension("bound", 2)
            ds.createVariable("CE", "f", ("bound",))[:] = 0.5
            ds.createVariable("time_bounds", "d", ("bound", "time"))[:] = 0
        if stream == "aoscpcf.b1":
            cpc = read_arm_aerosol(path)
            assert "averaging" not in cpc.manifest["profile"]
            assert "CE" not in cpc.frame.columns
            assert "time_bounds_start" not in cpc.frame.columns
        else:
            with pytest.raises(ValueError, match="dimensions for CE"):
                read_arm_aerosol(path)
            with netcdf_file(path, "a") as ds:
                del ds.variables["CE"]
            with pytest.raises(ValueError, match="two bounds per scan"):
                read_arm_aerosol(path)


@pytest.mark.parametrize("storage", ["classic", "netcdf4"])
def test_acsm_indeterminate_mean_and_snapshot(tmp_path, storage):
    """Four synthetic scans reproduce the selective loss of low ammonium."""
    path = tmp_path / "acsm.nc"
    writer = (
        netcdf_file
        if storage == "classic"
        else pytest.importorskip("netCDF4").Dataset
    )
    with writer(path, "w") as ds:
        ds.datastream = "sgpaosacsmtofspecE13.b1"
        ds.dod_version = "aosacsmtofspec-b1-1.1"
        ds.createDimension("time", 4)
        time = ds.createVariable("time", "d", ("time",))
        time.units = "seconds since 2024-01-01 00:00:00 0:00"
        time[:] = [3600, 7200, 10800, 14400]
        for name in (
            "total_organics",
            "sulfate",
            "nitrate",
            "ammonium",
            "chloride",
        ):
            mass = ds.createVariable(name, "f", ("time",))
            mass.units = "ug/m^3"
            mass.valid_range = np.array([0, 100], dtype="f4")
            mass[:] = [0.02, 0.05, 0.08, 0.60] if name == "ammonium" else 1
            qc = ds.createVariable("qc_" + name, "i", ("time",))
            qc.units = "1"
            qc[:] = [8, 8, 8, 0] if name == "ammonium" else 0
        flag = ds.variables["qc_ammonium"]
        flag.warn_min = np.float32(0.1)
        flag.warn_max = 50
        flag.heater_temp_min = 590
        flag.bit_4_description = "Value is less than warn_min"
        flag.bit_4_assessment = "Indeterminate"

    strict = read_arm_aerosol(path)
    kept = read_arm_aerosol(path, keep_indeterminate=True)
    assert kept.product_id != strict.product_id
    assert kept.manifest["source_sha256"] == strict.manifest["source_sha256"]
    assert kept.frame["scan_id"].equals(strict.frame["scan_id"])
    for product, policy, count, mean in (
        (strict, False, 1, 0.60),
        (kept, True, 4, 0.1875),
    ):
        saved = save_measurement(product, tmp_path / str(policy))
        assert saved.product_id == product.product_id
        assert saved.frame.equals(product.frame)
        assert saved.manifest == product.manifest
        profile = saved.manifest["profile"]
        assert profile["keep_indeterminate"] is policy
        field = next(f for f in profile["fields"] if f["name"] == "ammonium")
        assert field["source_unit"] == "ug/m^3"
        assert field["output_unit"] == "kg/m^3"
        assert field["source_limits"]["valid_range"] == [0, 100]
        attrs = field["qc_attributes"]
        assert attrs["bit_4_description"] == "Value is less than warn_min"
        assert attrs["bit_4_assessment"] == "Indeterminate"
        assert attrs["warn_min"] == pytest.approx(0.1)
        assert attrs["warn_max"] == 50
        assert attrs["heater_temp_min"] == 590
        assert saved.frame["qc_ammonium"].to_list() == [8, 8, 8, 0]
        summary = saved.quality_summary("ammonium").collect()
        assert summary["retained"][0] == 4
        assert summary["valid_samples"][0] == count
        assert summary["mean"][0] * 1e9 == pytest.approx(mean)
    np.testing.assert_allclose(
        kept.frame["ammonium"] * 1e9, [0.02, 0.05, 0.08, 0.60]
    )


@pytest.mark.parametrize("stream", ["aosacsmtofspec.b1", "aosacsm.b1"])
def test_acsm_assessments_are_local_to_each_species(tmp_path, stream):
    """Only explicit Indeterminate assessments can allow a set bit."""
    path = tmp_path / "acsm.nc"
    _write(path, stream)
    with netcdf_file(path, "a") as ds:
        ammonium = ds.variables["qc_ammonium"]
        ammonium.flag_method = "bit"
        ammonium.bit_4_assessment = "Bad"
        ammonium.fail_min = 0.5
        ammonium.bit_13_assessment = "Indeterminate"
        ammonium[:] = [8, 4096]
        nitrate = ds.variables["qc_nitrate"]
        nitrate.bit_4_assessment = "Indeterminate"
        nitrate.bit_5_assessment = "Indeterminate"
        nitrate.bit_6_assessment = "Bad"
        nitrate[:] = [24, 40]
        sulfate = ds.variables["qc_sulfate"]
        sulfate.bit_4_assessment = "Indeterminate"
        sulfate.bit_5_assessment = "Unknown"
        sulfate[:] = [24, 72]
        ds.variables["qc_chloride"][:] = [8, 0]
        organics = ds.variables["qc_total_organics"]
        organics.flag_method = "integer"
        organics.bit_4_assessment = "Indeterminate"
        organics[:] = [8, -1]

    instrument = next(p for p in ARM_AEROSOL_INSTRUMENTS if p.stream == stream)
    kept = instrument.read(path, keep_indeterminate=True)
    frame = kept.frame
    assert frame["ammonium"].to_list() == [None, 2e-9]
    assert frame["nitrate"].to_list() == [2e-9, None]
    assert frame["qc_nitrate"].to_list() == [24, 40]
    assert frame["sulfate"].null_count() == 2
    assert frame["chloride"].to_list() == [None, 2e-9]
    assert frame["total_organics"].null_count() == 2
    fields = {f["name"]: f for f in kept.manifest["profile"]["fields"]}
    assert fields["ammonium"]["qc_attributes"]["fail_min"] == 0.5
    assert fields["ammonium"]["qc_attributes"]["bit_4_assessment"] == "Bad"


def test_acsm_indeterminate_does_not_override_invalid_data(tmp_path):
    """Source masks and ancillary context QC still take precedence."""
    path = tmp_path / "acsm.nc"
    _write(path, "aosacsmtofspec.b1")
    with netcdf_file(path, "a") as ds:
        mass = ds.variables["ammonium"]
        mass.missing_value = -9999
        mass.valid_max = 10
        mass[:] = [-9999, 11]
        qc = ds.variables["qc_ammonium"]
        qc.bit_4_assessment = "Indeterminate"
        qc[:] = 8
        flag = ds.variables["qc_sulfate"]
        flag.bit_4_assessment = "Indeterminate"
        flag._FillValue = -9999
        flag[:] = [-9999, -1]
        ds.createVariable("stack_purge_state", "i", ("time",))[:] = 1
        state = ds.createVariable("qc_stack_purge_state", "i", ("time",))
        state.bit_4_assessment = "Indeterminate"
        state[:] = 8
    frame = read_arm_aerosol(path, keep_indeterminate=True).frame
    assert frame["ammonium"].null_count() == 2
    assert frame["qc_ammonium"].to_list() == [8, 8]
    assert frame["sulfate"].null_count() == 2
    assert frame["qc_sulfate"].to_list() == [None, -1]
    assert frame["stack_purge_state"].null_count() == 2


def test_acsm_option_requires_explicit_boolean_and_matching_stream(tmp_path):
    """An unrelated stream or truthy string cannot relax screening."""
    path = tmp_path / "cpc.nc"
    _write(path, "aoscpcf.b1")
    with pytest.raises(ValueError, match="ACSM"):
        read_arm_aerosol(path, keep_indeterminate=True)
    with pytest.raises(TypeError, match="keep_indeterminate"):
        read_arm_aerosol(path, keep_indeterminate="False")
