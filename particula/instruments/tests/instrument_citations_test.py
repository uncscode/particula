"""Offline evidence for instrument imports and explicit processing."""

import numpy as np
import pytest
from particula import citations

pytest.importorskip("polars")
pytest.importorskip("pint")
pytest.importorskip("jsonschema")

from particula.data import OpticalNumberSpectrum, describe_profile
from particula.instruments import (
    Instrument,
    MobilitySizer,
    ParticleCounter,
    read_arm_aerosol,
    read_earthdata_flight,
    read_mobility_sizer,
    read_particle_counter,
)
from particula.instruments.coincidence import (
    get_coincidence_corrected_rate,
    get_coincidence_recorded_rate,
)
from particula.instruments.tests.arm_aerosol_test import _write
from particula.instruments.tests.arm_pops_test import _write_pops
from particula.instruments.tests.atom_amp_test import _flight
from particula_docs import documentation_path

_FILES = documentation_path() / "data/measurement-import"


def _observed(run):
    return {
        scope
        for shot in run.cite().snapshots()
        for scope in shot.data()["observed"]
    }


@pytest.mark.parametrize(
    ("reader", "name", "scope"),
    [
        (read_particle_counter, "counter", "instrument.cpc3010"),
        (ParticleCounter().read, "counter", "instrument.cpc3010"),
        (read_mobility_sizer, "mobility", "instrument.smps"),
        (MobilitySizer().read, "mobility", "instrument.smps"),
    ],
)
def test_import_only(reader, name, scope):
    """Keep the detector rate distinct from the vendor's normalized bins."""
    path = _FILES / f"{name}.csv"
    original = reader(path)
    with citations.collect() as run:
        data = reader(path)
    assert original.manifest == data.manifest
    assert original.frame.equals(data.frame)
    assert original.issues.equals(data.issues)
    if name == "counter":
        assert data.frame["count_rate"][0] == 32660
        assert _observed(run) == {scope}
        assert "TSI3010" in run.cite().data()["works"]
    else:
        grid = next(iter(data.grids.values()))
        assert grid["log10_bin_width"] == 1 / 128
        assert data.frame["number_spectrum"][0][0] == pytest.approx(6103.186e6)
        assert data.frame["total_number"][0] == pytest.approx(2169e6)
        assert _observed(run) == {scope, "instrument.per_decade"}
        assert "TSI2012AerosolStatistics" in run.cite().data()["works"]
    assert "Schlosser2025ACTIVATE" not in run.cite().data()["works"]
    assert "Collins2013Coincidence" not in run.cite().data()["works"]


def test_no_credit_from_labels_or_failed_type_checks():
    """Keep the profile ID while changing the source. Reject swapped types."""
    custom = describe_profile("cpc-3010")
    custom["description"] = "Unverified detector"
    counter = _FILES / "counter.csv"
    with citations.collect() as run:
        Instrument(custom).read(counter)
        with pytest.raises(ValueError, match="mobility number spectrum"):
            read_mobility_sizer(counter, profile="cpc-3010")
        with pytest.raises(ValueError, match="count rate"):
            read_particle_counter(_FILES / "mobility.csv", profile="smps-aim")
    assert not run.cite().data()["works"]


def test_mobility_reader_rejects_optical_diameter():
    """Use the same file layout to isolate the diameter basis check."""
    profile = describe_profile("smps-aim")
    profile["spectrum"]["axis"]["basis"] = "optical"
    path = _FILES / "mobility.csv"
    assert isinstance(Instrument(profile).read(path), OpticalNumberSpectrum)

    with citations.collect() as run:
        read_particle_counter(_FILES / "counter.csv")
        with pytest.raises(ValueError, match="mobility number spectrum"):
            read_mobility_sizer(path, profile=profile)
    assert _observed(run) == {"instrument.cpc3010"}


@pytest.mark.parametrize(
    ("stream", "scopes"),
    [
        ("aaffims.b1", {"instrument.arm.fims.normalization"}),
        ("aoscpcf.b1", {"instrument.cpc"}),
        ("aoscpcuf.b1", {"instrument.cpc"}),
        ("aosccn1col.b1", {"instrument.ccn"}),
        ("aosccn2cola.b1", {"instrument.ccn"}),
        ("aosccn2colb.b1", {"instrument.ccn"}),
        ("aosnanosmps.b1", {"instrument.smps", "instrument.per_decade"}),
        ("aossmps.b1", {"instrument.smps", "instrument.per_decade"}),
        ("aosaps.b1", {"instrument.aps", "instrument.per_decade"}),
        ("aosuhsas.b1", {"instrument.uhsas", "instrument.per_decade"}),
        ("aafpcasp.b1", {"instrument.pcasp", "instrument.normalize"}),
    ],
)
def test_arm_measurement_and_conversion(tmp_path, stream, scopes):
    """Only the PCASP reader divides by the log width in this group."""
    path = tmp_path / "local.nc"
    _write(path, stream)
    with citations.collect() as run:
        data = read_arm_aerosol(path)
    assert _observed(run) == scopes
    if stream == "aaffims.b1":
        assert "KulkarniWang2006FIMS" in run.cite().data()["works"]
    if stream == "aafpcasp.b1":
        np.testing.assert_allclose(
            data.frame["size_distribution"][0], [2e6, 2e6 / np.log10(2)]
        )
    if stream == "aoscpcf.b1":
        assert data.frame["concentration"][0] == 2e6


@pytest.mark.parametrize("material", ["psl", "ammonium_sulfate"])
def test_pops_calibration_selection(tmp_path, material):
    """Each supplied optical grid gets only its own definition."""
    path = tmp_path / "pops.nc"
    _write_pops(path)
    with citations.collect() as run:
        read_arm_aerosol(path, pops_calibration=material)
    assert _observed(run) == {
        f"instrument.pops.{material}",
        "instrument.per_decade",
    }


def test_flight_bins_and_rejected_grid(tmp_path):
    """A header identifies physical channels without proving an edition."""
    path = _flight(
        tmp_path / "flight.ict",
        ["SPP200_CH1, #/cm3, range 0.1 um to 0.2 um"],
        ["5,2"],
        data_info="optical bins",
        campaign="ORACLES",
    )
    with citations.collect() as run:
        data = read_earthdata_flight(path)
    assert data.frame["dNdlogDp"][0][0] == pytest.approx(2e6 / np.log10(2))
    assert _observed(run) == {"instrument.pcasp", "instrument.normalize"}
    assert (
        "NASA.ORACLES_Aerosol_AircraftInSitu_Data.1"
        not in run.cite().data()["works"]
    )
    path.write_text(path.read_text().replace("range", "unknown"))
    with (
        citations.collect() as failed,
        pytest.raises(ValueError, match="bounds"),
    ):
        read_earthdata_flight(path)
    assert not failed.cite().data()["works"]


def test_explicit_coincidence():
    """The inverse requires an explicit, successful correction."""
    with citations.collect() as prediction:
        recorded = get_coincidence_recorded_rate(1, 0.1)
        with pytest.raises(ValueError, match="limit"):
            get_coincidence_corrected_rate(4, 0.1)
    with citations.collect() as correction:
        assert get_coincidence_corrected_rate(recorded, 0.1) == pytest.approx(1)
    assert _observed(prediction) == {"instrument.coincidence.forward"}
    assert _observed(correction) == {"instrument.coincidence.inverse"}


@pytest.mark.parametrize(
    ("field", "scope", "work"),
    [
        (
            "BC_mass_90_550_nm, ng std m-3",
            "sp2",
            "NASA.ATom_SP2_Instrument_Data_1672.1",
        ),
        (
            "OrgMass_PALMS, ug stdm-3",
            "palms",
            "NASA.ATom_PALMS_Instrument_Data_1733.1",
        ),
    ],
)
def test_flight_channel_definition(tmp_path, field, scope, work):
    """Reuse product documentation without reporting a verified download."""
    path = _flight(tmp_path / "flight.ict", [field], ["5,2"], data_info="STP")
    with citations.collect() as run:
        read_earthdata_flight(path)
    assert _observed(run) == {f"instrument.atom.{scope}"}
    uses = run.cite().data()["works"][work]["uses"]
    assert [(u["category"], u["priority"]) for u in uses] == [
        ("Definition", "P2")
    ]


def test_model_bins_do_not_select_observed_processing(tmp_path):
    """Model number is already per native bin."""
    from particula.instruments.earthdata_intercomparison import (
        read_atom_intercomparison,
    )

    table = tmp_path / "ATom1CAM5size20160729.txt"
    table.write_text(
        "month day hour minute second latitude longitude pressure(hPa) "
        + " ".join(f"bin{i:02}" for i in range(1, 41))
        + "\n7 29 12 0 0 45 120 900"
        + " 2" * 40
        + "\n"
    )
    grid = tmp_path / "APM_diameters.txt"
    grid.write_text(
        "DryDiam_nm\tDryDiamK_nm\n"
        + "".join(f"{i + 0.5}\t{i}\n" for i in range(1, 42))
    )
    with citations.collect() as run:
        data = read_atom_intercomparison(
            table, diameters=grid, rows=slice(0, 1)
        )
    assert _observed(run) == {"instrument.atom.model"}
    assert "TSI2012AerosolStatistics" not in run.cite().data()["works"]
    np.testing.assert_array_equal(data.number_per_bin_m3, np.full((1, 40), 2e6))


@pytest.mark.parametrize(
    ("prefix", "scope", "basis"),
    [
        ("LAS", "instrument.las.calibration", "optical"),
        ("SMPS", "instrument.smps.activate", "electrical_mobility"),
    ],
)
def test_activate_sizing(tmp_path, prefix, scope, basis):
    """The same campaign uses two distinct size conventions."""
    path = _flight(
        tmp_path / "flight.ict",
        [f"{prefix}_Bin01, #/cm3, concentration"],
        ["5,4"],
        data_info="standard volume",
        campaign="ACTIVATE",
        extra="grid\nMid points: 100\nLower Bounds: 80\nUpper Bounds: 125",
    )
    with citations.collect() as run:
        result = read_earthdata_flight(path)
    assert result.diameter_basis == basis
    assert _observed(run) == {scope, "instrument.per_decade"}
    assert "Schlosser2025ACTIVATE" in run.cite().data()["works"]


def test_empty_coincidence():
    """An empty broadcast evaluates no detector rates."""
    with citations.collect() as run:
        get_coincidence_recorded_rate([], 0.1)
        get_coincidence_corrected_rate(1, [])
    assert not run.cite().data()["works"]


def test_profile_guards():
    """Reader overrides and rejected deployments cannot claim a 3010."""
    from particula.data import (
        Deployment,
        MeasurementReader,
        OperationRegistry,
        read_measurement,
    )

    registry = OperationRegistry()
    registry.register_reader(
        "lab.custom", lambda *a, **kw: read_measurement(*a, **kw)
    )
    path = _FILES / "counter.csv"
    late = Deployment("counter", start="2030-01-01T00:00:00Z")
    with citations.collect() as run:
        ParticleCounter(registry=registry, reader="lab.custom").read(path)
        ParticleCounter().read(path, reader_factory=MeasurementReader)
        with pytest.raises(ValueError, match="outside the deployment"):
            ParticleCounter(deployment=late).read(path)
    assert not run.cite().data()["works"]


def test_arm_pending_and_unmapped(tmp_path):
    """ARM SP2 cannot inherit the ATom dataset, ACSM has no verified use."""
    from particula.instruments.tests.arm_sp2_test import _write as write_sp2

    path = tmp_path / "arm.nc"
    write_sp2(path)
    with citations.collect() as run:
        read_arm_aerosol(path)
    assert _observed(run) == {"instrument.arm.sp2"}
    assert set(run.cite().data()["works"]) == {"Particula"}
    _write(path, "aosacsm.b1")
    with citations.collect() as acsm:
        read_arm_aerosol(path)
    assert not _observed(acsm)


@pytest.mark.parametrize(
    ("campaign", "channel", "scope"),
    [
        ("ACTIVATE", "CNgt3nm", "instrument.cpc"),
        ("ACTIVATE", "N_CCN_stdPT", "instrument.ccn"),
        ("ACTIVATE", "Sodium", None),
        ("FIREX-AQ", "ext_dry_532", None),
    ],
)
def test_flight_scalar(tmp_path, campaign, channel, scope):
    """Attribute only supported measurements on scalar flight paths."""
    unit = (
        "#/cm3"
        if scope
        else ("Mm-1" if channel == "ext_dry_532" else "ug stdm-3")
    )
    path = _flight(
        tmp_path / "flight.ict",
        [f"{channel}, {unit}"],
        ["5,2"],
        data_info="STP",
        campaign=campaign,
    )
    with citations.collect() as run:
        read_earthdata_flight(path)
    assert _observed(run) == ({scope} if scope else set())


@pytest.mark.parametrize(
    ("campaign", "channels", "scope"),
    [
        (
            "FIREX-AQ",
            ["dNdlogDp_UHSAS_1_TD", "dNdlogDp_UHSAS_2_TD"],
            "instrument.uhsas.widths",
        ),
        ("CAMP2Ex", ["APS_Bin01", "APS_Bin02"], "instrument.aps"),
        ("KORUS-AQ", ["APS_bin01_stdPT", "APS_bin02_stdPT"], "instrument.aps"),
    ],
)
def test_flight_widths(tmp_path, campaign, channels, scope):
    """Only FIREX-AQ needs inferred edges for its reported diameters."""
    uhsas = campaign == "FIREX-AQ"
    diameters = (100, 150) if uhsas else (900, 1100)
    path = _flight(
        tmp_path / "flight.ict",
        [
            f"{name}, #/cm3, bin center {d} nm"
            for name, d in zip(channels, diameters, strict=True)
        ],
        ["5,2,3"],
        campaign=campaign,
        data_info="standard volume",
        extra="DlogDp varies" if uhsas else "0.05 below 1000 nm, 0.1 above",
    )
    with citations.collect() as run:
        read_earthdata_flight(path)
    assert _observed(run) == {scope, "instrument.per_decade"}
    if uhsas:
        uses = run.cite().data()["works"]["UinUHSAS"]["uses"]
        assert uses[0]["leaves"] == [scope]
