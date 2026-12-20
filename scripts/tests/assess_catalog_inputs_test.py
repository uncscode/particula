"""Offline inventory, independent box checks and diagnostic fault controls."""

import hashlib
import json
import socket
from collections import Counter, defaultdict
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scripts import assess_catalog_inputs as inputs
from scripts import audit_chemistry_catalog as audit
from scripts import catalog_box_checks as boxes


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    """Exercise the real pinned release once without network or user state."""
    work = tmp_path_factory.mktemp("inputs")
    output = work / "report"
    cache = work / "user.db"

    def offline(*args, **kwargs):
        pytest.fail("unexpected network access")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket, "getaddrinfo", offline)
        patch.setattr(socket.socket, "connect", offline)
        patch.setenv("PARTICULA_CHEM_CATALOG", str(cache))
        inputs.assess(output)
        assert not cache.exists()
        with pytest.raises(FileExistsError):
            inputs.assess(output)
    report = json.loads((output / "assessment.json").read_bytes())
    paths = output / "pathways.jsonl"
    with paths.open("rb") as data:
        assert (
            hashlib.file_digest(data, "sha256").hexdigest()
            == report["paths_sha256"]
        )
    with paths.open("rb") as data:
        rows = {
            (r["configuration"], r["label"]): r for r in map(json.loads, data)
        }
    assert len(rows) == 19655
    return report, rows


def test_inventory_and_filters(evidence):
    """Require complete routes, tagged stage boundaries and exact blind spots."""
    report, rows = evidence
    configs = report["configurations"]
    assert sum(c["terms"] for c in configs.values()) == 71339
    assert sum(c["indexed_ids"] for c in configs.values()) == 19621
    assert sum(len(c["public_filters"]) for c in configs.values()) == 110
    assert len(report["probes"]) == 104
    assert Counter(r["conversion"] for r in rows.values()) == dict(
        default=2304, oxygen_only=7, rejected=17344
    )
    missing = {
        key for key, r in rows.items() if r["term_index"] == "verified absent"
    }
    assert missing == {("pmcamx", str(i)) for i in range(157, 191)}
    assert {rows[key]["id"] for key in missing} == set(
        configs["pmcamx"]["missing_stoichiometry"]
    )
    families = set()
    sampled = set()
    for (key, label), r in rows.items():
        assert r["physical_validation"] == "untested"
        assert r["owner"] and r["action"] and r["confidence"]
        assert r["listing"] == r["snapshot_lock"] == "passed"
        families.add((key, r["family"]))
        if (key, label) in missing:
            assert r["show"] == "passed" and r["family"] == "listing"
            assert not r["source_species"]
        if r["show"] == "untested":
            assert not r["singleton_attempts"]
            continue
        sampled.add((key, r["family"]))
        default, closed = r["singleton_attempts"]
        assert (
            default["close_oxygen"] is False and closed["close_oxygen"] is True
        )
        assert default["lock_sha256"] != closed["lock_sha256"]
        assert (default["export"] == "passed") == (r["conversion"] == "default")
        assert (closed["export"] == "passed") == (r["conversion"] != "rejected")
        for attempt in (default, closed):
            if attempt["export"] == "rejected":
                assert (
                    attempt["error"] == r["id"] + ": " + r["first_diagnostic"]
                )
                assert (
                    attempt["binding"]
                    == attempt["integration"]
                    == attempt["comparison"]
                    == "untested"
                )
    assert families == sampled
    assert set(report["family_inputs"]) == {family for _, family in families}


def test_overlapping_requirements(evidence):
    """A supplied J changes frequency, leaving atoms per event unchanged."""
    report, rows = evidence
    photolysis = [r for r in rows.values() if r["family"] == "photolysis"]
    assert len(photolysis) == 3086
    assert sum(bool(r["source_atom_delta"]) for r in photolysis) == 1431
    assert sum(r["source_atom_delta"] is None for r in photolysis) == 240
    # No false residual from rounding fractional source stoichiometry.
    assert rows["waccm", "CH3OOH_OH"]["source_atom_delta"] == {}
    photo = rows["mcm", "101"]
    assert photo["family"] == "photolysis"
    # Source BIACETOH (O3) -> CH3CO3 (O3) + HOCH2CO3 (O4), regardless of J.
    assert photo["source_atom_delta"] == {"O": 3 + 4 - 3}
    assert rows["camx", "1"]["source_atom_delta"] == {}
    assert rows["camx", "12"]["source_atom_delta"] == {"O": -2}
    assert rows["mcm-full", "1000"]["source_atom_delta"] == {"O": -1}
    assert "RO2" in rows["mcm-full", "1000"]["signals"]
    pools = [r for r in rows.values() if "RO2" in r["signals"]]
    assert len(pools) == 2650
    assert sum(bool(r["source_atom_delta"]) for r in pools) == 2647
    falloff = rows["e3sm", "HO2NO2f"]
    assert falloff["fixed"] == ["M"] and "HO2NO2" in falloff["unknown"]
    assert falloff["source_atom_delta"] is None
    for key in ("pmcamx-soap", "pmcamx-soap-alt"):
        assert rows[key, "SOAP1"]["source_atom_delta"] is None
        meta = report["probes"][key + "/SOAP1"]["metadata"]
        assert meta["product_bins"] == ["CAS3"]
        assert meta["yield_bins"][1] == "CAS3"
        assert (
            meta["low_nox_yields"][1] == 0.0046
            and meta["high_nox_yields"][1] == 0.0023
        )
    for result in rows["waccm", "CH2O_OH"]["singleton_attempts"]:
        assert (
            result["binding"] == "passed"
            and result["integration"] == "untested"
        )


def test_paired_fixed_collider(evidence):
    """M cancels only in the atom ledger, retaining other uncertainties."""
    _, rows = evidence
    paired = [r for r in rows.values() if "paired_fixed_M" in r["signals"]]
    assert len(paired) == 42
    assert all("M" in r["fixed"] and "M" not in r["unknown"] for r in paired)
    assert sum(r["source_atom_delta"] == {} for r in paired) == 13
    assert sum(r["source_atom_delta"] is None for r in paired) == 26
    assert rows["waccm", "CO_OH_M"]["source_atom_delta"] == {"O": 2}
    assert rows["e3sm", "lco_ho2"]["source_atom_delta"] == {"C": -1}
    assert rows["e3sm", "uci4"]["source_atom_delta"] == {"O": -2}
    assert rows["e3sm", "uci8"]["source_atom_delta"] == {}
    assert rows["e3sm", "uci9"]["unknown"] == ["CH3CO3", "PAN"]
    assert rows["e3sm", "uci9"]["source_atom_delta"] is None
    for label in ("uci4", "uci8", "uci9"):
        row = rows["e3sm", label]
        assert row["first_diagnostic"] == "unmapped molecular identity M"
        assert row["family"] == "identity" and "collider" in row["action"]
        assert row["owner"] == "host kineticist"
    for key in (
        ("wrf-chem", "J001"),
        ("wrf-chem", "T002"),
        ("wrf-chem", "T017"),
        ("cmaq", "R038"),
    ):
        assert "M" in rows[key]["unknown"]
        assert rows[key]["source_atom_delta"] is None


def test_collider_cancellation_boundaries():
    """Matching coefficients alone do not identify a bare fixed collider."""
    entry = dict(
        equation="H + M = H + M",
        reactants={"H": 1, "M": 1},
        products={"H": 1, "M": 1},
        metadata={"fixed_species": ["M"]},
    )
    assert inputs._paired_collider(entry)
    assert not inputs._paired_collider(dict(entry, metadata={}))
    assert not inputs._paired_collider(dict(entry, products={"H": 1, "M": 2}))
    assert not inputs._paired_collider(
        dict(entry, equation="H + M{ = O2} = H + M")
    )
    assert not inputs._paired_collider(
        dict(
            entry, metadata={"fixed_species": ["M"], "annotated_equation": True}
        )
    )


def test_input_evidence(evidence):
    """Separate recorded units, host verification and suggested inputs."""
    report, rows = evidence
    missing = [r for r in rows.values() if r["raw_rate_model"] is None]
    assert len(missing) == 7063
    assert sum("input_metadata" in r["unit_evidence"] for r in missing) == 216
    unknown = ["unknown, verify with host"]
    assert rows["mcm", "101"]["unit_evidence"] == unknown
    assert rows["waccm", "CO_OH_M"]["unit_evidence"] == unknown
    assert rows["e3sm", "uci4"]["raw_rate_model"]["order"] == 3
    assert "collider" in report["family_inputs"]["falloff"]
    assert "confirmed" in report["family_inputs"]["photolysis"]
    assert rows["mcm-full", "16371"]["unit_evidence"] == ["raw_rate_model"]
    deck = rows["camx", "112"]
    assert deck["raw_rate_model"] is None
    units = deck["input_metadata"]["source_rate_units"]
    assert (
        units["concentration_unit"] == "molecule/cm^3"
        and units["time_unit"] == "s"
    )
    for key in ("pmcamx-soap", "pmcamx-soap-alt"):
        precursor = rows[key, "SOAP1"]["input_metadata"]
        assert rows[key, "SOAP1"]["unit_evidence"] == ["input_metadata"]
        assert precursor["unit_evidence"] == "archived SOAP/soachem.f"
        assert precursor["yield_unit"] == "ppm/ppm"
        assert precursor["activation_temperature_unit"] == "K"
        assert precursor["prefactor_unit"] == "cm^3/molecule/s"
        assert precursor["yield_bins"][1] == "CAS3"
        aging = rows[key, "aging-10-9"]["input_metadata"]
        assert (
            aging["host_rate_unit"] == "1/ppm/h"
            and aging["oxidant_unit"] == "ppm"
        )
        assert aging["yield_basis"] == "source gas-bin mixing ratio"


def test_host_rate_guidance(evidence):
    """Rate fields and unit locations cannot verify host behavior."""
    report, _ = evidence
    assert "importer interpretations" in report["rate_guidance"]
    assert "even without" in report["rate_guidance"]
    guidance = report["family_inputs"]
    assert "number density [M] in source units" in guidance["falloff"]
    for family in ("budget", "open", "reservoir"):
        assert all(
            term in guidance[family]
            for term in ("mol/m³/s", "density", "air basis", "lumped", "kg/m³")
        )


def test_e3sm_host_adjustments(evidence):
    """Check each comment reference against the pinned source identity."""
    _, rows = evidence
    manifest = json.loads((audit.builder.DATA / "snapshots.json").read_bytes())
    (source,) = manifest["e3sm"]["files"]
    assert source["name"] == "chem_mech.in"
    expected = {
        "uci1": ("174, 177-182", "J(jo1d)"),
        "uci2": ("177-182", "J(jo1d)"),
        "uci3": ("177-182", "J(jo1d)"),
        "uci4": ("199", "water enhancement"),
        "uci5": ("201", "water enhancement"),
        "uci6": ("213-215", "custom coefficients"),
        "uci7": ("221", "forward rate divided"),
        "uci8": ("223", "forward rate divided"),
        "uci9": ("225", "forward rate divided"),
    }
    flagged = {
        key for key, row in rows.items() if "host_adjustment" in row["signals"]
    }
    assert flagged == {("e3sm", label) for label in expected}
    for label, (lines, note) in expected.items():
        row = rows["e3sm", label]
        warning = row["rate_review"]["host_adjustment"]
        assert warning["url"] == source["url"]
        assert warning["sha256"] == source["sha256"]
        assert warning["comment_lines"] == lines
        assert note in warning["comment"]
        if label in ("uci1", "uci2", "uci3"):
            assert "quenching" in warning["comment"]
        assert "adjustments and units in host code" in row["action"]
        assert row["raw_rate_model"] and row["unit_evidence"] == [
            "raw_rate_model"
        ]
        assert row["conversion"] == "rejected" and row["first_diagnostic"]


def test_host_comments_are_snapshot_specific():
    """Reusing a UCI label or changing the source must not transfer evidence."""
    with (audit.builder.DATA / "e3sm.jsonl").open() as data:
        row = next(r for r in map(json.loads, data) if r["label"] == "uci8")
    row.update(source="e3sm", snapshot=inputs.E3SM_SNAPSHOT)
    assert "host_adjustment" in inputs._screen(row)["rate_review"]
    for change in (
        dict(source="waccm"),
        dict(snapshot=row["snapshot"] + "0"),
        dict(label="uci10"),
    ):
        assert not inputs._screen(dict(row, **change))["rate_review"]


def test_photolysis_diagnostic_conflict(evidence):
    """Keep the original denial but refer embedded hv for importer review."""
    _, rows = evidence
    conflicts = {
        key for key, r in rows.items() if "photolysis_conflict" in r["signals"]
    }
    assert conflicts == {("mcm-full", "16371")}
    row = rows["mcm-full", "16371"]
    assert row["family"] == "photolysis"
    assert row["first_diagnostic"] == "requires a source photolysis frequency"
    assert "HVMK" in row["source_species"] and "hv" not in row["source_species"]
    assert row["raw_expression"] == "7.04E-11"
    assert row["source_atom_delta"] == {"O": 2}
    assert row["owner"] == "importer and host maintainers"
    assert "map branch J" not in row["action"]
    assert "unresolved" in row["rate_review"]["photolysis_conflict"]
    assert "map branch J" in rows["mcm", "101"]["action"]


def test_deck_zero_is_raw_evidence(evidence):
    """Distinguish J placeholders from zeros needing host interpretation."""
    _, rows = evidence
    zeros = [r for r in rows.values() if "zero_deck_prefactor" in r["signals"]]
    assert len(zeros) == 70
    assert sum(r["family"] == "photolysis" for r in zeros) == 57
    for row in zeros:
        assert row["raw_rate_model"]["A"] == 0 and "source_rate" not in row
        assert "inactive_prefactor" not in row["signals"]
        assert row["conversion"] == "rejected"
    assert rows["camx", "1"]["rate_review"] == {
        "zero_deck_prefactor": "photolysis placeholder"
    }
    assert rows["pmcamx", "157"]["rate_review"] == {
        "zero_deck_prefactor": "unresolved host meaning"
    }


def test_kpp_leads_stay_outside_listed_balance(evidence):
    """Keep annotation and C_M evidence distinct from active terms."""
    _, rows = evidence
    thermal = rows["wrf-chem", "T015"]
    photo = rows["wrf-chem", "J002"]
    assert thermal["fixed"] == photo["fixed"] == []
    assert thermal["annotations"] == ["{ + M}", "{ + M}"]
    assert thermal["concentration_references"] == ["C_M"]
    assert thermal["provisional_fixed"] == ["M"]
    assert "M" not in thermal["source_species"]
    assert thermal["source_atom_delta"] == {}
    assert photo["annotations"] == ["{ + O2}"]
    assert photo["concentration_references"] == []
    assert photo["provisional_fixed"] == ["O2"]
    assert "O2" not in photo["source_species"]
    assert photo["source_atom_delta"] == {"O": -2}


@pytest.mark.parametrize(
    ("key", "label", "a", "activation"),
    [("waccm", "NO_O3", "3e-12", 1500), ("mcm", "7", "1.4e-12", 1310)],
)
def test_guide_endpoints(evidence, key, label, a, activation):
    """Evaluate the source solution in molecules/cm³ with decimal arithmetic."""
    _, rows = evidence
    default, closed = rows[key, label]["singleton_attempts"]
    if key == "mcm":
        assert "--close-oxygen" in default["error"]
    else:
        assert default["actual_umol_m3"] == closed["actual_umol_m3"]
    with localcontext() as ctx:
        ctx.prec = 40
        initial = Decimal("6.02214076e11")
        k = Decimal(a) * (-Decimal(activation) / 298).exp()
        fraction = float((1 / initial + 60 * k) ** -1 / initial)
    for name in ("NO", "O3", "NO2", "O2"):
        expected = fraction if name in ("NO", "O3") else 1 - fraction
        assert closed["expected_umol_m3"][name] == pytest.approx(
            expected, rel=1e-14, abs=0
        )
        assert closed["actual_umol_m3"][name] == pytest.approx(
            expected, rel=2e-8, abs=0
        )
    assert "gas:O2" in closed["missing_oxygen_error"]
    assert closed["budgets"] == pytest.approx(
        dict(N_umol_m3=1, O_umol_m3=4, mass_kg_m3=7.8003e-8), rel=1e-12, abs=0
    )


def test_component_and_inventory_faults(evidence):
    """Detect a balanced extent error and drift below component tolerance."""
    _, rows = evidence
    runs = [
        a
        for r in rows.values()
        for a in r["singleton_attempts"]
        if a["integration"] == "passed"
    ]
    assert len(runs) == 9 and all(a["comparison"] == "passed" for a in runs)
    run = rows["waccm", "NO_O3"]["singleton_attempts"][0]
    exact = np.array(
        [run["expected_umol_m3"][n] for n in ("NO", "O3", "NO2", "O2")]
    )
    for fault in ([1e-5, 1e-5, -1e-5, -1e-5], [0, 0, 0, 1e-10]):
        with pytest.raises(AssertionError):
            boxes._compare(exact + fault, 3e-12, 1500)


def test_listing_survives_index_damage(tmp_path, monkeypatch):
    """Exercise both the SQL and public filter controls on scratch data."""
    catalog = audit.ChemistryCatalog(tmp_path / "scratch.db")
    data = audit.builder.DATA
    snap = json.loads((data / "snapshots.json").read_bytes())["e3sm"]
    sid = snap["id"]
    with catalog._db() as db:
        audit.bundle._install_snapshot(
            db, snap, (data / "e3sm.jsonl").read_bytes()
        )
    index: defaultdict[tuple, set] = defaultdict(set)
    for row in catalog.selection([sid])["reactions"]:
        inputs._terms(row, index)
    inputs._search(catalog, sid, index)
    with monkeypatch.context() as patch:
        patch.setattr(catalog, "search", lambda **kw: [])
        with pytest.raises(ValueError, match="public filter mismatch"):
            inputs._search(catalog, sid, index)
    assert catalog.search(snapshot=sid, species="NO")
    with catalog._db() as db:
        db.execute("DELETE FROM terms")
    assert not catalog.search(snapshot=sid, species="NO")
    assert len(audit._selection(catalog, snap, tmp_path)["reactions"]) == 104
    with pytest.raises(ValueError, match="term index mismatch"):
        inputs._search(catalog, sid, index)
