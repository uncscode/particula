"""Check the box requirements against pinned equations and host conventions."""

import json

import pytest
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.cli import main
from scripts import audit_chemistry_catalog as audit


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """Rebuild and install catalog 1.0.0 entirely offline."""
    work = tmp_path_factory.mktemp("catalog")
    catalog = ChemistryCatalog(work / "db")
    snapshots = audit._install(catalog, work / "assets")
    return catalog, {k: s["id"] + "/" for k, s in snapshots.items()}


def _inputs(report, rid):
    return {
        (i["quantity"], i["species"]): i
        for i in report["inputs"]
        if rid in i["channels"]
    }


def test_titration(release, tmp_path, monkeypatch, capsys):
    """Oxygen is always evolving for WACCM, opt-in for MCM, never implicit."""
    catalog, ids = release
    w = ids["waccm"] + "NO_O3"
    m = ids["mcm"] + "7"
    default = catalog.requirements([w, m])
    assert default["channels"][m]["source_atom_delta"] == {"O": -2}
    assert ("initial concentration", "O2") not in _inputs(default, m)
    assert default["channels"][m]["native_reaction"] is None
    assert default["channels"][w]["oxygen"] == "unchanged"
    assert not default["channels"][w]["blockers"]
    closed = catalog.requirements(m, close_oxygen=True)
    assert closed["channels"][m]["oxygen"] == "explicit evolving O2"
    assert closed["channels"][m]["source_atom_delta"] == {"O": -2}
    assert not closed["channels"][m]["blockers"]
    for report, rid, a, c in (
        (default, w, 3e-12, -1500),
        (closed, m, 1.4e-12, -1310),
    ):
        inputs = _inputs(report, rid)
        raw = report["channels"][rid]["raw_rate_model"]
        assert (raw["A"], raw["C"]) == (a, c)
        assert inputs["A", None]["units"] == "m^3/mol/s"
        assert inputs["temperature", None]["units"] == "K"
        assert inputs["pressure", None]["status"] == "conditional"
        assert inputs["particle state", None]["status"] == "optional"
        assert inputs["reaction flux", None]["units"] == "mol/m^3/s"
        assert ("photolysis frequency", None) not in inputs
        for name in ("NO", "NO2", "O3", "O2"):
            initial = inputs["initial concentration", name]
            assert initial["role"] == (
                "product" if name in ("NO2", "O2") else "evolving"
            )
            assert initial["time_support"] == "initial"
            assert (
                initial["units"] == "kg/m^3" and initial["status"] == "required"
            )
            assert inputs["molar mass", name]["units"] == "kg/mol"
            assert inputs["molar concentration", name]["units"] == "mol/m^3"
    lock = tmp_path / "closed.lock"
    catalog.export([m], lock, target="lock", close_oxygen=True)
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "missing"))
    main(["chem", "requirements", "--lock", str(lock), "--json"])
    assert json.loads(capsys.readouterr().out) == closed


def test_families(release):
    """Expect one identified pathway per family plus independent warnings."""
    catalog, ids = release
    cases = {
        ("waccm", "NO_O3"): "default",
        ("mcm", "7"): "oxygen_only",
        ("camx", "1"): "photolysis",
        ("camx", "10"): "orders",
        ("camx", "100"): "identity",
        ("camx", "112"): "CAMx rate",
        ("camx", "12"): "budget",
        ("camx", "18"): "open",
        ("cmaq", "HAL_Ozone"): "CMAQ rate",
        ("cmaq", "R040"): "reservoir",
        ("cmaq", "R059"): "yield",
        ("e3sm", "HO2NO2f"): "falloff",
        ("waccm", "usr_NO2_aer"): "routine",
        ("wrf-chem", "T007"): "annotation",
        ("pmcamx", "157"): "listing",
        ("pmcamx-soap", "SOAP1"): "SOAP",
        ("pmcamx-soap-alt", "aging-10-9"): "aging",
        ("mcm-full", "1000"): "expression",
    }
    expected = {ids[k] + label: v for (k, label), v in cases.items()}
    report = catalog.requirements(list(expected))
    rows = report["channels"]
    assert {k: r["family"] for k, r in rows.items()} == expected
    assert all(r["blockers"] for r in rows.values() if r["family"] != "default")
    photo = ids["camx"] + "1"
    assert (
        rows[photo]["rate_review"]["zero_deck_prefactor"]
        == "photolysis placeholder"
    )
    assert rows[photo]["source_atom_delta"] == {}
    assert (
        _inputs(report, photo)["temperature", None]["status"] == "conditional"
    )
    assert (
        _inputs(report, photo)["photolysis frequency", None]["units"] == "1/s"
    )
    routine = ids["waccm"] + "usr_NO2_aer"
    assert ("photolysis frequency", None) not in _inputs(report, routine)
    assert rows[routine]["source_atom_delta"] == {"H": 1, "O": 0.5}
    assert (
        "surface area"
        in _inputs(report, routine)["particle state", None]["basis"]
    )
    assert ("collider concentration", "M") in _inputs(
        report, ids["camx"] + "10"
    )
    pool = ids["mcm-full"] + "1000"
    assert ("RO2 pool", None) in _inputs(report, pool)
    assert rows[pool]["source_atom_delta"] == {"O": -1}
    gap = ids["pmcamx"] + "157"
    assert rows[gap]["source_atom_delta"] is None
    assert (
        rows[gap]["rate_review"]["zero_deck_prefactor"]
        == "unresolved host meaning"
    )
    assert all(name is None for _, name in _inputs(report, gap))


def test_host_evidence(release):
    """Separate J and budget needs, comments, colliders and unknown terms."""
    catalog, ids = release
    uci = [ids["e3sm"] + f"uci{i}" for i in range(1, 10)]
    hv = ids["mcm-full"] + "16371"
    j = ids["mcm"] + "101"
    wrf = ids["wrf-chem"] + "T015"
    report = catalog.requirements([*uci, hv, j, wrf, ids["wrf-chem"] + "T033"])
    rows = report["channels"]
    assert "photolysis_conflict" in rows[hv]["blockers"]
    assert ("photolysis frequency", None) not in _inputs(report, hv)
    assert rows[hv]["source_atom_delta"] == {"O": 2}
    assert rows[j]["source_atom_delta"] == {"O": 4}
    assert {"photolysis", "atom_residual"} <= rows[j]["blockers"].keys()
    assert rows[wrf]["provisional_fixed"] == ["M"]
    assert rows[wrf]["concentration_references"] == ["C_M"]
    assert (
        _inputs(report, ids["wrf-chem"] + "T033")["humidity", None]["status"]
        == "required"
    )
    for i, rid in enumerate(uci, 1):
        assert "host_adjustment" in rows[rid]["blockers"]
        assert (("photolysis frequency", None) in _inputs(report, rid)) == (
            i <= 3
        )
        assert rows[rid]["native_reaction"] is None
    assert rows[uci[3]]["source_atom_delta"] == {"O": -2}
    assert rows[uci[7]]["source_atom_delta"] == {}
    assert ("collider concentration", "M") in _inputs(report, uci[7])
    assert rows[uci[8]]["unknown"] == ["CH3CO3", "PAN"]


def test_soap(release):
    """Keep alternative tables separate even when a precursor row matches."""
    catalog, ids = release
    precursor = [ids[k] + "SOAP1" for k in ("pmcamx-soap", "pmcamx-soap-alt")]
    aging = ids["pmcamx-soap"] + "aging-10-9"
    report = catalog.requirements([*precursor, aging])
    assert {"kind": "overlap", "channels": sorted(precursor)} in report[
        "conflicts"
    ]
    for rid in precursor:
        inputs = _inputs(report, rid)
        meta = report["channels"][rid]["metadata"]
        assert meta["yield_bins"][1] == "CAS3"
        assert (meta["low_nox_yields"][1], meta["high_nox_yields"][1]) == (
            0.0046,
            0.0023,
        )
        assert inputs["yield", None]["units"] == "ppm/ppm"
        assert inputs["oxidant", "OH"]["role"] == "prescribed"
        assert inputs["bin or precursor inventory", "CAS3"]["units"] == "ppm"
        assert inputs["pressure", None]["units"] == "mb"
        assert inputs["elapsed time", None]["units"] == "h"
        assert ("molar mass", "CAS3") not in inputs
    assert (
        _inputs(report, aging)["aging coefficient", None]["units"] == "1/ppm/h"
    )


def test_mixed_lock_and_shared_product(release, tmp_path):
    """A product and reactant share one initial state across the network."""
    catalog, ids = release
    source = tmp_path / "local"
    source.write_text(
        "Reactions\n[t] NO2 + O3 -> NO3 + O2 ; 1e-12\nEnd Reactions\n"
    )
    sid = catalog.import_file("waccm", source, release="1", mechanism="example")
    network = [sid, ids["waccm"] + "NO_O3"]
    report = catalog.requirements(network)
    lock = tmp_path / "mixed.lock"
    catalog.export(network, lock, target="lock")
    assert report == ChemistryCatalog(read_only=True).requirements(
        lock_path=lock
    )
    assert not report["network_issue"]
    initial = [
        i for i in report["inputs"] if i["quantity"] == "initial concentration"
    ]
    assert sorted(i["species"] for i in initial) == [
        "NO",
        "NO2",
        "NO3",
        "O2",
        "O3",
    ]
    shared = next(i for i in initial if i["species"] == "NO2")
    assert shared["role"] == "evolving" and shared["channels"] == sorted(
        report["channels"]
    )


def test_collider_evidence(release):
    """A symbol on the product side alone supplies no kinetic order."""
    catalog, ids = release
    wrf = ids["wrf-chem"]
    pm = ids["camx"]
    products = ["T002", "T017", "T126", "T216"]
    calls = ["T015", "T134", "T152", "T153"]
    report = catalog.requirements(
        [wrf + t for t in products + calls]
        + [pm + n for n in ("2", "10", "11")]
        + [ids["mcm"] + "20", ids["e3sm"] + "HO2NO2f"]
    )
    for label in products:
        row = report["channels"][wrf + label]
        assert "M" in row["unknown"] and row["source_atom_delta"] is None
        assert not {q for q, _ in _inputs(report, wrf + label)} & {
            "kinetic modifier",
            "collider concentration",
        }
    assert report["channels"][wrf + "T017"]["provisional_fixed"] == ["N2", "O2"]
    for rid in [wrf + t for t in calls] + [
        ids["mcm"] + "20",
        ids["e3sm"] + "HO2NO2f",
    ]:
        assert (
            _inputs(report, rid)["collider concentration", "M"]["status"]
            == "required"
        )
    for label, name in (("2", "M"), ("2", "O2"), ("10", "M"), ("11", "H2O")):
        quantity = (
            "collider concentration" if name == "M" else "kinetic modifier"
        )
        item = _inputs(report, pm + label)[quantity, name]
        assert item["units"] == "molecule/cm^3"
        assert "source order only" in item["basis"]


def test_conditional_host_inputs(release):
    """Trace the active routine's guarded reads apart from the comments."""
    catalog, ids = release
    uci = [ids["e3sm"] + f"uci{i}" for i in range(1, 10)]
    report = catalog.requirements(uci)
    for i, rid in enumerate(uci, 1):
        row = report["channels"][rid]
        routine = row["host_routine"]
        assert (
            routine["sha256"]
            == "a0e6c14909126b80969e8fa25392f1f48a8c7d00868fb82fdae0ac1ca047c24b"
        )
        assert routine["url"].endswith("/mozart/llnl_O1D_to_2OH_adj.F90")
        assert routine["condition"] and "93-96" in routine["lines"]
        inputs = _inputs(report, rid)
        if i <= 6:
            assert inputs["temperature", None]["status"] == "required"
            assert inputs["temperature", None]["units"] == "K"
            assert ("forward rate", None) not in inputs
        else:
            forward = ("HO2NO2f", "N2O5f", "PANf")[i - 7]
            assert forward == routine["forward_rate"]
            assert forward in inputs["forward rate", None]["basis"]
            assert inputs["forward rate", None]["units"] is None
        if i <= 3:
            assert "interchanged" in routine["caution"]
            for name in ("N2", "O2", "H2O"):
                assert (
                    inputs["host adjustment concentration", name]["units"]
                    == "#/cm^3"
                )
        elif i <= 5:
            assert ("host adjustment concentration", "H2O") in inputs
            assert ("host adjustment concentration", "N2") not in inputs
    assert (
        _inputs(report, uci[5])["collider concentration", "M"]["units"]
        == "#/cm^3"
    )
    assert "twice" in report["channels"][uci[5]]["host_routine"]["caution"]
    assert "M" not in report["channels"][uci[5]]["reactants"]


def test_alternative_bin_transfers(release):
    """All twenty changed yields and both empty product rows retain both IDs."""
    catalog, ids = release
    a, b = ids["pmcamx-soap"], ids["pmcamx-soap-alt"]
    report = catalog.requirements([a[:-1], b[:-1]])
    pairs = {
        tuple(c["channels"]): c
        for c in report["conflicts"]
        if c["kind"] == "overlap"
    }
    for label in ("SOAP1", "SOAP13", "SOAP16"):
        assert tuple(sorted((a + label, b + label))) in pairs
    divergent = [
        p
        for p in pairs.values()
        if "yields" in p
        and len({tuple(side.items()) for side in p["yields"].values()}) > 1
    ]
    assert len(divergent) == 20
    label = "aging-20-19"
    pair = pairs[tuple(sorted((a + label, b + label)))]
    assert pair["yields"] == {
        a + label: {"CG19": 1.075},
        b + label: {"CG19": 1.0},
    }
    assert not catalog.requirements([a[:-1]])["conflicts"]
    assert all(
        len(p) == 2 and p[0].split("/")[-1] == p[1].split("/")[-1]
        for p in pairs
    )


def test_temperature_before_conversion(release):
    """Read raw C, b, pressure laws and operators independently of closure."""
    catalog, ids = release
    closure = [
        ids[k] + name
        for k, name in (
            ("camx", "3"),
            ("pmcamx", "3"),
            ("cmaq", "R036"),
            ("e3sm", "lo3_no"),
        )
    ]
    other = [
        ids[k] + name
        for k, name in (
            ("e3sm", "HO2NO2f"),
            ("e3sm", "lc2h4_oh"),
            ("e3sm", "uci8"),
            ("waccm", "BRO_NO2_M"),
            ("camx", "2"),
            ("camx", "17"),
            ("camx", "19"),
            ("camx", "46"),
            ("cmaq", "R038"),
            ("cmaq", "R057"),
        )
    ]
    for close in (True, False):
        report = catalog.requirements(closure + other, close_oxygen=close)
        for rid in closure + other:
            assert (
                _inputs(report, rid)["temperature", None]["status"]
                == "required"
            )
        for rid in closure:
            assert bool(report["channels"][rid]["native_reaction"]) == close
    # Only the isolated primary channel has a supplied-J box contract.
    primary = ids["camx"] + "1"
    isolated = _inputs(catalog.requirements(primary), primary)
    assert isolated["temperature", None]["status"] == "required"
    mixed = catalog.requirements([primary, ids["camx"] + "2"])
    source = _inputs(mixed, primary)
    assert source["temperature", None]["status"] == "conditional"
    assert source["effective rate law", None]["provider"] == "host"
    for rid in (
        ids["cmaq"] + "R070",
        ids["waccm"] + "usr_NO2_aer",
    ):
        assert (
            _inputs(catalog.requirements(rid), rid)["temperature", None][
                "status"
            ]
            == "conditional"
        )


def test_order_units_and_channel_dimensions(release):
    """Raw order distinguishes A units, including unresolved host divisors."""
    catalog, ids = release
    expected = {
        ids["camx"] + "2": "cm^6/molecule^2/s",
        ids["camx"] + "10": "cm^3/molecule/s",
        ids["waccm"] + "NO_O3": "cm^3/molecule/s",
        ids["waccm"] + "E90_tau": "1/s",
    }
    divisors = [ids["e3sm"] + f"uci{i}" for i in (7, 8, 9)]
    report = catalog.requirements(
        [
            *expected,
            *divisors,
            ids["camx"] + "1",
            ids["mcm"] + "101",
            ids["mcm"] + "7",
        ]
    )
    for rid, unit in expected.items():
        item = _inputs(report, rid)["source A", None]
        assert item["units"] == unit and not set(item["channels"]) & set(
            divisors
        )
    for rid in divisors:
        item = _inputs(report, rid)["source A", None]
        assert item["units"] is None and "divisor" in item["basis"]
        assert report["channels"][rid]["raw_rate_model"]["A"] > 0
    for item in report["inputs"]:
        if item["quantity"] in {
            "reaction flux",
            "rate coefficient",
            "photolysis frequency",
            "material exchange",
            "reservoir exchange",
            "forward rate",
            "source A",
        }:
            assert "channel" in item["dimensions"]
        if item["quantity"] == "photolysis frequency":
            assert "radiation-model" in item["basis"]
        if item["quantity"] == "temperature":
            assert item["dimensions"] == "box"


def test_heterogeneous_host_resolution(release):
    """A provisional name or operator needs resolution before choosing bins."""
    catalog, ids = release
    report = catalog.requirements([ids[k][:-1] for k in ("waccm", "cmaq")])
    rows = report["channels"]
    names = [rid for rid, r in rows.items() if r["label"].endswith("_aer")]
    operators = [
        rid for rid, r in rows.items() if "HETERO_" in r["raw_expression"]
    ]
    assert (len(names), len(operators)) == (13, 11)
    for rid in names + operators:
        row = rows[rid]
        assert "heterogeneous_uptake" in row["blockers"]
        inputs = _inputs(report, rid)
        resolution = inputs["uptake or external host rate", None]
        assert (
            resolution["status"] == "required" and resolution["units"] is None
        )
        assert ("provisional" in resolution["evidence"]) == (rid in names)
        assert inputs["particle state", None]["status"] == "conditional"
        assert ("photolysis frequency", None) not in inputs
    assert "atom_residual" in rows[ids["waccm"] + "usr_NO2_aer"]["blockers"]
    assert "missing_side" in rows[ids["cmaq"] + "HET_HO2"]["blockers"]
    assert (
        "heterogeneous_uptake" not in rows[ids["waccm"] + "NO_O3"]["blockers"]
    )


def test_bin_blockers_and_zero_support(release):
    """Zero endpoints represent declared bins and do not need a gas closure."""
    catalog, ids = release
    report = catalog.requirements(
        [ids[k][:-1] for k in ("pmcamx-soap", "pmcamx-soap-alt")]
    )
    zeros = []
    for rid, row in report["channels"].items():
        blockers = row["blockers"]
        assert {
            "rate_law",
            "bin_mapping",
            "yield_basis",
            "oxidant_exposure",
        } <= blockers.keys()
        assert (
            not {"atom_residual", "missing_side", "unmapped"} & blockers.keys()
        )
        assert row["source_atom_delta"] is None
        if row["family"] == "aging":
            assert (
                not {"density_scaling", "nox_interpolation"} & blockers.keys()
            )
            assert "gas-bin" in blockers["yield_basis"]
        elif row["label"] in ("SOAP13", "SOAP16"):
            zeros.append(rid)
            assert "zero" in row["dependencies"]["yield_table"]
            assert "missing_side" not in row["signals"]
            assert (
                not {"density_scaling", "nox_interpolation"} & blockers.keys()
            )
            assert (
                row["metadata"]["yield_bins"]
                and not row["metadata"]["product_bins"]
            )
        else:
            assert "density_scaling" in blockers
            assert ("nox_interpolation" in blockers) == (
                row["metadata"]["low_nox_yields"]
                != row["metadata"]["high_nox_yields"]
            )
    assert len(zeros) == 4
    assert len([c for c in report["conflicts"] if c["kind"] == "overlap"]) == 71


def test_local_soap_units_and_overlap(release, tmp_path):
    """A change to a single endpoint does not change table identity."""
    catalog, ids = release
    template = """      subroutine soachem()
      data rkpar / 8.1d-13,0.0 / ! rxn 1: PAR + OH
      data lnoxval / 0.0,0.0046,VALUE,0.0 / ! rxn 1
      data hnoxval / 0.0,0.0023,0.,0.0 / ! rxn 1
      data idCG / 2,3,4,5 / ! rxn 1
      dcCG(19) = 0
c-----Calculate and Apply Gain and Loss
      do iorg = 19,19
        cCG(iorg) = cCG(iorg) - dcCG(iorg) + (1.075) * dcCG(iorg+1)
      enddo
"""
    source = tmp_path / "soachem.f"
    local = []
    for value in ["0.0", "0.10", "0.20"]:
        source.write_text(template.replace("VALUE", value))
        local.append(
            catalog.import_file(
                "pmcamx", source, release="local", mechanism="SOAP"
            )
        )
    for a, b in zip(local[:-1], local[1:], strict=True):
        pairs = sorted([a + "/SOAP1", b + "/SOAP1"])
        assert catalog.requirements(pairs)["conflicts"] == [
            {"kind": "overlap", "channels": pairs}
        ]
    pinned = ids["pmcamx-soap"] + "SOAP1"
    report = catalog.requirements([local[0], pinned])
    assert "ppm" not in str(report["guidance"])
    assert _inputs(report, pinned)["yield", None]["units"] == "ppm/ppm"
    for label in ["SOAP1", "aging-20-19"]:
        rid = local[0] + "/" + label
        assert "rate_units" in report["channels"][rid]["blockers"]
        for (quantity, _), item in _inputs(report, rid).items():
            if quantity in {
                "oxidant",
                "yield",
                "elapsed time",
                "aging coefficient",
            }:
                assert item["units"] is None


def test_pinned_operators(release, tmp_path):
    """Check host reads separately from raw powers and activation terms."""
    catalog, ids = release
    report = catalog.requirements(
        [ids[k][:-1] for k in ("camx", "pmcamx", "cmaq")]
    )
    rows = report["channels"]
    hal = ids["cmaq"] + "HAL_Ozone"
    marine = _inputs(report, hal)
    operator = rows[hal]["dependencies"]["operator"]
    assert operator["condition"] == "LSUNLIGHT and SEAWATER > 0.001"
    assert marine["pressure", None]["units"] == "atm"
    for quantity in ("pressure", "daylight", "marine surface fraction"):
        assert marine[quantity, None]["status"] == "required"
    assert marine["temperature", None]["status"] == "conditional"
    assert ("photolysis frequency", None) not in marine
    assert ("collider concentration", "M") not in marine
    assert {"host_condition", "missing_side"} <= rows[hal]["blockers"].keys()
    air = [
        rid
        for rid, r in rows.items()
        if r["source"] == "cmaq" and "&" in r["raw_expression"] and rid != hal
    ]
    assert len(air) == 17
    for rid in air:
        inputs = _inputs(report, rid)
        density = inputs["collider concentration", "M"]
        assert (
            density["units"] == "molecule/cm^3" and "CAIR" in density["basis"]
        )
        assert (
            density["status"] == "required"
            and inputs["pressure", None]["status"] == "conditional"
        )
        assert (inputs["temperature", None]["status"] == "conditional") == (
            rid == ids["cmaq"] + "R070"
        )
    for rev, fwd in [
        ("R064", "R063"),
        ("R067", "R066"),
        ("R167", "R166"),
        ("R169", "R168"),
    ]:
        rid = ids["cmaq"] + rev
        assert rows[rid]["dependencies"]["operator"]["references"] == [fwd]
        assert "air_density" in rows[rid]["blockers"]
    for key, count in (("camx", 23), ("pmcamx", 17)):
        compound = [
            rid
            for rid, row in rows.items()
            if row["source"] == key
            and row["metadata"].get("rate_type") in {"4", "6", "7"}
        ]
        assert len(compound) == count
        for rid in compound:
            operator = rows[rid]["dependencies"]["operator"]
            assert ("member" in operator) == (key == "pmcamx")
            inputs = _inputs(report, rid)
            assert inputs["collider concentration", "M"]["status"] == "required"
            assert (inputs["temperature", None]["status"] == "conditional") == (
                rid in {ids["camx"] + "120", ids["pmcamx"] + "66"}
            )
            assert (inputs["pressure", None]["status"] == "required") == (
                rid == ids["pmcamx"] + "29"
            )
    references = [
        rid for rid, r in rows.items() if r["metadata"].get("rate_type") == "5"
    ]
    assert len(references) == 34
    for rid in references:
        row = rows[rid]
        path = row["dependencies"]["operator"]["references"]
        inputs = _inputs(report, rid)
        assert inputs["temperature", None]["status"] == "required"
        assert inputs["referenced rate", None]["status"] == "required"
        # Independently follow the actual selected source rows.
        for label in path:
            assert row["metadata"]["rate_type"] == "5"
            assert float(row["raw_expression"].split()[3]) == int(label)
            row = rows[ids["camx"] + label]
        assert row["metadata"]["rate_type"] in {"3", "4"}
        assert (("collider concentration", "M") in inputs) == (
            row["metadata"]["rate_type"] == "4"
        )
    for rid in (
        hal,
        ids["camx"] + "200",
        ids["camx"] + "112",
        ids["pmcamx"] + "66",
    ):
        only = catalog.requirements(rid)
        assert only["channels"] == {rid: rows[rid]}
        assert (
            only["channels"][rid]["export_issue"]
            == catalog.show(rid)["export_issue"]
        )
        lock = tmp_path / "one.lock"
        catalog.export([rid], lock, target="lock")
        assert only == catalog.requirements(lock_path=lock)


def test_soap_table_and_active_support(tmp_path):
    """Use both bin screens, keeping roles and ignoring row positions."""
    from particula.dynamics.chemistry.catalog import ChemistryCatalog

    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "soachem.f"

    def alternative(roles="PAR + OH", bins="2,3,4,5", value="0.", second=False):
        rows = [
            (
                roles,
                "8.1d-13,0.0",
                f"0.,0.0046,{value},0.",
                "0.,0.0023,0.,0.",
                bins,
            )
        ]
        if second:
            rows.insert(
                0,
                (
                    "ISOP + NO3",
                    "7.1d-13,0.",
                    "0.,0.,0.1,0.",
                    "0.,0.,0.1,0.",
                    "2,3,4,5",
                ),
            )
        data = "      subroutine soachem()\n"
        for i, key in enumerate(("rkpar", "lnoxval", "hnoxval", "idCG"), 1):
            data += f"      data {key} / "
            for j, row in enumerate(rows, 1):
                end = "/" if j == len(rows) else ","
                data += f"{row[i]} {end} ! rxn {j}: {row[0]}\n"
                if j < len(rows):
                    data += "     & "
        source.write_text(data)
        sid = catalog.import_file(
            "pmcamx", source, release="local", mechanism="case"
        )
        return f"{sid}/SOAP{len(rows)}"

    first = alternative()
    for other in (
        alternative(second=True),
        alternative(bins="1,3,4,5"),
        alternative(bins="2,3,4,6"),
        alternative(value="0.1", second=True),
    ):
        assert catalog.requirements([first, other])["conflicts"] == [
            {"kind": "overlap", "channels": sorted([first, other])}
        ]
    for other in (
        alternative(roles="OH + PAR"),
        alternative(roles="PAR + NO3"),
        alternative(bins="2,1,4,5"),
    ):
        assert not any(
            c["kind"] == "overlap"
            for c in catalog.requirements([first, other])["conflicts"]
        )
