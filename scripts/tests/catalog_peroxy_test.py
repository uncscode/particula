"""Offline MCM peroxy sources, isolated oxygen selection and CPU extent."""

import json
import math
import re
from collections import Counter

import pytest
from particula.dynamics.chemistry.catalog import (
    ChemistryCatalog,
    reservoir,
    store,
)
from particula.dynamics.chemistry.catalog.closed_box import (
    _WEIGHTS,
    IncompatibleBoxInputError,
    MissingBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.dynamics.chemistry.tests.budget_cases import budget_report
from scripts import audit_chemistry_catalog as audit


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """Install both configurations via the verified offline release."""
    work = tmp_path_factory.mktemp("release")
    catalog = ChemistryCatalog(work / "db")
    return catalog, audit._install(catalog, work / "assets")


def _molecular_rate(row, temperature):
    """Read the three source constants and literal KPP laws independently."""
    constants = {
        "KAPHO2": "5.2E-13*EXP(980./TEMP)",
        "KRO2HO2": "2.91E-13*EXP(1300./TEMP)",
        "KRO2NO3": "2.3E-12",
    }
    name, *terms = row["expression"].split("*")
    definitions = row["metadata"].get("rate_definitions", {})
    if name in constants:
        assert definitions == {name: constants[name]}
        terms = constants[name].split("*") + terms
    else:
        assert not definitions
        terms.insert(0, name)
    value = float(terms.pop(0))
    if terms and terms[0].startswith("EXP"):
        match = re.fullmatch(r"EXP\((\d+)\./TEMP\)", terms.pop(0))
        assert match
        value *= math.exp(int(match[1]) / temperature)
    assert len(terms) <= 1
    return value * (float(terms[0]) if terms else 1)


def test_peroxy_inventory(release):
    """Reconcile all pins with installed evidence, including branch identity."""
    catalog, snapshots = release
    pins = reservoir._peroxy_pins().copy()
    counts = Counter()
    for key in ("mcm", "mcm-full"):
        snapshot = snapshots[key]["id"]
        lock = catalog.selection([snapshot])
        manifest = lock["snapshots"][snapshot]
        for row in lock["reactions"]:
            rid = row["id"]
            term = reservoir.reviewed_term(row, manifest)
            if rid not in pins:
                assert (term is not None) == (row["label"] == "14")
                continue
            pins.pop(rid)
            assert term is not None
            assert (term.species, term.stoichiometry, term.kinetic_order) == (
                "O2",
                1,
                0,
            )
            lhs, rhs = row["reactants"], row["products"]
            assert all(n == 1 for n in (*lhs.values(), *rhs.values()))
            (radical,) = lhs.keys() - {"HO2", "NO3"}
            assert radical in manifest["RO2"]
            if "NO3" in lhs:
                branch = "R4"
                assert "NO2" in rhs and len(rhs) == 2
            else:
                assert "HO2" in lhs
                branch = "R6d" if "OH" in rhs else "R6a"
                assert len(rhs) == (2 if branch == "R6d" else 1)
            assert f" {branch} " in term.evidence[1]
            counts[key, branch] += 1
            a, c, b, ref = row["kinetics"]
            assert row["rate_model"] == dict(
                A=a,
                C=c,
                b=0,
                Tref=300,
                order=2,
                time_unit="s",
                temperature_unit="K",
                concentration_unit="molecule/cm^3",
                formula="A * (T/Tref)**b * exp(C/T)",
            )
            for temperature in (265, 310):
                assert a * (temperature / ref) ** b * math.exp(
                    c / temperature
                ) == pytest.approx(
                    _molecular_rate(row, temperature), rel=1e-15, abs=0
                )
    assert not pins
    assert counts == {
        ("mcm", "R4"): 50,
        ("mcm", "R6a"): 67,
        ("mcm", "R6d"): 2,
        ("mcm-full", "R4"): 947,
        ("mcm-full", "R6a"): 1192,
        ("mcm-full", "R6d"): 20,
    }


def _inputs(row):
    elements = row["metadata"]["elements"] | {"O2": {"O": 2}}
    return dict(
        format="particula.closed-gas-inputs/1",
        provenance="Synthetic, equal reactants",
        temperature_K=285,
        pressure_Pa=95000,
        duration_s=1,
        units="mol/m^3",
        columns=[
            dict(
                name=name,
                initial=1e-8 if name in row["reactants"] else 0,
                molar_mass_kg_per_mol=sum(
                    _WEIGHTS[a] * n for a, n in atoms.items()
                )
                / 1000,
                saturation_ratio=0,
            )
            for name, atoms in elements.items()
        ],
    )


def _extent(catalog, rid, path, molecular_rate, volume, prescribed):
    catalog.export([rid], path, target="lock", reservoir="O2")
    saved = json.loads(path.read_text())
    (row,) = saved["reactions"]
    report = budget_report(
        lock_path=path,
        inputs=_inputs(row),
        volume_m3=volume,
        solver=ChemistrySolver(rtol=1e-10, atol=1e-22),
        prescribed=["O2"] if prescribed else [],
    )
    k = molecular_rate * 6.02214076e17
    extent = 1e-8 * (k * 1e-8) / (1 + k * 1e-8)
    channel = report["channels"][rid]
    assert channel["orders"] == {"gas:" + n: 1 for n in row["reactants"]}
    assert channel["extent_mol_m3"] == pytest.approx(extent, rel=2e-8, abs=0)
    for name, item in report["species"].items():
        sign = -1 if name in row["reactants"] else 1
        assert item["chemistry"]["mol"] == pytest.approx(
            sign * extent * volume, rel=2e-8, abs=0
        )
    oxygen = report["species"]["O2"]
    assert oxygen["replacement"]["mol"] == pytest.approx(
        -extent * volume if prescribed else 0, rel=2e-8, abs=0
    )
    for table in (report["mass_kg"], *report["atoms_mol"].values()):
        for basis in ("per_box", "per_m3"):
            assert (
                abs(table[basis]["residual"]) < 1e-12 * table[basis]["initial"]
            )
    return row


@pytest.mark.slow
def test_all_peroxy_boxes(release, tmp_path):
    """Replay every ID with alternating volume and oxygen ownership."""
    catalog, _ = release
    for i, rid in enumerate(sorted(reservoir._peroxy_pins())):
        (row,) = catalog.selection([rid])["reactions"]
        _extent(
            catalog,
            rid,
            tmp_path / "box.lock",
            _molecular_rate(row, 285),
            3 if i % 2 else 0.25,
            i % 4 < 2,
        )


@pytest.mark.parametrize(
    "key,label,products,a,c",
    [
        ("mcm", 122, {"CH3COCH2O", "OH"}, 1.36e-13 * 0.15, 1250),
        ("mcm", 198, {"HYPERACET"}, 1.36e-13 * 0.85, 1250),
        ("mcm", 722, {"C89CO2", "NO2"}, 2.3e-12 * 1.74, 0),
        ("mcm", 725, {"C89CO3H"}, 5.2e-13 * 0.41, 980),
        ("mcm", 854, {"C89CO2", "OH"}, 5.2e-13 * 0.44, 980),
        ("mcm-full", 52, {"CH3O", "NO2"}, 1.2e-12, 0),
        ("mcm-full", 999, {"C66OOH"}, 2.91e-13 * 0.770, 1300),
        ("mcm-full", 4049, {"CISOPCO", "NO2"}, 2.3e-12, 0),
        ("mcm-full", 6540, {"CH2CLOOH"}, 3.2e-13 * 0.3, 820),
        ("mcm-full", 7563, {"NPHEN1O", "NO2"}, 2.3e-12, 0),
        ("mcm-full", 8050, {"CHOMOHCO3H"}, 5.2e-13 * 0.56, 980),
        ("mcm-full", 13847, {"COHM2CO3H"}, 5.2e-13 * 0.41, 980),
        ("mcm-full", 14956, {"CH3SO2", "NO2"}, 2.3e-12 * 1.74, 0),
    ],
)
def test_branch(release, tmp_path, key, label, products, a, c):
    """Use hand-transcribed branch coefficients and product identities."""
    catalog, snapshots = release
    rid = snapshots[key]["id"] + f"/{label}"
    path = tmp_path / "branch.lock"
    row = _extent(catalog, rid, path, a * math.exp(c / 285), 0.25, True)
    assert row["products"].keys() == products
    assert catalog.selection([rid])["reactions"] == [row]
    default = catalog.requirements([rid])["channels"][rid]
    assert set(default["blockers"]) == {"atom_residual", "native_conversion"}
    offline = ChemistryCatalog(tmp_path / "empty")
    selected = offline.requirements(lock_path=path)["channels"][rid]
    assert selected["raw_rate_model"] == default["raw_rate_model"]
    assert selected["native_reaction"]["rate"]["units"] == "m^3/mol/s"
    assert selected["source_atom_delta"] == {"O": -2}
    assert not selected["blockers"]


def test_unreviewed_branches(release):
    """Exclude rearranged, odd, fragmented, nonperoxy and competing channels."""
    catalog, snapshots = release
    for key, labels in [
        ("mcm", [18, 52, 111, 113, 726]),
        (
            "mcm-full",
            [
                18,
                27,
                53,
                1000,
                7750,
                7761,
                9220,
                9376,
                9883,
                10237,
                10271,
                10585,
                10631,
                11208,
                11702,
                13174,
                13189,
                13222,
                13832,
                14916,
                14980,
            ],
        ),
    ]:
        for label in labels:
            rid = snapshots[key]["id"] + f"/{label}"
            assert "reservoir_option" not in catalog.show(rid)
            with pytest.raises(ValueError, match="no reviewed reservoir"):
                catalog.selection([rid], reservoir="O2")


def test_peroxy_selection(release, tmp_path):
    """Reject overlapping inventories, policy combinations and alias edits."""
    catalog, snapshots = release
    rid = snapshots["mcm"]["id"] + "/122"
    pair = [rid, snapshots["mcm-full"]["id"] + "/3780"]
    assert any(
        c["kind"] == "overlap" for c in catalog.requirements(pair)["conflicts"]
    )
    with pytest.raises(ValueError, match="isolated"):
        catalog.selection(pair, reservoir="O2")
    with pytest.raises(ValueError, match="close-oxygen"):
        catalog.selection([rid], reservoir="O2", close_oxygen=True)
    path = tmp_path / "peroxy.lock"
    catalog.export([rid], path, target="lock", reservoir="O2")
    original = path.read_text()
    inputs = _inputs(json.loads(original)["reactions"][0])
    box = bind_closed_box(lock_path=path, inputs=inputs)
    with pytest.raises(IncompatibleBoxInputError, match="duplicate"):
        GasChemistry(box.bound, prescribed=["O2", "O2"])
    with pytest.raises(MissingBoxInputError, match="gas:O2"):
        bind_closed_box(
            lock_path=path, inputs=inputs | {"columns": inputs["columns"][:-1]}
        )
    for field in (
        "files",
        "RO2",
        "expression",
        "rate_definitions",
        "kinetics",
        "rate_model",
        "evidence",
        "products",
        "stoichiometry",
    ):
        lock = json.loads(original)
        row = lock["reactions"][0]
        if field in ("files", "RO2"):
            lock["snapshots"][row["snapshot"]][field].pop()
        elif field == "products":
            row[field]["HO"] = row[field].pop("OH")
        elif field == "rate_definitions":
            row["metadata"][field] = {"KAPHO2": "1E-9"}
        elif field in lock["reservoir"]:
            lock["reservoir"][field] = 2
        else:
            del row[field]
        del lock["sha256"]
        lock["sha256"] = store._fingerprint(lock)
        path.write_text(json.dumps(lock))
        with pytest.raises(IncompatibleBoxInputError, match="reservoir"):
            bind_closed_box(lock_path=path, inputs=inputs)


def test_shared_structures(release):
    """Keep same-structure names separate even within a single snapshot."""
    catalog, snapshots = release
    ids = [snapshots["mcm-full"]["id"] + f"/{n}" for n in (8050, 13847)]
    first, second = [
        catalog.selection([rid], reservoir="O2")["reactions"][0] for rid in ids
    ]
    assert first["reactants"] == {"CHOMOHCO3": 1, "HO2": 1}
    assert second["reactants"] == {"COHM2CO3": 1, "HO2": 1}
    with pytest.raises(ValueError, match="isolated"):
        catalog.selection(ids, reservoir="O2")


def test_peroxy_resource(monkeypatch, tmp_path):
    """A damaged or substituted registry must not authorize an ID."""
    (tmp_path / "mcm_peroxy.tsv").write_text("mcm\t18\tR4-alkyl\tbogus\n")
    monkeypatch.setattr(reservoir, "files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="inventory"):
        reservoir._peroxy_pins.__wrapped__()
