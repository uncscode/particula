"""Isolated reviewed gas reservoirs in the offline catalog and CPU ledger."""

import json
import math
from dataclasses import replace

import pytest
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.catalog import (
    ChemistryCatalog,
    reservoir,
    store,
)
from particula.dynamics.chemistry.catalog.cli import main
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    MissingBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.catalog.native import _stoichiometry
from particula.dynamics.chemistry.catalog.readers import _rate_model
from particula.dynamics.chemistry.catalog.reservoir import GasTerm
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.dynamics.chemistry.tests.budget_cases import budget_report
from scripts import audit_chemistry_catalog as audit


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """Exercise the original JSONL, installer, SQLite and source metadata."""
    work = tmp_path_factory.mktemp("release")
    catalog = ChemistryCatalog(work / "db")
    sources = audit._install(catalog, work)
    return (
        catalog,
        sources["mcm-full"]["id"] + "/14",
        sources["waccm"]["id"] + "/OH_O3",
    )


@pytest.fixture
def lock(release, tmp_path):
    """Save the reviewed opt-in beside each isolated case."""
    catalog, rid, _ = release
    path = tmp_path / "study.lock"
    catalog.export([rid], path, target="lock", reservoir="O2")
    return path


@pytest.fixture
def inputs():
    """Supply all four synthetic initial concentrations explicitly."""
    return dict(
        format="particula.closed-gas-inputs/1",
        provenance="Equal synthetic reactants",
        temperature_K=298,
        pressure_Pa=95000,
        duration_s=10,
        units="mol/m^3",
        columns=[
            dict(
                name=name,
                initial=dose,
                molar_mass_kg_per_mol=mass,
                saturation_ratio=0,
            )
            for name, dose, mass in (
                ("O3", 1e-6, 0.047997),
                ("HO2", 0, 0.033006),
                ("OH", 1e-6, 0.017007),
                ("O2", 2e-6, 0.031998),
            )
        ],
    )


@pytest.fixture
def history():
    """Specify only elapsed seconds for a changing O2 target."""
    return dict(
        format="particula.gas-targets/1",
        units="mol/m^3",
        times_s=[0, 3, 10],
        targets={
            "O2": dict(
                source="model",
                provenance="Synthetic ramp",
                values=[2e-6, 1e-6, 3e-6],
                qc=[0, 0, 0],
                interpolation="linear",
                max_gap_s=7,
            )
        },
    )


def test_discovery_and_cli(
    release, lock, inputs, monkeypatch, capsys, tmp_path
):
    """Keep the listed deficit visible while exposing a separate opt-in."""
    catalog, rid, reference = release
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(catalog.path))
    original = catalog.selection([rid])
    assert (
        original["sha256"]
        == "c0b0f25fb2b97b001df8d91da994858edc64ec96340bb062a30ba23201c38bf6"
    )
    raw = catalog.requirements([rid])["channels"][rid]
    option = catalog.show(rid)["reservoir_option"]
    assert option == raw["reservoir_option"]
    assert "--reservoir O2" in option["selection"]
    assert "initial concentration" in option["inputs"]
    assert raw["blockers"].keys() == {"atom_residual", "native_conversion"}
    main(["chem", "requirements", rid, "--reservoir", "O2", "--json"])
    report = json.loads(capsys.readouterr().out)
    cli = tmp_path / "cli.lock"
    main(
        [
            "chem",
            "export",
            rid,
            "--reservoir",
            "O2",
            "--target",
            "lock",
            "--output",
            str(cli),
        ]
    )
    assert cli.read_bytes() == lock.read_bytes()
    saved = json.loads(lock.read_text())
    assert saved["reactions"] == original["reactions"]
    assert saved["sha256"] != original["sha256"]
    assert saved["reservoir"] == option["declaration"]
    assert "HOx13.pdf" in saved["reservoir"]["evidence"][0]
    assert "OH_O3" in saved["reservoir"]["evidence"][1]
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "absent"))
    offline = ChemistryCatalog(read_only=True)
    assert report == offline.requirements(lock_path=lock)
    row = report["channels"][rid]
    explicit = catalog.show(reference)["native_reaction"]
    assert row["native_reaction"]["rate"] == explicit["rate"]
    assert row["raw_rate_model"]["concentration_unit"] == "molecule/cm^3"
    assert row["native_reaction"]["rate"]["units"] == "m^3/mol/s"
    assert row["oxygen"] == "reviewed reservoir"
    assert "reviewed_reservoir" in report["guidance"]
    assert row["products"] == {"HO2": 1}
    assert row["source_atom_delta"] == {"O": -2}
    assert not row["blockers"] and not report["network_issue"]
    assert row["native_reaction"]["products"] == {"gas:HO2": 1, "gas:O2": 1}
    assert {
        i["quantity"]
        for i in report["inputs"]
        if i["species"] == "O2"
        and i["provider"] == "user"
        and i["status"] == "required"
    } == {"initial concentration", "molar mass"}
    assert not any(
        i["quantity"] == "material exchange" for i in report["inputs"]
    )
    box = bind_closed_box(lock_path=lock, inputs=inputs)
    native = tmp_path / "native.json"
    offline.export([], native, lock_path=lock)
    assert ReactionMechanism.load(native) == box.bound.mechanism
    record = box.to_dict()
    assert record["reservoir"] == saved["reservoir"]
    assert bind_closed_box(lock_path=lock, inputs=record).bound == box.bound
    record["reservoir"]["stoichiometry"] = -1
    with pytest.raises(IncompatibleBoxInputError, match="saved box differs"):
        bind_closed_box(lock_path=lock, inputs=record)


@pytest.mark.parametrize("mode", ["evolving", "constant", "series"])
@pytest.mark.parametrize("volume", [0.25, 3.0])
def test_oxygen_extent(release, lock, inputs, history, tmp_path, mode, volume):
    """Equal doses give c(t) = c0/(1 + k c0 t) for both reactants."""
    catalog, rid, reference = release
    other = tmp_path / "explicit.lock"
    catalog.export([reference], other, target="lock")
    options = dict(
        inputs=inputs,
        volume_m3=volume,
        solver=ChemistrySolver(rtol=1e-10, atol=1e-20),
    )
    if mode == "constant":
        options["prescribed"] = ["O2"]
    if mode == "series":
        options["forcing"] = history
    run = budget_report(lock_path=lock, **options)
    waccm = budget_report(lock_path=other, **options)
    assert run["species"] == waccm["species"]
    assert run["box"]["reservoir"]["species"] == "O2"
    channel = run["channels"][rid]
    assert channel["orders"] == {"gas:OH": 1, "gas:O3": 1}
    assert channel["net"] == {
        "gas:OH": -1,
        "gas:O3": -1,
        "gas:HO2": 1,
        "gas:O2": 1,
    }
    k = 1.70e-12 * math.exp(-940 / 298) * 6.02214076e17
    extent = 1e-6 - 1e-6 / (1 + k * 1e-6 * 10)
    assert channel["extent_mol_m3"] == pytest.approx(extent, rel=2e-9, abs=0)
    assert channel["extent_mol"] == pytest.approx(
        extent * volume, rel=2e-9, abs=0
    )
    replacement = 0 if mode == "evolving" else -extent
    shift = 1e-6 if mode == "series" else 0
    for name, initial, sign in [
        ("O3", 1e-6, -1),
        ("OH", 1e-6, -1),
        ("HO2", 0, 1),
        ("O2", 2e-6, 1),
    ]:
        gas = run["species"][name]
        end = (
            initial
            + sign * extent
            + (replacement + shift if name == "O2" else 0)
        )
        assert gas["final"]["mol_m3"] == pytest.approx(end, rel=2e-9, abs=0)
        assert gas["chemistry"]["mol"] == pytest.approx(
            sign * extent * volume, rel=2e-9, abs=0
        )
    oxygen = run["species"]["O2"]
    assert oxygen["prescribed"] == (mode != "evolving")
    for field, amount in [
        ("replacement", replacement),
        ("target_change", shift),
    ]:
        assert oxygen[field]["mol"] == pytest.approx(
            amount * volume, rel=2e-9, abs=0
        )
        assert oxygen[field]["kg"] == pytest.approx(
            amount * volume * 0.031998, rel=2e-9, abs=0
        )
    for table, weight in [
        (run["atoms_mol"]["O"], 2),
        (run["atoms_mol"]["H"], 0),
        (run["mass_kg"], 0.031998),
    ]:
        for basis, scale in (("per_m3", 1), ("per_box", volume)):
            totals = table[basis]
            assert totals["external"] == pytest.approx(
                weight * scale * (shift + replacement), rel=2e-9, abs=0
            )
            assert abs(totals["residual"]) < 1e-13 * totals["initial"]


def test_selection_limits(release, inputs, tmp_path):
    """A matching equation, legacy closure or duplicate owner is insufficient."""
    catalog, rid, other = release
    for selection in (
        [rid, other],
        [other],
        [rid.removesuffix("14") + "7"],
        [rid.removesuffix("14") + "1000"],
    ):
        with pytest.raises(ValueError, match="reservoir"):
            catalog.selection(selection, reservoir="O2")
    for option in (True, "O", "H2O", "o2", ""):
        with pytest.raises(ValueError, match="reservoir"):
            catalog.selection([rid], reservoir=option)
    with pytest.raises(ValueError, match="close-oxygen"):
        catalog.selection([rid], reservoir="O2", close_oxygen=True)
    for close in (True, False):
        default = tmp_path / "ordinary.lock"
        catalog.export([rid], default, target="lock", close_oxygen=close)
        with pytest.raises(
            IncompatibleBoxInputError, match="external material budget"
        ):
            bind_closed_box(lock_path=default, inputs=inputs)
        with pytest.raises(ValueError, match="creating the lock"):
            catalog.requirements(lock_path=default, reservoir="O2")
    fake = ChemistryCatalog(tmp_path / "local")
    source = tmp_path / "local.eqn"
    source.write_text(
        "#EQUATIONS\n<14> O3 + OH = HO2 : 1.70E-12*EXP(-940./TEMP);\n"
    )
    sid = fake.import_file("mcm", source, release="3.3.1", mechanism="complete")
    with pytest.raises(ValueError, match="no reviewed reservoir"):
        fake.selection([sid + "/14"], reservoir="O2")


def test_required_inventory_and_ownership(lock, inputs, history):
    """Require one explicit valid inventory and a single owner per gas."""
    bound = bind_closed_box(lock_path=lock, inputs=inputs).bound
    with pytest.raises(IncompatibleBoxInputError, match="duplicate reservoir"):
        GasChemistry(bound, prescribed=["O2"], forcing=history)
    history["targets"]["O2"]["values"][0] = 0
    with pytest.raises(IncompatibleBoxInputError, match="initial"):
        GasChemistry(bound, forcing=history)
    oxygen = inputs["columns"].pop()
    with pytest.raises(MissingBoxInputError, match="gas:O2"):
        bind_closed_box(lock_path=lock, inputs=inputs)
    inputs["columns"].append(oxygen)
    for update in ({"initial": -1}, {"molar_mass_kg_per_mol": 0.016}):
        inputs["columns"][-1] = oxygen | update
        with pytest.raises(IncompatibleBoxInputError, match="O2"):
            bind_closed_box(lock_path=lock, inputs=inputs)
    del oxygen["initial"]
    inputs["columns"][-1] = oxygen
    with pytest.raises(MissingBoxInputError, match="initial"):
        bind_closed_box(lock_path=lock, inputs=inputs)


@pytest.mark.parametrize(
    "field",
    [
        "revision",
        "line",
        "source_id",
        "kinetics",
        "rate_model",
        "manifest",
        "stoichiometry",
        "kinetic_order",
        "evidence",
        "elements",
        "reservoir",
        "network",
    ],
)
def test_rechecksummed_lock(lock, inputs, field):
    """Changing source evidence or material policy cannot mint a new review."""
    data = json.loads(lock.read_text())
    row = data["reactions"][0]
    if field == "manifest":
        data["snapshots"][row["snapshot"]]["files"][1]["sha256"] = "0" * 64
    elif field == "network":
        data["reactions"].append(row)
    elif field == "reservoir":
        del data[field]
    elif field == "kinetics":
        row[field][0] *= 2
    elif field == "rate_model":
        row[field]["concentration_unit"] = "mol/m^3"
    elif field in row:
        row[field] = 0 if field == "line" else "stale"
    else:
        data["reservoir"][field] = {
            "stoichiometry": True,
            "kinetic_order": 1,
            "elements": {"O": 1},
            "evidence": [],
        }[field]
    del data["sha256"]
    data["sha256"] = store._fingerprint(data)
    lock.write_text(json.dumps(data))
    with pytest.raises(IncompatibleBoxInputError, match="reservoir"):
        bind_closed_box(lock_path=lock, inputs=inputs)


def test_synthetic_term():
    """A synthetic gas can carry two signed units without changing order."""
    record = dict(
        id="test",
        equation="A = B",
        reactants={"A": 1},
        products={"B": 1},
        metadata={"elements": {"A": {"C": 1, "H": 4}, "B": {"C": 1}}},
    )
    term = GasTerm("X", (("H", 2),), 2, 0, ("synthetic",))
    reaction, species, order = _stoichiometry(record, False, term)
    assert order == 1 and reaction["products"] == {"gas:B": 1, "gas:X": 2}
    assert species["gas:X"] == {"elements": {"H": 2}}
    reverse = dict(
        record, reactants={"B": 1}, products={"A": 1}, equation="B = A"
    )
    reaction, _, order = _stoichiometry(
        reverse, False, replace(term, stoichiometry=-2)
    )
    assert order == 1 and reaction["orders"] == {"gas:X": 0}
    assert reaction["reactants"]["gas:X"] == 2
    for invalid in (
        replace(term, stoichiometry=1),
        replace(term, kinetic_order=1),
        replace(term, species="A"),
    ):
        with pytest.raises(ValueError):
            _stoichiometry(record, False, invalid)


def test_material_review_cannot_supply_host_adjustment(
    release, monkeypatch, tmp_path
):
    """E3SM uci5 still needs water enhancement after accounting for O2."""
    catalog, _, _ = release
    rid = next(
        r["id"] for r in catalog.search(source="e3sm") if r["label"] == "uci5"
    )
    original = catalog.selection([rid])
    (row,) = original["reactions"]
    manifest = original["snapshots"][row["snapshot"]]
    term = GasTerm("O2", (("O", 2),), 1, 0, ("test only",))
    monkeypatch.setitem(
        reservoir._REVIEWED,
        rid,
        (store._fingerprint(row), store._fingerprint(manifest), term),
    )
    report = catalog.requirements([rid])
    assert "host_adjustment" in report["channels"][rid]["blockers"]
    assert "reservoir_option" not in catalog.show(rid)
    with pytest.raises(ValueError, match="no reviewed reservoir"):
        catalog.export([rid], tmp_path / "uci5.json", reservoir="O2")


def _synthetic_source(denial):
    """Build a record with one omitted gas and an optional rate restriction."""
    snapshot = "synthetic"
    rid = snapshot + "/1"
    manifest = dict(
        source="mcm", mechanism="synthetic", files=[{"sha256": "test"}]
    )
    row = dict(
        id=rid,
        source="mcm",
        source_id="test/1",
        snapshot=snapshot,
        label="1",
        revision="synthetic",
        line=1,
        equation="A = B",
        reactants={"A": 1},
        products={"B": 1},
        metadata={"elements": {"A": {"C": 1, "H": 4}, "B": {"C": 1}}},
        expression="0.1",
        kinetics=[0.1, 0, 0, 300],
        reason="",
        native_issue="source equation requires an external material budget",
        mechanism=None,
        requires_closed_oxygen=False,
    )
    if denial == "photolysis":
        row["metadata"]["rate_definitions"] = {"JX": "J(1)"}
        row["expression"] = "JX"
    elif denial in ("RH", "M", "C_O2", "H2O"):
        row["metadata"]["fixed_species"] = ["O2"]
        row["expression"] = f"0.1*{denial}"
    elif denial == "rate_units":
        row["metadata"]["source_rate_units"] = dict(
            concentration_unit=None, time_unit=None, evidence="none"
        )
    elif denial == "ppm":
        row["metadata"]["source_rate_units"] = dict(
            concentration_unit="ppm", time_unit="min", evidence="synthetic"
        )
    elif denial == "inactive":
        row["kinetics"][0] = 0
    elif denial == "overflow":
        row["kinetics"][1] = 1e308
    elif denial in ("reason", "native_issue"):
        row[denial] = "requires a source rate implementation"
    row["rate_model"] = _rate_model(
        row["kinetics"], row["reactants"], row["metadata"]
    )
    if denial == "inconsistent_model":
        row["rate_model"]["order"] = 2
    return row, manifest


@pytest.mark.parametrize(
    "denial",
    [
        None,
        "reason",
        "native_issue",
        "photolysis",
        "RH",
        "M",
        "C_O2",
        "H2O",
        "rate_units",
        "ppm",
        "inconsistent_model",
        "inactive",
        "overflow",
    ],
)
def test_synthetic_binding(monkeypatch, tmp_path, inputs, denial):
    """Exercise the entire opt-in route with a test-only nonoxygen term."""
    row, manifest = _synthetic_source(denial)
    rid, snapshot = row["id"], row["snapshot"]
    term = GasTerm("X", (("H", 2),), 2, 0, ("synthetic",))
    catalog = ChemistryCatalog(tmp_path / "synthetic.db")
    with catalog._db() as db:
        db.execute(
            "INSERT INTO snapshots VALUES (?,?)",
            (snapshot, json.dumps(manifest)),
        )
        db.execute(
            "INSERT INTO reactions VALUES (?,?,?,?)",
            (rid, snapshot, "mcm", json.dumps(row)),
        )
    path = tmp_path / "synthetic.lock"
    inputs["columns"] = [
        dict(
            name=name,
            molar_mass_kg_per_mol=mass,
            initial=initial,
            saturation_ratio=0,
        )
        for name, mass, initial in [
            ("A", 0.016043, 1e-6),
            ("B", 0.012011, 0),
            ("X", 0.002016, 0),
        ]
    ]
    with monkeypatch.context() as scoped:
        scoped.setitem(
            reservoir._REVIEWED,
            rid,
            (store._fingerprint(row), store._fingerprint(manifest), term),
        )
        if denial == "photolysis":
            report = catalog.requirements([rid])
            channel = report["channels"][rid]
            assert "photolysis" in channel["blockers"]
            assert channel["dependencies"]["photolysis"] == "source diagnostic"
            assert any(
                item["quantity"] == "photolysis frequency"
                and item["status"] == "required"
                for item in report["inputs"]
            )
        if denial:
            # Even a pinned material review cannot authorize a rate law.
            assert "reservoir_option" not in catalog.show(rid)
            for target in ("lock", "native"):
                with pytest.raises(ValueError, match="no reviewed reservoir"):
                    catalog.export([rid], path, target=target, reservoir="X")
                assert not path.exists()
            return
        assert (
            catalog.show(rid)["reservoir_option"]["declaration"]
            == term.declaration()
        )
        catalog.export([rid], path, target="lock", reservoir="X")
        result = budget_report(
            lock_path=path,
            inputs=inputs,
            volume_m3=3,
            prescribed=["X"],
            solver=ChemistrySolver(rtol=1e-10, atol=1e-20),
        )
        expected = 2 * 3 * 1e-6 * math.expm1(-1)
        assert result["species"]["X"]["replacement"]["mol"] == pytest.approx(
            expected, rel=2e-9, abs=0
        )
    with pytest.raises(
        IncompatibleBoxInputError, match="no reviewed reservoir"
    ):
        bind_closed_box(lock_path=path, inputs=inputs)
