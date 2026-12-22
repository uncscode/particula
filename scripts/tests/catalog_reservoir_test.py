"""Isolated reviewed gas reservoirs in the offline catalog and CPU ledger."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.binding import BoundMechanism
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
from particula.dynamics.chemistry.tests.budget_cases import (
    budget_report,
    continuation,
)
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from scripts import audit_chemistry_catalog as audit


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    """Exercise the original JSONL, installer, SQLite and source metadata."""
    work = tmp_path_factory.mktemp("release")
    catalog = ChemistryCatalog(work / "db")
    return catalog, audit._install(catalog, work)


@pytest.fixture(scope="module")
def release(installed):
    """Resolve the original production example and its explicit reference."""
    catalog, sources = installed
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


@pytest.fixture(
    params=[
        ("mcm-full", "14", 1),
        ("mcm", "14", 1),
        ("camx", "12", 1),
        ("camx", "13", 2),
        ("pmcamx", "12", 1),
        ("pmcamx", "13", 2),
        ("cmaq", "R034", 1),
        ("cmaq", "R035", 2),
    ]
)
def ozone(request, installed, inputs, tmp_path):
    """Select a single pinned record and supply equal radical and O3 doses."""
    source, label, yield_o2 = request.param
    catalog, sources = installed
    rid = sources[source]["id"] + "/" + label
    path = tmp_path / "ozone.lock"
    catalog.export([rid], path, target="lock", reservoir="O2")
    if yield_o2 == 2:
        inputs["columns"][1]["initial"] = 1e-6
        inputs["columns"][2]["initial"] = 0
    return source, rid, path, yield_o2


@pytest.mark.parametrize("mode", ["evolving", "constant", "series"])
@pytest.mark.parametrize("volume", [0.25, 3.0])
def test_oxygen_extent(
    installed, ozone, inputs, history, tmp_path, mode, volume
):
    """Equal doses give c(t) = c0/(1 + k c0 t) for both reactants."""
    catalog, sources = installed
    source, rid, path, yield_o2 = ozone
    # Use the original molecular equations, including the signed CAMx
    # temperature term. WACCM has a different HO2 law from CB6r5.
    temperature = 298 if source == "mcm-full" else 275
    inputs["temperature_K"] = temperature
    if yield_o2 == 1:
        radical, product = "OH", "HO2"
        rate = 1.70e-12 * math.exp(-940 / temperature)
    else:
        radical, product = "HO2", "OH"
        if source == "camx":
            rate = (
                2.03e-16
                * (temperature / 300) ** 4.57
                * math.exp(693 / temperature)
            )
        else:
            rate = 1e-14 * math.exp(-490 / temperature)
    options = dict(
        inputs=inputs,
        volume_m3=volume,
        solver=ChemistrySolver(rtol=1e-10, atol=1e-20),
    )
    if mode == "constant":
        options["prescribed"] = ["O2"]
    if mode == "series":
        options["forcing"] = history
    run = budget_report(lock_path=path, **options)
    if not (source == "camx" and yield_o2 == 2):
        other = tmp_path / "explicit.lock"
        reference = sources["waccm"]["id"] + "/" + radical + "_O3"
        catalog.export([reference], other, target="lock")
        waccm = budget_report(lock_path=other, **options)
        assert run["species"] == waccm["species"]
    assert run["box"]["reservoir"]["species"] == "O2"
    channel = run["channels"][rid]
    assert channel["orders"] == {"gas:" + radical: 1, "gas:O3": 1}
    assert channel["net"] == {
        "gas:" + radical: -1,
        "gas:O3": -1,
        "gas:" + product: 1,
        "gas:O2": yield_o2,
    }
    k = rate * 6.02214076e17
    extent = 1e-6 - 1e-6 / (1 + k * 1e-6 * 10)
    assert channel["extent_mol_m3"] == pytest.approx(extent, rel=2e-9, abs=0)
    assert channel["extent_mol"] == pytest.approx(
        extent * volume, rel=2e-9, abs=0
    )
    replacement = 0 if mode == "evolving" else -yield_o2 * extent
    shift = 1e-6 if mode == "series" else 0
    for name, initial, sign in [
        ("O3", 1e-6, -1),
        (radical, 1e-6, -1),
        (product, 0, 1),
        ("O2", 2e-6, yield_o2),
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
        mass = next(
            c["molar_mass_kg_per_mol"]
            for c in inputs["columns"]
            if c["name"] == name
        )
        assert gas["chemistry"]["kg"] == pytest.approx(
            sign * extent * volume * mass, rel=2e-9, abs=0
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


def test_ozone_lock(installed, ozone, inputs, history, tmp_path):
    """Retain the alias, provenance, source kinetics and isolated ownership."""
    catalog, snapshots = installed
    source, rid, path, yield_o2 = ozone
    lock = json.loads(path.read_text())
    assert lock["reactions"] == catalog.selection([rid])["reactions"]
    declaration = catalog.show(rid)["reservoir_option"]["declaration"]
    assert lock["reservoir"] == declaration
    assert declaration["stoichiometry"] == yield_o2
    assert declaration["kinetic_order"] == 0
    assert ("HOx13.pdf" if yield_o2 == 1 else "HOx15.pdf") in declaration[
        "evidence"
    ][0]
    default = catalog.requirements([rid])["channels"][rid]
    assert set(default["blockers"]) == {"atom_residual", "native_conversion"}
    assert default["source_atom_delta"] == {"O": -2 * yield_o2}
    hydroxyl = "HO" if source == "cmaq" else "OH"
    lhs, rhs = (hydroxyl, "HO2") if yield_o2 == 1 else ("HO2", hydroxyl)
    assert default["reactants"] == {"O3": 1, lhs: 1}
    assert default["products"] == {rhs: 1}
    offline = ChemistryCatalog(tmp_path / "empty")
    selected = offline.requirements(lock_path=path)["channels"][rid]
    assert not selected["blockers"]
    assert selected["raw_rate_model"] == default["raw_rate_model"]
    assert selected["raw_rate_model"]["concentration_unit"] == "molecule/cm^3"
    assert selected["raw_rate_model"]["time_unit"] == "s"
    assert selected["native_reaction"]["rate"]["units"] == "m^3/mol/s"
    box = bind_closed_box(lock_path=path, inputs=inputs)
    assert (
        bind_closed_box(lock_path=path, inputs=box.to_dict()).bound == box.bound
    )
    with pytest.raises(IncompatibleBoxInputError, match="duplicate reservoir"):
        GasChemistry(box.bound, prescribed=["O2"], forcing=history)
    with pytest.raises(ValueError, match="close-oxygen"):
        catalog.selection([rid], reservoir="O2", close_oxygen=True)
    reference = "/OH_O3" if yield_o2 == 1 else "/HO2_O3"
    with pytest.raises(ValueError, match="isolated"):
        catalog.selection(
            [rid, snapshots["waccm"]["id"] + reference], reservoir="O2"
        )
    for target, change in [
        (lock["reactions"][0], {"line": 0}),
        (lock["snapshots"][snapshots[source]["id"]], {"release": "stale"}),
        (lock["reservoir"], {"stoichiometry": 3 - yield_o2}),
    ]:
        original = target.copy()
        target.update(change)
        del lock["sha256"]
        lock["sha256"] = store._fingerprint(lock)
        path.write_text(json.dumps(lock))
        with pytest.raises(IncompatibleBoxInputError, match="reservoir"):
            bind_closed_box(lock_path=path, inputs=inputs)
        target.update(original)


def test_ozone_alternatives(installed):
    """Even with different laws and HO aliases, both rows describe one loss."""
    catalog, snapshots = installed
    pair = [snapshots["camx"]["id"] + "/13", snapshots["cmaq"]["id"] + "/R035"]
    report = catalog.requirements(pair)
    assert any(
        conflict["kind"] == "overlap" and set(conflict["channels"]) == set(pair)
        for conflict in report["conflicts"]
    )
    with pytest.raises(ValueError, match="isolated"):
        catalog.selection(pair, reservoir="O2")


def test_other_ozone_rows(installed):
    """Reject extra O2 on explicit, fixed, annotated or uncompiled rows."""
    catalog, snapshots = installed
    for key, labels, blocker in [
        ("waccm", ("OH_O3", "HO2_O3"), None),
        ("e3sm", ("lo3_oh", "lo3_ho2"), "reservoir"),
        ("wrf-chem", ("T009", "T010"), "annotation"),
        ("mcm", ("18",), "rate_law"),
        ("mcm-full", ("18",), "rate_law"),
    ]:
        for label in labels:
            rid = snapshots[key]["id"] + "/" + label
            row = catalog.requirements([rid])["channels"][rid]
            assert "reservoir_option" not in row
            if blocker:
                assert blocker in row["blockers"]
            else:
                assert not row["blockers"]
            with pytest.raises(ValueError, match="no reviewed reservoir"):
                catalog.selection([rid], reservoir="O2")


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


@pytest.fixture
def methane(release, tmp_path, inputs):
    """Use reordered columns and the installed TSMLT1 snapshot."""
    catalog, _, reference = release
    rid = reference.removesuffix("OH_O3") + "CH4_OH"
    path = tmp_path / "methane.lock"
    catalog.export([rid], path, target="lock", reservoir="O2")
    inputs.update(
        accept_excess_oxygen=True,
        columns=[
            dict(
                name=name,
                initial=dose,
                molar_mass_kg_per_mol=mass,
                saturation_ratio=0,
            )
            for name, dose, mass in [
                ("H2O", 0, 0.018015),
                ("OH", 1e-6, 0.017007),
                ("O2", 1e-3, 0.031998),
                ("CH3O2", 0, 0.047033),
                ("CH4", 1e-6, 0.016043),
            ]
        ],
    )
    return rid, path, inputs


def test_methane_source(release, methane, tmp_path, monkeypatch, capsys):
    """Keep the released equation, require the lock even after CLI export."""
    catalog, mcm, _ = release
    rid, path, inputs = methane
    original = catalog.selection([rid])
    assert (
        original["sha256"]
        == "226ae1b179a7fb0f2ef8d4b825f36a1a838aa4fd1cc04afb8c24a15e06f02e7a"
    )
    lock = json.loads(path.read_text())
    assert lock["reactions"] == original["reactions"]
    (row,) = lock["reactions"]
    assert row["line"] == 900 and row["expression"] == "2.45e-12, -1775"
    option = catalog.show(rid)["reservoir_option"]
    assert "accept_excess_oxygen" in option["inputs"]
    term = lock["reservoir"]
    assert term == option["declaration"]
    assert term["stoichiometry"] == -1 and term["kinetic_order"] == 0
    assert "Excess O2" in term["applicability"]
    assert "#L900" in term["evidence"][0] and "R16" in term["evidence"][1]
    requirements = catalog.requirements(lock_path=path)
    report = requirements["channels"][rid]
    assert "bind_closed_box" in report["export_issue"]
    assert any(
        item["quantity"] == "accept_excess_oxygen"
        and item["status"] == "required"
        and item["range"] == "true"
        for item in requirements["inputs"]
    )
    assert report["source_atom_delta"] == {"O": 2} and not report["blockers"]
    assert report["native_reaction"]["rate"]["units"] == "m^3/mol/s"
    assert report["raw_rate_model"]["concentration_unit"] == "molecule/cm^3"
    output = tmp_path / "native.json"
    output.write_text("original")
    for close in (False, True):
        with pytest.raises(ValueError, match="external material budget"):
            catalog.export([rid], output, close_oxygen=close)
    with pytest.raises(ValueError, match="isolated"):
        catalog.selection([rid, mcm], reservoir="O2")
    with pytest.raises(ValueError, match="bind_closed_box"):
        catalog.export([rid], output, reservoir="O2")
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "missing"))
    with pytest.raises(SystemExit):
        main(["chem", "export", "--lock", str(path), "--output", str(output)])
    assert "bind_closed_box" in capsys.readouterr().err
    assert output.read_text() == "original"
    file = tmp_path / "inputs.json"
    file.write_text(json.dumps(inputs))
    main(["chem", "bind", "--lock", str(path), "--inputs", str(file), "--json"])
    saved = json.loads(capsys.readouterr().out)
    assert bind_closed_box(lock_path=path, inputs=saved).to_dict() == saved


@pytest.mark.parametrize("mode", ["evolving", "constant", "series"])
@pytest.mark.parametrize("volume", [0.25, 3.0])
def test_methane_extent(methane, history, volume, mode, tmp_path):
    """Check the two-reactant solution, material changes and disk replay."""
    rid, path, inputs = methane
    history["targets"]["O2"]["values"] = [1e-3, 2e-3, 0.5e-3]
    options = {}
    if mode == "series":
        options["forcing"] = history
    elif mode == "constant":
        options["prescribed"] = ["O2"]
    solver = ChemistrySolver(rtol=1e-10, atol=1e-20)
    box = bind_closed_box(lock_path=path, inputs=inputs)
    gas = GasChemistry(box.bound, solver, **options)
    state = box.aerosol(volume)
    gas.initialize_budget(state)
    owner = CPUSimulation(state, gas, time_step=10)
    owner.step(4)
    disk = tmp_path / "state.npz"
    save_cpu_checkpoint(owner.checkpoint(), disk)
    replay = bind_closed_box(lock_path=path, inputs=box.to_dict())
    fresh = GasChemistry(replay.bound, solver, **options)
    restored = CPUSimulation.resume(load_cpu_checkpoint(disk), fresh)
    for sim in (owner, restored):
        sim.step(10)
    assert continuation(owner) == continuation(restored)
    run = gas.report(owner.snapshot())
    assert run == fresh.report(restored.snapshot())
    channel = run["channels"][rid]
    assert channel["orders"] == {"gas:CH4": 1, "gas:OH": 1, "gas:O2": 0}
    k = 2.45e-12 * math.exp(-1775 / 298) * 6.02214076e17
    extent = 1e-6 - 1e-6 / (1 + k * 1e-6 * 10)
    assert channel["extent_mol"] == pytest.approx(
        extent * volume, rel=2e-9, abs=0
    )
    replacement = 0 if mode == "evolving" else extent
    shift = -0.5e-3 if mode == "series" else 0
    for column in inputs["columns"]:
        name = column["name"]
        row = run["species"][name]
        sign = -1 if name in ("O2", "CH4", "OH") else 1
        assert channel["net"]["gas:" + name] == sign
        for field, amount in [
            ("chemistry", sign * extent),
            ("replacement", replacement if name == "O2" else 0),
            ("target_change", shift if name == "O2" else 0),
        ]:
            assert row[field]["mol"] == pytest.approx(
                amount * volume, rel=2e-9, abs=0
            )
            assert row[field]["kg"] == pytest.approx(
                amount * volume * column["molar_mass_kg_per_mol"],
                rel=2e-9,
                abs=0,
            )
        change = row["final"]["mol_m3"] - column["initial"]
        if name == "O2":
            change -= replacement + shift
        assert change == pytest.approx(sign * extent, rel=2e-9, abs=0)
    for table, weight in [
        (run["mass_kg"], 0.031998),
        (run["atoms_mol"]["O"], 2),
        (run["atoms_mol"]["H"], 0),
        (run["atoms_mol"]["C"], 0),
    ]:
        for basis, factor in (("per_box", volume), ("per_m3", 1)):
            total = table[basis]
            assert total["external"] == pytest.approx(
                (replacement + shift) * weight * factor, rel=2e-9, abs=0
            )
            assert abs(total["residual"]) < 1e-13 * total["initial"]


def test_excess_does_not_drive_rate(methane):
    """Vary only O2 at two temperatures and compare to molecular kinetics."""
    _, path, inputs = methane
    for temperature in (250, 310):
        inputs["temperature_K"] = temperature
        inputs["columns"][4]["initial"] = 2e-6
        for oxygen in (1e-3, 8):
            inputs["columns"][2]["initial"] = oxygen
            box = bind_closed_box(lock_path=path, inputs=inputs)
            state = (
                box.gas.concentration[0, list(box.bound.indices)]
                / box.bound.molar_masses
            )
            (rate,) = box.bound.kinetics(temperature).extent_rates(state)
            expected = (
                2.45e-12 * math.exp(-1775 / temperature) * 6.02214076e17 * 2e-12
            )
            assert rate == pytest.approx(expected, rel=2e-14, abs=0)


def test_excess_required(methane, history):
    """Reject missing acceptance, exhausted donors and bad future knots."""
    _, path, inputs = methane
    del inputs["accept_excess_oxygen"]
    with pytest.raises(MissingBoxInputError, match="accept_excess_oxygen"):
        bind_closed_box(lock_path=path, inputs=inputs)
    for flag in (1, "true", False, None):
        with pytest.raises(IncompatibleBoxInputError, match="excess"):
            bind_closed_box(
                lock_path=path, inputs=dict(inputs, accept_excess_oxygen=flag)
            )
    inputs["accept_excess_oxygen"] = True
    oxygen = inputs["columns"][2]
    for invalid in (0, -1, 1e-30, 1e-6, math.inf, math.nan, True):
        oxygen["initial"] = invalid
        with pytest.raises(IncompatibleBoxInputError, match="O2"):
            bind_closed_box(lock_path=path, inputs=inputs)
    oxygen["initial"] = 1e-3
    box = bind_closed_box(lock_path=path, inputs=inputs)
    for invalid in (0, -1, math.inf, math.nan, True):
        history["targets"]["O2"]["values"] = [1e-3, invalid, 1e-3]
        with pytest.raises(IncompatibleBoxInputError, match="O2"):
            GasChemistry(box.bound, forcing=history)
    with pytest.raises(IncompatibleBoxInputError, match="only O2"):
        GasChemistry(box.bound, prescribed=["OH"])


def test_methane_bypasses(methane, tmp_path):
    """A detached equation or edited binding cannot bypass the CPU budget."""
    _, path, inputs = methane
    box = bind_closed_box(lock_path=path, inputs=inputs)
    bound = box.bound
    output = tmp_path / "copy.json"
    bound.mechanism.save(output)
    copy = ReactionMechanism.load(output)
    with pytest.raises(ValueError, match="bind_closed_box"):
        copy.bind(box.gas)
    with pytest.raises(ValueError, match="bind_closed_box"):
        BoundMechanism.from_gas(copy, box.gas, None)
    record = box.to_dict()
    record["inputs"]["accept_excess_oxygen"] = False
    for changed in (
        replace(bound, catalog_record=None),
        replace(bound, catalog_record=json.dumps(record)),
        replace(bound, catalog_channels=()),
        replace(bound, parameters=((1.0, 0.0, 0.0, 300.0),)),
        replace(bound, orders=((0, 1, 0, 1, 0),)),
        replace(bound, indices=tuple(reversed(bound.indices))),
    ):
        with pytest.raises(ValueError):
            GasChemistry(changed)
        with pytest.raises(ValueError):
            changed.kinetics(298)
    gas = GasChemistry(bound)
    with pytest.raises(ValueError, match="rebuild"):
        gas.bound = bound
    with pytest.raises(NotImplementedError, match="native CPU"):
        gas.integrate(np.ones(5), 298, 10)
    with pytest.raises(ValueError, match="budget fields"):
        gas.execute(box.aerosol(1), 10)


def test_methane_nonzero_start(methane, history):
    """A positive maintained target can fall below remaining finite demand."""
    _, path, inputs = methane
    box = bind_closed_box(lock_path=path, inputs=inputs)
    history["targets"]["O2"].update(
        values=[1e-3, 5e-7, 5e-7], interpolation="previous"
    )
    gas = GasChemistry(box.bound, forcing=history)
    state = box.aerosol(1)
    gas.initialize_budget(state)
    owner = CPUSimulation(state, gas, time_step=10)
    owner.step(3)
    fresh = box.aerosol(1)
    fresh.gas.concentration[:] = owner.snapshot().gas.concentration
    with pytest.raises(IncompatibleBoxInputError, match="O2"):
        GasChemistry(box.bound).initialize_budget(fresh, time=3)
    assert not fresh.fields.specs
    gas.initialize_budget(fresh, time=3)
    later = CPUSimulation(fresh, gas, time=3, time_step=10)
    for sim in (owner, later):
        sim.step(10)
    np.testing.assert_allclose(
        later.snapshot().gas.concentration,
        owner.snapshot().gas.concentration,
        rtol=1e-12,
        atol=0,
    )
    report = gas.report(later.snapshot())
    assert report["origin_s"] == 3
    oxygen = report["species"]["O2"]
    assert oxygen["target_change"]["mol"] == 0
    assert oxygen["replacement"]["mol"] > 0

    saved = later.checkpoint()
    for spec, array in saved.state[3]:
        if spec.name == "gas_chemistry.initial":
            array[0, 2] *= 2
    with pytest.raises(IncompatibleBoxInputError, match="initial O2"):
        CPUSimulation.resume(saved, gas)


def test_methane_late_constant(methane):
    """The supplied nonzero start defines the constant target on resume."""
    _, path, inputs = methane
    box = bind_closed_box(lock_path=path, inputs=inputs)
    gas = GasChemistry(box.bound, prescribed=["O2"])
    state = box.aerosol(1)
    target = 0.5 * state.gas.concentration[0, 2]
    state.gas.concentration[0, 2] = target
    gas.initialize_budget(state, time=3)
    owner = CPUSimulation(state, gas, time=3, time_step=10)
    owner.step(5)
    resumed = CPUSimulation.resume(owner.checkpoint(), gas)
    resumed.step(10)
    assert resumed.snapshot().gas.concentration[0, 2] == target


def test_methane_external_writes(methane):
    """Reject direct reactant replacement and changes to finite oxygen."""
    _, path, inputs = methane
    box = bind_closed_box(lock_path=path, inputs=inputs)
    for prescribed, column in ((["O2"], 1), ([], 2)):
        gas = GasChemistry(box.bound, prescribed=prescribed)
        state = box.aerosol(1)
        gas.initialize_budget(state)
        gas.execute(state, 2)
        row = state.gas.concentration[0]
        row[column] = math.nextafter(row[column], math.inf)
        before = row.copy()
        with pytest.raises(IncompatibleBoxInputError, match="isolated"):
            gas.execute(state, 1, time=2)
        np.testing.assert_array_equal(row, before)
        with pytest.raises(IncompatibleBoxInputError, match="isolated"):
            CPUSimulation(state, gas, time=2, time_step=1)


@pytest.mark.parametrize("field", ["other", "other_carry", "initial"])
def test_methane_checkpoint_inventory(methane, field):
    """A zero-origin checkpoint belongs to the isolated catalog box."""
    _, path, inputs = methane
    box = bind_closed_box(lock_path=path, inputs=inputs)
    gas = GasChemistry(box.bound, prescribed=["O2"])
    state = box.aerosol(1)
    gas.initialize_budget(state)
    owner = CPUSimulation(state, gas, time_step=10)
    owner.step(3)
    saved = owner.checkpoint()
    arrays = {spec.name: array for spec, array in saved.state[3]}
    if field == "initial":
        saved.state[1].concentration[0, 2] = 1e-12
        arrays["gas_chemistry.published"][0, 2] = 1e-12
        arrays["gas_chemistry.initial"][0, 2] = 1e-12
    else:
        arrays["gas_chemistry." + field][0, 1] = 1e-12
    with pytest.raises(IncompatibleBoxInputError, match="isolated"):
        CPUSimulation.resume(saved, gas)


def test_methane_target_restart(methane, history):
    """Reject a changed target even when the checkpoint publication agrees."""
    _, path, inputs = methane
    box = bind_closed_box(lock_path=path, inputs=inputs)
    history["targets"]["O2"]["values"] = [1e-3, 2e-3, 3e-3]
    gas = GasChemistry(box.bound, forcing=history)
    state = box.aerosol(1)
    gas.initialize_budget(state)
    with pytest.raises(ValueError, match="isolated"):
        CPUSimulation(
            state, gas | Dilution(DilutionStrategy(0.2)), time_step=10
        )
    owner = CPUSimulation(state, gas, time_step=10)
    owner.step(3)
    saved = owner.checkpoint()
    history["targets"]["O2"]["values"][-1] = 4e-3
    with pytest.raises(ValueError, match="budget fields"):
        CPUSimulation.resume(saved, GasChemistry(box.bound, forcing=history))
    saved.state[1].concentration[0, 2] *= 2
    for spec, array in saved.state[3]:
        if spec.name == "gas_chemistry.published":
            array[0, 2] *= 2
    with pytest.raises(IncompatibleBoxInputError, match="target"):
        CPUSimulation.resume(saved, gas)


def test_methane_atomic_supply(methane):
    """Recheck actual finite inventory before direct steps and CPU resume."""
    _, path, inputs = methane
    box = bind_closed_box(lock_path=path, inputs=inputs)
    gas = GasChemistry(box.bound)
    state = box.aerosol(1)
    state.gas.concentration[0, 2] = 0
    with pytest.raises(IncompatibleBoxInputError, match="O2"):
        gas.initialize_budget(state, time=1)
    assert not state.fields.specs
    state = box.aerosol(1)
    gas.initialize_budget(state)
    gas.execute(state, 2)
    owner = CPUSimulation(state, gas, time=2, time_step=10)
    checkpoint = owner.checkpoint()
    checkpoint.state[1].concentration[0, 2] = 1e-16
    with pytest.raises(IncompatibleBoxInputError, match="O2"):
        CPUSimulation.resume(checkpoint, gas)
    for field in ("conversion", "carry"):
        checkpoint = owner.checkpoint()
        for spec, array in checkpoint.state[3]:
            if spec.name == "gas_chemistry." + field:
                array[0, 2] = -1e-3
        with pytest.raises(IncompatibleBoxInputError, match="O2"):
            CPUSimulation.resume(checkpoint, gas)
    state.gas.concentration[0, 2] = 1e-16
    initial = state.gas.concentration.copy()
    fields = {k: v.copy() for k, v in state.fields.items()}
    with pytest.raises(IncompatibleBoxInputError, match="O2"):
        gas.execute(state, 8, sub_steps=2, time=2)
    np.testing.assert_array_equal(state.gas.concentration, initial)
    for key, values in fields.items():
        np.testing.assert_array_equal(state.fields[key], values)


@pytest.mark.parametrize(
    "key",
    [
        "applicability",
        "evidence",
        "stoichiometry",
        "kinetic_order",
        "line",
        "expression",
        "manifest",
    ],
)
def test_stale_methane_lock(methane, key):
    """Rechecksumming a changed source or policy cannot authorize execution."""
    _, path, inputs = methane
    lock = json.loads(path.read_text())
    if key == "manifest":
        next(iter(lock["snapshots"].values()))["files"][0]["sha256"] = "0" * 64
    elif key in lock["reservoir"]:
        del lock["reservoir"][key]
    else:
        lock["reactions"][0][key] = "changed"
    del lock["sha256"]
    lock["sha256"] = store._fingerprint(lock)
    path.write_text(json.dumps(lock))
    with pytest.raises(IncompatibleBoxInputError, match="reservoir"):
        bind_closed_box(lock_path=path, inputs=inputs)
