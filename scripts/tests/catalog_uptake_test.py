"""Isolated MCM oxygen consumption, including returned and repeated species."""

import json
import math
import re
from collections import Counter
from dataclasses import replace

import pytest
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.binding import BoundMechanism
from particula.dynamics.chemistry.catalog import (
    ChemistryCatalog,
    reservoir,
    store,
)
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    MissingBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.dynamics.chemistry.tests.budget_cases import continuation
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from scripts import audit_chemistry_catalog as audit
from scripts.tests._catalog_sweep import run_sweep

_CONSTANTS = {
    "KDEC": "1.00E+06",
    "KNO3AL": "1.44E-12*EXP(-1862./TEMP)",
    "KRO2NO": "2.7E-12*EXP(360./TEMP)",
}
_WEIGHTS = {
    "C": 12.011,
    "H": 1.008,
    "O": 15.999,
    "N": 14.007,
    "S": 32.06,
    "Cl": 35.45,
    "Br": 79.904,
}


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """Install the offline decks and keep their separate snapshot IDs."""
    work = tmp_path_factory.mktemp("uptake")
    catalog = ChemistryCatalog(work / "db")
    return catalog, audit._install(catalog, work / "assets")


def _rate(row, temperature):
    """Evaluate the original KPP factors without using the compiled law."""
    factors = row["expression"].split("*")
    definitions = row["metadata"].get("rate_definitions", {})
    if factors[0] in _CONSTANTS:
        key = factors.pop(0)
        assert definitions == {key: _CONSTANTS[key]}
        factors.extend(_CONSTANTS[key].split("*"))
    else:
        assert not definitions
    rate = 1.0
    for factor in factors:
        match = re.fullmatch(r"EXP\((-?\d+)\./TEMP\)", factor)
        rate *= (
            math.exp(int(match[1]) / temperature) if match else float(factor)
        )
    return rate


def test_inventory(release):
    """Compare every complete row, source coefficient and alternative."""
    catalog, snapshots = release
    pins = reservoir._uptake_pins().copy()
    assert pins.keys().isdisjoint(reservoir._product_pins())
    assert pins.keys().isdisjoint(reservoir._peroxy_pins())
    counts = Counter()
    alternatives = set()
    for key in ("mcm", "mcm-full"):
        sid = snapshots[key]["id"]
        lock = catalog.selection([sid])
        for row in lock["reactions"]:
            rid = row["id"]
            if rid not in pins:
                continue
            term = reservoir.reviewed_term(row, lock["snapshots"][sid])
            assert term == pins.pop(rid)[2]
            assert term.species == "O2" and term.kinetic_order == 0
            assert term.applicability and "Excess O2" in term.applicability
            assert reservoir.requires_excess_oxygen(row["source_id"])
            counts[key, term.stoichiometry] += 1
            alternatives.add((row["equation"], row["expression"]))
            a, c, b, ref = row["kinetics"]
            assert (b, ref) == (0, 300)
            for temp in (265, 310):
                assert a * math.exp(c / temp) == pytest.approx(
                    _rate(row, temp), rel=1e-15, abs=0
                )
    assert not pins and len(alternatives) == 1388
    assert counts == {
        ("mcm", -1): 64,
        ("mcm-full", -1): 1277,
        ("mcm-full", -2): 111,
    }


def _column(name):
    return "CH2O" if name == "HCHO" else name


def _case(catalog, rid, path):
    catalog.export([rid], path, target="lock", reservoir="O2")
    lock = json.loads(path.read_text())
    (row,) = lock["reactions"]
    lhs, rhs = (
        Counter(_column(s) for s in side.split(" + "))
        for side in row["equation"].split(" = ")
    )
    assert set(lhs.values()) == {1}
    elements = {_column(k): v for k, v in row["metadata"]["elements"].items()}
    # Check the separately declared uptake against the two listed sides.
    count = -lock["reservoir"]["stoichiometry"]
    net = {n: rhs[n] - lhs[n] for n in elements}
    assert (
        sum(net[n] * atoms.get("O", 0) for n, atoms in elements.items())
        == 2 * count
    )
    net["O2"] = -count
    elements["O2"] = {"O": 2}
    # Equal doses give an exact second-order solution unless OH returns.
    k = _rate(row, 285)
    duration = 0.25 / (k if len(lhs) == 1 else k * 6.02214076e17 * 1e-8)
    exponential = len(lhs) == 1 or "OH" in lhs.keys() & rhs.keys()
    extent = 1e-8 * (-math.expm1(-0.25) if exponential else 0.25 / 1.25)
    inputs = dict(
        format="particula.closed-gas-inputs/1",
        provenance="Synthetic",
        temperature_K=285,
        pressure_Pa=95000,
        duration_s=duration,
        units="mol/m^3",
        accept_excess_oxygen=True,
        columns=[
            dict(
                name=n,
                initial=4e-8 if n == "O2" else 1e-8 * lhs[n],
                molar_mass_kg_per_mol=sum(
                    _WEIGHTS[z] * i for z, i in atoms.items()
                )
                / 1000,
                saturation_ratio=0,
            )
            for n, atoms in reversed(elements.items())
        ],
    )
    return inputs, net, {"gas:" + n: 1 for n in lhs} | {"gas:O2": 0}, extent


def _history(dt):
    return dict(
        format="particula.gas-targets/1",
        units="mol/m^3",
        times_s=[0, dt / 2, dt],
        targets={
            "O2": dict(
                source="model",
                provenance="Synthetic",
                values=[4e-8, 5e-8, 1e-9],
                qc=[0] * 3,
                interpolation="linear",
                max_gap_s=dt,
            )
        },
    )


def _run(box, volume, solver, controls):
    gas = GasChemistry(box.bound, solver, **controls)
    state = box.aerosol(volume)
    gas.initialize_budget(state)
    owner = CPUSimulation(state, gas, time_step=box.duration_s)
    owner.step(box.duration_s)
    return gas.report(owner.snapshot())


def _compare(report, rid, net, orders, extent, volume, controls):
    event = report["channels"][rid]
    assert event["orders"] == orders
    assert event["extent_mol_m3"] == pytest.approx(extent, rel=2e-8, abs=0)
    assert report["species"].keys() == net.keys()
    for n, change in net.items():
        item = report["species"][n]
        loss = change * volume * extent
        assert item["chemistry"]["mol"] == pytest.approx(loss, rel=2e-8, abs=0)
        assert item["replacement"]["mol"] == pytest.approx(
            -loss if controls and n == "O2" else 0, rel=2e-8, abs=0
        )
        assert item["target_change"]["mol"] == pytest.approx(
            -3.9e-8 * volume if "forcing" in controls and n == "O2" else 0,
            rel=1e-12,
            abs=0,
        )
    for table in (report["mass_kg"], *report["atoms_mol"].values()):
        for basis in ("per_box", "per_m3"):
            assert (
                abs(table[basis]["residual"]) < 1e-12 * table[basis]["initial"]
            )


def test_oxygen_uptake_smoke(release, tmp_path):
    """Exercise both catalogs, both volumes and all three oxygen controls."""
    catalog, snapshots = release
    sample = {snapshots["mcm"]["id"] + "/103"} | {
        snapshots["mcm-full"]["id"] + f"/{n}"
        for n in (3902, 4281, 7375, 7376, 14949, 16350, 16373, 16375)
    }
    assert sample <= reservoir._uptake_pins().keys()
    for rid in sorted(sample):
        _check_uptake(catalog, tmp_path / "oxygen.lock", rid)


@pytest.mark.slow
def test_oxygen_uptake_full_catalog(release, tmp_path):
    """Check every reviewed reaction even when run separately from smoke."""
    catalog, _ = release
    pins = reservoir._uptake_pins()
    assert len(pins) == 1452
    run_sweep(_check_uptake, catalog, tmp_path, sorted(pins))


def _check_uptake(catalog, path, rid):
    inputs, net, orders, extent = _case(catalog, rid, path)
    box = bind_closed_box(lock_path=path, inputs=inputs)
    dt = box.duration_s
    solver = ChemistrySolver(max_step=max(1, dt), rtol=1e-10, atol=1e-22)
    for volume in (0.25, 3):
        for controls in (
            {},
            {"prescribed": ["O2"]},
            {"forcing": _history(dt)},
        ):
            report = _run(box, volume, solver, controls)
            _compare(report, rid, net, orders, extent, volume, controls)


def test_unsupported_and_overlapping(release):
    """Decline incomplete budgets, other gases and combinations of decks."""
    catalog, snapshots = release
    complete = snapshots["mcm-full"]["id"]
    for label in (1084, 2582, 7827, 11918, 12559, 14963, 16236):
        rid = complete + f"/{label}"
        assert "reservoir_option" not in catalog.show(rid)
        with pytest.raises(ValueError, match="no reviewed reservoir"):
            catalog.selection([rid], reservoir="O2")
    pair = [complete + "/4281", snapshots["mcm"]["id"] + "/170"]
    assert any(
        c["kind"] == "overlap" for c in catalog.requirements(pair)["conflicts"]
    )
    with pytest.raises(ValueError, match="isolated"):
        catalog.selection(pair, reservoir="O2")
    with pytest.raises(ValueError, match="isolated"):
        catalog.selection(pair[:1], reservoir="O2", close_oxygen=True)
    with pytest.raises(ValueError, match="no reviewed"):
        catalog.selection(pair[:1], reservoir="N2")


@pytest.mark.parametrize("label,count", [(16373, 1), (16350, 2), (7375, 2)])
def test_finite_demand(release, tmp_path, label, count):
    """Test net rather than gross loss and strict initial excess in molar units."""
    catalog, snapshots = release
    rid = snapshots["mcm-full"]["id"] + f"/{label}"
    path = tmp_path / "bound.lock"
    inputs, net, _, _ = _case(catalog, rid, path)
    assert net["O2"] == -count
    columns = {c["name"]: c for c in inputs["columns"]}
    # The same small OH dose limits benzene, but returns intact in 16373.
    if "OH" in columns:
        columns["OH"]["initial"] = 1e-11
    limit = count * (1e-11 if label == 7375 else 1e-8)
    for bad in (0, -1, True, math.inf, math.nan, limit / 2, limit):
        columns["O2"]["initial"] = bad
        with pytest.raises(IncompatibleBoxInputError, match="O2"):
            bind_closed_box(lock_path=path, inputs=inputs)
    columns["O2"]["initial"] = 1.001 * limit
    bind_closed_box(lock_path=path, inputs=inputs)
    del inputs["accept_excess_oxygen"]
    with pytest.raises(MissingBoxInputError, match="accept_excess"):
        bind_closed_box(lock_path=path, inputs=inputs)
    for bad in (1, False, "true", None):
        inputs["accept_excess_oxygen"] = bad
        with pytest.raises(IncompatibleBoxInputError, match="accept_excess"):
            bind_closed_box(lock_path=path, inputs=inputs)


def test_source_evidence(release):
    """Check the declared pathways and their source limitations."""
    catalog, snapshots = release
    prefix = snapshots["mcm-full"]["id"]
    for label, marker in (
        (3914, "Table 40"),
        (3924, "Table 40"),
        (4251, "Table 40"),
        (4222, "analogy to (8)"),
        (4266, "analogy to (8)"),
        (9042, "no CO loss"),
        (9593, "no CO loss"),
        (16533, "high NO"),
    ):
        lock = catalog.selection([f"{prefix}/{label}"], reservoir="O2")
        evidence = " ".join(lock["reservoir"]["evidence"])
        assert marker in evidence
        if label in (9042, 9593):
            assert "Carter" not in evidence
        else:
            assert "vinyl hydroperoxide" not in evidence


def test_tampering(release, tmp_path):
    """No detached binding or native export, including a rehashed source."""
    catalog, snapshots = release
    rid = snapshots["mcm-full"]["id"] + "/16350"
    path = tmp_path / "uptake.lock"
    inputs, *_ = _case(catalog, rid, path)
    report = catalog.requirements(lock_path=path)
    assert "bind_closed_box" in report["channels"][rid]["export_issue"]
    assert any(
        i["quantity"] == "accept_excess_oxygen" and i["range"] == "true"
        for i in report["inputs"]
    )
    native = tmp_path / "native.json"
    with pytest.raises(ValueError, match="bind_closed_box"):
        catalog.export([rid], native, reservoir="O2")
    assert not native.exists()
    box = bind_closed_box(lock_path=path, inputs=inputs)
    bound = box.bound
    bound.mechanism.save(native)
    detached = ReactionMechanism.load(native)
    with pytest.raises(ValueError, match="bind_closed_box"):
        detached.bind(box.gas)
    with pytest.raises(ValueError, match="bind_closed_box"):
        BoundMechanism.from_gas(detached, box.gas, None)
    carrier = detached.to_dict()
    carrier.update(version=2, basis="mol/m^3-phase")
    with pytest.raises(ValueError, match="bind_closed_box"):
        ReactionMechanism(carrier)
    for changed in (
        replace(bound, catalog_record=None),
        replace(bound, catalog_channels=()),
        replace(bound, orders=((1, 1, 1),)),
        replace(
            bound,
            stoichiometry=tuple(
                tuple(max(-1, v) for v in row) for row in bound.stoichiometry
            ),
        ),
    ):
        with pytest.raises(ValueError):
            GasChemistry(changed)
        with pytest.raises(ValueError):
            changed.kinetics(285)
    # The CPU owner must check the embedded selection even after the
    # external lock has been read and the gas columns have been bound.
    for damage, message in (
        ("missing", "invalid excess O2 binding"),
        ("checksum", "selection checksum mismatch"),
        ("undeclared", "expected an isolated oxygen uptake lock"),
    ):
        record = json.loads(bound.catalog_record)
        lock = record.pop("oxygen_selection")
        if damage != "missing":
            del lock["reservoir"]
            if damage == "undeclared":
                del lock["sha256"]
                lock["sha256"] = store._fingerprint(lock)
            record["oxygen_selection"] = lock
        changed = replace(bound, catalog_record=json.dumps(record))
        with pytest.raises(ValueError, match=message):
            GasChemistry(changed)
    original = path.read_text()
    for key, value in (
        ("stoichiometry", -1),
        ("kinetic_order", 1),
        ("applicability", ""),
        ("KDEC", "2.0E+06"),
    ):
        lock = json.loads(original)
        if key == "KDEC":
            lock["reactions"][0]["metadata"]["rate_definitions"][key] = value
        else:
            lock["reservoir"][key] = value
        del lock["sha256"]
        lock["sha256"] = store._fingerprint(lock)
        path.write_text(json.dumps(lock))
        with pytest.raises(IncompatibleBoxInputError):
            bind_closed_box(lock_path=path, inputs=inputs)


@pytest.mark.parametrize("mode", ["evolving", "fixed", "history"])
def test_restart_and_supply(release, tmp_path, mode):
    """Check exact disk restart and reject changed ownership or oxygen."""
    catalog, snapshots = release
    rid = snapshots["mcm-full"]["id"] + "/16373"
    path = tmp_path / "uptake.lock"
    inputs, _, _, extent = _case(catalog, rid, path)
    inputs["columns"].insert(
        1,
        dict(
            name="N2",
            initial=30,
            molar_mass_kg_per_mol=0.028014,
            saturation_ratio=0,
        ),
    )
    box = bind_closed_box(lock_path=path, inputs=inputs)
    dt = box.duration_s
    controls = {
        "history": dict(forcing=_history(dt)),
        "fixed": dict(prescribed=["O2"]),
        "evolving": {},
    }[mode]
    for bad in (0, -1, math.inf, math.nan, True):
        history = _history(dt)
        history["targets"]["O2"]["values"][1] = bad
        with pytest.raises(IncompatibleBoxInputError, match="O2"):
            GasChemistry(box.bound, forcing=history)
    with pytest.raises(IncompatibleBoxInputError, match="only O2"):
        GasChemistry(box.bound, prescribed=["OH"])
    with pytest.raises(IncompatibleBoxInputError, match="duplicate"):
        GasChemistry(box.bound, prescribed=["O2"], forcing=_history(dt))
    solver = ChemistrySolver(rtol=1e-10, atol=1e-22)
    gas = GasChemistry(box.bound, solver, **controls)
    state = box.aerosol(3)
    gas.initialize_budget(state)
    with pytest.raises(ValueError, match="isolated"):
        CPUSimulation(
            state, gas | Dilution(DilutionStrategy(0.2)), time_step=dt
        )
    owner = CPUSimulation(state, gas, time_step=dt)
    owner.step(dt / 2)
    disk = tmp_path / "state.npz"
    save_cpu_checkpoint(owner.checkpoint(), disk)
    replay = bind_closed_box(lock_path=path, inputs=box.to_dict())
    fresh = GasChemistry(replay.bound, solver, **controls)
    restored = CPUSimulation.resume(load_cpu_checkpoint(disk), fresh)
    changed = owner.checkpoint()
    index = box.gas.name.index("O2")
    arrays = {spec.name: a for spec, a in changed.state[3]}
    changed.state[1].concentration[0, index] = 1e-12
    arrays["gas_chemistry.published"][0, index] = 1e-12
    with pytest.raises(IncompatibleBoxInputError, match="O2"):
        CPUSimulation.resume(changed, gas)
    # A zero-length interval is valid only before chemistry has run.
    for keys in (("start",), ("origin", "start")):
        changed = owner.checkpoint()
        arrays = {spec.name: a for spec, a in changed.state[3]}
        for key in keys:
            arrays["gas_chemistry." + key][0] = changed.time
        with pytest.raises(IncompatibleBoxInputError, match="budget clock"):
            CPUSimulation.resume(changed, gas)
    # A later origin cannot change a zero-start budget into a fresh run.
    changed = owner.checkpoint()
    arrays = {spec.name: a for spec, a in changed.state[3]}
    arrays["gas_chemistry.origin"][0] = dt / 4
    index = box.gas.name.index("OH")
    changed.state[1].concentration[0, index] *= 100
    for field in ("initial", "published"):
        arrays["gas_chemistry." + field][0, index] *= 100
    with pytest.raises(IncompatibleBoxInputError, match="budget clock"):
        CPUSimulation.resume(changed, gas)
    # Matching the published copy is insufficient. The accepted extent
    # fixes the amount of every gas except externally maintained oxygen.
    for name in ("OH", "C5HPALD1", "O2", "N2"):
        if name == "O2" and mode != "evolving":
            continue
        changed = owner.checkpoint()
        index = box.gas.name.index(name)
        arrays = {spec.name: a for spec, a in changed.state[3]}
        changed.state[1].concentration[0, index] *= 2
        arrays["gas_chemistry.published"][0, index] *= 2
        with pytest.raises(IncompatibleBoxInputError, match="inventory"):
            CPUSimulation.resume(changed, gas)
    changed = owner.checkpoint()
    arrays = {spec.name: a for spec, a in changed.state[3]}
    arrays["gas_chemistry.extent_0"][0] *= 2
    with pytest.raises(IncompatibleBoxInputError, match="inventory"):
        CPUSimulation.resume(changed, gas)
    arrays["gas_chemistry.carry_0"][0] -= (
        arrays["gas_chemistry.extent_0"][0] / 2
    )
    with pytest.raises(IncompatibleBoxInputError, match="roundoff"):
        CPUSimulation.resume(changed, gas)
    for name in ("OH", "O2"):
        changed = owner.checkpoint()
        arrays = {spec.name: a for spec, a in changed.state[3]}
        index = box.gas.name.index(name)
        arrays["gas_chemistry.conversion"][0, index] += 1e-8
        if name == "OH":
            arrays["gas_chemistry.carry"][0, index] -= 1e-8
        with pytest.raises(IncompatibleBoxInputError, match="roundoff"):
            CPUSimulation.resume(changed, gas)
    for sim in (owner, restored):
        sim.step(dt)
    assert continuation(owner) == continuation(restored)
    report = gas.report(owner.snapshot())
    assert report == fresh.report(restored.snapshot())
    assert report["channels"][rid]["extent_mol_m3"] == pytest.approx(
        extent, rel=2e-8, abs=0
    )
    assert report["species"]["OH"]["chemistry"]["mol"] == 0
    loose = _run(box, 3, ChemistrySolver(rtol=1e-6, atol=1e-18), controls)
    assert loose["channels"][rid]["extent_mol_m3"] == pytest.approx(
        extent, rel=1e-5, abs=0
    )


@pytest.mark.parametrize("label", [3902, 3914])
def test_subnormal_uptake(release, tmp_path, label):
    """Rounding a trace gas to kg/m³ must not invalidate its molar extent."""
    catalog, snapshots = release
    rid = snapshots["mcm-full"]["id"] + f"/{label}"
    path = tmp_path / "uptake.lock"
    inputs, *_ = _case(catalog, rid, path)
    for column in inputs["columns"]:
        column["initial"] *= 1e-302
    box = bind_closed_box(lock_path=path, inputs=inputs)
    gas = GasChemistry(box.bound)
    state = box.aerosol(1)
    gas.initialize_budget(state)
    owner = CPUSimulation(state, gas, time_step=box.duration_s)
    owner.step(box.duration_s)
    replay = CPUSimulation.resume(owner.checkpoint(), gas)
    report = gas.report(replay.snapshot())
    assert 0 < report["channels"][rid]["extent_mol_m3"] < 1e-310
    assert report["species"]["O2"]["chemistry"]["mol"] < 0
    direct = box.aerosol(1)
    gas.initialize_budget(direct)
    gas.execute(direct, box.duration_s)
    assert gas.report(direct) == report


@pytest.mark.parametrize(
    ("label", "equation", "expression", "count"),
    [
        (9456, "OH + TM123B = HO2 + TM123OXMUC", "3.27E-11*0.21", 2),
        (14940, "HODMSO2 + NO = DMSO2 + HO2 + NO2", "KRO2NO", 1),
    ],
)
def test_epoxy_and_sulfone_uptake(
    release, tmp_path, label, equation, expression, count
):
    """Retain the source rate while budgeting each rapid O2 step."""
    catalog, snapshots = release
    rid = f"{snapshots['mcm-full']['id']}/{label}"
    (row,) = catalog.selection(rid)["reactions"]
    assert (row["equation"], row["expression"]) == (equation, expression)
    with pytest.raises(ValueError, match="external material"):
        catalog.export(rid, tmp_path / "default.json")
    lock = catalog.selection(rid, reservoir="O2")
    assert lock["reservoir"]["stoichiometry"] == -count
    assert lock["reactions"] == [row]
    _check_uptake(catalog, tmp_path / "selected.lock", rid)
