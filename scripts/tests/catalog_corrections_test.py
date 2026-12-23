"""Exercise explicit York MCM hypotheses with independent formula and rate data."""

import hashlib
import json
import math
import os
import re
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.catalog import (
    ChemistryCatalog,
    bundle,
    corrections,
    store,
)
from particula.dynamics.chemistry.catalog.cli import main
from particula.dynamics.chemistry.catalog.closed_box import (
    BoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from scripts import audit_chemistry_catalog as audit
from scripts import build_chemistry_catalog as builder

# Complete KPP labels, effective sides, molecular coefficient and exp(C/T).
_NITROLACTONES = {
    8296: ("NBZFUO O2", "HO2 NBZFUONE_P1", 5e5, 0),
    9894: ("NEBFUO O2", "HO2 NEBFUONE_P1", 5e5, 0),
    10248: ("NPBFUO O2", "HO2 NPBFUONE_P1", 5e5, 0),
    10596: ("NIPBFUO O2", "HO2 NIPBFUONE_P1", 5e5, 0),
}
_EPOXIDES = {
    7773: ("TLEMUCO_P1 O2", "C3DIALO2 CO2H3CHO", 5e5, 0),
    8072: ("MXYMUCO_P1 O2", "C3MDIALO2 CO2H3CHO", 5e5, 0),
    8478: ("PXYMUCO_P1 O2", "C4CO2O2 CO2H3CHO", 5e5, 0),
    8767: ("OXYMUCO_P1 O2", "C32OH13CO C4MCO2O2", 5e5, 0),
    9949: ("EBZMUCO_P1 O2", "C3DIALO2 CO3H4CHO", 5e5, 0),
    10303: ("PBZMUCO_P1 O2", "C3DIALO2 C6O132OH", 5e5, 0),
    10661: ("IPBZMUCO_P1 O2", "C3DIALO2 C5MO132OH", 5e5, 0),
    10927: ("OETLMUCO_P1 O2", "C32OH13CO C4ECO2O2", 5e5, 0),
    11157: ("METLMUCO_P1 O2", "C3MDIALO2 CO3H4CHO", 5e5, 0),
    11373: ("PETLMUCO_P1 O2", "C4CO2O2 CO3H4CHO", 5e5, 0),
}
_UPTAKE = {14551, *_NITROLACTONES, *_EPOXIDES}
_PERACIDS = {
    7750: ("HO2 MC3CODBCO3", "MC3CODBCO3H_P1 O2", 5.2e-13 * 0.41, 980),
    7761: ("C3MCODBCO3 HO2", "C3MCODBCO3H_P1 O2", 5.2e-13 * 0.56, 980),
}
_FORMATIONS = {
    5850: ("ETOMEO2 NO", "ETOMENO3_P1", 2.7e-12 * 0.019, 360),
    13832: ("HO2 MACRNBCO3", "MACRNBCO3H_P1 O2", 5.2e-13 * 0.41, 980),
    15529: ("C139O2 NO", "C139NO3_P1", 2.7e-12 * 0.134, 360),
    16017: ("C1212O2 NO", "C1212NO3_P1", 2.7e-12 * 0.132, 360),
}
# Residuals after changing the identity alone, before any material terms.
_LOSSES = {
    8297: ({"O": -1}, "1.16E-12", "one O atom"),
    9895: ({"O": -1}, "6.73E-12", "one O atom"),
    10249: ({"O": -1}, "8.14E-12", "one O atom"),
    10597: ({"O": -1}, "8.13E-12", "one O atom"),
    5869: ({}, "J(J_NC3H7NO3)", "frequency"),
    5870: ({"H": -2, "O": -1}, "6.22E-12", "H2O"),
    13837: ({"H": -2, "O": -1}, "4.31E-12*0.91", "H2O"),
    13838: ({"H": -2, "O": -1}, "4.31E-12*0.09", "H2O"),
    13839: ({"C": -1}, "J(J_CH3OOH)", "carbon"),
    15550: ({}, "J(J_TC4H9NO3)", "frequency"),
    15551: ({"H": -2}, "5.87E-11", "two H"),
    16038: ({}, "J(J_TC4H9NO3)", "frequency"),
    16039: ({"H": -2}, "8.60E-12", "two H"),
}
_CASES = {
    **_EPOXIDES,
    **_NITROLACTONES,
    **_FORMATIONS,
    **_PERACIDS,
    9220: ("DM124O2 NO3", "DM124O NO2 O2", 2.3e-12, 0),
    14551: ("C626O O2", "C517CO3", 1e6, 0),
    14916: ("C1H4C5CO3 HO2", "C1H4C5CO2H O3", 5.2e-13 * 0.15, 980),
    16284: ("BCKBOO NO", "BCLKET NO2", 1e-14, 0),
    16285: ("BCKBOO NO2", "BCLKET NO3", 1e-15, 0),
    16286: ("BCKBOO SO2", "BCLKET SO3", 7e-14, 0),
}
# York species_complete.tsv and independently counted proposed structures.
_FORMULAS = {
    "TLEMUCO_P1": "C7H9O5",
    "MXYMUCO_P1": "C8H11O5",
    "PXYMUCO_P1": "C8H11O5",
    "OXYMUCO_P1": "C8H11O5",
    "EBZMUCO_P1": "C8H11O5",
    "PBZMUCO_P1": "C9H13O5",
    "IPBZMUCO_P1": "C9H13O5",
    "OETLMUCO_P1": "C9H13O5",
    "METLMUCO_P1": "C9H13O5",
    "PETLMUCO_P1": "C9H13O5",
    "C3DIALO2": "C3H3O4",
    "C3MDIALO2": "C4H5O4",
    "C4CO2O2": "C4H5O4",
    "C4MCO2O2": "C5H7O4",
    "C4ECO2O2": "C6H9O4",
    "C32OH13CO": "C3H4O3",
    "CO2H3CHO": "C4H6O3",
    "CO3H4CHO": "C5H8O3",
    "C6O132OH": "C6H10O3",
    "C5MO132OH": "C6H10O3",
    "NBZFUO": "C4H4NO6",
    "NBZFUONE_P1": "C4H3NO6",
    "NEBFUO": "C6H8NO6",
    "NEBFUONE_P1": "C6H7NO6",
    "NPBFUO": "C7H10NO6",
    "NPBFUONE_P1": "C7H9NO6",
    "NIPBFUO": "C7H10NO6",
    "NIPBFUONE_P1": "C7H9NO6",
    "MC3CODBCO3": "C5H5O4",
    "C3MCODBCO3": "C5H5O4",
    "MC3CODBCO3H_P1": "C5H6O4",
    "C3MCODBCO3H_P1": "C5H6O4",
    "ETOMEO2": "C3H7O3",
    "ETOMENO3_P1": "C3H7NO4",
    "MACRNBCO3": "C4H6NO7",
    "MACRNBCO3H_P1": "C4H7NO7",
    "C139O2": "C13H21O5",
    "C139NO3_P1": "C13H21NO6",
    "C1212O2": "C12H19O6",
    "C1212NO3_P1": "C12H19NO7",
    "DM124O2": "C8H9O2",
    "DM124O": "C8H9O",
    "C626O": "C6H9O3",
    "C517CO3": "C6H9O5",
    "C1H4C5CO3": "C6H9O5",
    "C1H4C5CO2H": "C6H10O4",
    "BCKBOO": "C14H22O4",
    "BCLKET": "C14H22O3",
}
_MASS = {"C": 12.011, "H": 1.008, "O": 15.999, "N": 14.007, "S": 32.06}


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """Install the immutable offline catalog and verify its separate sidecar."""
    work = tmp_path_factory.mktemp("edits")
    catalog = ChemistryCatalog(work / "db")
    assets = work / "assets"
    snapshots = audit._install(catalog, assets)
    path = assets / "mcm_corrections.json"
    assert path.read_bytes() == corrections.database_bytes()
    assert path.with_suffix(".json.sha256").read_text().split() == [
        hashlib.sha256(path.read_bytes()).hexdigest(),
        path.name,
    ]
    species = assets / corrections.SPECIES_ASSET
    assert species.read_bytes() == corrections.species_bytes()
    assert species.with_suffix(".json.sha256").read_text().split() == [
        hashlib.sha256(species.read_bytes()).hexdigest(),
        species.name,
    ]
    peracids = assets / corrections.PERACID_ASSET
    assert peracids.read_bytes() == corrections.peracid_bytes()
    assert peracids.with_suffix(".json.sha256").read_text().split() == [
        hashlib.sha256(peracids.read_bytes()).hexdigest(),
        peracids.name,
    ]
    lactones = assets / corrections.NITROLACTONE_ASSET
    assert lactones.read_bytes() == corrections.nitrolactone_bytes()
    assert lactones.with_suffix(".json.sha256").read_text().split() == [
        hashlib.sha256(lactones.read_bytes()).hexdigest(),
        lactones.name,
    ]
    epoxides = assets / corrections.EPOXIDE_ASSET
    assert epoxides.read_bytes() == corrections.epoxide_bytes()
    assert epoxides.with_suffix(".json.sha256").read_text().split() == [
        hashlib.sha256(epoxides.read_bytes()).hexdigest(),
        epoxides.name,
    ]
    return catalog, snapshots["mcm-full"]["id"]


@pytest.fixture(scope="module")
def sources(release):
    """Also exercise real direct and named imports when York files are present."""
    catalog, sid = release
    ids = [sid]
    if directory := os.environ.get("PARTICULA_MCM_331_DIRECTORY"):
        root = Path(directory)
        ids.append(
            catalog.import_file(
                "mcm",
                root / "mcm_3-3-1_kpp_complete.eqn",
                release="3.3.1",
                mechanism="local",
                companions=[
                    root / "mcm_3-3-1_kpp_constants_mcm.f90",
                    root / "mcm_3-3-1_species_complete.tsv",
                ],
            )
        )
        # Keep the recipe path offline even if a local companion is stale.
        assert all(
            catalog.source_bytes(f["sha256"]) is not None
            for f in catalog.show(sid)["files"]
        )
        ids.append(catalog.fetch("mcm-full"))
        assert len(set(ids)) == 3
    return catalog, ids


@pytest.mark.parametrize("label", [9456, 14940])
def test_uptake_is_bundle_only(sources, label):
    """Matching York files retain their own IDs and unmodified source laws."""
    catalog, ids = sources
    bundled = catalog.show(f"{ids[0]}/{label}")
    assert "reservoir_option" in bundled
    for sid in ids:
        rid = f"{sid}/{label}"
        row = catalog.show(rid)
        assert "correction_option" not in row
        assert not row["native_reaction"]
        assert row["expression"] == bundled["expression"]
        assert row["equation"] == bundled["equation"]
        if sid != ids[0]:
            assert "reservoir_option" not in row
            with pytest.raises(ValueError, match="no reviewed reservoir"):
                catalog.selection(rid, reservoir="O2")


def _inputs(label):
    left, right, a, c = _CASES[label]
    lhs, rhs = left.split(), right.split()
    k = a * math.exp(c / 285)
    dose = 1e-8
    demand = label in _UPTAKE
    duration = 0.25 / (k if demand else k * 6.02214076e17 * dose)
    columns = []
    balance: Counter[str] = Counter()
    for name in lhs + rhs:
        atoms = {
            z: int(n or 1)
            for z, n in re.findall(r"([A-Z])(\d*)", _FORMULAS.get(name, name))
        }
        for atom, count in atoms.items():
            balance[atom] += (-1 if name in lhs else 1) * count
        columns.append(
            dict(
                name=name,
                initial=(
                    4 * dose if name == "O2" else dose if name in lhs else 0
                ),
                molar_mass_kg_per_mol=sum(
                    _MASS[z] * n for z, n in atoms.items()
                )
                / 1000,
                saturation_ratio=0,
            )
        )
    assert not any(balance.values())
    data = dict(
        format="particula.closed-gas-inputs/1",
        provenance="Synthetic",
        temperature_K=285,
        pressure_Pa=95000,
        duration_s=duration,
        units="mol/m^3",
        columns=columns,
    )
    if demand:
        data["accept_excess_oxygen"] = True
    return data


def _advance(box, rid, label, prescribed):
    gas = GasChemistry(
        box.bound,
        ChemistrySolver(
            rtol=1e-10, atol=1e-22, max_step=max(1, box.duration_s)
        ),
        track_budget=True,
        prescribed=prescribed,
    )
    state = box.aerosol(0.25)
    gas.initialize_budget(state)
    owner = CPUSimulation(state, gas, time_step=box.duration_s)
    owner.step(box.duration_s)
    report = gas.report(owner.snapshot())
    assert report["box"]["correction"]["id"] == f"mcm-3.3.1-{label}"
    assert set(report["channels"]) == {rid}
    # First-order decay or equal initial doses at k[A]0 t = 0.25.
    extent = 1e-8 * (-math.expm1(-0.25) if label in _UPTAKE else 0.25 / 1.25)
    assert report["channels"][rid]["extent_mol_m3"] == pytest.approx(
        extent, rel=2e-8, abs=0
    )
    left, right, _, _ = _CASES[label]
    assert set(report["species"]) == set(left.split() + right.split())
    for name, row in report["species"].items():
        change = -extent if name in left.split() else extent
        assert row["chemistry"]["mol_m3"] == pytest.approx(
            change, rel=2e-8, abs=0
        )
        assert row["replacement"]["mol_m3"] == pytest.approx(
            -change if name in prescribed else 0, rel=2e-8, abs=0
        )
    for totals in (report["mass_kg"], *report["atoms_mol"].values()):
        assert (
            abs(totals["per_box"]["residual"])
            < 1e-12 * totals["per_box"]["initial"]
        )


def _check_channel(catalog, sid, label, path):
    rid = f"{sid}/{label}"
    key = f"mcm-3.3.1-{label}"
    raw = catalog.selection(rid)
    option = catalog.show(rid)["correction_option"]
    assert option["id"] == key and not option["issue"]
    assert not catalog.requirements(rid)["channels"][rid]["native_reaction"]
    with pytest.raises(ValueError, match="external material budget"):
        catalog.export(rid, path / "default.json")
    lock = path / "corrected.lock"
    catalog.export(rid, lock, target="lock", correction=key)
    saved = json.loads(lock.read_text())
    assert saved["reactions"] == raw["reactions"]
    assert saved["snapshots"] == raw["snapshots"]
    assert catalog.selection(rid) == raw
    offline = ChemistryCatalog(path / "absent", read_only=True)
    report = offline.requirements(lock_path=lock)
    assert report == catalog.requirements(rid, correction=key)
    row = report["channels"][rid]
    assert not row["blockers"] and not report["network_issue"]
    assert row["correction"] == saved["correction"]
    reaction = row["native_reaction"]
    assert reaction == row["correction"]["native_reaction"]
    if label in _EPOXIDES:
        prefix, digest = "mcm-species-correction", corrections.EPOXIDE_SHA256
    elif label in _NITROLACTONES:
        prefix, digest = (
            "mcm-species-correction",
            corrections.NITROLACTONE_SHA256,
        )
    elif label in _PERACIDS:
        prefix, digest = "mcm-species-correction", corrections.PERACID_SHA256
    elif label in _FORMATIONS:
        prefix, digest = "mcm-species-correction", corrections.SPECIES_SHA256
    else:
        prefix, digest = "mcm-correction", corrections.SHA256
    assert reaction["id"] == f"{prefix}:{key}@{digest}/{row['source_id']}"
    left, right, a, c = _CASES[label]
    assert reaction["reactants"] == {"gas:" + n: 1 for n in left.split()}
    assert reaction["products"] == {"gas:" + n: 1 for n in right.split()}
    assert reaction["orders"] == {
        "gas:" + n: int(n != "O2") for n in left.split()
    }
    assert row["raw_kinetics"] == [a, c, 0, 300]
    assert option["effective_equation"] == " + ".join(
        left.split()
    ) + " = " + " + ".join(right.split())
    assert not any(
        i["quantity"] == "material exchange" for i in report["inputs"]
    )
    box = bind_closed_box(lock_path=lock, inputs=_inputs(label))
    assert (
        bind_closed_box(lock_path=lock, inputs=box.to_dict()).to_dict()
        == box.to_dict()
    )
    dest = path / "native.json"
    assert box.bound.requires_excess_oxygen == (label in _UPTAKE)
    if label in _NITROLACTONES or label in _EPOXIDES:
        assert box.bound.requires_species_lock
        assert any(
            i["quantity"] == "accept_excess_oxygen" for i in report["inputs"]
        )
        with pytest.raises(ValueError, match="bind_closed_box"):
            offline.export([], dest, lock_path=lock)
        with pytest.raises(ValueError, match="excess O2"):
            box.bound.mechanism.bind(box.gas)
    elif label in _FORMATIONS or label in _PERACIDS:
        with pytest.raises(ValueError, match="bind_closed_box"):
            offline.export([], dest, lock_path=lock)
        with pytest.raises(ValueError, match="species correction"):
            box.bound.mechanism.bind(box.gas)
        assert row["correction"]["species_change"] == option["species_change"]
    elif label == 14551:
        assert row["source_atom_delta"] == {"C": 1, "H": 2, "O": 1}
        with pytest.raises(ValueError, match="excess O2"):
            offline.export([], dest, lock_path=lock)
        with pytest.raises(ValueError, match="excess O2"):
            box.bound.mechanism.bind(box.gas)
        detached = box.bound.mechanism.to_dict()
        channel = detached["reactions"][0]
        channel["id"] = channel["id"].replace(corrections.SHA256, "0" * 64)
        with pytest.raises(ValueError, match="excess O2"):
            ReactionMechanism.from_dict(detached).bind(box.gas)
    else:
        offline.export([], dest, lock_path=lock)
        assert (
            ReactionMechanism.load(dest).to_dict()
            == box.bound.mechanism.to_dict()
        )
    _advance(box, rid, label, [])
    if "O2" in left.split() + right.split():
        _advance(box, rid, label, ["O2"])


@pytest.mark.parametrize("label", _CASES)
def test_isolated_channel(sources, label, tmp_path):
    """Keep source rates, effective products, CPU budgets and replay aligned."""
    catalog, ids = sources
    for sid in ids:
        _check_channel(catalog, sid, label, tmp_path)


@pytest.mark.parametrize("label", [7773, 8296, 14551])
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("dose", [0.999999, 1.0, 1.000001])
def test_decay_time(sources, tmp_path, label, fixed, dose):
    """The embedded RK23 error vanishes at k*h = 1 despite a biased extent."""
    catalog, ids = sources
    rid = f"{ids[0]}/{label}"
    path = tmp_path / "decay.lock"
    catalog.export(rid, path, target="lock", correction=f"mcm-3.3.1-{label}")
    inputs = _inputs(label)
    duration = dose / _CASES[label][2]
    inputs["duration_s"] = duration
    box = bind_closed_box(lock_path=path, inputs=inputs)
    gas = GasChemistry(box.bound, prescribed=["O2"] if fixed else [])
    state = box.aerosol(0.25)
    gas.initialize_budget(state)
    sim = CPUSimulation(state, gas, time_step=duration)
    sim.step(duration)
    report = gas.report(sim.snapshot())
    expected = -1e-8 * math.expm1(-dose)
    assert report["channels"][rid]["extent_mol_m3"] == pytest.approx(
        expected, rel=5e-6, abs=0
    )
    oxygen = report["species"]["O2"]
    assert oxygen["chemistry"]["mol_m3"] == pytest.approx(
        -expected, rel=5e-6, abs=0
    )
    assert oxygen["replacement"]["mol_m3"] == pytest.approx(
        expected if fixed else 0, rel=5e-6, abs=0
    )


@pytest.mark.parametrize("label", sorted(_UPTAKE))
def test_uptake_limits(sources, tmp_path, label):
    """Require explicit acceptance and strictly excess finite inventory."""
    catalog, ids = sources
    path = tmp_path / "uptake.lock"
    for sid in ids:
        catalog.export(
            f"{sid}/{label}",
            path,
            target="lock",
            correction=f"mcm-3.3.1-{label}",
        )
        inputs = _inputs(label)
        del inputs["accept_excess_oxygen"]
        with pytest.raises(BoxInputError, match="accept_excess"):
            bind_closed_box(lock_path=path, inputs=inputs)
        for value in (False, "true", 1):
            inputs["accept_excess_oxygen"] = value
            with pytest.raises(BoxInputError, match="accept_excess"):
                bind_closed_box(lock_path=path, inputs=inputs)
        inputs["accept_excess_oxygen"] = True
        box = bind_closed_box(lock_path=path, inputs=inputs)
        with pytest.raises(BoxInputError, match="only O2"):
            GasChemistry(box.bound, prescribed=[inputs["columns"][0]["name"]])
        for bad in (0, 1e-9, 1e-8, math.inf, math.nan):
            inputs["columns"][1]["initial"] = bad
            with pytest.raises(BoxInputError, match="O2"):
                bind_closed_box(lock_path=path, inputs=inputs)


@pytest.mark.parametrize("label", sorted(_UPTAKE))
def test_corrected_uptake_restart(release, tmp_path, label):
    """Retain the selected chemistry and prescribed oxygen across a restart."""
    catalog, sid = release
    rid = f"{sid}/{label}"
    path = tmp_path / "uptake.lock"
    catalog.export(rid, path, target="lock", correction=f"mcm-3.3.1-{label}")
    box = bind_closed_box(lock_path=path, inputs=_inputs(label))
    dt = box.duration_s
    forcing = {
        "format": "particula.gas-targets/1",
        "units": "mol/m^3",
        "times_s": [0, dt / 2, dt],
        "targets": {
            "O2": dict(
                source="model",
                provenance="Synthetic",
                values=[4e-8, 5e-8, 0],
                qc=[0, 0, 0],
                interpolation="linear",
                max_gap_s=dt,
            )
        },
    }
    with pytest.raises(BoxInputError, match="O2"):
        GasChemistry(box.bound, forcing=forcing)
    forcing["targets"]["O2"]["values"][-1] = 3e-8
    solver = ChemistrySolver(rtol=1e-10, atol=1e-22)
    gas = GasChemistry(box.bound, solver, forcing=forcing)
    state = box.aerosol(1)
    gas.initialize_budget(state)
    owner = CPUSimulation(state, gas, time_step=dt)
    owner.step(dt / 2)
    disk = tmp_path / "uptake.npz"
    save_cpu_checkpoint(owner.checkpoint(), disk)
    replay = bind_closed_box(lock_path=path, inputs=box.to_dict())
    fresh = GasChemistry(replay.bound, solver, forcing=forcing)
    restored = CPUSimulation.resume(load_cpu_checkpoint(disk), fresh)
    owner.step(dt)
    restored.step(dt)
    report = gas.report(owner.snapshot())
    assert report == fresh.report(restored.snapshot())
    extent = -1e-8 * math.expm1(-0.25)
    assert report["channels"][rid]["extent_mol_m3"] == pytest.approx(
        extent, rel=2e-8, abs=0
    )
    oxygen = report["species"]["O2"]
    assert oxygen["replacement"]["mol_m3"] == pytest.approx(
        extent, rel=2e-8, abs=0
    )
    assert oxygen["target_change"]["mol_m3"] == pytest.approx(
        3e-8 - 4e-8, rel=1e-12, abs=0
    )


def test_selection_and_cli(sources, tmp_path, monkeypatch, capsys):
    """Discover formations and diagnostic losses and prevent mixed policies or paths."""
    catalog, ids = sources
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(catalog.path))
    for sid in ids:
        matches = catalog.corrections(snapshot=sid)
        assert {hit["id"] for hit in matches} == {
            f"{sid}/{n}" for n in _CASES | _LOSSES
        }
        assert len(catalog.corrections(snapshot=sid, product="BCLKET")) == 3
        assert not catalog.corrections(snapshot=sid, product="OH")
        assert {
            hit["id"]
            for hit in catalog.corrections(snapshot=sid, product="NO2")
        } == {sid + "/16284", sid + "/9220"}
        main(["chem", "corrections", "--snapshot", sid])
        rows = capsys.readouterr().out.splitlines()
        (loss,) = [
            row.split("\t") for row in rows if row.startswith(sid + "/13839\t")
        ]
        assert loss[2:4] == [
            "Diagnostic loss",
            catalog.show(sid + "/13839")["equation"],
        ]
        main(
            [
                "chem",
                "corrections",
                "--snapshot",
                sid,
                "--product",
                "O2",
                "--json",
            ]
        )
        oxygen = json.loads(capsys.readouterr().out)
        assert [row["id"] for row in oxygen] == [
            f"{sid}/{n}" for n in (13832, 7750, 7761, 9220)
        ]
        hit = oxygen[-1]
        main(["chem", "corrections", "--snapshot", sid, "--product", "O2"])
        assert capsys.readouterr().out.strip().splitlines()[-1].split("\t") == [
            hit["id"],
            "mcm-3.3.1-9220",
            "Proposed by Particula. Unconfirmed by York.",
            "DM124O2 + NO3 = DM124O + NO2 + O2",
        ]
        key = hit["correction_option"]["id"]
        rid = hit["id"]
        path = tmp_path / "cli.lock"
        main(
            [
                "chem",
                "export",
                rid,
                "--correction",
                key,
                "--target",
                "lock",
                "--output",
                str(path),
            ]
        )
        capsys.readouterr()
        main(["chem", "requirements", rid, "--correction", key, "--json"])
        assert json.loads(capsys.readouterr().out) == catalog.requirements(
            lock_path=path
        )
        with pytest.raises(ValueError, match="creating"):
            catalog.requirements(lock_path=path, correction=key)
        for options in ({"reservoir": "O2"}, {"close_oxygen": True}):
            with pytest.raises(ValueError, match="correction"):
                catalog.selection(rid, correction=key, **options)
        with pytest.raises(ValueError, match="matching"):
            catalog.selection(sid + "/14915", correction="mcm-3.3.1-14916")
        with pytest.raises(ValueError, match="matching"):
            catalog.selection(rid, correction="mcm-3.3.1-14551")
        with pytest.raises(ValueError, match="isolated"):
            catalog.selection([rid, sid + "/14916"], correction=key)
    if len(ids) > 1:
        with pytest.raises(ValueError, match="isolated"):
            catalog.selection([s + "/9220" for s in ids], correction=key)


def test_import_notice(tmp_path, monkeypatch, capsys):
    """Report matches without changing the snapshot or JSON interface."""
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "db"))
    path = tmp_path / "subset.eqn"
    args = [
        "chem",
        "import",
        "mcm",
        str(path),
        "--release",
        "3.3.1",
        "--mechanism",
        "subset",
    ]
    path.write_text(
        "#EQUATIONS\n<1> BCKBOO + NO = BCKET + NO2 : 1.00E-14 ;\n"
        "<2> ETOMENO3 + OH = ETHFORM + NO2 : 6.22E-12 ;\n"
    )
    main(args)
    notice = capsys.readouterr()
    snapshot = json.loads(notice.out)
    assert snapshot == ChemistryCatalog().show(snapshot["id"])
    assert "proposed Particula corrections: 1." in notice.err
    assert "Diagnostic losses: 1." in notice.err
    assert "None applied" in notice.err
    assert f"chem corrections --snapshot {snapshot['id']}" in notice.err
    main([*args, "--json"])
    machine = capsys.readouterr()
    assert json.loads(machine.out) == snapshot and not machine.err
    path.write_text(
        "#EQUATIONS\n<1> ETOMENO3 + OH = ETHFORM + NO2 : 6.22E-12 ;\n"
    )
    main(args)
    assert "corrections: 0. Diagnostic losses: 1." in capsys.readouterr().err
    path.write_text("#EQUATIONS\n<1> BCKBOO + NO = BCLKET + NO2 : 1.00E-14 ;\n")
    main(args)
    assert not capsys.readouterr().err


def test_advisory(tmp_path):
    """Discover relabeled subsets and reject ambiguous or changed chemistry."""
    catalog = ChemistryCatalog(tmp_path / "db")
    path = tmp_path / "small.eqn"
    path.write_text("""#EQUATIONS
<local> NO3 + DM124O2 = DM124O2 + NO2 : KRO2NO3 ;
<copy> DM124O2 + NO3 = DM124O2 + NO2 : KRO2NO3 ;
<9220> DM124O2 + NO3 = DM124O2 + NO2 : KRO2NO3*0.8 ;
<other> DM124O2 + NO3 = 2 DM124O2 + NO2 : KRO2NO3 ;
""")
    sid = catalog.import_file("mcm", path, release="3.3.1", mechanism="subset")
    hits = catalog.corrections(snapshot=sid, product="DM124O")
    assert [row["id"] for row in hits] == [sid + "/copy", sid + "/local"]
    for row in hits:
        option = row["correction_option"]
        assert "constants_mcm.f90" in option["issue"]
        assert "species_complete.tsv" in option["issue"]
        with pytest.raises(ValueError, match="Missing or changed"):
            catalog.selection(row["id"], correction=option["id"])


def test_rechecksummed_lock(sources, tmp_path):
    """Pin raw evidence, effective products, provenance and oxygen policy."""
    catalog, ids = sources
    path = tmp_path / "tampered.lock"
    for sid in ids:
        original = catalog.selection(
            sid + "/14551", correction="mcm-3.3.1-14551"
        )
        for keys, value in (
            (("reactions", 0, "kinetics", 0), 2e6),
            (("reactions", 0, "metadata", "rate_definitions", "KDEC"), "2E6"),
            (("reactions", 0, "metadata", "elements", "C626O", "H"), 10),
            (("snapshots", sid, "files", -1, "sha256"), "0" * 64),
            (("snapshots", sid, "count"), 16698.0),
            (("correction", "native_reaction", "orders", "gas:O2"), 1),
            (("correction", "version"), "2.0.0"),
            (("correction", "database_sha256"), "0" * 64),
            (("reservoir",), None),
            (("reactions",), original["reactions"] * 2),
            (("format",), store.LOCK_FORMAT),
            (("correction", "id"), "mcm-3.3.1-9220"),
        ):
            lock = deepcopy(original)
            node = lock
            for key in keys[:-1]:
                node = node[key]
            node[keys[-1]] = value
            del lock["sha256"]
            lock["sha256"] = store._fingerprint(lock)
            path.write_text(json.dumps(lock))
            with pytest.raises(ValueError):
                catalog.requirements(lock_path=path)


def test_default_lock(release, tmp_path):
    """Replay the pre-correction 1.0.0 selection without a catalog."""
    catalog, sid = release
    rid = sid + "/14551"
    path = tmp_path / "old.lock"
    catalog.export(rid, path, target="lock")
    assert json.loads(path.read_bytes())["sha256"] == (
        "38fb78e428f9acd776eac8437e3eed6f23413f7687e6bfdeed7cceef035def65"
    )
    offline = ChemistryCatalog(tmp_path / "missing", read_only=True)
    row = offline.requirements(lock_path=path)["channels"][rid]
    assert row["native_reaction"] is None
    assert "correction" not in row
    assert row["correction_option"]["id"] == "mcm-3.3.1-14551"


def test_direct_manifest_identity(release):
    """Recomputed IDs cannot legitimize impossible local import metadata."""
    catalog, sid = release
    lock = catalog.selection(sid + "/9220")
    snapshot = lock["snapshots"][sid]
    record = audit._source_record(lock["reactions"][0], snapshot)
    identity = {
        k: snapshot[k]
        for k in (
            "source",
            "mechanism",
            "release",
            "aerosol",
            "importer_version",
        )
    }
    files = [
        {"name": f["name"], "sha256": f["sha256"]} for f in snapshot["files"]
    ]

    def issue(**changes):
        fields = dict(identity, files=files) | changes
        key = f"mcm:{fields['mechanism']}@{store._fingerprint(fields)}"
        source = dict(record, snapshot=key, id=key + "/9220")
        manifest = dict(fields, count=snapshot["count"], RO2=snapshot["RO2"])
        return corrections.discovery(source, manifest)["correction_option"][
            "issue"
        ]

    assert not issue()
    assert not issue(files=snapshot["files"])
    assert issue(files=snapshot["files"], mechanism="other")
    assert "release 3.3.1" in issue(release="v3.3.1")
    assert "without --aerosol" in issue(aerosol="test")
    assert issue(files=files + [{"name": "z", "sha256": "0" * 64}])
    for invalid in ("", "a/b", "x/14551#mcm-3.3.1-14551@y", 42):
        assert issue(mechanism=invalid)
    assert issue(files=[files[0], files[2], files[1]])
    for invalid in ("", "../x", r"..\x", None, files[1]["name"]):
        assert issue(files=[dict(files[0], name=invalid), *files[1:]])


def test_recipe_records_offline(release):
    """Check formation and loss source pins from the archived importer fields."""
    catalog, sid = release
    snapshot = catalog.show(sid)
    manifest = {
        k: snapshot[k]
        for k in (
            "source",
            "mechanism",
            "release",
            "aerosol",
            "files",
            "importer_version",
            "RO2",
            "count",
        )
    }
    for label in _CASES | _LOSSES:
        (record,) = catalog.selection(f"{sid}/{label}")["reactions"]
        source = audit._source_record(record, snapshot)
        option = corrections.discovery(source, manifest)["correction_option"]
        assert option["issue"] == option.get("blocked_reason", "")
        assert option["equation"] == source["equation"]
        assert option["rate_definitions"] == source["metadata"].get(
            "rate_definitions", {}
        )
        if source["kinetics"]:
            source["kinetics"][0] *= 2
        else:
            source["metadata"]["elements"] = {}
        changed = corrections.discovery(source, manifest)["correction_option"]
        assert "unmodified" in changed["issue"]
        assert changed["issue"].endswith(option["issue"])


def test_stale_correction_manifest(tmp_path, monkeypatch):
    """Changing only provenance must also invalidate the sidecar."""
    original = corrections.database_bytes()
    pins = json.loads(original)
    pins["catalog_manifest_sha256"] = "0" * 64
    monkeypatch.setattr(
        corrections, "database_bytes", lambda: json.dumps(pins).encode()
    )
    with pytest.raises(ValueError, match="stale MCM"):
        builder.build(tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("product", ["B", "ETOMENO3_P1"])
def test_raw_label_is_not_a_correction(tmp_path, product):
    """A custom KPP label may look exactly like a corrected channel."""
    catalog = ChemistryCatalog(tmp_path / "local.db")
    source = tmp_path / "custom.eqn"
    label = "14551#mcm-3.3.1-14551@" + corrections.SHA256
    if product == "ETOMENO3_P1":
        label = "5850"
    source.write_text(
        f"#DEFVAR\nA = C;\n{product} = C;\n#EQUATIONS\n<{label}> A = {product} : 2.0;\n"
    )
    sid = catalog.import_file("mcm", source, release="1", mechanism="test")
    lock, native = tmp_path / "plain.lock", tmp_path / "plain.json"
    catalog.export(sid, lock, target="lock")
    catalog.export(sid, native)
    inputs = _inputs(14551)
    del inputs["accept_excess_oxygen"]
    inputs["columns"] = [
        dict(
            name=name,
            initial=dose,
            molar_mass_kg_per_mol=0.012011,
            saturation_ratio=0,
        )
        for name, dose in (("A", 1e-8), (product, 0))
    ]
    box = bind_closed_box(lock_path=lock, inputs=inputs)
    GasChemistry(box.bound)
    assert not box.bound.requires_excess_oxygen
    assert (
        not ReactionMechanism.load(native).bind(box.gas).requires_excess_oxygen
    )


@pytest.mark.parametrize("label", _FORMATIONS | _PERACIDS)
def test_species_replay(sources, tmp_path, label):
    """Replay only the explicit proposed identity with a matching mass."""
    catalog, ids = sources
    for sid in ids:
        rid = f"{sid}/{label}"
        key = f"mcm-3.3.1-{label}"
        path = tmp_path / "identity.lock"
        catalog.export(rid, path, target="lock", correction=key)
        edit = json.loads(path.read_bytes())["correction"]
        source = edit["species_change"]["source"]
        proposed = edit["species_change"]["proposed"]
        if label in _FORMATIONS:
            assert source["name"] == proposed["name"].removesuffix("_P1")
        else:
            assert (
                source["molar_mass_kg_per_mol"]
                == proposed["molar_mass_kg_per_mol"]
            )
        assert source["inchikey"] != proposed["inchikey"]
        assert edit["scope"].startswith("Only isolated formation")
        assert len(edit["competing_branches"]) == (
            2 if label in (7750, 13832) else 1
        )
        fractions = [edit["expression"], *edit["competing_branches"].values()]
        assert sum(float(x.split("*")[1]) for x in fractions) == pytest.approx(
            1
        )
        assert proposed["formula"] == _FORMULAS[proposed["name"]]
        assert edit["source_pins_sha256"] == corrections.SHA256
        inputs = _inputs(label)
        column = inputs["columns"][2]
        assert column["name"] == proposed["name"]
        assert column["molar_mass_kg_per_mol"] == pytest.approx(
            proposed["molar_mass_kg_per_mol"], rel=1e-14
        )
        original = deepcopy(inputs)
        original["columns"][2]["name"] = source["name"]
        with pytest.raises(BoxInputError, match="provide a gas column"):
            bind_closed_box(lock_path=path, inputs=original)
        wrong_masses = [source["york_mass_g_per_mol"] / 1000]
        if label in _FORMATIONS:
            wrong_masses.append(source["molar_mass_kg_per_mol"])
        for mass in wrong_masses:
            column["molar_mass_kg_per_mol"] = mass
            with pytest.raises(BoxInputError, match="expected molar mass"):
                bind_closed_box(lock_path=path, inputs=inputs)
        inputs = _inputs(label)
        inputs["columns"].append(dict(column, name=source["name"]))
        with pytest.raises(BoxInputError, match="cannot mix"):
            bind_closed_box(lock_path=path, inputs=inputs)
        box = bind_closed_box(lock_path=path, inputs=_inputs(label))
        solver = ChemistrySolver(rtol=1e-10, atol=1e-22)
        prescribed = ["O2"] if label in (7750, 7761, 13832) else []
        gas = GasChemistry(box.bound, solver, prescribed=prescribed)
        state = box.aerosol(2)
        gas.initialize_budget(state)
        dt = box.duration_s
        with pytest.raises(ValueError, match="isolated CPU"):
            CPUSimulation(
                state, gas | Dilution(DilutionStrategy(0.2)), time_step=dt
            )
        changed = box.aerosol(2)
        gas.initialize_budget(changed)
        index = list(changed.gas.name).index(proposed["name"])
        changed.gas.concentration[0, index] += 1e-13
        with pytest.raises(ValueError, match="changed outside chemistry"):
            CPUSimulation(changed, gas, time_step=dt)
        sim = CPUSimulation(state, gas, time_step=dt)
        sim.step(dt / 2)
        changed_checkpoint = sim.checkpoint()
        arrays = {spec.name: data for spec, data in changed_checkpoint.state[3]}
        arrays["gas_chemistry.extent_0"][0] *= 2
        with pytest.raises(BoxInputError, match="inventory"):
            CPUSimulation.resume(changed_checkpoint, gas)
        disk = tmp_path / "species.npz"
        save_cpu_checkpoint(sim.checkpoint(), disk)
        replay = bind_closed_box(lock_path=path, inputs=box.to_dict())
        fresh = GasChemistry(replay.bound, solver, prescribed=prescribed)
        restored = CPUSimulation.resume(load_cpu_checkpoint(disk), fresh)
        sim.step(dt)
        restored.step(dt)
        report = gas.report(sim.snapshot())
        assert report == fresh.report(restored.snapshot())
        assert report["channels"][rid]["extent_mol_m3"] == pytest.approx(
            2e-9, rel=2e-8, abs=0
        )
        if prescribed:
            assert report["species"]["O2"]["replacement"][
                "mol_m3"
            ] == pytest.approx(-2e-9, rel=2e-8, abs=0)


def test_species_usage(sources):
    """Cover every formation and loss, including atom-balanced photolysis."""
    catalog, ids = sources
    for sid in ids:
        losses = {}
        for label in _FORMATIONS | _NITROLACTONES:
            opt = catalog.show(f"{sid}/{label}")["correction_option"]
            name = opt["species_change"]["source"]["name"]
            uses = {
                row["id"] for row in catalog.search(snapshot=sid, species=name)
            }
            assert uses == {
                f"{sid}/{n}"
                for n in [label, *(r["label"] for r in opt["losses"])]
            }
            for row in opt["losses"]:
                losses[int(row["label"])] = row
                rid = sid + "/" + row["label"]
                diagnostic = catalog.show(rid)["correction_option"]
                delta, rate, reason = _LOSSES[int(row["label"])]
                assert diagnostic["formation_id"] == opt["id"]
                assert diagnostic["status"] == "Diagnostic loss"
                assert "effective_equation" not in diagnostic
                assert "proposed_products" not in diagnostic
                assert diagnostic["identity_only_atom_delta"] == delta
                assert diagnostic["expression"] == rate
                assert reason in diagnostic["issue"] == row["blocked_reason"]
                assert not catalog.requirements(rid)["channels"][rid][
                    "native_reaction"
                ]
                with pytest.raises(ValueError, match=reason):
                    catalog.selection(rid, correction=diagnostic["id"])
                with pytest.raises(ValueError, match="isolated"):
                    catalog.selection(
                        [f"{sid}/{label}", rid], correction=opt["id"]
                    )
        assert losses.keys() == _LOSSES.keys()


def test_species_maintained_targets(release, tmp_path):
    """Check both scheduled and fixed targets even if publication was edited."""
    catalog, sid = release
    path = tmp_path / "nitrate.lock"
    catalog.export(
        sid + "/5850", path, target="lock", correction="mcm-3.3.1-5850"
    )
    inputs = _inputs(5850)
    inputs["columns"].reverse()
    box = bind_closed_box(lock_path=path, inputs=inputs)
    dt = box.duration_s
    forcing = {
        "format": "particula.gas-targets/1",
        "units": "mol/m^3",
        "times_s": [0, dt],
        "targets": {
            "NO": dict(
                source="model",
                provenance="Synthetic",
                values=[1e-8, 2e-8],
                qc=[0, 0],
                interpolation="linear",
                max_gap_s=dt,
            )
        },
    }
    gas = GasChemistry(box.bound, prescribed=["ETOMEO2"], forcing=forcing)
    state = box.aerosol(1)
    gas.initialize_budget(state)
    owner = CPUSimulation(state, gas, time_step=dt)
    owner.step(dt)
    CPUSimulation.resume(owner.checkpoint(), gas)
    for name in ("NO", "ETOMEO2"):
        checkpoint = owner.checkpoint()
        i = box.gas.name.index(name)
        arrays = {spec.name: data for spec, data in checkpoint.state[3]}
        checkpoint.state[1].concentration[0, i] *= 2
        arrays["gas_chemistry.published"][0, i] *= 2
        with pytest.raises(BoxInputError, match=f"prescribed {name} differs"):
            CPUSimulation.resume(checkpoint, gas)


def test_species_direct_interleaving(release, tmp_path):
    """Direct execution must respect the same isolation as the pipeline."""
    catalog, sid = release
    path = tmp_path / "nitrate.lock"
    catalog.export(
        sid + "/5850", path, target="lock", correction="mcm-3.3.1-5850"
    )
    box = bind_closed_box(lock_path=path, inputs=_inputs(5850))
    gas = GasChemistry(box.bound, ChemistrySolver())
    state = box.aerosol(1)
    gas.initialize_budget(state)
    gas.execute(state, 5.0, time=0.0)
    Dilution(DilutionStrategy(0.1)).execute(state, 5.0)
    with pytest.raises(BoxInputError, match="changed outside chemistry"):
        gas.report(state)
    with pytest.raises(BoxInputError, match="changed outside chemistry"):
        gas.execute(state, 5.0, time=5.0)


def test_species_integrity(sources, tmp_path):
    """Reject modified identities, off-source records and detached bindings."""
    catalog, ids = sources
    path = tmp_path / "stale.lock"
    for sid in ids:
        original = catalog.selection(sid + "/5850", correction="mcm-3.3.1-5850")
        for keys, value in (
            (("reactions", 0, "metadata", "elements", "ETOMENO3", "O"), 4),
            (("reactions", 0, "kinetics", 0), 2.7e-12),
            (("snapshots", sid, "files", -1, "sha256"), "0" * 64),
            (
                ("correction", "species_change", "proposed", "smiles"),
                "CCOCN(=O)=O",
            ),
            (
                (
                    "correction",
                    "species_change",
                    "proposed",
                    "molar_mass_kg_per_mol",
                ),
                0.105093,
            ),
            (("correction", "database_sha256"), corrections.SHA256),
            (("correction", "losses"), []),
        ):
            lock = deepcopy(original)
            node = lock
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = value
            del lock["sha256"]
            lock["sha256"] = store._fingerprint(lock)
            path.write_text(json.dumps(lock))
            with pytest.raises(ValueError):
                catalog.requirements(lock_path=path)
        path.write_text(json.dumps(original))
        box = bind_closed_box(lock_path=path, inputs=_inputs(5850))
        bad = box.to_dict()
        bad["correction"]["species_change"]["source"]["formula"] = "C3H7NO4"
        with pytest.raises(BoxInputError, match="saved box"):
            bind_closed_box(lock_path=path, inputs=bad)
        for record in (None, json.dumps(bad)):
            with pytest.raises(ValueError):
                GasChemistry(
                    replace(box.bound, catalog_record=record), ChemistrySolver()
                )
        altered = box.bound.mechanism.to_dict()
        altered["reactions"][0]["id"] = " " + altered["reactions"][0]["id"]
        relabeled = replace(
            box.bound, mechanism=ReactionMechanism.from_dict(altered)
        )
        with pytest.raises(ValueError, match="locked reaction ID"):
            relabeled.kinetics(285)
        with pytest.raises(ValueError, match="locked reaction ID"):
            GasChemistry(relabeled, ChemistrySolver())
        mixed = box.bound.mechanism.to_dict()
        mixed["reactions"].append(dict(mixed["reactions"][0], id="other"))
        with pytest.raises(ValueError, match="isolated"):
            ReactionMechanism.from_dict(mixed)


@pytest.mark.parametrize("omit_mass", [False, True])
def test_stripped_species_binding(sources, tmp_path, omit_mass):
    """Relabeling must not carry source credit into an unrestricted run."""
    catalog, ids = sources
    path = tmp_path / "nitrate.lock"
    for sid in ids:
        rid = sid + "/5850"
        catalog.export(rid, path, target="lock", correction="mcm-3.3.1-5850")
        box = bind_closed_box(lock_path=path, inputs=_inputs(5850))
        native = box.bound.mechanism.to_dict()
        native["reactions"][0]["id"] = rid
        if omit_mass:
            del native["species"]["gas:ETOMENO3_P1"]["molar_mass_kg_per_mol"]
        mechanism = ReactionMechanism.from_dict(native)
        standalone = mechanism.bind(box.gas)
        assert not standalone.catalog_channels and not standalone.catalog_record
        standalone.kinetics(285)
        GasChemistry(standalone)
        record = box.to_dict()
        del record["species_selection"], record["correction"]
        stripped = json.dumps(record)
        del record["sha256"]
        record["mechanism_sha256"] = store._fingerprint(native)
        record["sha256"] = store._fingerprint(record)
        for saved in (None, stripped, json.dumps(record)):
            changed = replace(
                box.bound, mechanism=mechanism, catalog_record=saved
            )
            with pytest.raises(ValueError, match="bound record|saved box"):
                changed.kinetics(285)
            with pytest.raises(ValueError, match="bound record|saved box"):
                GasChemistry(changed, track_budget=True)


def test_catalog_binding_checksums(release, tmp_path):
    """Check the saved record and the compiled mechanism independently."""
    catalog, sid = release
    path = tmp_path / "product.lock"
    catalog.export(
        sid + "/9220", path, target="lock", correction="mcm-3.3.1-9220"
    )
    box = bind_closed_box(lock_path=path, inputs=_inputs(9220))
    record = box.to_dict()
    record["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="saved box"):
        GasChemistry(replace(box.bound, catalog_record=json.dumps(record)))
    native = box.bound.mechanism.to_dict()
    native["reactions"][0]["id"] = "other"
    with pytest.raises(ValueError, match="saved box"):
        GasChemistry(
            replace(box.bound, mechanism=ReactionMechanism.from_dict(native))
        )

    for changes in (
        dict(catalog_channels=("fake",)),
        # JSON would accept these rows unchanged, but they could then
        # be edited after the process has checked the catalog coefficient.
        dict(parameters=tuple(list(row) for row in box.bound.parameters)),
        dict(orders=list(box.bound.orders)),
        dict(stoichiometry=tuple(list(row) for row in box.bound.stoichiometry)),
        dict(parameters=((0.0, 0.0, 0.0, 1.0),)),
        dict(stoichiometry=(tuple(0 for _ in box.bound.indices),)),
        dict(indices=tuple(reversed(box.bound.indices))),
        dict(_catalog_fingerprint=None),
    ):
        changed = replace(box.bound, **changes)
        with pytest.raises(ValueError, match="saved box"):
            changed.kinetics(285)
        with pytest.raises(ValueError, match="saved box"):
            GasChemistry(changed, track_budget=True)
    # A relabeled product proposal with internally consistent box fields
    # still disagrees with the original preflight.
    record = box.to_dict()
    del record["sha256"], record["correction"], record["reservoir"]
    native["reactions"][0]["id"] = sid + "/9220"
    record["mechanism_sha256"] = store._fingerprint(native)
    record["sha256"] = store._fingerprint(record)
    with pytest.raises(ValueError, match="saved box"):
        GasChemistry(
            replace(
                box.bound,
                catalog_record=json.dumps(record),
                mechanism=ReactionMechanism.from_dict(native),
            )
        )


@pytest.mark.parametrize(
    "label,source,isomer,smiles,key",
    [
        (7750, "C5PACALD2", "C5PACALD1", "CC(=CC=O)C(=O)OO", "UTZOYJZISPOIDM"),
        (7761, "C5PACALD1", "C5PACALD2", "OOC(=O)C=C(C)C=O", "JLZDPUBRQDSTHL"),
    ],
)
def test_peracid_identity(
    sources, tmp_path, label, source, isomer, smiles, key
):
    """Preserve the methyl position without assigning an alkene geometry."""
    catalog, ids = sources
    path = tmp_path / "peracid.lock"
    for sid in ids:
        rid = f"{sid}/{label}"
        catalog.export(
            rid, path, target="lock", correction=f"mcm-3.3.1-{label}"
        )
        lock = json.loads(path.read_text())
        edit = lock["correction"]
        change = edit["species_change"]
        assert change["source"]["name"] == source
        assert change["geometry_specific_product"] == isomer
        assert change["proposed"]["smiles"] == smiles
        assert change["proposed"]["inchikey"] == key + "-UHFFFAOYSA-N"
        assert (
            edit["source_atom_delta"]
            == edit["identity_only_atom_delta"]
            == {"O": -2}
        )
        assert edit["oxygen_stoichiometry"] == 1 and edit["oxygen_order"] == 0
        assert edit["losses"] == []
        for name in (source, change["proposed"]["name"]):
            (hit,) = catalog.corrections(snapshot=sid, product=name)
            assert hit["id"] == rid
        inputs = _inputs(label)
        inputs["columns"].append(dict(inputs["columns"][2], name=isomer))
        with pytest.raises(BoxInputError, match="cannot mix"):
            bind_closed_box(lock_path=path, inputs=inputs)
        # A same-formula substitution can preserve every atom and mass check.
        change["proposed"]["smiles"] = change["source"]["smiles"]
        del lock["sha256"]
        lock["sha256"] = store._fingerprint(lock)
        path.write_text(json.dumps(lock))
        with pytest.raises(ValueError, match="pinned hypothesis"):
            catalog.requirements(lock_path=path)


def test_unassigned_branches(sources):
    """Leave other formations, isomer losses and the propyl conflict alone."""
    catalog, ids = sources
    for sid in ids:
        for label in (16372, 16396, 16379, 16403, 10271, 10631, 10626):
            rid = f"{sid}/{label}"
            row = catalog.show(rid)
            assert "correction_option" not in row
            if label in (10271, 10631, 10626):
                assert (
                    not row["native_reaction"] and "reservoir_option" not in row
                )
            with pytest.raises(ValueError, match="no matching"):
                catalog.selection(rid, correction=f"mcm-3.3.1-{label}")


def test_release_notice(release, monkeypatch, capsys):
    """Report bundled hypotheses on stderr and keep machine output intact."""
    catalog, sid = release
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(catalog.path))
    assets = catalog.path.parent / "assets"
    monkeypatch.setattr(
        bundle,
        "urlopen",
        lambda url, timeout: (assets / url.rsplit("/", 1)[1]).open("rb"),
    )
    args = ["chem", "fetch", "--catalog-version", "1.0.0"]
    main(args)
    result = capsys.readouterr()
    assert "corrections: 26. Diagnostic losses: 13." in result.err
    assert "None applied" in result.err and sid in result.err
    main([*args, "--json"])
    machine = capsys.readouterr()
    assert machine.err == ""
    assert json.loads(machine.out) == json.loads(result.out)


@pytest.mark.parametrize(
    "label,smiles,key",
    [
        (8296, "O=C1OCC(O[N+](=O)[O-])C1=O", "ZMDMQFWJCQSBMP"),
        (9894, "CCC1OC(=O)C(=O)C1O[N+](=O)[O-]", "QRZKMVLPZQBTCT"),
        (10248, "CCCC1OC(=O)C(=O)C1O[N+](=O)[O-]", "XFMZIOIOWOALLH"),
        (10596, "CC(C)C1OC(=O)C(=O)C1O[N+](=O)[O-]", "SCNYQSPHYVCCJT"),
    ],
)
def test_nitrolactone_identity(sources, tmp_path, label, smiles, key):
    """Pin the C4 nitrate even when an isomer has exactly the same mass."""
    catalog, ids = sources
    path = tmp_path / "lactone.lock"
    for sid in ids:
        rid = f"{sid}/{label}"
        option = f"mcm-3.3.1-{label}"
        catalog.export(rid, path, target="lock", correction=option)
        lock = json.loads(path.read_text())
        edit = lock["correction"]
        source = edit["species_change"]["source"]
        product = edit["species_change"]["proposed"]
        assert product["smiles"] == smiles
        assert product["inchikey"] == key + "-UHFFFAOYSA-N"
        assert (
            product["formula"]
            == source["formula"]
            == _FORMULAS[product["name"]]
        )
        assert product["name"] == source["name"] + "_P1"
        assert edit["expression"] == "KDEC*0.5"
        assert edit["competing_branches"] == {str(label - 1): "KDEC*0.5"}
        assert (
            edit["identity_only_atom_delta"]
            == edit["source_atom_delta"]
            == {"O": 2}
        )
        assert edit["oxygen_stoichiometry"] == -1 and edit["oxygen_order"] == 0
        (loss,) = edit["losses"]
        assert loss["source_atom_delta"] == {"O": -1}
        for name in (source["name"], product["name"]):
            (hit,) = catalog.corrections(snapshot=sid, product=name)
            assert hit["id"] == rid
        data = _inputs(label)
        column = data["columns"][-1]
        data["columns"].append(dict(column, name=source["name"]))
        with pytest.raises(BoxInputError, match="cannot mix"):
            bind_closed_box(lock_path=path, inputs=data)
        data["columns"].pop()
        column["name"] = {10248: "NIPBFUONE_P1", 10596: "NPBFUONE_P1"}.get(
            label, source["name"]
        )
        with pytest.raises(BoxInputError, match="provide a gas column"):
            bind_closed_box(lock_path=path, inputs=data)
        for policy in ({"close_oxygen": True}, {"reservoir": "O2"}):
            with pytest.raises(ValueError, match="correction"):
                catalog.selection(rid, correction=option, **policy)
        product["smiles"] = source["smiles"]
        del lock["sha256"]
        lock["sha256"] = store._fingerprint(lock)
        path.write_text(json.dumps(lock))
        with pytest.raises(ValueError, match="pinned hypothesis"):
            catalog.requirements(lock_path=path)


@pytest.mark.parametrize(
    "label,competitor,smiles,key",
    [
        (7773, 7774, "CC(=O)C(O)C([O])C1OC1C=O", "WHUADYUTHPRFBG"),
        (8072, 8071, "CC(=O)C(O)C([O])C1OC1(C)C=O", "ATVIZBXIFSWZSI"),
        (8478, 8477, "CC(=O)C(O)C([O])C1(C)OC1C=O", "MACNDQGCEZTHRQ"),
        (8767, 8766, "CC1(C=O)OC1(C)C([O])C(O)C=O", "ZOFVNPXJOUDKJE"),
        (9949, 9948, "CCC(=O)C(O)C([O])C1OC1C=O", "FKBSYEQVLYOJIB"),
        (10303, 10302, "CCCC(=O)C(O)C([O])C1OC1C=O", "RIBWKSAFJZLDET"),
        (10661, 10660, "CC(C)C(=O)C(O)C([O])C1OC1C=O", "NVGWQUJWMFJVCQ"),
        (10927, 10926, "CCC1(C=O)OC1(C)C([O])C(O)C=O", "OPNNFDFYUIUBCI"),
        (11157, 11156, "CCC(=O)C(O)C([O])C1OC1(C)C=O", "FMKDJIMKIGCIOZ"),
        (11373, 11372, "CCC(=O)C(O)C([O])C1(C)OC1C=O", "KVAXPESNZYTZDR"),
    ],
)
def test_epoxide_reactant(sources, tmp_path, label, competitor, smiles, key):
    """Require a separate radical dose even for equal-mass isomers."""
    catalog, ids = sources
    path = tmp_path / "epoxide.lock"
    for sid in ids:
        rid = f"{sid}/{label}"
        other = f"{sid}/{competitor}"
        option = f"mcm-3.3.1-{label}"
        catalog.export(rid, path, target="lock", correction=option)
        lock = json.loads(path.read_text())
        edit = lock["correction"]
        change = edit["species_change"]
        source, radical = change["source"], change["proposed"]
        assert change["role"] == "reactant"
        assert radical["smiles"] == smiles
        assert radical["inchikey"] == key + "-UHFFFAOYSA-N"
        assert source["inchikey"] != radical["inchikey"]
        assert (
            radical["formula"]
            == source["formula"]
            == _FORMULAS[radical["name"]]
        )
        assert radical["name"] == source["name"] + "_P1"
        assert edit["proposed_reactants"] == {radical["name"]: 1}
        assert edit["proposed_products"] == edit["products"]
        assert (
            edit["source_atom_delta"]
            == edit["identity_only_atom_delta"]
            == {"O": 2}
        )
        assert edit["oxygen_stoichiometry"] == -1 and edit["oxygen_order"] == 0
        assert edit["competing_branches"] == {
            str(competitor): edit["expression"]
        }
        assert edit["expression"] == (
            "KDEC*0.50" if label == 7773 else "KDEC*0.5"
        )
        assert "correction_option" not in catalog.show(other)
        if sid == ids[0]:
            control = catalog.selection(other, reservoir="O2")
            assert control["reactions"][0]["reactants"] == edit["reactants"]
            assert control["reactions"][0]["expression"] == edit["expression"]
            assert control["reservoir"]["stoichiometry"] == -1
        required = catalog.requirements(lock_path=path)["inputs"]
        assert {
            item["species"]
            for item in required
            if item["quantity"] == "initial concentration"
        } == {radical["name"], "O2", *edit["products"]}
        with pytest.raises(ValueError, match="no matching"):
            catalog.selection(other, correction=option)
        with pytest.raises(ValueError, match="isolated"):
            catalog.selection([rid, other], correction=option)
        data = _inputs(label)
        column = data["columns"][0]
        data["columns"].append(dict(column, name=source["name"]))
        with pytest.raises(BoxInputError, match="cannot mix"):
            bind_closed_box(lock_path=path, inputs=data)
        data["columns"].pop()
        for name in (source["name"], "RO2"):
            column["name"] = name
            with pytest.raises(BoxInputError, match="provide a gas column"):
                bind_closed_box(lock_path=path, inputs=data)
        edit["proposed_reactants"] = edit["reactants"]
        del lock["sha256"]
        lock["sha256"] = store._fingerprint(lock)
        path.write_text(json.dumps(lock))
        with pytest.raises(ValueError, match="pinned hypothesis"):
            catalog.requirements(lock_path=path)
