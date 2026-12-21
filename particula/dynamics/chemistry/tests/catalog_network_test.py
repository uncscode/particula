"""Small closed and buffered networks through the catalog and CPU process."""

import json
from copy import deepcopy

import numpy as np
import pytest
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.catalog import ChemistryCatalog, store
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.dynamics.chemistry.tests.budget_cases import simulation
from particula.gas import GasData
from scipy.linalg import expm


def _import(catalog, text, model="test", release="1"):
    source = catalog.path.with_name("source")
    source.write_text(text)
    return catalog.import_file("mcm", source, release=release, mechanism=model)


def _inputs(names, amounts, masses):
    return dict(
        format="particula.closed-gas-inputs/1",
        provenance="Synthetic gas network",
        temperature_K=300,
        pressure_Pa=95000,
        duration_s=3,
        units="mol/m^3",
        columns=[
            dict(
                name=name,
                initial=value,
                saturation_ratio=0,
                molar_mass_kg_per_mol=mass,
            )
            for name, value, mass in zip(names, amounts, masses, strict=True)
        ],
    )


@pytest.mark.parametrize(
    "labels,net,reactants,rates",
    [
        ("12", [[-1, 1, 0], [-1, 0, 1]], [0, 0], [0.4, 0.3]),
        (
            "134",
            [[-1, 1, 0, 0], [0, -1, 1, 0], [0, 0, -1, 1]],
            [0, 1, 2],
            [0.4, 0.2, 0.1],
        ),
        ("15", [[-1, 1], [-1, 1]], [0, 0], [0.4, 0.6]),
    ],
)
@pytest.mark.parametrize("volume,buffer", [(0.25, False), (3.0, True)])
def test_network_trajectory(
    tmp_path, labels, net, reactants, rates, volume, buffer
):
    """Integrate the independent linear concentration and extent system."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(
        catalog,
        "#DEFVAR\nA = H + O;\nB = H + O;\nC = H + O;\nD = H + O;\n"
        "#EQUATIONS\n<1> A = B : 0.4;\n<2> A = C : 0.3;\n"
        "<3> B = C : 0.2;\n<4> C = D : 0.1;\n<5> A = B : 0.6;\n",
    )
    ids = [sid + "/" + label for label in labels]
    n = len(net[0])
    names = "ABCD"[:n]
    initial = np.arange(n, 0, -1) * 1e-6
    # Top block advances the inventory. Bottom block integrates each
    # independent source flux, including both same-product branches.
    size = n + len(ids)
    law = np.eye(n)[reactants] * np.asarray(rates)[:, None]
    matrix = np.zeros((size, size))
    matrix[:n, :n] = np.transpose(net) @ law
    matrix[n:, :n] = law
    if buffer:
        matrix[1] = 0
    lock = tmp_path / "case.lock"
    path = tmp_path / "native.json"
    runs = []
    for reverse in (False, True):
        selected = [*reversed(ids), ids[0]] if reverse else ids
        catalog.export(selected, lock, target="lock")
        catalog.export([], path, lock_path=lock)
        sample = _inputs(names, initial.tolist(), [0.017007] * n)
        if reverse:
            sample["columns"].reverse()
        owner, gas = simulation(
            lock_path=lock,
            inputs=sample,
            volume_m3=volume,
            solver=ChemistrySolver(rtol=1e-10, atol=1e-20),
            prescribed=("B",) if buffer else (),
        )
        assert ReactionMechanism.load(path) == gas.bound.mechanism
        np.testing.assert_array_equal(gas.bound.stoichiometry, net)
        np.testing.assert_array_equal(gas.bound.orders, np.eye(n)[reactants])
        trajectory = []
        for time in (0.25, 1, 3):
            owner.step(time)
            report = gas.report(owner.snapshot())
            assert list(report["channels"]) == ids
            actual = [
                report["species"][name]["final"]["mol_m3"] for name in names
            ]
            actual += [report["channels"][rid]["extent_mol_m3"] for rid in ids]
            expected = expm(time * matrix)[:, :n] @ initial
            np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=1e-19)
            trajectory.append(actual)
            exchange = -(expected[n:] @ np.asarray(net)[:, 1]) if buffer else 0
            for name in names:
                replacement = report["species"][name]["replacement"]
                assert replacement["mol_m3"] == pytest.approx(
                    exchange if name == "B" else 0, rel=2e-8, abs=1e-19
                )
            for budget, weight in [
                (report["atoms_mol"]["H"], 1),
                (report["atoms_mol"]["O"], 1),
                (report["mass_kg"], 0.017007),
            ]:
                for basis, scale in (("per_box", volume), ("per_m3", 1)):
                    row = budget[basis]
                    assert row["external"] == pytest.approx(
                        exchange * scale * weight, rel=2e-8, abs=1e-21
                    )
                    assert abs(row["residual"]) <= row["initial"] * 1e-12
        runs.append((lock.read_bytes(), path.read_bytes(), trajectory))
    assert runs[0] == runs[1]


def _denied(catalog, ids, *reasons):
    lock = catalog.path.with_name("case.lock")
    dest = catalog.path.with_name("previous.json")
    dest.write_bytes(b"prior result")
    catalog.export(ids, lock, target="lock")
    before = lock.read_bytes()
    errors = []
    for selection, replay in ((ids, None), (ids[::-1], None), ([], lock)):
        with pytest.raises(ValueError) as error:
            catalog.export(selection, dest, lock_path=replay)
        errors.append(str(error.value))
    assert len(set(errors)) == 1
    with pytest.raises(IncompatibleBoxInputError) as failed:
        bind_closed_box(lock_path=lock, inputs={})
    for text in [*ids, *reasons]:
        assert text in errors[0] and text in str(failed.value)
    assert dest.read_bytes() == b"prior result" and lock.read_bytes() == before


def test_parallel_repeats_and_revisions(tmp_path):
    """An exact ID counts once, a repeated law under another ID needs review."""
    catalog = ChemistryCatalog(tmp_path / "db")
    text = "#EQUATIONS\n<1> O = O1D : 0.1;\n<2> O = O1D : 0.10;\n"
    first = _import(catalog, text)
    second = _import(catalog, "#EQUATIONS\n<1> O = O1D : 0.2;\n", release="2")
    ids = [first + "/1", first + "/2", second + "/1"]
    _denied(catalog, ids[:2], "repeated", "parallel")
    _denied(catalog, ids, "repeated", "revision", "overlapping")
    lock = catalog.selection([ids[0], ids[0]])
    assert lock == catalog.selection(ids[0])
    assert lock["sha256"] != catalog.selection(ids[-1])["sha256"]
    with pytest.raises(ValueError, match="boolean"):
        catalog.selection(ids, close_oxygen=1)


def test_alias_and_reservoir(tmp_path):
    """Two reviewed spellings share OH but distinct oxygen states stay apart."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(
        catalog,
        "#SETVAR\nO2;\n#EQUATIONS\n<1> HO + O = H + O2 : 1e-12;\n"
        "<2> OH + O1D = H + O2 : 2e-12;\n",
    )
    assert [c["kind"] for c in catalog.requirements(sid)["conflicts"]] == [
        "alias"
    ]
    lock = tmp_path / "alias.lock"
    catalog.export([sid], lock, target="lock")
    data = _inputs(
        ["OH", "O", "O1D", "H", "O2"],
        [1e-6] * 5,
        [0.017007, 0.015999, 0.015999, 0.001008, 0.031998],
    )
    box = bind_closed_box(lock_path=lock, inputs=data)
    assert len(box.to_dict()["species_map"]["gas:OH"]["channels"]) == 2
    assert len(box.bound.indices) == 5
    second = _import(
        catalog,
        "#SETVAR\nO2;\n#EQUATIONS\n<2> OH + O1D = H + O2 : 2e-12;\n",
        model="other",
    )
    cross = tmp_path / "cross.lock"
    ids = [sid + "/1", second + "/2"]
    catalog.export(ids, cross, target="lock")
    shared = bind_closed_box(lock_path=cross, inputs=data)
    assert shared.to_dict()["species_map"]["gas:OH"]["channels"] == sorted(ids)
    original = box.gas.concentration.copy()
    forcing = dict(
        format="particula.gas-targets/1",
        units="mol/m^3",
        times_s=[0, 3],
        targets={
            "OH": dict(
                source="model",
                provenance="synthetic ramp",
                interpolation="linear",
                max_gap_s=3,
                values=[1e-6, 2e-6],
                qc=[0, 0],
            )
        },
    )
    GasChemistry(box.bound, forcing=forcing)
    with pytest.raises(
        IncompatibleBoxInputError, match="duplicate reservoir"
    ) as error:
        GasChemistry(box.bound, prescribed=["OH"], forcing=forcing)
    assert all(rid in str(error.value) for rid in box.bound.catalog_channels)
    with pytest.raises(ValueError, match="same gas column"):
        box.bound.mechanism.bind(box.gas, {"gas:O1D": "O"})
    np.testing.assert_array_equal(original, box.gas.concentration)
    bad = _import(
        catalog, "#DEFVAR\nHO = O;\n#EQUATIONS\n<3> HO + O = H + O2 : 1e-12;\n"
    )
    _denied(
        catalog, [sid + "/2", bad + "/3"], "molecular identities", "composition"
    )


def test_conflicts_survive_independent_denials(tmp_path):
    """An unsupported rate must not mask conflicting owners and compositions."""
    catalog = ChemistryCatalog(tmp_path / "db")
    first = _import(catalog, "#DEFVAR\nX = O;\n#EQUATIONS\n<1> X = O : 1;\n")
    second = _import(
        catalog,
        "#DEFVAR\nX = H;\n#DEFFIX\nO = O;\n"
        "#EQUATIONS\n<2> X = H : 2;\n<3> O = O1D : UNKNOWN;\n",
    )
    ids = [first + "/1", second + "/2", second + "/3"]
    _denied(catalog, ids, "ownership", "composition", "source rate")
    assert catalog.requirements(ids) == catalog.requirements(ids[::-1])


def test_balance_with_unmapped_catalyst_composition(tmp_path):
    """A cancelling modifier cannot hide an element substitution."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(catalog, "#EQUATIONS\n<1> O = O1D : 1;\n<2> O1D = O : 1;\n")
    path = tmp_path / "valid.json"
    catalog.export([sid], path)
    raw = json.loads(path.read_bytes())
    raw["species"]["gas:O1D"]["elements"] = {"H": 1}
    raw["species"]["gas:X"] = {}
    for row in raw["reactions"]:
        row["orders"]["gas:X"] = 0
        row["reactants"]["gas:X"] = row["products"]["gas:X"] = 1
    before = deepcopy(raw)
    gas = GasData(
        ["O", "O1D", "X"], np.ones(3), np.zeros((1, 3)), np.zeros(3, bool)
    )
    with pytest.raises(ValueError, match="elemental imbalance") as error:
        ReactionMechanism(raw).bind(gas)
    assert all(row["id"] in str(error.value) for row in raw["reactions"])
    assert raw == before


@pytest.mark.parametrize("equation", ["HO + OH = H2O2", "HO = OH"])
def test_alias_collision(tmp_path, equation):
    """Do not invent a double reactant or erase a net transformation."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(catalog, f"#EQUATIONS\n<1> {equation} : 1e-12;\n")
    _denied(catalog, [sid + "/1"], "multiple aliases")


def test_complementary_snapshots(tmp_path):
    """Nonoverlapping branches need no precedence between source snapshots."""
    catalog = ChemistryCatalog(tmp_path / "db")
    first = _import(catalog, "#EQUATIONS\n<1> O = O1D : 1;\n")
    other = _import(catalog, "#EQUATIONS\n<2> O1D = O : 2;\n")
    ids = [first + "/1", other + "/2"]
    path = tmp_path / "case.lock"
    catalog.export(ids, path, target="lock")
    before = path.read_bytes()
    catalog.export(ids[::-1], path, target="lock")
    assert path.read_bytes() == before
    data = _inputs(["O1D", "O"], [0, 1e-6], [0.015999] * 2)
    box = bind_closed_box(lock_path=path, inputs=data)
    assert list(box.bound.catalog_channels) == sorted(ids)
    assert [r.name for r in box.bound.mechanism.reactions] == sorted(ids)


@pytest.mark.parametrize("other", ["X", "Y"])
def test_local_identity(tmp_path, other):
    """Equal composition and a local spelling cannot identify an isomer."""
    catalog = ChemistryCatalog(tmp_path / "db")
    first = _import(
        catalog,
        "#DEFVAR\nA = C + 2O + 2H;\nX = C + 2O + 2H;\n"
        "#EQUATIONS\n<1> A = X : 1;\n",
        model="A",
    )
    second = _import(
        catalog,
        f"#DEFVAR\n{other} = C + 2O + 2H;\nB = C + 2O + 2H;\n"
        f"#EQUATIONS\n<2> {other} = B : 2;\n",
        model="B",
    )
    ids = [first + "/1", second + "/2"]
    report = catalog.requirements(ids)
    assert report == catalog.requirements(ids[::-1])
    path = tmp_path / "case.lock"
    catalog.export(ids[::-1], path, target="lock")
    assert catalog.requirements(lock_path=path) == report
    names = "AXB" if other == "X" else "AXYB"
    data = _inputs(names, [1e-6] * len(names), [0.046025] * len(names))
    if other == "Y":
        catalog.export(ids, tmp_path / "native.json")
        box = bind_closed_box(lock_path=path, inputs=data)
        assert len(box.bound.indices) == 4
        return
    before = deepcopy(data), path.read_bytes()
    with pytest.raises(IncompatibleBoxInputError, match="identity X") as error:
        bind_closed_box(lock_path=path, inputs=data)
    assert all(rid in str(error.value) for rid in ids)
    assert (data, path.read_bytes()) == before
    _denied(catalog, ids, "identity X", "rename")
    assert "X" in report["network_issue"]
    (conflict,) = report["source_conflicts"]
    assert conflict["kind"] == "identity" and conflict["species"] == "X"
    assert conflict["channels"] == sorted(ids)
    assert [a["value"] for a in conflict["alternatives"]] == sorted(
        [first, second]
    )


@pytest.mark.parametrize("fixed, term", [("HO", "OH"), ("OH", "HO")])
def test_fixed_alias_ownership(tmp_path, fixed, term):
    """A reviewed alias cannot turn a fixed reservoir into an evolving gas."""
    catalog = ChemistryCatalog(tmp_path / "db")
    first = _import(
        catalog,
        f"#DEFFIX\n{fixed} = H + O;\n#SETVAR\nO2;\n"
        f"#EQUATIONS\n<1> {term} + O = H + O2 : 1e-12;\n",
    )
    second = _import(
        catalog, "#SETVAR\nO2;\n#EQUATIONS\n<2> H + O2 = OH + O1D : 2e-12;\n"
    )
    ids = [first + "/1", second + "/2"]
    report = catalog.requirements(ids)
    assert report == catalog.requirements(ids[::-1])
    row = report["channels"][ids[0]]
    assert fixed in row["metadata"]["fixed_species"]
    assert term in row["reactants"] and term in row["fixed"]
    assert {
        item["quantity"]
        for item in report["inputs"]
        if ids[0] in item["channels"] and item["species"] in {"OH", "HO"}
    } == {"reservoir concentration", "reservoir exchange"}
    (conflict,) = [c for c in report["conflicts"] if c["kind"] == "ownership"]
    assert conflict["channels"] == sorted(ids) and conflict["species"] == "OH"
    _denied(catalog, ids, "ownership OH", "prescribed reservoir")


def test_camx_rate_equivalence(tmp_path):
    """A zero temperature exponent makes only the reference inert."""
    catalog = ChemistryCatalog(tmp_path / "db")
    deck = tmp_path / "deck"
    listing = tmp_path / "mech"
    deck.write_text(
        "Description | molecular units\nNum Reactions | 7\n"
        "Reaction Records\nRxn Typ Order\n"
        "1 1 1 0.1\n2 3 1 0.1 0.0 0.0 298.0\n"
        "3 3 1 0.1 0.0 1.0 298.0\n4 3 1 0.1 0.0 1.0 300.0\n"
        "5 1 1 0.10000000000000002\n"
        "6 3 1 0.1 100.0 0 300\n7 3 1 0.1 100.0 0 298\n"
    )
    listing.write_text("".join(f"{i} O = 1 O1D\n" for i in range(1, 8)))
    sid = catalog.import_file(
        "camx", deck, release="1", mechanism="test", companions=[listing]
    )
    ids = [f"{sid}/{i}" for i in range(1, 8)]
    _denied(catalog, ids[:2], "repeated")
    _denied(catalog, ids[-2:], "repeated")
    selected = [ids[0], *ids[2:6]]
    path = tmp_path / "distinct.json"
    catalog.export(selected, path)
    rates = [row["rate"] for row in json.loads(path.read_bytes())["reactions"]]
    assert rates[0]["A"] != rates[3]["A"]
    assert rates[1]["T_ref_K"] == 298 and rates[2]["T_ref_K"] == 300
    assert rates[1]["b"] == rates[2]["b"] == 1
    assert rates[-1]["Ea_J_per_mol"] != 0
    report = catalog.requirements(ids[:2])
    assert [
        row["native_reaction"]["rate"]["T_ref_K"]
        for row in report["channels"].values()
    ] == [300, 298]


def test_constant_and_arrhenius_lock(tmp_path):
    """A stored constant can duplicate a converted zero-exponent law."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(
        catalog, "#EQUATIONS\n<1> O = O1D : 0.1;\n<2> O = O1D : 0.1;\n"
    )
    path = tmp_path / "constant.lock"
    native = tmp_path / "native.json"
    catalog.export([sid + "/1"], native)
    mechanism = json.loads(native.read_bytes())
    rate = mechanism["reactions"][0]["rate"]
    mechanism["reactions"][0]["rate"] = dict(
        type="constant", k=rate["A"], units=rate["units"]
    )
    # Exercise a synthetic stored law without changing the release catalog.
    lock = catalog.selection(sid)
    del lock["sha256"]
    lock["format"] = store.NATIVE_LOCK_FORMAT
    lock["snapshots"][sid]["source_snapshot"] = sid
    lock["reactions"][0].update(
        source_id=sid + "/1",
        native_issue="",
        requires_closed_oxygen=False,
        mechanism=mechanism,
    )
    path.write_text(json.dumps(dict(lock, sha256=store._fingerprint(lock))))
    before = path.read_bytes(), native.read_bytes()
    with pytest.raises(ValueError, match="repeated") as error:
        catalog.export([], native, lock_path=path)
    assert all(row["id"] in str(error.value) for row in lock["reactions"])
    with pytest.raises(IncompatibleBoxInputError, match="repeated"):
        bind_closed_box(lock_path=path, inputs={})
    assert before == (path.read_bytes(), native.read_bytes())
