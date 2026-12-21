"""Small closed and buffered networks through the catalog and CPU process."""

import json
from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.catalog import ChemistryCatalog, store
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.catalog.native import native_mechanism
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


def _stored_lock(catalog, ids, native):
    """Store isolated native payloads in a synthetic selection."""
    lock = catalog.selection(ids)
    del lock["sha256"]
    lock["format"] = store.NATIVE_LOCK_FORMAT
    for row in lock["reactions"]:
        sid = row["snapshot"]
        lock["snapshots"][sid]["source_snapshot"] = sid
        catalog.export([row["id"]], native)
        row.update(
            source_id=row["id"],
            native_issue="",
            requires_closed_oxygen=False,
            mechanism=json.loads(native.read_bytes()),
        )
    return lock


def _write_lock(path, lock):
    path.write_text(json.dumps(dict(lock, sha256=store._fingerprint(lock))))


def _reject_lock(catalog, path, native, ids, reason):
    before = path.read_bytes(), native.read_bytes()
    with pytest.raises(ValueError, match=reason) as error:
        catalog.export([], native, lock_path=path)
    with pytest.raises(IncompatibleBoxInputError, match=reason) as failed:
        bind_closed_box(lock_path=path, inputs={})
    for rid in ids:
        assert rid in str(error.value) and rid in str(failed.value)
    assert before == (path.read_bytes(), native.read_bytes())


@pytest.mark.parametrize("field", ["A", "k", "b", "Ea_J_per_mol", "T_ref_K"])
@pytest.mark.parametrize("step", [1, 2])
def test_native_precision(tmp_path, field, step):
    """Compare parsed binary64 rates while retaining original JSON integers."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(
        catalog, "#EQUATIONS\n<1> O = O1D : 0.1;\n<2> O = O1D : 0.2;\n"
    )
    path = tmp_path / "numeric.lock"
    native = tmp_path / "native.json"
    ids = [sid + "/1", sid + "/2"]
    lock = _stored_lock(catalog, ids, native)
    values = [2**53, 2**53 + step]
    for row, value in zip(lock["reactions"], values, strict=True):
        reaction = row["mechanism"]["reactions"][0]
        if field == "k":
            reaction["rate"] = dict(type="constant", units="1/s", k=value)
        else:
            rate = reaction["rate"]
            rate.update(A=1, b=int(field == "T_ref_K"), T_ref_K=300)
            rate[field] = value
    _write_lock(path, lock)
    before = path.read_bytes()
    report = catalog.requirements(lock_path=path)
    assert [
        row["native_reaction"]["rate"][field]
        for row in report["channels"].values()
    ] == values
    if step == 1:
        assert report["source_conflicts"] == [
            dict(kind="repeated", channels=ids)
        ]
        _reject_lock(catalog, path, native, ids, "repeated")
    else:
        assert not report["source_conflicts"]
        catalog.export([], native, lock_path=path)
        rates = json.loads(native.read_bytes())["reactions"]
        assert [r["rate"][field] for r in rates] == values
        if field in {"A", "k"}:
            data = _inputs(["O", "O1D"], [1e-6, 0], [0.015999] * 2)
            box = bind_closed_box(lock_path=path, inputs=data)
            assert box.bound.kinetics(300).coefficients.tolist() == values
    assert path.read_bytes() == before


@pytest.mark.parametrize("b, energy, reference", [(2, 300, 300), (2048, 0, 1)])
def test_zero_prefactor(tmp_path, b, energy, reference):
    """A zero duplicate still needs a numerically evaluable isolated law."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(
        catalog, "#EQUATIONS\n<1> O = O1D : 0.1;\n<2> O = O1D : 0.2;\n"
    )
    ids = [sid + "/1", sid + "/2"]
    path = tmp_path / "zero.lock"
    native = tmp_path / "native.json"
    lock = _stored_lock(catalog, ids, native)
    first, second = lock["reactions"]
    first["mechanism"]["reactions"][0]["rate"] = dict(
        type="constant", k=0, units="1/s"
    )
    second["mechanism"]["reactions"][0]["rate"].update(
        A=0, b=b, Ea_J_per_mol=energy, T_ref_K=reference
    )
    for row in lock["reactions"]:
        _write_lock(path, dict(lock, reactions=[row]))
        report = catalog.requirements(lock_path=path)
        stored = row["mechanism"]["reactions"][0]
        assert report["channels"][row["id"]]["native_reaction"] == stored
    if b == 2048:
        data = _inputs(["O", "O1D"], [1e-6, 0], [0.015999] * 2)
        with pytest.raises(IncompatibleBoxInputError, match="overflow"):
            bind_closed_box(lock_path=path, inputs=data)
    _write_lock(path, lock)
    _reject_lock(catalog, path, native, ids, "repeated")


def test_constant_and_arrhenius_lock(tmp_path):
    """A stored constant can duplicate a converted zero-exponent law."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(
        catalog, "#EQUATIONS\n<1> O = O1D : 0.1;\n<2> O = O1D : 0.1;\n"
    )
    path = tmp_path / "constant.lock"
    native = tmp_path / "native.json"
    lock = _stored_lock(catalog, [sid + "/1"], native)
    lock["reactions"].append(catalog.selection(sid + "/2")["reactions"][0])
    reaction = lock["reactions"][0]["mechanism"]["reactions"][0]
    rate = reaction["rate"]
    reaction["rate"] = dict(type="constant", k=rate["A"], units=rate["units"])
    _write_lock(path, lock)
    inputs = catalog.requirements(lock_path=path)["inputs"]
    parameters = {
        item["quantity"]: (item["units"], item["channels"])
        for item in inputs
        if item["evidence"] == "native_reaction.rate"
    }
    assert parameters == {
        "k": ("1/s", [sid + "/1"]),
        "A": ("1/s", [sid + "/2"]),
        "b": ("1", [sid + "/2"]),
        "Ea_J_per_mol": ("J/mol", [sid + "/2"]),
        "T_ref_K": ("K", [sid + "/2"]),
    }
    (coefficient,) = [i for i in inputs if i["quantity"] == "rate coefficient"]
    assert coefficient["channels"] == [sid + "/1", sid + "/2"]
    assert coefficient["units"] == "1/s"
    _reject_lock(catalog, path, native, [sid + "/1", sid + "/2"], "repeated")


@pytest.mark.parametrize(
    "b, first, second, repeated",
    [
        (1, (1, 256), (2, 512), True),
        (-1, (1, 256), (0.5, 512), True),
        (3, (8, 256), (27, 384), True),
        (0.5, (1, 256), (1.5, 576), True),
        (-1.5, (27, 256), (8, 576), True),
        (1, (1, 256), (2.0000000000000004, 512), False),
        (0.5, (1, 256), (1.5, 576.0000000000001), False),
        (1024, (2.0**-1024, 1), (1, 2), True),
        (1024, (2.0**-1024, 1), (3, 2), False),
        (1 / 1024, (1, 2.0**-1024), (2, 1), True),
        (1e308, (1, 255), (2, 511), False),
        (5e-324, (1, 255), (1, 511), False),
    ],
)
def test_compensating_reference(tmp_path, b, first, second, repeated):
    """Check exact equality for all T without evaluating extreme powers."""
    catalog = ChemistryCatalog(tmp_path / "db")
    deck = tmp_path / "deck"
    listing = tmp_path / "mech"
    deck.write_text(
        "Description | molecular units\nNum Reactions | 2\n"
        "Reaction Records\nRxn Typ Order\n"
        f"1 3 1 {first[0]} 0.0 {b} {first[1]}\n"
        f"2 3 1 {second[0]} 0.0 {b} {second[1]}\n"
    )
    listing.write_text("1 O = 1 O1D\n2 O = 1 O1D\n")
    sid = catalog.import_file(
        "camx", deck, release="1", mechanism="test", companions=[listing]
    )
    ids = [sid + "/1", sid + "/2"]
    report = catalog.requirements(ids)
    assert report == catalog.requirements(ids[::-1])
    dest = tmp_path / "native.json"
    rates = []
    for rid, (a, reference) in zip(ids, (first, second), strict=True):
        catalog.export([rid], dest)
        rate = json.loads(dest.read_bytes())["reactions"][0]["rate"]
        assert (rate["A"], rate["b"], rate["T_ref_K"]) == (a, b, reference)
        rates.append(rate)
        if b == 1 and repeated:
            lock = tmp_path / "single.lock"
            catalog.export([rid], lock, target="lock")
            data = _inputs(["O", "O1D"], [1e-6, 0], [0.015999] * 2)
            box = bind_closed_box(lock_path=lock, inputs=data)
            assert box.bound.kinetics(300).coefficients[0] == 1.171875
    if repeated:
        _denied(catalog, ids, "repeated")
        assert report["source_conflicts"] == [
            {"kind": "repeated", "channels": ids}
        ]
    else:
        assert not report["source_conflicts"]
        catalog.export(ids[::-1], dest)
        rows = json.loads(dest.read_bytes())["reactions"]
        assert [row["rate"] for row in rows] == rates


@pytest.mark.parametrize("fixed, term", [("HO", "OH"), ("OH", "HO")])
@pytest.mark.parametrize("prefix", ["C_", ""])
def test_fixed_modifier_alias(tmp_path, fixed, term, prefix):
    """A rate-only reservoir has an owner but no listed material exchange."""
    catalog = ChemistryCatalog(tmp_path / "db")
    first = _import(
        catalog,
        f"#DEFFIX\n{fixed} = H + O;\n#EQUATIONS\n"
        f"<1> O = O1D : 0.4*{prefix}{term};\n",
    )
    second = _import(
        catalog, "#SETVAR\nO2;\n#EQUATIONS\n<2> OH + O = H + O2 : 1;\n"
    )
    ids = [first + "/1", second + "/2"]
    report = catalog.requirements(ids)
    row = report["channels"][ids[0]]
    assert fixed in row["metadata"]["fixed_species"]
    assert row["concentration_references"] == ([f"C_{term}"] if prefix else [])
    assert row["fixed"] == ([] if prefix else [term])
    assert {
        item["quantity"]
        for item in report["inputs"]
        if ids[0] in item["channels"] and item["species"] in {"OH", "HO"}
    } == {"kinetic modifier" if prefix else "reservoir concentration"}
    (conflict,) = [c for c in report["conflicts"] if c["kind"] == "ownership"]
    assert conflict["species"] == "OH" and conflict["channels"] == sorted(ids)
    _denied(catalog, ids, "ownership OH", "source rate")


def test_mcm_pool_token_case(tmp_path):
    """Pool references share MCM's case policy without folding member names."""
    catalog = ChemistryCatalog(tmp_path / "db")
    first = _import(
        catalog, "ro2 = C(ind_HO2)\n#EQUATIONS\n<1> O = O1D : 0.4*ro2;\n"
    )
    second = _import(
        catalog, "RO2 = C(ind_CH3O2)\n#EQUATIONS\n<2> O1D = O : 0.2*RO2;\n"
    )
    ids = [first + "/1", second + "/2"]
    report = catalog.requirements(ids)
    assert report["snapshots"][first]["RO2"] == ["HO2"]
    assert report["snapshots"][second]["RO2"] == ["CH3O2"]
    assert "ro2" in report["channels"][ids[0]]["raw_expression"]
    (pool,) = [i for i in report["inputs"] if i["quantity"] == "RO2 pool"]
    assert pool["channels"] == sorted(ids) and pool["status"] == "required"
    (conflict,) = report["source_conflicts"]
    assert conflict["kind"] == "RO2" and conflict["channels"] == sorted(ids)
    _denied(catalog, ids, "single snapshot pool")


@pytest.mark.parametrize(
    "elements",
    [
        {},
        {"X": {}},
        {"X": None},
        {"X": [1]},
        {"X": {"O": "1"}},
        {"X": {"O": -1}},
        {"X": {"O": True}},
        {"X": {"O": 1.5}},
        {"X": {"O": [1]}},
        {"X": {"": 1}},
    ],
)
def test_unknown_product(tmp_path, elements):
    """A recomputed lock fingerprint cannot give an extra product zero atoms."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(catalog, "#EQUATIONS\n<1> O = O1D : 1;\n")
    native = tmp_path / "native.json"
    catalog.export([sid], native)
    lock = catalog.selection(sid)
    del lock["sha256"]
    (row,) = lock["reactions"]
    row["products"]["X"] = 1
    row["metadata"]["elements"] = elements
    path = tmp_path / "unknown.lock"
    _write_lock(path, lock)
    report = catalog.requirements(lock_path=path)
    channel = report["channels"][row["id"]]
    assert channel["unknown"] == ["X"] and channel["source_atom_delta"] is None
    _reject_lock(
        catalog, path, native, [row["id"]], "unmapped molecular identity X"
    )


@pytest.mark.parametrize("elements", [None, [], 1, "O"])
def test_invalid_element_map(tmp_path, elements):
    """The elements field is optional, but any declaration must be a map."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(catalog, "#EQUATIONS\n<1> O = O1D : 0.1;\n")
    rid = sid + "/1"
    lock = catalog.selection(rid)
    del lock["sha256"]
    meta = lock["reactions"][0]["metadata"]
    meta.pop("elements", None)
    path = tmp_path / "composition.lock"
    native = tmp_path / "native.json"
    _write_lock(path, lock)
    catalog.export([], native, lock_path=path)
    meta["elements"] = elements
    _write_lock(path, lock)
    _reject_lock(catalog, path, native, [rid], "metadata.elements")


def test_zero_atom_declaration(tmp_path):
    """A term with no atoms cannot support an elemental balance."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(
        catalog, "#DEFVAR\nX = 0O;\n#EQUATIONS\n<1> O = O1D + X : 1;\n"
    )
    rid = sid + "/1"
    channel = catalog.requirements(rid)["channels"][rid]
    assert channel["metadata"]["elements"]["X"] == {"O": 0}
    assert channel["unknown"] == ["X"]
    assert channel["source_atom_delta"] is None
    _denied(catalog, [rid], "unmapped molecular identity X")


def _bimolecular_pair(catalog, second, *, first=0.002685546875):
    deck = catalog.path.with_name("deck")
    listing = catalog.path.with_name("mech")
    deck.write_text(
        "Description | molecular units\nNum Reactions | 2\n"
        "Reaction Records\nRxn Typ Order\n"
        f"1 3 2 {first} 0 1 256\n"
        f"2 3 2 {second} 0 1 768\n"
    )
    listing.write_text("1 NO O3 = 1 NO2 1 O2\n2 NO O3 = 1 NO2 1 O2\n")
    sid = catalog.import_file(
        "camx", deck, release="1", mechanism="test", companions=[listing]
    )
    return [sid + "/1", sid + "/2"]


@pytest.mark.parametrize("duplicate", [True, False])
def test_bimolecular_source_laws(tmp_path, duplicate):
    """SI rounding can obscure exact equality in molecular units."""
    catalog = ChemistryCatalog(tmp_path / "db")
    second = 0.008056640625 if duplicate else 0.008056640625000002
    ids = _bimolecular_pair(catalog, second)
    report = catalog.requirements(ids)
    assert catalog.requirements(ids[::-1]) == report
    data = _inputs(
        ["NO", "O3", "NO2", "O2"],
        [1e-6, 1e-6, 0, 0],
        [0.030006, 0.047997, 0.046005, 0.031998],
    )
    a1 = 1617274129882812.5
    a2 = 4851822389648438.0 if duplicate else 4851822389648439.0
    assert Fraction(a1) / 256 != Fraction(a2) / 768
    ratios = []
    rates = []
    native = tmp_path / "native.json"
    for rid, a, ref in zip(ids, (a1, a2), (256, 768), strict=True):
        model = report["channels"][rid]["raw_rate_model"]
        ratios.append(Fraction(model["A"]) / model["Tref"])
        lock = tmp_path / f"single-{ref}.lock"
        catalog.export([rid], lock, target="lock")
        catalog.export([], native, lock_path=lock)
        rate = json.loads(native.read_bytes())["reactions"][0]["rate"]
        assert (rate["A"], rate["T_ref_K"], rate["b"]) == (a, ref, 1)
        assert rate["units"] == "m^3/mol/s"
        box = bind_closed_box(lock_path=lock, inputs=data)
        assert box.bound.kinetics(ref).coefficients[0] == a
        rates.append(rate)
    assert ratios[0] == Fraction(11, 1048576)
    assert (ratios[1] == ratios[0]) == duplicate
    if duplicate:
        _denied(catalog, ids, "repeated")
        assert report["source_conflicts"] == [
            {"kind": "repeated", "channels": ids}
        ]
        return
    assert not report["source_conflicts"]
    lock = tmp_path / "distinct.lock"
    for order in (ids, ids[::-1]):
        catalog.export(order, lock, target="lock")
        catalog.export(order, native)
        rows = json.loads(native.read_bytes())["reactions"]
        assert [row["rate"] for row in rows] == rates
        box = bind_closed_box(lock_path=lock, inputs=data)
        assert box.bound.kinetics(768).coefficients.tolist() == [a1 * 3, a2]


@pytest.mark.parametrize(
    "stored, duplicate",
    [
        (9703644779296876.0, True),
        (9703644779296877, True),
        (9703644779296878, False),
    ],
)
def test_stored_bimolecular(tmp_path, stored, duplicate):
    """Verify source conversion at the precision used by the native solver."""
    catalog = ChemistryCatalog(tmp_path / "db")
    ids = _bimolecular_pair(catalog, 0.01611328125, first=0.00537109375)
    path = tmp_path / "stored.lock"
    native = tmp_path / "native.json"
    for order in (ids, ids[::-1]):
        lock = _stored_lock(catalog, order, native)
        first, second = lock["reactions"]
        for row in (first, second):
            a, _, _, ref = row["kinetics"]
            assert Fraction(a) / ref == Fraction(11, 524288)
        rate = second["mechanism"]["reactions"][0]["rate"]
        assert rate["A"] == 9703644779296876.0
        rate["A"] = stored
        _write_lock(path, lock)
        before = path.read_bytes()
        report = catalog.requirements(lock_path=path)
        channel = report["channels"][ids[1]]
        assert channel["native_reaction"]["rate"]["A"] == stored
        assert channel["raw_rate_model"] == second["rate_model"]
        if duplicate:
            assert report["source_conflicts"] == [
                dict(kind="repeated", channels=ids)
            ]
            _reject_lock(catalog, path, native, ids, "repeated")
        else:
            # This native value differs by one float. Its source tuple is stale.
            assert not report["source_conflicts"]
            catalog.export([], native, lock_path=path)
            rates = json.loads(native.read_bytes())["reactions"]
            assert rates[1]["rate"]["A"] == stored
            data = _inputs(
                ["NO", "O3", "NO2", "O2"],
                [1e-6, 1e-6, 0, 0],
                [0.030006, 0.047997, 0.046005, 0.031998],
            )
            box = bind_closed_box(lock_path=path, inputs=data)
            assert box.bound.kinetics(768).coefficients.tolist() == [
                9703644779296876.0,
                stored,
            ]
        assert path.read_bytes() == before


@pytest.mark.parametrize(
    "kinetics",
    [
        [True, False, 0, 300],
        [1, False, 0, 300],
        [1, 0, True, 300],
        [1, 0, 0, True],
        [10**400, 0, 0, 300],
        ["1", 0, 0, 300],
        [1, 0, 0],
        [1, 0, 0, 300, 1],
        1,
    ],
)
def test_authoritative_kinetics(tmp_path, kinetics):
    """A source-only lock needs four real numbers before SI conversion."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(
        catalog,
        "#SETVAR\nO2;\n#EQUATIONS\n<1> NO + O3 = NO2 + O2 : 1e-12;\n"
        "<2> NO + O3 = NO2 + O2 : 2e-12;\n",
    )
    native = tmp_path / "native.json"
    catalog.export(sid, native)
    lock = catalog.selection(sid)
    del lock["sha256"]
    row = lock["reactions"][1]
    row["kinetics"] = kinetics
    if isinstance(kinetics, list) and len(kinetics) == 4:
        row["rate_model"].update(
            zip(("A", "C", "b", "Tref"), kinetics, strict=True)
        )
    path = tmp_path / "source.lock"
    _write_lock(path, lock)
    with pytest.raises(ValueError, match="source kinetics") as error:
        catalog.requirements(lock_path=path)
    assert row["id"] in str(error.value)
    _reject_lock(catalog, path, native, [row["id"]], "source kinetics")


@pytest.mark.parametrize("duplicate", [False, True])
@pytest.mark.parametrize("raw", [[10**400, 0, 1, 768], 1, [False, 0, 1, 768]])
def test_optional_source_kinetics(tmp_path, duplicate, raw):
    """Unusable optional evidence cannot override stored native rates."""
    catalog = ChemistryCatalog(tmp_path / "db")
    ids = _bimolecular_pair(catalog, 0.008056640625000002)
    path = tmp_path / "oversized.lock"
    native = tmp_path / "native.json"
    lock = _stored_lock(catalog, ids, native)
    first, second = lock["reactions"]
    second["kinetics"] = raw
    if isinstance(raw, list):
        second["rate_model"]["A"] = raw[0]
    rate = second["mechanism"]["reactions"][0]["rate"]
    if duplicate:
        rate.update(first["mechanism"]["reactions"][0]["rate"])
    _write_lock(path, lock)
    report = catalog.requirements(lock_path=path)
    channel = report["channels"][ids[1]]
    assert channel["raw_kinetics"] == raw
    assert "zero_deck_prefactor" not in channel["signals"]
    assert channel["unit_evidence"] == ["input_metadata"]
    assert not any(
        item["quantity"].startswith("source ") and ids[1] in item["channels"]
        for item in report["inputs"]
    )
    if duplicate:
        _reject_lock(catalog, path, native, ids, "repeated")
    else:
        assert not report["source_conflicts"]
        catalog.export([], native, lock_path=path)
        assert len(json.loads(native.read_bytes())["reactions"]) == 2
    rate["A"] = 10**400
    path = tmp_path / "invalid-native.lock"
    _write_lock(path, lock)
    _reject_lock(catalog, path, native, [ids[1]], "invalid native")


@pytest.mark.parametrize("field", ["model", "units", "order", "conversion"])
def test_unverified_source_law(tmp_path, field):
    """A source comparison needs agreement with the selected native rate."""
    catalog = ChemistryCatalog(tmp_path / "db")
    ids = _bimolecular_pair(catalog, 0.008056640625)
    lock = catalog.selection(ids)
    del lock["sha256"]
    row = lock["reactions"][1]
    model = row["rate_model"]
    if field == "model":
        model["A"] = 0.008056640625000002
    elif field == "units":
        model["time_unit"] = "min"
        row["metadata"]["source_rate_units"]["time_unit"] = "min"
    elif field == "order":
        model["order"] = 1
    else:
        # Stored native parameters can disagree with a plausible source row.
        path = tmp_path / "native.json"
        catalog.export([ids[1]], path)
        mechanism = json.loads(path.read_bytes())
        mechanism["reactions"][0]["rate"]["A"] = 4851822389648439.0
        lock["format"] = store.NATIVE_LOCK_FORMAT
        lock["snapshots"][row["snapshot"]]["source_snapshot"] = row["snapshot"]
        row.update(
            source_id=ids[1],
            native_issue="",
            requires_closed_oxygen=False,
            mechanism=mechanism,
        )
    path = tmp_path / "evidence.lock"
    path.write_text(json.dumps(dict(lock, sha256=store._fingerprint(lock))))
    report = catalog.requirements(lock_path=path)
    assert not report["source_conflicts"]
    assert report["conflicts"] == [dict(kind="parallel", channels=ids)]
    channel = report["channels"][ids[1]]
    assert channel["raw_rate_model"] == model
    # A stale native conversion does not invalidate the source description.
    assert ("raw_rate_model" in channel["unit_evidence"]) == (
        field == "conversion"
    )
    assert any(
        item["quantity"] == "source A" and ids[1] in item["channels"]
        for item in report["inputs"]
    ) == (field == "conversion")


@pytest.mark.parametrize(
    "field, value",
    [
        ("order", 1),
        ("Tref", 0),
        ("Tref", -1),
        ("C", 1),
        ("time_unit", "min"),
        ("concentration_unit", "ppm"),
    ],
)
def test_stored_model_evidence(tmp_path, field, value):
    """Only corroborated source parameters can describe a stored rate."""
    catalog = ChemistryCatalog(tmp_path / "db")
    ids = _bimolecular_pair(catalog, 0.008056640625000002)
    native = tmp_path / "native.json"
    lock = _stored_lock(catalog, ids, native)
    path = tmp_path / "model.lock"
    _write_lock(path, lock)
    catalog.export([], native, lock_path=path)
    original = native.read_bytes()
    second = lock["reactions"][1]
    second["rate_model"][field] = value
    if field == "Tref":
        # Even a matching tuple cannot corroborate an invalid reference.
        second["kinetics"][3] = value
    _write_lock(path, lock)
    before = path.read_bytes()
    report = catalog.requirements(lock_path=path)
    row = report["channels"][ids[1]]
    assert row["raw_rate_model"] == second["rate_model"]
    assert row["raw_kinetics"] == second["kinetics"]
    assert row["unit_evidence"] == ["input_metadata"]
    assert [
        (item["units"], item["channels"])
        for item in report["inputs"]
        if item["quantity"] == "source A"
    ] == [("cm^3/molecule/s", ids[:1])]
    catalog.export([], native, lock_path=path)
    assert (path.read_bytes(), native.read_bytes()) == (before, original)


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("amount", [pytest.param(10**308, id="integer"), 1e308])
def test_diagnostic_order_overflow(tmp_path, declared, amount):
    """A failed default sum must not hide the unresolved channel."""
    catalog = ChemistryCatalog(tmp_path / "db")
    rid = _import(catalog, "#EQUATIONS\n<1> O = O1D : 0.1;\n") + "/1"
    native = tmp_path / "native.json"
    lock = _stored_lock(catalog, [rid], native)
    row = lock["reactions"][0]
    row.update(
        mechanism=None,
        native_issue="unavailable host law",
        reactants={"X": amount, "Y": amount, "Z": 1.0},
    )
    if declared:
        row["metadata"]["kinetic_order"] = 1
    path = tmp_path / "order.lock"
    _write_lock(path, lock)
    report = catalog.requirements(lock_path=path)
    channel = report["channels"][rid]
    assert channel["raw_rate_model"] == row["rate_model"]
    assert channel["blockers"]["native_conversion"] == "unavailable host law"
    assert "unmapped" in channel["blockers"]
    assert ("raw_rate_model" in channel["unit_evidence"]) == declared
    assert [
        item["units"]
        for item in report["inputs"]
        if item["quantity"] == "source A"
    ] == (["1/s"] if declared else [])
    _reject_lock(catalog, path, native, [rid], "unavailable host law")


def test_fractional_source_order(tmp_path):
    """Preserve the reader's fractional order through a sorted lock."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(
        catalog, "#EQUATIONS\n<1> 0.25*OH + 0.5*O3 + 0.75*O = O1D : 0.1;\n"
    )
    report = catalog.requirements(sid)
    channel = report["channels"][sid + "/1"]
    assert channel["raw_rate_model"]["order"] == 1.5
    assert "raw_rate_model" in channel["unit_evidence"]
    (prefactor,) = [i for i in report["inputs"] if i["quantity"] == "source A"]
    assert prefactor["units"] is None
    path = tmp_path / "fractional.lock"
    catalog.export(sid, path, target="lock")
    assert catalog.requirements(lock_path=path) == report


@pytest.mark.parametrize(
    "raw_b, model_b, status, verified",
    [
        (0, 0, "conditional", True),
        (0, 1, "conditional", False),
        (1, 1, "required", True),
    ],
)
def test_diagnostic_model_temperature(
    tmp_path, raw_b, model_b, status, verified
):
    """A diagnostic without a native law needs independent thermal evidence."""
    catalog = ChemistryCatalog(tmp_path / "db")
    rid = _import(catalog, "#EQUATIONS\n<1> O = O1D : 0.1;\n") + "/1"
    lock = _stored_lock(catalog, [rid], tmp_path / "native.json")
    row = lock["reactions"][0]
    row.update(mechanism=None, native_issue="unavailable host law")
    row["kinetics"][2] = raw_b
    row["rate_model"]["b"] = model_b
    path = tmp_path / "diagnostic.lock"
    _write_lock(path, lock)
    report = catalog.requirements(lock_path=path)
    channel = report["channels"][rid]
    assert channel["raw_rate_model"]["b"] == model_b
    assert ("raw_rate_model" in channel["unit_evidence"]) == verified
    specs = {item["quantity"]: item for item in report["inputs"]}
    assert specs["temperature"]["status"] == status
    assert ("source b" in specs) == verified


def test_repeated_group_reported_once(tmp_path):
    """Matching native and source subsets must not duplicate a denial."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(
        catalog,
        "#SETVAR\nO2;\n#EQUATIONS\n"
        "<1> NO + O3 = NO2 + O2 : 1e-12;\n"
        "<2> NO + O3 = NO2 + O2 : 1e-12;\n",
    )
    ids = [sid + "/1", sid + "/2"]
    assert catalog.requirements(ids)["source_conflicts"] == [
        dict(kind="repeated", channels=ids)
    ]


@pytest.mark.parametrize(
    "field, value",
    [
        (None, 1),
        (None, ["invalid"]),
        (None, {}),
        ("order", True),
        pytest.param("order", 10**400, id="oversized-order"),
        ("order", [2]),
        ("A", "1"),
        ("C", False),
        ("b", True),
        pytest.param("Tref", 10**400, id="oversized-Tref"),
        ("concentration_unit", []),
        ("time_unit", {}),
        ("temperature_unit", "C"),
        ("source_rate_units", 1),
        ("source_rate_units", {"time_unit": "s", "concentration_unit": []}),
    ],
)
def test_invalid_rate_model(tmp_path, field, value):
    """An unusable model cannot assert units or obscure a stored native law."""
    catalog = ChemistryCatalog(tmp_path / "db")
    ids = _bimolecular_pair(catalog, 0.008056640625)
    native = tmp_path / "native.json"
    lock = _stored_lock(catalog, ids, native)
    first, second = lock["reactions"]
    reason = "rate_model"
    if field == "source_rate_units":
        second["metadata"][field] = value
        reason = "source_rate_units"
    elif field is None:
        second["rate_model"] = value
    else:
        second["rate_model"][field] = value
    path = tmp_path / "optional.lock"
    _write_lock(path, lock)
    report = catalog.requirements(lock_path=path)
    row = report["channels"][ids[1]]
    assert row["raw_rate_model"] == second["rate_model"]
    assert "raw_rate_model" not in row["unit_evidence"]
    assert not report["source_conflicts"]
    assert not any(
        item["quantity"].startswith("source ") and ids[1] in item["channels"]
        for item in report["inputs"]
    )
    catalog.export([], native, lock_path=path)
    assert len(json.loads(native.read_bytes())["reactions"]) == 2

    second["mechanism"]["reactions"][0]["rate"] = first["mechanism"][
        "reactions"
    ][0]["rate"]
    path = tmp_path / "duplicate.lock"
    _write_lock(path, lock)
    _reject_lock(catalog, path, native, ids, "repeated")

    source = catalog.selection(ids)
    del source["sha256"]
    source["reactions"][1].update(
        rate_model=second["rate_model"], metadata=second["metadata"]
    )
    path = tmp_path / "source.lock"
    _write_lock(path, source)
    with pytest.raises(ValueError, match=reason) as error:
        catalog.requirements(lock_path=path)
    assert ids[1] in str(error.value)
    _reject_lock(catalog, path, native, ids[1:], reason)


@pytest.mark.parametrize("units", [1, {}, None, 0, False, [], "", "omitted"])
def test_diagnostic_unit_blocker(tmp_path, units):
    """Explicitly invalid units cannot fall back to the reader default."""
    catalog = ChemistryCatalog(tmp_path / "db")
    rid = _bimolecular_pair(catalog, 0.008056640625)[1]
    native = tmp_path / "native.json"
    lock = _stored_lock(catalog, [rid], native)
    row = lock["reactions"][0]
    row.update(mechanism=None, native_issue="unavailable host law")
    if units == "omitted":
        del row["metadata"]["source_rate_units"]
    else:
        row["metadata"]["source_rate_units"] = units
    path = tmp_path / "units.lock"
    _write_lock(path, lock)
    channel = catalog.requirements(lock_path=path)["channels"][rid]
    assert channel["blockers"]["native_conversion"] == "unavailable host law"
    assert ("rate_units" in channel["blockers"]) == (units != "omitted")
    assert ("raw_rate_model" in channel["unit_evidence"]) == (
        units == "omitted"
    )
    _reject_lock(catalog, path, native, [rid], "unavailable host law")


def test_optional_model_temperature(tmp_path):
    """An invalid optional source parameter cannot require a temperature."""
    catalog = ChemistryCatalog(tmp_path / "db")
    ids = _bimolecular_pair(catalog, 0.008056640625)
    lock = _stored_lock(catalog, ids[1:], tmp_path / "native.json")
    row = lock["reactions"][0]
    row.update(mechanism=None, native_issue="unavailable host law")
    row["rate_model"]["b"] = True
    path = tmp_path / "temperature.lock"
    _write_lock(path, lock)
    report = catalog.requirements(lock_path=path)
    (temperature,) = [
        i for i in report["inputs"] if i["quantity"] == "temperature"
    ]
    assert temperature["status"] == "conditional"


@pytest.mark.parametrize(
    "field, reason", [("species", "nonempty mapping"), ("A", "nonnegative")]
)
def test_invalid_stored_mechanism(tmp_path, field, reason):
    """Preserve native details and the selected ID when source IDs differ."""
    catalog = ChemistryCatalog(tmp_path / "db")
    ids = _bimolecular_pair(catalog, 0.008056640625000002)
    native = tmp_path / "native.json"
    lock = _stored_lock(catalog, ids, native)
    snapshot = lock["reactions"][0]["snapshot"]
    source = snapshot + "-original"
    lock["snapshots"][snapshot]["source_snapshot"] = source
    for row in lock["reactions"]:
        row["source_id"] = source + "/" + row["label"]
        row["mechanism"]["reactions"][0]["id"] = row["source_id"]
    path = tmp_path / "invalid-mechanism.lock"
    _write_lock(path, lock)
    catalog.export([], native, lock_path=path)
    second = lock["reactions"][1]["mechanism"]
    if field == "species":
        second["species"] = {}
    else:
        second["reactions"][0]["rate"]["A"] = -1
    _write_lock(path, lock)
    with pytest.raises(ValueError, match=reason) as error:
        catalog.requirements(lock_path=path)
    assert str(error.value).startswith(ids[1])
    if field == "A":
        assert source + "/2" in str(error.value)
    _reject_lock(catalog, path, native, ids[1:], reason)


def test_invalid_declared_order(tmp_path):
    """The source order checked against native reactants cannot be boolean."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(catalog, "#EQUATIONS\n<1> O = O1D : 0.1;\n")
    rid = sid + "/1"
    native = tmp_path / "native.json"
    lock = _stored_lock(catalog, [rid], native)
    lock["reactions"][0]["metadata"]["kinetic_order"] = True
    path = tmp_path / "bad-order.lock"
    _write_lock(path, lock)
    _reject_lock(catalog, path, native, [rid], "kinetic_order")


@pytest.mark.parametrize(
    "invalid", [True, pytest.param(10**400, id="oversized")]
)
def test_direct_declared_order(tmp_path, invalid):
    """Direct assembly must check declared order before numeric equality."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(catalog, "#EQUATIONS\n<1> O = O1D : 0.1;\n")
    row = catalog.selection(sid)["reactions"][0]
    row["metadata"]["kinetic_order"] = 1
    assert native_mechanism([row]).reactions[0].coefficient == 0.1
    row["metadata"]["kinetic_order"] = invalid
    with pytest.raises(ValueError, match="kinetic_order") as error:
        native_mechanism([row])
    assert row["id"] in str(error.value)


def test_implicit_order_overflow(tmp_path):
    """An unsupported sum is distinct from a malformed declaration."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import(
        catalog,
        "#SETVAR\nO2;\n#EQUATIONS\n"
        "<1> 1e308 NO + 1e308 O3 = 1e308 NO2 + 1e308 O2 : 1e-12;\n",
    )
    rid = sid + "/1"
    row = catalog.selection(rid)["reactions"][0]
    assert "kinetic_order" not in row["metadata"]
    reason = "requires a different reaction order or an open budget"
    channel = catalog.requirements(rid)["channels"][rid]
    assert channel["family"] == "open"
    assert channel["blockers"]["native_conversion"] == reason
    with pytest.raises(ValueError, match=reason) as error:
        native_mechanism([row])
    assert rid in str(error.value)
    _denied(catalog, [rid], reason)


def test_camx_order_overflow(tmp_path):
    """A direct deck import reports the row and rolls back the snapshot."""
    catalog = ChemistryCatalog(tmp_path / "db")
    deck = tmp_path / "deck"
    deck.write_text(
        "Description | molecular units\nNum Reactions | 2\n"
        "Reaction Records\nRxn Typ Order\n1 1 1 0.1\n"
        f"2 1 {10**400} 0.1\n"
    )
    with pytest.raises(ValueError, match="order") as error:
        catalog.import_file("camx", deck, release="1", mechanism="test")
    assert "2" in str(error.value)
    assert not catalog.search()


@pytest.mark.parametrize(
    "side, species", [("reactants", "O"), ("products", "O1D")]
)
@pytest.mark.parametrize("value", [True, pytest.param(10**400, id="oversized")])
def test_direct_native_coefficient(side, species, value):
    """Direct assembly checks both sides before coercing integer counts."""
    row = dict(
        id="s/1",
        snapshot="s",
        equation="O = O1D",
        reactants={"O": 1},
        products={"O1D": 1},
        kinetics=[0.1, 0, 0, 300],
        reason="",
        metadata={},
    )
    (reaction,) = native_mechanism([row]).reactions
    assert reaction.name == "s/1" and reaction.coefficient == 0.1
    row[side][species] = value
    with pytest.raises(
        ValueError, match=f"s/1: invalid coefficient for {species}"
    ):
        native_mechanism([row])
    row[side][species] = 0.5
    with pytest.raises(
        ValueError, match="s/1: requires fractional or diagnostic stoichiometry"
    ):
        native_mechanism([row])
