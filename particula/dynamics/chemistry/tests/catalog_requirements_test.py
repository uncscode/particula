"""The inspection boundary preserves selection, source and export semantics."""

import json

import pytest
from particula.dynamics.chemistry.catalog import ChemistryCatalog, store
from particula.dynamics.chemistry.catalog.cli import main


@pytest.fixture
def local(tmp_path, monkeypatch):
    """Use real readers, including an open reservoir and a missing product."""
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "cache #1"))
    catalog = ChemistryCatalog()
    file = tmp_path / "case"
    file.write_text(
        "Reactions\n[t] NO + O3 -> NO2 + O2 ; 3e-12,-1500\n"
        "[a] HO + O -> H + O2 ; 1e-12\nEnd Reactions\n"
    )
    first = catalog.import_file("waccm", file, release="1", mechanism="a")
    file.write_text(
        "#EQUATIONS\n<7> NO + O3 = NO2 : 1.4e-12*EXP(-1310./TEMP);\n"
        "<8> OH + O = H + O2 : 2e-12;\n"
    )
    second = catalog.import_file("mcm", file, release="2", mechanism="b")
    return catalog, first, second


def test_read_only_and_replay(local, tmp_path, capsys, monkeypatch):
    """A snapshot, a repeated ID and a lock select exactly the same channels."""
    catalog, first, _ = local
    rid = first + "/t"
    original = catalog.show(rid)
    lock, native = tmp_path / "study.lock", tmp_path / "native.json"
    catalog.export([first], lock, target="lock")
    catalog.export([first], native)
    before = [p.read_bytes() for p in [catalog.path, lock, native]]
    report = catalog.requirements([rid, first, rid])
    assert report["format"] == "particula.chemical-requirements/1"
    assert report["selection_sha256"] == json.loads(before[1])["sha256"]
    assert report["network_issue"] == "" and not report["conflicts"]
    assert (
        report["channels"][rid]["native_reaction"]
        == original["native_reaction"]
    )
    assert report["channels"][first + "/a"]["aliases"] == {"HO": "OH"}
    main(["chem", "requirements", first, "--json"])
    assert json.loads(capsys.readouterr().out) == report
    absent = tmp_path / "absent" / "db"
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(absent))
    main(["chem", "requirements", "--lock", str(lock), "--json"])
    assert json.loads(capsys.readouterr().out) == report
    assert not absent.parent.exists()
    report["channels"][rid]["products"].clear()
    assert catalog.show(rid) == original
    assert [p.read_bytes() for p in [catalog.path, lock, native]] == before
    replay = tmp_path / "replay.json"
    catalog.export([], replay, lock_path=lock)
    assert replay.read_bytes() == native.read_bytes()


def test_network(local, tmp_path):
    """Keep both alias names and competing owners even after a first denial."""
    catalog, first, second = local
    report = catalog.requirements([first, second])
    assert json.dumps(catalog.requirements([second, first])) == json.dumps(
        report
    )
    conflicts = report["conflicts"]
    assert {c["kind"] for c in conflicts} == {"alias", "ownership", "overlap"}
    (alias,) = (c for c in conflicts if c["kind"] == "alias")
    assert {a["value"] for a in alias["alternatives"]} == {"HO", "OH"}
    (fixed,) = (c for c in conflicts if c["kind"] == "ownership")
    assert fixed["species"] == "O2"
    assert second + "/8" in fixed["channels"]
    assert any(i["quantity"] == "reservoir exchange" for i in report["inputs"])
    ids = [first + "/t", second + "/7"]
    closed = catalog.requirements(ids, close_oxygen=True)
    assert "overlapping" in closed["network_issue"]
    assert closed["conflicts"] == [{"kind": "overlap", "channels": sorted(ids)}]
    with pytest.raises(ValueError, match="overlapping"):
        catalog.export(ids, tmp_path / "bad.json", close_oxygen=True)


def test_independent_blockers(tmp_path):
    """Repair only the oxygen ledger, then only the missing host law."""
    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "case"
    source.write_text(
        "Reactions\n[both] O3 -> O\n[material] O3 -> O ; 1e-3\n"
        "[law] O3 -> O + O2\nEnd Reactions\n"
    )
    sid = catalog.import_file("waccm", source, release="1", mechanism="x")
    rows = catalog.requirements(sid)["channels"]
    assert set(rows[sid + "/both"]["blockers"]) == {
        "native_conversion",
        "atom_residual",
        "rate_law",
    }
    assert set(rows[sid + "/material"]["blockers"]) == {
        "native_conversion",
        "atom_residual",
    }
    assert set(rows[sid + "/law"]["blockers"]) == {
        "native_conversion",
        "rate_law",
    }


def test_invalid(local, tmp_path, capsys):
    """Invalid selections fail before printing a partial report or writing."""
    catalog, first, second = local
    lock = tmp_path / "study.lock"
    catalog.export([second], lock, target="lock")
    before = lock.read_bytes()
    for ids in ([], ["unknown", first], [None], None, [""]):
        with pytest.raises(ValueError):
            catalog.requirements(ids)
    with pytest.raises(ValueError, match="boolean"):
        catalog.requirements(first, close_oxygen=1)
    with pytest.raises(ValueError, match="IDs or"):
        catalog.requirements(first, lock_path=lock)
    with pytest.raises(ValueError, match="close-oxygen"):
        catalog.requirements(lock_path=lock, close_oxygen=True)
    assert lock.read_bytes() == before
    for data in (b"[]", before.replace(b"false", b"true"), b'{"a":1,"a":2}'):
        lock.write_bytes(data)
        with pytest.raises(SystemExit) as exc:
            main(["chem", "requirements", "--lock", str(lock), "--json"])
        assert exc.value.code == 2
        output = capsys.readouterr()
        assert not output.out and json.loads(output.err)["error"]
        assert lock.read_bytes() == data
    for key, value in (
        ("reactions", []),
        ("snapshots", {}),
        ("close_oxygen", "yes"),
    ):
        bad = json.loads(before)
        del bad["sha256"]
        bad[key] = value
        bad["sha256"] = store._fingerprint(bad)
        lock.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            catalog.requirements(lock_path=lock)


def test_conflicting_compositions_and_parallel_paths(tmp_path):
    """A failed pathway cannot hide distinct definitions of the same name."""
    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "case"
    ids = []
    for element in ("O", "H"):
        source.write_text(
            f"#DEFVAR\nX = {element};\nY = {element};\n#EQUATIONS\n"
            "<1> X = Y : 1e-4;\n<2> Y = X : 1e-3;\n"
            "<3> Y = X : 1e-2;\n<4> LUMP = X : UNKNOWN;\n"
        )
        ids.append(
            catalog.import_file("mcm", source, release="1", mechanism="model")
        )
    single = catalog.requirements(ids[0])
    assert single["conflicts"] == [
        {"kind": "parallel", "channels": [ids[0] + "/2", ids[0] + "/3"]}
    ]
    unknown = next(i for i in single["inputs"] if i["species"] == "LUMP")
    assert unknown["units"] is None and unknown["status"] == "unknown"
    joined = catalog.requirements(ids)
    assert {
        c["species"] for c in joined["conflicts"] if c["kind"] == "composition"
    } == {"X", "Y"}


def test_local_units_are_not_invented(tmp_path):
    """A parsed coefficient with an unrecognized unit header stays unresolved."""
    catalog = ChemistryCatalog(tmp_path / "db")
    source, companion = tmp_path / "deck", tmp_path / "listing"
    source.write_text(
        "Description | local\nNum Reactions | 1\nReaction Records\n"
        "Rxn Typ Order\n1 3 2 2.070D-12 1400 0.00 300\n"
    )
    companion.write_text("1 NO HO2 = 1 NO2 1 OH\n")
    sid = catalog.import_file(
        "camx", source, release="1", mechanism="x", companions=[companion]
    )
    report = catalog.requirements(sid)
    row = report["channels"][sid + "/1"]
    assert "rate_units" in row["blockers"] and not row["native_reaction"]
    assert (
        next(i for i in report["inputs"] if i["quantity"] == "source A")[
            "units"
        ]
        is None
    )
