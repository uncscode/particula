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


@pytest.mark.parametrize(
    "side, name, coefficient",
    [
        ("reactants", "NO", "x"),
        ("reactants", "NO", True),
        ("reactants", "NO2", True),
        ("reactants", "hv", True),
        ("reactants", "APINENE", True),
        pytest.param("reactants", "O", 10**400, id="oversized-reactant"),
        pytest.param("products", "O1D", 10**400, id="oversized-product"),
        ("products", "POOL", True),
        ("products", "POOL", False),
        ("products", "POOL", "0.5"),
        ("products", "POOL", None),
    ],
)
def test_cli_invalid_lock_coefficient(
    tmp_path, capsys, side, name, coefficient
):
    """Require numbers even for unmapped species, photons and pool names."""
    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "case"
    source.write_text(
        "#EQUATIONS\n<1> NO + O3 = NO2 + O2 : 1e-14;\n"
        "<2> NO2 + hv = NO + O : 8.0E-3;\n"
        "<3> APINENE + OH = 0.5*POOL - 0.25*X : 8.0E-12;\n"
        "<4> O = O1D : 0.1;\n"
    )
    sid = catalog.import_file("mcm", source, release="1", mechanism="case")
    lock = tmp_path / "study.lock"
    catalog.export([sid], lock, target="lock")
    report = catalog.requirements(lock_path=lock)
    assert report == catalog.requirements(sid)
    assert report["channels"][sid + "/3"]["products"] == {
        "POOL": 0.5,
        "X": -0.25,
    }
    data = json.loads(lock.read_text())
    del data["sha256"]
    row = next(r for r in data["reactions"] if name in r[side])
    row[side][name] = coefficient
    data["sha256"] = store._fingerprint(data)
    lock.write_text(json.dumps(data))
    with pytest.raises(
        ValueError, match=f"invalid coefficient for {name}"
    ) as error:
        catalog.requirements(lock_path=lock)
    assert row["id"] in str(error.value) and side in str(error.value)
    with pytest.raises(SystemExit) as exc:
        main(["chem", "requirements", "--lock", str(lock), "--json"])
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert (
        not output.out and str(error.value) in json.loads(output.err)["error"]
    )
    assert lock.read_text() == json.dumps(data)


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


def test_local_units_are_not_invented(tmp_path, monkeypatch):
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
    monkeypatch.setattr(
        store.cmc,
        "read_cmc",
        lambda *_: {"1": ({"O1D": 1}, {"O": 1}, {"O1D": 1, "M": 1})},
    )
    sid = catalog.import_file("camx", source, release="1", mechanism="orders")
    (collider,) = [
        i
        for i in catalog.requirements(sid)["inputs"]
        if i["quantity"] == "collider concentration"
    ]
    assert collider["units"] is None


def test_deck_header_survives_missing_listing(tmp_path):
    """Neither an absent listing nor a zero decides the J requirement."""
    catalog = ChemistryCatalog(tmp_path / "db")
    file = tmp_path / "camx"
    file.write_text(
        "Description | molecular units\nNum Reactions | 3\n"
        "Number of Prim Photo Reactions | 1 1\n"
        "Number of Sec Photo Reactions | 1\nID, Prim ID, Scale | 2 1 0.1\n"
        "Reaction Records\nRxn Typ Order\n1 1 1 0.0\n2 1 1 0.1\n3 1 1 0.0\n"
    )
    companion = tmp_path / "mech"
    companion.write_text(
        "1 NO2 = 1 NO 1 O\n2 NO2 = 1 NO 1 O\n3 NO2 = 1 NO 1 O\n"
    )
    for companions in ([], [companion]):
        sid = catalog.import_file(
            "camx", file, release="1", mechanism="case", companions=companions
        )
        lock = tmp_path / "lock"
        catalog.export([sid], lock, target="lock")
        report = catalog.requirements(sid)
        assert report == ChemistryCatalog(read_only=True).requirements(
            lock_path=lock
        )
        for n, kind in enumerate(("primary", "secondary"), 1):
            rid = f"{sid}/{n}"
            row = report["channels"][rid]
            assert row["metadata"]["deck_photolysis"] == kind
            assert "photolysis" in row["blockers"]
            assert ("missing_side" in row["blockers"]) == (not companions)
            assert row["export_issue"] == catalog.show(rid)["export_issue"]
            assert ("listing" in row["export_issue"]) == (not companions)
        photo = {
            i["provider"]: i["channels"]
            for i in report["inputs"]
            if i["quantity"] == "photolysis frequency"
        }
        assert photo == {
            "measurement": [sid + "/1"],
            "derivation": [sid + "/2"],
        }
        assert (
            report["channels"][sid + "/3"]["dependencies"]["deck_photolysis"]
            == "not designated"
        )
        assert "photolysis" not in report["channels"][sid + "/3"]["blockers"]
        assert report["channels"][sid + "/3"]["rate_review"] == {
            "zero_deck_prefactor": "unresolved host meaning"
        }
        rid = sid + "/2"
        secondary = catalog.requirements(rid)
        catalog.export([rid], lock, target="lock")
        assert secondary == ChemistryCatalog(read_only=True).requirements(
            lock_path=lock
        )
        assert secondary["channels"] == {rid: report["channels"][rid]}
        assert secondary["channels"][rid]["dependencies"][
            "primary_photolysis"
        ] == {
            "primary": "1",
            "scale": 0.1,
            "snapshot": sid,
        }
        specs = {i["quantity"]: i for i in secondary["inputs"]}
        assert (
            specs["primary photolysis frequency"]["provider"] == "measurement"
        )
        derived = specs["photolysis frequency"]
        assert derived["provider"] == "derivation" and "0.1" in derived["basis"]
        assert derived["units"] == "1/s" and "value" not in derived


@pytest.mark.parametrize("scale", ["-1.2D-1", "0", "0.1"])
def test_secondary_frequency_range(tmp_path, scale):
    """The header preserves signed evidence without supplying either J."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import_deck(
        catalog,
        tmp_path / "deck",
        "Number of Prim Photo Reactions | 1 1\n"
        "Number of Sec Photo Reactions | 1\n"
        f"ID, Prim ID, Scale | 2 1 {scale}\n",
    )
    rid = sid + "/2"
    report = catalog.requirements(rid)
    lock = tmp_path / "secondary.lock"
    catalog.export([rid], lock, target="lock")
    assert report == ChemistryCatalog(read_only=True).requirements(
        lock_path=lock
    )
    row = report["channels"][rid]
    assert row == catalog.requirements(sid)["channels"][rid]
    factor = float(scale.replace("D", "E"))
    assert row["dependencies"]["primary_photolysis"]["scale"] == factor
    assert ("photolysis_scale" in row["blockers"]) == (factor < 0)
    assert {"photolysis", "missing_side"} <= row["blockers"].keys()
    specs = {i["quantity"]: i for i in report["inputs"]}
    primary = specs["primary photolysis frequency"]
    derived = specs["photolysis frequency"]
    assert "value" not in primary and "value" not in derived
    assert primary["range"] == "finite >= 0"
    assert derived["range"] == (None if factor < 0 else "finite >= 0")
    assert derived["status"] == ("unknown" if factor < 0 else "required")


def test_malformed_locked_photolysis_link(tmp_path, capsys):
    """Validate link fields even when a lock's checksum is consistent."""
    catalog = ChemistryCatalog(tmp_path / "db")
    sid = _import_deck(
        catalog,
        tmp_path / "deck",
        "Number of Prim Photo Reactions | 1 1\n"
        "Number of Sec Photo Reactions | 1\n"
        "ID, Prim ID, Scale | 2 1 0.1\n",
    )
    lock = tmp_path / "network.lock"
    catalog.export([sid], lock, target="lock")
    original = lock.read_text()
    for field, value in (
        ("photolysis_link", None),
        ("photolysis_link", {"primary": "1"}),
        ("photolysis_link", {"scale": 1}),
        ("photolysis_link", {"primary": "1", "scale": 1, "snapshot": "x"}),
        ("deck_photolysis", "primary"),
        ("deck_photolysis", True),
        ("scale", 10**400),
        ("scale", True),
        ("scale", False),
        ("scale", "0.1"),
        ("scale", None),
        ("primary", True),
        ("primary", 1),
        ("primary", ""),
        ("primary", "0"),
        ("primary", "01"),
        ("primary", "2"),  # self
        ("primary", "3"),  # selected but not designated
        ("primary", "4"),  # outside this deck
    ):
        data = json.loads(original)
        del data["sha256"]
        meta = data["reactions"][1]["metadata"]
        if field in {"scale", "primary"}:
            meta["photolysis_link"][field] = value
        else:
            meta[field] = value
        data["sha256"] = store._fingerprint(data)
        lock.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="photolysis") as error:
            catalog.requirements(lock_path=lock)
        if field == "scale":
            assert sid + "/2" in str(error.value)
            assert "invalid secondary photolysis scale" in str(error.value)
        with pytest.raises(SystemExit) as exc:
            main(["chem", "requirements", "--lock", str(lock), "--json"])
        assert exc.value.code == 2
        output = capsys.readouterr()
        assert (
            not output.out and "photolysis" in json.loads(output.err)["error"]
        )
        assert lock.read_text() == json.dumps(data)


def test_old_deck_lock_has_no_header_evidence(tmp_path, monkeypatch):
    """A reimport carrying header facts cannot replace a v5 snapshot."""
    catalog = ChemistryCatalog(tmp_path / "db")
    file = tmp_path / "deck"
    file.write_text(
        "Description | molecular units\nNum Reactions | 1\n"
        "Number of Prim Photo Reactions | 1 1\n"
        "Reaction Records\nRxn Typ Order\n1 1 1 0.0\n"
    )
    with monkeypatch.context() as patch:
        original = store.camx.rate_deck

        def legacy(*args, **kwargs):
            return original(*args, retain_photo=False)

        patch.setattr(store.camx, "rate_deck", legacy)
        patch.setattr(store, "LOCAL_DECK_VERSION", 5)
        old = catalog.import_file("camx", file, release="1", mechanism="case")
    lock = tmp_path / "old.lock"
    catalog.export([old], lock, target="lock")
    before = lock.read_bytes()
    fresh = catalog.import_file("camx", file, release="1", mechanism="case")
    assert old != fresh
    assert catalog.search()[0]["id"] == fresh + "/1"
    report = catalog.requirements(lock_path=lock)
    assert report == catalog.requirements(old)
    assert (
        report["channels"][old + "/1"]["dependencies"]["deck_photolysis"]
        == "unknown, header designation not retained"
    )
    assert "photolysis" not in report["channels"][old + "/1"]["blockers"]
    assert (
        "photolysis"
        in catalog.requirements(fresh)["channels"][fresh + "/1"]["blockers"]
    )
    assert lock.read_bytes() == before


def test_active_j_call(tmp_path, monkeypatch):
    """Inspect independent J operators without adopting substring matches."""
    from particula.dynamics.chemistry.catalog import readers

    monkeypatch.setattr(
        readers, "_mcm_rates", lambda _: {"KPHOTO": "0.3*j (1)"}
    )
    catalog = ChemistryCatalog(tmp_path / "db")
    file = tmp_path / "source"
    rates = [
        "J(1)",
        "J (1)",
        "j  (1)",
        "0.3*J (1)",
        "KPHOTO",
        "NOTJ(1)",
        "1e-4",
    ]
    file.write_text(
        "#EQUATIONS\n"
        + "".join(f"<{i}> NO2 = NO : {rate};\n" for i, rate in enumerate(rates))
        + "<balanced> NO2 = NO + O : J (1);\n"
        + "<photon> NO2 + hv = NO + O : NOTJ(1);\n"
    )
    sid = catalog.import_file("mcm", file, release="1", mechanism="case")
    lock = tmp_path / "mcm.lock"
    catalog.export([sid], lock, target="lock")
    report = catalog.requirements(sid)
    assert report == catalog.requirements(lock_path=lock)
    (photo,) = [
        i for i in report["inputs"] if i["quantity"] == "photolysis frequency"
    ]
    assert photo["units"] == "1/s"
    assert photo["channels"] == [f"{sid}/{i}" for i in range(5)] + [
        sid + "/balanced",
        sid + "/photon",
    ]
    for i in range(len(rates)):
        rid = f"{sid}/{i}"
        row = report["channels"][rid]
        assert row["export_issue"] == catalog.show(rid)["export_issue"]
        assert "atom_residual" in row["blockers"]
        assert ("photolysis" in row["blockers"]) == (i < 5)
    assert "expression" in report["channels"][sid + "/1"]["export_issue"]
    assert "photolysis_conflict" in report["channels"][sid + "/5"]["blockers"]


def test_finite_raw_overflow_and_canonical_replay(
    tmp_path, monkeypatch, capsys
):
    """Reject nonfinite converted A per channel and canonicalize nested keys."""
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "db"))
    catalog = ChemistryCatalog()
    source = tmp_path / "case"
    source.write_text(
        "Reactions\n[big] O + O -> O2 ; 1e292\n"
        "[ok] O + O -> O2 ; 1e-12\n[bad] O3 -> O\n"
        "[huge] 1e308*O3 -> O\nEnd Reactions\n"
    )
    sid = catalog.import_file("waccm", source, release="1", mechanism="case")
    report = catalog.requirements(sid)
    rows = report["channels"]
    assert rows[sid + "/big"]["native_reaction"] is None
    assert "finite" in rows[sid + "/big"]["blockers"]["native_conversion"]
    assert catalog.show(sid + "/big")["native_reaction"] is None
    main(["chem", "show", sid + "/big", "--json"])
    assert (
        json.loads(capsys.readouterr().out)["export_issue"]
        == rows[sid + "/big"]["export_issue"]
    )
    assert rows[sid + "/ok"]["native_reaction"]
    assert "atom_residual" in rows[sid + "/bad"]["blockers"]
    assert rows[sid + "/huge"]["source_atom_delta"] is None
    assert "overflowed" in rows[sid + "/huge"]["blockers"]["atom_residual"]
    assert "finite" in catalog.requirements(sid + "/big")["network_issue"]
    lock = tmp_path / "lock"
    catalog.export([sid], lock, target="lock")
    expected = json.dumps(report, allow_nan=False)
    main(["chem", "requirements", sid, "--json"])
    assert capsys.readouterr().out == expected + "\n"
    for reverse in (False, True):
        data = json.loads(
            lock.read_text(),
            object_pairs_hook=lambda pairs, reverse=reverse: dict(
                sorted(pairs, reverse=reverse)
            ),
        )
        lock.write_text(json.dumps(data))
        assert (
            json.dumps(catalog.requirements(lock_path=lock), allow_nan=False)
            == expected
        )
        main(["chem", "requirements", "--lock", str(lock), "--json"])
        assert capsys.readouterr().out == expected + "\n"


def test_local_uci_label_is_not_host_evidence(tmp_path):
    """A matching label alone cannot activate the pinned E3SM mapping."""
    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "local"
    source.write_text(
        "Reactions\n[uci6] HNO3 + OH -> NO3 + H2O ; 2.400E-14, 460\nEnd Reactions\n"
    )
    sid = catalog.import_file("e3sm", source, release="1", mechanism="case")
    report = catalog.requirements(sid)
    assert report["channels"][sid + "/uci6"]["host_routine"] is None
    assert not any(i["species"] == "M" for i in report["inputs"])


def test_photon_and_exact_atom_ledger(tmp_path):
    """Keep small residuals through cancellation, independent of precision."""
    from decimal import localcontext

    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "case"
    source.write_text(
        "#EQUATIONS\n"
        "<upper> NO2 + HV = NO : J(1);\n"
        "<mixed> NO2 + hV = NO : J(1);\n"
        "<large> 1e30*O + O2 = 1e30*O : J(1);\n"
        "<small> O3 + O2 = 1.66666667*O3 : J(1);\n"
        "<mixed_order> 0.1*O + O2 = O + 0.55*O2 : J(1);\n"
        "<closed> NO2 + hv = NO + O : J(1);\n"
    )
    sid = catalog.import_file("mcm", source, release="1", mechanism="case")
    lock = tmp_path / "case.lock"
    catalog.export([sid], lock, target="lock")
    expected = catalog.requirements(sid)
    for precision in (4, 8, 28, 55):
        with localcontext() as ctx:
            ctx.prec = precision
            assert expected == catalog.requirements(lock_path=lock)
            assert expected == catalog.requirements(sid)
    rows = expected["channels"]
    for label, delta in [
        ("upper", -1),
        ("mixed", -1),
        ("large", -2),
        ("small", 1e-8),
    ]:
        row = rows[f"{sid}/{label}"]
        assert row["source_atom_delta"] == {"O": delta}
        assert {"atom_residual", "photolysis"} <= row["blockers"].keys()
    assert rows[sid + "/mixed_order"]["source_atom_delta"] == {}
    assert rows[sid + "/closed"]["source_atom_delta"] == {}
    assert "atom_residual" not in rows[sid + "/closed"]["blockers"]


def test_ambiguous_lock_and_absent_cache(local, tmp_path, capsys, monkeypatch):
    """Even a duplicate yielding the original checksum is ambiguous."""
    catalog, first, _ = local
    lock, dest = tmp_path / "study.lock", tmp_path / "dest"
    catalog.export([first], lock, target="lock")
    data = lock.read_text().replace(
        '"close_oxygen": false', '"close_oxygen": true, "close_oxygen": false'
    )
    lock.write_text(data)
    for args in (["requirements"], ["export", "--output", str(dest)]):
        with pytest.raises(SystemExit) as exc:
            main(["chem", *args, "--lock", str(lock), "--json"])
        assert exc.value.code == 2
        output = capsys.readouterr()
        assert (
            not output.out
            and "duplicate key" in json.loads(output.err)["error"]
        )
        assert not dest.exists() and lock.read_text() == data
    absent = tmp_path / "absent" / "db"
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(absent))
    with pytest.raises(SystemExit):
        main(["chem", "requirements", first, "--json"])
    message = json.loads(capsys.readouterr().err)["error"]
    assert str(absent) in message and "fetch" in message and "--lock" in message
    assert "chem requirements --lock" in message and "lock_path=" in message
    assert not absent.parent.exists()


def test_photon_prefactor_units(tmp_path):
    """Standalone photons do not contribute to a material rate order."""
    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "case"
    source.write_text(
        "#EQUATIONS\n"
        "<1> NO2 + hv = NO + O : 8.0E-3;\n"
        "<2> NO2 + HV = NO + O : 8.0E-3;\n"
        "<3> NO2 = NO + O : 8.0E-3;\n"
        "<4> NO + O3 = NO2 + O2 : 1.0E-14;\n"
        "<5> HVMK + OH = NO : 1.0E-14;\n"
        "<6> NO2 + O3 + hv = NO + O : 8.0E-3;\n"
    )
    sid = catalog.import_file("mcm", source, release="1", mechanism="gas")
    source.write_text(
        "Description | molecular units\nNum Reactions | 1\n"
        "Reaction Records\nRxn Typ Order\n1 1 2 0.008\n"
    )
    listing = tmp_path / "mech"
    listing.write_text("1 NO2 hv = 1 NO 1 O\n")
    deck = catalog.import_file(
        "camx", source, release="1", mechanism="gas", companions=[listing]
    )
    report = catalog.requirements([sid, deck])
    lock = tmp_path / "gas.lock"
    catalog.export([sid, deck], lock, target="lock")
    assert report == catalog.requirements(lock_path=lock)
    specs = {
        rid: i
        for i in report["inputs"]
        if i["quantity"] == "source A"
        for rid in i["channels"]
    }
    assert specs[deck + "/1"]["units"] == "cm^3/molecule/s"
    for label in ("1", "2"):
        rid = sid + "/" + label
        row = report["channels"][rid]
        assert row["raw_rate_model"]["order"] == 2
        assert specs[rid]["units"] == "1/s"
        assert "assuming first-order photolysis" in specs[rid]["basis"]
        assert row["export_issue"] == catalog.show(rid)["export_issue"]
        assert "photolysis" in row["blockers"]
    assert specs[sid + "/3"]["units"] == "1/s"
    for label in ("4", "5"):
        assert specs[sid + "/" + label]["units"] == "cm^3/molecule/s"
    assert specs[sid + "/6"]["units"] is None
    (photo,) = [
        i for i in report["inputs"] if i["quantity"] == "photolysis frequency"
    ]
    assert photo["units"] == "1/s" and "value" not in photo
    assert photo["channels"] == sorted(
        [deck + "/1", sid + "/1", sid + "/2", sid + "/6"]
    )


@pytest.mark.parametrize("source", ["e3sm", "waccm"])
def test_local_mozart_uptake_clue(tmp_path, source):
    """The shared naming clue leaves both host physics and material open."""
    catalog = ChemistryCatalog(tmp_path / "db")
    file = tmp_path / "case"
    file.write_text("Reactions\n[usr_N2O5_aer] N2O5 -> 2*HNO3\nEnd Reactions\n")
    sid = catalog.import_file(source, file, release="1", mechanism="case")
    report = catalog.requirements(sid)
    lock = tmp_path / "case.lock"
    catalog.export([sid], lock, target="lock")
    assert report == catalog.requirements(lock_path=lock)
    row = report["channels"][sid + "/usr_N2O5_aer"]
    assert row["dependencies"]["heterogeneous"] == "provisional routine name"
    assert row["host_routine"] is None
    assert {"heterogeneous_uptake", "atom_residual"} <= row["blockers"].keys()
    specs = {i["quantity"]: i for i in report["inputs"]}
    assert specs["particle state"]["status"] == "conditional"
    assert "uptake or external host rate" in specs
    assert "photolysis frequency" not in specs


@pytest.mark.parametrize("source", ["e3sm", "waccm"])
def test_mozart_uptake_survives_native_conversion(tmp_path, source):
    """A numeric rate or oxygen choice cannot verify host uptake."""
    catalog = ChemistryCatalog(tmp_path / "db")
    file = tmp_path / "case"
    lock = tmp_path / "case.lock"
    native = tmp_path / "native.json"
    balanced = "N2O5 + H2O -> 2*HNO3"
    titration = "NO + O3 -> NO2 ; 1e-12"
    for label, equation, close, converts in (
        ("usr_N2O5_aer", balanced, False, False),
        ("usr_N2O5_aer", balanced + " ; 1e-12", False, True),
        ("usr_NO2_aer", titration, False, False),
        ("usr_NO2_aer", titration, True, True),
        ("control", balanced + " ; 1e-12", False, True),
    ):
        file.write_text(f"Reactions\n[{label}] {equation}\nEnd Reactions\n")
        sid = catalog.import_file(source, file, release="1", mechanism="case")
        rid = sid + "/" + label
        original = catalog.show(rid)
        catalog.export([rid], lock, target="lock", close_oxygen=close)
        report = catalog.requirements(rid, close_oxygen=close)
        assert report == catalog.requirements(lock_path=lock)
        assert catalog.show(rid) == original
        row = report["channels"][rid]
        assert bool(row["native_reaction"]) == converts
        assert bool(report["network_issue"]) != converts
        assert bool(row["export_issue"]) != converts
        if converts:
            catalog.export([], native, lock_path=lock)
            assert len(json.loads(native.read_text())["reactions"]) == 1
        else:
            with pytest.raises(ValueError):
                catalog.export([], native, lock_path=lock)
        specs = {i["quantity"]: i for i in report["inputs"]}
        if label == "control":
            assert not row["blockers"]
            assert "heterogeneous" not in row["dependencies"]
            assert "uptake or external host rate" not in specs
            assert specs["particle state"]["status"] == "optional"
            continue
        assert (
            row["dependencies"]["heterogeneous"] == "provisional routine name"
        )
        assert "heterogeneous_uptake" in row["blockers"]
        assert specs["particle state"]["status"] == "conditional"
        assert "provisional" in specs["particle state"]["evidence"]
        uptake = specs["uptake or external host rate"]
        assert uptake["status"] == ("conditional" if converts else "required")
        if converts:
            assert set(row["blockers"]) == {"heterogeneous_uptake"}
            assert (
                specs["rate coefficient"]["evidence"] == "native gas contract"
            )


def test_unknown_laws_and_local_rate_units(tmp_path):
    """Unknown compound routines and unrelated labels provide no T or uptake."""
    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "case"
    source.write_text(
        "Fixed\nM\nEnd Fixed\nReactions\n"
        "[other_aer] NO2 + M -> NO + O + M ; UNKNOWN\nEnd Reactions\n"
    )
    sid = catalog.import_file("waccm", source, release="1", mechanism="case")
    report = catalog.requirements(sid)
    row = report["channels"][sid + "/other_aer"]
    assert "heterogeneous_uptake" not in row["blockers"]
    assert (
        next(i for i in report["inputs"] if i["quantity"] == "temperature")[
            "status"
        ]
        == "conditional"
    )
    source.write_text(
        "Description | ppm units\nNum Reactions | 2\nReaction Records\n"
        "Rxn Typ Order\n1 1 1 2.0\n2 1 2 2.0\n"
    )
    sid = catalog.import_file("camx", source, release="1", mechanism="case")
    specs = catalog.requirements(sid)["inputs"]
    assert {
        i["units"]: i["channels"] for i in specs if i["quantity"] == "source A"
    } == {"1/min": [sid + "/1"], "1/ppm/min": [sid + "/2"]}


def test_internal_errors_are_not_selection_errors(local, monkeypatch):
    """A report defect on a stored selection must retain its original type."""
    from particula.dynamics.chemistry.catalog import requirements

    catalog, first, _ = local

    def broken(_):
        raise KeyError("internal field")

    monkeypatch.setattr(requirements, "report", broken)
    with pytest.raises(KeyError, match="internal field"):
        catalog.requirements(first)


def _import_deck(catalog, source, header):
    source.write_text(
        "Description | molecular units\nNum Reactions | 3\n"
        + header
        + "Reaction Records\nRxn Typ Order\n"
        "1 1 1 0.0\n2 1 1 0.25\n3 1 1 0.0\n"
    )
    return catalog.import_file("camx", source, release="1", mechanism="case")


def test_header_evidence_and_reader_versions(tmp_path, monkeypatch):
    """Complete lists establish non-designation. Older locks stay incomplete."""
    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "deck"
    primary = "Number of Prim Photo Reactions | 0\n"
    secondary = "Number of Sec Photo Reactions | 0\n"
    for header in ("", primary, secondary, primary + secondary):
        sid = _import_deck(catalog, source, header)
        rid = sid + "/3"
        report = catalog.requirements(rid)
        lock = tmp_path / "deck.lock"
        catalog.export([rid], lock, target="lock")
        assert report == catalog.requirements(lock_path=lock)
        row = report["channels"][rid]
        state = row["dependencies"]["deck_photolysis"]
        assert state == (
            "not designated"
            if header == primary + secondary
            else "unknown, header lists absent or incomplete"
        )
        assert "photolysis" not in row["blockers"]
    header = (
        "Number of Prim Photo Reactions | 1 1\n"
        "Number of Sec Photo Reactions | 1\n"
        "ID, Prim ID, Scale | 2 1 -1.2D-1\n"
    )
    with monkeypatch.context() as patch:

        def version_six(label, primary, links, complete):
            if label in links:
                return {"deck_photolysis": "secondary"}
            if label in primary:
                return {"deck_photolysis": "primary"}
            return {}

        patch.setattr(store.camx, "_photo_metadata", version_six)
        patch.setattr(store, "LOCAL_DECK_VERSION", 6)
        old = _import_deck(catalog, source, header)
    lock = tmp_path / "old.lock"
    catalog.export([old], lock, target="lock")
    before = lock.read_bytes()
    fresh = _import_deck(catalog, source, header)
    assert store.LOCAL_DECK_VERSION > max(6, store.IMPORT_VERSION)
    assert old != fresh
    rows = catalog.requirements(lock_path=lock)["channels"]
    assert (
        rows[old + "/3"]["dependencies"]["deck_photolysis"]
        == "unknown, header designation not retained"
    )
    assert "photolysis_link" in rows[old + "/2"]["blockers"]
    assert lock.read_bytes() == before
    assert catalog.show(fresh + "/2")["metadata"]["photolysis_link"] == {
        "primary": "1",
        "scale": -0.12,
    }


@pytest.mark.parametrize(
    "primary,secondary,link",
    [
        ("1 1", "1", "2 1"),
        ("1 1", "1", "2 3 0.1"),
        ("1 1", "1", "2 2 0.1"),
        ("1 1", "1", "1 1 0.1"),
        ("1 1", "1", "4 1 0.1"),
        ("1 4", "1", "2 4 0.1"),
        ("2 1 1", "1", "2 1 0.1"),
        ("1 1", "1", "2 1 nan"),
        ("1 1", "1", "2 1 1e999"),
        ("1 1", "0", "2 1 0.1"),
        ("1 1", "2", "2 1 0.1"),
        ("1 1", "2", "2 1 0.1\n | 2 1 0.2"),
        ("1 1", "1", "2 1 0.1\n | 3 1 0.2"),
    ],
)
def test_invalid_photolysis_link(tmp_path, primary, secondary, link):
    """Invalid IDs, counts and scales cannot create a partial snapshot."""
    catalog = ChemistryCatalog(tmp_path / "db")
    header = (
        f"Number of Prim Photo Reactions | {primary}\n"
        f"Number of Sec Photo Reactions | {secondary}\n"
        f"ID, Prim ID, Scale | {link}\n"
    )
    with pytest.raises(ValueError):
        _import_deck(catalog, tmp_path / "deck", header)
    assert not catalog.search()


def test_local_cmaq_thermal_terms(tmp_path):
    """Recognize complete standard expressions without adopting host physics."""
    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "source"
    source.write_text(
        "REACTIONS[CM] =\n"
        "<F1> NO2 + HO = HNO3 # 1.80E-30 ^ -3.0 & 2.80E-11 ^ 0.0;\n"
        "<R1> HNO3 = NO2 + HO # 5.80E-27 @ -10840.0 *E<F1>;\n"
        "<R2> HNO3 = NO2 + HO # 5.80D-27 @ -10840 * E < F1 >;\n"
        "<F2> X = Y # 1^0 & 2 @ +3 & 0.6;\n"
        "<F3> X = Y # 1^0@0 &\n 2^-.5@0 & 0.6 & 1.0;\n"
        "<S1> X = Y # 3.6E-12 ^ -1.5;\n"
        "<F0> X = Y # 1^0 & 2^0;\n"
        "<F4> X = Y # 1@0 & 2^0@-0.0 & 0.6 & 1;\n"
        "<R0> X = Y # 1@0 *E<TEMP>;\n"
        "<A> X = Y # 1@-4 & UNKNOWN;\n"
        "<B> X = Y # 1@-4 *K<F1>;\n"
        "<C> X = Y # 1^-4 & 2 & 3 & 4 & 5;\n"
        "END MECH\n"
    )
    sid = catalog.import_file("cmaq", source, release="test", mechanism="case")
    report = catalog.requirements(sid)
    lock = tmp_path / "cmaq.lock"
    catalog.export([sid], lock, target="lock")
    assert report == ChemistryCatalog(read_only=True).requirements(
        lock_path=lock
    )
    required = {"F1", "R1", "R2", "F2", "F3", "S1"}
    for rid, row in report["channels"].items():
        assert "operator" not in row["dependencies"]
        assert row["export_issue"] == catalog.show(rid)["export_issue"]
        single = catalog.requirements(rid)
        assert row == single["channels"][rid]
        specs = {i["quantity"]: i for i in single["inputs"]}
        assert "collider concentration" not in specs
        assert "referenced rate" not in specs
        assert specs["pressure"]["status"] == "conditional"
        temperature = specs["temperature"]
        assert temperature["status"] == (
            "required" if row["label"] in required else "conditional"
        )
        if row["label"] in required:
            assert temperature["evidence"] == "CMAQ temperature operator"


def test_cmaq_comments_and_reference_labels(tmp_path, capsys):
    """Only thermal parameter fields supply evidence, including on replay."""
    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "source"
    required = {
        "F-1": "1.80E-30 ^ -3.0 & {falloff} 2.80E-11 ^ 0.0",
        "F:2": "1.80E-30^0 & (falloff) 2.80E-11^-3",
        "R1": "5.80E-27 @ -10840 *E<F-1>",
        "R2": "5.80E-27 @ -10840 *E<F:2>",
        "R3": "5.8E-27 @ -10840 * E < F {label} @4 >",
    }
    conditional = {
        "F@4": "1^0 & {ignore ^2@3} 2@0 & 0.6 & 1",
        "F^5": "1@0 & (ignore @4^5) 2^0",
        "R4": "1@0 *E<F@4>",
        "R5": "1@0 *E<F^5>",
        "R6": "1@0 *E<F (ignore ^3) @4>",
        "empty": "1@-4 *E<{comment}>",
        "broken": "1@-4 *E<F<1>>",
        "unclosed": "1^-4 & (falloff 2@0",
        "split": "1^0{comment}4 & 2@0",
        "opaque": "1^-4 & UNKNOWN(comment)",
    }
    cases = required | conditional
    source.write_text(
        "REACTIONS[CM] =\n"
        + "".join(f"<{k}> X = Y # {v};\n" for k, v in cases.items())
        + "END MECH\n"
    )
    sid = catalog.import_file("cmaq", source, release="test", mechanism="case")
    report = catalog.requirements(sid)
    lock = tmp_path / "cmaq.lock"
    catalog.export([sid], lock, target="lock")
    before = lock.read_bytes()
    assert report == catalog.requirements(lock_path=lock)
    main(["chem", "requirements", "--lock", str(lock), "--json"])
    assert json.loads(capsys.readouterr().out) == report
    assert lock.read_bytes() == before
    for label, expr in cases.items():
        rid = sid + "/" + label
        row = report["channels"][rid]
        shown = catalog.show(rid)
        assert row["raw_expression"] == shown["expression"] == expr
        assert row["export_issue"] == shown["export_issue"]
        assert "operator" not in row["dependencies"]
        single = catalog.requirements(rid)
        assert single["channels"][rid] == row
        (temp,) = [
            i for i in single["inputs"] if i["quantity"] == "temperature"
        ]
        assert temp["status"] == (
            "required" if label in required else "conditional"
        )


def test_unknown_local_operators(tmp_path):
    """Names and numbers cannot establish a pinned host operator."""
    catalog = ChemistryCatalog(tmp_path / "db")
    source = tmp_path / "source"
    source.write_text(
        "REACTIONS[CM] =\n<HAL_Ozone> O3 = %H # 1@-4 & 2@3 & 4;\n"
        "<R045> X = Y %9 # 1@-4 & 2@3;\nEND MECH\n"
    )
    a = catalog.import_file("cmaq", source, release="test", mechanism="case")
    source.write_text(
        "Description | molecular units\nNum Reactions | 2\nReaction Records\n"
        "Rxn Typ Order\n1 5 2 1 2 3 4 5\n2 7 2 1 2 3 4 5 6 7 8\n"
    )
    b = catalog.import_file("camx", source, release="test", mechanism="case")
    report = catalog.requirements([a, b])
    for row in report["channels"].values():
        assert "operator" not in row["dependencies"]
    for i in report["inputs"]:
        assert i["quantity"] not in {
            "daylight",
            "referenced rate",
            "collider concentration",
        }
        if i["quantity"] in {"temperature", "pressure"}:
            assert i["status"] == "conditional"
