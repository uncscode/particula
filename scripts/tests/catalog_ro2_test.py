"""Offline MCM v3.3.1 permutation diagnostics and denial boundaries."""

import json
from decimal import Decimal

import pytest
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.catalog.ro2 import (
    C66O2_LOCK,
    _branch,
    diagnose_c66o2,
)
from particula.dynamics.chemistry.catalog.store import _fingerprint
from scripts import audit_chemistry_catalog as audit

UNITS = "molecule/cm^3"


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """Install the checked-in data without accessing York or GitHub."""
    work = tmp_path_factory.mktemp("ro2")
    catalog = ChemistryCatalog(work / "db")
    snapshots = audit._install(catalog, work / "assets")
    return catalog, snapshots["mcm-full"], snapshots["mcm"]


@pytest.fixture
def lock(release, tmp_path):
    """Use the public lock writer with the actual full pool."""
    catalog, full, _ = release
    path = tmp_path / "mcm.lock"
    catalog.export([full["id"] + "/1000"], path, target="lock")
    return path


def _near(value):
    return pytest.approx(float(value), rel=2e-15, abs=0)


@pytest.mark.parametrize(
    "x,y,z,total",
    [(2, 3, 5, 10), (2, 7, 5, 14), (4, 7, 5, 16), (0, 3, 5, 8), (0, 0, 0, 0)],
)
def test_hand_sum(lock, release, x, y, z, total):
    """Check a three-slot sum then require explicit zeros in the full pool."""
    _, full, _ = release
    small = {"C66O2": x * 10**8, "CH3O2": y * 10**8, "C2H5O2": z * 10**8}
    state = dict.fromkeys(full["RO2"], 0)
    assert small.keys() <= state.keys()
    state.update(small)
    result = diagnose_c66o2(
        lock, units=UNITS, concentrations=list(state.items())
    )
    pooled, k, progress, dk, dr = _branch(small, None)
    # Decimal expansion of the quadratic in units of 10^8 molecule/cm^3.
    b = Decimal("5.04e-13")
    assert pooled == result.pool == total * 10**8
    assert k == result.coefficient == _near(b * total * 10**8)
    assert (
        progress
        == result.progress
        == _near(b * (x * x + x * y + x * z) * 10**16)
    )
    assert (
        result.d_coefficient.keys() == result.d_progress.keys() == state.keys()
    )
    for name in state:
        expected = 2 * x + y + z if name == "C66O2" else x
        assert result.d_coefficient[name] == _near(b)
        assert result.d_progress[name] == _near(b * expected * 10**8)
        if name in small:
            assert dk[name] == result.d_coefficient[name]
            assert dr[name] == result.d_progress[name]

    fixed = diagnose_c66o2(
        lock,
        units=UNITS,
        concentrations=[("C66O2", x * 10**8)],
        prescribed_ro2=total * 10**8,
    )
    assert fixed.coefficient == k and fixed.progress == progress
    assert fixed.d_coefficient == {"C66O2": 0, "RO2": _near(b)}
    assert fixed.d_progress == {"C66O2": k, "RO2": _near(b * x * 10**8)}


@pytest.mark.parametrize(
    "reactant,total",
    [
        (2**53 + 1, 2**53),
        (2**53 + 1, float(2**53)),
        (float(2**53 + 4), 2**53 + 3),
    ],
)
def test_prescribed_inclusion_before_rounding(lock, reactant, total):
    """Reject an undersized pool even if both densities round identically."""
    assert total < reactant and float(total) == float(reactant)
    with pytest.raises(ValueError, match="must include C66O2"):
        diagnose_c66o2(
            lock,
            units=UNITS,
            concentrations=[("C66O2", reactant)],
            prescribed_ro2=total,
        )

    # Equality and the reverse ordering remain valid at the same precision.
    for x, pool in ((reactant, reactant), (total, reactant)):
        result = diagnose_c66o2(
            lock,
            units=UNITS,
            concentrations=(("C66O2", x),),
            prescribed_ro2=pool,
        )
        assert type(result.pool) is float and result.pool == float(pool)
        assert result.coefficient == _near(Decimal("5.04e-13") * Decimal(pool))
        assert result.progress == _near(
            Decimal("5.04e-13") * Decimal(pool) * Decimal(x)
        )


def test_all_slots_and_fresh_stages(lock, release):
    """Vary a nonreacting slot and the shared slot in the same caller list."""
    _, full, _ = release
    names = full["RO2"]
    assert len(names) == len(set(names)) == 1228 and "HO2" not in names
    assert (
        _fingerprint(names)
        == "43179d03de123b7e29b44ddb0467252c42a5153ebbc4eeaf427d68e0ef1e752d"
    )
    state = [(n, i * 100000) for i, n in enumerate(names, 1)]

    def sample():
        return diagnose_c66o2(lock, units=UNITS, concentrations=state)

    base = sample()
    assert base.pool == 1228 * 1229 * 50000
    state.reverse()
    assert sample() == base
    for name in ["IPGLOOB", "C66O2"]:
        i = next(i for i, entry in enumerate(state) if entry[0] == name)
        value = state[i][1]
        h = 50000
        state[i] = name, value + h
        high = sample()
        state[i] = name, value - h
        low = sample()
        state[i] = name, value
        assert high.pool == base.pool + h and low.pool == base.pool - h
        for field, slope in (
            ("coefficient", base.d_coefficient),
            ("progress", base.d_progress),
        ):
            difference = (getattr(high, field) - getattr(low, field)) / (2 * h)
            assert difference == pytest.approx(slope[name], rel=1e-9, abs=0)
    assert sample() == base


def test_fractional_pool(lock, release):
    """Keep sub-ulp contributions when the shared reactant dominates."""
    _, full, _ = release
    x = 2**53
    state = [("C66O2", x)]
    state.extend((name, 0.125) for name in full["RO2"] if name != "C66O2")
    assert len(state) == 1228
    total = Decimal(x) + 1227 * Decimal("0.125")
    branch = Decimal("8.40e-13") * Decimal("0.6")
    dynamic = diagnose_c66o2(lock, units=UNITS, concentrations=state)
    assert dynamic == diagnose_c66o2(
        lock, units=UNITS, concentrations=state[::-1]
    )
    fixed = diagnose_c66o2(
        lock, units=UNITS, concentrations=state[:1], prescribed_ro2=float(total)
    )
    # The prescribed input has already rounded up by 0.625 molecule/cm³.
    prescribed = Decimal(float(total))
    for result, pool in ((dynamic, total), (fixed, prescribed)):
        assert result.pool == float(pool)
        assert result.coefficient == _near(branch * pool)
        assert result.progress == _near(branch * pool * x)
        assert result.source_atom_delta == {"O": -1}
        assert set(result.material_blockers) == {"atom_residual", "partner"}
    for name, _ in state:
        assert dynamic.d_coefficient[name] == _near(branch)
        slope = branch * (x + total if name == "C66O2" else x)
        assert dynamic.d_progress[name] == _near(slope)
    assert fixed.d_coefficient == {"C66O2": 0, "RO2": _near(branch)}
    assert fixed.d_progress == {
        "C66O2": _near(branch * prescribed),
        "RO2": _near(branch * x),
    }
    with pytest.raises(ValueError, match="duplicate"):
        diagnose_c66o2(lock, units=UNITS, concentrations=state + state[:1])


def test_selection_and_material(lock, release, tmp_path):
    """A rate cannot close a partner transfer or enable oxygen repair."""
    catalog, full, _ = release
    rid = full["id"] + "/1000"
    report = catalog.requirements(lock_path=lock)
    assert report["selection_sha256"] == C66O2_LOCK
    row = report["channels"][rid]
    assert row["source_id"] == full["source_snapshot"] + "/1000"
    assert row["line"] == 7245 and row["raw_expression"] == "8.40E-13*0.6*RO2"
    assert (
        row["revision"]
        == "9d083e088d082bf13de1a29e340a2a708e079b7423180f4fbdab68958a9e49a7"
    )
    assert row["dependencies"]["ro2_pool"]["shared_reactants"] == ["C66O2"]
    specs = {i["quantity"]: i for i in report["inputs"]}
    assert (
        specs["RO2 members"]["status"]
        == specs["prescribed RO2"]["status"]
        == "conditional"
    )
    assert specs["C66O2"]["units"] == specs["RO2 pool"]["units"] == UNITS
    assert specs["rate coefficient"]["units"] == "1/s"
    assert specs["reaction flux"]["units"] == "molecule/cm^3/s"
    (exchange,) = [
        item
        for item in report["inputs"]
        if item["provider"] in {"host", "measurement"}
    ]
    assert exchange["quantity"] == "material exchange"
    assert exchange["channels"] == [rid]
    assert exchange["status"] == "conditional"
    assert exchange["role"] == "external"
    assert exchange["range"] == "finite signed"
    combined = catalog.requirements([rid, full["id"] + "/9885"])
    assert [
        item
        for item in combined["inputs"]
        if item["quantity"] == "material exchange" and rid in item["channels"]
    ] == [exchange]
    result = diagnose_c66o2(
        lock, units=UNITS, concentrations=[("C66O2", 1)], prescribed_ro2=2
    )
    assert result.progress > 0
    assert result.source_atom_delta == {"O": -1}
    assert set(result.material_blockers) == {"atom_residual", "partner"}
    assert row["native_reaction"] is None and report["network_issue"]
    with pytest.raises(IncompatibleBoxInputError, match="source rate"):
        bind_closed_box(lock_path=lock, inputs={})
    for oxygen in (False, True):
        with pytest.raises(ValueError, match="source rate"):
            catalog.export([rid], tmp_path / "native", close_oxygen=oxygen)
    assert not (tmp_path / "native").exists()


def test_mixed_sources(release):
    """Identical expressions have distinct pools, revisions and owners."""
    catalog, full, subset = release
    assert "C66O2" in full["RO2"] and "C66O2" not in subset["RO2"]
    assert not catalog.search(snapshot=subset["id"], species="C66O2")
    ids = [full["id"] + "/2741", subset["id"] + "/114"]
    report = catalog.requirements(ids)
    a, b = (report["channels"][rid] for rid in ids)
    assert a["equation"] == b["equation"] == "HOCH2CO3 = HCHO + HO2"
    assert a["raw_expression"] == b["raw_expression"]
    assert a["revision"] != b["revision"]
    assert any(c["kind"] == "overlap" for c in report["conflicts"])
    pools = [
        item for item in report["inputs"] if item["quantity"] == "RO2 pool"
    ]
    assert sorted(item["channels"] for item in pools) == sorted(
        [[rid] for rid in ids]
    )
    for row, count in [(a, 1228), (b, 68)]:
        assert row["dependencies"]["ro2_pool"]["member_count"] == count
        assert "ro2_diagnostic" not in row["dependencies"]


@pytest.mark.parametrize(
    "edit",
    [
        "omit",
        "duplicate",
        "rename",
        "order",
        "subset",
        "revision",
        "importer",
        "file",
        "expression",
        "identity",
        "oxygen",
    ],
)
def test_rehashed_edits(lock, release, edit):
    """A new consistent checksum cannot authorize altered evidence."""
    data = json.loads(lock.read_bytes())
    data.pop("sha256")
    (snapshot,) = data["snapshots"].values()
    members = snapshot["RO2"]
    row = data["reactions"][0]
    changed = {
        "omit": members[:-1],
        "duplicate": [*members, members[0]],
        "rename": [members[0] + "_new", *members[1:]],
        "order": members[::-1],
        "subset": release[2]["RO2"],
    }
    if edit in changed:
        snapshot["RO2"] = changed[edit]
    elif edit == "revision":
        row["revision"] = "different"
    elif edit == "importer":
        snapshot["importer_version"] += 1
    elif edit == "file":
        snapshot["files"][1]["sha256"] = "changed"
    elif edit == "expression":
        row["expression"] = "untrusted(RO2)"
    elif edit == "identity":
        del row["metadata"]["elements"]["C66O"]
    else:
        data["close_oxygen"] = True
    data["sha256"] = _fingerprint(data)
    lock.write_text(json.dumps(data))
    report = release[0].requirements(lock_path=lock)
    (channel,) = report["channels"].values()
    assert "ro2_diagnostic" not in channel["dependencies"]
    if edit == "identity":
        assert channel["unknown"] == ["C66O"]
        assert channel["source_atom_delta"] is None
    with pytest.raises(ValueError, match="isolated"):
        diagnose_c66o2(
            lock, units=UNITS, concentrations=[("C66O2", 0)], prescribed_ro2=0
        )


def test_invalid_state(lock, release):
    """Reject omissions even at zero, unknown slots and multiple owners."""
    catalog, full, subset = release
    state = [(n, 0) for n in full["RO2"]]
    x = [("C66O2", 0)]
    for bad in [
        [],
        state[:-1],
        state + x,
        [("renamed", 0), *state[1:]],
        [(n, 0) for n in subset["RO2"]],
        dict(state),
        ["C66O2"],
        [(None, 1)],
    ]:
        with pytest.raises(ValueError):
            diagnose_c66o2(lock, units=UNITS, concentrations=bad)
    for bad in [state, [], x + x, [("CH3O2", 0)], [("C66O2", 1)]]:
        with pytest.raises(ValueError):
            diagnose_c66o2(
                lock, units=UNITS, concentrations=bad, prescribed_ro2=0
            )
    for bad in [
        -1,
        True,
        "3",
        {},
        [],
        float("nan"),
        float("inf"),
        10**500,
        1e-320,
    ]:
        with pytest.raises(ValueError):
            diagnose_c66o2(
                lock, units=UNITS, concentrations=x, prescribed_ro2=bad
            )
        with pytest.raises(ValueError):
            diagnose_c66o2(
                lock,
                units=UNITS,
                concentrations=[("C66O2", bad)],
                prescribed_ro2=1,
            )
    with pytest.raises(ValueError, match="overflow"):
        diagnose_c66o2(
            lock, units=UNITS, concentrations=[(n, 1e308) for n in full["RO2"]]
        )
    with pytest.raises(ValueError, match="range"):
        diagnose_c66o2(
            lock,
            units=UNITS,
            concentrations=[("C66O2", 1e200)],
            prescribed_ro2=1e200,
        )
    with pytest.raises(ValueError, match="molecule"):
        diagnose_c66o2(
            lock, units="mol/m^3", concentrations=x, prescribed_ro2=0
        )
    for sid, label in [
        (subset["id"], "114"),
        (full["id"], "2741"),
        (full["id"], "998"),
        (full["id"], "1001"),
    ]:
        catalog.export([sid + "/" + label], lock, target="lock")
        with pytest.raises(ValueError, match="isolated"):
            diagnose_c66o2(
                lock, units=UNITS, concentrations=x, prescribed_ro2=0
            )


def test_named_dependencies(release):
    """Resolve hidden temperature and count a compound pool row only once."""
    catalog, full, _ = release
    sid = full["id"]
    ids = [sid + "/" + n for n in ("68", "998", "12775", "12814", "9885")]
    report = catalog.requirements(ids)
    thermal, named, twice, fixed, balanced = (
        report["channels"][i] for i in ids
    )
    assert named["metadata"]["rate_definitions"] == {"KRO2NO3": "2.3E-12"}
    assert "ro2_pool" not in named["dependencies"]
    assert "TEMP" not in thermal["raw_expression"]
    assert thermal["dependencies"]["ro2_pool"]["constants_mcm_lines"] == {
        "KCH3O2": 69
    }
    assert fixed["dependencies"]["ro2_pool"]["constants_mcm_lines"] == {
        "K298CH3O2": 66
    }
    assert twice["raw_expression"].count("RO2") == 2
    assert (
        balanced["source_atom_delta"] == {}
        and "partner" in balanced["blockers"]
    )
    (pool,) = [r for r in report["inputs"] if r["quantity"] == "RO2 pool"]
    assert pool["channels"] == sorted(set(ids) - {ids[1]})
    assert any(
        r["quantity"] == "temperature"
        and r["status"] == "required"
        and ids[0] in r["channels"]
        for r in report["inputs"]
    )
