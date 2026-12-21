"""Preflight, ownership and offline replay at the catalog box boundary."""

import copy
import json
import math
from array import array
from collections import UserList
from fractions import Fraction

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog import ChemistryCatalog, store
from particula.dynamics.chemistry.catalog.cli import main
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    MissingBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.catalog.gas_box import _amount
from particula.dynamics.chemistry.process import ChemistrySolver, _GasBoxSolver
from particula.dynamics.chemistry.tests.budget_cases import budget_report
from particula.execution.ode import ODEProblem


@pytest.fixture
def lock(tmp_path, monkeypatch):
    """Prepare a local selection with no database available during replay."""
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(tmp_path / "absent"))
    catalog = ChemistryCatalog(tmp_path / "catalog")
    source = tmp_path / "source"
    source.write_text(
        "Reactions\n[t] NO + O3 -> NO2 + O2 ; 3e-12,-1500\nEnd Reactions\n"
    )
    sid = catalog.import_file("waccm", source, release="1", mechanism="test")
    path = tmp_path / "study.lock"
    catalog.export([sid], path, target="lock")
    return path


@pytest.fixture
def inputs():
    """A reordered dry-air inventory with nonzero products and inert gas."""
    return {
        "format": "particula.closed-gas-inputs/1",
        "temperature_K": 300,
        "duration_s": 3,
        "pressure_Pa": 92000,
        "water_pressure_Pa": 2000,
        "units": "ppm",
        "air_basis": "dry",
        "provenance": "illustrative gas inventory",
        "columns": [
            dict(
                name=name,
                molar_mass_kg_per_mol=mass,
                initial=i,
                saturation_ratio=0.01 * i,
            )
            for i, (name, mass) in enumerate(
                [
                    ("NO", 0.030006),
                    ("N2", 0.028014),
                    ("O2", 0.031998),
                    ("O3", 0.047997),
                    ("NO2", 0.046005),
                ]
            )
        ],
    }


def test_offline_round_trip(lock, inputs, tmp_path, capsys):
    """Retain initial state, lock, cache, and input file through CLI replay."""
    original = copy.deepcopy(inputs)
    src = tmp_path / "inputs.json"
    src.write_text(json.dumps(inputs))
    paths = [src, lock, tmp_path / "source", tmp_path / "catalog"]
    before = [p.read_bytes() for p in paths]
    out = tmp_path / "saved.json"
    args = ["chem", "bind", "--json", "--lock", str(lock), "--inputs"]
    main([*args, str(src), "--output", str(out)])
    expected = json.loads(capsys.readouterr().out)
    assert expected["selection_sha256"] == json.loads(before[1])["sha256"]
    assert expected["species_map"]["gas:O2"]["column"] == 2
    assert expected["species_map"]["gas:O2"]["role"] == "product"
    assert "gas:N2" not in expected["species_map"]
    main([*args, str(out)])
    assert json.loads(capsys.readouterr().out) == expected
    box = bind_closed_box(lock_path=lock, inputs=inputs)
    assert inputs == original
    assert box.to_dict() == expected
    np.testing.assert_allclose(
        box.environment.saturation_ratio, [[0, 0.01, 0.02, 0.03, 0.04]]
    )
    box.gas.concentration[:] = 1
    box.environment.temperature[:] = 275
    box.to_dict()["inputs"].clear()
    assert inputs == original
    replayed = tmp_path / "again.json"
    box.save(replayed)
    assert replayed.read_bytes() == out.read_bytes()
    for dest in paths:
        with pytest.raises(FileExistsError):
            box.save(dest)
    assert not (tmp_path / "absent").exists()
    assert [p.read_bytes() for p in paths] == before


@pytest.mark.parametrize(
    "field",
    [
        "temperature_K",
        "pressure_Pa",
        "duration_s",
        "units",
        "air_basis",
        "water_pressure_Pa",
        "columns",
        "provenance",
    ],
)
def test_missing(lock, inputs, field):
    """No implicit pressure, water, time, or concentration basis."""
    del inputs[field]
    with pytest.raises(MissingBoxInputError, match=field):
        bind_closed_box(lock_path=lock, inputs=inputs)


@pytest.mark.parametrize(
    "field", ["name", "molar_mass_kg_per_mol", "initial", "saturation_ratio"]
)
def test_missing_product_input(lock, inputs, field):
    """Product-only columns need the same explicit inputs as reactants."""
    del inputs["columns"][2][field]
    with pytest.raises(MissingBoxInputError, match=field):
        bind_closed_box(lock_path=lock, inputs=inputs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature_K", 0),
        ("duration_s", -1),
        ("pressure_Pa", None),
        ("duration_s", True),
        ("water_pressure_Pa", 92000),
        ("water_pressure_Pa", -1),
        ("temperature_K", [300]),
        ("pressure_Pa", float("nan")),
        ("units", "g/m^3"),
        ("units", []),
        ("columns", {}),
        ("columns", [[]]),
        ("columns", []),
        ("air_basis", "ambient"),
        ("forcing", {}),
        ("provenance", ""),
    ],
)
def test_invalid_scenario(lock, inputs, field, value):
    """Invalid dimensions, units, forcing and nonphysical data fail early."""
    inputs[field] = value
    before = json.dumps(inputs)
    with pytest.raises(IncompatibleBoxInputError):
        bind_closed_box(lock_path=lock, inputs=inputs)
    assert json.dumps(inputs) == before


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("initial", -1),
        ("initial", True),
        ("initial", "0"),
        ("initial", [1]),
        ("initial", 1e7),
        ("initial", float("inf")),
        ("initial", 5e-324),
        ("name", "NO"),
        ("name", ""),
        ("name", " O2"),
        ("name", "HO"),
        ("saturation_ratio", -1),
        ("molar_mass_kg_per_mol", 0),
        ("molar_mass_kg_per_mol", 31.998),
    ],
)
def test_invalid_column(lock, inputs, field, value):
    """Reject duplicate ownership and bad values before constructing a box."""
    inputs["columns"][2][field] = value
    with pytest.raises(IncompatibleBoxInputError):
        bind_closed_box(lock_path=lock, inputs=inputs)


def test_dry_water_column(lock, inputs):
    """An evolving water column must agree with the initial dry conversion."""
    water = inputs["columns"][1]
    water.update(name="H2O", molar_mass_kg_per_mol=0.018015)
    with pytest.raises(IncompatibleBoxInputError, match="water_pressure_Pa"):
        bind_closed_box(lock_path=lock, inputs=inputs)
    water["initial"] = 1e6 * 2000 / 90000
    bind_closed_box(lock_path=lock, inputs=inputs)


def test_balanced_but_wrong_masses(lock, inputs):
    """An overall scale error evades balance alone."""
    for column in inputs["columns"]:
        column["molar_mass_kg_per_mol"] *= 1000
    with pytest.raises(IncompatibleBoxInputError, match="molar mass"):
        bind_closed_box(lock_path=lock, inputs=inputs)


def test_malformed_lock(lock, inputs):
    """Even with a fresh checksum, a Boolean is no stoichiometric number."""
    record = json.loads(lock.read_bytes())
    del record["sha256"]
    record["reactions"][0]["reactants"]["NO"] = True
    record["sha256"] = store._fingerprint(record)
    lock.write_text(json.dumps(record))
    with pytest.raises(IncompatibleBoxInputError, match="invalid coefficient"):
        bind_closed_box(lock_path=lock, inputs=inputs)


def test_replay_mismatch(lock, inputs):
    """Reject both edited derived values and a different valid selection."""
    record = bind_closed_box(lock_path=lock, inputs=inputs).to_dict()
    changed = copy.deepcopy(record)
    changed["initial_kg_m3"][0] = 10
    with pytest.raises(IncompatibleBoxInputError, match="recomputed"):
        bind_closed_box(lock_path=lock, inputs=changed)
    other = lock.with_name("other")
    catalog = ChemistryCatalog(lock.parent / "catalog")
    catalog.export(
        list(json.loads(lock.read_bytes())["snapshots"]),
        other,
        target="lock",
        close_oxygen=True,
    )
    with pytest.raises(IncompatibleBoxInputError, match="selection_sha256"):
        bind_closed_box(lock_path=other, inputs=record)


def test_cli_errors(lock, inputs, tmp_path, capsys):
    """Typed JSON failures leave both the destination and selection alone."""
    before = lock.read_bytes()
    src = tmp_path / "inputs.json"
    dest = tmp_path / "result"
    inputs["columns"].pop(2)
    for raw, kind, message in [
        (json.dumps(inputs), "MissingBoxInputError", "gas:O2"),
        (
            json.dumps(inputs).replace('"initial": 0', '"initial": 1e-400'),
            "IncompatibleBoxInputError",
            "underflows",
        ),
        (
            '{"units":"ppm","units":"ppb"}',
            "IncompatibleBoxInputError",
            "duplicate key",
        ),
    ]:
        src.write_text(raw)
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    "chem",
                    "bind",
                    "--lock",
                    str(lock),
                    "--inputs",
                    str(src),
                    "--output",
                    str(dest),
                    "--json",
                ]
            )
        assert exc.value.code == 2
        error = json.loads(capsys.readouterr().err)
        assert error["type"] == kind and message in error["error"]
        assert not dest.exists() and lock.read_bytes() == before


@pytest.mark.parametrize(
    ("labels", "reason"),
    [
        (["usr_NO2_aer"], "heterogeneous_uptake"),
        (["first", "second"], "parallel"),
    ],
)
def test_exportable_with_unresolved_requirements(
    tmp_path, inputs, labels, reason
):
    """Successful native conversion alone does not establish a closed box."""
    catalog = ChemistryCatalog(tmp_path / "catalog")
    source = tmp_path / "source"
    source.write_text(
        "Reactions\n"
        + "".join(
            f"[{label}] NO + O3 -> NO2 + O2 ; 3e-12,-1500\n" for label in labels
        )
        + "End Reactions\n"
    )
    sid = catalog.import_file("waccm", source, release="1", mechanism="test")
    lock = tmp_path / "case.lock"
    catalog.export([sid], lock, target="lock")
    assert not catalog.requirements(lock_path=lock)["network_issue"]
    if len(labels) == 1:
        catalog.export([], tmp_path / "inspection.json", lock_path=lock)
        # The host requirement must also surface without a proposed state.
        with pytest.raises(IncompatibleBoxInputError, match=reason) as absent:
            bind_closed_box(lock_path=lock, inputs={})
        assert absent.value.field == f"{sid}/{labels[0]}"
    with pytest.raises(IncompatibleBoxInputError, match=reason) as error:
        bind_closed_box(lock_path=lock, inputs=inputs)
    expected = "selection" if len(labels) > 1 else f"{sid}/{labels[0]}"
    assert error.value.field == expected


@pytest.mark.parametrize(
    "expression, quantity",
    [("J(1)", "photolysis frequency"), ("C_H2O", "water concentration")],
)
def test_unresolved_forcing_in_convertible_lock(
    lock, inputs, expression, quantity
):
    """A numeric rate cannot replace required measurement or host inputs."""
    record = json.loads(lock.read_bytes())
    del record["sha256"]
    record["reactions"][0]["expression"] = expression
    record["sha256"] = store._fingerprint(record)
    lock.write_text(json.dumps(record))
    with pytest.raises(IncompatibleBoxInputError, match=quantity) as error:
        bind_closed_box(lock_path=lock, inputs=inputs)
    assert error.value.field == quantity
    dest = lock.with_name("prior.json")
    dest.write_bytes(b"previous")
    before = lock.read_bytes()
    with pytest.raises(ValueError, match=quantity) as failed:
        ChemistryCatalog(read_only=True).export([], dest, lock_path=lock)
    assert record["reactions"][0]["id"] in str(failed.value)
    assert dest.read_bytes() == b"previous" and lock.read_bytes() == before


@pytest.mark.parametrize(
    "ppb",
    [
        [31, 60, 15, 209500000, 790499894],
        [1, 1, 0, 209000000, 790999998],
    ],
)
@pytest.mark.parametrize(
    "units, divisor", [("ppb", 1), ("ppm", 1000), ("mol/mol", 10**9)]
)
@pytest.mark.parametrize("basis", ["wet", "dry"])
def test_full_inventory(lock, inputs, ppb, units, divisor, basis):
    """A complete inventory stays complete across basis, order and units."""
    inputs.update(units=units, air_basis=basis)
    columns = {c["name"]: c for c in inputs["columns"]}
    names = ["NO", "O3", "NO2", "O2", "N2"]
    for name, amount in zip(names, ppb, strict=True):
        columns[name]["initial"] = amount / divisor
    if basis == "wet":
        del inputs["water_pressure_Pa"]
    else:
        # Water is additional to the dry denominator.
        columns["H2O"] = dict(
            name="H2O",
            molar_mass_kg_per_mol=0.018015,
            initial=(2000 / 90000) * 1e9 / divisor,
            saturation_ratio=0,
        )
        names.append("H2O")
    for order in (names, names[::-1]):
        inputs["columns"] = [columns[name] for name in order]
        original = copy.deepcopy(inputs)
        box = bind_closed_box(lock_path=lock, inputs=inputs)
        assert box.to_dict()["inputs"] == original == inputs
        assert box.gas.name == order
        # A 10^-14 excess in mol/mol is already well beyond roundoff.
        columns["NO"]["initial"] = (ppb[0] + 1e-5) / divisor
        with pytest.raises(IncompatibleBoxInputError, match="exceeds one"):
            bind_closed_box(lock_path=lock, inputs=inputs)
        columns["NO"]["initial"] = ppb[0] / divisor


def test_failed_save_can_retry(lock, inputs, tmp_path, monkeypatch):
    """Failure after a partial write must leave the destination available."""
    from pathlib import Path

    box = bind_closed_box(lock_path=lock, inputs=inputs)
    dest = tmp_path / "record.json"
    before = set(tmp_path.iterdir())
    original = Path.open

    def fail(path, *args, **kwargs):
        with original(path, *args, **kwargs) as stream:
            stream.write("partial")
            raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", fail)
        with pytest.raises(OSError, match="disk full"):
            box.save(dest)
    assert set(tmp_path.iterdir()) == before
    box.save(dest)
    assert json.loads(dest.read_bytes()) == box.to_dict()


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        (dict(volume_m3=0), "volume_m3"),
        (dict(volume_m3=-1), "volume_m3"),
        (dict(volume_m3=True), "volume_m3"),
        (dict(volume_m3=float("inf")), "volume_m3"),
        (dict(volume_m3=5e-324), "numeric range"),
        (dict(prescribed="NO"), "sequence"),
        (dict(prescribed=["NO", "NO"]), "duplicate"),
        (dict(prescribed=["N2"]), "bound gas"),
        (dict(prescribed=["gas:NO"]), "bound gas"),
        (dict(prescribed={"NO": -1}), "sequence"),
        (dict(solver=None), "ChemistrySolver"),
        (dict(solver=ChemistrySolver(method="ros3")), "rk23"),
        (dict(solver=ChemistrySolver(atol=(1e-12,) * 4)), "scalar atol"),
    ],
)
def test_incompatible_exchange(lock, inputs, override, reason):
    """Reject conflicting owners, unrelated lanes and unsupported controls."""
    original = copy.deepcopy(inputs)
    options = dict(volume_m3=1, prescribed=["NO"]) | override
    with pytest.raises(
        (ValueError, TypeError)
        if "solver" in override
        else IncompatibleBoxInputError,
        match=reason,
    ):
        budget_report(lock_path=lock, inputs=inputs, **options)
    assert inputs == original


def test_prescribed_preflight(lock, inputs):
    """Targets use the same validation and provenance as all other inputs."""
    args = dict(lock_path=lock, inputs=inputs, volume_m3=1, prescribed=["NO"])
    inputs["columns"][0]["initial"] = -1
    with pytest.raises(IncompatibleBoxInputError, match="NO.initial"):
        budget_report(**args)
    del inputs["columns"][0]["initial"]
    with pytest.raises(MissingBoxInputError, match="initial"):
        budget_report(**args)
    lock.write_text(
        lock.read_text().replace(
            '"close_oxygen": false', '"close_oxygen": true'
        )
    )
    with pytest.raises(IncompatibleBoxInputError, match="checksum"):
        budget_report(**args)


def test_exchange_rollback(lock, inputs):
    """Exhaust the budget after one accepted step, then replay from scratch."""
    inputs["columns"][0]["initial"] = 1
    args = dict(lock_path=lock, inputs=inputs, volume_m3=3, prescribed=["NO2"])
    expected = budget_report(**args)
    before = copy.deepcopy(inputs), lock.read_bytes()
    with pytest.raises(RuntimeError, match="gas box trial budget exceeded"):
        budget_report(**args, solver=ChemistrySolver(max_trials=1))
    assert before == (inputs, lock.read_bytes())
    retry = budget_report(**args)
    assert retry == expected
    assert retry["species"]["NO2"]["replacement"]["kg"] < 0
    checksum = retry.pop("sha256")
    assert checksum == store._fingerprint(retry)
    retry["box"]["inputs"]["columns"].clear()
    assert before == (inputs, lock.read_bytes())


def test_preserve_mass_input(lock, inputs):
    """A fixed kg/m³ target survives even an inexact molar round trip."""
    del inputs["air_basis"], inputs["water_pressure_Pa"]
    inputs["units"] = "kg/m^3"
    for column in inputs["columns"]:
        column["initial"] *= 1e-10
    inputs["columns"][0]["initial"] = 7e-12
    run = budget_report(
        lock_path=lock, inputs=inputs, volume_m3=3, prescribed=["NO"]
    )
    row = run["species"]["NO"]
    assert row["initial"]["kg_m3"] == row["final"]["kg_m3"] == 7e-12
    assert row["final"]["kg_m3"] == run["final_kg_m3"][0]
    for field in ("initial", "final"):
        total = math.fsum(s[field]["kg_m3"] for s in run["species"].values())
        assert total == run["mass_kg"]["per_m3"][field]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rtol", np.float32(1e-9)),
        ("rtol", np.int64(0)),
        ("atol", np.float32(1e-15)),
        ("first_step", np.float32(1e-3)),
        ("min_step", np.float32(1e-12)),
        ("max_step", np.int64(1)),
    ],
)
def test_scalar_controls(lock, inputs, field, value):
    """Record exactly the controls used, even for NumPy scalar inputs."""
    inputs["columns"][0]["initial"] = 1
    run = budget_report(
        lock_path=lock,
        inputs=inputs,
        volume_m3=3,
        prescribed=["NO"],
        solver=ChemistrySolver(**{field: value}),
    )
    saved = json.loads(json.dumps(run))
    assert saved["solver"][field] == float(value)
    assert saved["sha256"] == run["sha256"]


@pytest.mark.parametrize(
    "field", ["rtol", "atol", "min_step", "first_step", "max_step"]
)
@pytest.mark.parametrize("value", [True, np.bool_(True)])
def test_boolean_controls(field, value):
    """Reject booleans before conversion to numerical tolerances or times."""
    with pytest.raises(ValueError, match=field):
        ChemistrySolver(**{field: value})


@pytest.mark.parametrize("value", [True, np.bool_(True)])
def test_mixed_atol(value):
    """A Boolean in a mixed sequence must fail before promotion to float."""
    with pytest.raises(ValueError, match="atol"):
        ChemistrySolver(atol=(1e-12, value))


def test_rejected_roundoff():
    """The fourth stage fails after forming a candidate with 0.4 ulp carry."""
    rate = np.array([0.4 * math.ulp(1.0), -1.0])
    solver = _GasBoxSolver(
        ODEProblem(lambda t, y: rate, lambda y: bool(np.all(y >= 0))),
        np.array([1.0, 0.875]),
        first_step=1.0,
        max_step=1.0,
    )
    assert solver.step(1.0) == 0.5
    assert solver.statistics.domain_rejected == 1
    # The accepted half step contributes 0.2 ulp. Reusing the rejected
    # carry would round 0.6 ulp up and publish an erroneous gain.
    assert solver.state[0] == 1.0


@pytest.mark.parametrize(
    "invalid",
    [
        "1e-12",
        np.datetime64("2026-12-19"),
        np.timedelta64(1, "D"),
        np.complex128(1e-15 + 1j),
        np.complex64(1e-15),
    ],
)
def test_real_tolerance_domain(invalid):
    """Validate individual entries before conversion discards their type."""
    for value in (invalid, [1e-12, invalid], (invalid, 1e-12)):
        with pytest.raises(ValueError, match="atol"):
            ChemistrySolver(atol=value)


def test_tolerance_sequences():
    """Keep integer and floating point controls and exact zero rtol."""
    vector = array("d", [1, 0.5])
    for values in (
        [1, np.float32(0.5)],
        (1, 0.5),
        np.array([1, 0.5]),
        vector,
        memoryview(vector),
        UserList(vector),
    ):
        solver = ChemistrySolver(rtol=0, atol=values)
        assert solver.rtol == 0.0 and solver.atol == (1.0, 0.5)
    for invalid in (
        np.array([1], dtype="timedelta64[ns]"),
        UserList([1, np.ma.masked]),
        UserList([1, True]),
        memoryview(np.array([True])),
        b"12",
    ):
        with pytest.raises(ValueError, match="atol"):
            ChemistrySolver(atol=invalid)


@pytest.mark.parametrize(
    "field", ["rtol", "atol", "min_step", "first_step", "max_step"]
)
def test_masked_controls(field):
    """Never read the hidden value of a missing solver control."""
    for value in (np.ma.masked, np.ma.array(1e-3, mask=True)):
        with pytest.raises(ValueError, match=field):
            ChemistrySolver(**{field: value})
    present = np.ma.array(1e-3, mask=False)
    assert getattr(ChemistrySolver(**{field: present}), field) == 1e-3


def test_masked_vector_and_large_integer_controls():
    """Preserve masks and Python integers until each entry is checked."""
    for value in (
        (1, np.ma.array(1e-3, mask=True)),
        np.ma.array([1, 2], mask=[False, True]),
        10**400,
    ):
        with pytest.raises(ValueError, match="atol"):
            ChemistrySolver(atol=value)
    assert ChemistrySolver(atol=10**20).atol == 1e20
    assert ChemistrySolver(atol=(10**20, 1)).atol == (1e20, 1.0)


def test_wide_scalar_underflow():
    """Reject values lost when a wider-than-double control is normalized."""
    tiny = np.finfo(np.longdouble).tiny
    if float(tiny) != 0:
        pytest.skip("long double has no wider normal exponent range")
    for value in (tiny, -tiny):
        with pytest.raises(ValueError, match="rtol"):
            ChemistrySolver(rtol=value)
        with pytest.raises(ValueError, match="atol"):
            ChemistrySolver(atol=(1e-12, value))


@pytest.mark.parametrize(
    ("amount", "volume"),
    [(1e-6, 5e-324), (1, 5e-324), (5e-324, 1), (2, 1e308), (1, 4e307)],
)
def test_unrepresentable_start_before_trials(lock, inputs, amount, volume):
    """Even a doomed solver budget must not mask invalid initial amounts."""
    del inputs["air_basis"], inputs["water_pressure_Pa"]
    inputs["units"] = "mol/m^3"
    for column in inputs["columns"]:
        column["initial"] = amount
    with pytest.raises(IncompatibleBoxInputError, match="numeric range"):
        budget_report(
            lock_path=lock,
            inputs=inputs,
            volume_m3=volume,
            solver=ChemistrySolver(max_trials=1),
        )


def test_subnormal_amounts():
    """A negligible density may still represent material in a large volume."""
    tiny = math.ulp(0.0)
    small = _amount(tiny, 0.015999, 0.25)
    assert small == dict(mol_m3=tiny, mol=0, kg_m3=0, kg=0)
    large = _amount(tiny, 0.015999, 1000)
    assert large["kg_m3"] == 0
    assert large["kg"] == large["mol"] * 0.015999 > 0
    for multiple, volume in [(90, 0.4), (32, 1000)]:
        for sign in (-1, 1):
            row = _amount(sign * multiple * tiny, 0.015999, volume)
            assert row["kg"] == row["mol"] * 0.015999 != 0
    with pytest.raises(IncompatibleBoxInputError, match="numeric range"):
        _amount(1e308, 0.015999, 2)


def test_subnormal_box_and_residual(lock, inputs):
    """Report nonzero tiny inventories even when the residual rounds away."""
    inputs["columns"][0]["initial"] = 1
    result = budget_report(
        lock_path=lock, inputs=inputs, volume_m3=1e-300, prescribed=["NO2"]
    )
    mass = result["mass_kg"]
    assert mass["per_box"]["initial"] > 0
    assert mass["per_box"]["residual"] == math.fsum(
        sign * species[field]["kg"]
        for species in result["species"].values()
        for field, sign in [("final", 1), ("initial", -1), ("replacement", -1)]
    )
    row = result["species"]["NO"]
    assert 0 < row["final"]["kg"] == row["final"]["kg_m3"] * 1e-300


@pytest.mark.parametrize(
    ("volume", "duration"),
    [(1000, 0.25), (1e308, 0.25), (0.64, 0.25), (0.64, 1.5)],
)
@pytest.mark.parametrize("fixed", [(), ("O",)])
def test_subnormal_exchange_budget(tmp_path, inputs, volume, duration, fixed):
    """Reconcile each scale even when the sink rounds to zero per m³."""
    catalog = ChemistryCatalog(tmp_path / "catalog")
    source = tmp_path / "source"
    source.write_text("Reactions\n[quench] O1D -> O ; 1\nEnd Reactions\n")
    sid = catalog.import_file("waccm", source, release="1", mechanism="test")
    path = tmp_path / "study.lock"
    catalog.export([sid], path, target="lock")
    tiny = math.ulp(0.0)
    del inputs["air_basis"], inputs["water_pressure_Pa"]
    inputs.update(units="kg/m^3", duration_s=duration)
    inputs["columns"] = [
        dict(
            name=name,
            initial=value,
            molar_mass_kg_per_mol=0.015999,
            saturation_ratio=0,
        )
        for name, value in [("O1D", tiny), ("O", 0)]
    ]
    run = budget_report(
        lock_path=path,
        inputs=inputs,
        volume_m3=volume,
        prescribed=fixed,
        solver=ChemistrySolver(first_step=0.1, max_step=0.1),
    )
    reactant, product = (run["species"][name] for name in ("O1D", "O"))
    assert reactant["initial"]["kg"] == tiny * volume
    for amount in (reactant["final"], product["final"], product["replacement"]):
        assert amount["kg"] == float(
            Fraction(amount["mol_m3"]) * Fraction(volume) * Fraction(0.015999)
        )
    if volume == 0.64:
        if duration == 0.25:
            assert reactant["final"]["kg"] == tiny
        elif fixed:
            assert product["replacement"]["kg"] == -tiny
    elif fixed:
        assert product["replacement"]["kg_m3"] == 0
        assert product["replacement"]["kg"] < 0
    for budget, unit in [
        (run["mass_kg"], "kg"),
        (run["atoms_mol"]["O"], "mol"),
    ]:
        for scale, key in [("per_box", unit), ("per_m3", unit + "_m3")]:
            totals = budget[scale]
            start = reactant["initial"][key]
            left = reactant["final"][key]
            gain = product["final"][key]
            exchange = product["replacement"][key]
            assert totals["initial"] == start
            assert totals["final"] == left + gain
            assert totals["external"] == exchange
            assert totals["residual"] == math.fsum(
                [left, gain, -start, -exchange]
            )


def test_cancelling_box_terms(tmp_path, inputs):
    """A partial sum can overflow even when the signed budget is zero."""
    catalog = ChemistryCatalog(tmp_path / "catalog")
    source = tmp_path / "source"
    source.write_text(
        "Reactions\n[a] O -> O1D ; 180\n[b] NO3 -> NO + O2 ; 100\nEnd Reactions\n"
    )
    sid = catalog.import_file("waccm", source, release="1", mechanism="test")
    path = tmp_path / "study.lock"
    catalog.export([sid], path, target="lock")
    oxygen = {"O": 1, "O1D": 1, "NO3": 3, "NO": 1, "O2": 2}
    del inputs["air_basis"], inputs["water_pressure_Pa"]
    inputs.update(units="mol/m^3", duration_s=0.5)
    inputs["columns"] = [
        dict(
            name=name,
            initial=0.01 if name in ("O", "NO3") else 0,
            molar_mass_kg_per_mol=count * 0.015999
            + (0.014007 if "N" in name else 0),
            saturation_ratio=0,
        )
        for name, count in oxygen.items()
    ]
    options = dict(
        lock_path=path,
        inputs=inputs,
        prescribed=list(oxygen),
        solver=ChemistrySolver(first_step=0.1, max_step=0.1),
    )
    for volume in (9e307, 1e308):
        run = budget_report(**options, volume_m3=volume)
        terms = [
            Fraction(row["replacement"]["mol"] * oxygen[name])
            for name, row in run["species"].items()
        ]
        external = float(sum(terms))
        budget = run["atoms_mol"]["O"]["per_box"]
        assert budget["initial"] == budget["final"]
        assert budget["external"] == external
        assert budget["residual"] == -external
        assert (external == 0) == (volume == 1e308)
    with pytest.raises(IncompatibleBoxInputError, match="numeric range"):
        budget_report(**options, volume_m3=1.5e308)


@pytest.mark.parametrize("order", ["abcd", "acbd", "ab"])
def test_shared_reservoir_cancellation(tmp_path, inputs, order):
    """Grouped losses must cancel as reliably as alternating losses and gains."""
    # Synthetic rates give 1e308 mol/m³ per channel after 10 s at unit
    # concentrations. The bimolecular rate includes the source conversion.
    channels = {
        "a": "O -> O1D ; 1e307",
        "b": "O + NO -> NO2 ; 1.6605390671738467e289",
        "c": "O1D -> O ; 1e307",
        "d": "NO2 -> NO + O ; 1e307",
    }
    catalog = ChemistryCatalog(tmp_path / "catalog")
    source = tmp_path / "source"
    lines = [f"[r{i}] {channels[key]}" for i, key in enumerate(order)]
    source.write_text("\n".join(["Reactions", *lines, "End Reactions", ""]))
    sid = catalog.import_file("waccm", source, release="1", mechanism="test")
    path = tmp_path / "study.lock"
    catalog.export([sid], path, target="lock")
    masses = {"O": 0.015999, "O1D": 0.015999, "NO": 0.030006, "NO2": 0.046005}
    del inputs["air_basis"], inputs["water_pressure_Pa"]
    inputs.update(units="mol/m^3", duration_s=10)
    inputs["columns"] = [
        dict(
            name=name, initial=1, molar_mass_kg_per_mol=mass, saturation_ratio=0
        )
        for name, mass in masses.items()
    ]
    options = dict(
        lock_path=path,
        inputs=inputs,
        prescribed=list(masses),
        volume_m3=0.5,
        solver=ChemistrySolver(first_step=0.5, max_step=0.5),
    )
    if order == "ab":
        # Without the two gains the true loss of 2e308 cannot be reported.
        with pytest.raises(IncompatibleBoxInputError) as exc:
            budget_report(**options)
        assert isinstance(exc.value.__cause__, OverflowError)
        return
    for o1d, expected in [(1, 0.0), (0.5, -5e307)]:
        inputs["columns"][1]["initial"] = o1d
        run = budget_report(**options)
        assert [row["extent_mol_m3"] for row in run["channels"].values()] == [
            1e308 * o1d if key == "c" else 1e308 for key in order
        ]
        oxygen = run["species"]["O"]
        assert oxygen["chemistry"]["mol_m3"] == expected
        assert oxygen["replacement"]["mol_m3"] == -expected
        assert oxygen["replacement"]["mol"] == -expected * 0.5
        assert run["atoms_mol"]["O"]["per_box"]["residual"] == 0
