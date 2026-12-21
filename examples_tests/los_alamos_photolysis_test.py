"""Replay the gas guide's supplied NO2 histories without a radiation model."""

import hashlib
import json
import re
import shlex
import socket
from copy import deepcopy
from itertools import pairwise
from math import fsum, isclose, ulp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from particula._cpu_batch import arrays
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.cli import main
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from scripts import audit_chemistry_catalog as audit

_DOCS = Path(__file__).resolve().parents[1] / "docs"
_DAYLIGHT = _DOCS / "data/gas-chemistry/daylight.txt"
_CASES = {
    # Daily integral, NO2 at 06:30 MDT [ppb], peak J [s^-1]
    "constant": (0.864, 15.8272, 1e-5),
    "sine": (275.00883327, 6.1679, 0.01),
    "clear": (357.92056735, 6.3830, 0.00985554243),
    "aerosol": (357.32859130, 7.3567, 0.0102345907),
}

# Native column order and molar masses [kg/mol] of the isolated CAMx row.
_MASSES = {"NO2": 0.046005, "NO": 0.030006, "O": 0.015999}
_VOLUME = 0.25


def _check_amount(amount, density, mass):
    """Convert kg/m³ independently. Allow roundoff, with no absolute floor."""
    assert amount["kg_m3"] == density
    assert amount["kg"] == density * _VOLUME
    assert isclose(amount["mol_m3"], density / mass, rel_tol=2e-15)
    assert amount["mol"] == amount["mol_m3"] * _VOLUME


def _check_balance(row, initial, contributions):
    """Check both the reported difference and the native inventory change."""
    assert row["external"] == row["other_processes"] == 0
    reported = fsum(
        (
            row["final"],
            -row["initial"],
            -row["external"],
            -row["other_processes"],
        )
    )
    native = fsum((*contributions, -initial))
    # Converting kg to mol and rounding each total separately can change
    # the last few bits relative to summing all signed terms together.
    roundoff = 4 * ulp(initial)
    assert abs(row["residual"]) <= initial * 1e-10
    for delta in (reported, native):
        assert abs(delta) <= initial * 1e-10
        assert abs(delta - row["residual"]) <= roundoff
    assert abs(row["initial"] - initial) <= roundoff
    assert abs(row["final"] - fsum(contributions)) <= roundoff


def _check_snapshot(report, state):
    """Match the detached report to the native gas columns."""
    assert tuple(state.gas.name) == tuple(_MASSES)
    np.testing.assert_array_equal(state.gas.molar_mass, list(_MASSES.values()))
    np.testing.assert_array_equal(
        report["final_kg_m3"], state.gas.concentration[0]
    )


def _check_budget(report, saved, channel_id, interval, *, origin=0):
    """Verify absolute inventories independently of the ppb normalization."""
    assert report["solver"]["method"] == "rk23"
    assert report["backend"] == "cpu"
    assert report["volume_m3"] == _VOLUME
    assert report["box"] == saved
    assert report["origin_s"] == origin
    assert (report["start_s"], report["time_s"]) == interval
    ((key, channel),) = report["channels"].items()
    assert key == channel["reaction_id"] == channel_id
    assert channel["orders"] == {"gas:NO2": 1}
    assert channel["net"] == {"gas:NO2": -1, "gas:NO": 1, "gas:O": 1}
    gases = report["species"]
    assert set(gases) == set(_MASSES)
    assert set(report["atoms_mol"]) == {"N", "O"}
    initial, zero_no, zero_o = saved["initial_kg_m3"]
    assert zero_no == zero_o == 0
    start = initial / _MASSES["NO2"]
    expected = 20e-9 * 79397.239 / (8.31446261815324 * 275.154)
    assert isclose(start, expected, rel_tol=1e-8)
    extent = channel["extent_mol_m3"]
    assert extent >= 0 and channel["extent_mol"] == extent * _VOLUME
    history = saved["inputs"]["photolysis"]
    # A linear segment is lit inside if either endpoint is positive.
    # Include partial segments, but exclude light before this box started.
    samples = zip(history["times_s"], history["series"]["values"], strict=True)
    lit = any(
        max(a, origin) < min(b, interval[1]) and (ja > 0 or jb > 0)
        for (a, ja), (b, jb) in pairwise(samples)
    )
    assert (extent > 0) == lit

    densities = report["final_kg_m3"]
    for (name, mass), before, after in zip(
        _MASSES.items(), saved["initial_kg_m3"], densities, strict=True
    ):
        row = gases[name]
        assert row["mechanism_species"] == f"gas:{name}"
        assert row["role"] == "evolving" and row["prescribed"] is False
        assert after >= 0
        _check_amount(row["initial"], before, mass)
        _check_amount(row["final"], after, mass)
        change = -extent if name == "NO2" else extent
        _check_amount(row["chemistry"], change * mass, mass)
        for field in ("replacement", "target_change", "other_processes"):
            _check_amount(row[field], 0, mass)
        assert (
            abs(fsum((after / mass, -before / mass, -change))) <= start * 1e-10
        )
        if extent == 0:
            assert after == before

    left, no, oxygen = (
        v / m for v, m in zip(densities, _MASSES.values(), strict=True)
    )
    for basis, scale in (("per_box", _VOLUME), ("per_m3", 1)):
        _check_balance(
            report["mass_kg"][basis],
            initial * scale,
            [v * scale for v in densities],
        )
        _check_balance(
            report["atoms_mol"]["N"][basis],
            start * scale,
            [left * scale, no * scale],
        )
        _check_balance(
            report["atoms_mol"]["O"][basis],
            2 * start * scale,
            [2 * left * scale, no * scale, oxygen * scale],
        )


def _check_day(name, daylight):
    """Integrate the published samples separately and check every CSV row."""
    total, morning, peak = _CASES[name]
    saved = json.loads(Path(f"{name}-box.json").read_text())
    assert saved["selection_sha256"] == (
        "4789707a3a77cdfbe31fd4255efe194da18245d3020b43b5327077fb21ea39a0"
    )
    assert saved["close_oxygen"] is False
    inputs = saved["inputs"]
    assert inputs["air_basis"] == "wet" and inputs["units"] == "ppb"
    history = inputs["photolysis"]
    assert history["origin_utc"] == "2025-07-01T06:00:00Z"
    assert history["units"] == "1/s" and history["branching_included"]
    series = history["series"]
    assert series["source"] == "model" and series["interpolation"] == "linear"
    assert series["qc"] == [0] * 291
    t = np.union1d(np.arange(0, 86401, 300), [21436, 73245])
    np.testing.assert_array_equal(history["times_s"], t)
    j = np.zeros(len(t))
    if name == "constant":
        j.fill(1e-5)
    elif name == "sine":
        lit = (t > 21600) & (t < 64800)
        j[lit] = 0.01 * np.cos(np.pi * (t[lit] / 43200 - 1))
    else:
        assert "TUV-x 0.18.0" in series["provenance"]
        j[(t > 21436) & (t < 73245)] = daylight[:, 1 if name == "clear" else 2]
    np.testing.assert_allclose(series["values"], j, rtol=1e-12, atol=0)
    assert j.max() == pytest.approx(peak, rel=1e-8)
    dose = np.r_[0, np.cumsum(np.diff(t) * (j[1:] + j[:-1]) / 2)]
    assert dose[-1] == pytest.approx(total, abs=1e-7)
    gain = -20 * np.expm1(-dose)
    exact = np.column_stack((20 * np.exp(-dose), gain, gain))
    rows = np.loadtxt(f"{name}.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(rows[:, 0], t)
    np.testing.assert_allclose(rows[:, 1], j, rtol=1e-12, atol=0)
    np.testing.assert_allclose(rows[:, 2], dose, rtol=1e-12, atol=0)
    assert np.max(np.abs(rows[:, 2] - dose)) < 1e-11
    actual = rows[:, 3:6]
    assert np.all(actual >= 0)
    np.testing.assert_allclose(actual, exact, atol=2e-5, rtol=0)
    np.testing.assert_allclose(rows[:, 6:], actual - exact, atol=1e-12, rtol=0)
    change = np.diff(actual, axis=0)
    assert (change * [-1, 1, 1] >= -1e-10).all()
    dark = (j[:-1] == 0) & (j[1:] == 0)
    np.testing.assert_allclose(change[dark], 0, atol=1e-10, rtol=0)
    assert actual[t == 23400, 0].item() == pytest.approx(morning, abs=5e-5)
    if name != "constant":
        assert actual[-1, 0] < 1e-8


@pytest.fixture(scope="module")
def days(tmp_path_factory):
    """Bind the documented files once, then use only the lock and boxes."""
    with pytest.MonkeyPatch.context() as patch:
        tmp_path = tmp_path_factory.mktemp("days")
        patch.chdir(tmp_path)
        return _bind_days(tmp_path)


def _bind_days(tmp_path):
    guide = _DOCS / "guide/processes/gas-chemistry.md"
    text = guide.read_text().split("## Run an isolated photolysis box")[1]
    section = text.split("### Replay a Los Alamos day")[1].split(
        "#### Regenerate the daylight samples"
    )[0]
    prepare, replay = re.findall(r"```python\n(.*?)```", section, flags=re.S)
    command = section.split("```bash\n")[1].splitlines()[1].strip()
    catalog = ChemistryCatalog(tmp_path / "db")
    snapshots = audit._install(catalog, tmp_path / "assets")
    catalog.export(
        [snapshots["camx"]["id"] + "/1"], Path("no2.lock"), target="lock"
    )
    Path("no2.json").write_text(text.split("```json")[1].split("```")[0])
    data = _DAYLIGHT.read_text()
    assert hashlib.sha256(data.encode()).hexdigest() in section
    Path("daylight.txt").write_text(data)
    exec(compile(prepare, str(guide), "exec"), {})  # noqa: S102
    offline = tmp_path / "offline"
    offline.mkdir()
    for name in _CASES:
        inputs = json.loads(Path(f"{name}.json").read_text())
        main(shlex.split(command.replace("$name", name))[1:])
        saved = Path(f"{name}-box.json")
        assert json.loads(saved.read_text())["inputs"] == inputs
        saved.replace(offline / saved.name)

    # Only the lock and four bound boxes travel to the offline machine.
    Path("no2.lock").replace(offline / "no2.lock")
    return offline, guide, replay


def test_los_alamos_day(days, monkeypatch):
    """Replay offline and check every accepted interval against its inputs."""
    offline, guide, replay = days
    monkeypatch.chdir(offline)
    absent = offline / "missing.db"
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(absent))

    def no_network(*args, **kwargs):
        pytest.fail("Saved-box replay attempted network access")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)

    (reaction,) = json.loads(Path("no2.lock").read_text())["reactions"]
    expected: list[tuple[dict, tuple[float, float]]] = []
    for name in _CASES:
        saved = json.loads(Path(f"{name}-box.json").read_text())
        history = saved["inputs"]["photolysis"]
        assert history["channel"] == reaction["id"]
        expected.extend((saved, span) for span in pairwise(history["times_s"]))
    intervals = iter(expected)
    original = GasChemistry.report

    def checked_report(self, state):
        result = original(self, state)
        _check_snapshot(result, state)
        saved, span = next(intervals)
        _check_budget(result, saved, reaction["id"], span)
        return result

    monkeypatch.setattr(GasChemistry, "report", checked_report)
    exec(compile(replay, str(guide), "exec"), {})  # noqa: S102
    assert next(intervals, None) is None
    assert not absent.exists()
    daylight = np.loadtxt(_DAYLIGHT)
    for name in _CASES:
        _check_day(name, daylight)


def test_budget_corruption(days):
    """An accurate trajectory alone cannot certify a detached budget."""
    root, _, _ = days
    path = root / "constant-box.json"
    saved = json.loads(path.read_text())
    channel = saved["inputs"]["photolysis"]["channel"]
    box = bind_closed_box(lock_path=root / "no2.lock", inputs=path)
    gas = GasChemistry(box.bound)
    state = box.aerosol(_VOLUME)
    gas.initialize_budget(state)
    run = CPUSimulation(state, gas, time_step=300)
    run.step(300)
    report = gas.report(run.snapshot())

    def check(result):
        _check_budget(result, saved, channel, (0, 300))

    check(report)
    for basis in ("per_m3", "per_box"):
        for ledger in ("mass_kg", "N", "O"):
            bad = deepcopy(report)
            row = bad if ledger == "mass_kg" else bad["atoms_mol"]
            totals = row[ledger][basis]
            totals["initial"] *= 1 - 8e-11
            totals["final"] *= 1 + 8e-11
            with pytest.raises(AssertionError):
                check(bad)

    for field, value in (
        ("role", "buffered reactant"),
        ("prescribed", True),
        ("mechanism_species", "gas:O"),
    ):
        bad = deepcopy(report)
        bad["species"]["NO"][field] = value
        with pytest.raises(AssertionError):
            check(bad)

    for field in ("other_processes", "replacement", "target_change"):
        bad = deepcopy(report)
        bad["species"]["NO"][field]["mol"] = 1
        with pytest.raises(AssertionError):
            check(bad)

    bad = deepcopy(report)
    change = bad["species"]["NO2"]["chemistry"]
    for unit in change:
        change[unit] *= -1
    with pytest.raises(AssertionError):
        check(bad)

    # Move 1e-6 ppb through the reaction in molar units only. This keeps
    # both elemental balances and stays inside the kinetic error limit.
    bad = deepcopy(report)
    shift = report["species"]["NO2"]["initial"]["mol_m3"] * 1e-6 / 20
    for unit, delta in (("mol_m3", shift), ("mol", shift * _VOLUME)):
        bad["channels"][channel]["extent_" + unit] += delta
        for name, row in bad["species"].items():
            for field in ("final", "chemistry"):
                row[field][unit] += -delta if name == "NO2" else delta
    with pytest.raises(AssertionError):
        check(bad)


@pytest.mark.parametrize("name", ["clear", "aerosol"])
@pytest.mark.parametrize("dawn", [True, False], ids=["sunrise", "sunset"])
def test_horizon_ramp(days, name, dawn):
    """Start fresh at dusk so depletion cannot conceal the falling ramp."""
    root, _, _ = days
    path = root / f"{name}-box.json"
    box = bind_closed_box(lock_path=root / "no2.lock", inputs=path)
    saved = json.loads(path.read_text())
    history = saved["inputs"]["photolysis"]
    (reaction,) = json.loads((root / "no2.lock").read_text())["reactions"]
    assert history["channel"] == reaction["id"]
    left, right = (21436, 21600) if dawn else (73200, 73245)
    lit = right if dawn else left
    peak = history["series"]["values"][history["times_s"].index(lit)]
    assert peak > 0
    start = left - 1 if dawn else left
    gas = GasChemistry(box.bound, ChemistrySolver(atol=1e-19, max_step=300))
    state = box.aerosol(_VOLUME)
    gas.initialize_budget(state, time=start)
    run = CPUSimulation(state, gas, time_step=300, time=start)
    # The rising triangle gives a quarter of its dose by halfway.
    # The falling triangle gives three quarters by then.
    dose = peak * (right - left) / 2
    stops = [
        ((left + right) / 2, dose * (0.25 if dawn else 0.75)),
        (right, dose),
    ]
    if dawn:
        stops.insert(0, (left, 0))
    else:
        stops.append((right + 1, dose))
    resumed_gas = GasChemistry(box.bound, gas.solver)
    previous_time, previous_dose = float(start), 0.0
    previous = np.array([20.0, 0.0, 0.0, 0.0])
    for i, (time, exposure) in enumerate(stops):
        run.step(time)
        snapshot = run.snapshot()
        report = gas.report(snapshot)
        assert run.time == time
        _check_snapshot(report, snapshot)
        _check_budget(
            report, saved, reaction["id"], (previous_time, time), origin=start
        )

        # Check NO2, both products and the cumulative extent in wet ppb.
        factor = 20 / report["species"]["NO2"]["initial"]["mol"]
        amounts = [report["species"][k]["final"]["mol"] for k in _MASSES]
        amounts.append(report["channels"][reaction["id"]]["extent_mol"])
        actual = factor * np.array(amounts)
        gain = -20 * np.expm1(-exposure)
        np.testing.assert_allclose(
            actual,
            [20 * np.exp(-exposure), gain, gain, gain],
            rtol=0,
            atol=2e-5,
        )
        if exposure == previous_dose:
            np.testing.assert_allclose(actual, previous, rtol=0, atol=1e-10)
        previous_time, previous_dose, previous = time, exposure, actual

        if i == 0:
            with TemporaryDirectory() as directory:
                path = Path(directory) / "horizon.npz"
                save_cpu_checkpoint(run.checkpoint(), path)
                resumed = CPUSimulation.resume(
                    load_cpu_checkpoint(path), resumed_gas
                )
        else:
            resumed.step(time)
        assert resumed.time == time
        restored = resumed.snapshot()
        restored_report = resumed_gas.report(restored)
        _check_snapshot(restored_report, restored)
        assert restored_report == report
        _check_arrays(arrays(snapshot), restored)


def _check_arrays(before, state):
    """Include any registered clock, extents and compensated values."""
    after = arrays(state)
    assert after.keys() == before.keys()
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value, err_msg=key)


@pytest.mark.parametrize("initialized", [False, True], ids=["fresh", "budget"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("name", _CASES)
def test_day_requires_native_cpu(days, name, device, initialized):
    """Reject at adapter planning or, with a budget, at state preflight."""
    wp = pytest.importorskip("warp")
    wp.init()
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from particula import ProcessRegistry
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter

    root, _, _ = days
    box = bind_closed_box(
        lock_path=root / "no2.lock", inputs=root / f"{name}-box.json"
    )
    gas = GasChemistry(box.bound)
    state = box.aerosol(_VOLUME)
    registry: ProcessRegistry[GasChemistryAdapter] = ProcessRegistry()
    registry.register(GasChemistry, GasChemistryAdapter())
    # A nonzero clock makes an accidental reset visible.
    start = 21436 if initialized else 0
    if initialized:
        gas.initialize_budget(state, time=start)
        assert gas.report(state)["time_s"] == start
    before = {k: v.copy() for k, v in arrays(state).items()}
    names = tuple(state.gas.name)
    wp.synchronize_device(device)
    with pytest.raises(
        NotImplementedError, match="gas budgets require native CPU"
    ):
        gas.prepare(
            state,
            time=start,
            time_step=300,
            device=device,
            process_registry=registry,
        )
    wp.synchronize_device(device)
    assert tuple(state.gas.name) == names
    _check_arrays(before, state)
    if initialized:
        assert gas.report(state)["time_s"] == start
    else:
        assert not state.fields.specs
