"""Replay the gas guide's supplied NO2 histories without a radiation model."""

import hashlib
import json
import re
import shlex
import socket
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.cli import main
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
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


def _check_budget(report, saved, channel_id, interval):
    """Verify absolute inventories independently of the ppb normalization."""
    assert report["solver"]["method"] == "rk23"
    assert report["backend"] == "cpu"
    assert report["volume_m3"] == 0.25
    assert report["box"] == saved
    assert report["origin_s"] == 0
    assert (report["start_s"], report["time_s"]) == interval
    ((key, channel),) = report["channels"].items()
    assert key == channel["reaction_id"] == channel_id
    assert channel["orders"] == {"gas:NO2": 1}
    assert channel["net"] == {"gas:NO2": -1, "gas:NO": 1, "gas:O": 1}
    initial = 20e-9 * 79397.239 / (8.31446261815324 * 275.154)
    gases = report["species"]
    assert set(gases) == {"NO2", "NO", "O"}
    assert set(report["atoms_mol"]) == {"N", "O"}
    for basis, unit, scale in (
        ("per_box", "mol", 0.25),
        ("per_m3", "mol_m3", 1),
    ):
        amount = initial * scale
        assert gases["NO2"]["initial"][unit] == pytest.approx(
            amount, rel=1e-8, abs=0
        )
        extent = channel["extent_" + unit]
        start = gases["NO2"]["initial"][unit]
        left, no, oxygen = (gases[k]["final"][unit] for k in ("NO2", "NO", "O"))
        assert gases["NO"]["initial"][unit] == gases["O"]["initial"][unit] == 0
        for gain in (start - left, no, oxygen):
            assert abs(gain - extent) <= start * 1e-10
        mass = left * 0.046005 + no * 0.030006 + oxygen * 0.015999
        for budget, expected, final in (
            (report["mass_kg"], start * 0.046005, mass),
            (report["atoms_mol"]["N"], start, left + no),
            (report["atoms_mol"]["O"], 2 * start, 2 * left + no + oxygen),
        ):
            row = budget[basis]
            assert row["external"] == row["other_processes"] == 0
            assert abs(row["residual"]) <= expected * 1e-10
            for value in (row["initial"], row["final"], final):
                assert abs(value - expected) <= expected * 1e-10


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
        assert tuple(state.gas.name) == ("NO2", "NO", "O")
        np.testing.assert_array_equal(
            result["final_kg_m3"], state.gas.concentration[0]
        )
        for name, density in zip(
            state.gas.name, state.gas.concentration[0], strict=True
        ):
            final = result["species"][name]["final"]
            assert final["kg_m3"] == density
            assert final["kg"] == density * 0.25
            assert final["mol"] == final["mol_m3"] * 0.25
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


@pytest.mark.parametrize("name", ["clear", "aerosol"])
@pytest.mark.parametrize("dawn", [True, False], ids=["sunrise", "sunset"])
def test_horizon_ramp(days, name, dawn):
    """Start fresh at dusk so depletion cannot conceal the falling ramp."""
    root, _, _ = days
    path = root / f"{name}-box.json"
    box = bind_closed_box(lock_path=root / "no2.lock", inputs=path)
    history = json.loads(path.read_text())["inputs"]["photolysis"]
    left, right = (21436, 21600) if dawn else (73200, 73245)
    lit = right if dawn else left
    peak = history["series"]["values"][history["times_s"].index(lit)]
    assert peak > 0
    start = left - 1 if dawn else left
    gas = GasChemistry(box.bound, ChemistrySolver(atol=1e-19, max_step=300))
    state = box.aerosol(0.25)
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
    for i, (time, exposure) in enumerate(stops):
        run.step(time)
        report = gas.report(run.snapshot())
        if i == 0:
            resumed = CPUSimulation.resume(run.checkpoint(), resumed_gas)
        else:
            resumed.step(time)
            assert resumed.time == run.time == time
            assert resumed_gas.report(resumed.snapshot()) == report
        row = report["species"]["NO2"]
        actual = 20 * row["final"]["mol"] / row["initial"]["mol"]
        assert actual == pytest.approx(20 * np.exp(-exposure), abs=2e-5, rel=0)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("name", _CASES)
def test_day_requires_native_cpu(days, name, device):
    """Reject resident execution before changing the unregistered box."""
    wp = pytest.importorskip("warp")
    wp.init()
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from particula import ProcessRegistry
    from particula._cpu_batch import arrays
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter

    root, _, _ = days
    box = bind_closed_box(
        lock_path=root / "no2.lock", inputs=root / f"{name}-box.json"
    )
    gas = GasChemistry(box.bound)
    state = box.aerosol(0.25)
    registry: ProcessRegistry[GasChemistryAdapter] = ProcessRegistry()
    registry.register(GasChemistry, GasChemistryAdapter())
    before = {k: v.copy() for k, v in arrays(state).items()}
    names = tuple(state.gas.name)
    wp.synchronize_device(device)
    with pytest.raises(
        NotImplementedError, match="gas budgets require native CPU"
    ):
        gas.prepare(
            state, time_step=300, device=device, process_registry=registry
        )
    wp.synchronize_device(device)
    assert tuple(state.gas.name) == names
    after = arrays(state)
    assert after.keys() == before.keys()
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value)
    assert not state.fields.specs
