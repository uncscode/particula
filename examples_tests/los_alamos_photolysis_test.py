"""Replay the gas guide's supplied NO2 histories without a radiation model."""

import hashlib
import json
import re
import shlex
import socket
from pathlib import Path

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.cli import main
from particula.dynamics.chemistry.process import GasChemistry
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


def _check_budget(report):
    """Verify absolute inventories independently of the ppb normalization."""
    assert report["solver"]["method"] == "rk23"
    assert report["backend"] == "cpu"
    assert report["volume_m3"] == 0.25
    initial = 20e-9 * 79397.239 / (8.31446261815324 * 275.154) * 0.25
    gases = report["species"]
    assert gases["NO2"]["initial"]["mol"] == pytest.approx(
        initial, rel=1e-8, abs=0
    )
    (channel,) = report["channels"].values()
    for key in ("NO", "O"):
        assert gases[key]["initial"]["mol"] == 0
        assert (
            abs(gases[key]["final"]["mol"] - channel["extent_mol"])
            <= initial * 1e-10
        )
    assert set(report["atoms_mol"]) == {"N", "O"}
    for budget in [report["mass_kg"], *report["atoms_mol"].values()]:
        row = budget["per_box"]
        assert row["external"] == row["other_processes"] == 0
        assert abs(row["residual"]) <= row["initial"] * 1e-10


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


def test_los_alamos_day(tmp_path, monkeypatch):
    """Bind the documented files, replay saved forcing and check the budgets."""
    guide = _DOCS / "guide/processes/gas-chemistry.md"
    text = guide.read_text().split("## Run an isolated photolysis box")[1]
    section = text.split("### Replay a Los Alamos day")[1].split(
        "#### Regenerate the daylight samples"
    )[0]
    prepare, replay = re.findall(r"```python\n(.*?)```", section, flags=re.S)
    command = section.split("```bash\n")[1].splitlines()[1].strip()
    monkeypatch.chdir(tmp_path)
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
    monkeypatch.chdir(offline)
    absent = tmp_path / "missing.db"
    monkeypatch.setenv("PARTICULA_CHEM_CATALOG", str(absent))

    def no_network(*args, **kwargs):
        pytest.fail("Saved-box replay attempted network access")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)

    original = GasChemistry.report

    def checked_report(self, state):
        result = original(self, state)
        _check_budget(result)
        return result

    monkeypatch.setattr(GasChemistry, "report", checked_report)
    exec(compile(replay, str(guide), "exec"), {})  # noqa: S102
    assert not absent.exists()
    daylight = np.loadtxt(_DAYLIGHT)
    for name in _CASES:
        _check_day(name, daylight)
