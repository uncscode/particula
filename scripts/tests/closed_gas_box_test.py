"""Offline catalog 1.0.0 box checks with independent dimensional oracles."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from particula.aerosol import Aerosol
from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    MissingBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.particles import ParticleData
from scripts import audit_chemistry_catalog as audit


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """Build and install only checksum-pinned local assets."""
    work = tmp_path_factory.mktemp("release")
    catalog = ChemistryCatalog(work / "db")
    snapshots = audit._install(catalog, work)
    return catalog, {key: row["id"] for key, row in snapshots.items()}


@pytest.fixture
def select(release, tmp_path):
    """Save a selection for replay independent of the database."""
    catalog, snapshots = release

    def export(*channels, close=False):
        ids = [snapshots[key] + "/" + label for key, label in channels]
        lock = tmp_path / "selection.lock"
        catalog.export(ids, lock, target="lock", close_oxygen=close)
        return lock

    return export


@pytest.fixture
def inputs():
    """Read the actual researcher input schema from the guide."""
    guide = (
        Path(__file__).resolve().parents[2]
        / "docs/guide/processes/gas-chemistry.md"
    )
    section = guide.read_text().split("### Bind and replay a closed gas box")[1]
    return json.loads(section.split("```json")[1].split("```")[0])


def _run(box, volume):
    particles = ParticleData(
        masses=np.zeros((1, 1, 1)),
        population=np.zeros((1, 1)),
        charge=np.zeros((1, 1)),
        density=np.array([1000.0]),
        volume=np.array([volume], dtype=np.float64),
        distribution_type="particle_resolved",
    )
    state = Aerosol(
        particles=particles, gas=box.gas, environment=box.environment
    )
    before = box.to_dict()
    solver = ChemistrySolver(method="rk23", rtol=1e-8, atol=1e-16)
    GasChemistry(box.bound, solver).execute(state, time_step=box.duration_s)
    assert state.gas is box.gas and box.to_dict() == before
    assert state.environment.temperature[0] == 298
    return dict(
        zip(
            box.gas.name,
            box.gas.concentration[0] / box.gas.molar_mass,
            strict=True,
        )
    )


@pytest.mark.parametrize(
    ("units", "basis", "factor"),
    [
        ("mol/m^3", None, 1),
        ("kg/m^3", None, None),
        ("molecule/cm^3", None, 6.02214076e23 / 1e6),
        ("mol/mol", "wet", 8.31446261815324 * 298 / 95000),
        ("ppm", "wet", 8.31446261815324 * 298 * 1e6 / 95000),
        ("ppb", "dry", 8.31446261815324 * 298 * 1e9 / 93500),
    ],
)
@pytest.mark.parametrize("volume", [0.25, 3.0])
def test_titration(select, inputs, units, basis, factor, volume):
    """Check independent atom, mass and kinetic expectations for every lane."""
    lock = select(("waccm", "NO_O3"))
    inputs["units"] = units
    if basis:
        inputs["air_basis"] = basis
    if basis == "dry":
        inputs["water_pressure_Pa"] = 1500
    if volume > 1:
        inputs["columns"].reverse()
    inputs["columns"].insert(
        1,
        dict(
            name="N2",
            initial=2e-6,
            molar_mass_kg_per_mol=0.028014,
            saturation_ratio=0,
        ),
    )
    for column in inputs["columns"]:
        column["initial"] *= factor or column["molar_mass_kg_per_mol"]
    box = bind_closed_box(lock_path=lock, inputs=inputs)
    initial = (
        [1e-6, 2e-6, 1e-6, 0, 0] if volume < 1 else [0, 2e-6, 0, 1e-6, 1e-6]
    )
    np.testing.assert_allclose(
        box.to_dict()["initial_mol_m3"], initial, rtol=1e-14, atol=0
    )
    inert = box.gas.concentration[0, 1]
    result = _run(box, volume)
    assert box.gas.concentration[0, 1] == inert
    # Source cm³ molecule⁻¹ s⁻¹ times molecules/mol times m³/cm³.
    k = 3e-12 * math.exp(-1500 / 298) * 6.02214076e23 * 1e-6
    remaining = 1e-6 / (1 + k * 1e-6 * 60)
    product = 1e-6 - remaining
    no, ozone, dioxide, oxygen = [result[n] for n in ("NO", "O3", "NO2", "O2")]
    np.testing.assert_allclose(
        [no, ozone, dioxide, oxygen],
        [remaining, remaining, product, product],
        rtol=2e-8,
        atol=0,
    )
    # Exclude inert gas, so a large unchanged reservoir cannot mask drift.
    totals = np.array(
        [
            no + dioxide,
            no + 3 * ozone + 2 * dioxide + 2 * oxygen,
            box.gas.concentration[0, [0, 2, 3, 4]].sum(),
        ]
    )
    np.testing.assert_allclose(
        totals * volume,
        np.array([1e-6, 4e-6, 7.8003e-8]) * volume,
        rtol=1e-12,
        atol=0,
    )


def test_shared_product(select, inputs):
    """NO₂ evolves once under two channels and NO₃ must be explicit."""
    lock = select(("waccm", "NO_O3"), ("waccm", "NO2_O3"))
    with pytest.raises(MissingBoxInputError, match="gas:NO3"):
        bind_closed_box(lock_path=lock, inputs=inputs)
    inputs["columns"].append(
        dict(
            name="NO3",
            initial=0,
            molar_mass_kg_per_mol=0.062004,
            saturation_ratio=0,
        )
    )
    box = bind_closed_box(lock_path=lock, inputs=inputs)
    entry = box.to_dict()["species_map"]["gas:NO2"]
    assert entry["role"] == "evolving" and len(entry["channels"]) == 2
    result = _run(box, 1)
    assert result["NO3"] > 0
    np.testing.assert_allclose(
        result["NO"] + result["NO2"] + result["NO3"], 1e-6, rtol=1e-12, atol=0
    )


def test_oxygen_policy(select, inputs):
    """An evolving oxygen product requires both the lock policy and inventory."""
    mcm = ("mcm", "7")
    with pytest.raises(IncompatibleBoxInputError, match="close-oxygen"):
        bind_closed_box(lock_path=select(mcm), inputs=inputs)
    lock = select(mcm, close=True)
    result = _run(bind_closed_box(lock_path=lock, inputs=inputs), 1)
    assert result["O2"] > 0
    inputs["columns"].pop()
    with pytest.raises(MissingBoxInputError, match="gas:O2"):
        bind_closed_box(lock_path=lock, inputs=inputs)


@pytest.mark.parametrize(
    ("channels", "reason"),
    [
        ([("camx", "12")], "external material budget"),
        ([("mcm", "101")], "photolysis"),
        ([("waccm", "NO_O3"), ("mcm", "7")], "overlapping"),
    ],
)
def test_blocked(select, inputs, channels, reason):
    """Oxygen closure cannot supply external forcing or resolve overlap."""
    lock = select(*channels, close=True)
    before = lock.read_bytes()
    with pytest.raises(IncompatibleBoxInputError, match=reason):
        bind_closed_box(lock_path=lock, inputs=inputs)
    assert lock.read_bytes() == before
