"""Offline catalog 1.0.0 box checks with independent dimensional oracles."""

import json
import math
from copy import deepcopy
from dataclasses import replace
from itertools import pairwise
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
from particula.dynamics.chemistry.tests.budget_cases import (
    budget_report,
    continuation,
    simulation,
)
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.particles import ParticleData
from scripts import audit_chemistry_catalog as audit
from scripts.assess_gas_chemistry import observe
from scripts.catalog_box_checks import BUDGET_RTOL, COMPONENT_RTOL, FORMALDEHYDE
from scripts.gas_chemistry_checks import align
from scripts.gas_chemistry_fixtures import SCALE, Fixture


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


def test_numpy_gas_names(select, inputs):
    """String scalars from tabular inputs bind like their JSON values."""
    lock = select(("waccm", "NO_O3"))
    for column in inputs["columns"]:
        column["name"] = np.str_(column["name"])
    box = bind_closed_box(lock_path=lock, inputs=inputs)
    replay = bind_closed_box(lock_path=lock, inputs=box.to_dict())
    assert all(type(name) is str for name in box.bound.gas_names)
    assert box.bound == replay.bound
    assert _run(box, 1) == _run(replay, 1)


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


@pytest.mark.parametrize(
    "field, reason",
    [
        ({"photolysis": {}}, "isolated CAMx"),
        ({"falloff": "e3sm_ho2no2"}, "isolated HO2NO2f"),
    ],
)
def test_isolated_fields_on_network(select, inputs, field, reason):
    """An otherwise compatible pair still cannot use an isolated route."""
    lock = select(("waccm", "NO_O3"), ("waccm", "NO2_O3"))
    with pytest.raises(IncompatibleBoxInputError, match=reason):
        bind_closed_box(lock_path=lock, inputs=inputs | field)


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


@pytest.fixture
def formaldehyde():
    """Synthetic molecular exposure with an unrelated background lane."""
    return dict(
        format="particula.closed-gas-inputs/1",
        provenance="Synthetic exposure, CIAAW 2024 abridged masses",
        temperature_K=298,
        pressure_Pa=95000,
        duration_s=120,
        units="molecule/cm^3",
        columns=[
            dict(
                name=name,
                molar_mass_kg_per_mol=mass,
                initial=amount,
                saturation_ratio=0,
            )
            for name, mass, amount in [
                ("OH", 0.017007, 1e9),
                ("N2", 0.028014, 2e19),
                ("H2O", 0.018015, 0),
                ("CH2O", 0.030026, 1e9),
                ("H", 0.001008, 0),
                ("CO", 0.028010, 0),
            ]
        ],
    )


_EXPOSURE = ChemistrySolver(rtol=1e-9, atol=1e-22, first_step=120, max_step=120)


@pytest.mark.parametrize("volume", [0.25, 3.0])
@pytest.mark.parametrize("fixed", [(), ("OH",), ("OH", "H")])
def test_formaldehyde(select, formaldehyde, volume, fixed):
    """Check source kinetics, all five inventories and signed exchanges."""
    lock = select(("waccm", "CH2O_OH"))
    before = lock.read_bytes(), json.dumps(formaldehyde)
    (source,) = json.loads(before[0])["reactions"]
    assert source["line"] == 893
    assert source["reactants"] == {"OH": 1, "CH2O": 1}
    assert source["products"] == {"CO": 1, "H2O": 1, "H": 1}
    model = source["rate_model"]
    assert model["concentration_unit"] == "molecule/cm^3"
    assert model["time_unit"] == "s" and model["order"] == 2
    assert source["kinetics"] == [5.5e-12, 125, 0, 300]
    k = 5.5e-12 * math.exp(125 / 298)
    box = bind_closed_box(lock_path=lock, inputs=formaldehyde)
    np.testing.assert_allclose(
        box.bound.kinetics(298).coefficients,
        [k * 6.02214076e17],
        rtol=1e-14,
        atol=0,
    )
    result = budget_report(
        lock_path=lock,
        inputs=box.to_dict(),
        volume_m3=volume,
        solver=_EXPOSURE,
        prescribed=fixed,
    )
    assert before == (lock.read_bytes(), json.dumps(formaldehyde))
    assert result["box"] == box.to_dict()
    assert result["statistics"]["rejected"] > 0
    assert result["final_kg_m3"][1] == box.gas.concentration[0, 1]
    rows = result["species"]
    dose = 1e9
    exposure = k * dose * 120
    remaining = dose * (math.exp(-exposure) if fixed else 1 / (1 + exposure))
    # Evaluate in molecule/cm³ first, converting only the answers to SI.
    extent = (dose - remaining) / 6.02214076e17
    channel = result["channels"][source["id"]]
    np.testing.assert_allclose(
        [channel["extent_mol_m3"], channel["extent_mol"]],
        [extent, extent * volume],
        rtol=2e-8,
        atol=0,
    )
    assert set(rows) == {"CH2O", "OH", "CO", "H2O", "H"}
    mass = dict(
        CH2O=0.030026, OH=0.017007, CO=0.028010, H2O=0.018015, H=0.001008
    )
    atoms = dict(
        CH2O=[1, 2, 1], OH=[0, 1, 1], CO=[1, 0, 1], H2O=[0, 2, 1], H=[0, 1, 0]
    )
    budget = np.zeros(4)
    for name, row in rows.items():
        reactant = name in ("CH2O", "OH")
        start = dose / 6.02214076e17 if reactant else 0
        delta = -extent if reactant else extent
        supply = -delta if name in fixed else 0
        end = start if name in fixed else start + delta
        assert row["prescribed"] == (name in fixed)
        for key, amount in [
            ("initial", start),
            ("chemistry", delta),
            ("final", end),
            ("replacement", supply),
            ("target_change", 0),
        ]:
            data = row[key]
            np.testing.assert_allclose(
                [data["mol_m3"], data["mol"], data["kg_m3"], data["kg"]],
                [
                    amount,
                    amount * volume,
                    amount * mass[name],
                    amount * mass[name] * volume,
                ],
                rtol=1e-14 if key == "initial" else 2e-8,
                atol=0,
            )
        col = box.gas.name.index(name)
        assert result["final_kg_m3"][col] == row["final"]["kg_m3"]
        if name in fixed:
            assert row["initial"] == row["final"]
        budget += np.array([mass[name], *atoms[name]]) * (
            row["final"]["mol"]
            - row["initial"]["mol"]
            - row["replacement"]["mol"]
        )
    initial = np.array([0.047033, 1, 3, 2]) * dose / 6.02214076e17 * volume
    assert np.all(abs(budget) <= initial * 1e-12)
    for i, check in enumerate(
        [result["mass_kg"], *(result["atoms_mol"][a] for a in "CHO")]
    ):
        totals = check["per_box"]
        assert abs(totals["residual"]) <= initial[i] * 1e-12
        np.testing.assert_allclose(
            totals["initial"], initial[i], rtol=1e-14, atol=0
        )
        np.testing.assert_allclose(
            totals["initial"] + totals["external"],
            totals["final"],
            rtol=1e-12,
            atol=0,
        )


@pytest.mark.parametrize(
    ("source", "label", "prefactor", "activation"),
    [
        ("mcm", "7", 1.4e-12, 1310),
        ("mcm-full", "7", 1.4e-12, 1310),
        ("camx", "3", 2.07e-12, 1400),
        ("pmcamx", "3", 3e-12, 1500),
        ("wrf-chem", "T019", 3e-12, 1500),
        ("cmaq", "R036", 3e-12, 1500),
        ("e3sm", "lo3_no", 3e-12, 1500),
    ],
)
def test_evolving_oxygen(select, inputs, source, label, prefactor, activation):
    """All seven closure choices reserve O2 for evolving inventory."""
    channel = source, label
    with pytest.raises(IncompatibleBoxInputError, match="close-oxygen"):
        budget_report(lock_path=select(channel), inputs=inputs, volume_m3=3)
    lock = select(channel, close=True)
    with pytest.raises(IncompatibleBoxInputError, match="explicit evolving O2"):
        budget_report(
            lock_path=lock, inputs=inputs, volume_m3=3, prescribed=["O2"]
        )
    box = bind_closed_box(lock_path=lock, inputs=inputs)
    bound = box.bound
    with pytest.raises(ValueError, match="saved box"):
        GasChemistry(replace(bound, evolving_oxygen=False), prescribed=["O2"])
    standalone = bound.mechanism.bind(box.gas)
    fixed = GasChemistry(standalone, prescribed=["O2"])
    evolving = GasChemistry(bound, track_budget=True)
    evolving.bound = replace(bound)
    with pytest.raises(ValueError, match="change catalog binding"):
        fixed.bound = bound
    with pytest.raises(ValueError, match="change catalog binding"):
        evolving.bound = standalone
    result = budget_report(
        lock_path=lock, inputs=inputs, volume_m3=3, solver=_EXPOSURE
    )
    k = prefactor * math.exp(-activation / 298) * 6.02214076e17
    left = 1e-6 / (1 + k * 1e-6 * 60)
    for name, row in result["species"].items():
        assert row["replacement"]["mol"] == 0
        np.testing.assert_allclose(
            row["final"]["mol_m3"],
            left if name in ("NO", "O3") else 1e-6 - left,
            atol=0,
            rtol=2e-8,
        )
    for check in [result["mass_kg"], *result["atoms_mol"].values()]:
        totals = check["per_m3"]
        assert abs(totals["residual"]) <= totals["initial"] * 1e-12


@pytest.mark.parametrize(
    "source, label, close",
    [("waccm", "NO_O3", False), ("camx", "3", True), ("mcm", "7", True)],
)
def test_isolated_native_export(select, inputs, source, label, close):
    """The reviewed titration still replays with its selected O2 policy."""
    lock = select((source, label), close=close)
    dest = lock.with_name("native.json")
    ChemistryCatalog(read_only=True).export([], dest, lock_path=lock)
    box = bind_closed_box(lock_path=lock, inputs=inputs)
    assert json.loads(dest.read_bytes()) == box.bound.mechanism.to_dict()


def test_unassigned_atoms(select, inputs):
    """An O deficit is insufficient evidence for naming an O2 reservoir."""
    lock = select(("camx", "12"), close=True)
    dest = lock.with_name("prior.json")
    dest.write_bytes(b"previous")
    before = lock.read_bytes()
    with pytest.raises(ValueError, match=r"atoms.*'O': -2") as error:
        ChemistryCatalog(read_only=True).export([], dest, lock_path=lock)
    assert json.loads(before)["reactions"][0]["id"] in str(error.value)
    assert dest.read_bytes() == b"previous" and lock.read_bytes() == before
    with pytest.raises(IncompatibleBoxInputError, match=r"atoms.*'O': -2"):
        budget_report(
            lock_path=lock, inputs=inputs, volume_m3=1, prescribed=["O2"]
        )


def test_shared_reservoir(select, inputs):
    """Track both signs of a shared NO2 column with one external owner."""
    lock = select(("waccm", "NO_O3"), ("waccm", "NO2_O3"))
    inputs["columns"][2]["initial"] = 1e-6
    inputs["columns"].append(
        dict(
            name="NO3",
            initial=0,
            molar_mass_kg_per_mol=0.062004,
            saturation_ratio=0,
        )
    )
    result = budget_report(
        lock_path=lock,
        inputs=inputs,
        volume_m3=3,
        prescribed=["NO2"],
        solver=_EXPOSURE,
    )
    rows = result["species"]
    dioxide = rows["NO2"]
    assert dioxide["role"] == "shared reservoir"
    assert dioxide["initial"] == dioxide["final"]
    made = 3e-6 - rows["NO"]["final"]["mol"]
    consumed = rows["NO3"]["final"]["mol"]
    assert made > consumed > 0
    np.testing.assert_allclose(
        dioxide["replacement"]["mol"], consumed - made, rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        rows["O2"]["final"]["mol"], consumed + made, rtol=1e-12, atol=0
    )


def test_double_reactant(select, formaldehyde):
    """Two OH are supplied per event even if every column is held."""
    lock = select(("waccm", "OH_OH"))
    formaldehyde["columns"].append(
        dict(
            name="O",
            initial=0,
            molar_mass_kg_per_mol=0.015999,
            saturation_ratio=0,
        )
    )
    result = budget_report(
        lock_path=lock,
        inputs=formaldehyde,
        volume_m3=0.25,
        prescribed=["OH", "O", "H2O"],
    )
    extent = 1.8e-12 * 1e9**2 * 120 / 6.02214076e17
    for name, count in [("OH", 2), ("O", -1), ("H2O", -1)]:
        row = result["species"][name]
        assert row["role"] == (
            "buffered reactant" if count > 0 else "product sink"
        )
        np.testing.assert_allclose(
            row["replacement"]["mol_m3"], count * extent, rtol=1e-12, atol=0
        )


def test_zero_and_depletion(select, formaldehyde):
    """Check zero exposure, many OH turnovers, domain retries and depletion."""
    lock = select(("waccm", "CH2O_OH"))
    args = dict(
        lock_path=lock, inputs=formaldehyde, volume_m3=1, prescribed=["OH"]
    )
    formaldehyde["columns"][0]["initial"] = 0
    zero = budget_report(**args, solver=_EXPOSURE)
    assert zero["final_kg_m3"] == zero["box"]["initial_kg_m3"]
    assert all(
        row["replacement"]["mol"] == 0 for row in zero["species"].values()
    )
    formaldehyde["columns"][0]["initial"] = 1e9
    formaldehyde["columns"][3]["initial"] = 1e10
    formaldehyde["duration_s"] = 4000
    result = budget_report(
        **args,
        solver=ChemistrySolver(
            rtol=1e-9, atol=1e-22, first_step=4000, max_step=4000
        ),
    )
    assert result["statistics"]["domain_rejected"] > 0
    rows = result["species"]
    assert 0 <= rows["CH2O"]["final"]["mol_m3"] < 1e-20
    np.testing.assert_allclose(
        rows["OH"]["replacement"]["mol_m3"],
        1e10 / 6.02214076e17,
        rtol=1e-12,
        atol=0,
    )


def test_kinetic_modifier(select, inputs):
    """O2 controls quenching without needing any make-up flux."""
    lock = select(("waccm", "O1D_O2b"))
    inputs["duration_s"] = 0.1
    inputs["columns"] = [
        dict(
            name=name,
            initial=amount,
            molar_mass_kg_per_mol=mass,
            saturation_ratio=0,
        )
        for name, amount, mass in [
            ("O1D", 1e-6, 0.015999),
            ("O", 0, 0.015999),
            ("O2", 1e-6, 0.031998),
        ]
    ]
    result = budget_report(
        lock_path=lock, inputs=inputs, volume_m3=1, solver=_EXPOSURE
    )
    oxygen = result["species"]["O2"]
    assert oxygen["role"] == "kinetic modifier"
    assert oxygen["initial"] == oxygen["final"]
    assert oxygen["replacement"]["mol"] == 0
    k = 6.6e-12 * math.exp(55 / 298) * 6.02214076e17
    np.testing.assert_allclose(
        result["species"]["O1D"]["final"]["mol_m3"],
        1e-6 * math.exp(-k * 1e-6 * 0.1),
        rtol=2e-8,
        atol=0,
    )


@pytest.mark.parametrize("step", [10.0, 1.0, 0.1, 0.05])
@pytest.mark.parametrize(
    ("name", "ch2o", "oh", "water", "sign"),
    [
        ("H2O", 1e8, 1e5, 3e17, 1),
        ("CH2O", 3e17, 1e5 / 3e9, 0, -1),
    ],
)
def test_trace_change_on_large_inventory(
    select, formaldehyde, step, name, ch2o, oh, water, sign
):
    """Resolve both signs even when a step adds less than half an ulp."""
    lock = select(("waccm", "CH2O_OH"))
    doses = {"CH2O": ch2o, "OH": oh, "H2O": water}
    for column in formaldehyde["columns"]:
        column["initial"] = doses.get(column["name"], 0)
    run = budget_report(
        lock_path=lock,
        inputs=formaldehyde,
        volume_m3=3,
        prescribed=["OH"],
        solver=ChemistrySolver(rtol=1e-9, atol=1e-22, max_step=step),
    )
    k = 5.5e-12 * math.exp(125 / 298)
    extent = -ch2o * math.expm1(-k * oh * 120) / 6.02214076e17
    row = run["species"][name]
    start = row["initial"]
    end = row["final"]
    mass = {"CH2O": 0.030026, "H2O": 0.018015}[name]
    for key, factor in [("mol_m3", 1), ("kg_m3", mass)]:
        expected = start[key] + sign * extent * factor
        assert abs(end[key] - expected) <= math.ulp(expected)
    index = run["box"]["species_map"]["gas:" + name]["column"]
    assert end["kg_m3"] == run["final_kg_m3"][index]
    assert end["kg"] == end["kg_m3"] * 3
    assert end["mol"] == end["mol_m3"] * 3
    fixed = run["species"]["OH"]
    assert fixed["initial"] == fixed["final"]
    np.testing.assert_allclose(
        [row["chemistry"]["mol_m3"], fixed["replacement"]["mol_m3"]],
        [sign * extent, extent],
        rtol=1e-12,
        atol=0,
    )


def test_default_trace_water(select, formaldehyde):
    """Default step limits must preserve a thirty-ulp water increase."""
    doses = {"CH2O": 1e8, "OH": 1e4, "H2O": 3e17}
    for column in formaldehyde["columns"]:
        column["initial"] = doses.get(column["name"], 0)
    run = budget_report(
        lock_path=select(("waccm", "CH2O_OH")),
        inputs=formaldehyde,
        volume_m3=3,
        prescribed=["OH"],
    )
    water = run["species"]["H2O"]
    k = 5.5e-12 * math.exp(125 / 298)
    extent = -1e8 * math.expm1(-k * 1e4 * 120) / 6.02214076e17
    assert water["final"]["mol_m3"] == water["initial"]["mol_m3"] + extent
    np.testing.assert_allclose(
        water["chemistry"]["mol_m3"], extent, rtol=1e-12, atol=0
    )


def test_depleted_trace_remainder(select, formaldehyde):
    """Resolve a tiny positive remainder without subtracting two large doses."""
    formaldehyde["duration_s"] = 4000
    run = budget_report(
        lock_path=select(("waccm", "CH2O_OH")),
        inputs=formaldehyde,
        volume_m3=3,
        prescribed=["OH"],
        solver=ChemistrySolver(
            rtol=1e-9, atol=1e-32, first_step=4000, max_step=4000
        ),
    )
    k = 5.5e-12 * math.exp(125 / 298)
    expected = 1e9 * math.exp(-k * 1e9 * 4000) / 6.02214076e17
    np.testing.assert_allclose(
        run["species"]["CH2O"]["final"]["mol_m3"],
        expected,
        rtol=1e-6,
        atol=0,
    )


@pytest.mark.parametrize(
    ("duration", "refined", "volume"),
    [
        (1.29e-5, False, 0.25),
        (1.295e-5, False, 1000),
        (1.30e-5, False, 0.25),
        (1.31e-5, False, 0.25),
        (1e-4, True, 0.25),
    ],
)
def test_extreme_quenching(select, inputs, duration, refined, volume):
    """Quenching must report O and unchanged O2 even at the float limit."""
    inputs.update(duration_s=duration, pressure_Pa=101325)
    inputs["columns"] = [
        dict(
            name=name,
            initial=amount,
            molar_mass_kg_per_mol=mass,
            saturation_ratio=0,
        )
        for name, amount, mass in [
            ("O1D", 1e-6, 0.015999),
            ("O", 0, 0.015999),
            ("O2", 8.5, 0.031998),
        ]
    ]
    solver = (
        ChemistrySolver(first_step=1e-9, max_step=1e-8, rtol=1e-9, atol=1e-22)
        if refined
        else ChemistrySolver()
    )
    run = budget_report(
        lock_path=select(("waccm", "O1D_O2b")),
        inputs=inputs,
        volume_m3=volume,
        solver=solver,
    )
    gases = run["species"]
    left = gases["O1D"]["final"]
    k = 6.6e-12 * math.exp(55 / 298) * 6.02214076e17
    gain = -1e-6 * math.expm1(-k * 8.5 * duration)
    assert 0 <= left["mol_m3"] < solver.atol
    assert left["mol"] == left["mol_m3"] * volume
    assert left["kg_m3"] == run["final_kg_m3"][0] == left["mol_m3"] * 0.015999
    assert left["kg"] == left["mol"] * 0.015999
    assert gases["O2"]["final"] == gases["O2"]["initial"]
    assert all(row["replacement"]["mol"] == 0 for row in gases.values())
    (channel,) = run["channels"].values()
    np.testing.assert_allclose(
        [gases["O"]["final"]["mol_m3"], channel["extent_mol_m3"]],
        [gain, gain],
        rtol=1e-12,
        atol=0,
    )
    assert abs(run["mass_kg"]["per_m3"]["residual"]) <= 1e-12 * 1e-6 * 0.015999
    assert abs(run["atoms_mol"]["O"]["per_m3"]["residual"]) <= 1e-12 * 1e-6


def test_extreme_buffered_depletion(select, formaldehyde):
    """Retain supply and products when a depleted mass rounds to zero."""
    formaldehyde.update(duration_s=0.002, units="mol/m^3")
    for column in formaldehyde["columns"]:
        column["initial"] = {"CH2O": 1e-6, "OH": 0.1}.get(column["name"], 0)
    run = budget_report(
        lock_path=select(("waccm", "CH2O_OH")),
        inputs=formaldehyde,
        volume_m3=0.25,
        prescribed=["OH"],
        solver=ChemistrySolver(first_step=1e-7, max_step=1e-6),
    )
    gases = run["species"]
    assert gases["OH"]["initial"] == gases["OH"]["final"]
    assert 0 <= gases["CH2O"]["final"]["mol_m3"] < 1e-14
    np.testing.assert_allclose(
        [
            gases["OH"]["replacement"]["mol_m3"],
            *(gases[name]["final"]["mol_m3"] for name in ("CO", "H", "H2O")),
        ],
        1e-6,
        rtol=1e-12,
        atol=0,
    )


_TARGETS = (
    Path(__file__).resolve().parents[2]
    / "docs/data/gas-chemistry/oh-targets.json"
)


def _trajectory(mode):
    forcing = json.loads(_TARGETS.read_text())
    if mode == "ramp":
        forcing["targets"]["OH"].update(
            source="model",
            provenance="Synthetic linear model",
            interpolation="linear",
            values=[1e9 + t * 1e7 for t in forcing["times_s"]],
        )
    return forcing


def _reference(mode, t):
    """Integrate OH independently in molecules s/cm³."""
    if mode == "constant":
        return 1e9, 1e9 * t
    if mode == "ramp":
        return 1e9 + 1e7 * t, 1e9 * t + 5e6 * t * t
    if t < 17:
        return 1e9, 1e9 * t
    if t < 53:
        return 2e9, 17e9 + 2e9 * (t - 17)
    if t < 91:
        return 2.5e8, 89e9 + 2.5e8 * (t - 53)
    return 1e9, 98.5e9 + 1e9 * (t - 91)


_OH_SELECTION = (
    "aae7f44bb36ffd2aa0dd824993150a02b24f3b7caed3566f76236a8dad320f36"
)
_OH_SOURCE = (
    "waccm:TSMLT1@"
    "7da64ddd0dc06f4a6be51c3bd5b26eca3f56d5bf9aab21f3022b1fe6228cef3d"
)
_OH_CHANNEL = (
    f"{_OH_SOURCE}:catalog@"
    "c1b2d4dc00cb0cce22bda86b5be72a890f7afaffabcf08141c16ad2c5f519557"
    "/CH2O_OH"
)
_OH_NAMES = ("CH2O", "OH", "CO", "H2O", "H")
_OH_MASSES = np.array([FORMALDEHYDE[name] for name in _OH_NAMES])
_OH_NET = np.array([-1, -1, 1, 1, 1])
_OH_WEIGHTS = {
    "C": np.array([1, 0, 1, 0, 0]),
    "H": np.array([2, 1, 0, 2, 1]),
    "O": np.array([1, 1, 1, 1, 0]),
    "mass": _OH_MASSES,
}


def _oh_lock(select):
    """Pin both the catalog selection and the original source reaction."""
    path = select(("waccm", "CH2O_OH"))
    lock = json.loads(path.read_text())
    assert lock["sha256"] == _OH_SELECTION
    (record,) = lock["reactions"]
    assert record["id"] == _OH_CHANNEL
    assert record["source_id"] == f"{_OH_SOURCE}/CH2O_OH"
    return path


def _check_oh_totals(report, volume, initial, final, exchange, supply):
    """Close active inventories and the reported totals independently."""
    assert set(report["atoms_mol"]) == {"C", "H", "O"}
    for name, weights in _OH_WEIGHTS.items():
        budget = (
            report["mass_kg"] if name == "mass" else report["atoms_mol"][name]
        )
        for unit, scale in (("per_m3", 1), ("per_box", volume)):
            totals = budget[unit]
            start = (weights @ initial) * scale
            end = (weights @ final) * scale
            external = (weights @ exchange) * scale
            supplied = weights[1] * supply * scale
            observed = [totals[k] for k in ("initial", "final", "external")]
            np.testing.assert_allclose(
                observed, [start, end, external], rtol=BUDGET_RTOL, atol=0
            )
            np.testing.assert_allclose(
                observed,
                [start, start + supplied, supplied],
                rtol=COMPONENT_RTOL,
                atol=0,
            )
            other = totals["other_processes"]
            assert other == 0
            reported = math.fsum(
                [
                    totals["final"],
                    -totals["initial"],
                    -totals["external"],
                    -other,
                ]
            )
            actual = math.fsum([end, -start, -external])
            limit = BUDGET_RTOL * start
            assert abs(actual) <= limit
            assert abs(reported) <= limit
            assert abs(totals["residual"]) <= limit
            assert abs(totals["residual"] - reported) <= limit


def _oh_densities(result):
    """Read the active columns by name and separately verify inert nitrogen."""
    box = result["box"]
    names = [column["name"] for column in box["inputs"]["columns"]]
    assert sorted(names) == sorted((*_OH_NAMES, "N2"))
    active = [names.index(name) for name in _OH_NAMES]
    tracer = names.index("N2")
    density = np.asarray(result["final_kg_m3"])
    assert density.shape == (len(names),)
    assert np.all(np.isfinite(density) & (density >= 0))
    assert density[tracer] == box["initial_kg_m3"][tracer]
    np.testing.assert_allclose(
        [box["initial_mol_m3"][tracer], density[tracer]],
        [2e19 / SCALE, 2e19 / SCALE * 0.028014],
        rtol=BUDGET_RTOL,
        atol=0,
    )
    dose = np.array([1e9, 1e9, 0, 0, 0]) / SCALE
    initial = np.asarray(box["initial_kg_m3"])[active] / _OH_MASSES
    final = density[active] / _OH_MASSES
    np.testing.assert_allclose(initial, dose, rtol=BUDGET_RTOL, atol=0)
    np.testing.assert_allclose(
        np.asarray(box["initial_mol_m3"])[active],
        dose,
        rtol=BUDGET_RTOL,
        atol=0,
    )
    return initial, final


def _check_oh_species(rows, volume, initial, final, expected, extent, shift):
    """Compare kinetic predictions and accepted transfers in both unit scales."""
    gain = expected[2]
    units = ("mol_m3", "mol", "kg_m3", "kg")
    assert set(rows) == set(_OH_NAMES)
    exchange = np.zeros(len(_OH_NAMES))
    for i, name in enumerate(_OH_NAMES):
        row = rows[name]
        fixed = shift is not None and name == "OH"
        assert row["prescribed"] == fixed
        assert not any(row["other_processes"].values())
        mass = _OH_MASSES[i]
        scale = np.array([1, volume, mass, mass * volume])
        # Analytical expectations use the theoretical gain. Accounting uses
        # the actual extent, including its sign for each reacting species.
        for key, amount, reference in (
            ("initial", initial[i], None),
            ("final", final[i], expected[i]),
            ("chemistry", _OH_NET[i] * extent, _OH_NET[i] * gain),
            ("replacement", extent if fixed else 0, gain if fixed else 0),
            ("target_change", shift if fixed else 0, None),
            ("other_processes", 0, None),
        ):
            assert set(row[key]) == set(units)
            actual = [row[key][unit] for unit in units]
            np.testing.assert_allclose(
                actual, amount * scale, rtol=BUDGET_RTOL, atol=0
            )
            if reference is not None:
                np.testing.assert_allclose(
                    actual, reference * scale, rtol=COMPONENT_RTOL, atol=0
                )
        exchange[i] = math.fsum(
            row[key]["mol_m3"] for key in ("replacement", "target_change")
        )
        for unit in units:
            start, end = row["initial"][unit], row["final"][unit]
            balance = math.fsum(
                [
                    end,
                    -start,
                    -row["chemistry"][unit],
                    -row["replacement"][unit],
                    -row["target_change"][unit],
                    -row["other_processes"][unit],
                ]
            )
            assert abs(balance) <= BUDGET_RTOL * max(start, end)
    np.testing.assert_allclose(
        final - initial - exchange, _OH_NET * extent, rtol=BUDGET_RTOL, atol=0
    )
    return exchange


def _check_target(result, mode, t, volume):
    """Separate analytical accuracy from closure of the accepted trajectory."""
    assert result["origin_s"] == 0
    assert result["time_s"] == t
    assert result["volume_m3"] == volume
    assert result["box"]["selection_sha256"] == _OH_SELECTION
    assert list(result["channels"]) == [_OH_CHANNEL]
    channel = result["channels"][_OH_CHANNEL]
    assert channel["reaction_id"] == f"{_OH_SOURCE}/CH2O_OH"
    assert channel["net"] == {
        f"gas:{name}": count
        for name, count in zip(_OH_NAMES, _OH_NET, strict=True)
    }
    assert channel["orders"] == {"gas:CH2O": 1, "gas:OH": 1}
    k = 5.5e-12 * math.exp(125 / 298)
    if mode != "closed":
        target, area = _reference(mode, t)
        left = 1e9 * math.exp(-k * area)
        shift = (target - 1e9) / SCALE
        np.testing.assert_allclose(
            result["exposure_mol_s_m3"]["OH"],
            area / SCALE,
            rtol=BUDGET_RTOL,
            atol=0,
        )
    else:
        target = left = 1e9 / (1 + k * 1e9 * t)
        shift = None
        assert result["exposure_mol_s_m3"] == {}
    gain = (1e9 - left) / SCALE
    expected = [left / SCALE, target / SCALE, gain, gain, gain]
    extent = channel["extent_mol_m3"]
    np.testing.assert_allclose(
        [extent, channel["extent_mol"]],
        [gain, gain * volume],
        rtol=COMPONENT_RTOL,
        atol=0,
    )
    np.testing.assert_allclose(
        channel["extent_mol"], extent * volume, rtol=BUDGET_RTOL, atol=0
    )

    initial, final = _oh_densities(result)
    exchange = _check_oh_species(
        result["species"], volume, initial, final, expected, extent, shift
    )
    _check_oh_totals(
        result,
        volume,
        initial,
        final,
        exchange,
        gain + shift if shift is not None else 0,
    )


def _check_oh_interval(result, mode, start, stop, volume):
    """The budget starts at zero, but each step starts at the last stop."""
    assert result["start_s"] == start
    _check_target(result, mode, stop, volume)


def _snapshot_report(owner, gas, inputs):
    """Bind a detached ledger to the actual state and supplied column order."""
    snapshot = owner.snapshot()
    report = gas.report(snapshot)
    assert report["box"]["inputs"] == inputs
    assert list(snapshot.gas.name) == [c["name"] for c in inputs["columns"]]
    np.testing.assert_array_equal(
        snapshot.gas.concentration[0], report["final_kg_m3"]
    )
    return report


def _oh_controls(mode):
    if mode == "constant":
        return {"prescribed": ["OH"]}
    if mode == "closed":
        return {"track_budget": True}
    return {"forcing": _trajectory(mode)}


@pytest.mark.parametrize("mode", ["pulse", "closed"])
def test_oh_budget_corruption(select, formaldehyde, mode):
    """Reject inconsistent inventories even with the original residuals."""
    owner, gas = simulation(
        lock_path=_oh_lock(select),
        inputs=formaldehyde,
        volume_m3=0.25,
        solver=_EXPOSURE,
        forcing=_trajectory("pulse") if mode == "pulse" else None,
    )
    owner.step(53)
    report = _snapshot_report(owner, gas, formaldehyde)
    _check_oh_interval(report, mode, 0, 53, 0.25)
    (rid,) = report["channels"]
    # Perturb nonzero entries inside the kinetic tolerance but outside
    # the inventory tolerance. Insert spurious transfers into zero lanes.
    for path in (
        ("species", "OH", "initial", "mol"),
        ("species", "CO", "final", "mol"),
        ("species", "H2O", "chemistry", "kg_m3"),
        ("species", "OH", "replacement", "kg"),
        ("species", "OH", "target_change", "mol_m3"),
        ("species", "H", "other_processes", "mol"),
        ("channels", rid, "extent_mol"),
        ("channels", rid, "extent_mol_m3"),
        ("mass_kg", "per_box", "external"),
        ("mass_kg", "per_box", "other_processes"),
        ("atoms_mol", "H", "per_box", "final"),
        ("atoms_mol", "O", "per_m3", "external"),
        ("atoms_mol", "C", "per_m3", "initial"),
        ("final_kg_m3", 1),  # N2
        ("final_kg_m3", 3),  # CH2O
    ):
        damaged = deepcopy(report)
        parent = damaged
        for key in path[:-1]:
            parent = parent[key]
        field = path[-1]
        parent[field] = parent[field] * (1 + 1e-9) if parent[field] else 1.0
        with pytest.raises(AssertionError):
            _check_target(damaged, mode, 53, 0.25)

    # Individually accurate totals can still fail their signed balance.
    damaged = deepcopy(report)
    totals = damaged["mass_kg"]["per_box"]
    totals["initial"] *= 1 - 8e-13
    totals["final"] *= 1 + 8e-13
    with pytest.raises(AssertionError):
        _check_target(damaged, mode, 53, 0.25)


@pytest.mark.parametrize("mode", ["closed", "constant", "pulse", "ramp"])
def test_oh_identity_corruption(select, formaldehyde, mode):
    """Reject a mislabeled reaction or clock even with unchanged extents."""
    controls = {} if mode == "closed" else _oh_controls(mode)
    owner, gas = simulation(
        lock_path=_oh_lock(select),
        inputs=formaldehyde,
        volume_m3=0.25,
        solver=_EXPOSURE,
        **controls,
    )
    owner.step(40.25)
    resumed = CPUSimulation.resume(owner.checkpoint(), gas)
    resumed.step(53)
    report = _snapshot_report(resumed, gas, formaldehyde)
    _check_oh_interval(report, mode, 40.25, 53, 0.25)
    channel = report["channels"][_OH_CHANNEL]
    for change in (
        {"origin_s": 40.25},
        {"start_s": 0},
        {"box": report["box"] | {"selection_sha256": "0" * 64}},
        {"channels": {"wrong-channel": channel}},
        {"channels": {_OH_CHANNEL: channel, "duplicate": channel}},
    ):
        with pytest.raises(AssertionError):
            _check_oh_interval(report | change, mode, 40.25, 53, 0.25)
    for change in (
        {"reaction_id": _OH_CHANNEL},
        {"net": channel["net"] | {"gas:OH": 1}},
        {"orders": channel["orders"] | {"gas:OH": 2}},
    ):
        damaged = report | {"channels": {_OH_CHANNEL: channel | change}}
        with pytest.raises(AssertionError):
            _check_oh_interval(damaged, mode, 40.25, 53, 0.25)


@pytest.mark.parametrize("mode", ["constant", "pulse", "ramp"])
@pytest.mark.parametrize("volume", [0.25, 3.0])
def test_target_history(select, formaldehyde, mode, volume, tmp_path):
    """Compare knots, interior times, retries and cumulative signed budgets."""
    args = dict(
        lock_path=_oh_lock(select),
        inputs=formaldehyde,
        volume_m3=volume,
        solver=_EXPOSURE,
        **_oh_controls(mode),
    )
    whole, process = simulation(**args)
    assert whole.step(120) == 120
    full = _snapshot_report(whole, process, formaldehyde)
    assert full["statistics"]["rejected"] > 0
    _check_oh_interval(full, mode, 0, 120, volume)
    owner, gas = simulation(**args)
    uninterrupted, control = simulation(**args)
    path = tmp_path / "chemistry.npz"
    stops = [0, 17, 40.25, 53, 75, 91, 120]
    for start, time in pairwise(stops):
        assert owner.time == start
        assert owner.step(time) == time
        assert uninterrupted.step(time) == time
        result = _snapshot_report(owner, gas, formaldehyde)
        assert result == control.report(uninterrupted.snapshot())
        assert continuation(owner) == continuation(uninterrupted)
        _check_oh_interval(result, mode, start, time, volume)
        save_cpu_checkpoint(owner.checkpoint(), path)
        checkpoint = load_cpu_checkpoint(path)
        if time == 53 and mode != "constant":
            changed = _trajectory(mode)
            changed["targets"]["OH"]["values"][-1] *= 2
            other = GasChemistry(gas.bound, _EXPOSURE, forcing=changed)
            with pytest.raises(ValueError, match="incompatible|configuration"):
                CPUSimulation.resume(checkpoint, other)
        owner = CPUSimulation.resume(checkpoint, gas)
        assert gas.report(owner.snapshot()) == result
    for name, row in result["species"].items():
        np.testing.assert_allclose(
            row["final"]["mol_m3"],
            full["species"][name]["final"]["mol_m3"],
            rtol=2e-8,
            atol=0,
        )
    for rid, channel in result["channels"].items():
        np.testing.assert_allclose(
            channel["extent_mol_m3"],
            full["channels"][rid]["extent_mol_m3"],
            rtol=2e-8,
            atol=0,
        )
    assert result["exposure_mol_s_m3"] == full["exposure_mol_s_m3"]


def _closed_oh_case(lock, inputs, volume, steps):
    """Use the same binding for CPU accounting and closed device steps."""
    box = bind_closed_box(lock_path=lock, inputs=inputs)
    initial = np.array([[1e9, 1e9, 0, 0, 0]]) / SCALE
    step = 120 / steps
    times = np.arange(1, steps + 1)[:, None, None] * step
    k = 5.5e-12 * math.exp(125 / 298)
    extent = (1e9 - 1e9 / (1 + k * 1e9 * times)) / SCALE
    expected = initial + extent * _OH_NET
    return Fixture(
        "CH2O_OH",
        box.aerosol(volume),
        GasChemistry(box.bound, _EXPOSURE),
        step,
        _OH_NAMES,
        _OH_MASSES,
        initial,
        {"bimolecular": expected},
        COMPONENT_RTOL,
        0.0,
        {"id": _OH_CHANNEL},
    )


def _check_closed_oh(case, actual):
    """Reconstruct closed C, H, O and kg from named active lanes only."""
    expected = case.expected["bimolecular"]
    np.testing.assert_allclose(actual, expected, rtol=case.rtol, atol=0)
    np.testing.assert_allclose(
        actual - case.initial, expected - case.initial, rtol=case.rtol, atol=0
    )
    weights = np.array(list(_OH_WEIGHTS.values()))
    for scale in (1, case.state.particles.volume[:, None]):
        total = (actual @ weights.T) * scale
        start = (case.initial @ weights.T) * scale
        np.testing.assert_allclose(
            total,
            np.broadcast_to(start, total.shape),
            rtol=BUDGET_RTOL,
            atol=0,
        )


@pytest.mark.parametrize("device", ["numpy", "cuda:0"])
@pytest.mark.parametrize("volume", [0.25, 3.0])
def test_evolving_oh(select, formaldehyde, volume, device):
    """Compare synchronized closed snapshots with the CPU ledger and theory."""
    if device != "numpy":
        _require_cuda()
    lock = _oh_lock(select)
    if volume > 1:
        formaldehyde["columns"].reverse()
    for steps in (1, 2):
        case = _closed_oh_case(lock, formaldehyde, volume, steps)
        np.testing.assert_allclose(
            align(case, case.state), case.initial, rtol=1e-14, atol=0
        )
        cpu, evidence = observe(case, "numpy")
        _check_closed_oh(case, cpu)
        for report, time, density in zip(
            evidence["cpu_budget"],
            evidence["time_s"],
            evidence["kg_m3"],
            strict=True,
        ):
            assert report["box"]["inputs"] == formaldehyde
            np.testing.assert_array_equal(report["final_kg_m3"], density[0])
            _check_oh_interval(report, "closed", time - case.step, time, volume)
        if device != "numpy":
            actual, resident = observe(case, device)
            assert resident["cpu_budget"] == []
            _check_closed_oh(case, actual)
            np.testing.assert_allclose(actual, cpu, rtol=case.rtol, atol=0)


def _require_cuda():
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")


@pytest.mark.parametrize("mode", ["closed", "constant", "pulse", "ramp"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_oh_budget_requires_native_cpu(select, formaldehyde, mode, device):
    """Reject every budget before resident preparation can lose exchange."""
    pytest.importorskip("warp")
    if device == "cuda:0":
        _require_cuda()
    from particula import ProcessRegistry
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter

    box = bind_closed_box(
        lock_path=select(("waccm", "CH2O_OH")), inputs=formaldehyde
    )
    controls = _oh_controls(mode)
    gas = GasChemistry(box.bound, _EXPOSURE, **controls)
    registry: ProcessRegistry[GasChemistryAdapter] = ProcessRegistry()
    registry.register(GasChemistry, GasChemistryAdapter())
    state = box.aerosol(0.25)
    before = box.aerosol(0.25)
    with pytest.raises(
        NotImplementedError, match="gas budgets require native CPU"
    ):
        gas.prepare(
            state, time_step=120, device=device, process_registry=registry
        )
    np.testing.assert_array_equal(
        state.gas.concentration, before.gas.concentration
    )
    assert state.gas.name == before.gas.name
    np.testing.assert_array_equal(state.gas.molar_mass, before.gas.molar_mass)
    np.testing.assert_array_equal(
        state.particles.volume, before.particles.volume
    )
    np.testing.assert_array_equal(
        state.environment.temperature, before.environment.temperature
    )
    np.testing.assert_array_equal(
        state.environment.pressure, before.environment.pressure
    )
    assert not state.fields.specs
    assert controls == _oh_controls(mode)


def test_oh_forcing_preflight(select, formaldehyde):
    """A second OH owner or missing support invalidates the whole schedule."""
    box = bind_closed_box(
        lock_path=select(("waccm", "CH2O_OH")), inputs=formaldehyde
    )
    pulse = _trajectory("pulse")
    with pytest.raises(IncompatibleBoxInputError, match="duplicate reservoir"):
        GasChemistry(box.bound, prescribed=["OH"], forcing=pulse)
    with pytest.raises(IncompatibleBoxInputError, match="units"):
        GasChemistry(box.bound, forcing=pulse | {"units": "ppm"})
    pulse["targets"]["OH"]["max_gap_s"] = 37
    with pytest.raises(IncompatibleBoxInputError, match="max_gap_s"):
        GasChemistry(box.bound, forcing=pulse)


@pytest.mark.parametrize("mode", ["pulse", "ramp"])
def test_refine_exposure(select, formaldehyde, mode):
    """Halve a controlling step cap independently of the tolerance check."""
    args = dict(
        lock_path=select(("waccm", "CH2O_OH")),
        inputs=formaldehyde,
        volume_m3=3,
        forcing=_trajectory(mode),
    )
    _, area = _reference(mode, 120)
    exact = 1e9 * math.exp(-5.5e-12 * math.exp(125 / 298) * area)
    errors = []
    for step in (4, 2, 1):
        result = budget_report(
            **args,
            solver=ChemistrySolver(
                first_step=step, max_step=step, rtol=0, atol=1e-10
            ),
        )
        assert result["statistics"]["rejected"] == 0
        left = result["species"]["CH2O"]["final"]["mol_m3"] * 6.02214076e17
        errors.append(abs(left / exact - 1))
    assert errors[2] < errors[1] < errors[0]


def test_constant_series_and_scoring(select, formaldehyde):
    """Equivalent forcing and held OH, with observations downstream only."""
    from particula.dynamics.chemistry.observations import ObservationSeries

    args = dict(
        lock_path=select(("waccm", "CH2O_OH")),
        inputs=formaldehyde,
        volume_m3=3,
        solver=_EXPOSURE,
    )
    constant = budget_report(**args, prescribed=["OH"])
    forcing = _trajectory("pulse")
    forcing["times_s"] = [0, 120]
    forcing["targets"]["OH"].update(values=[1e9, 1e9], qc=[0, 0], max_gap_s=120)
    series = budget_report(**args, forcing=forcing)
    for field in ("species", "channels", "mass_kg", "atoms_mol", "statistics"):
        assert series[field] == constant[field]
    closed = budget_report(**args)
    predicted = [[closed["species"]["OH"]["final"]["mol_m3"] * 6.02214076e17]]
    scores = [
        ObservationSeries.create([120], [[oh]], [[1e16]]).loss(predicted)[0]
        for oh in [1e9, 2e9]
    ]
    assert scores[0] != scores[1]
    assert closed == budget_report(**args)


def test_forcing_cannot_override_closure(select, inputs):
    """Neither an atom deficit nor mandatory evolving O₂ admits a target."""
    forcing = _trajectory("pulse")
    forcing["units"] = inputs["units"]
    row = forcing["targets"].pop("OH")
    row.update(values=[0] * 5)
    forcing["targets"]["O2"] = row
    forcing["times_s"] = [0, 10, 20, 30, 60]
    for channel, reason in [
        (("mcm", "7"), "explicit evolving O2"),
        (("camx", "12"), "external material budget"),
    ]:
        with pytest.raises(IncompatibleBoxInputError, match=reason):
            budget_report(
                lock_path=select(channel, close=True),
                inputs=inputs,
                volume_m3=3,
                forcing=forcing,
            )


def test_target_trace_across_knots(select, formaldehyde):
    """Resolve a water gain despite sub-ulp steps and repeated restarts."""
    doses = {"CH2O": 1e8, "OH": 1e4, "H2O": 3e17}
    for column in formaldehyde["columns"]:
        column["initial"] = doses.get(column["name"], 0)
    forcing = _trajectory("pulse")
    forcing["targets"]["OH"]["values"] = [1e4, 2e4, 2.5e3, 1e4, 1e4]
    args = dict(
        lock_path=select(("waccm", "CH2O_OH")),
        inputs=formaldehyde,
        volume_m3=3,
        forcing=forcing,
        solver=ChemistrySolver(max_step=0.1),
    )
    full, gas = simulation(**args)
    full.step(120)
    owner, _ = simulation(**args)
    for t in forcing["times_s"][1:]:
        owner.step(t)
        owner = CPUSimulation.resume(owner.checkpoint(), gas)
    assert continuation(owner) == continuation(full)
    run = gas.report(owner.snapshot())
    k = 5.5e-12 * math.exp(125 / 298)
    extent = -1e8 * math.expm1(-k * 127.5e4) / 6.02214076e17
    water = run["species"]["H2O"]
    expected = water["initial"]["mol_m3"] + extent
    assert abs(water["final"]["mol_m3"] - expected) <= math.ulp(expected)
    np.testing.assert_allclose(
        run["species"]["OH"]["replacement"]["mol_m3"],
        extent,
        rtol=1e-12,
        atol=0,
    )


def test_forced_domain_rejection(select, formaldehyde):
    """An oversized trial after the jump must leave no accepted exchange."""
    forcing = _trajectory("pulse")
    forcing["targets"]["OH"]["values"] = [1e9, 1e11, 0, 0, 1e9]
    args = dict(
        lock_path=select(("waccm", "CH2O_OH")),
        inputs=formaldehyde,
        volume_m3=3,
        forcing=forcing,
        solver=_EXPOSURE,
    )
    owner, gas = simulation(**args)
    owner.step(17)
    resumed = CPUSimulation.resume(owner.checkpoint(), gas)
    resumed.step(120)
    end = gas.report(resumed.snapshot())
    assert end["statistics"]["domain_rejected"] > 0
    assert end["species"]["OH"]["target_change"]["mol"] == 0
    extent = (
        -1e9
        * math.expm1(-5.5e-12 * math.exp(125 / 298) * (17e9 + 36e11))
        / 6.02214076e17
    )
    np.testing.assert_allclose(
        end["species"]["OH"]["replacement"]["mol_m3"],
        extent,
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize(
    "choices, reason",
    [
        ([("waccm", "NO_O3"), ("camx", "3")], "overlap"),
        ([("mcm", "114"), ("mcm-full", "2741")], "RO2"),
        ([("pmcamx-soap", "SOAP1"), ("pmcamx-soap-alt", "SOAP2")], "SOAP"),
    ],
)
def test_mixed_networks(release, tmp_path, inputs, choices, reason):
    """Distinct IDs cannot combine competing pathways, pools or schemes."""
    catalog, snapshots = release
    ids = [f"{snapshots[key]}/{label}" for key, label in choices]
    report = catalog.requirements(ids, close_oxygen=True)
    assert report == catalog.requirements(ids[::-1], close_oxygen=True)
    assert any(
        c["kind"] == reason and c["channels"] == sorted(ids)
        for c in report["conflicts"] + report["source_conflicts"]
    )
    path = tmp_path / "mixed.lock"
    dest = tmp_path / "prior.json"
    catalog.export(ids, path, target="lock", close_oxygen=True)
    dest.write_bytes(b"original")
    before = path.read_bytes(), json.dumps(inputs)
    with pytest.raises(ValueError, match=reason) as export:
        catalog.export([], dest, lock_path=path)
    with pytest.raises(IncompatibleBoxInputError, match=reason) as bind:
        bind_closed_box(lock_path=path, inputs=inputs)
    for rid in ids:
        assert rid in str(export.value) and rid in str(bind.value)
    for fields in ({"photolysis": {}}, {"falloff": "e3sm_ho2no2"}):
        with pytest.raises(IncompatibleBoxInputError) as failed:
            bind_closed_box(lock_path=path, inputs=fields)
        assert str(failed.value) == str(bind.value)
    assert before == (path.read_bytes(), json.dumps(inputs))
    assert dest.read_bytes() == b"original"


def test_changed_kinetic_orders(select, release, inputs, tmp_path):
    """Preserving total order and units does not preserve species powers."""
    from particula.dynamics.chemistry.catalog.store import _fingerprint

    catalog, _ = release
    path = select(("camx", "3"), close=True)
    lock = json.loads(path.read_bytes())
    row = lock["reactions"][0]
    row["mechanism"]["reactions"][0]["orders"] = {"gas:NO": 2, "gas:O3": 0}
    del lock["sha256"]
    path.write_text(json.dumps(dict(lock, sha256=_fingerprint(lock))))
    dest = tmp_path / "native.json"
    with pytest.raises(ValueError, match="kinetic orders"):
        catalog.export([], dest, lock_path=path)
    with pytest.raises(IncompatibleBoxInputError, match="kinetic orders"):
        bind_closed_box(lock_path=path, inputs=inputs)
    assert not dest.exists()


@pytest.mark.parametrize(
    "label, close", [("1", False), ("1", True), ("12", False)]
)
def test_assessment_rejection(release, tmp_path, label, close):
    """Keep the pinned first diagnostic and retain the full export denial."""
    from scripts import catalog_box_checks

    catalog, snapshots = release
    rid = snapshots["camx"] + "/" + label
    (record,) = catalog.selection([rid])["reactions"]
    reader = ChemistryCatalog(read_only=True)
    result = catalog_box_checks.attempt(
        catalog, reader, tmp_path, "camx", record, close
    )
    assert result["error"] == f"{rid}: {record['native_issue']}"
    with pytest.raises(ValueError) as denied:
        reader.export(
            [], tmp_path / "out.json", lock_path=tmp_path / "single.lock.json"
        )
    assert str(denied.value).splitlines() == [
        result["error"],
        *result["additional_diagnostics"],
    ]


@pytest.mark.parametrize(
    "fault",
    ["id", "reason", "extra", "missing", "wrong input", "file", "success"],
)
def test_assessment_fault(release, tmp_path, monkeypatch, fault):
    """An expected rejection requires every diagnostic and no output."""
    from scripts import catalog_box_checks

    catalog, snapshots = release
    rid = snapshots["camx"] + "/12"
    (record,) = catalog.selection([rid])["reactions"]
    reader = ChemistryCatalog(read_only=True)
    export = reader.export

    def broken_export(ids, output, *, lock_path):
        with pytest.raises(ValueError) as failed:
            export(ids, output, lock_path=lock_path)
        message = str(failed.value)
        if fault == "success":
            return
        if fault == "file":
            output.write_text("partial")
        if fault == "id":
            message = message.replace(rid, "other", 1)
        if fault == "reason":
            message = message.replace(record["native_issue"], "other", 1)
        if fault == "extra":
            message += "\nextra reason"
        if fault == "missing":
            message = message.splitlines()[0]
        if fault == "wrong input":
            message = message.replace("effective rate law", "water")
        raise ValueError(message)

    monkeypatch.setattr(reader, "export", broken_export)
    with pytest.raises(ValueError):
        catalog_box_checks.attempt(
            catalog, reader, tmp_path, "camx", record, False
        )
