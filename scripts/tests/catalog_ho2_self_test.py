"""Check EAM 41 and 42 against the isolated HO2 decay solution."""

from dataclasses import replace
from math import exp

import numpy as np
import pytest
from particula.dynamics.chemistry.catalog.closed_box import bind_closed_box
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation


@pytest.fixture(scope="module")
def release(offline_catalog):
    """Use the bundled catalog without network access."""
    return offline_catalog()


def _case(release, path, labels, temp=298, pressure=101325, water=3.8e17):
    catalog, sources = release
    ids = [sources["e3sm"]["id"] + "/" + label for label in labels]
    catalog.export(ids, path, target="lock")
    return dict(
        lock_path=path,
        inputs=dict(
            format="particula.closed-gas-inputs/1",
            provenance="synthetic HO2 pulse",
            temperature_K=temp,
            pressure_Pa=pressure,
            duration_s=100,
            units="molecule/cm^3",
            ho2_self=dict(oxygen="evolving", water_molecules_cm3=water),
            columns=[
                dict(
                    name=name,
                    initial=dose,
                    molar_mass_kg_per_mol=mass,
                    saturation_ratio=0,
                )
                for name, dose, mass in [
                    ("O2", 0, 0.031998),
                    ("HO2", 1e9, 0.033006),
                    ("H2O2", 0, 0.034014),
                ]
            ],
        ),
    )


@pytest.mark.parametrize("labels", [("uci4",), ("uci5",), ("uci5", "uci4")])
@pytest.mark.parametrize(
    "t,p,w", [(220, 100, 0), (298, 101325, 3.8e17), (320, 1e7, 1e16)]
)
def test_decay(release, tmp_path, labels, t, p, w):
    """Measure both stoichiometric yields and pressure scaling per term."""
    case = _case(release, tmp_path / "lock", labels, t, p, w)
    report = release[0].requirements(lock_path=case["lock_path"])
    assert {
        item["species"]
        for item in report["ho2_self_inputs"]
        if item["quantity"] == "initial concentration"
    } == {"HO2", "H2O2", "O2"}
    box = bind_closed_box(**case)
    assert (
        bind_closed_box(lock_path=case["lock_path"], inputs=box.to_dict()).bound
        == box.bound
    )
    assert [r.split("/")[-1] for r in box.bound.catalog_channels] == sorted(
        labels
    )
    # Generated EAM tendencies in volume mixing ratios, pressure in dyn/cm².
    m = 10 * p / (1.38065e-16 * t)
    enhancement = 1 + w * 1.4e-21 * exp(2200 / t)
    terms = {
        "uci4": 2.1e-33 * m * m * exp(920 / t),
        "uci5": 3e-13 * m * exp(460 / t),
    }
    k = np.array([terms[label] for label in sorted(labels)]) * enhancement
    kin = box.bound.kinetics(t, pressure=p)
    np.testing.assert_allclose(
        kin.coefficients, k / m * 6.02214076e17, rtol=2e-14
    )
    process = GasChemistry(box.bound, ChemistrySolver(rtol=1e-10, atol=1e-25))
    state = box.aerosol(0.25)
    process.initialize_budget(state)
    sim = CPUSimulation(state, process, time_step=100)
    sim.step(100)
    snapshot = sim.snapshot()
    gas = snapshot.gas
    actual = gas.concentration[0] / gas.molar_mass * 6.02214076e17
    dose = 2 * k.sum() * (1e9 / m) * 100
    extent = 5e8 * dose / (1 + dose)
    ledger = process.report(snapshot)["channels"]
    for rid, rate in zip(box.bound.catalog_channels, k, strict=True):
        assert ledger[rid]["orders"] == {"gas:HO2": 2}
        assert ledger[rid]["extent_mol_m3"] * 6.02214076e17 == pytest.approx(
            extent * rate / k.sum(), rel=2e-8, abs=1e-5
        )
    np.testing.assert_allclose(
        actual, [extent, 1e9 / (1 + dose), extent], rtol=2e-8, atol=1e-5
    )
    np.testing.assert_allclose(actual[1] + 2 * actual[[0, 2]], 1e9, rtol=2e-13)


@pytest.mark.parametrize(
    "water", [None, True, -1, 1e21, float("nan"), float("inf"), "0"]
)
def test_reject_water(release, tmp_path, water):
    """Never treat absent, malformed or impossible water as dry air."""
    case = _case(release, tmp_path / "lock", ["uci5"], water=water)
    if water is None:
        del case["inputs"]["ho2_self"]["water_molecules_cm3"]
    with pytest.raises(ValueError, match="water_molecules_cm3"):
        bind_closed_box(**case)


def test_guards(release, tmp_path):
    """A catalog lock and explicit oxygen policy are mandatory."""
    case = _case(release, tmp_path / "lock", ["uci4", "uci5"])
    box = bind_closed_box(**case)
    with pytest.raises(ValueError, match="bind_closed_box"):
        box.bound.mechanism.bind(box.gas)
    with pytest.raises(ValueError, match="locked box"):
        GasChemistry(replace(box.bound, orders=box.bound.orders[:1]))
    with pytest.raises(ValueError, match="water_molecules_cm3"):
        box.bound.kinetics(298, pressure=100)
    replay = box.to_dict()
    replay["inputs"]["ho2_self"]["water_molecules_cm3"] = 0
    with pytest.raises(ValueError, match="replay"):
        bind_closed_box(lock_path=case["lock_path"], inputs=replay)
    del case["inputs"]["ho2_self"]["oxygen"]
    with pytest.raises(ValueError, match="oxygen"):
        bind_closed_box(**case)


def test_bath_changes(release, tmp_path):
    """Only the third-body contribution scales with pressure at fixed T."""
    case = _case(release, tmp_path / "lock", ["uci4", "uci5"])
    box = bind_closed_box(**case)
    full = box.bound.kinetics(298, pressure=101325).coefficients
    half = box.bound.kinetics(298, pressure=50662.5).coefficients
    np.testing.assert_allclose(half / full, [0.5, 1.0], rtol=1e-14)
    with pytest.raises(ValueError, match="freely evolving"):
        GasChemistry(box.bound, prescribed=["O2"])
    state = box.aerosol(1)
    gas = GasChemistry(box.bound)
    gas.initialize_budget(state)
    state.environment.pressure[0] = 100
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="water_molecules_cm3"):
        gas.execute(state, 1)
    np.testing.assert_array_equal(state.gas.concentration, before)


def test_scope(release, tmp_path):
    """Keep the generic export and unreviewed combinations closed."""
    catalog, sources = release
    base = sources["e3sm"]["id"]
    case = _case(release, tmp_path / "lock", ["uci4", "uci5"])
    for suffix in ("uci4", "uci5"):
        with pytest.raises(ValueError):
            catalog.export([base + "/" + suffix], tmp_path / suffix)
    bad = _case(release, tmp_path / "extra", ["uci4", "uci5", "HO2NO2f"])
    with pytest.raises(ValueError):
        bind_closed_box(**bad)
    case["inputs"]["ho2_self"]["oxygen"] = "prescribed"
    with pytest.raises(ValueError, match="evolving"):
        bind_closed_box(**case)


def test_bath_inventory(release, tmp_path):
    """Water and oxygen cannot each occupy most of the air bath."""
    case = _case(release, tmp_path / "lock", ["uci4"], water=1e19)
    case["inputs"]["columns"][0]["initial"] = 1e19
    box = bind_closed_box(**case)
    state = box.aerosol(1)
    process = GasChemistry(box.bound)
    process.initialize_budget(state)
    state.environment.pressure[0] = 60000
    with pytest.raises(ValueError, match="exceed air"):
        process.execute(state, 1)
    case["inputs"]["columns"][0]["initial"] = 2e19
    with pytest.raises(ValueError, match="exceed air"):
        bind_closed_box(**case)


def test_pair_restart(release, tmp_path):
    """Rebind the saved scenario and preserve both cumulative extents."""
    from particula.execution.cpu_restart import (
        load_cpu_checkpoint,
        save_cpu_checkpoint,
    )

    case = _case(release, tmp_path / "lock", ["uci4", "uci5"])
    box = bind_closed_box(**case)
    box.save(tmp_path / "box.json")
    process = GasChemistry(box.bound)
    state = box.aerosol(0.75)
    process.initialize_budget(state)
    run = CPUSimulation(state, process, time_step=50)
    run.step(50)
    path = tmp_path / "pulse.npz"
    save_cpu_checkpoint(run.checkpoint(), path)
    replay = bind_closed_box(
        lock_path=case["lock_path"], inputs=tmp_path / "box.json"
    )
    fresh = GasChemistry(replay.bound)
    resumed = CPUSimulation.resume(load_cpu_checkpoint(path), fresh)
    run.step(100)
    resumed.step(100)
    assert fresh.report(resumed.snapshot()) == process.report(run.snapshot())


def test_oxygen_background(release, tmp_path):
    """Resolve the small oxygen gain against a large starting inventory."""
    case = _case(release, tmp_path / "lock", ["uci4", "uci5"])
    case["inputs"]["columns"][0]["initial"] = 5.1e18
    box = bind_closed_box(**case)
    process = GasChemistry(box.bound, ChemistrySolver(rtol=1e-10, atol=1e-25))
    state = box.aerosol(1)
    process.initialize_budget(state)
    process.execute(state, 100)
    species = process.report(state)["species"]
    ho2 = species["HO2"]
    loss = ho2["initial"]["mol_m3"] - ho2["final"]["mol_m3"]
    oxygen = species["O2"]
    gain = oxygen["chemistry"]["mol_m3"]
    assert loss > 0
    assert gain == pytest.approx(loss / 2, rel=1e-12, abs=0)
    initial = oxygen["initial"]["mol_m3"]
    assert oxygen["final"]["mol_m3"] - initial == pytest.approx(
        gain, rel=0, abs=4 * np.spacing(initial)
    )


def test_self_reaction_citations(release, tmp_path):
    """The self-reaction lock cannot claim the forward falloff source."""
    from particula import citations

    box = bind_closed_box(**_case(release, tmp_path / "self", ["uci4", "uci5"]))
    state = box.aerosol(0.25)
    process = GasChemistry(box.bound)
    process.initialize_budget(state)
    with citations.collect() as calls:
        process.execute(state, 1)
    report = calls.cite()
    (snapshot,) = report.snapshots()
    assert snapshot.data()["observed"] == ["gas.chemistry.eam.self"]
    assert set(report.data()["works"]) == {"Particula"}
    assert any(
        item["scope"] == "gas.chemistry.eam.self"
        for issues in report.data()["unresolved"].values()
        for item in issues
    )
