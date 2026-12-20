"""Native clocks, column ownership and atomic chemistry budget publication."""

from math import exp

import numpy as np
import pytest
from particula import _cpu_batch
from particula.cpu_transfer import CPUTransfer
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.dynamics.chemistry.tests.mechanism_test import conversion
from particula.dynamics.chemistry.tests.process_test import state_and_process
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.particles import StatisticalParticleData


def _case(*, time=0.0):
    """Map gas:A to oxidant and let a second process convert B to D."""
    state, _ = state_and_process("arrhenius", "rk23")
    state.particles.volume[:] = [0.25, 3]
    state.gas.name[0] = "oxidant"
    state.gas.name[3] = "D"
    state.gas.molar_mass[3] = 0.02
    state.gas.concentration[:, 0] = 0.01 if time < 0.9 else 0.02
    record = conversion()
    record["species"] = {
        "gas:A": {"elements": {"X": 1}},
        "gas:B": {"elements": {"Y": 1}},
        "gas:C": {"elements": {"X": 1, "Y": 1}},
    }
    bound = ReactionMechanism(record).bind(state.gas, {"gas:A": "oxidant"})
    solver = ChemistrySolver(rtol=1e-10, atol=1e-14)
    forcing = dict(
        format="particula.gas-targets/1",
        origin_utc="2025-01-01T00:00:00Z",
        times_s=[0, 0.9, 1.5],
        units="mol/m^3",
        targets={
            "oxidant": dict(
                source="model",
                provenance="Synthetic pulse",
                interpolation="previous",
                max_gap_s=1,
                values=[1, 2, 0],
                qc=[0, 0, 0],
            )
        },
    )
    process = GasChemistry(bound, solver, forcing=forcing)
    process.initialize_budget(state, time=time)
    neighbor = ReactionMechanism(
        {
            "version": 1,
            "basis": "mol/m^3-air",
            "species": {"gas:B": {}, "gas:D": {}},
            "reactions": [
                dict(
                    id="decay",
                    reactants={"gas:B": 1},
                    products={"gas:D": 1},
                    rate=dict(type="constant", k=0.1, units="1/s"),
                )
            ],
        }
    )
    return (
        state,
        process,
        GasChemistry(neighbor.bind(state.gas), solver, name="decay"),
    )


def _equal(a, b):
    left, right = _cpu_batch.arrays(a), _cpu_batch.arrays(b)
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


def test_direct_independent_states_and_exact_clock():
    """Split a call at fractional times without drifting off the final knot."""
    state, process, _ = _case()
    fresh = _cpu_batch.detached(state)
    original = state.gas.concentration
    assert process.execute(state, 0.9, sub_steps=3) is state
    assert original is state.gas.concentration
    assert process.report(state)["time_s"] == 0.9
    assert original[0, 0] == 0.02
    with pytest.raises(ValueError, match="clock"):
        process.execute(state, 0.1)
    process.execute(state, 0.6, time=0.9, sub_steps=7)
    assert process.report(fresh)["time_s"] == 0
    process.execute(fresh, 1.5)
    for i, volume in enumerate((0.25, 3)):
        report = process.report(state, box=i)
        assert report["box"] is None
        assert report["exposure_mol_s_m3"]["oxidant"] == pytest.approx(2.1)
        assert report["species"]["oxidant"]["mechanism_species"] == "gas:A"
        assert report["species"]["oxidant"]["final"]["kg"] == 0
        left = (i + 1) * exp(-2 * 2.1)
        assert report["species"]["B"]["final"]["mol"] == pytest.approx(
            left * volume, rel=2e-8, abs=0
        )
        assert report["channels"]["combine"]["extent_mol"] == pytest.approx(
            (i + 1 - left) * volume, rel=2e-8, abs=0
        )
        assert original[i, 3] == fresh.gas.concentration[i, 3]
        np.testing.assert_allclose(
            original[i], fresh.gas.concentration[i], rtol=2e-8, atol=0
        )
    report["forcing"]["targets"]["oxidant"]["values"].clear()
    assert process.report(state)["forcing"]["targets"]["oxidant"]["values"] == [
        1,
        2,
        0,
    ]


@pytest.mark.parametrize("first", [True, False])
def test_ordered_native_writers_and_disk_resume(first, tmp_path):
    """Count a neighboring B loss separately, even at the last boundary."""
    state, gas, neighbor = _case(time=0.3)
    sequence = gas | neighbor if first else neighbor | gas
    original = _cpu_batch.detached(state)
    owner = CPUSimulation(state, sequence, time=0.3, time_step=1.2)
    assert 0.3 + (0.9 - 0.3) > 0.9
    assert owner.step(0.9) == 0.9
    at_jump = gas.report(owner.snapshot())
    assert at_jump["origin_s"] == 0.3
    assert at_jump["time_s"] == 0.9
    assert at_jump["species"]["oxidant"]["final"]["mol_m3"] == 2
    path = tmp_path / "step.pcr"
    save_cpu_checkpoint(owner.checkpoint(), path)
    restored = CPUSimulation.resume(load_cpu_checkpoint(path), sequence)
    for simulation in (owner, restored):
        assert simulation.step(1.5) == 1.5
    _equal(owner.snapshot(), restored.snapshot())
    _equal(state, original)
    sequence.execute(state, 1.2, sub_steps=2, time=0.3)
    for candidate in (state, owner.snapshot()):
        for i in range(2):
            report = gas.report(candidate, box=i)
            area = 1 * 0.6 + 2 * 0.6
            assert report["exposure_mol_s_m3"]["oxidant"] == pytest.approx(area)
            assert report["species"]["oxidant"]["target_change"]["mol_m3"] == -1
            reactant = report["species"]["B"]
            assert reactant["replacement"]["mol"] == 0
            left = (i + 1) * exp(-2 * area - 0.1 * 1.2)
            assert reactant["final"]["mol_m3"] == pytest.approx(
                left, rel=2e-8, abs=0
            )
            d = (
                candidate.gas.concentration[i, 3]
                - original.gas.concentration[i, 3]
            )
            assert d > 0
            assert reactant["other_processes"]["kg_m3"] == pytest.approx(
                -d, rel=1e-12, abs=0
            )
            for budget in (report["mass_kg"], *report["atoms_mol"].values()):
                for totals in budget.values():
                    assert abs(totals["residual"]) < 1e-12 * totals["initial"]


def test_failure_after_chemistry_and_retry(monkeypatch):
    """A later native failure must leave no gas, clock or ledger changes."""
    state, gas, neighbor = _case()
    sequence = gas | neighbor
    owner = CPUSimulation(state, sequence, time_step=0.5)
    owner.step(1.5)
    saved = owner.checkpoint()
    before = owner.snapshot()
    original = GasChemistry.advance

    def fail(self, aerosol, **kwargs):
        original(self, aerosol, **kwargs)
        if self.name == "decay":
            assert gas.report(aerosol)["time_s"] == 1
            raise RuntimeError("later process")

    with monkeypatch.context() as patch:
        patch.setattr(GasChemistry, "advance", fail)
        with pytest.raises(RuntimeError, match="later process"):
            owner.step(1.5)
    _equal(owner.snapshot(), before)
    assert (owner.completed_steps, owner.time, owner.checkpoint().rng) == (
        1,
        0.5,
        saved.rng,
    )
    control = CPUSimulation.resume(saved, sequence)
    control.step(1.5)
    owner.step(1.5)
    _equal(owner.snapshot(), control.snapshot())


def test_direct_batch_failure(monkeypatch):
    """Failure in the second box rolls back both boxes of this substep."""
    state, gas, _ = _case()
    before = _cpu_batch.detached(state)
    gas.execute(before, 0.25)
    original = GasChemistry.advance

    def fail(self, aerosol, **kwargs):
        original(self, aerosol, **kwargs)
        if kwargs["context"].box_id == "1" and kwargs["time"] == 0.25:
            raise RuntimeError("second box")

    monkeypatch.setattr(GasChemistry, "advance", fail)
    with pytest.raises(RuntimeError, match="second box"):
        gas.execute(state, 0.5, sub_steps=2)
    _equal(state, before)


def test_exclusive_ownership():
    """Reject competing owners, even when the last target happens to be zero."""
    state, gas, _ = _case()
    before = _cpu_batch.detached(state)
    dilution = Dilution(DilutionStrategy(0.2))
    conflicting = GasChemistry(gas.bound, name="competing")
    for sequence in (gas | dilution, dilution | gas, gas | conflicting):
        with pytest.raises(ValueError, match="prescribed"):
            CPUSimulation(state, sequence, time_step=1)
        with pytest.raises(ValueError, match="prescribed"):
            sequence.execute(state, 1)
    with pytest.raises(ValueError, match="only one"):
        gas.initialize_budget(state)
    with pytest.raises(ValueError, match="only one"):
        CPUSimulation(state, gas | gas, time_step=1)
    _equal(before, state)
    state.gas.concentration[0, 0] = 0
    with pytest.raises(ValueError, match="prescribed"):
        gas.execute(state, 1)
    before.particles.volume[1] = 4
    with pytest.raises(ValueError, match="volume"):
        gas.execute(before, 1)


def test_unsupported_execution():
    """Gas-only vector integration and statistical packets cannot drop targets."""
    _, gas, _ = _case()
    with pytest.raises(NotImplementedError, match="native CPU"):
        gas.integrate(np.ones(3), 298, 1)
    raw, _ = state_and_process("arrhenius", "rk23")
    raw.particles = StatisticalParticleData.from_resolved(
        raw.particles,
        species=("core",),
        capacity=2,
        buffer_capacity=0,
        attempts=0,
    )
    with pytest.raises(NotImplementedError, match="native CPU"):
        gas.execute(raw, 1)
    with pytest.raises(NotImplementedError, match="native CPU"):
        CPUSimulation(raw, gas, time_step=1)


def test_prepared_rejection():
    """Block registered device and explicit CPU transfer before upload."""
    pytest.importorskip("warp")
    from particula import ProcessRegistry
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter

    state, gas, _ = _case()
    registry = ProcessRegistry()
    registry.register(GasChemistry, GasChemistryAdapter())
    for process in (gas, CPUTransfer(gas)):
        with pytest.raises(NotImplementedError, match="native CPU"):
            process.prepare(
                state, time_step=1, device="cpu", process_registry=registry
            )
