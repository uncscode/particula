"""Native clocks, column ownership and atomic chemistry budget publication."""

from math import exp

import numpy as np
import pytest
from particula import _cpu_batch
from particula.cpu_transfer import CPUTransfer
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
)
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


@pytest.mark.parametrize("first", [True, False])
def test_target_window_precedes_cpu_writers(monkeypatch, first):
    """Check the actual cycle stop before calling either gas process."""
    state, gas, neighbor = _case(time=0.3)
    sequence = gas | neighbor if first else neighbor | gas
    owner = CPUSimulation(state, sequence, time=0.3, time_step=10)
    saved = owner.checkpoint()

    def unexpected(*args, _end_time=None, **kwargs):
        pytest.fail("process executed outside the target window")

    with monkeypatch.context() as patch:
        patch.setattr(GasChemistry, "execute", unexpected)
        with pytest.raises(IncompatibleBoxInputError, match="target interval"):
            owner.step(10)
    assert (owner.time, owner.completed_steps) == (0.3, 0)
    assert owner.checkpoint().rng == saved.rng
    _equal(owner.snapshot(), state)
    assert owner.step(1.5) == 1.5
    short = CPUSimulation(state, sequence, time=0.3, time_step=1.2)
    assert short.step(10) == 1.5
    _equal(short.snapshot(), owner.snapshot())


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
    # Even before initialization the adapter must reject these options.
    state = type(state)(
        particles=state.particles, gas=state.gas, environment=state.environment
    )
    registry = ProcessRegistry()
    registry.register(GasChemistry, GasChemistryAdapter())
    for process in (gas, CPUTransfer(gas)):
        with pytest.raises(NotImplementedError, match="native CPU"):
            process.prepare(
                state, time_step=1, device="cpu", process_registry=registry
            )


def _tracers(densities, mass=0.02):
    """Four equal-mass gases with independent first-order conversions."""
    state, _ = state_and_process("arrhenius", "rk23")
    state.gas.molar_mass[:] = mass
    state.gas.concentration[:] = densities

    def decay(source, product, k, *, budget=False):
        left, right = "gas:" + source, "gas:" + product
        mechanism = ReactionMechanism(
            dict(
                version=1,
                basis="mol/m^3-air",
                species={
                    name: dict(elements={"X": 1}) for name in (left, right)
                },
                reactions=[
                    dict(
                        id="decay",
                        reactants={left: 1},
                        products={right: 1},
                        rate=dict(type="constant", k=k, units="1/s"),
                    )
                ],
            )
        )
        return GasChemistry(
            mechanism.bind(state.gas),
            ChemistrySolver(rtol=1e-10, atol=1e-32),
            track_budget=budget,
            name=source,
        )

    return state, decay


@pytest.mark.parametrize("first", [True, False])
def test_shared_representable_interval(first):
    """Resolve every leaf against the same endpoints at large elapsed time."""
    state, decay = _tracers([0.02, 0, 0.02, 0])
    gas = decay("A", "B", 1e6, budget=True)
    neighbor = decay("C", "inert", 1e6)
    sequence = gas | neighbor if first else neighbor | gas
    start, step = 1e9, 1.5e-7
    end = start + step
    assert end - start != step
    # Without a budget the original duration contract still applies.
    ordinary = CPUSimulation(state, neighbor, time=start, time_step=step)
    ordinary.step(start + 1)
    np.testing.assert_allclose(
        ordinary.snapshot().gas.concentration[:, 2] / 0.02,
        exp(-1e6 * step),
        rtol=2e-8,
        atol=0,
    )
    gas.initialize_budget(state, time=start)
    owner = CPUSimulation(state, sequence, time=start, time_step=step)
    assert owner.step(start + 1) == end
    resumed = CPUSimulation.resume(owner.checkpoint(), sequence)
    cut = np.nextafter(end, np.inf)
    assert resumed.step(cut) == cut
    for sim in (owner, resumed):
        np.testing.assert_allclose(
            sim.snapshot().gas.concentration[:, ::2] / 0.02,
            exp(-1e6 * (sim.time - start)),
            rtol=2e-8,
            atol=0,
        )
    gas_only = _cpu_batch.detached(state)
    gas.execute(gas_only, 3 * step, time=start, sub_steps=3)
    sequence.execute(state, 3 * step, time=start, sub_steps=3)
    stop = start + 3 * step
    assert gas.report(state)["time_s"] == stop
    np.testing.assert_allclose(
        state.gas.concentration[:, ::2] / 0.02,
        exp(-1e6 * (stop - start)),
        rtol=2e-8,
        atol=0,
    )
    np.testing.assert_array_equal(
        gas_only.gas.concentration[:, :2], state.gas.concentration[:, :2]
    )


def test_unrepresentable_substeps_precede_writes():
    """Even a collapsed second substep fails before a first neighbor writes."""
    state, decay = _tracers([0.02, 0, 0.02, 0])
    gas = decay("A", "B", 1e6, budget=True)
    neighbor = decay("C", "inert", 1e6)
    start = 1e9
    gas.initialize_budget(state, time=start)
    before = _cpu_batch.detached(state)
    for process in (neighbor | gas, gas):
        for step, count in [(1e-8, 1), (1.4e-7, 2)]:
            with pytest.raises(ValueError, match="cannot advance"):
                process.execute(state, step, time=start, sub_steps=count)
            _equal(state, before)
    owner = CPUSimulation(state, neighbor | gas, time=start, time_step=1e-8)
    with pytest.raises(RuntimeError, match="cannot advance"):
        owner.step(start + 1)
    assert owner.time == start
    _equal(owner.snapshot(), before)


def test_registered_budget_needs_its_owner():
    """A direct density edit is valid, an independent scheduler is not."""
    from particula.execution.splitting import SplitSimulation, dilution_flow
    from particula.runnable import RunnableSequence

    state, gas, neighbor = _case()
    before = _cpu_batch.detached(state)
    sequence = RunnableSequence()
    sequence.add_process(neighbor)
    with pytest.raises(ValueError, match="gas budget"):
        CPUSimulation(state, neighbor, time_step=0.25)
    with pytest.raises(ValueError, match="gas budget"):
        sequence.execute(state, 0.25)
    with pytest.raises(ValueError, match="gas budget"):
        SplitSimulation(state, dilution_flow("loss", 0.1), time_step=0.25)
    wrong = GasChemistry(gas.bound, track_budget=True)
    with pytest.raises(ValueError, match="incompatible gas budget"):
        (neighbor | wrong).execute(state, 0.25)
    _, altered, _ = _case()
    altered.solver = ChemistrySolver(max_step=0.1)
    with pytest.raises(ValueError, match="configuration changed"):
        (neighbor | altered).execute(state, 0.25)
    with pytest.raises(ValueError, match="configuration changed"):
        CPUSimulation(state, altered, time_step=0.25)
    _equal(state, before)
    neighbor.execute(state, 0.25)
    assert gas.report(state)["species"]["B"]["other_processes"]["mol"] < 0


def test_unsupported_budget_schedulers():
    """Reject a budget even when the selected solver never calls chemistry."""
    from particula.execution.condensation_ode import CondensationODE
    from particula.execution.tests.condensation_ode_test import case

    state, _, neighbor = _case()
    _, strategy = case()
    with pytest.raises(ValueError, match="gas budget"):
        CondensationODE(state, strategy)
    pytest.importorskip("warp")
    from particula.execution.gpu_condensation_ode import GPUCondensationODE

    with pytest.raises(ValueError, match="gas budget"):
        GPUCondensationODE(state, strategy, device="cpu")
    with pytest.raises(NotImplementedError, match="native CPU"):
        neighbor.prepare(state, time_step=0.25, device="cpu")


def test_later_writer_overflows_second_box():
    """Keep every accepted cycle reportable, including its last gas write."""
    state, decay = _tracers([0, 0, 0, 1])
    state.particles.volume[1] = 1e308
    gas = decay("B", "C", 0.1, budget=True)
    neighbor = decay("inert", "B", 0.1)
    gas.initialize_budget(state)
    _assert_overflow_rollback(state, gas, gas | neighbor)


def test_later_writers_overflow_second_box_total():
    """Each incoming amount fits in the box but their sum overflows."""
    state, decay = _tracers([0, 0, 2, 2], mass=1)
    state.particles.volume[1] = 1e308
    gas = decay("A", "B", 0.1, budget=True)
    gas.initialize_budget(state)
    sequence = gas | decay("C", "A", 0.7) | decay("inert", "B", 0.7)
    _assert_overflow_rollback(state, gas, sequence)


def _assert_overflow_rollback(state, gas, sequence):
    owner = CPUSimulation(state, sequence, time_step=1)
    checkpoint = owner.checkpoint()
    with pytest.raises(IncompatibleBoxInputError, match="numeric range"):
        owner.step(1)
    assert (owner.time, owner.completed_steps) == (0, 0)
    assert owner.checkpoint().rng == checkpoint.rng
    _equal(owner.snapshot(), state)
    retry = CPUSimulation.resume(checkpoint, sequence)
    for sim in (owner, retry):
        assert sim.step(0.1) == 0.1
        assert gas.report(sim.snapshot(), box=1)["time_s"] == 0.1
    _equal(owner.snapshot(), retry.snapshot())


def test_trace_exchange_survives_cancellation_and_restart(tmp_path):
    """Keep both the small addition and the small part of a large difference."""
    state, decay = _tracers([1, 0, 0, 0], mass=1)
    gas = decay("A", "B", 1, budget=True)
    gas.initialize_budget(state)
    state.gas.concentration[:, 0] = 0
    gas.execute(state, 1)
    state.gas.concentration[:, 0] = 1e-20
    owner = CPUSimulation(state, gas, time=1, time_step=1)
    owner.step(2)
    path = tmp_path / "trace.npz"
    save_cpu_checkpoint(owner.checkpoint(), path)
    resumed = CPUSimulation.resume(load_cpu_checkpoint(path), gas)
    for sim in (owner, resumed):
        candidate = sim.snapshot()
        candidate.gas.concentration[:, 0] = 1
        for i, volume in enumerate((1, 2)):
            report = gas.report(candidate, box=i)
            row = report["species"]["A"]
            loss = volume * 1e-20 * (1 - exp(-1))
            assert row["chemistry"]["kg"] == pytest.approx(
                -loss, rel=2e-8, abs=0
            )
            assert row["other_processes"]["kg"] == pytest.approx(
                loss, rel=2e-8, abs=0
            )
            assert abs(report["mass_kg"]["per_box"]["residual"]) < 1e-12 * loss


@pytest.mark.parametrize(
    "box",
    [-1, 2, True, np.bool_(False), slice(0, 1), 0.0, np.timedelta64(1, "s")],
)
def test_report_rejects_invalid_index(box):
    """An invalid index must never select a different box."""
    state, gas, _ = _case()
    with pytest.raises((ValueError, TypeError), match="box"):
        gas.report(state, box=box)


def test_read_only_report_validation():
    """Observe native field contracts without mutating borrowed arrays."""
    state, gas, _ = _case()
    with pytest.raises(TypeError, match="Aerosol"):
        gas.execute(None, 0.5)
    with pytest.raises(TypeError, match="Aerosol"):
        gas.report(None)
    extent = state.fields["gas_chemistry.extent_0"]
    extent[0] = -5
    with pytest.raises(ValueError, match="extent_0"):
        gas.report(state)
    extent[0] = 0
    state.gas.concentration[0, 1] = 1e308
    with pytest.raises(IncompatibleBoxInputError, match="numeric range"):
        gas.report(state)
    state.gas.concentration[0, 1] = 0.05
    before = _cpu_batch.detached(state)
    for array in _cpu_batch.arrays(state).values():
        array.flags.writeable = False
    assert gas.report(state, box=np.int64(1))["volume_m3"] == 3
    assert gas.report(state)["species"]["B"]["other_processes"]["kg_m3"] > 0
    _equal(state, before)


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_report_validates_unbound_gas(value):
    """The full density row must be physical even outside the mechanism."""
    state, gas, _ = _case()
    reference = gas.report(state, box=1)
    state.gas.concentration[1, 3] = value
    with pytest.raises(ValueError, match="finite nonnegative"):
        gas.report(state, box=1)
    state.gas.concentration[1, 3] = 7
    report = gas.report(state, box=1)
    assert report["final_kg_m3"][3] == 7
    assert report["mass_kg"] == reference["mass_kg"]
    assert report["atoms_mol"] == reference["atoms_mol"]


def test_final_cpu_boundary_validates_unbound_gas(monkeypatch):
    """A later writer cannot commit an invalid lane outside the budget."""
    state, gas, neighbor = _case()
    owner = CPUSimulation(state, gas | neighbor, time_step=0.25)
    execute = GasChemistry.execute

    def corrupt(self, aerosol, *args, _end_time=None, **kwargs):
        execute(self, aerosol, *args, _end_time=_end_time, **kwargs)
        if self.name == neighbor.name:
            aerosol.gas.concentration[1, 3] = -1
        return aerosol

    with monkeypatch.context() as patch:
        patch.setattr(GasChemistry, "execute", corrupt)
        with pytest.raises(ValueError, match="finite nonnegative"):
            owner.step(0.25)
    assert (owner.time, owner.completed_steps) == (0, 0)
    _equal(owner.snapshot(), state)
    assert owner.step(0.25) == 0.25


def test_trace_production_across_absolute_replacements():
    """Discard stale density roundoff but keep the extent and residual."""
    state, decay = _tracers([1e-20, 1, 0, 0], mass=1)
    gas = decay("A", "B", 1, budget=True)
    gas.initialize_budget(state)
    for start in range(4):
        background = np.nextafter(1.0, 2.0) if start % 2 == 0 else 1.0
        state.gas.concentration[:, 1] = background
        gas.execute(state, 1, time=start)
        assert state.gas.concentration[0, 1] == background
    report = gas.report(state)
    produced = 1e-20 * (1 - exp(-4))
    row = report["species"]["B"]
    assert row["other_processes"]["kg_m3"] == 0
    assert row["chemistry"]["kg_m3"] == pytest.approx(produced, rel=2e-8, abs=0)
    assert report["channels"]["decay"]["extent_mol_m3"] == pytest.approx(
        produced, rel=2e-8, abs=0
    )
    assert report["mass_kg"]["per_m3"]["residual"] == pytest.approx(
        -produced, rel=2e-8, abs=0
    )
