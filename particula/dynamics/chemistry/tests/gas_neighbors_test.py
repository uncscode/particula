"""Prescribed-column admission against native gas and particle writers."""

from dataclasses import replace

import numpy as np
import pytest
from particula import Aerosol, _cpu_batch
from particula.box_process import BoxProcess, FunctionProcess
from particula.cpu_transfer import CPUTransfer
from particula.dynamics import MassCondensation, Nucleation
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import GasChemistry
from particula.dynamics.chemistry.resolved import ResolvedChemistry
from particula.dynamics.chemistry.tests.gas_budget_test import _case, _equal
from particula.dynamics.chemistry.tests.process_test import state_and_process
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.dynamics.nucleation import InjectionComposition
from particula.dynamics.nucleation.species_mapping import NucleationSpeciesMap
from particula.dynamics.tests.nucleation_runnable_test import (
    _aerosol,
    _runnable,
)
from particula.dynamics.tests.optical_heating_test import DT, illuminated_state
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.tests.condensation_ode_test import case


def _maintain(state, index):
    """Maintain a selected donor with an equal-mass product."""
    source = state.gas.name[index]
    product = state.gas.name[0 if index else 1]
    left, right = "gas:" + source, "gas:" + product
    mechanism = ReactionMechanism(
        dict(
            version=1,
            basis="mol/m^3-air",
            species={name: dict(elements={"X": 1}) for name in (left, right)},
            reactions=[
                dict(
                    id="convert",
                    reactants={left: 1},
                    products={right: 1},
                    rate=dict(type="constant", k=0.1, units="1/s"),
                )
            ],
        )
    )
    gas = GasChemistry(mechanism.bind(state.gas), prescribed=[source])
    gas.initialize_budget(state)
    return gas


def _rejected(state, gas, neighbor, match="prescribed"):
    before = _cpu_batch.detached(state)
    for sequence in (neighbor | gas, gas | neighbor):
        with pytest.raises(ValueError, match=match):
            sequence.execute(state, 1)
        _equal(state, before)
        with pytest.raises(ValueError, match=match):
            CPUSimulation(state, sequence, time_step=1)
        _equal(state, before)


def test_nucleation_before_either_writer():
    """A competing source must leave both the precursor and slots intact."""
    state, *_ = _aerosol()
    state.gas.molar_mass[:] = 0.1
    _rejected(state, _maintain(state, 0), _runnable())


def test_optical_heating_conflicts_with_prescribed_water():
    """Preflight the named water column before heating any particles."""
    state, light = illuminated_state(gas_offset=-1e-4)
    state.gas.molar_mass[0] = state.gas.molar_mass[1]
    _rejected(state, _maintain(state, 1), light, "OpticalHeating.*prescribed")


@pytest.mark.parametrize("first", [True, False])
def test_optical_heating_with_evolving_water(first):
    """Evaporation is a separate contribution to the evolving water gas."""
    state, light = illuminated_state(gas_offset=-1e-4)
    state.gas.molar_mass[0] = state.gas.molar_mass[1]
    gas = _maintain(state, 0)
    sequence = gas | light if first else light | gas
    owner = CPUSimulation(state, sequence, time_step=DT)
    owner.step(DT)
    sequence.execute(state, DT)
    _equal(owner.snapshot(), state)
    row = gas.report(state)["species"]["water"]
    assert row["other_processes"]["kg_m3"] > 0
    assert row["chemistry"]["kg_m3"] > 0
    assert row["replacement"]["kg_m3"] == 0


def test_optical_heating_validates_after_solute_formation():
    """A synthetic bulk conversion supplies solute before heating."""
    state, light = illuminated_state(gas_offset=-1e-4)
    state.gas.molar_mass[0] = state.gas.molar_mass[1]
    state.particles.masses[..., 1] = 0
    gas = _maintain(state, 0)
    lanes = {"particle:water": 0, "particle:solute": 1}
    mechanism = ReactionMechanism.from_dict(
        dict(
            version=2,
            basis="mol/m^3-phase",
            species={
                name: dict(elements={"X": 1}, molar_mass_kg_per_mol=0.018)
                for name in lanes
            },
            reactions=[
                dict(
                    id="convert",
                    reactants={"particle:water": 1},
                    products={"particle:solute": 1},
                    rate=dict(type="constant", k=100, units="1/s"),
                )
            ],
        )
    )
    bulk = ResolvedChemistry(mechanism.bind_resolved(state, lanes))
    early = light | bulk | gas
    owner = CPUSimulation(state, early, time_step=DT)
    with pytest.raises(ValueError, match="nonvolatile solute"):
        owner.step(DT)
    with pytest.raises(ValueError, match="nonvolatile solute"):
        early.execute(state, DT)
    _equal(owner.snapshot(), state)

    sequence = bulk | light | gas
    owner = CPUSimulation(state, sequence, time_step=DT)
    owner.step(DT)
    sequence.execute(state, DT)
    _equal(owner.snapshot(), state)
    assert np.all(state.particles.masses[0, :2, 1] > 0)
    water = gas.report(state)["species"]["water"]
    assert water["other_processes"]["kg_m3"] > 0


@pytest.mark.parametrize("fixed", [0, 1])
def test_nucleation_injection_owns_positive_counts_only(fixed):
    """A mapped precursor may drive the rate without supplying any mass."""
    state, particles, gases, _ = _aerosol()
    gases.molar_mass[:] = 0.1
    gases.partitioning[:] = True
    particles.masses = np.zeros((1, 3, 2))
    particles.density = np.full(2, 1000.0)
    state = Aerosol(
        particles=particles, gas=gases, environment=state.environment
    )
    source = _runnable()
    config = source.source_config
    neighbor = Nucleation(
        replace(
            config,
            strategy=replace(
                config.strategy,
                injection_composition=InjectionComposition((0, 1)),
            ),
            species_map=NucleationSpeciesMap(
                tuple(gases.name), ((0, 0), (1, 1))
            ),
        ),
        source.commit_config,
    )
    gas = _maintain(state, fixed)
    if fixed == 1:
        _rejected(state, gas, neighbor)
        return
    owner = CPUSimulation(state, neighbor | gas, time_step=1)
    owner.step(1)
    snapshot = owner.snapshot()
    assert snapshot.particles.population.sum() > 0
    assert snapshot.gas.concentration[0, 0] == 1e-12
    row = gas.report(snapshot)["species"]["inert"]
    assert row["other_processes"]["kg_m3"] < 0


@pytest.mark.parametrize(
    "mode", ["active", "zero", "skip", "disabled", "unmapped", "inert", "other"]
)
def test_condensation_writer_mapping(mode):
    """Follow the configured gas transfer map even if instantaneous flux is zero."""
    state, strategy = case(boxes=2)
    state.gas.molar_mass[:] = 0.018
    strategy.molar_mass = state.gas.molar_mass.copy()
    if mode == "zero":
        state.gas.concentration[:, 1] = 0
    if mode == "skip":
        strategy.skip_partitioning_indices = [1]
    if mode == "disabled":
        strategy.update_gases = False
    if mode == "unmapped":
        strategy.species_map = CondensationSpeciesMap(tuple(state.gas.name), ())
    if mode == "inert":
        state.gas.partitioning[1] = False
    neighbor = MassCondensation(strategy)
    gas = _maintain(state, 0 if mode == "other" else 1)
    if mode in ("active", "zero"):
        _rejected(state, gas, neighbor)
        return
    initial = state.gas.concentration.copy()
    owner = CPUSimulation(state, neighbor | gas, time_step=0.001)
    owner.step(0.001)
    (neighbor | gas).execute(state, 0.001)
    _equal(owner.snapshot(), state)
    fixed = 0 if mode == "other" else 1
    np.testing.assert_array_equal(
        state.gas.concentration[:, fixed], initial[:, fixed]
    )
    if mode == "other":
        assert (
            gas.report(state)["species"]["vapor"]["other_processes"]["kg"] < 0
        )


def _uptake(state):
    mechanism = ReactionMechanism.from_dict(
        dict(
            version=2,
            basis="mol/m^3-phase",
            species={
                "gas:vapor": dict(elements={"X": 1}),
                "particle:P": dict(
                    elements={"X": 1}, molar_mass_kg_per_mol=0.018
                ),
            },
            reactions=[
                dict(
                    id="uptake",
                    reactants={"gas:vapor": 1},
                    products={"particle:P": 1},
                    rate=dict(type="reactive_uptake", gamma=0.001),
                )
            ],
        )
    )
    return ResolvedChemistry(mechanism.bind_resolved(state, {"particle:P": 0}))


@pytest.mark.parametrize("index", [2, 3])
def test_neighbor_layout_precedes_column_lookup(index):
    """A short resolved binding ends with a particle lane, then no lane."""
    state, _ = state_and_process("arrhenius", "rk23")
    state.gas.molar_mass[:] = 0.02
    gas = _maintain(state, index)
    other, _ = case()
    _rejected(state, gas, _uptake(other), "resolved layout")
    _, _, neighbor = _case()
    _rejected(state, gas, neighbor, "gas layout")


@pytest.mark.parametrize("index", [0, 1])
def test_resolved_uptake_writes_only_its_gas(index):
    """A compatible reactive uptake can consume a free evolving column."""
    state, _ = case()
    state.gas.molar_mass[:] = 0.018
    gas = _maintain(state, index)
    neighbor = _uptake(state)
    if index:
        _rejected(state, gas, neighbor)
        return
    owner = CPUSimulation(state, gas | neighbor, time_step=0.01)
    owner.step(0.01)
    row = gas.report(owner.snapshot())["species"]["vapor"]
    assert row["other_processes"]["kg_m3"] < 0


class _AuditedTransfer(CPUTransfer):
    """Delegate using the public execute signature."""

    def execute(
        self, aerosol, time_step, sub_steps=1, *, context=None, time=0.0
    ):
        return super().execute(
            aerosol, time_step, sub_steps, context=context, time=time
        )


@pytest.mark.parametrize("wrapped", ["none", "inner", "outer"])
@pytest.mark.parametrize("first", [True, False])
def test_standard_box_override(wrapped, first):
    """The public execute signature must work with or without CPUTransfer."""
    events = []

    class Observer(BoxProcess):
        def advance(self, aerosol, *, time, time_step, context):
            if context.box_id == "0":
                events.append((time, time_step))

    class AuditedProcess(Observer):
        def execute(
            self, aerosol, time_step, sub_steps=1, *, context=None, time=0.0
        ):
            return super().execute(
                aerosol, time_step, sub_steps, context=context, time=time
            )

    state, gas, _ = _case(time=0.3)
    neighbor = AuditedProcess(name="audit")
    if wrapped == "inner":
        neighbor = CPUTransfer(neighbor)
    elif wrapped == "outer":
        neighbor = _AuditedTransfer(Observer(name="audit"))
    sequence = gas | neighbor if first else neighbor | gas
    with pytest.raises(TypeError, match="supported native runnable"):
        CPUSimulation(state, sequence, time=0.3, time_step=1.2)
    sequence.execute(state, time=0.3, time_step=1.2, sub_steps=2)
    middle = 0.3 + 0.6
    assert events == [(0.3, middle - 0.3), (middle, 1.5 - middle)]
    assert gas.report(state)["time_s"] == 1.5


def test_direct_callback_failure_keeps_prior_gas_step_and_side_effects():
    """A direct sequence can commit chemistry before a callback fails."""
    state, gas, neighbor = _case()
    events = []

    def observe(aerosol, *, time, time_step, context):
        events.append(context.box_id)
        raise RuntimeError("observer failed")

    sequence = gas | FunctionProcess(observe, name="observe")
    for pipeline in (sequence, CPUTransfer(gas) | neighbor):
        with pytest.raises(TypeError, match="supported native runnable"):
            CPUSimulation(state, pipeline, time_step=0.9)
    assert not events
    assert gas.report(state)["time_s"] == 0
    with pytest.raises(RuntimeError, match="observer failed"):
        sequence.execute(state, time_step=0.9)
    assert events == ["0"]
    assert gas.report(state)["time_s"] == 0.9
    np.testing.assert_array_equal(state.gas.concentration[:, 0], 0.02)


def test_budget_owner_requires_exact_stop_forwarding():
    """Reject a wrapper that cannot pass the exact stop before any write."""
    state, gas, neighbor = _case(time=0.3)
    before = _cpu_batch.detached(state)
    with pytest.raises(ValueError, match="exact stop"):
        (neighbor | _AuditedTransfer(gas)).execute(state, 0.6, time=0.3)
    _equal(state, before)
    (neighbor | CPUTransfer(gas)).execute(state, 0.6, time=0.3)
    assert gas.report(state)["time_s"] == 0.3 + 0.6
