"""Resident chemistry checks on explicit Warp CPU and CUDA devices."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp
from particula.dynamics.chemistry.statistical import StatisticalChemistry
from particula.dynamics.chemistry.tests.process_test import state_and_process
from particula.dynamics.chemistry.tests.resolved_test import experiment
from particula.dynamics.chemistry.tests.statistical_test import _fit
from particula.particles import StatisticalParticleData


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Use the requested physical device without falling back to CPU."""
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    return request.param


@pytest.mark.parametrize("case", ["bulk", "uptake"])
def test_native_particle_chemistry(device, case, tmp_path):
    """Change thermal forcing, compare with NumPy and resume bit-for-bit."""
    from particula.execution.checkpoint_io import (
        load_checkpoint,
        save_checkpoint,
    )

    state, resolved, columns = experiment(case)
    state.particles.charge[:, :2] = [-2, 3]
    process = _fit(state, resolved, columns)
    source = state.particles.species_mass_inventory.copy()
    with process.prepare(
        state, device=device, time_step=0.125, time=2.0
    ) as owner:
        if device.startswith("cuda"):
            owner.capture()
        owner.step()
        owner.update_environment(temperature=[310.0, 301.0])
        path = tmp_path / "statistical-chemistry.pcr"
        save_checkpoint(owner.checkpoint(), path)
        saved = load_checkpoint(path)
        owner.run(2)
        result = owner.snapshot()
        assert owner.current_time == 2.375
        np.testing.assert_array_equal(owner.diagnostics().active_slots, [2, 2])
    np.testing.assert_array_equal(
        state.particles.species_mass_inventory, source
    )
    with process.resume(saved) as restarted:
        restarted.run(2)
        replay = restarted.snapshot()
    np.testing.assert_array_equal(
        replay.gas.concentration, result.gas.concentration
    )
    for actual, expected in zip(
        replay.particles.boxes, result.particles.boxes, strict=True
    ):
        assert actual.clock == expected.clock == 0.375
        np.testing.assert_array_equal(
            actual.packet["node_mass"], expected.packet["node_mass"]
        )
    process.execute(state, 0.125)
    state.environment.temperature[:] = [310, 301]
    process.execute(state, 0.25, sub_steps=2)
    np.testing.assert_allclose(
        result.gas.concentration, state.gas.concentration, rtol=2e-8, atol=0
    )
    np.testing.assert_allclose(
        result.particles.species_mass_inventory,
        state.particles.species_mass_inventory,
        rtol=2e-8,
        atol=0,
    )
    np.testing.assert_array_equal(
        result.particles.charge_inventory, state.particles.charge_inventory
    )
    np.testing.assert_array_equal(
        result.particles.population, state.particles.population
    )
    mismatched = StatisticalChemistry(
        replace(process.bound, species=process.bound.species[::-1]),
        resolved.solver,
    )
    with pytest.raises(ValueError, match="configuration|rebind"):
        mismatched.resume(saved)


@pytest.mark.parametrize("method", ["rk23", "ros3"])
def test_native_gas_chemistry(device, method):
    """Gas-only integration keeps the fitted population and clock unchanged."""
    state, process = state_and_process("arrhenius", method)
    state.particles = StatisticalParticleData.from_resolved(
        state.particles, species=("core",), capacity=1
    )
    state.particles.boxes[1].clock = 1e25
    with process.prepare(state, device=device, time_step=0.05) as owner:
        if device.startswith("cuda"):
            with pytest.raises(ValueError, match="capture"):
                owner.capture()
        owner.step()
        saved = owner.checkpoint()
    with process.resume(saved) as resumed:
        resumed.step()
        result = resumed.snapshot()
    process.execute(state, 0.1, sub_steps=2)
    np.testing.assert_allclose(
        result.gas.concentration, state.gas.concentration, rtol=1e-8, atol=0
    )
    for initial, final in zip(
        state.particles.boxes, result.particles.boxes, strict=True
    ):
        assert initial.clock == final.clock
        for key, value in initial.packet.items():
            np.testing.assert_array_equal(final.packet[key], value)


def test_invalid_statistical_chemistry():
    """Reject unsupported equilibrium and an altered material order before upload."""
    from particula.equilibria import Equilibria, LiquidVaporPartitioningStrategy

    state, resolved, columns = experiment("uptake")
    process = _fit(state, resolved, columns)
    equilibrium = Equilibria(
        LiquidVaporPartitioningStrategy(water_activity=0.75)
    )
    with pytest.raises(NotImplementedError, match="Equilibria"):
        equilibrium.execute(state, 1.0)
    state.particles.species = state.particles.species[::-1]
    with pytest.raises(ValueError, match="rebind"):
        process.prepare(state, device="cpu", time_step=1.0)


def test_independent_bulk_rejects_shared_reservoir():
    """Per-member integration cannot split uptake from its finite gas."""
    from particula.dynamics.chemistry.resolved_adapter import (
        ResolvedChemistryAdapter,
    )

    state, process, _ = experiment("uptake")
    with pytest.raises(ValueError, match="bulk reactions only"):
        ResolvedChemistryAdapter(independent_bulk=True).plan(process, state)


def test_independent_bulk_resolved(device):
    """The opt-in resolved pathway includes padding and independent box forcing."""
    from particula import ProcessRegistry
    from particula.dynamics.chemistry.resolved import ResolvedChemistry
    from particula.dynamics.chemistry.resolved_adapter import (
        ResolvedChemistryAdapter,
    )
    from particula.dynamics.chemistry.tests.resolved_test import reference

    state, process, _ = experiment("bulk")
    registry = ProcessRegistry()
    registry.register(
        ResolvedChemistry, ResolvedChemistryAdapter(independent_bulk=True)
    )
    gas, expected = reference(state, "bulk", 0.5)
    with process.prepare(
        state, time_step=0.5, device=device, process_registry=registry
    ) as owner:
        owner.step()
        result = owner.snapshot()
    np.testing.assert_allclose(
        result.particles.masses, expected, rtol=4e-8, atol=0
    )
    np.testing.assert_array_equal(result.gas.concentration, gas)


def test_resident_nonuniform_composition(device):
    """Preserve the full endpoint spectrum after nonlinear chemistry."""
    from particula.dynamics.chemistry.tests.statistical_test import (
        _get_mixed_bulk,
    )

    state, process = _get_mixed_bulk()
    with process.prepare(state, device=device, time_step=0.02) as owner:
        owner.step()
        result = owner.snapshot()
    process.execute(state, 0.02)
    for expected, actual in zip(
        state.particles.boxes, result.particles.boxes, strict=True
    ):
        assert len(expected.packet["node_mass"]) > 2
        np.testing.assert_allclose(
            actual.packet["node_mass"],
            expected.packet["node_mass"],
            rtol=5e-8,
            atol=0,
        )
        np.testing.assert_array_equal(
            actual.packet["node_count"], expected.packet["node_count"]
        )


def _check_rejected_clock(owner):
    """A failed clock check must leave the prepared session observable."""
    before = owner.snapshot()
    steps = owner.completed_steps
    elapsed = owner.simulated_time
    with pytest.raises(ValueError, match="chemistry clock cannot advance"):
        owner.step()
    assert owner.completed_steps == steps
    assert owner.simulated_time == elapsed
    after = owner.snapshot()
    np.testing.assert_array_equal(
        after.gas.concentration, before.gas.concentration
    )
    np.testing.assert_array_equal(
        after.particles.species_mass_inventory,
        before.particles.species_mass_inventory,
    )
    assert [box.clock for box in after.particles.boxes] == [
        box.clock for box in before.particles.boxes
    ]


def test_unrepresentable_particle_clock(device):
    """A second box with a large clock prevents uptake in either box."""
    state, resolved, columns = experiment("uptake")
    process = _fit(state, resolved, columns)
    state.particles.boxes[1].clock = 1e25
    with process.prepare(state, device=device, time_step=0.0) as idle:
        idle.step()
        assert idle.snapshot().particles.boxes[1].clock == 1e25
    with process.prepare(state, device=device, time_step=0.1) as owner:
        if device.startswith("cuda"):
            owner.capture()
        _check_rejected_clock(owner)


def test_clock_spacing_changes_after_restart(device):
    """A step reaches a power of two where the next step rounds away."""
    state, resolved, columns = experiment("bulk")
    process = _fit(state, resolved, columns)
    state.particles.boxes[1].clock = 2.0**50 - 0.125
    with process.prepare(state, device=device, time_step=0.125) as owner:
        owner.step()
        assert owner.snapshot().particles.boxes[1].clock == 2.0**50
        saved = owner.checkpoint()
        _check_rejected_clock(owner)
    with process.resume(saved) as resumed:
        _check_rejected_clock(resumed)


@pytest.mark.parametrize("reverse", [False, True])
def test_prepared_gas_growth(device, reverse, tmp_path):
    """Share gas in declared order and resume one accepted particle clock."""
    from particula.dynamics.chemistry.tests.statistical_test import (
        _get_gas_growth,
    )
    from particula.execution.checkpoint_io import (
        load_checkpoint,
        save_checkpoint,
    )

    state, chemistry, growth = _get_gas_growth()
    sequence = growth | chemistry if reverse else chemistry | growth
    initial = state.particles.species_mass_inventory[0, 0]
    before = state.gas.concentration.sum()
    with sequence.prepare(state, device=device, time_step=0.01) as owner:
        owner.step()
        first = owner.snapshot()
        owner.update_environment(temperature=300.0)
        path = tmp_path / "coupled.pcr"
        save_checkpoint(owner.checkpoint(), path)
        owner.step()
        result = owner.snapshot()
    assert first.particles.species_mass_inventory[0, 0] > initial
    assert first.particles.boxes[0].clock == 0.01
    np.testing.assert_allclose(
        first.gas.concentration[0, 1],
        state.gas.concentration[0, 1] * np.exp(-0.005),
        rtol=1e-8,
        atol=0,
    )
    np.testing.assert_allclose(
        first.particles.species_mass_inventory[0, 0] - initial,
        (before - first.gas.concentration.sum()) * state.particles.volume[0],
        rtol=1e-5,
        atol=1e-17,
    )
    saved = load_checkpoint(path)
    with sequence.resume(saved) as resumed:
        resumed.step()
        replay = resumed.snapshot()
    assert replay.particles.boxes[0].clock == 0.02
    np.testing.assert_array_equal(
        replay.gas.concentration, result.gas.concentration
    )
    np.testing.assert_array_equal(
        replay.particles.species_mass_inventory,
        result.particles.species_mass_inventory,
    )
    with pytest.raises(ValueError, match="order|configuration"):
        (chemistry | growth if reverse else growth | chemistry).resume(saved)


@pytest.mark.parametrize("reverse", [False, True])
def test_particle_growth_capture(device, reverse, tmp_path):
    """Replay nonlinear chemistry on the same growth endpoints and wet lanes."""
    from particula.dynamics.chemistry.tests.statistical_test import (
        _get_particle_growth,
    )
    from particula.execution.checkpoint_io import (
        load_checkpoint,
        save_checkpoint,
    )

    state, resolved, columns = experiment("bulk")
    state.gas.partitioning[0] = True
    chemistry = _fit(state, resolved, columns)
    growth = _get_particle_growth(state, intervals=2)
    sequence = growth | chemistry if reverse else chemistry | growth
    path = tmp_path / "coupled-chemistry.pcr"
    with sequence.prepare(state, device=device, time_step=0.001) as owner:
        if device.startswith("cuda"):
            owner.capture()
        owner.step()
        owner.update_environment(temperature=[310.0, 301.0])
        save_checkpoint(owner.checkpoint(), path)
        owner.run(2)
        result = owner.snapshot()
    with sequence.resume(load_checkpoint(path)) as owner:
        if device.startswith("cuda"):
            owner.capture()
        owner.run(2)
        replay = owner.snapshot()
    np.testing.assert_array_equal(
        replay.gas.concentration, result.gas.concentration
    )
    for actual, expected in zip(
        replay.particles.boxes, result.particles.boxes, strict=True
    ):
        np.testing.assert_array_equal(
            actual.packet["node_mass"], expected.packet["node_mass"]
        )
        assert actual.clock == expected.clock == 0.003
    before = state.particles.species_mass_inventory
    after = result.particles.species_mass_inventory
    assert np.all(after[:, 1] > before[:, 1])
    np.testing.assert_allclose(
        after[:, 1:].sum(1), before[:, 1:].sum(1), rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        after[:, 0] - before[:, 0],
        (state.gas.concentration[:, 0] - result.gas.concentration[:, 0])
        * state.particles.volume,
        rtol=2e-9,
        atol=0,
    )
    growth.statistical_water_index = 0
    with pytest.raises(ValueError, match="water last"):
        sequence.prepare(state, device=device, time_step=0.001)
