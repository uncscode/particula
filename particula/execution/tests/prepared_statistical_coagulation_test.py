"""Exercise the public weighted-coagulation preparation and restart paths."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from particula.dynamics import (
    BrownianCoagulationStrategy,
    Coagulation,
    CombineCoagulationStrategy,
    SedimentationCoagulationStrategy,
)
from particula.dynamics.coagulation.statistical_coagulation import (
    StatisticalCoagulationLayout,
)
from particula.execution.checkpoint_io import load_checkpoint, save_checkpoint
from particula.gpu import (
    from_warp_statistical_particles,
    to_warp_statistical_particles,
)
from particula.gpu.kernels.coagulation import CoagulationSubcyclingConfig
from particula.particles import (
    StatisticalParticleBox,
    StatisticalParticleData,
    create_resolved_particle_data,
)
from particula.particles._statistical.condensation_shape import (
    _get_shape_packet,
)
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_singleton_fixture,
)


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Run on Warp CPU and, when available, physical CUDA."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


def _make_case(*, max_events=128):
    """Build two independent boxes with unequal-count wet, charged parents."""
    source = _make_singleton_fixture()
    source.population[0, :2] = [24, 12]
    source.volume[0] = 3e-14
    aerosol = _build_test_aerosol(
        _fit_test_population(source, capacity=2, buffer_capacity=1)
    )
    process = Coagulation(
        CombineCoagulationStrategy(
            [
                BrownianCoagulationStrategy("particle_resolved"),
                SedimentationCoagulationStrategy("particle_resolved"),
            ]
        ),
        statistical_max_events=max_events,
        statistical_max_pair_evaluations=4096,
    )
    return process, aerosol


def _compare_ledgers(left, right):
    """Assert exact equality of every ordered array needed for continuation."""
    assert left.completed_steps == right.completed_steps
    assert left.process == right.process
    for (name, values), (other_name, other) in zip(
        left.state, right.state, strict=True
    ):
        assert name == other_name
        np.testing.assert_array_equal(values, other, err_msg=name)


@pytest.mark.parametrize("count", [1e3, 1e-280, 1e4 * np.finfo(float).tiny])
def test_daughters_match_wet_mass_in_full_core(device, count):
    """Two 10 nm parents make a daughter matching the second core exactly."""
    diameter = 10e-9
    density = 1500.0
    mass = np.pi / 6 * density * diameter**3
    source = create_resolved_particle_data(
        masses=[mass, 2 * mass],
        population=[1e5, count],
        density=density,
        charge=[1, -3],
        volume=1e-6,
    )
    fit = StatisticalParticleData.from_resolved(
        source, species=("org",), capacity=2, buffer_capacity=0
    )
    process = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    with process.prepare(
        _build_test_aerosol(fit), device=device, time_step=1.0, root_seed=83
    ) as owner:
        owner.step()
        with np.errstate(divide="raise", invalid="raise"):
            snapshot = owner.snapshot().particles
        events = owner.coagulation_diagnostics()["events"][0]
        with process.resume(owner.checkpoint(), device=device) as replay:
            owner.step()
            replay.step()
            _compare_ledgers(owner.checkpoint(), replay.checkpoint())

    box = snapshot.boxes[0]
    packet = box.packet
    match = np.isclose(
        packet["target"], diameter * np.cbrt(2.0), rtol=1e-12, atol=0
    )
    # Charge distinguishes the original member from equal-mass daughters.
    assert np.count_nonzero(match & (packet["charge"] == -3)) == 1
    daughters = packet["charge"] == 2
    assert daughters.any()
    assert match[daughters].all()
    np.testing.assert_array_equal(packet["row"][match], 1)
    if count < 1:
        physical = packet["count"] * box.weight[packet["row"]]
        np.testing.assert_array_equal(physical[packet["charge"] == -3], count)
        np.testing.assert_array_equal(physical[daughters], 1.0)
    assert len(packet["row"]) == 2 + events
    np.testing.assert_allclose(
        snapshot.species_mass_inventory,
        fit.species_mass_inventory,
        rtol=3e-15,
        atol=0,
    )
    np.testing.assert_array_equal(
        snapshot.charge_inventory, fit.charge_inventory
    )

    # In the tiny case each one-member daughter has a relative count far
    # above int64. Live reconstruction must retain its diagnostic budget.
    restored = _activate_and_restore(box, device)
    np.testing.assert_array_equal(
        restored.packet["draws"][:-1], packet["draws"]
    )
    np.testing.assert_array_equal(
        restored.packet["count"][:-1], packet["count"]
    )


def _activate_and_restore(box, device):
    """Force a download from live buffers instead of the archived packet."""
    groups = len(box.packet["count"])
    # Give the reconstructed population one free buffer for a live update.
    output = StatisticalParticleData((box,), ("org",), np.array([1.0]), 2, 1)
    carrier = to_warp_statistical_particles(
        output, device=device, subgroup_capacity=groups + 1
    )
    carrier.activate_buffer_slot(
        0,
        row_slot=2,
        subgroup_slot=groups,
        row_id=int(max(box.row_ids)) + 1,
        role=1,
        weight=1.0,
        count=1.0,
        charge=0,
        diameter=10e-9,
        water=0.0,
        dry_species=np.array([np.pi / 6 * 1500 * (10e-9) ** 3]),
    )
    return from_warp_statistical_particles(carrier).boxes[0]


@pytest.mark.parametrize(
    "dry, water, count", [(0.0, 1e-20, 1e-305), (1e-10, 1e-35, 1e-290)]
)
def test_trace_water_survives_daughter_and_resident_restore(
    device, dry, water, count
):
    """Rebuild from live buffers so archived endpoints cannot mask lost water."""
    monomer = (dry + water) / 2
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.arange(2),
        np.array([-3, 1]),
        np.arange(2),
        np.array([[[0, 0], [dry, water]], [[0, 0], [monomer, 0]]]),
        np.array([[0.0, 1.0], [0.0, 3.0]]),
        np.ones(2, dtype=int),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=[count, 1.0])
    data = StatisticalParticleData((box,), ("org",), np.array([1.0]), 2, 0)
    layout = StatisticalCoagulationLayout.from_particles(data)
    # Two dry monomers make a dimer matching the first row by wet mass.
    result = layout.restore_box(
        0,
        np.array([[dry, water], [monomer, 0], [2 * monomer, 0]]),
        np.array([count, 1.0, 1.0]),
        np.array([-3, 1, 2]),
        np.array([0, 1, -1]),
        elapsed=1.0,
    )
    np.testing.assert_array_equal(result.packet["row"], [0, 0, 1])
    restored = _activate_and_restore(result, device)
    np.testing.assert_array_equal(
        restored.packet["draws"][:-1], result.packet["draws"]
    )
    np.testing.assert_allclose(
        restored.packet["node_mass"][0, 1], [dry, water], rtol=2e-15, atol=0
    )
    assert restored.packet["count"][0] * restored.weight[0] == count


def test_combined_restart_with_buffered_daughters(device, tmp_path):
    """Replay identical future events from disk after a real collision step."""
    process, aerosol = _make_case()
    with process.prepare(
        aerosol, device=device, time=20.0, time_step=0.5, root_seed=83
    ) as original:
        original.step()
        first = original.snapshot().particles
        assert 0 < first.population[0].sum() < 36
        assert first.population[1].sum() == 0
        assert np.any(first.boxes[0].role == 1)
        np.testing.assert_allclose(
            first.species_mass_inventory,
            aerosol.particles.species_mass_inventory,
            rtol=1e-12,
            atol=0,
        )
        np.testing.assert_allclose(
            first.water_mass_inventory,
            aerosol.particles.water_mass_inventory,
            rtol=1e-12,
            atol=0,
        )
        np.testing.assert_allclose(
            first.charge_inventory, [0.0, 0.0], atol=1e-12
        )
        original.update_environment(
            temperature=[282.0, 291.0], pressure=90000.0
        )
        original.update_gas([2e-6])
        path = tmp_path / "statistical-coagulation.npz"
        save_checkpoint(original.checkpoint(), path)
        with process.resume(load_checkpoint(path), device=device) as restored:
            assert restored.current_time == 20.5
            original.run(2)
            restored.run(2)
            _compare_ledgers(original.checkpoint(), restored.checkpoint())
            snapshot = restored.snapshot()
            assert restored.current_time == 21.5
            np.testing.assert_array_equal(
                snapshot.environment.temperature, [282.0, 291.0]
            )
            np.testing.assert_array_equal(
                snapshot.gas.concentration, [[2e-6], [2e-6]]
            )
            assert aerosol.particles.population[0].sum() == 36


def test_adaptive_pass_failure_rolls_back_rng_and_retries(device):
    """Reject a partially advanced outer candidate and replay a relaxed policy."""
    process, aerosol = _make_case(max_events=24)
    policy = CoagulationSubcyclingConfig(1e-6, 1, 48 * 1024**2)
    with process.prepare(
        aerosol,
        device=device,
        time_step=3.0,
        root_seed=31,
        coagulation_subcycling=policy,
    ) as owner:
        before = owner.checkpoint()
        with pytest.raises(OverflowError, match="subcycles"):
            owner.step()
        _compare_ledgers(before, owner.checkpoint())
        assert owner.coagulation_diagnostics() is None
        relaxed = replace(
            policy, max_subcycles=50, max_device_bytes=64 * 1024**2
        )
        with process.resume(before, retry_subcycling=relaxed) as retry:
            assert dict(retry.checkpoint().state)["options"][3] == 64 * 1024**2
            assert dict(before.state)["options"][3] == 48 * 1024**2
            retry.step()
            diagnostics = retry.coagulation_diagnostics()
            durations = diagnostics["substep_sizes"]
            assert len(durations) > 1
            assert sum(durations) == pytest.approx(3.0)
            counts = retry.snapshot().particles.population.sum(axis=1)
            np.testing.assert_allclose([36, 0] - counts, diagnostics["events"])


def test_invalid_restart_and_inputs_reject_before_advancement(device):
    """Reject altered controls, conflicting RNG IDs and corrupt checkpoints."""
    process, aerosol = _make_case()
    with pytest.raises(ValueError, match="streams"):
        process.prepare(
            aerosol,
            device=device,
            time_step=1.0,
            logical_box_ids=("same", "same"),
        )
    with process.prepare(aerosol, device=device, time_step=1.0) as owner:
        saved = owner.checkpoint()
        with pytest.raises(ValueError, match="original process"):
            Coagulation(
                BrownianCoagulationStrategy("particle_resolved")
            ).resume(saved)
        with pytest.raises(ValueError, match="step count"):
            process.resume(replace(saved, completed_steps=-1))
        with pytest.raises(ValueError, match="device"):
            process.resume(
                replace(
                    saved, device=(saved.device[0], "wrong", False, 0, None)
                )
            )
        with pytest.raises(ValueError, match="duplicate"):
            process.resume(
                replace(saved, state=saved.state + (saved.state[0],))
            )
        with pytest.raises(ValueError, match="pressure"):
            owner.update_environment(temperature=250.0, pressure=-10.0)
        np.testing.assert_array_equal(
            owner.snapshot().environment.temperature,
            aerosol.environment.temperature,
        )
    with pytest.raises(RuntimeError, match="closed"):
        owner.step()


def test_zero_step_and_clock_validation(device):
    """Zero duration consumes no random draws; mismatched disk clocks reject."""
    process, aerosol = _make_case()
    with process.prepare(aerosol, device=device, time_step=0.0) as owner:
        initial = owner.checkpoint()
        owner.step()
        saved = owner.checkpoint()
        _compare_ledgers(replace(initial, completed_steps=1), saved)
        np.testing.assert_array_equal(
            owner.coagulation_diagnostics()["events"], [0, 0]
        )
        with pytest.raises(ValueError, match="clock"):
            process.resume(replace(saved, time_step=1.0))


def test_logical_stream_survives_lane_reordering(device):
    """A plume keeps its random sequence when it moves to another array lane."""
    process, original = _make_case()
    _, reordered = _make_case()
    population = reordered.particles
    population.boxes = tuple(reversed(population.boxes))
    population.volume = population.volume[::-1].copy()
    # Numeric box IDs still refer to physical lanes in both simulations.
    assert population.box_ids == original.particles.box_ids
    with (
        process.prepare(
            original,
            device=device,
            time_step=0.4,
            root_seed=34,
            logical_box_ids=("plume", "empty"),
        ) as first,
        process.prepare(
            reordered,
            device=device,
            time_step=0.4,
            root_seed=34,
            logical_box_ids=("empty", "plume"),
        ) as second,
    ):
        first.step()
        second.step()
        source = dict(first.checkpoint().state)
        swapped = dict(second.checkpoint().state)
        for field in ("count", "mass", "charge", "counter", "last_events"):
            np.testing.assert_array_equal(source[field], swapped[field][::-1])


def test_size_first_restart_after_daughter_creation(device, tmp_path):
    """Restore a size-first run with populated buffers and the same RNG stream."""
    _, aerosol = _make_case()
    brownian = BrownianCoagulationStrategy("particle_resolved")
    process = Coagulation(brownian, statistical_sampler="size_first")
    policy = CoagulationSubcyclingConfig(1e-6, 64, 64 * 1024**2)
    with process.prepare(
        aerosol,
        time_step=0.5,
        device=device,
        root_seed=83,
        coagulation_subcycling=policy,
    ) as owner:
        owner.step()
        first = owner.snapshot().particles
        assert 0 < first.population[0].sum() < 36
        assert np.any(first.boxes[0].role == 1)
        path = tmp_path / "size-first.npz"
        save_checkpoint(owner.checkpoint(), path)
        saved = load_checkpoint(path)
        with pytest.raises(ValueError, match="original process"):
            Coagulation(brownian).resume(saved, device=device)
        with process.resume(saved, device=device) as restored:
            restored.run(2)
            owner.run(2)
            _compare_ledgers(owner.checkpoint(), restored.checkpoint())
            final = restored.snapshot().particles
            assert final.population[0].sum() < first.population[0].sum()
            np.testing.assert_allclose(
                final.species_mass_inventory,
                aerosol.particles.species_mass_inventory,
                rtol=1e-12,
                atol=0,
            )
            np.testing.assert_allclose(
                final.water_mass_inventory,
                aerosol.particles.water_mass_inventory,
                rtol=1e-12,
                atol=0,
            )
            np.testing.assert_array_equal(
                final.charge_inventory, aerosol.particles.charge_inventory
            )


def test_weighted_preparation_rejects_drag_settling():
    """The statistical GPU planner must also reject the CPU-only law."""
    process, aerosol = _make_case()
    process.coagulation_strategy.strategies[1].settling_model = "drag"
    with pytest.raises(ValueError, match="settling_model='stokes'"):
        process.prepare(aerosol, device="cpu", time_step=0.5, root_seed=83)


def test_weighted_preparation_rejects_supplied_efficiency():
    """Statistical preparation cannot translate an efficiency either."""
    process, aerosol = _make_case()
    process.coagulation_strategy.strategies[1].collision_efficiency = 0.5
    with pytest.raises(ValueError, match="collision_efficiency"):
        process.prepare(aerosol, device="cpu", time_step=0.5, root_seed=83)


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_prepared_collision_batches(device, mode, tmp_path):
    """Replay a grouped jump ledger and reject a changed or forged cap."""
    process, aerosol = _make_case()
    process.algorithm_mode = mode
    process.statistical_max_batch_size = 4
    with process.prepare(
        aerosol, device=device, time_step=0.5, root_seed=83
    ) as owner:
        owner.step()
        events = owner.coagulation_diagnostics()["events"]
        assert events[0] > 0 and events[1] == 0
        assert 36 - owner.snapshot().particles.population.sum() > events[0]
        path = tmp_path / "batch.npz"
        save_checkpoint(owner.checkpoint(), path)
        saved = load_checkpoint(path)
        with process.resume(saved) as replay:
            owner.step()
            replay.step()
            _compare_ledgers(owner.checkpoint(), replay.checkpoint())
        process.statistical_max_batch_size = 1
        with pytest.raises(ValueError, match="original process"):
            process.resume(saved)
        process.statistical_max_batch_size = 4
        dict(saved.state)["options"][6] = 2
        with pytest.raises(ValueError, match="cohort lineage"):
            process.resume(saved)
        dict(saved.state)["options"][6] = 8
        with pytest.raises(ValueError, match="batch size"):
            process.resume(saved)
