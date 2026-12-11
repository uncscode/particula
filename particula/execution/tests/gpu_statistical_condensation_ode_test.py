"""Adaptive statistical GPU boxes against resolved and independent rate controls."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from particula import Aerosol, _cpu_batch
from particula.dynamics.condensation.tests.statistical_condensation_test import (
    _make_case,
)
from particula.execution.condensation_ode import CondensationODE
from particula.execution.gpu_condensation_ode import GPUCondensationODE
from particula.execution.gpu_resident_condensation import (
    GPUResidentCondensation,
)
from particula.execution.gpu_restart import (
    checkpoint_gpu_condensation,
    load_gpu_checkpoint,
    resume_gpu_condensation,
    save_gpu_checkpoint,
)
from particula.execution.tests.gpu_condensation_ode_test import advance
from particula.execution.tests.gpu_multimaterial_condensation_test import (
    material_case,
)
from particula.particles import StatisticalParticleData


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Exercise Warp CPU and physical CUDA when available."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


def _multivapor_box():
    """Fit six exact rows in each of two boxes, with water in lane zero."""
    native, strategy = material_case(3)
    native.particles.density[0] = 1000.0
    fit = StatisticalParticleData.from_resolved(
        native.particles,
        species=("organic", "sulfate"),
        water_index=0,
        capacity=6,
        attempts=0,
    )
    statistical = Aerosol(
        particles=fit,
        gas=native.gas.copy(),
        environment=native.environment.copy(),
    )
    return statistical, native, strategy


def _inventory(particles):
    """Collect fitted liquid water and dry masses in physical lane order (kg)."""
    return np.column_stack(
        (particles.water_mass_inventory, particles.species_mass_inventory)
    )


@pytest.mark.parametrize("method", ["rk23", "ros3"])
def test_adaptive_three_vapors_match_resolved_and_close_by_box(device, method):
    """Resolve independent gas changes and all three component inventories."""
    initial, resolved, strategy = _multivapor_box()
    controls = dict(
        method=method,
        first_step=0.001,
        rtol=1e-7,
        particle_atol=1e-28,
        gas_atol=1e-17,
    )
    expected = advance(
        CondensationODE(
            resolved,
            strategy,
            method="rk23",
            rtol=1e-10,
            first_step=1e-5,
            particle_atol=1e-30,
            gas_atol=1e-20,
        ),
        0.001,
    )
    host = GPUCondensationODE(
        initial, strategy, device=device, statistical_water_index=0, **controls
    )
    owners = [host]
    if device == "cuda:0" and wp.is_conditional_graph_supported():
        owners.append(
            GPUResidentCondensation(
                initial,
                strategy,
                device=device,
                statistical_water_index=0,
                **controls,
            )
        )
    for owner in owners:
        actual = advance(owner, 0.001)
        assert owner.statistics.rejected > 0
        assert owner.statistics.accepted > 0
        assert [box.clock for box in actual.particles.boxes] == [0.001, 0.001]
        actual_mass = _inventory(actual.particles)
        np.testing.assert_allclose(
            actual_mass,
            expected.particles.species_mass_inventory,
            rtol=2e-7,
            atol=0,
        )
        for source, target in strategy.species_map.gas_to_particle:
            change = (
                actual_mass[:, target]
                - _inventory(initial.particles)[:, target]
            )
            gas_loss = (
                initial.gas.concentration[:, source]
                - actual.gas.concentration[:, source]
            ) * initial.particles.volume
            np.testing.assert_allclose(change, gas_loss, rtol=2e-9, atol=0)
            np.testing.assert_allclose(
                actual.gas.concentration[:, source]
                - initial.gas.concentration[:, source],
                expected.gas.concentration[:, source]
                - resolved.gas.concentration[:, source],
                rtol=2e-6,
                atol=0,
            )
        np.testing.assert_array_equal(
            actual.gas.concentration[:, 1], initial.gas.concentration[:, 1]
        )
        assert all(box.clock == 0 for box in initial.particles.boxes)
    if len(owners) == 2:
        np.testing.assert_allclose(
            _inventory(owners[1].snapshot().particles),
            _inventory(host.snapshot().particles),
            rtol=2e-12,
            atol=0,
        )


def test_statistical_ros3_directional_material_and_gas_derivative(device):
    """Compare local block actions to independent perturbations of native rates."""
    initial, _, strategy = _multivapor_box()
    # Low water accommodation separates the water and dry relaxation times.
    strategy.accommodation_coefficient = np.array([1.0, 1.0, 1.0, 1e-5])
    owner = GPUCondensationODE(
        initial,
        strategy,
        device=device,
        method="ros3",
        statistical_water_index=0,
    )
    stages = owner._ros3
    stages.linearize(owner)
    # Drive gas and particle columns simultaneously, in dimensionless ODE units.
    material_direction = np.array([0.2, -0.1, 0.3])
    gas_direction = np.array([-0.1, 0.4, 0.15])
    local = stages.local.numpy()
    frequencies = np.abs(np.linalg.eigvals(local[0]))
    assert frequencies.max() / frequencies.min() > 1000
    gas_columns = stages.gas_column.numpy()
    mass_scale = owner._host_scale[: owner._mass_size].reshape(owner._shape)
    gas_scale = owner._host_scale[owner._mass_size :].reshape(owner._gas_shape)
    gas_lanes, material_lanes = zip(*stages.pairs, strict=True)
    for box in range(initial.particles.n_boxes):
        rates = []
        for offset in (-1e-5, 0.0, 1e-5):
            native = _cpu_batch.box_view(_cpu_batch.detached(owner._base), box)
            for column, (source, target) in enumerate(stages.pairs):
                native.particles.masses[0, :, target] += (
                    offset
                    * material_direction[column]
                    * mass_scale[box, :, target]
                )
                native.gas.concentration[0, source] += (
                    offset * gas_direction[column] * gas_scale[box, source]
                )
            rates.append(
                strategy._native_mass_transfer_rate(
                    native.particles,
                    native.gas,
                    native.environment.temperature[0],
                    native.environment.pressure[0],
                )
            )
        count = owner._shape[1]
        indices = slice(box * count, (box + 1) * count)
        np.testing.assert_allclose(
            rates[1],
            owner._rates[0]
            .numpy()[: owner._mass_size]
            .reshape(owner._shape)[box]
            * mass_scale[box],
            rtol=3e-13,
            atol=1e-32,
        )
        expected = ((rates[2] - rates[0]) / (2e-5 * mass_scale[box]))[
            :, material_lanes
        ]
        np.testing.assert_allclose(
            local[indices] @ material_direction
            + gas_columns[indices] @ gas_direction,
            expected,
            rtol=2e-6,
            atol=1e-8,
        )
        # The three mapped reservoir derivatives are weighted independently.
        expected_gas = -(
            rates[1] * owner._base.particles.population[box, :, None]
        ).sum(0)
        gas_rate = (
            owner._rates[0]
            .numpy()[owner._mass_size :]
            .reshape(owner._gas_shape)
        )
        np.testing.assert_allclose(
            gas_rate[box, list(gas_lanes)] * gas_scale[box, list(gas_lanes)],
            expected_gas[list(material_lanes)] / initial.particles.volume[box],
            rtol=4e-13,
            atol=1e-27,
        )


def test_rejected_statistical_trial_leaves_accepted_shape_and_time(device):
    """A failed first trial cannot publish new masses, gas or parcel clocks."""
    initial, _, strategy = _multivapor_box()
    owners = [GPUCondensationODE]
    if device == "cuda:0" and wp.is_conditional_graph_supported():
        owners.append(GPUResidentCondensation)
    for solver in owners:
        owner = solver(
            initial,
            strategy,
            device=device,
            statistical_water_index=0,
            method="rk23",
            first_step=10,
            max_step=10,
            max_trials=1,
        )
        before = owner.snapshot()
        scaled = owner._state.numpy().copy()
        with pytest.raises(RuntimeError, match="trial count"):
            owner.step(10.0)
        assert owner.time == 0
        assert owner.statistics.rejected == 1
        np.testing.assert_array_equal(owner._state.numpy(), scaled)
        if solver is GPUResidentCondensation:
            with pytest.raises(RuntimeError, match="fault"):
                owner.snapshot()
        else:
            after = owner.snapshot()
            np.testing.assert_array_equal(
                _inventory(after.particles), _inventory(before.particles)
            )
            np.testing.assert_array_equal(
                after.gas.concentration, before.gas.concentration
            )
            assert all(box.clock == 0 for box in after.particles.boxes)


def test_restart_preserves_wide_shape_and_binding_time(device, tmp_path):
    """Disk continuation preserves the moving flanks and clock through later steps."""
    process, initial, _ = _make_case(compressed=True)
    strategy = process.condensation_strategy
    initial.particles.boxes[0].clock = 7.5
    owner = GPUCondensationODE(
        initial,
        strategy,
        device=device,
        time=1.0,
        statistical_flank_intervals=3,
        first_step=1e-4,
        method="ros3",
    )
    advance(owner, 1.0002)
    path = tmp_path / "statistical.pcr"
    save_gpu_checkpoint(checkpoint_gpu_condensation(owner), path)
    saved = load_gpu_checkpoint(path)
    resumed = resume_gpu_condensation(saved, strategy, device=device)
    for current in (1.0002, 1.0006):
        result, reference = advance(resumed, current), advance(owner, current)
        assert result.particles.boxes[0].clock == 7.5 + (current - 1.0)
        np.testing.assert_array_equal(
            result.particles.boxes[0].packet["node_mass"],
            reference.particles.boxes[0].packet["node_mass"],
        )
        np.testing.assert_array_equal(
            result.gas.concentration, reference.gas.concentration
        )
        assert resumed.statistics == owner.statistics
    native, template, _ = saved.base
    empty_node = saved.state.copy()
    empty_node[: native[0].n_species] = 0.0
    with pytest.raises(ValueError, match="particle mass domain"):
        resume_gpu_condensation(
            replace(saved, state=empty_node), strategy, device=device
        )
    invalid = replace(saved, base=(native, template, saved.time + 1.0))
    with pytest.raises(ValueError, match="layout or time"):
        resume_gpu_condensation(invalid, strategy, device=device)
    native[0].distribution_type = "discrete"
    with pytest.raises(ValueError, match="statistical"):
        resume_gpu_condensation(saved, strategy, device=device)
    native[0].distribution_type = "particle_resolved"
    native[0].masses *= 1.01
    with pytest.raises(ValueError, match="statistical"):
        resume_gpu_condensation(saved, strategy, device=device)


def test_restart_checks_activity_water_lane_for_identical_node_masses(device):
    """Numerically identical wet and dry columns still have different laws."""
    initial, native, strategy = _multivapor_box()
    native.particles.density[:] = 1000.0
    native.particles.masses[..., 1] = native.particles.masses[..., 0]
    initial.particles = StatisticalParticleData.from_resolved(
        native.particles,
        species=("organic", "sulfate"),
        water_index=0,
        capacity=6,
        attempts=0,
    )
    owner = GPUCondensationODE(
        initial, strategy, device=device, statistical_water_index=0
    )
    saved = checkpoint_gpu_condensation(owner)
    native_base, _, initial_time = saved.base
    swapped_template = replace(owner._statistical_layout, water_index=1)
    swapped = replace(
        saved, base=(native_base, swapped_template.to_bytes(), initial_time)
    )
    with pytest.raises(ValueError, match="water index disagrees with activity"):
        resume_gpu_condensation(swapped, strategy, device=device)
