"""Native collision-law admission and resident cloud continuation."""

import numpy as np
import pytest

from particula.dynamics import (
    BrownianCoagulationStrategy,
    Coagulation,
    CombineCoagulationStrategy,
    SedimentationCoagulationStrategy,
    TurbulentShearCoagulationStrategy,
)
from particula.execution.gpu_coupled import GPUCoupledSimulation
from particula.execution.gpu_coupled_restart import resume_coupled
from particula.execution.prepared import prepare_simulation
from particula.execution.tests.gpu_coupled_test import equal_native
from particula.execution.tests.gpu_multimaterial_condensation_test import (
    material_case,
)
from particula.execution.tests.prepared_restart_capture_test import (
    canonical_equal,
)

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp


def collision(kind):
    """Native laws used by the biomass cloud branches."""
    brownian = BrownianCoagulationStrategy("particle_resolved")
    sedimentation = SedimentationCoagulationStrategy("particle_resolved")
    shear = TurbulentShearCoagulationStrategy("particle_resolved", 0.1, 1.225)
    return Coagulation(
        {
            "brownian": brownian,
            "sedimentation": sedimentation,
            "combined": CombineCoagulationStrategy([brownian, sedimentation]),
            "shear": shear,
        }[kind]
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("kind", ["sedimentation", "combined", "shear"])
def test_prepared_cloud_kernel_matches_native_material_law(device, kind):
    """Changing material composition retains mean-density settling and shear."""
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    from particula.dynamics.coagulation.sedimentation_kernel import (
        get_sedimentation_kernel_sp2016,
    )
    from particula.particles.properties.settling_velocity import (
        get_particle_settling_velocity_via_system_state,
    )

    initial, _ = material_case(3)
    process = collision(kind)
    with prepare_simulation(
        (process,), initial, device=device, time_step=1e-6
    ) as prepared:
        prepared.step()
        prepared.synchronize()
        binding = prepared._bindings["coagulation"]
        if kind == "shear":
            # A direct kernel comparison in the existing GPU suite owns ST1956.
            assert int(binding.selector_inputs[28]) == 8
            assert np.all(binding.selector_inputs[20].numpy() == 0.1)
            return
        work = binding.brownian_parallel
        for box in range(2):
            radii = initial.particles.radii[box]
            active = initial.particles.population[box] > 0
            mean_density = initial.particles.effective_density[
                box, active
            ].mean()
            expected_velocity = get_particle_settling_velocity_via_system_state(
                particle_radius=radii[active],
                particle_density=mean_density,
                temperature=initial.environment.temperature[box],
                pressure=initial.environment.pressure[box],
            )
            np.testing.assert_allclose(
                binding.selector_inputs[19].numpy()[box, active],
                expected_velocity,
                rtol=5e-14,
            )
            if kind == "sedimentation":
                expected = get_sedimentation_kernel_sp2016(
                    radii[active],
                    expected_velocity,
                    calculate_collision_efficiency=False,
                )
                np.testing.assert_allclose(
                    work.majorants.numpy()[box], np.max(expected), rtol=5e-14
                )


@pytest.mark.parametrize("kind", ["brownian", "combined", "shear"])
def test_material_coupling_restarts_persistent_collision_rng(kind):
    """A checkpoint retains collision stream bytes and CUDA adaptive policy."""
    if not wp.is_cuda_available() or not wp.is_conditional_graph_supported():
        pytest.skip("native conditional CUDA unavailable")
    initial, strategy = material_case(3)
    initial.particles.volume[:] = 1e-15
    # Slow exchange isolates stochastic restart from an extreme reservoir transient.
    strategy.diffusion_coefficient = 1e-12
    events = (collision(kind),)
    # Independently bound proposals with the CPU material law. Restart still
    # exercises real random draws, without depending on clipped pair demand.
    from particula.particles import ParticleData

    limits = []
    for box in range(initial.particles.n_boxes):
        particles = initial.particles
        local = ParticleData(
            masses=particles.masses[box : box + 1].copy(),
            population=particles.population[box : box + 1].copy(),
            charge=particles.charge[box : box + 1].copy(),
            density=particles.density.copy(),
            volume=particles.volume[box : box + 1].copy(),
            distribution_type="particle_resolved",
        )
        active = local.concentration[0] > 0
        rates = events[0].coagulation_strategy.kernel(
            local,
            float(initial.environment.temperature[box]),
            float(initial.environment.pressure[box]),
        )
        rates = rates[np.ix_(active, active)].copy()
        np.fill_diagonal(rates, 0)
        count = int(active.sum())
        rate = rates.max() * count * (count - 1) / 2
        rate *= local.concentration[0, active][0] / local.volume[0]
        limits.append((count // 2) / rate)
    timestep = 0.5 * float(min(limits))
    with GPUCoupledSimulation(
        initial,
        events,
        strategy,
        device="cuda:0",
        resident=True,
        time_step=timestep,
        root_seed=317,
    ) as owner:
        owner.capture_events()
        owner.step()
        checkpoint = owner.checkpoint()
        owner.run(3)
        final = owner.snapshot()
        saved_final = owner._events.checkpoint()
        with resume_coupled(
            checkpoint, events, strategy, device="cuda:0"
        ) as restored:
            restored.capture_events()
            restored.run(3)
            equal_native(final, restored.snapshot())
            assert restored.statistics == owner.statistics
            assert restored.coupling_downloads == restored.coupling_uploads == 0
            # Full restart includes the prepared checkpoint's persisted streams.
            canonical_equal(saved_final, restored._events.checkpoint())


@pytest.mark.parametrize("combined", [False, True])
def test_preparation_rejects_drag_settling(combined):
    """The prepared SP2016 mechanism cannot execute a drag strategy."""
    initial, _ = material_case(3)
    process = collision("combined" if combined else "sedimentation")
    strategy = process.coagulation_strategy
    settling = strategy.strategies[1] if combined else strategy
    settling.settling_model = "drag"
    with pytest.raises(ValueError, match="settling_model='stokes'"):
        process.prepare(initial, device="cpu", time_step=1e-6)


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("efficiency", [0, 1.0, lambda small, large: 0.5])
def test_preparation_rejects_supplied_efficiency(combined, efficiency):
    """Even explicit unit efficiency must not be dropped by translation."""
    initial, _ = material_case(3)
    process = collision("combined" if combined else "sedimentation")
    strategy = process.coagulation_strategy
    settling = strategy.strategies[1] if combined else strategy
    settling.collision_efficiency = efficiency
    with pytest.raises(ValueError, match="collision_efficiency"):
        process.prepare(initial, device="cpu", time_step=1e-6)


@pytest.mark.parametrize("kind", ["wall_loss", "sedimentation", "combined"])
def test_preparation_rejects_non_spherical_settling(kind):
    """Unsupported drag must fail during translation before device work."""
    from particula.execution.tests.prepared_restart_capture_test import scenario

    if kind == "wall_loss":
        initial, process, _ = scenario(kind)
        settling = process.wall_loss_strategy
    else:
        initial, _ = material_case(3)
        process = collision(kind)
        strategy = process.coagulation_strategy
        settling = strategy.strategies[1] if kind == "combined" else strategy
    settling.shape_factor = 1.4
    with pytest.raises(ValueError, match="shape_factor"):
        process.prepare(initial, device="cpu", time_step=1e-6)


@pytest.mark.parametrize("wall", [False, True])
def test_preparation_rejects_binned_unity_for_resolved_state(wall):
    """A resolved plan cannot attest to a per-bin setting even at unity."""
    from particula.dynamics import SphericalWallLossStrategy, WallLoss

    initial, _ = material_case(3)
    if wall:
        strategy = SphericalWallLossStrategy(0.1, 1.0, shape_factor=np.ones(2))
        process = WallLoss(strategy)
    else:
        strategy = SedimentationCoagulationStrategy(
            "discrete", shape_factor=np.ones(2)
        )
        process = Coagulation(strategy)
    # Mutable controls can change after validation at construction.
    strategy.distribution_type = "particle_resolved"
    with pytest.raises(ValueError, match="shape_factor"):
        process.prepare(initial, device="cpu", time_step=1e-6)


@pytest.mark.parametrize("kind", ["wall_loss", "brownian", "combined"])
def test_preparation_rejects_aggregate_transport(kind):
    """Prepared Warp cannot silently omit the CPU mass–mobility law."""
    from particula.dynamics import (
        MassMobility,
        SphericalWallLossStrategy,
        WallLoss,
    )

    initial, _ = material_case(3)
    law = MassMobility(2.17e-18, 250e-9, 2.3)
    if kind == "wall_loss":
        process = WallLoss(
            SphericalWallLossStrategy(
                0.1, 1.0, "particle_resolved", mobility_diameter=law
            )
        )
    else:
        brownian = BrownianCoagulationStrategy(
            "particle_resolved", mobility_diameter=law
        )
        process = Coagulation(
            brownian
            if kind == "brownian"
            else CombineCoagulationStrategy(
                [
                    brownian,
                    SedimentationCoagulationStrategy("particle_resolved"),
                ]
            )
        )
    with pytest.raises(ValueError, match="mobility_diameter"):
        process.prepare(initial, device="cpu", time_step=1e-6)
