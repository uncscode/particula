"""Native NumPy and adaptive disk continuation, independent of Warp execution."""

import numpy as np
import numpy.testing as npt
import pytest

from particula import _cpu_batch
from particula.execution.condensation_ode import CondensationODE
from particula.execution.cpu_restart import (
    checkpoint_condensation,
    load_cpu_checkpoint,
    resume_condensation,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.recording import Recorder, run_until
from particula.execution.tests.condensation_ode_test import case
from particula.execution.tests.prepared_restart_capture_test import scenario


def equal_state(left, right):
    """Compare all stored native arrays, including auxiliary fields and ledgers."""
    a, b = _cpu_batch.arrays(left), _cpu_batch.arrays(right)
    assert set(a) == set(b)
    for key in a:
        npt.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize(
    "name", ["dilution", "coagulation", "wall_loss", "sequence", "condensation"]
)
def test_native_cpu_disk_continuation_is_exact(tmp_path, name, monkeypatch):
    """Native CPU continuation retains random streams without any Warp launch."""
    import warp as wp

    def forbidden(*args, **kwargs):
        raise AssertionError("native CPU must not launch Warp kernels")

    monkeypatch.setattr(wp, "launch", forbidden)
    initial, process, dt = scenario(name)
    original = CPUSimulation(initial, process, time_step=dt, root_seed=171)
    run_until(original, 3 * dt)
    saved = original.checkpoint()
    path = tmp_path / "native.pcr"
    save_cpu_checkpoint(saved, path)
    loaded = load_cpu_checkpoint(path)
    restored = CPUSimulation.resume(loaded, process)
    assert restored.checkpoint().rng == saved.rng
    equal_state(original.snapshot(), restored.snapshot())
    # Identical subsequent schedules, including a shortened final cycle.
    run_until(original, 5.5 * dt)
    run_until(restored, 5.5 * dt)
    equal_state(original.snapshot(), restored.snapshot())
    assert original.checkpoint().rng == restored.checkpoint().rng
    assert original.time == restored.time


@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_adaptive_restart_preserves_controller_and_future_bitwise(
    tmp_path, method, mode
):
    """The saved proposed step/error history resumes the exact same accepted grid."""
    initial, strategy = case()
    original = CondensationODE(
        initial,
        strategy,
        method=method,
        rtol=1e-5,
        dynamic_viscosity=1.8e-5,
        algorithm_mode=mode,
    )
    run_until(original, 0.3)
    saved = checkpoint_condensation(original)
    path = tmp_path / "adaptive.pcr"
    save_cpu_checkpoint(saved, path)
    restored = resume_condensation(load_cpu_checkpoint(path), strategy)
    assert restored.algorithm_mode == mode
    assert restored.solver.next_step == original.solver.next_step
    assert restored.solver.statistics == original.solver.statistics
    while original.time < 0.7:
        original.step(0.7)
        restored.step(0.7)
        assert original.time == restored.time
        assert original.solver.statistics == restored.solver.statistics
        npt.assert_array_equal(original.solver.state, restored.solver.state)
    equal_state(original.snapshot(), restored.snapshot())


def test_native_failed_cycle_rolls_back_rng_and_all_state(monkeypatch):
    """Later failure cannot expose earlier stochastic updates in the cycle."""
    initial, process, dt = scenario("sequence")
    owner = CPUSimulation(initial, process, time_step=dt, root_seed=17)
    saved = owner.checkpoint()

    # Inject failure into the last private component after coagulation ran.
    def fail(*args, **kwargs):
        raise ValueError("later scientific failure")

    monkeypatch.setattr(owner._processes[-1], "execute", fail)
    with pytest.raises(ValueError, match="later scientific failure"):
        owner.step(dt)
    equal_state(initial, owner.snapshot())
    assert owner.checkpoint().rng == saved.rng
    assert owner.time == owner.completed_steps == 0


def test_native_recording_does_not_consume_random_streams():
    """Passive observation at identical boundaries leaves exact RNG continuation."""
    initial, process, dt = scenario("coagulation")
    plain = CPUSimulation(initial, process, time_step=dt, root_seed=17)
    recorded = CPUSimulation(initial, process, time_step=dt, root_seed=17)
    outputs = np.arange(5) * dt
    run_until(plain, 4 * dt, output_times=outputs)
    run_until(recorded, 4 * dt, output_times=outputs, recorder=Recorder())
    equal_state(plain.snapshot(), recorded.snapshot())
    assert plain.checkpoint().rng == recorded.checkpoint().rng


def test_changed_adaptive_physics_and_callable_forcing_reject():
    """Restart identity cannot be inferred from arbitrary callable forcing."""
    initial, strategy = case()
    owner = CondensationODE(initial, strategy)
    saved = checkpoint_condensation(owner)
    strategy.diffusion_coefficient = 1e-5
    with pytest.raises(ValueError, match="physics differs"):
        resume_condensation(saved, strategy)
    forced = CondensationODE(
        initial, strategy, forcing=lambda t: (298.15, 101325)
    )
    with pytest.raises(ValueError, match="forcing"):
        checkpoint_condensation(forced)


def test_condensation_restart_rejects_legacy_default_derivative():
    """An unmarked viscosity-path derivative cannot seed a diffusion step."""
    from dataclasses import replace

    initial, strategy = case()
    legacy = CondensationODE(initial, strategy, dynamic_viscosity=1.8e-5)
    legacy.step(1e-3)
    saved = checkpoint_condensation(legacy)
    assert saved.fsal_k1 is not None
    # Before the path correction both defaults and explicit viscosity used
    # the same strategy identity. Only the latter still uses that physics.
    assert "vapor_path" not in dict(saved.configuration[2])
    resumed = resume_condensation(saved, strategy)
    assert resumed.time == saved.time
    with pytest.raises(ValueError, match="physics differs"):
        resume_condensation(replace(saved, viscosity=None), strategy)


def test_fixed_condensation_rejects_unmarked_transport():
    """Native process identity must include the default vapor path too."""
    from dataclasses import replace

    initial, process, dt = scenario("condensation")
    saved = CPUSimulation(initial, process, time_step=dt).checkpoint()
    module, name, attributes = saved.processes[0]
    params = dict(attributes)
    law, kind, fields = params["condensation_strategy"]
    old_fields = tuple(pair for pair in fields if pair[0] != "vapor_path")
    params["condensation_strategy"] = law, kind, old_fields
    old = module, name, tuple(params.items())
    with pytest.raises(ValueError, match="configuration"):
        CPUSimulation.resume(replace(saved, processes=(old,)), process)


def test_auxiliary_fields_and_inventory_ledgers_survive_disk(tmp_path):
    """Restart retains additive tracer values, removals and field descriptors."""
    from particula import FieldSpec

    initial, process, dt = scenario("dilution")
    values = np.where(initial.particles.population > 0, 2e-20, 0.0)
    initial.fields.add(
        FieldSpec(
            "lab.tracer", ("box", "particle"), "kg", particle_policy="additive"
        ),
        values,
    )
    owner = CPUSimulation(initial, process, time_step=dt)
    run_until(owner, 3 * dt)
    path = tmp_path / "fields.pcr"
    save_cpu_checkpoint(owner.checkpoint(), path)
    saved = load_cpu_checkpoint(path)
    restored = CPUSimulation.resume(saved, process)
    equal_state(owner.snapshot(), restored.snapshot())
    before = owner.snapshot().fields.inventory_changes("lab.tracer")
    assert np.all(before["removal"] > 0)
    run_until(owner, 6 * dt)
    run_until(restored, 6 * dt)
    equal_state(owner.snapshot(), restored.snapshot())
    # Neither disk inspection nor snapshots alias the live continuation.
    saved.state[3][0][1][:] = 0
    assert np.any(restored.snapshot().fields["lab.tracer"] > 0)


@pytest.mark.parametrize("factor", [None, 0.35])
def test_latent_energy_diagnostics_survive_restart(tmp_path, factor):
    """Last-step energy is retained separately from physical configuration."""
    initial, process, dt = scenario("condensation")
    process.condensation_strategy.heat_transition_factor = factor
    owner = CPUSimulation(initial, process, time_step=dt)
    owner.step(dt)
    saved = owner.checkpoint()
    fields = dict(saved.processes[0][2])["condensation_strategy"][2]
    assert ("heat_transition_factor" in dict(fields)) == (factor is not None)
    process.condensation_strategy.heat_transition_factor = 0.6
    with pytest.raises(ValueError, match="configuration"):
        CPUSimulation.resume(saved, process)
    process.condensation_strategy.heat_transition_factor = factor
    path = tmp_path / "latent.pcr"
    save_cpu_checkpoint(saved, path)
    restored = CPUSimulation.resume(load_cpu_checkpoint(path), process)
    for left, right in zip(
        saved.auxiliary, restored.checkpoint().auxiliary, strict=True
    ):
        npt.assert_array_equal(left[0], right[0])
        assert left[1] == right[1]
    npt.assert_array_equal(
        restored._processes[0].last_latent_heat_energy,
        owner._processes[0].last_latent_heat_energy,
    )


def test_native_staggered_rng_continuation_and_cpu_controls(tmp_path):
    """CPU staggered random stages resume without GPU planner restrictions."""
    from particula.dynamics import MassCondensation
    from particula.dynamics.condensation.condensation_strategies import (
        CondensationIsothermalStaggered,
    )

    initial, strategy = case()
    staggered = CondensationIsothermalStaggered(
        **vars(strategy), theta_mode="random", shuffle_each_step=True
    )
    process = MassCondensation(staggered)
    owner = CPUSimulation(initial, process, time_step=0.001, root_seed=172)
    run_until(owner, 0.003)
    path = tmp_path / "staggered.pcr"
    save_cpu_checkpoint(owner.checkpoint(), path)
    saved = load_cpu_checkpoint(path)
    restored = CPUSimulation.resume(saved, process)
    run_until(owner, 0.007)
    run_until(restored, 0.007)
    equal_state(owner.snapshot(), restored.snapshot())
    assert owner.checkpoint().rng == restored.checkpoint().rng
    assert b"condensation" in owner.checkpoint().rng
    staggered.num_batches += 1
    with pytest.raises(ValueError, match="configuration"):
        CPUSimulation.resume(saved, process)


def test_cpu_sampling_setting_change_rejects():
    """A native sampler option absent from the GPU plan still identifies CPU work."""
    initial, process, dt = scenario("coagulation")
    saved = CPUSimulation(initial, process, time_step=dt).checkpoint()
    process.coagulation_strategy.particle_resolved_bins_per_decade += 1
    with pytest.raises(ValueError, match="configuration"):
        CPUSimulation.resume(saved, process)


@pytest.mark.parametrize(
    "field,value", [("time", -1), ("completed_steps", True)]
)
def test_corrupt_native_controller_rejects(field, value):
    """Invalid clock/counter metadata fails before any continuation."""
    from dataclasses import replace

    initial, process, dt = scenario("dilution")
    saved = CPUSimulation(initial, process, time_step=dt).checkpoint()
    with pytest.raises(ValueError):
        CPUSimulation.resume(replace(saved, **{field: value}), process)


def test_native_nucleation_disk_continuation_before_integral_pulse(tmp_path):
    """A saved source configuration produces the same qualified integral pulse."""
    initial, process, dt = scenario("nucleation")
    original = CPUSimulation(initial, process, time_step=dt, root_seed=13)
    path = tmp_path / "source.pcr"
    save_cpu_checkpoint(original.checkpoint(), path)
    resumed = CPUSimulation.resume(load_cpu_checkpoint(path), process)
    original.step(dt)
    resumed.step(dt)
    equal_state(original.snapshot(), resumed.snapshot())
    assert original.checkpoint().rng == resumed.checkpoint().rng


@pytest.mark.parametrize(
    "schema",
    [
        "particula-prepared-restart",
        "particula-adaptive-gpu-restart",
        "particula-coupled-gpu-restart",
    ],
)
def test_cpu_loader_rejects_other_controllers(tmp_path, schema):
    """Check the schema before attempting to decode foreign payloads."""
    from particula.execution.archive import write_archive

    path = tmp_path / "foreign.restart"
    write_archive(path, kind="restart", metadata={"schema": schema}, arrays={})
    with pytest.raises(ValueError, match="require Warp"):
        load_cpu_checkpoint(path)


def test_cpu_loader_rejects_prepared_record_in_native_envelope(tmp_path):
    """Native metadata cannot opt into prepared record constructors."""
    from particula import __version__
    from particula.execution.archive import write_archive

    path = tmp_path / "foreign-record.restart"
    write_archive(
        path,
        kind="restart",
        metadata={
            "schema": "particula-cpu-restart",
            "version": 1,
            "package_version": __version__,
            "numpy_version": np.__version__,
            "checkpoint": {"record": "SimulationCheckpoint", "fields": {}},
        },
        arrays={},
    )
    with pytest.raises(ValueError, match="malformed CPU restart"):
        load_cpu_checkpoint(path)


def test_cpu_configuration_ignores_gpu_only_algorithm_mode():
    """CPU identities stay stable for runnables whose CPU path ignores mode."""
    from particula.dynamics import (
        BrownianCoagulationStrategy,
        Coagulation,
        Dilution,
        DilutionStrategy,
        MassCondensation,
        SphericalWallLossStrategy,
        WallLoss,
    )
    from particula.execution.cpu_configuration import cpu_process_identity

    _, cond_strat = case()
    wl_strat = SphericalWallLossStrategy(
        wall_eddy_diffusivity=1e-3,
        chamber_radius=0.5,
        distribution_type="particle_resolved",
    )
    for cls, strat in (
        (Dilution, DilutionStrategy(0.2)),
        (WallLoss, wl_strat),
    ):
        assert cpu_process_identity(
            cls(strat, algorithm_mode="reference")
        ) == cpu_process_identity(cls(strat, algorithm_mode="optimized"))

    assert cpu_process_identity(
        MassCondensation(cond_strat, algorithm_mode="reference")
    ) != cpu_process_identity(
        MassCondensation(cond_strat, algorithm_mode="optimized")
    )
    assert cpu_process_identity(
        MassCondensation(cond_strat, algorithm_mode="mixed_precision")
    ) != cpu_process_identity(
        MassCondensation(cond_strat, algorithm_mode="optimized")
    )

    coag_strat = BrownianCoagulationStrategy("particle_resolved")
    assert cpu_process_identity(
        Coagulation(coag_strat, algorithm_mode="reference")
    ) != cpu_process_identity(
        Coagulation(coag_strat, algorithm_mode="optimized")
    )


def test_legacy_adaptive_archive_restores_reference_mode():
    """Pre-mode records must keep the literal rate and solver path."""
    from particula.execution.checkpoint_io import _decode, _Encoder, _types

    initial, strategy = case()
    owner = CondensationODE(initial, strategy, algorithm_mode="reference")
    encoder = _Encoder(cpu_only=True)
    tree = encoder.encode(checkpoint_condensation(owner))
    fields = tree["fields"]
    del fields["algorithm_mode"], fields["fsal_k1"]
    records, enums = _types(cpu_only=True)
    with pytest.raises(ValueError, match="checkpoint fields"):
        _decode(tree, encoder.arrays, encoder.blobs, records, enums)
    fields["schema_version"] = 3
    saved = _decode(tree, encoder.arrays, encoder.blobs, records, enums)
    restored = resume_condensation(saved, strategy)
    assert restored.algorithm_mode == "reference"
    assert not restored.solver._fsal


def test_rk23_derivative_is_detached_and_validated():
    """Only finite derivatives matching the accepted coordinates can resume."""
    from dataclasses import replace

    initial, strategy = case()
    owner = CondensationODE(initial, strategy, method="rk23")
    owner.step(1e-3)
    saved = checkpoint_condensation(owner)
    restored = resume_condensation(saved, strategy)
    assert not np.shares_memory(saved.fsal_k1, owner.solver._fsal_k1)
    assert not np.shares_memory(saved.fsal_k1, restored.solver._fsal_k1)
    for bad in (None, saved.fsal_k1[:-1], np.full_like(saved.fsal_k1, np.nan)):
        with pytest.raises(ValueError, match="RK23 derivative"):
            resume_condensation(replace(saved, fsal_k1=bad), strategy)


@pytest.mark.parametrize("model", ["stokes", "drag"])
def test_sedimentation_restart_retains_settling_model(model, tmp_path):
    """Stokes keeps its old identity and drag cannot resume as Stokes."""
    from particula.dynamics import Coagulation, SedimentationCoagulationStrategy

    initial, _, dt = scenario("coagulation")
    strategy = SedimentationCoagulationStrategy(
        "particle_resolved", settling_model=model
    )
    process = Coagulation(strategy)
    original = CPUSimulation(initial, process, time_step=dt)
    path = tmp_path / "sedimentation.pcr"
    save_cpu_checkpoint(original.checkpoint(), path)
    loaded = load_cpu_checkpoint(path)
    assert "collision_efficiency" not in repr(loaded.processes)
    if model == "stokes":
        assert "settling_model" not in repr(loaded.processes)
    resumed = CPUSimulation.resume(loaded, process)
    original.step(dt)
    resumed.step(dt)
    equal_state(original.snapshot(), resumed.snapshot())
    assert original.checkpoint().rng == resumed.checkpoint().rng
    strategy.settling_model = "drag" if model == "stokes" else "stokes"
    with pytest.raises(ValueError, match="configuration"):
        CPUSimulation.resume(loaded, process)


@pytest.mark.parametrize("efficiency", [np.float32(0.5), 1.04])
def test_sedimentation_efficiency_restart(tmp_path, efficiency):
    """A combined run retains a scalar and rejects unidentified pair laws."""
    from particula.dynamics import (
        BrownianCoagulationStrategy,
        Coagulation,
        CombineCoagulationStrategy,
        SedimentationCoagulationStrategy,
    )

    initial, _, dt = scenario("coagulation")
    kind = "particle_resolved"
    settling = SedimentationCoagulationStrategy(
        kind, settling_model="drag", collision_efficiency=efficiency
    )
    process = Coagulation(
        CombineCoagulationStrategy(
            [BrownianCoagulationStrategy(kind), settling]
        )
    )
    owner = CPUSimulation(initial, process, time_step=dt)
    path = tmp_path / "efficiency.pcr"
    save_cpu_checkpoint(owner.checkpoint(), path)
    loaded = load_cpu_checkpoint(path)
    restored = CPUSimulation.resume(loaded, process)
    owner.step(dt)
    restored.step(dt)
    equal_state(owner.snapshot(), restored.snapshot())
    assert owner.checkpoint().rng == restored.checkpoint().rng
    for changed in (None, 0, 0.25):
        settling.collision_efficiency = changed
        with pytest.raises(ValueError, match="configuration"):
            CPUSimulation.resume(loaded, process)
    settling.collision_efficiency = lambda small, large: 0.5
    with pytest.raises(TypeError, match="collision_efficiency"):
        CPUSimulation(initial, process, time_step=dt)
    with pytest.raises(TypeError, match="collision_efficiency"):
        CPUSimulation.resume(loaded, process)


@pytest.mark.parametrize("family", ["wall_loss", "coagulation"])
def test_settling_shape_restart(tmp_path, family):
    """Spheres keep the old identity and a changed drag ratio blocks resume."""
    from particula.dynamics import Coagulation, SedimentationCoagulationStrategy

    initial, process, dt = scenario(family)
    if family == "coagulation":
        strategy = SedimentationCoagulationStrategy("particle_resolved")
        process = Coagulation(strategy)
    else:
        strategy = process.wall_loss_strategy
    sphere = CPUSimulation(initial, process, time_step=dt).checkpoint()
    assert "shape_factor" not in repr(sphere.processes)
    strategy.shape_factor = 1.0
    CPUSimulation.resume(sphere, process)
    strategy.shape_factor = 1.4
    owner = CPUSimulation(initial, process, time_step=dt)
    path = tmp_path / "shape.pcr"
    save_cpu_checkpoint(owner.checkpoint(), path)
    loaded = load_cpu_checkpoint(path)
    resumed = CPUSimulation.resume(loaded, process)
    owner.step(dt)
    resumed.step(dt)
    equal_state(owner.snapshot(), resumed.snapshot())
    assert owner.checkpoint().rng == resumed.checkpoint().rng
    strategy.shape_factor = 1.5
    with pytest.raises(ValueError, match="configuration"):
        CPUSimulation.resume(loaded, process)


@pytest.mark.parametrize("family", ["wall_loss", "coagulation"])
def test_restart_validates_shape_factor_layout_before_unity_elision(family):
    """A unity vector is equivalent to a sphere only for a matching grid."""
    from particula.dynamics import (
        Coagulation,
        CombineCoagulationStrategy,
        SedimentationCoagulationStrategy,
        SphericalWallLossStrategy,
        WallLoss,
    )

    initial, _, dt = scenario(family)
    initial.particles.distribution_type = "discrete"
    size = initial.particles.n_particles
    if family == "coagulation":
        strategy = SedimentationCoagulationStrategy("discrete")
        process = Coagulation(CombineCoagulationStrategy([strategy]))
    else:
        strategy = SphericalWallLossStrategy(0.1, 0.1)
        process = WallLoss(strategy)
    sphere = CPUSimulation(initial, process, time_step=dt).checkpoint()
    strategy.shape_factor = np.ones(size)
    CPUSimulation.resume(sphere, process)
    strategy.shape_factor = np.ones(size - 1)
    with pytest.raises(ValueError, match="one value per bin"):
        CPUSimulation.resume(sphere, process)
    strategy.shape_factor = np.linspace(1, 2, size)
    saved = CPUSimulation(initial, process, time_step=dt).checkpoint()
    strategy.shape_factor = strategy.shape_factor[::-1]
    with pytest.raises(ValueError, match="configuration"):
        CPUSimulation.resume(saved, process)


@pytest.mark.parametrize("family", ["wall_loss", "coagulation"])
def test_mass_mobility_restart(tmp_path, family):
    """Preserve the calibration on disk and distinguish compact spheres."""
    from particula.dynamics import (
        BrownianCoagulationStrategy,
        Coagulation,
        MassMobility,
        SphericalWallLossStrategy,
        WallLoss,
    )

    def build(law):
        if family == "wall_loss":
            return WallLoss(
                SphericalWallLossStrategy(
                    0.1, 0.1, "particle_resolved", mobility_diameter=law
                )
            )
        return Coagulation(
            BrownianCoagulationStrategy(
                "particle_resolved", mobility_diameter=law
            )
        )

    initial, _, dt = scenario(family)
    plain = build(None)
    sphere = CPUSimulation(initial, plain, time_step=dt).checkpoint()
    assert "mobility_diameter" not in repr(sphere.processes)
    process = build(MassMobility(2.17e-18, 250e-9, 2.3))
    owner = CPUSimulation(initial, process, time_step=dt, root_seed=71)
    path = tmp_path / "mobility.pcr"
    save_cpu_checkpoint(owner.checkpoint(), path)
    loaded = load_cpu_checkpoint(path)
    resumed = CPUSimulation.resume(
        loaded, build(MassMobility(2.17e-18, 250e-9, 2.3))
    )
    owner.step(dt)
    resumed.step(dt)
    equal_state(owner.snapshot(), resumed.snapshot())
    assert owner.checkpoint().rng == resumed.checkpoint().rng
    for changed in (plain, build(MassMobility(2.17e-18, 250e-9, 2.4))):
        with pytest.raises(ValueError, match="configuration"):
            CPUSimulation.resume(loaded, changed)
