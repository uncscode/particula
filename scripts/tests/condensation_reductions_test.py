"""Check the benchmark's production preparation and terminal parity."""

import pytest

wp = pytest.importorskip("warp")


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_resolved_mode_restart(device, mode):
    """Compare replay with same-mode restart through a flux reversal."""
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    import numpy as np
    from particula.dynamics import MassCondensation
    from scripts.gpu_studies.condensation_modes import DT, initial_state

    aerosol, strategy = initial_state(2, 641, 4, 2.0, sparse=True)
    process = MassCondensation(strategy, algorithm_mode=mode)
    with process.prepare(
        aerosol, time_step=DT, device=device, condensation_reduction="chunked"
    ) as simulation:
        simulation.run(3)
        before = simulation.snapshot().gas.concentration
        assert np.all(before < aerosol.gas.concentration)
        simulation.update_gas(concentration=before / 4)
        saved = simulation.checkpoint()
        if device != "cpu":
            simulation.capture()
        simulation.run(5)
        expected = simulation.snapshot()
        assert np.all(expected.gas.concentration > before / 4)

    with process.resume(saved) as continuation:
        continuation.run(5)
        actual = continuation.snapshot()
    np.testing.assert_array_equal(
        actual.particles.masses, expected.particles.masses
    )
    np.testing.assert_array_equal(
        actual.gas.concentration, expected.gas.concentration
    )
    other = "optimized" if mode == "reference" else "reference"
    with pytest.raises(ValueError, match="configuration/order differs"):
        MassCondensation(strategy, algorithm_mode=other).resume(saved)


@pytest.mark.parametrize(
    "boxes,slots,expected",
    [
        (1, 511, "serial"),
        (1, 512, "chunked"),
        (8, 639, "serial"),
        (8, 640, "chunked"),
    ],
)
def test_auto_prepares_expected_reduction(boxes, slots, expected):
    """Run the ordinary public entry point and inspect the frozen work choice."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    from scripts.gpu_studies.condensation_reductions import initial_state

    aerosol, process = initial_state(slots, boxes)
    with process.prepare(
        aerosol, time_step=0.2 / 32, device="cuda:0"
    ) as simulation:
        simulation.capture()
        simulation.run(1)
        checkpoint = simulation.checkpoint()
        assert checkpoint.processes[0].values["reduction"] == expected
        work = simulation._bindings["condensation"].prepared.parallel_reductions
        assert (work is not None) == (expected == "chunked")


@pytest.mark.parametrize(
    "device,boxes,slots,override,expected",
    [
        ("cuda:0", 1, 2047, None, 4096),
        ("cuda:0", 1, 2048, None, 16384),
        ("cuda:0", 4, 2048, None, 16384),
        ("cuda:0", 5, 2048, None, 4096),
        ("cpu", 1, 2048, None, 4096),
        ("cuda:0", 1, 2048, 4096, 4096),
    ],
)
def test_prepared_brownian_lane_policy(
    device, boxes, slots, override, expected
):
    """Check selection and resume, including historical implicit 4096 caps."""
    from particula.dynamics import BrownianCoagulationStrategy, Coagulation
    from particula.gpu.kernels.coagulation import CoagulationWorkConfig
    from scripts.gpu_studies.condensation_reductions import initial_state

    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    aerosol, _ = initial_state(slots, boxes)
    process = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    work = (
        None
        if override is None
        else CoagulationWorkConfig(max_pair_lanes=override)
    )
    with process.prepare(
        aerosol, device=device, time_step=0.01, coagulation_work_config=work
    ) as simulation:
        saved = simulation.checkpoint()
    cap = saved.processes[0].values.get("max_pair_lanes")
    assert cap == (None if expected == 4096 else expected)
    with process.resume(saved, device=device) as restored:
        assert restored.checkpoint().processes == saved.processes


@pytest.mark.parametrize("adaptive", [True, False])
def test_other_coagulation_paths_keep_default_cap(adaptive):
    """The Brownian fixed-step timings do not select other GPU workspaces."""
    from particula.dynamics import (
        BrownianCoagulationStrategy,
        Coagulation,
        SedimentationCoagulationStrategy,
    )
    from particula.gpu.kernels.coagulation import CoagulationSubcyclingConfig
    from scripts.gpu_studies.condensation_reductions import initial_state

    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    aerosol, _ = initial_state(2048, 1)
    strategy = (
        BrownianCoagulationStrategy
        if adaptive
        else SedimentationCoagulationStrategy
    )
    policy = CoagulationSubcyclingConfig(1e-6, 16, 2**24) if adaptive else None
    with Coagulation(strategy("particle_resolved")).prepare(
        aerosol, device="cuda:0", time_step=0.01, coagulation_subcycling=policy
    ) as simulation:
        assert (
            "max_pair_lanes" not in simulation.checkpoint().processes[0].values
        )


@pytest.mark.parametrize(
    "layout", ["coagulation", "flat", "nested_both", "nested_condensation"]
)
def test_coagulation_tuner_returns_reusable_distinct_settings(layout):
    """Fresh CUDA runs preserve budgets and collapse equal effective widths."""
    import numpy as np
    from particula.dynamics import (
        BrownianCoagulationStrategy,
        Coagulation,
        Dilution,
        DilutionStrategy,
    )
    from particula.execution.gpu_timing import tune_coagulation_work
    from particula.gpu.kernels.coagulation import CoagulationWorkConfig
    from scripts.gpu_studies.condensation_reductions import initial_state

    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    aerosol, condensation = initial_state(32, 1)
    coagulation = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    dilution = Dilution(DilutionStrategy(0.05))
    process = {
        "coagulation": coagulation,
        "flat": condensation | coagulation,
        "nested_both": dilution | (condensation | coagulation),
        "nested_condensation": coagulation | (dilution | condensation),
    }[layout]
    options = dict(time_step=0.001, root_seed=41, device="cuda:0")
    with process.prepare(aerosol, **options) as baseline:
        baseline.capture()
        baseline.run(2)
        expected = baseline.snapshot()

    def validate(result):
        np.testing.assert_array_equal(
            result.particles.population, expected.particles.population
        )
        np.testing.assert_allclose(
            result.particles.masses,
            expected.particles.masses,
            rtol=1e-12,
            atol=0,
        )

    ranked = tune_coagulation_work(
        process,
        aerosol,
        steps=2,
        validate=validate,
        repetitions=2,
        lane_caps=(4, 4096, 16384),
        coagulation_work_config=CoagulationWorkConfig(max_trials_per_box=17),
        **options,
    )
    modes = ("auto",) if layout == "coagulation" else ("serial", "chunked")
    assert {
        (r.coagulation_work_config.max_pair_lanes, r.condensation_reduction)
        for r in ranked
    } == {(cap, mode) for cap in (4, 4096) for mode in modes}
    assert all(
        r.coagulation_work_config.max_trials_per_box == 17 for r in ranked
    )
    with process.prepare(
        aerosol, **options, **ranked[0].prepare_options
    ) as sim:
        sim.capture()
        sim.run(2)
        validate(sim.snapshot())


def test_native_cpu_report_can_be_plotted_without_cuda(tmp_path, monkeypatch):
    """Time droplets that evaporate, then plot just the local measured size."""
    import json
    import statistics
    import sys

    from scripts.gpu_studies import (
        condensation_reduction_figure as figure,
    )
    from scripts.gpu_studies import (
        condensation_reductions as benchmark,
    )

    def reject_cuda_query(*args):
        pytest.fail("native NumPy timing must work without a CUDA device")

    monkeypatch.setattr(wp, "is_cuda_available", reject_cuda_query)
    report = tmp_path / "timing.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "measure",
            "--backend",
            "cpu",
            "--boxes",
            "1",
            "--slots",
            "512",
            "--repetitions",
            "2",
            "--output",
            str(report),
        ],
    )
    benchmark.main()
    data = json.loads(report.read_text())
    assert data["results"] == [] and "gpu" not in data
    (row,) = data["native_cpu_reference_timing"]["results"]
    samples = row["samples_s"]
    assert len(samples) == 2 and min(samples) > 0
    assert row["minimum_s"] == min(samples)
    assert row["median_s"] == statistics.median(samples)
    assert row["mean_s"] == statistics.fmean(samples)
    monkeypatch.setattr(sys, "argv", ["plot", "--input", str(report)])
    figure.main()
    assert report.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="measured sizes"):
        figure.render(data, tmp_path / "absent.png", trial_slots=2048)


def test_adaptive_benchmark_rejects_budget_and_distribution_errors():
    """Equal total mass cannot excuse an incorrect particle distribution."""
    from particula._cpu_batch import detached
    from particula.execution.condensation_ode import CondensationODE
    from scripts.gpu_studies.condensation_modes import (
        _validate_adaptive_pair,
        initial_state,
    )

    initial, strategy = initial_state(1, 8, 2, 2.0, volatiles=2)
    owner = CondensationODE(initial, strategy, algorithm_mode="reference")
    owner.step(1e-3)
    ref = owner.snapshot()
    other = detached(ref)
    snapshots = {"reference": ref, "optimized": other}
    assert _validate_adaptive_pair(initial, snapshots, 2) == 0
    other.particles.masses[0, :2] = other.particles.masses[0, 1::-1].copy()
    with pytest.raises(AssertionError):
        _validate_adaptive_pair(initial, snapshots, 2)
    other.particles.masses[:] = ref.particles.masses
    other.gas.concentration[0, 0] *= 0.99
    with pytest.raises(AssertionError):
        _validate_adaptive_pair(initial, snapshots, 2)
