"""Check selected loss equations and the implementation that returned a sink."""

import numpy as np
import pytest

from particula import citations
from particula.dynamics import Dilution, DilutionStrategy, WallLoss
from particula.dynamics.dilution import get_dilution_step
from particula.dynamics.tests.statistical_loss_test import (
    _population,
    _wall_strategies,
)
from particula.execution import CPUExecutionAdapter, CPUExecutionState
from particula.execution.fallback import (
    CPUStateAuthority,
    FallbackBoundary,
    FallbackPolicy,
    FallbackRequest,
    dispatch_cpu_fallback,
)
from particula.execution.tests.fallback_integration_test import (
    ForbiddenSeams,
    RecordingGPUAdapter,
    _context,
    _reject_availability,
)
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
)


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request):
    """Keep Warp CPU and actual CUDA evidence separate."""
    wp = pytest.importorskip("warp")
    if request.param == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


def _observed(run):
    return set(run.cite().snapshots()[0].data()["observed"])


@pytest.mark.warp
@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("survival", ["expected", "binomial"])
def test_statistical_dilution(device, mode, survival):
    """Share the gas equation even when particles use stochastic survival."""
    import warp as wp

    from particula.gpu.statistical_loss import WarpStatisticalLoss

    fit = _population(integer=True)
    initial = np.array([[1e-6], [2e-7]])
    process = Dilution(
        DilutionStrategy(0.0005),
        statistical_survival=survival,
        algorithm_mode=mode,
    )
    with citations.collect() as cpu:
        expected = get_dilution_step(0.0005, initial, 200.0)
    assert _observed(cpu) == {"dilution.decay"}
    with citations.collect() as setup:
        owner = WarpStatisticalLoss(fit, device=device, algorithm_mode=mode)
        gas = wp.array(initial.copy(), device=device)
    assert not setup.cite().snapshots()
    with citations.collect() as run:
        sink = owner.step(process, 290.0, 1e5, 200.0, gas_concentration=gas)
        wp.synchronize_device(device)
    assert str(owner._count.device) == str(gas.device) == device
    np.testing.assert_allclose(gas.numpy(), expected, rtol=1e-13, atol=0)
    np.testing.assert_allclose(
        sink["gas_mass"],
        (initial - expected) * fit.volume[:, None],
        rtol=1e-13,
        atol=0,
    )
    if survival == "expected":
        np.testing.assert_allclose(
            sink["number"],
            fit.population.sum(axis=1) * -np.expm1(-0.1),
            rtol=1e-13,
            atol=0,
        )
    reduction = "tiled" if mode == "optimized" else "serial"
    backend = "cuda" if device == "cuda:0" else "cpu"
    assert _observed(run) == {
        "dilution.decay",
        f"loss.statistical.{survival}",
        f"loss.statistical.sink.{reduction}.{backend}",
    }
    assert "Persily1988AirExchange" in run.cite().data()["works"]
    assert ("NVIDIAWarpTiles" in run.cite().data()["works"]) == (
        mode == "optimized"
    )


@pytest.mark.warp
@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_statistical_wall_geometry(device, mode):
    """A cylinder uses a box kernel. Electric terms need separate evidence."""
    import warp as wp

    from particula.gpu.statistical_loss import WarpStatisticalLoss

    gas = wp.array(np.ones((2, 1)), device=device)
    for strategy, geometry in zip(
        _wall_strategies(),
        [
            "spherical",
            "rectangular",
            None,
            None,
            None,
            "cylindrical",
            None,
            None,
            None,
        ],
        strict=True,
    ):
        owner = WarpStatisticalLoss(
            _population(), device=device, algorithm_mode=mode
        )
        process = WallLoss(strategy, algorithm_mode=mode)
        with citations.collect() as run:
            sink = owner.step(process, 290.0, 1e5, 200.0, gas_concentration=gas)
            wp.synchronize_device(device)
        assert sink["number"][0] > 0
        scopes = _observed(run)
        assert {s for s in scopes if s.startswith("wall.")} == (
            {f"wall.{geometry}"} if geometry else set()
        )
        assert "dilution.decay" not in scopes
        assert ("NVIDIAWarpTiles" in run.cite().data()["works"]) == (
            mode == "optimized"
        )


@pytest.mark.warp
def test_rejected_and_empty_steps(device):
    """Ignore invalid forcing, no-ops and padding left after extinction."""
    import warp as wp

    from particula.gpu.statistical_loss import WarpStatisticalLoss

    gas = wp.array(np.ones((2, 1)), device=device)
    owner = WarpStatisticalLoss(_population(), device=device)
    process = Dilution(DilutionStrategy(1.0))
    with citations.collect() as rejected:
        with pytest.raises(ValueError, match="temperature"):
            owner.step(process, -1.0, 1e5, 1.0, gas_concentration=gas)
        owner.step(process, 290.0, 1e5, 0.0, gas_concentration=gas)
        owner.step(
            Dilution(DilutionStrategy(0.0)),
            290.0,
            1e5,
            1.0,
            gas_concentration=gas,
        )
    assert not rejected.cite().snapshots()
    with citations.collect() as retired:
        owner.step(process, 290.0, 1e5, 1000.0, gas_concentration=gas)
        wp.synchronize_device(device)
    assert "NVIDIAWarpTiles" in retired.cite().data()["works"]
    with citations.collect() as empty:
        owner.step(process, 290.0, 1e5, 1.0, gas_concentration=gas)
        wp.synchronize_device(device)
    assert _observed(empty) == {"dilution.decay"}


def test_explicit_fallback_uses_only_the_cpu_calculation():
    """Run a real CPU decay through the existing pre-upload fallback."""

    class Decay:
        def execute(self, aerosol, time_step, sub_steps):
            aerosol.gas.concentration[:] = get_dilution_step(
                0.0005, aerosol.gas.concentration, time_step
            )
            return aerosol

    aerosol = _build_test_aerosol(_population())
    aerosol.gas.concentration[:] = 1e-6
    rejected = _reject_availability()
    gpu = RecordingGPUAdapter(ForbiddenSeams())
    context = _context(
        rejected.matrix, rejected.request, CPUExecutionAdapter(Decay()), gpu
    )
    with citations.collect() as run:
        dispatch_cpu_fallback(
            FallbackRequest(
                rejected.request,
                rejected.error,
                context,
                CPUExecutionState(aerosol, 200.0, 1),
                FallbackPolicy.CPU,
                FallbackBoundary.PRE_UPLOAD,
                CPUStateAuthority.CPU_AUTHORITATIVE,
            )
        )
    np.testing.assert_allclose(
        aerosol.gas.concentration, 1e-6 * np.exp(-0.1), rtol=1e-14, atol=0
    )
    assert gpu.calls == 0
    assert _observed(run) == {"dilution.decay"}
    assert "NVIDIAWarpTiles" not in run.cite().data()["works"]


@pytest.mark.warp
@pytest.mark.parametrize("survival", ["expected", "binomial"])
def test_particle_only_dilution(device, survival):
    """A stochastic draw alone does not give deterministic concentration."""
    import warp as wp

    from particula.gpu.statistical_loss import WarpStatisticalLoss

    owner = WarpStatisticalLoss(_population(integer=True), device=device)
    # The existing overlap check requires an address even for zero columns.
    storage = wp.empty((2, 1), dtype=wp.float64, device=device)
    gas = wp.array(
        ptr=storage.ptr, shape=(2, 0), dtype=wp.float64, device=device
    )
    process = Dilution(DilutionStrategy(0.1), statistical_survival=survival)
    with citations.collect() as run:
        sink = owner.step(process, 290.0, 1e5, 10.0, gas_concentration=gas)
        wp.synchronize_device(device)
    assert sink["number"][0] > 0
    assert ("dilution.decay" in _observed(run)) == (survival == "expected")


@pytest.mark.warp
def test_prepared_capture_requires_a_new_step(device):
    """A restored sink does not stand for new execution."""
    import warp as wp

    aerosol = _build_test_aerosol(_population())
    process = Dilution(DilutionStrategy(0.1))
    with process.prepare(aerosol, device=device, time_step=1) as owner:
        owner.step()
        saved = owner.checkpoint()
    with citations.collect() as restored:
        with process.resume(saved) as resumed:
            resumed.snapshot()
            with citations.collect() as advanced:
                resumed.step()
                wp.synchronize_device(device)
            assert resumed.process_diagnostics()["number"][0] > 0
    assert not restored.cite().snapshots()
    assert "NVIDIAWarpTiles" in advanced.cite().data()["works"]
