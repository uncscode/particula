"""Check selected loss equations and the implementation that returned a sink."""

import numpy as np
import pytest

from particula import citations
from particula.dynamics import (
    CylindricalWallLossStrategy,
    Dilution,
    DilutionStrategy,
    RectangularWallLossStrategy,
    SphericalWallLossStrategy,
    WallLoss,
)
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

_NEUTRAL_GEOMETRY = {
    SphericalWallLossStrategy: "spherical",
    RectangularWallLossStrategy: "rectangular",
    CylindricalWallLossStrategy: "cylindrical",
}


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request):
    """Keep Warp CPU and actual CUDA evidence separate."""
    wp = pytest.importorskip("warp")
    if request.param == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


def _sink_scope(mode, device):
    if device == "cpu":
        return "loss.statistical.sink." + (
            "optimized.cpu" if mode == "optimized" else "serial.cpu"
        )
    return "loss.statistical.sink." + (
        "tiled.cuda" if mode == "optimized" else "serial.cuda"
    )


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
    native = _build_test_aerosol(fit.copy())
    native.gas.concentration[:] = initial
    with citations.collect() as native_run:
        process.execute(native, 200.0)
    # Revisit this and the fallback control if native capture is enrolled.
    assert not native_run.cite().snapshots()
    np.testing.assert_allclose(
        native.gas.concentration, expected, rtol=1e-13, atol=0
    )
    with citations.collect() as setup:
        owner = WarpStatisticalLoss(fit, device=device, algorithm_mode=mode)
        gas = wp.array(initial.copy(), device=device)
    assert not setup.cite().snapshots()
    with citations.collect() as run:
        sink = owner.step(process, 290.0, 1e5, 200.0, gas_concentration=gas)
        wp.synchronize_device(device)
    control = WarpStatisticalLoss(fit, device=device, algorithm_mode=mode)
    control_gas = wp.array(initial.copy(), device=device)
    unobserved = control.step(
        process, 290.0, 1e5, 200.0, gas_concentration=control_gas
    )
    wp.synchronize_device(device)
    np.testing.assert_array_equal(control_gas.numpy(), gas.numpy())
    for field, amounts in sink.items():
        np.testing.assert_array_equal(amounts, unobserved[field])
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
    np.testing.assert_allclose(
        owner.to_cpu().population,
        native.particles.population,
        rtol=1e-13,
        atol=0,
    )
    np.testing.assert_allclose(
        sink["number"],
        process.last_statistical_sink["number"],
        rtol=1e-13,
        atol=0,
    )
    assert _observed(run) == {
        "dilution.decay",
        f"loss.statistical.{survival}",
        _sink_scope(mode, device),
    }
    assert "Persily1988AirExchange" in run.cite().data()["works"]
    assert ("NVIDIAWarpTiles" in run.cite().data()["works"]) == (
        mode == "optimized" and device == "cuda:0"
    )


@pytest.mark.warp
@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("survival", ["expected", "binomial"])
def test_statistical_wall_geometry(device, mode, survival):
    """A cylinder uses a box kernel. Electric terms need separate evidence."""
    import warp as wp

    from particula.gpu.statistical_loss import WarpStatisticalLoss

    gas = wp.array(np.ones((2, 1)), device=device)
    for strategy in _wall_strategies():
        geometry = _NEUTRAL_GEOMETRY.get(type(strategy))
        owner = WarpStatisticalLoss(
            _population(integer=True), device=device, algorithm_mode=mode
        )
        process = WallLoss(
            strategy, algorithm_mode=mode, statistical_survival=survival
        )
        with citations.collect() as run:
            sink = owner.step(
                process, 290.0, 1e5, 2000.0, gas_concentration=gas
            )
            wp.synchronize_device(device)
        assert np.isfinite(sink["number"]).all()
        if survival == "expected" or geometry:
            assert sink["number"][0] > 0
        expected = {f"loss.statistical.{survival}", _sink_scope(mode, device)}
        if geometry:
            expected.add(f"wall.{geometry}")
        assert _observed(run) == expected
        works = run.cite().data()["works"]
        assert ("Crump1981Deposition" in works) == (geometry is not None)
        assert ("Crump1982Vessels" in works) == (geometry == "spherical")
        assert ("NVIDIAWarpTiles" in works) == (
            mode == "optimized" and device == "cuda:0"
        )


@pytest.mark.warp
@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_rejected_and_empty_steps(device, mode):
    """Ignore invalid forcing, no-ops and padding left after extinction."""
    import warp as wp

    from particula.gpu.statistical_loss import WarpStatisticalLoss

    gas = wp.array(np.ones((2, 1)), device=device)
    owner = WarpStatisticalLoss(
        _population(), device=device, algorithm_mode=mode
    )
    process = Dilution(DilutionStrategy(1.0), algorithm_mode=mode)
    with citations.collect() as rejected:
        with pytest.raises(ValueError, match="temperature"):
            owner.step(process, -1.0, 1e5, 1.0, gas_concentration=gas)
        owner.step(process, 290.0, 1e5, 0.0, gas_concentration=gas)
        owner.step(
            Dilution(DilutionStrategy(0.0), algorithm_mode=mode),
            290.0,
            1e5,
            1.0,
            gas_concentration=gas,
        )
    assert not rejected.cite().snapshots()
    with citations.collect() as retired:
        owner.step(process, 290.0, 1e5, 1000.0, gas_concentration=gas)
        wp.synchronize_device(device)
    assert _sink_scope(mode, device) in _observed(retired)
    with citations.collect() as empty:
        owner.step(process, 290.0, 1e5, 1.0, gas_concentration=gas)
        wp.synchronize_device(device)
    assert _observed(empty) == {"dilution.decay"}
    with citations.collect() as wall:
        owner.step(
            WallLoss(_wall_strategies()[0], algorithm_mode=mode),
            290.0,
            1e5,
            1.0,
            gas_concentration=gas,
        )
        wp.synchronize_device(device)
    assert not wall.cite().snapshots()


def test_explicit_fallback_uses_only_the_cpu_calculation():
    """Run a real CPU decay through the existing pre-upload fallback."""
    process = Dilution(DilutionStrategy(0.0005))
    aerosol = _build_test_aerosol(_population())
    aerosol.gas.concentration[:] = 1e-6
    rejected = _reject_availability()
    gpu = RecordingGPUAdapter(ForbiddenSeams())
    context = _context(
        rejected.matrix, rejected.request, CPUExecutionAdapter(process), gpu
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
    assert process.last_statistical_sink["number"][0] > 0
    # The native statistical owner does not enroll its internal decay.
    assert not run.cite().snapshots()


def _empty_gas(wp, device):
    # The existing overlap check requires an address even for zero columns.
    storage = wp.empty((2, 1), dtype=wp.float64, device=device)
    gas = wp.array(
        ptr=storage.ptr, shape=(2, 0), dtype=wp.float64, device=device
    )
    return storage, gas


@pytest.mark.warp
@pytest.mark.parametrize("survival", ["expected", "binomial"])
@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_particle_only_dilution(device, survival, mode):
    """A stochastic draw alone does not give deterministic concentration."""
    import warp as wp

    from particula.gpu.statistical_loss import WarpStatisticalLoss

    owner = WarpStatisticalLoss(
        _population(integer=True), device=device, algorithm_mode=mode
    )
    _storage, gas = _empty_gas(wp, device)
    process = Dilution(
        DilutionStrategy(0.1),
        statistical_survival=survival,
        algorithm_mode=mode,
    )
    with citations.collect() as run:
        sink = owner.step(process, 290.0, 1e5, 10.0, gas_concentration=gas)
        wp.synchronize_device(device)
    assert sink["number"][0] > 0
    expected = {f"loss.statistical.{survival}", _sink_scope(mode, device)}
    if survival == "expected":
        expected.add("dilution.decay")
    assert _observed(run) == expected


@pytest.mark.warp
def test_prepared_capture_requires_a_new_step(device):
    """A restored sink does not stand for new execution."""
    import warp as wp

    aerosol = _build_test_aerosol(_population())
    process = Dilution(DilutionStrategy(0.1))
    with citations.collect() as setup:
        prepared = process.prepare(aerosol, device=device, time_step=1)
    with prepared as owner:
        assert not setup.cite().snapshots()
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
    assert _sink_scope("optimized", device) in _observed(advanced)


@pytest.mark.warp
@pytest.mark.parametrize("survival", ["expected", "binomial"])
@pytest.mark.parametrize(
    "mode, temperature, pressure",
    [
        ("optimized", 1e-100, 1e300),  # Vanishing path in the fast sphere.
        ("optimized", 290.0, 1e-305),  # Overflowing Knudsen number.
        ("reference", 290.0, 1e-305),
    ],
)
def test_guarded_transport_omits_geometry(
    device, survival, mode, temperature, pressure
):
    """A transport guard can leave live particles with a zero wall rate."""
    import warp as wp

    from particula.gpu.statistical_loss import WarpStatisticalLoss

    fit = _population(integer=survival == "binomial")
    gas = wp.array(np.ones((2, 1)), device=device)
    for strategy in _wall_strategies():
        geometry = _NEUTRAL_GEOMETRY.get(type(strategy))
        if geometry is None or (pressure == 1e300 and geometry != "spherical"):
            continue
        owner = WarpStatisticalLoss(fit, device=device, algorithm_mode=mode)
        process = WallLoss(
            strategy, algorithm_mode=mode, statistical_survival=survival
        )
        with citations.collect() as run:
            sink = owner.step(
                process, temperature, pressure, 1.0, gas_concentration=gas
            )
            wp.synchronize_device(device)
        np.testing.assert_array_equal(sink["number"], 0.0)
        np.testing.assert_array_equal(owner.to_cpu().population, fit.population)
        assert _observed(run) == {
            f"loss.statistical.{survival}",
            _sink_scope(mode, device),
        }
        assert "Crump1981Deposition" not in run.cite().data()["works"]


@pytest.mark.warp
@pytest.mark.parametrize("with_gas", [False, True])
def test_zero_integrated_depth(device, with_gas):
    """At zero depth only gas applies the exponential in this update."""
    import warp as wp

    from particula.gpu.statistical_loss import WarpStatisticalLoss

    fit = _population()
    owner = WarpStatisticalLoss(fit, device=device)
    if with_gas:
        gas = wp.array(np.ones((2, 1)), device=device)
    else:
        _storage, gas = _empty_gas(wp, device)
    process = Dilution(DilutionStrategy(1e-300))
    with citations.collect() as run:
        sink = owner.step(process, 290.0, 1e5, 1e-30, gas_concentration=gas)
        wp.synchronize_device(device)
    np.testing.assert_array_equal(sink["number"], 0.0)
    np.testing.assert_array_equal(owner.to_cpu().population, fit.population)
    expected = {"loss.statistical.expected", _sink_scope("optimized", device)}
    if with_gas:
        expected.add("dilution.decay")
    assert _observed(run) == expected
