"""Qualify resident survival, conservation, RNG and restart on physical CUDA."""

import numpy as np
import pytest

from particula.dynamics import Dilution, DilutionStrategy, WallLoss
from particula.dynamics.tests.statistical_loss_test import (
    _assert_budget,
    _inventories,
    _population,
    _wall_strategies,
)
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_resolved_population,
)

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp

from particula.gpu.statistical_loss import WarpStatisticalLoss  # noqa: E402


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request):
    """Exercise both Warp backends without substituting a CPU for CUDA."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


@pytest.mark.parametrize("strategy", (None, *_wall_strategies()))
@pytest.mark.parametrize("mode", ("expected", "binomial"))
def test_resident_survival_common_reference_and_checkpoint(
    device, strategy, mode
):
    """Compare successive wet, charged survivor and sink states with native CPU."""
    reference = _build_test_aerosol(_population(integer=mode == "binomial"))
    reference.gas.concentration[:] = [[1e-6], [2e-7]]
    initial = _inventories(reference)
    owner = WarpStatisticalLoss(reference.particles, device=device)
    process = (
        Dilution(DilutionStrategy(0.0005), statistical_survival=mode)
        if strategy is None
        else WallLoss(strategy, statistical_survival=mode)
    )
    gas = wp.array(reference.gas.concentration.copy(), device=device)
    restored = None
    for step in range(2):
        process.execute(reference, 200.0)
        actual = owner.step(process, 290.0, 1e5, 200.0, gas_concentration=gas)
        snapshot = owner.to_cpu()
        # Compare losses so that high survival cannot hide a rate error.
        tolerance = 2e-11
        initial_count = _population(integer=mode == "binomial").population
        np.testing.assert_allclose(
            initial_count - snapshot.population,
            initial_count - reference.particles.population,
            rtol=tolerance,
            atol=0,
        )
        np.testing.assert_allclose(
            gas.numpy(), reference.gas.concentration, rtol=1e-13, atol=0
        )
        for name, expected in process.last_statistical_sink.items():
            # Signed charge loss can cancel between opposing charge cohorts.
            atol = 0.0
            if name == "charge":
                charge = (
                    _population(integer=mode == "binomial")
                    .boxes[0]
                    .packet["charge"]
                )
                atol = (
                    tolerance
                    * float(np.abs(charge).max())
                    * actual["number"].max()
                )
            np.testing.assert_allclose(
                actual[name], expected, rtol=tolerance, atol=atol
            )
        np.testing.assert_array_equal(
            snapshot.boxes[0].rng, reference.particles.boxes[0].rng
        )
        if step == 0:
            observed = _build_test_aerosol(snapshot)
            observed.gas.concentration[:] = gas.numpy()
            _assert_budget(initial, _inventories(observed), actual)
            restored = WarpStatisticalLoss.from_checkpoint_state(
                owner.checkpoint_state(), device=device
            )
            repeat_gas = wp.clone(gas)
        else:
            restored.step(
                process, 290.0, 1e5, 200.0, gas_concentration=repeat_gas
            )
            for key, value in owner.checkpoint_state().items():
                np.testing.assert_array_equal(
                    value, restored.checkpoint_state()[key]
                )
            np.testing.assert_array_equal(repeat_gas.numpy(), gas.numpy())


@pytest.mark.parametrize("mode", ("optimized", "reference"))
@pytest.mark.parametrize("rate, duration", [(0.2, 1.0), (0.0, 1.0), (0.2, 0.0)])
def test_dilution_without_gases(device, mode, rate, duration):
    """A zero-column gas matrix leaves particle dilution active in each box."""
    counts = np.array([50.0, 20.0])
    charges = np.array([-1.0, 2.0])
    source = _make_resolved_population(
        np.full((2, 1, 3), 5e-19),
        counts[:, None],
        charges[:, None],
        [0.25, 4.0],
    )
    particles = _fit_test_population(source, capacity=1, buffer_capacity=0)
    owner = WarpStatisticalLoss(particles, device=device, algorithm_mode=mode)
    process = Dilution(DilutionStrategy(rate), algorithm_mode=mode)
    gas = wp.zeros((2, 0), dtype=wp.float64, device=device)
    sink = owner.step(
        process, 298.15, 101325.0, duration, gas_concentration=gas
    )

    removed = counts * -np.expm1(-rate * duration)
    assert sink["gas_mass"].shape == (2, 0)
    np.testing.assert_allclose(sink["number"], removed, rtol=1e-13, atol=0)
    np.testing.assert_allclose(
        sink["dry_species_mass"],
        removed[:, None] * source.masses[:, 0, :2],
        rtol=1e-13,
        atol=0,
    )
    np.testing.assert_allclose(
        sink["water_mass"], removed * 5e-19, rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(
        sink["charge"], charges * removed, rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(
        owner.to_cpu().population.sum(axis=1),
        counts - removed,
        rtol=1e-13,
        atol=0,
    )


@pytest.mark.parametrize("mode", ("optimized", "reference"))
@pytest.mark.parametrize("field", ("temperature", "pressure"))
def test_dilution_rejects_gas_forcing_alias(device, mode, field):
    """Reject overlap with either forcing field before any dilution."""
    owner = WarpStatisticalLoss(
        _population(), device=device, algorithm_mode=mode
    )
    process = Dilution(DilutionStrategy(0.2), algorithm_mode=mode)
    initial = owner.checkpoint_state()
    forcing = dict(temperature=298.15, pressure=101325.0)
    values = np.full((2, 1), forcing[field])
    gas = wp.array(values.copy(), device=device)
    forcing[field] = gas.reshape((2,))
    with pytest.raises(ValueError, match="aliases parcel forcing"):
        owner.step(process, **forcing, time_step=1.0, gas_concentration=gas)
    np.testing.assert_array_equal(gas.numpy(), values)
    for key, value in owner.checkpoint_state().items():
        np.testing.assert_array_equal(value, initial[key])


def test_rejected_device_step_and_complete_retirement(device):
    """Reject invalid forcing and fractional binomial weights transactionally."""
    owner = WarpStatisticalLoss(_population(), device=device)
    gas = wp.array(np.ones((2, 2)), device=device)
    initial = owner.checkpoint_state()
    process = Dilution(DilutionStrategy(1.0), statistical_survival="binomial")
    with pytest.raises(ValueError, match="integral"):
        owner.step(process, 290.0, 1e5, 1.0, gas_concentration=gas)
    with pytest.raises(ValueError, match="temperature"):
        owner.step(
            Dilution(DilutionStrategy(1.0)),
            [290.0, -1.0],
            1e5,
            1.0,
            gas_concentration=gas,
        )
    for key, value in owner.checkpoint_state().items():
        np.testing.assert_array_equal(value, initial[key])
    np.testing.assert_array_equal(gas.numpy(), 1)
    sink = owner.step(
        Dilution(DilutionStrategy(1.0)),
        290.0,
        1e5,
        100000.0,
        gas_concentration=gas,
    )
    assert sink["number"][0] == 3.75
    assert not gas.numpy().any()
    assert len(owner.to_cpu().boxes[0].row_ids) == 0


def test_representable_tiny_survivors_and_capped_binomial_work(device):
    """Check absolute survival and transactional rare-event limits on device."""
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    fit = _one_flank()
    fit.boxes[0].weight[:] = 2**40
    owner = WarpStatisticalLoss(fit, device=device)
    gas = wp.array(np.full((1, 1), 1e100), device=device)
    initial = owner.checkpoint_state()
    process = Dilution(DilutionStrategy(1.0), statistical_survival="binomial")
    with pytest.raises(ValueError, match="work limit"):
        owner.step(process, 290, 1e5, 0.7, gas_concentration=gas)
    for key, value in owner.checkpoint_state().items():
        np.testing.assert_array_equal(value, initial[key])
    np.testing.assert_array_equal(gas.numpy(), 1e100)
    fit.boxes[0].weight[:] = 1e100
    owner = WarpStatisticalLoss(fit, device=device)
    owner.step(
        Dilution(DilutionStrategy(1.0)), 290, 1e5, 750, gas_concentration=gas
    )
    expected = float(np.longdouble(1e100) * np.exp(np.longdouble(-750)))
    np.testing.assert_allclose(
        owner.to_cpu().population.sum(), expected, rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(gas.numpy(), expected, rtol=1e-13, atol=0)


def test_physical_member_binomial_ensemble(device):
    """Compare resident survivor moments with independent member statistics."""
    from particula.gpu.kernels import _statistical_loss as kernels

    size, population, survival = 1024, 40, 0.53
    count = wp.array(np.full((size, 1), float(population)), device=device)
    depth = wp.array(np.full((size, 1), -np.log(survival)), device=device)
    keys = wp.array(
        np.random.SeedSequence(821).generate_state(size, dtype=np.uint64),
        device=device,
    )
    starts = wp.zeros((size, 1), dtype=wp.uint64, device=device)
    status = wp.zeros(size, dtype=wp.int32, device=device)
    result = wp.empty_like(count)
    wp.launch(
        kernels.apply_survival,
        count.shape,
        inputs=[count, depth, keys, starts, 1, status, result],
        device=device,
    )
    assert not status.numpy().any()
    samples = result.numpy()
    variance = population * survival * (1 - survival)
    assert abs(samples.mean() - population * survival) < 5 * np.sqrt(
        variance / size
    )
    assert abs(samples.var(ddof=1) - variance) < 5 * variance * np.sqrt(
        2 / (size - 1)
    )


@pytest.mark.parametrize("depth", [706.0, 708.0, 744.0, 745.0, 746.0])
def test_subnormal_expected_survival_rounding(device, depth):
    """Accept normal endpoints and complete extinction, reject subnormal packets."""
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    owner = WarpStatisticalLoss(_one_flank(), device=device)
    gas = wp.array(np.ones((1, 1)), device=device)
    expected = float(np.exp(-np.longdouble(depth)))
    if expected and expected / 3 < np.finfo(float).tiny:
        checkpoint = owner.checkpoint_state()
        with pytest.raises(ValueError, match="MIN_POSITIVE_COUNT"):
            owner.step(
                Dilution(DilutionStrategy(1)),
                290,
                1e5,
                depth,
                gas_concentration=gas,
            )
        for key, value in owner.checkpoint_state().items():
            np.testing.assert_array_equal(value, checkpoint[key])
        np.testing.assert_array_equal(gas.numpy(), [[1.0]])
        return
    owner.step(
        Dilution(DilutionStrategy(1)), 290, 1e5, depth, gas_concentration=gas
    )
    np.testing.assert_allclose(
        owner.checkpoint_state()["count"], expected, atol=0, rtol=1e-13
    )
    np.testing.assert_allclose(
        owner.to_cpu().population.sum(), expected, atol=0, rtol=1e-13
    )
    np.testing.assert_allclose(gas.numpy(), expected, atol=0, rtol=1e-13)


@pytest.mark.parametrize("depth", [744.0, 745.0, 746.0])
def test_diluted_gas_keeps_subnormal_precision(device, depth):
    """Gas can reach the float64 floor while particle counts remain normal."""
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    fit = _one_flank()
    fit.boxes[0].weight[:] = 1e100
    owner = WarpStatisticalLoss(fit, device=device)
    gas = wp.array(np.ones((1, 1)), device=device)
    owner.step(
        Dilution(DilutionStrategy(1)), 290, 1e5, depth, gas_concentration=gas
    )
    expected = np.exp(-np.longdouble(depth))
    np.testing.assert_array_equal(gas.numpy(), float(expected))
    np.testing.assert_allclose(
        owner.to_cpu().population.sum(),
        float(1e100 * expected),
        rtol=1e-13,
        atol=0,
    )


def test_expected_dilution_overflow_depth_matches_reference(device):
    """Positive overflow of k * dt maps to complete removal in both modes."""
    results = {}
    for mode in ("reference", "optimized"):
        owner = WarpStatisticalLoss(
            _population(), device=device, algorithm_mode=mode
        )
        process = Dilution(
            DilutionStrategy(1e308),
            algorithm_mode=mode,
            statistical_survival="expected",
        )
        gas = wp.array(np.ones((2, 2)), device=device)
        results[mode] = owner.step(
            process, 290.0, 1e5, 2.0, gas_concentration=gas
        )["number"]
    np.testing.assert_array_equal(results["optimized"], results["reference"])
    np.testing.assert_array_equal(results["optimized"], [3.75, 0.0])
