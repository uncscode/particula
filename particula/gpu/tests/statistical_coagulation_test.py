"""Cross-check resident statistical coagulation against the native event law."""

import numpy as np
import pytest

from particula.dynamics import BrownianCoagulationStrategy, Coagulation
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_singleton_fixture,
)

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp

from particula.gpu.statistical_coagulation import (  # noqa: E402
    StatisticalCoagulationEventBudgetError,
    WarpStatisticalCoagulation,
)


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request):
    """Run native comparisons on Warp CPU and physical CUDA when available."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


def _population(count):
    """Build wet charged parents and one empty box with independent streams."""
    source = _make_singleton_fixture()
    source.population[0, :2] = count
    source.volume[0] = 2e-14
    return _fit_test_population(source, capacity=2, buffer_capacity=1)


@pytest.mark.parametrize("count", [(12, 8), (8.25, 5.75)])
def test_multiple_generations_match_native_tickets(device, count):
    """Compare per-member masses, charge groups, multiplicities and clocks."""
    particles = _population(count)
    reference = _build_test_aerosol(particles.copy())
    process = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    carrier = WarpStatisticalCoagulation(
        particles,
        device=device,
        max_pair_evaluations=512,
    )
    environment = reference.environment
    for _ in range(8):
        process.execute(reference, time_step=0.5)
        carrier.step(environment.temperature, environment.pressure, 0.5)
        current = carrier.to_cpu()
        for original, observed in zip(
            reference.particles.boxes, current.boxes, strict=True
        ):
            np.testing.assert_array_equal(original.rng, observed.rng)
            assert original.clock == observed.clock
        np.testing.assert_allclose(
            current.species_mass_inventory,
            particles.species_mass_inventory,
            rtol=1e-13,
            atol=0,
        )
        np.testing.assert_allclose(
            current.charge_inventory, particles.charge_inventory, atol=1e-13
        )
        np.testing.assert_allclose(
            current.water_mass_inventory,
            particles.water_mass_inventory,
            rtol=1e-13,
            atol=0,
        )
        sizes = np.geomspace(1e-8, 1e-6, 75)
        fractions = np.linspace(0, 1, 21)
        expected = reference.particles.get_distributions(0, sizes, fractions)
        observed = current.get_distributions(0, sizes, fractions)
        for key, values in expected.items():
            np.testing.assert_allclose(
                observed[key], values, rtol=2e-13, atol=0, err_msg=key
            )
    assert sum(count) - current.population.sum() > 3.0
    assert current.boxes[1].rng[1] == 0


def test_staged_failure_preserves_parent_and_restart(device):
    """Check atomic rollback across boxes, budget errors and checkpoint checks."""
    particles = _population((12, 8))
    owner = WarpStatisticalCoagulation(
        particles, device=device, max_events=1, max_pair_evaluations=64
    )
    initial = owner.checkpoint_state()
    for error, forces, duration in (
        (StatisticalCoagulationEventBudgetError, [290.0, 290.0], 10000.0),
        (ValueError, [290.0, -1.0], 1e-4),
    ):
        with pytest.raises(error):
            owner.step(forces, 1e5, duration)
        for key, value in owner.checkpoint_state().items():
            np.testing.assert_array_equal(value, initial[key])
    with pytest.raises(MemoryError):
        owner.validate_checkpoint_state(initial, max_workspace_bytes=32)
    invalid = dict(initial, count=initial["count"].copy())
    invalid["count"][0, 0] *= 0.5
    with pytest.raises(ValueError, match="lineage|inventory"):
        owner.validate_checkpoint_state(invalid)
    assert owner.total_propensity(290.0, 1e5)[1] == 0.0


def test_fractional_tail_and_device_limit(device):
    """A subunit parcel has no finite-population pair and spends no tickets."""
    particles = _population((0.25, 0.5))
    owner = WarpStatisticalCoagulation(
        particles, device=device, max_pair_evaluations=3
    )
    np.testing.assert_array_equal(owner.total_propensity(290.0, 1e5), 0)
    owner.step(290.0, 1e5, 1e6)
    np.testing.assert_array_equal(owner.last_events, 0)
    for original, after in zip(
        particles.boxes, owner.to_cpu().boxes, strict=True
    ):
        np.testing.assert_array_equal(original.rng, after.rng)
    with pytest.raises(OverflowError, match="pair budget"):
        WarpStatisticalCoagulation(
            particles, device=device, max_pair_evaluations=2
        )


def test_refined_flank_total_rate_and_daughter_shape(device):
    """Shared-group finite-count correction survives splitting and collisions."""
    from particula.dynamics.coagulation.statistical_coagulation import (
        StatisticalCoagulationLayout,
        _get_pair_race,
    )
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    particles = _one_flank()
    particles.volume[:] = 1.0e-14
    particles.boxes[0].weight[:] = 9.25
    process = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_flank_intervals=8,
        statistical_max_pair_evaluations=512,
    )
    carrier = WarpStatisticalCoagulation(
        particles,
        device=device,
        flank_intervals=8,
        max_pair_evaluations=512,
    )
    layout = StatisticalCoagulationLayout.from_particles(
        particles, flank_intervals=8
    )
    _, _, _, hazard = _get_pair_race(
        process.coagulation_strategy,
        layout.box_arrays(0),
        np.r_[particles.density, 1000.0],
        290.0,
        1e5,
        particles.volume[0],
        512,
    )
    np.testing.assert_allclose(
        carrier.total_propensity(290.0, 1e5), hazard.sum(), rtol=2e-12, atol=0
    )
    reference = _build_test_aerosol(particles.copy())
    process.execute(reference, 3.0)
    carrier.step(290.0, 1e5, 3.0)
    snapshot = carrier.to_cpu()
    assert carrier.last_events[0] >= 2
    np.testing.assert_array_equal(
        snapshot.boxes[0].rng, reference.particles.boxes[0].rng
    )
    sizes = np.geomspace(1e-8, 1e-5, 101)
    fractions = np.linspace(0, 1, 21)
    expected = reference.particles.get_distributions(0, sizes, fractions)
    for key, values in snapshot.get_distributions(0, sizes, fractions).items():
        np.testing.assert_allclose(
            values, expected[key], rtol=3e-13, atol=0, err_msg=key
        )


def test_unrepresentable_clock_counter_and_charge_preserve_state(device):
    """Extreme continuation values fail without committing an event or ticket."""
    tests = (
        ("clock", 1e20, ValueError),
        ("counter", np.iinfo(np.uint64).max, OverflowError),
        ("charge", np.iinfo(np.int64).max, OverflowError),
    )
    for field, value, failure in tests:
        particles = _population((2, 0))
        box = particles.boxes[0]
        if field == "clock":
            box.clock = value
        elif field == "counter":
            box.rng[1] = value
        else:
            box.packet["charge"][:] = value
        owner = WarpStatisticalCoagulation(
            particles, device=device, max_pair_evaluations=8
        )
        before = owner.checkpoint_state()
        with pytest.raises(failure, match=field):
            owner.step(290.0, 1e5, 3000.0)
        for key, original in before.items():
            np.testing.assert_array_equal(
                original, owner.checkpoint_state()[key]
            )
