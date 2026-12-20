"""Qualify size-first Brownian sampling on resident Warp CPU and CUDA."""

import numpy as np
import pytest

from particula.dynamics import BrownianCoagulationStrategy, Coagulation
from particula.gpu.tests.statistical_coagulation_test import (
    _population,
)
from particula.particles.tests.statistical_condensation_shape_test import (
    _one_flank,
)
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
)

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp

from particula.gpu.statistical_coagulation import (  # noqa: E402
    WarpStatisticalCoagulation,
)


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request):
    """Exercise both Warp paths, skipping only absent physical hardware."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


def _compare_ledger(first, second):
    """Require every restart field to preserve dtype, shape and current bits."""
    assert first.keys() == second.keys()
    for key in first:
        np.testing.assert_array_equal(first[key], second[key], err_msg=key)


def test_resident_size_first_common_tickets_and_restart(device):
    """Compare mixed-charge fractional cohorts and daughters to native paths."""
    particles = _population((11.75, 7.25))
    reference = _build_test_aerosol(particles.copy())
    process = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_sampler="size_first",
    )
    arguments = dict(
        device=device,
        sampler="size_first",
        max_events=40,
        max_pair_evaluations=1000,
    )
    owner = WarpStatisticalCoagulation(particles, **arguments)
    exact = owner.total_propensity(290.0, 1e5)
    upper = owner.proposal_rate(290.0, 1e5)
    assert upper[0] >= exact[0] > 0
    assert upper[1] == exact[1] == 0
    restored = None
    for index in range(4):
        process.execute(reference, 1.0)
        owner.step(290.0, 1e5, 1.0)
        if index == 0:
            restored = WarpStatisticalCoagulation.from_checkpoint_state(
                owner.checkpoint_state(), device=device
            )
        else:
            restored.step(290.0, 1e5, 1.0)
            _compare_ledger(
                owner.checkpoint_state(), restored.checkpoint_state()
            )
        actual = owner.to_cpu()
        for current, expected in zip(
            actual.boxes, reference.particles.boxes, strict=True
        ):
            np.testing.assert_array_equal(current.rng, expected.rng)
        # Slot counts may be regrouped. Extensive fields already have
        # one value per box (and dry species) and must retain those axes.
        np.testing.assert_allclose(
            actual.population.sum(axis=1),
            reference.particles.population.sum(axis=1),
            rtol=2e-13,
            atol=0,
        )
        for name in (
            "species_mass_inventory",
            "water_mass_inventory",
            "charge_inventory",
        ):
            np.testing.assert_allclose(
                getattr(actual, name),
                getattr(reference.particles, name),
                rtol=2e-13,
                atol=0,
            )
        sizes = np.geomspace(2e-8, 1e-6, 87)
        fractions = np.linspace(0.0, 1.0, 35)
        expected = reference.particles.get_distributions(0, sizes, fractions)
        for key, values in actual.get_distributions(
            0, sizes, fractions
        ).items():
            np.testing.assert_allclose(
                values, expected[key], rtol=2e-13, atol=0, err_msg=key
            )
    assert actual.population.sum() < particles.population.sum() - 4


def test_refinement_crosses_exact_work_limit_and_rolls_back(device):
    """Process many flanks with a linear ledger and a small proposal budget."""
    fit = _one_flank()
    fit.boxes[0].weight[:] = 80
    fit.volume[:] = 1e-12
    carrier = WarpStatisticalCoagulation(
        fit,
        device=device,
        sampler="size_first",
        flank_intervals=256,
        max_events=8,
        max_pair_evaluations=32,
    )
    with pytest.raises(OverflowError, match="pair"):
        carrier.total_propensity(290.0, 1e5)
    rate = carrier.proposal_rate(290.0, 1e5)[0]
    assert rate > 0.0
    carrier.step(290.0, 1e5, 3.0 / rate)
    assert carrier.checkpoint_state()["counter"][0] > 1
    np.testing.assert_allclose(
        carrier.to_cpu().species_mass_inventory,
        fit.species_mass_inventory,
        rtol=1e-13,
        atol=0,
    )
    before = carrier.checkpoint_state()
    with pytest.raises(OverflowError, match="budget"):
        carrier.step(290.0, 1e5, 1.0e9)
    _compare_ledger(before, carrier.checkpoint_state())


def test_rejected_size_candidates_exhaust_proposal_budget(device):
    """Bounds count null collisions at subunit weight and preserve every byte."""
    fit = _one_flank()
    fit.boxes[0].weight[:] = 1.0000000001
    owner = WarpStatisticalCoagulation(
        fit,
        device=device,
        sampler="size_first",
        flank_intervals=16,
        max_pair_evaluations=1,
    )
    before = owner.checkpoint_state()
    with pytest.raises(OverflowError, match="proposal budget"):
        owner.step(290.0, 1e5, 100.0 / owner.proposal_rate(290.0, 1e5)[0])
    _compare_ledger(before, owner.checkpoint_state())


def test_device_slots_grow_across_individually_legal_steps(device):
    """Many bounded steps can accumulate more live daughters than one budget."""
    fit = _population((400, 600))
    owner = WarpStatisticalCoagulation(
        fit,
        device=device,
        sampler="size_first",
        max_events=4,
        max_pair_evaluations=256,
    )
    dt = 0.35 / owner.total_propensity(290.0, 1e5)[0]
    for _ in range(40):
        owner.step(290.0, 1e5, dt)
    saved = owner.checkpoint_state()
    assert np.count_nonzero(saved["count"][0]) > 2 + owner.max_events
    restored = WarpStatisticalCoagulation.from_checkpoint_state(
        saved, device=device
    )
    for _ in range(3):
        restored.step(290.0, 1e5, dt)
        owner.step(290.0, 1e5, dt)
    _compare_ledger(owner.checkpoint_state(), restored.checkpoint_state())
    with pytest.raises(MemoryError):
        owner.validate_checkpoint_state(saved, max_workspace_bytes=4000)
    with pytest.raises(ValueError, match="capacity"):
        owner.validate_checkpoint_state(
            dict(saved, count=saved["count"][:, :1])
        )


@pytest.mark.parametrize("sampler", ("full_pairs", "size_first"))
def test_zero_step_clears_events_only(device, sampler):
    """An empty interval reports zero events without consuming state or RNG."""
    owner = WarpStatisticalCoagulation(
        _population((15, 20)),
        device=device,
        sampler=sampler,
        max_pair_evaluations=512,
    )
    owner.step(290.0, 1e5, 10.0)
    assert owner.last_events[0] > 0
    before = owner.checkpoint_state()
    owner.step(290.0, 1e5, 0.0)
    before["last_events"].fill(0)
    _compare_ledger(before, owner.checkpoint_state())


@pytest.mark.parametrize("scale", (1e160, 1e200))
def test_large_count_and_volume_preserve_rate(device, scale):
    """Number-density scaling must precede overflow of a pair-count product."""
    fit = _one_flank()
    fit.boxes[0].weight[:] = 4.0
    fit.volume[:] = 1.0
    base = WarpStatisticalCoagulation(
        fit, device=device, sampler="size_first", max_pair_evaluations=16
    )
    # K * N * (N-1)/(2V) for four same-cohort members gives 6K.
    kernel = base.total_propensity(290.0, 1e5)[0] / 6
    fit.boxes[0].weight[:] = scale
    fit.volume[:] = scale
    owner = WarpStatisticalCoagulation(
        fit, device=device, sampler="size_first", max_pair_evaluations=16
    )
    expected = kernel * scale
    np.testing.assert_allclose(
        owner.total_propensity(290.0, 1e5), [expected / 2], rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        owner.proposal_rate(290.0, 1e5), [expected], rtol=1e-12, atol=0
    )
    # Sampling the first genuine collision must reach the physical debit check.
    start = owner.checkpoint_state()
    with pytest.raises(FloatingPointError, match="precision"):
        owner.step(290.0, 1e5, 100.0 / expected)
    _compare_ledger(start, owner.checkpoint_state())


def test_rate_queries_do_not_alias_cached_buffer_and_empty_box_completes(
    device,
):
    """Consecutive rate queries return detached arrays and empty boxes finish."""
    owner = WarpStatisticalCoagulation(
        _population((11.75, 7.25)),
        device=device,
        sampler="size_first",
        algorithm_mode="optimized",
    )
    exact = owner.total_propensity(290.0, 1e5)
    expected = exact.copy()
    upper = owner.proposal_rate(290.0, 1e5)
    assert not np.shares_memory(exact, upper)
    np.testing.assert_array_equal(exact, expected)
    assert upper[0] > exact[0] > 0.0

    empty = _population((0.25, 0.5))
    empty_owner = WarpStatisticalCoagulation(
        empty, device=device, sampler="size_first", algorithm_mode="optimized"
    )
    empty_owner.step(290.0, 1e5, 1.0)
    np.testing.assert_array_equal(empty_owner.last_events, [0, 0])
