"""pytest tests for particle_resolved_method.py."""

import time

import numpy as np
import pytest

# fmt: off
from particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method import (  # noqa: E501  # pylint: disable=line-too-long
    _calculate_probabilities,
    _final_coagulation_state,
    _interpolate_kernel,
    get_particle_resolved_coagulation_step,
    get_particle_resolved_update_step,
)
from scipy.interpolate import RegularGridInterpolator

# fmt: on


def test_interpolate_kernel():
    """Test the interpolate_kernel function."""
    kernel = np.random.rand(10, 10)
    kernel_radius = np.linspace(0, 1, 10)
    interp_func = _interpolate_kernel(kernel, kernel_radius)
    assert isinstance(interp_func, RegularGridInterpolator)


def test_interpolate_kernel_out_of_bounds_returns_zero() -> None:
    """Out-of-bounds interpolation should return zero values."""
    kernel = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    kernel_radius = np.array([1.0, 2.0], dtype=np.float64)
    interp_func = _interpolate_kernel(kernel, kernel_radius)

    query_points = np.array(
        [
            [0.5, 1.5],
            [2.5, 1.5],
            [1.5, 2.5],
            [0.5, 2.5],
        ],
        dtype=np.float64,
    )
    values = interp_func(query_points)
    np.testing.assert_allclose(values, 0.0)


def test_calculate_probabilities():
    """Test the calculate_probabilities function."""
    kernel_values = np.array([1.0, 2.0], dtype=np.float64)
    time_step = 1.0
    events = 10
    tests = 5
    volume = 100.0
    probabilities = _calculate_probabilities(
        kernel_values, time_step, events, tests, volume
    )
    expected_probabilities = (
        kernel_values * time_step * events / (tests * volume)
    )
    np.testing.assert_array_almost_equal(probabilities, expected_probabilities)


def test_resolve_final_coagulation_state():
    """Test the resolve_final_coagulation_state function."""
    small_indices = np.array([0, 1, 2], dtype=np.int64)
    large_indices = np.array([2, 3, 4], dtype=np.int64)
    particle_radius = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    updated_small_indices, updated_large_indices = _final_coagulation_state(
        small_indices, large_indices, particle_radius
    )
    assert len(updated_small_indices) == len(small_indices)
    assert len(updated_large_indices) == len(large_indices)
    assert np.all(updated_large_indices >= updated_small_indices)


@pytest.mark.parametrize("seed", range(10))
def test_coagulation_remaps_match_ordered_substitutions(seed):
    """Repeated receivers, chains and cycles retain the sequential result."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 24, size=64)
    large = rng.integers(0, 24, size=64)
    radii = rng.uniform(1, 10, 24)
    expected = large.copy()
    overlapping = sorted(set(small) & set(large), key=radii.__getitem__)
    for particle in overlapping:
        row = list(small).index(particle)
        expected[expected == particle] = expected[row]

    actual_small, actual_large = _final_coagulation_state(small, large, radii)
    assert actual_small is small
    assert actual_large is large
    np.testing.assert_array_equal(actual_large, expected)


def test_resolve_final_coagulation_state_large():
    """Test the resolve_final_coagulation_state function with a
    large number of particles.
    """
    num_particles = 100_000
    small_indices = np.random.randint(
        0, num_particles, size=num_particles // 2, dtype=np.int64
    )
    large_indices = np.random.randint(
        0, num_particles, size=num_particles // 2, dtype=np.int64
    )
    particle_radius = np.random.uniform(1.0, 10.0, size=num_particles).astype(
        np.float64
    )

    # Introduce duplicate collisions
    small_indices[:10] = large_indices[:10]

    # Time the function
    start_time = time.time()
    updated_small_indices, updated_large_indices = _final_coagulation_state(
        small_indices, large_indices, particle_radius
    )
    end_time = time.time()
    elapsed_time = end_time - start_time
    time_per_particle = elapsed_time / num_particles
    current_version_time_per_particle = 1e-05

    # incase we change the implementation and it is slower
    assert time_per_particle <= current_version_time_per_particle

    assert len(updated_small_indices) == len(small_indices)
    assert len(updated_large_indices) == len(large_indices)


def test_particle_resolved_update_step():
    """Test the particle_resolved_update_step function."""
    particle_radius = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    loss = np.zeros_like(particle_radius)
    gain = np.zeros_like(particle_radius)
    small_index = np.array([0], dtype=np.int64)
    large_index = np.array([1], dtype=np.int64)
    updated_radius, updated_loss, updated_gain = (
        get_particle_resolved_update_step(
            particle_radius, loss, gain, small_index, large_index
        )
    )
    assert updated_radius[0] == 0
    assert updated_radius[1] > 2.0
    assert updated_loss[0] == 1.0
    assert updated_gain[1] == 2.0


def test_update_step_duplicate_large_volume_conservation():
    """Test volume conservation with duplicate large indices."""
    particle_radius = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    loss = np.zeros_like(particle_radius)
    gain = np.zeros_like(particle_radius)
    small_index = np.array([0, 1], dtype=np.int64)
    large_index = np.array([3, 3], dtype=np.int64)

    total_volume_before = np.sum(particle_radius**3)
    updated_radius, _updated_loss, _updated_gain = (
        get_particle_resolved_update_step(
            particle_radius, loss, gain, small_index, large_index
        )
    )
    total_volume_after = np.sum(updated_radius**3)

    np.testing.assert_allclose(
        total_volume_after, total_volume_before, rtol=1e-10
    )


def test_update_step_empty_indices_noop():
    """Test empty indices leave arrays unchanged."""
    particle_radius = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    loss = np.zeros_like(particle_radius)
    gain = np.zeros_like(particle_radius)
    small_index = np.array([], dtype=np.int64)
    large_index = np.array([], dtype=np.int64)

    expected_radius = particle_radius.copy()
    expected_loss = loss.copy()
    expected_gain = gain.copy()

    updated_radius, updated_loss, updated_gain = (
        get_particle_resolved_update_step(
            particle_radius, loss, gain, small_index, large_index
        )
    )

    np.testing.assert_allclose(updated_radius, expected_radius, rtol=1e-10)
    np.testing.assert_allclose(updated_loss, expected_loss, rtol=1e-10)
    np.testing.assert_allclose(updated_gain, expected_gain, rtol=1e-10)


def test_particle_resolved_coagulation_step():
    """Test the particle_resolved_coagulation_step function."""
    particle_radius = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    kernel = np.random.rand(10, 10)
    kernel_radius = np.linspace(0, 1, 10)
    volume = 100.0
    time_step = 1.0
    random_generator = np.random.default_rng(seed=42)
    loss_gain_index = get_particle_resolved_coagulation_step(
        particle_radius,
        kernel,
        kernel_radius,
        volume,
        time_step,
        random_generator,
    )
    assert loss_gain_index.shape[1] == 2
    assert np.all(loss_gain_index[:, 0] < loss_gain_index[:, 1])


def test_particle_resolved_coagulation_step_with_kernel_func():
    """Test direct kernel callable path in particle-resolved coagulation."""
    particle_radius = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    kernel = np.zeros((10, 10), dtype=np.float64)
    kernel_radius = np.linspace(0, 5, 10)
    volume = 100.0
    time_step = 1.0
    random_generator = np.random.default_rng(seed=42)
    call_args = []

    def kernel_func(r_small: np.ndarray, r_large: np.ndarray) -> np.ndarray:
        call_args.append((r_small.copy(), r_large.copy()))
        return np.full_like(r_small, 1e-6, dtype=np.float64)

    loss_gain_index = get_particle_resolved_coagulation_step(
        particle_radius,
        kernel,
        kernel_radius,
        volume,
        time_step,
        random_generator,
        kernel_func=kernel_func,
    )
    assert call_args
    assert loss_gain_index.shape[1] == 2


def test_particle_resolved_coagulation_step_empty_array():
    """Test particle_resolved_coagulation_step function with empty array."""
    particle_radius = np.array([], dtype=np.float64)
    kernel = np.random.rand(10, 10)
    kernel_radius = np.linspace(0, 1, 10)
    volume = 100.0
    time_step = 1.0
    random_generator = np.random.default_rng(seed=42)
    loss_gain_index = get_particle_resolved_coagulation_step(
        particle_radius,
        kernel,
        kernel_radius,
        volume,
        time_step,
        random_generator,
    )
    assert loss_gain_index.size == 0


def test_particle_resolved_coagulation_step_duplicate_collisions():
    """Test particle_resolved_coagulation_step with duplicate collisions."""
    particle_radius = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    kernel = np.random.rand(10, 10)
    kernel_radius = np.linspace(0, 1, 10)
    volume = 100.0
    time_step = 1.0
    random_generator = np.random.default_rng(seed=42)
    loss_gain_index = get_particle_resolved_coagulation_step(
        particle_radius,
        kernel,
        kernel_radius,
        volume,
        time_step,
        random_generator,
    )
    assert loss_gain_index.shape[1] == 2
    assert np.all(loss_gain_index[:, 0] < loss_gain_index[:, 1])
    assert np.all(particle_radius[loss_gain_index[:, 0]] == 0)
    assert np.all(particle_radius[loss_gain_index[:, 1]] > 1.0)


def test_particle_resolved_coagulation_step_particles_outside_kernel_range():
    """Test coagulation when particles are outside the kernel_radius range.

    This reproduces the scenario from the Biomass_Burning_Cloud_Interactions
    notebook where particles grow via condensation to sizes larger than the
    kernel bins, causing _bin_particles to fail.
    """
    # Particles much larger than kernel_radius range (simulating cloud droplets
    # that grew via condensation)
    particle_radius = np.array(
        [1e-5, 2e-5, 5e-5, 1e-4], dtype=np.float64
    )  # 10-100 µm
    # Kernel computed for smaller particle range
    kernel = np.random.rand(10, 10)
    kernel_radius = np.linspace(1e-9, 1e-6, 10)  # 1 nm to 1 µm

    volume = 1e-6
    time_step = 1.0
    random_generator = np.random.default_rng(seed=42)

    # This should not raise an error - particles outside range should be
    # handled gracefully
    loss_gain_index = get_particle_resolved_coagulation_step(
        particle_radius,
        kernel,
        kernel_radius,
        volume,
        time_step,
        random_generator,
    )
    assert loss_gain_index.shape[1] == 2


def test_particle_resolved_coagulation_step_mixed_range_particles():
    """Test coagulation with particles both inside and outside kernel range.

    Some particles are within kernel_radius, others are larger (overflow) or
    smaller (underflow).
    """
    # Mix of particles: some in range, some overflow, some underflow
    particle_radius = np.array(
        [1e-10, 1e-9, 5e-8, 1e-7, 1e-6, 1e-5],  # underflow to overflow
        dtype=np.float64,
    )
    # In-range pairs remain eligible even when an extreme is out of range.
    kernel_radius = np.linspace(1e-9, 1e-7, 10)
    kernel = np.ones((10, 10))
    volume = 1e-6
    random_generator = np.random.default_rng(seed=42)
    with pytest.raises(ValueError, match="smaller timestep"):
        get_particle_resolved_coagulation_step(
            particle_radius,
            kernel,
            kernel_radius,
            volume,
            1.0,
            random_generator,
        )
    time_step = 1e-6
    loss_gain_index = get_particle_resolved_coagulation_step(
        particle_radius,
        kernel,
        kernel_radius,
        volume,
        time_step,
        random_generator,
    )
    assert loss_gain_index.shape[1] == 2


@pytest.mark.parametrize("evaluation", ["interpolated", "radius", "index"])
def test_two_particle_same_bin_collision_rate(evaluation):
    """The sole physical pair has probability K dt / V, not half that rate."""
    rng = np.random.default_rng(873)
    radii = np.array([1.5e-9, 1.6e-9])
    grid = np.array([1e-9, 3e-9])
    trials = 4000
    expected_probability = 0.2  # K=2e-15 m3/s, dt=0.1 s, V=1e-15 m3.

    def pair_kernel(first, second):
        assert np.all(first != second)
        return np.full(first.shape, 2e-15)

    kwargs = {}
    if evaluation == "radius":
        kwargs["kernel_func"] = pair_kernel
    elif evaluation == "index":
        kwargs["kernel_index_func"] = pair_kernel
    collisions = sum(
        len(
            get_particle_resolved_coagulation_step(
                radii, np.full((2, 2), 2e-15), grid, 1e-15, 0.1, rng, **kwargs
            )
        )
        for _ in range(trials)
    )
    sigma = np.sqrt(expected_probability * (1 - expected_probability) / trials)
    assert abs(collisions / trials - expected_probability) < 5 * sigma


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_direct_trial_bound_covers_distinct_pairs(mode, monkeypatch):
    """A repulsive endpoint pair cannot set the attractive trial count."""
    from particula.dynamics.coagulation.particle_resolved_step import (
        particle_resolved_method as method,
    )

    radii = np.array([1.0, 1.0, 1.0, 1.0])
    # Put the attractive pairs across a tile boundary.
    monkeypatch.setattr(method, "DEFAULT_TILE_SIZE", 2, raising=False)
    signs = np.array([1, 1, -1, -1])
    observed = []
    calculate = method._calculate_probabilities

    def pair_rate(i, j):
        assert np.all(i != j)
        return np.where(signs[i] == signs[j], 0.01, 0.6)

    def check(values, time_step, events, tests, volume, **kwargs):
        probabilities = calculate(
            values, time_step, events, tests, volume, **kwargs
        )
        assert np.all((probabilities >= 0) & (probabilities <= 1))
        observed.append((events, tests))
        return probabilities

    monkeypatch.setattr(method, "_calculate_probabilities", check)
    get_particle_resolved_coagulation_step(
        radii,
        np.zeros((1, 1)),
        np.array([1.0]),
        1.0,
        1.0,
        np.random.default_rng(7),
        kernel_index_func=pair_rate,
        algorithm_mode=mode,
    )
    assert observed == [(6, 4)]  # ceil(6 * 0.6)


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_direct_excess_trials_reject_before_draws(mode):
    """A later cross-bin bound must not be capped into invalid probabilities."""
    rng = np.random.default_rng(9)
    before = rng.bit_generator.state
    with pytest.raises(ValueError, match="smaller timestep"):
        get_particle_resolved_coagulation_step(
            np.array([1.0, 1.1, 2.0, 2.1]),
            np.zeros((3, 3)),
            np.array([0.5, 1.5, 2.5]),
            1.0,
            1.0,
            rng,
            kernel_index_func=lambda i, j: np.where(
                (i == 1) & (j == 2), 6.0, 0.1
            ),
            algorithm_mode=mode,
        )
    assert rng.bit_generator.state == before


def test_direct_unit_probability_uses_trial_rounding_order():
    """For 45 pairs the hazard rounds to 7, but dividing by 7V exceeds 1."""
    rate = 6.73010920545228e-13
    volume = 1e-15
    duration = 7 * volume / (45 * rate)
    assert (
        _calculate_probabilities(rate, duration, 45, 7, volume, direct=True)
        == 1.0
    )
    with pytest.raises(ValueError, match="sampling bound"):
        _calculate_probabilities(rate, duration, 45, 6, volume, direct=True)


def test_direct_tile_replay_preserves_draw_order(monkeypatch):
    """Repeated draws across partial tiles retain their own pair rates."""
    from particula.dynamics.coagulation.particle_resolved_step import (
        particle_resolved_method as method,
    )

    monkeypatch.setattr(method, "DEFAULT_TILE_SIZE", 2)
    small = np.array([0, 2, 4])
    large = np.array([1, 3, 5, 7, 9])
    first = np.array([4, 0, 4, 2, 4])
    second = np.array([9, 5, 9, 7, 1])
    calls = []

    def rates(i, j):
        calls.append((i.tolist(), j.tolist()))
        return 10 * i + j

    result = method._sample_direct_rates(rates, small, large, first, second)
    np.testing.assert_array_equal(result, [49, 5, 49, 27, 41])
    assert calls == [
        ([0, 0, 2, 2], [5, 7, 5, 7]),
        ([4, 4], [1, 3]),
        ([4], [9]),
    ]


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("bad_rate", [-1.0, np.nan, 2.0])
def test_direct_replay_rejects_invalid_callback(mode, bad_rate):
    """Replaying a tile still validates rates and rejects excess acceptance."""
    values = iter([1.0, bad_rate])
    with pytest.raises(ValueError, match="slot-pair rates|sampling bound"):
        get_particle_resolved_coagulation_step(
            np.ones(2),
            np.zeros((1, 1)),
            np.ones(1),
            1.0,
            1.0,
            np.random.default_rng(11),
            kernel_index_func=lambda i, j: np.full(i.shape, next(values)),
            algorithm_mode=mode,
        )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_direct_scalar_precision_preserves_draws(mode):
    """A rate just above one requires two trials even with float32 controls."""

    def sample(volume, duration):
        rng = np.random.default_rng(42)
        pairs = get_particle_resolved_coagulation_step(
            np.ones(2),
            np.ones((2, 2)),
            np.array([0.5, 2.0]),
            volume,
            duration,
            rng,
            kernel_index_func=lambda i, j: np.full(i.shape, 1.00000001),
            algorithm_mode=mode,
        )
        return pairs, rng.bit_generator.state

    expected, state = sample(1.0, 1.0)
    for volume, duration in (
        (np.float64(1), np.float64(1)),
        (np.float32(1), np.float32(1)),
        (np.float32(1), 1.0),
        (1.0, np.float32(1)),
    ):
        pairs, actual = sample(volume, duration)
        np.testing.assert_array_equal(pairs, expected)
        assert actual == state


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_direct_float32_controls_reject_excess_before_draws(mode):
    """Rounding to float32 must not hide a rate above the 20-trial limit."""
    rng = np.random.default_rng(42)
    before = rng.bit_generator.state
    with pytest.raises(ValueError, match="smaller timestep"):
        get_particle_resolved_coagulation_step(
            np.ones(2),
            np.ones((2, 2)),
            np.array([0.5, 2.0]),
            np.float32(1),
            np.float32(1),
            rng,
            kernel_index_func=lambda i, j: np.full(i.shape, 20.00000001),
            algorithm_mode=mode,
        )
    assert rng.bit_generator.state == before
