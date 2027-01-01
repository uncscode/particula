"""Small-system reference and regressions for sequential resolved collisions."""

from itertools import combinations

import numpy as np
import pytest
from particula.particles import ParticleData
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity_via_system_state,
)


def _race(radii, duration, rng, constant, concentration):
    """Independent first-reaction method for homogeneous material at 298 K.

    Work in cubes of radii, delete consumed members, and draw a separate
    waiting time for each pair. No production scheduling or merge code.
    """
    cubes = list(radii**3)
    times = []
    now = 0.0
    while len(cubes) > 1:
        radius = np.cbrt(cubes)
        if constant is None:
            speed = get_particle_settling_velocity_via_system_state(
                radius, np.full_like(radius, 1000.0), 298.15, 101325.0
            )
        races = []
        for i, j in combinations(range(len(cubes)), 2):
            kernel = constant
            if kernel is None:
                kernel = (
                    np.pi
                    * (radius[i] + radius[j]) ** 2
                    * abs(speed[i] - speed[j])
                )
            if kernel:
                races.append(
                    (rng.exponential(1 / (kernel * concentration)), i, j)
                )
        if not races:
            break
        wait, i, j = min(races)
        now += wait
        if now > duration:
            break
        times.append(now)
        cubes[i] += cubes.pop(j)
    return times, np.cbrt(max(cubes))


@pytest.fixture(
    params=[
        "numpy",
        pytest.param("cpu", marks=pytest.mark.warp),
        pytest.param("cuda:0", marks=pytest.mark.warp),
    ]
)
def backend(request):
    """Require real Warp execution when selected."""
    device = request.param
    if device != "numpy":
        wp = pytest.importorskip("warp")
        if device == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
    return device


def _particles(radii, weights=(1.0,), volumes=(1.0e-10,)):
    """Two species, with liquid water last."""
    mass = 4 * np.pi / 3 * np.asarray(radii) ** 3 * 1000
    shape = (len(weights), mass.size)
    return ParticleData(
        masses=np.broadcast_to(
            mass[:, None] * [0.25, 0.75], (*shape, 2)
        ).copy(),
        density=np.array([1000.0, 1000.0]),
        population=np.repeat(np.array(weights)[:, None], mass.size, axis=1),
        volume=np.array(volumes),
        charge=np.broadcast_to(
            np.arange(mass.size, dtype=float) - 1, shape
        ).copy(),
        distribution_type="particle_resolved",
    )


def _run(backend, p, dt, rng, **options):
    from particula.dynamics import (
        SequentialResolvedConfig,
        sequential_resolved_step,
    )

    config = SequentialResolvedConfig(**options)
    if backend == "numpy":
        return sequential_resolved_step(p, dt, rng=rng, config=config), p
    from particula.gpu import from_warp_particle_data, to_warp_particle_data
    from particula.gpu.kernels import sequential_resolved_step_gpu

    device = to_warp_particle_data(p, device=backend)
    events = sequential_resolved_step_gpu(device, dt, rng=rng, config=config)
    return events, from_warp_particle_data(device)


def test_collector(backend):
    """One faster particle repeatedly competes for identical donors."""
    p = _particles([9e-6, 4e-6, 4e-6, 4e-6])
    log, result = _run(backend, p, 100.0, np.random.default_rng(42))
    assert log.counts[0] == 3
    assert np.all(np.diff(log.times[0]) > 0)
    assert np.all(log.pairs[0, :, 1] == 0)
    assert sorted(log.pairs[0, :, 0]) == [1, 2, 3]
    np.testing.assert_array_equal(result.population, [[1, 0, 0, 0]])


def test_competing_collectors(backend):
    """Only after consuming the donor can the identical collectors collide."""
    initial = _particles([9e-6, 9e-6, 4e-6], (0.25, 4.0), (1e-12, 2e-12))
    initial.masses[:, 2, 0] = 0.0
    initial.masses[:, 2, 1] *= 4 / 3
    initial.charge[:] = [4.0, -2.0, -5.0]
    log, p = _run(backend, initial.copy(), 100.0, np.random.default_rng(0))
    np.testing.assert_array_equal(log.counts, [2, 2])
    np.testing.assert_array_equal(log.pairs[:, :, 0], [[2, 1], [2, 1]])
    assert set(log.pairs[:, 0, 1]) == {0, 1}
    np.testing.assert_allclose(
        p.species_mass_inventory,
        initial.species_mass_inventory,
        rtol=2e-15,
        atol=0.0,
    )
    np.testing.assert_array_equal(p.charge, [[-3, 0, 0], [-3, 0, 0]])
    np.testing.assert_array_equal(p.population, [[0.25, 0, 0], [4, 0, 0]])
    assert np.all(p.masses[:, 1:] == 0)
    # The second hazard was exactly zero on entry. Compute it independently.
    tape = np.random.default_rng(0).random((2, 3, 2))
    radii = np.array([9.0, np.cbrt(9**3 + 4**3)]) * 1e-6
    speeds = get_particle_settling_velocity_via_system_state(
        radii, np.array([1000.0, 1000.0]), 298.15, 101325.0
    )
    k = np.pi * radii.sum() ** 2 * abs(speeds[1] - speeds[0])
    expected = (
        -np.log(tape[:, 1, 0]) * initial.volume / (initial.population[:, 0] * k)
    )
    np.testing.assert_allclose(
        np.diff(log.times, axis=1)[:, 0], expected, rtol=1e-12, atol=0.0
    )


def test_chain_restart(backend):
    """A survivor becomes a donor after a restart from detached state."""
    p = _particles([1e-6, 2e-6, 3e-6], volumes=(1.0,))
    uninterrupted, final = _run(
        backend, p.copy(), 100.0, np.random.default_rng(5), constant_kernel=1.0
    )
    np.testing.assert_array_equal(uninterrupted.pairs[0], [[2, 1], [1, 0]])
    assert uninterrupted.counts[0] == 2
    assert 0 < uninterrupted.times[0, 0] < uninterrupted.times[0, 1] < 100.0
    np.testing.assert_allclose(
        final.masses[0, 0], p.masses[0].sum(axis=0), rtol=2.0e-15, atol=0.0
    )
    rng = np.random.default_rng(5)
    log, p = _run(backend, p, 0.1, rng, constant_kernel=1.0, max_events=1)
    assert log.counts[0] == 1
    np.testing.assert_array_equal(log.pairs[0, 0], [2, 1])
    restored = np.random.default_rng()
    restored.bit_generator.state = rng.bit_generator.state
    checkpoint = p.copy()
    a, end = _run(backend, p, 100.0, rng, constant_kernel=1.0)
    b, restart = _run(backend, checkpoint, 100.0, restored, constant_kernel=1.0)
    assert a.counts[0] == b.counts[0] == 1
    np.testing.assert_array_equal(a.pairs[0, 0], [1, 0])
    np.testing.assert_array_equal(a.pairs, b.pairs)
    np.testing.assert_array_equal(a.times, b.times)
    for field in ("masses", "population", "charge"):
        np.testing.assert_array_equal(
            getattr(end, field), getattr(restart, field)
        )
    assert rng.bit_generator.state == restored.bit_generator.state


def test_atomic_rejection(backend):
    """Read back actual caller storage after a late failure in box two."""
    from particula.dynamics import (
        SequentialResolvedConfig,
        sequential_resolved_step,
    )

    p = _particles([1e-6] * 3, (1.0, 2.0), (1.0, 1.0))
    p.population[0, 2] = 0.0
    if backend == "numpy":
        data, step = p.copy(), sequential_resolved_step
    else:
        from particula.gpu import from_warp_particle_data, to_warp_particle_data
        from particula.gpu.kernels import sequential_resolved_step_gpu

        data, step = (
            to_warp_particle_data(p, device=backend),
            sequential_resolved_step_gpu,
        )
    rng = np.random.default_rng(31)
    before = rng.bit_generator.state
    for bad in (
        {"time_step": -1.0},
        {"config": SequentialResolvedConfig(constant_kernel=-1.0)},
        {"config": SequentialResolvedConfig(max_events=True)},
        {"config": SequentialResolvedConfig(pressure=np.nan)},
        {"config": "size_first"},
        {"algorithm_mode": "optimized"},
    ):
        with pytest.raises((ValueError, TypeError)):
            step(data, rng=rng, **{"time_step": 1.0, **bad})
        assert rng.bit_generator.state == before
    for options in ({"max_events": 1}, {"max_slots": 2}):
        with pytest.raises(ValueError, match="budget"):
            step(
                data,
                100.0,
                rng=rng,
                config=SequentialResolvedConfig(constant_kernel=1.0, **options),
            )
        actual = data if backend == "numpy" else from_warp_particle_data(data)
        for field in ("masses", "population", "charge"):
            np.testing.assert_array_equal(
                getattr(p, field), getattr(actual, field)
            )
        assert rng.bit_generator.state == before
    discrete = p.copy()
    discrete.distribution_type = "discrete"
    with pytest.raises(ValueError, match="particle_resolved"):
        _run(backend, discrete, 1.0, rng)
    assert rng.bit_generator.state == before
    p.population[1, 0] = 0.5
    with pytest.raises(ValueError, match="equal"):
        _run(backend, p, 1.0, rng)
    assert rng.bit_generator.state == before


def test_no_self_collision(backend):
    """No jumps with one live slot, zero rates or zero duration."""
    rng = np.random.default_rng(31)
    before = rng.bit_generator.state
    p = _particles([1e-6] * 3)
    assert not _run(backend, p, 0.0, rng, constant_kernel=1.0)[0].counts.any()
    assert rng.bit_generator.state == before
    assert not _run(backend, p, 100.0, rng)[0].counts.any()
    p.population[0, 1:] = 0.0
    assert not _run(backend, p, 100.0, rng, constant_kernel=1.0)[0].counts.any()


@pytest.mark.parametrize("constant", [None, 2.0e-12])
def test_ensemble(backend, constant):
    """Compare first/second times, counts and largest radius at fixed 10 s."""
    from scipy.stats import ks_2samp

    radii = np.array([9.0, 6.0, 4.0, 3.0]) * 1e-6
    # Alternate sparse and dense boxes within each independent batch.
    weights = np.tile([0.25, 2.0], 128)
    volumes = np.tile([2.0e-10, 5.0e-11], 128)
    reference = []
    for seed in range(4):
        rng = np.random.default_rng(1000 + seed)
        for scale in weights / volumes:
            times, largest = _race(radii, 10.0, rng, constant, scale)
            reference.append(
                [*(times + [11.0, 11.0])[:2], len(times), round(largest * 1e12)]
            )
    for steps in (1, 4):
        observed = []
        for seed in range(4):
            rng = np.random.default_rng(2000 + seed)
            p = _particles(radii, weights, volumes)
            histories = [[] for _ in weights]
            for index in range(steps):
                log, p = _run(
                    backend, p, 10.0 / steps, rng, constant_kernel=constant
                )
                for b, count in enumerate(log.counts):
                    histories[b].extend(
                        log.times[b, :count] + 10.0 * index / steps
                    )
            for history, largest in zip(
                histories, p.radii.max(axis=1), strict=True
            ):
                observed.append(
                    [
                        *(history + [11.0, 11.0])[:2],
                        len(history),
                        round(largest * 1e12),
                    ]
                )
        for group in (0, 1):
            distances = [
                ks_2samp(a, b, method="asymp").statistic
                for a, b in zip(
                    np.array(reference)[group::2].T,
                    np.array(observed)[group::2].T,
                    strict=True,
                )
            ]
            print(backend, constant, steps, group, distances)
            assert max(distances) < 0.15
