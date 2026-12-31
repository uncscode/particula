"""Trial budgets for interpolated native CPU coagulation rates."""

import numpy as np
import particula as par
import pytest
from particula.dynamics.coagulation.particle_resolved_step import (
    particle_resolved_method as method,
)


@pytest.fixture(params=["optimized", "reference"])
def mode(request):
    """Exercise both native CPU implementations."""
    return request.param


@pytest.fixture
def budgets(monkeypatch):
    """Record proposal counts and check probabilities before uniform draws."""
    observed = []
    calculate = method._calculate_probabilities

    def record(values, time_step, events, tests, volume, **kwargs):
        probabilities = calculate(
            values, time_step, events, tests, volume, **kwargs
        )
        assert np.all((probabilities >= 0) & (probabilities <= 1))
        observed.append((events, tests, probabilities))
        return probabilities

    monkeypatch.setattr(method, "_calculate_probabilities", record)
    return observed


def _charged():
    """Three occupied nodes with a distinct material tracer at each radius."""
    groups = np.repeat([0, 1, 2], [4, 48, 48])
    radii = np.array([45, 62, 90])[groups] * 1e-9
    mass = (4 * np.pi / 3) * 1000 * radii**3
    return par.particles.create_resolved_particle_data(
        masses=np.eye(3)[groups] * mass[:, None],
        density=[1000.0] * 3,
        charge=np.array([3.0, -2.0, 3.0])[groups],
        population=np.full(100, 0.5),
        volume=1e-12,
    )


def _strategy(direct=False):
    return par.dynamics.ChargedCoagulationStrategy(
        "particle_resolved",
        par.dynamics.CoulombGatti2008KernelStrategy(),
        use_direct_kernel=direct,
    )


def test_attractive_cross_group_budget(mode, budgets):
    """An attractive 62–90 nm pair needs four trials despite 45–90 repulsion."""
    strategy = _strategy()
    strategy.random_generator = np.random.default_rng(0)
    strategy.step(_charged(), 298.15, 101325.0, 0.75, algorithm_mode=mode)
    events, tests, probabilities = budgets[1]
    assert events == 49 * 48
    # Independently scale the reported pair rate (m³/s) by count, s and m³.
    intensity = events * 3.52486566e-15 * 0.5 * 0.75 / 1e-12
    assert tests == np.ceil(intensity) == 4
    np.testing.assert_allclose(probabilities, intensity / 4, rtol=2e-9, atol=0)


def test_charged_mixing_and_inventories(mode):
    """Compare paired seeds without requiring identical collision histories."""
    initial = _charged()
    inventory = 0.5 * initial.masses[0].sum(axis=0)
    mixed = np.empty((2, 128))
    for row, direct in zip(mixed, (False, True), strict=True):
        strategy = _strategy(direct)
        for seed in range(row.size):
            particle = initial.copy()
            strategy.random_generator = np.random.default_rng(seed)
            strategy.step(particle, 298.15, 101325.0, 0.75, algorithm_mode=mode)
            counts = particle.population[0]
            masses = particle.masses[0]
            np.testing.assert_allclose(
                counts @ masses, inventory, rtol=3e-14, atol=0
            )
            assert counts @ particle.charge[0] == 30
            row[seed] = np.count_nonzero(
                (masses[:, 1] > 0) & (masses[:, 2] > 0)
            )
    difference = mixed[0] - mixed[1]
    assert abs(difference.mean()) <= 5 * difference.std(ddof=1) / np.sqrt(
        difference.size
    )


def test_rare_cross_rate_even_if_not_drawn(mode, budgets):
    """One of 100 donors has a positive rate, away from both old endpoints."""
    # Only the cross-cell corner (2, 3) has nonzero K. At (1.5, 2.5)
    # bilinear interpolation gives K=0.025, requiring ceil(100*0.025).
    kernel = np.zeros((3, 3))
    kernel[1, 2] = kernel[2, 1] = 0.1
    method.get_particle_resolved_coagulation_step(
        np.array([1.0] * 99 + [1.5, 2.5]),
        kernel,
        np.array([1.0, 2.0, 3.0]),
        1.0,
        1.0,
        np.random.default_rng(7),
        algorithm_mode=mode,
    )
    assert len(budgets) == 1
    events, tests, probabilities = budgets[0]
    assert (events, tests) == (100, 3)
    np.testing.assert_array_equal(probabilities, np.zeros(3))


def test_distinct_same_bin_extrema(mode, budgets):
    """The biggest slot can pair with the second biggest, never itself."""
    grid = np.array([1.0, 2.0])
    # K(x,y) = 20(x-1)(y-1). The sole slot at 2 would exceed the
    # 30-trial cap paired with itself. Its largest partner gives K=10.
    method.get_particle_resolved_coagulation_step(
        np.array([1.5, 2.0, 1.0]),
        np.array([[0.0, 0.0], [0.0, 20.0]]),
        grid,
        1.0,
        1.0,
        np.random.default_rng(9),
        algorithm_mode=mode,
    )
    events, tests, probabilities = budgets[0]
    assert (events, tests) == (3, 30)
    assert np.max(probabilities) == 1


def test_excess_cross_trials_reject_before_first_draw(mode):
    """A later pair needs 21 trials, one more than the two-slot bin allows."""
    rng = np.random.default_rng(99)
    before = rng.bit_generator.state
    kernel = np.full((3, 3), 0.1)
    # Keep the first representable rate over the limit with float32 controls.
    kernel[1, 2] = kernel[2, 1] = np.nextafter(5.0, 6.0)
    with pytest.raises(ValueError, match="smaller timestep"):
        method.get_particle_resolved_coagulation_step(
            np.array([1.0, 2.0, 3.0, 3.0]),
            kernel,
            np.array([1.0, 2.0, 3.0]),
            np.float32(1),
            np.float32(1),
            rng,
            algorithm_mode=mode,
        )
    assert rng.bit_generator.state == before


@pytest.mark.parametrize("nodes", [1, 2])
def test_neutral_unit_probability_and_replay(mode, budgets, nodes):
    """A constant neutral rate at ten equal radii gives seven unit trials."""
    grid = np.arange(1.0, nodes + 1.0)
    rate = 6.73010920545228e-13
    volume = 1e-15
    # Dividing by (7 * volume) instead of volume first rounds p above 1.
    duration = 7 * volume / (45 * rate)
    draws = []
    for _ in range(2):
        rng = np.random.default_rng(37)
        pairs = method.get_particle_resolved_coagulation_step(
            np.ones(10),
            np.full((nodes, nodes), rate),
            grid,
            volume,
            duration,
            rng,
            algorithm_mode=mode,
        )
        events, tests, probabilities = budgets[-1]
        assert (events, tests) == (45, 7)
        np.testing.assert_array_equal(probabilities, np.ones(7))
        draws.append((pairs, rng.bit_generator.state))
    np.testing.assert_array_equal(draws[0][0], draws[1][0])
    assert draws[0][1] == draws[1][1]


def test_binned_probability_guard():
    """Correct only roundoff at unity and expose any real trial deficit."""
    calculate = method._calculate_probabilities
    assert calculate(np.nextafter(1.0, 2.0), 1, 1, 1, 1, binned=True) == 1
    with pytest.raises(ValueError, match="sampling bound"):
        calculate(1.01, 1, 1, 1, 1, binned=True)


def test_binned_extrema_match_all_distinct_pairs(monkeypatch):
    """Compare bounded work against an exhaustive asymmetric bilinear law."""
    monkeypatch.setattr(method, "DEFAULT_TILE_SIZE", 2)
    grid = np.array([1.0, 2.0, 3.0, 4.0])
    radii = np.array([0.5, 1, 1.25, 1.75, 2, 2.5, 2.5, 3, 3.5, 4, 5])
    members = {0: np.arange(5), 1: np.arange(5, 8), 2: np.arange(8, 11)}
    groups = [(i, j) for i in members for j in members if i <= j]

    def law(x, y):
        return 10 - 2 * x - y + 0.75 * x * y

    def evaluate(x, y):
        assert x.size == y.size <= 6 * 2
        assert np.all((x >= 1) & (y <= 4))
        return law(x, y)

    bounds = method._binned_bounds(
        members,
        groups,
        radii,
        grid,
        law(grid[:, None], grid),
        evaluate,
        0.01,
        1.0,
    )
    for (lo, hi), bound in zip(groups, bounds, strict=True):
        eligible = [
            law(radii[i], radii[j])
            for i in members[lo]
            for j in members[hi]
            if i != j and 1 <= radii[i] <= 4 and 1 <= radii[j] <= 4
        ]
        assert bound == max(eligible)


@pytest.mark.parametrize("duration", [1.0, 2.0**1020])
def test_subnormal_interior_rate_sets_budget(mode, budgets, duration):
    """Intermediate rounding can raise an interior rate from 3u to 4u."""
    unit = np.finfo(float).smallest_subnormal
    scale = 2.0**-24
    grid = np.array([1.0, 2.0]) * scale
    radii = np.arange(1.0, 2.0, 1 / 32) * scale
    kernel = np.array([[1.0, 3.0], [3.0, 3.0]]) * unit
    seed = 43 if mode == "optimized" else 46
    method.get_particle_resolved_coagulation_step(
        radii,
        kernel,
        grid,
        3 * unit * 496 * duration,
        duration,
        np.random.default_rng(seed),
        algorithm_mode=mode,
    )
    # All 496 distinct pairs fit into two trials at the computed maximum.
    assert budgets[0][:2] == (496, 2)
    assert np.max(budgets[0][2]) <= 2 / 3


def test_subnormal_interior_exceeds_work_limit(mode, monkeypatch):
    """At 5u m³, 3u gives 298 trials but 4u needs 397, above 320."""
    monkeypatch.setattr(method, "DEFAULT_TILE_SIZE", 7)
    unit = np.finfo(float).smallest_subnormal
    rng = np.random.default_rng(1)
    before = rng.bit_generator.state
    with pytest.raises(ValueError, match="smaller timestep"):
        method.get_particle_resolved_coagulation_step(
            np.arange(1.0, 2.0, 1 / 32),
            unit * np.array([[1.0, 3.0], [3.0, 3.0]]),
            np.array([1.0, 2.0]),
            5 * unit,
            1.0,
            rng,
            algorithm_mode=mode,
        )
    assert rng.bit_generator.state == before


@pytest.mark.parametrize(
    "grid, radii, rate",
    [
        ([1e-7, 2e-7], [1.02e-7, 1.0099999999999999e-7], 1e-15),
        ([1.0, 2.0], [1.01, 1.005], 0.01),
    ],
)
def test_flat_cell_exact_work_limit(mode, budgets, grid, radii, rate):
    """A constant cell must retain its rate at and just above the work cap."""
    rng = np.random.default_rng(9)

    def sample(duration):
        return method.get_particle_resolved_coagulation_step(
            np.array(radii),
            np.full((2, 2), rate),
            np.array(grid),
            rate,
            duration,
            rng,
            algorithm_mode=mode,
        )

    before = rng.bit_generator.state
    with pytest.raises(ValueError, match="smaller timestep"):
        sample(np.nextafter(20.0, np.inf))
    assert rng.bit_generator.state == before
    sample(20.0)
    events, tests, probabilities = budgets[0]
    assert (events, tests) == (1, 20)
    np.testing.assert_array_equal(probabilities, np.ones(20))


def test_underflow_can_hide_a_positive_interior_behind_zero_endpoints():
    """At x=1.5 two rounded 1.5u terms give 4u, then 0.15*4u gives u."""
    unit = np.finfo(float).smallest_subnormal
    kernel = np.zeros((3, 3))
    kernel[:2, 2] = kernel[2, :2] = 3 * unit
    grid = np.arange(1.0, 4.0)
    radii = np.array([1.0, 1.5, 2.0, 2.15])
    _, interpolate = method._make_bilinear_interpolator(kernel, grid)
    bounds = method._binned_bounds(
        {0: np.arange(3), 1: np.array([3])},
        [(0, 1)],
        radii,
        grid,
        kernel,
        interpolate,
        1.0,
        1.0,
    )
    np.testing.assert_array_equal(bounds, [unit])


def test_exact_zero_support_needs_no_pair_scan(mode, monkeypatch):
    """A positive self-rate alone cannot trigger a scan or consume draws."""

    def forbidden(*args):
        pytest.fail("ordinary zero and excluded self-rates need no scan")

    monkeypatch.setattr(method, "_tiled_maximum", forbidden)
    grid = np.array([1.0, 2.0, 3.0])
    radii = np.repeat(grid, [1, 2000, 2000])
    kernel = np.zeros((3, 3))
    kernel[0, 0] = 1.0
    rng = np.random.default_rng(8)
    before = rng.bit_generator.state
    pairs = method.get_particle_resolved_coagulation_step(
        radii, kernel, grid, 1.0, 1.0, rng, algorithm_mode=mode
    )
    assert not pairs.size
    assert rng.bit_generator.state == before


@pytest.mark.parametrize(
    "radii, kernel, maximum",
    [
        (
            [1.1299215053354716, 1.1894713590842856],
            [
                [5.281344336033404e-15, 3.0421841414579574e-15],
                [3.0421841414579574e-15, 7.028325952142594e-15],
            ],
            4.7194170979607214e-15,
        ),
        (
            [1.05, 1.10],
            np.array([[1, 3], [3, 7]]) * 1e-15,
            1.3100000000000004e-15,
        ),
        # Reversing the slot order changes which orientation gives K=4.5.
        ([1.75, 1.25], [[1.0, 5.0], [3.0, 7.0]], 4.5),
        ([1.25, 1.75], [[1.0, 5.0], [3.0, 7.0]], 4.5),
    ],
)
def test_nonflat_work_limit(mode, budgets, radii, kernel, maximum):
    """Use the correctly rounded bilinear maximum at adjacent volumes."""
    rng = np.random.default_rng(9)
    before = rng.bit_generator.state

    def sample(volume):
        method.get_particle_resolved_coagulation_step(
            np.array(radii),
            np.array(kernel),
            np.array([1.0, 2.0]),
            volume,
            20.0,
            rng,
            algorithm_mode=mode,
        )

    with pytest.raises(ValueError, match="smaller timestep"):
        sample(np.nextafter(maximum, 0.0))
    assert rng.bit_generator.state == before
    for volume in (maximum, np.nextafter(maximum, np.inf)):
        sample(volume)
        events, tests, probabilities = budgets[-1]
        assert (events, tests) == (1, 20)
        np.testing.assert_allclose(
            max(probabilities), maximum / volume, rtol=5e-16
        )
        if maximum == 4.5:
            np.testing.assert_allclose(
                min(probabilities), 3.5 / volume, rtol=5e-16
            )


@pytest.mark.parametrize(
    "rate, duration, volume",
    [
        (2.0**-1022, 2.0**-54, 2.0**-1074),
        (2.0**-1021, 2.0**-55, 2.0**-1074),
        (2.0**1021, 1.0, 2.0**1023),
    ],
)
def test_extreme_scaled_trials(mode, budgets, rate, duration, volume):
    """K dt / V is 1/4 even if an intermediate overflows or rounds to zero."""
    rng = np.random.default_rng(9)
    before = rng.bit_generator.state

    def sample(count):
        method.get_particle_resolved_coagulation_step(
            np.linspace(1.1, 1.9, count),
            np.full((2, 2), rate),
            np.array([1.0, 2.0]),
            volume,
            duration,
            rng,
            algorithm_mode=mode,
        )

    with pytest.raises(ValueError, match="smaller timestep"):
        sample(82)  # 830.25 > 820
    assert rng.bit_generator.state == before
    sample(2)
    assert budgets[0][:2] == (1, 1)
    np.testing.assert_array_equal(budgets[0][2], [0.25])
    sample(10)
    assert budgets[1][:2] == (45, 12)
    np.testing.assert_array_equal(budgets[1][2], np.full(12, 45 / 48))


def test_single_precision_nodes_use_binary64_weights(mode):
    """The work check must use the same normalized radii as interpolation."""
    rng = np.random.default_rng(9)
    before = rng.bit_generator.state
    # Interpolation of the float32 inputs in float64 rounds to this value.
    maximum = 1.2366863585191231e-15
    with pytest.raises(ValueError, match="smaller timestep"):
        method.get_particle_resolved_coagulation_step(
            np.array([1.05, 1.1], dtype=np.float32),
            np.array([[1.0, 3.0], [3.0, 7.0]]) * 1e-15,
            np.array([1.0, 2.3], dtype=np.float32),
            np.nextafter(maximum, 0.0),
            20.0,
            rng,
            algorithm_mode=mode,
        )
    assert rng.bit_generator.state == before


@pytest.mark.parametrize(
    "radii, end, seed",
    [
        ([1.03125, 1.40625, 1.484375, 1.53125, 1.734375, 1.796875], -1, 9),
        ([1.015625, 1.125, 1.40625, 1.484375, 1.71875, 1.84375], -2, 2),
    ],
)
def test_normal_inputs_subnormal_intermediate(mode, budgets, radii, end, seed):
    """All representable rates give just over one expected event."""
    scale = 2.0**-24
    kernel = (1.5 + np.spacing(1.5) * np.array([[-4, 0], [0, end]])) * 2.0**-100
    method.get_particle_resolved_coagulation_step(
        np.array(radii) * scale,
        kernel,
        np.array([1.0, 2.0]) * scale,
        3.3349431094284216e-308,
        300000000000001.0 * 2.0**-974,
        np.random.default_rng(seed),
        algorithm_mode=mode,
    )
    assert budgets[0][:2] == (15, 2)
    np.testing.assert_allclose(budgets[0][2], 0.5, rtol=2e-15, atol=0)


def test_negative_binned_rates_rejected_before_draws(mode):
    """Mixed signs cannot define collision probabilities."""
    rng = np.random.default_rng(11)
    before = rng.bit_generator.state
    with pytest.raises(ValueError, match="nonnegative"):
        method.get_particle_resolved_coagulation_step(
            np.array([1.0, 1.0, 2.0]),
            np.array([[-1.0, 2.0], [2.0, -1.0]]),
            np.array([1.0, 2.0]),
            1.0,
            0.1,
            rng,
            algorithm_mode=mode,
        )
    assert rng.bit_generator.state == before


def test_scan_excludes_out_of_grid_slots(mode, monkeypatch, budgets):
    """Known zeros count toward the proposal budget but need no evaluation."""
    scan = method._tiled_maximum
    sizes = []

    def record(left, right, evaluate):
        sizes.append((left.size, right.size))
        return scan(left, right, evaluate)

    monkeypatch.setattr(method, "_tiled_maximum", record)
    unit = np.finfo(float).smallest_subnormal
    method.get_particle_resolved_coagulation_step(
        np.array([1.1, 1.2, 1.3, 1.4] + [3.0] * 996),
        unit * np.array([[1.0, 3.0], [3.0, 3.0]]),
        np.array([1.0, 2.0]),
        unit * 1e6,
        1.0,
        np.random.default_rng(1),
        algorithm_mode=mode,
    )
    assert sizes == [(4, 4)]
    assert budgets[0][0] == 499500
