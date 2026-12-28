"""Modal quotas and conditional probabilities for lognormal size samples."""

import numpy as np
import pytest
from particula.particles import get_lognormal_sample_distribution
from scipy.integrate import quad
from scipy.stats import lognorm


@pytest.fixture(autouse=True)
def _restore_random_state():
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("seed", [1, 17, 42])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "lower, upper, cut, weights",
    [
        (100, np.inf, 300, [9, 1]),
        (0, 400, 200, [1, 9]),
        (-1, 400, 200, [1, 9]),
        (80, 450, 150, [3, 2]),
    ],
)
def test_bounded_modal_cdf(seed, reverse, lower, upper, cut, weights):
    """Both orders must match the same conditional laws and exact quotas."""
    order = [1, 0] if reverse else [0, 1]
    scales = np.array([60.0, 600.0])[order]
    gsd = np.array([1.5, 1.5 if np.isinf(upper) else 1.8])[order]
    counts = np.array(weights, dtype=float)[order]
    quotas = counts.astype(int) * (40_000 // sum(weights))
    np.random.seed(seed)
    sizes = get_lognormal_sample_distribution(
        scales, gsd, counts, 40_000, lower_bound=lower, upper_bound=upper
    )
    assert sizes.shape == (40_000,)
    assert np.all((max(0, lower) < sizes) & (sizes <= upper))

    modes = lognorm(s=np.log(gsd), scale=scales)
    baseline = modes.cdf(lower)
    retained = modes.cdf(upper) - baseline
    blocks = np.split(sizes, quotas[:1])
    # A shared cut may lie deep in one tail. Also probe each mode's center.
    medians = modes.ppf(baseline + retained / 2)
    for block, median in zip(blocks, medians, strict=True):
        below = np.count_nonzero(block <= median)
        assert abs(below - block.size / 2) <= 6 * np.sqrt(block.size / 4)

    probability = (modes.cdf(cut) - baseline) / retained
    observed = np.array([np.count_nonzero(block <= cut) for block in blocks])
    # Independent binomial counts within fixed modal blocks.
    expected = quotas * probability
    variance = expected * (1 - probability)
    assert np.all(abs(observed - expected) <= 6 * np.sqrt(variance) + 1)
    assert (
        abs(observed.sum() - expected.sum()) <= 6 * np.sqrt(variance.sum()) + 1
    )


def test_unbounded_samples_and_rng_match_original_draw_order():
    """Preserve the full draw matrix, largest remainders and RNG continuation."""
    scales = np.array([2.0, 5.0, 10.0])
    gsd = np.array([1.2, 1.5, 2.0])
    np.random.seed(123)
    draws = lognorm.rvs(s=np.log(gsd), scale=scales, size=(11, 3))
    following = np.random.random()
    np.random.seed(123)
    actual = get_lognormal_sample_distribution(
        scales, gsd, np.array([56.0, 15.0, 29.0]), 11
    )
    np.testing.assert_array_equal(
        actual, np.concatenate([draws[:6, 0], draws[:2, 1], draws[:3, 2]])
    )
    assert np.random.random() == following


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "start, end", [(7.5, 7.59), (40.0, 41.0), (40.0, np.inf)]
)
def test_extreme_tail(sign, start, end):
    """Both narrow and distant tails follow the integrated normal density."""
    np.random.seed(7)
    lower, upper = sorted(np.exp(sign * np.array([start, end])))
    sizes = get_lognormal_sample_distribution(
        np.ones(1),
        np.array([np.e]),
        np.ones(1),
        10_000,
        lower_bound=lower,
        upper_bound=upper,
    )
    assert np.all((max(0, lower) < sizes) & (sizes <= upper))

    def density(z):
        return np.exp((start**2 - z**2) / 2)

    cut = start + 0.02
    expected = quad(density, start, cut)[0] / quad(density, start, end)[0]
    assert abs(np.mean(sign * np.log(sizes) <= cut) - expected) < 0.03


def test_only_representable_size_is_upper_bound():
    """An open lower endpoint excludes the adjacent float below the upper."""
    lower = 1e-7
    upper = np.nextafter(lower, np.inf)
    sizes = get_lognormal_sample_distribution(
        np.array([lower]),
        np.array([1.5]),
        np.ones(1),
        3,
        lower_bound=lower,
        upper_bound=upper,
    )
    np.testing.assert_array_equal(sizes, np.full(3, upper))


@pytest.mark.parametrize(
    "lower, upper",
    [
        (1, 1),
        (2, 1),
        (-2, 0),
        (np.nan, 1),
        (0, np.nan),
        (np.finfo(float).max, np.inf),
    ],
)
def test_empty_interval_rejected_before_sampling(lower, upper):
    """Bounds must intersect positive support before drawing any values."""
    np.random.seed(93)
    with pytest.raises(ValueError, match="lower_bound.*upper_bound"):
        get_lognormal_sample_distribution(
            np.ones(1),
            np.array([1.5]),
            np.ones(1),
            10,
            lower_bound=lower,
            upper_bound=upper,
        )
    assert np.random.random() == np.random.RandomState(93).random()


def test_bounded_fractional_quotas():
    """The first mode wins a tied remainder and a zero quota draws nothing."""
    np.random.seed(31)
    sizes = get_lognormal_sample_distribution(
        np.array([1.0, 10.0, 100.0]),
        np.array([1.01]),
        np.array([7.0, 7.0, 1.0]),
        3,
        lower_bound=0.5,
    )
    np.testing.assert_array_equal(np.digitize(sizes, [3, 30]), [0, 0, 1])


@pytest.mark.parametrize("steps", [2, 39])
def test_unresolvable_log_interval(steps):
    """Log rounding can collapse distinct sizes or severely bias their CDF."""
    lower = 1e-7
    upper = lower + steps * np.spacing(lower)
    with pytest.raises(ValueError, match="standardized log space"):
        get_lognormal_sample_distribution(
            np.array([lower]),
            np.array([1.5]),
            np.ones(1),
            3,
            lower_bound=lower,
            upper_bound=upper,
        )


@pytest.mark.parametrize(
    "gsd, weights, message",
    [
        (1.0, [1, 1], "exceed one"),
        (1.5, [1e308, 1e308], "total particle count"),
    ],
)
def test_invalid_bounded_parameters(gsd, weights, message):
    """Invalid widths and unallocatable quotas reject before drawing."""
    np.random.seed(93)
    with pytest.raises(ValueError, match=message):
        get_lognormal_sample_distribution(
            np.ones(2),
            np.full(2, gsd),
            np.array(weights),
            10,
            upper_bound=5.0,
        )
    assert np.random.random() == np.random.RandomState(93).random()


def test_unbounded_underflow_replacements_stay_in_mode():
    """Even a subnormal scale must yield positive sizes from its own mode."""
    np.random.seed(1)
    sizes = get_lognormal_sample_distribution(
        np.array([np.nextafter(0.0, 1.0), 1.0]),
        np.array([2.0, 1.1]),
        np.ones(2),
        1000,
    )
    assert np.all(sizes > 0)
    assert np.all(sizes[:500] < np.finfo(float).tiny)
    assert np.all(sizes[500:] > 0.1)


def test_unrepresentable_bounded_draw():
    """A lower cut can leave too little float64 range for sampled sizes."""
    np.random.seed(2)
    with pytest.raises(ValueError, match="finite"):
        get_lognormal_sample_distribution(
            np.array([1e308]),
            np.array([2.0]),
            np.ones(1),
            100,
            lower_bound=1e308,
        )


def test_unbounded_underflow_preserves_single_mode_rng():
    """Positive replacements and the following draw match the original RNG."""
    scale = np.nextafter(0.0, 1.0)
    np.random.seed(1)
    expected = lognorm.rvs(s=np.log(1.5), scale=scale, size=1000)
    zeros = expected == 0
    expected[zeros] = np.random.choice(expected[~zeros], size=zeros.sum())
    following = np.random.random()
    np.random.seed(1)
    actual = get_lognormal_sample_distribution(
        np.array([scale]), np.array([1.5]), np.ones(1), 1000
    )
    np.testing.assert_array_equal(actual, expected)
    assert np.random.random() == following


def test_concentrated_tail_has_correct_first_float_probability():
    """Resolve mass within one float of the cut even in a wide interval."""
    lower = 1e-7
    gsd = 1.00000001
    np.random.seed(7)
    sizes = get_lognormal_sample_distribution(
        np.array([5e-8]),
        np.array([gsd]),
        np.ones(1),
        40_000,
        lower_bound=lower,
        upper_bound=2e-7,
    )
    # Integrate the density in units of float spacing above the cutoff.
    # Rounding onto the open endpoint also gives the first allowed float.
    step = np.spacing(lower) / lower

    def density(steps):
        offset = np.log1p(steps * step)
        exponent = -offset * (np.log(2) + offset / 2) / np.log(gsd) ** 2
        return np.exp(exponent - offset)

    # At 100 spacings the density has fallen by more than 39 orders.
    expected = quad(density, 0, 1.5)[0] / quad(density, 0, 100)[0]
    observed = np.mean(sizes == np.nextafter(lower, np.inf))
    assert abs(observed - expected) < 0.015


@pytest.mark.parametrize("gsd", [1.5, 1e40, 1e300])
def test_finite_interval_at_float_maximum(gsd):
    """An almost uniform, very distant interval must stay finite."""
    upper = np.finfo(float).max
    lower = upper * (1 - 2.5e-11)
    np.random.seed(2)
    sizes = get_lognormal_sample_distribution(
        np.ones(1),
        np.array([gsd]),
        np.ones(1),
        10_000,
        lower_bound=lower,
        upper_bound=upper,
    )
    assert np.all((max(0, lower) < sizes) & (sizes <= upper))
    midpoint = lower + (upper - lower) / 2
    assert abs(np.mean(sizes <= midpoint) - 0.5) < 0.03


def test_nearly_monodisperse_mode_retains_spread():
    """Adding tiny offsets to the logarithm of the scale loses all variation."""
    scale = 1e-7
    gsd = np.nextafter(1.0, 2.0)
    np.random.seed(4)
    sizes = get_lognormal_sample_distribution(
        np.array([scale]), np.array([gsd]), np.ones(1), 10_000, upper_bound=1.0
    )
    # Rounding puts the central half-step on either side at the median.
    assert np.mean(sizes < scale) > 0.35
    assert np.mean(sizes > scale) > 0.35
