"""Deterministic references for observations, inference and calibration."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula import experimental_design as ed
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.tests.native_runnable_test import state
from particula.experimental_design.inference import (
    _CovarianceBlock,
    _GaussianBlocks,
    _local_covariance,
)
from particula.experimental_design.signals import covariance_factor


def test_covariance_factor_preserves_singular_mixed_unit_covariance():
    """A shared calibration error yields perfectly anticorrelated channels."""
    # A single unit-normal perturbation drives two channels with sensitivities
    # of +2e-12 kg/m³ and -7e6 m⁻³. The third channel is noise-free.
    covariance = [[4e-24, -1.4e-5, 0], [-1.4e-5, 49e12, 0], [0, 0, 0]]
    amplitudes = np.array([2e-12, 7e6, 1])
    normalized = covariance_factor(covariance, 3) / amplitudes[:, None]
    assert_allclose(
        normalized @ normalized.T,
        [[1, -1, 0], [-1, 1, 0], [0, 0, 0]],
        rtol=1e-14,
        atol=0,
    )
    assert_array_equal(normalized[2], [0, 0, 0])


def test_cross_channel_contrast_uses_row_major_active_covariance():
    """Unused readings with undefined covariance contribute nothing."""
    observations = ed.Signals(
        [0, 4],
        ("upstream", "downstream"),
        ("nm", "nm"),
        [[10, np.nan], [np.nan, 16]],
    )
    covariance = np.full((4, 4), np.nan)
    covariance[np.ix_([0, 3], [0, 3])] = [[9, 2], [2, 4]]
    effect = ed.signal_contrast(
        observations,
        [[-1, 0], [0, 1]],
        covariance,
        confidence=0.6826894921370859,
    )
    # Delta = 16 - 10 nm, sigma² = 9 + 4 - 2×2 nm². A central Gaussian
    # interval with the selected confidence spans one sigma either side.
    assert effect.estimate == 6 and effect.unit == "nm"
    assert_allclose(effect.standard_error, 3, rtol=1e-14, atol=0)
    assert_allclose(effect.interval, [3, 9], rtol=1e-14, atol=0)


def test_local_covariance_retains_off_diagonal_fit_uncertainty():
    """Known observation variance yields inverse information in two parameters."""
    jacobian = np.array([[2.0, 1.0], [0.0, 3.0], [1.0, -1.0]])
    fit = SimpleNamespace(
        jac=jacobian,
        x=np.array([2.0, -1.0]),
        active_mask=np.zeros(2),
    )
    # Expanding the three whitened equations gives information [[5,1],[1,11]].
    inverse_information = np.array([[11, -1], [-1, 5]]) / 54
    assert_allclose(
        _local_covariance(fit), inverse_information, rtol=1e-14, atol=0
    )


def test_heldout_gaussian_score_shifts_mean_after_training_residual():
    """A nonzero training residual changes the conditional test mean."""
    block = _CovarianceBlock(
        np.array([[4.0, 3.0], [3.0, 9.0]]),
        np.array([True, True]),
        np.array([False, True]),
        0,
    )
    residual = np.array([[4.0, 5.0]])
    # Training standardized residual is 4/2. Conditional mean of test
    # residual is 3/4 × 4, and conditional variance is 9 - 3²/4.
    assert_allclose(
        block.score_test(residual, np.array([2.0])),
        8 / 27,
        rtol=1e-14,
        atol=0,
    )


def test_fit_observations_uses_known_variances_on_training_rows():
    """An imprecise middle reading has less influence on intercept and slope."""
    times = np.arange(4, dtype=float)
    observations = ed.Signals(
        times, ("growing diameter",), ("nm",), [[1], [4], [5], [50]]
    )

    def line(parameters):
        return ed.Signals(
            times,
            observations.names,
            observations.units,
            (parameters[0] + parameters[1] * times)[:, None],
        )

    model = ed.fit_observations(
        observations,
        {"linear": line},
        covariance=np.array([1, 4, 1, 1], dtype=float)[:, None, None],
        starts=[[0, 0]],
        heldout=np.array([[False], [False], [False], [True]]),
    )["linear"]
    # Training weights (1, 1/4, 1) give slope 2 from symmetry. The
    # weighted mean at t=1 is 28/9, so its extrapolated intercept is 10/9.
    # Tolerance allows the numerical least-squares Jacobian's roundoff.
    assert_allclose(model.parameters, [10 / 9, 2], rtol=1e-7, atol=0)
    # The independent fourth reading has unit variance and residual -386/9.
    assert_allclose(model.predicted.values[3, 0], 64 / 9, rtol=1e-7)
    assert_allclose(model.heldout_score, (386 / 9) ** 2 / 2, rtol=1e-7)


@pytest.mark.parametrize(
    ("start", "background", "correlation"),
    [
        ([30, 30, 30], 0.0, 0.0),
        ([20, 60, 20], 0.0, 0.0),
        ([30, 30, 30], 500.0, 0.0),
        ([90, 30, 90], 500.0, 0.9),
    ],
)
def test_redundant_total_leaves_three_bins_unresolved(
    start, background, correlation
):
    """Shifting bins by (1, -2, 1) leaves both counters and the total fixed."""
    response = np.array([[0.8, 0.5, 0.2], [0.2, 0.5, 0.8], [1.0, 1.0, 1.0]])

    def counters(bins):
        return ed.Signals(
            [0],
            ("a", "b", "total"),
            ("cm^-3",) * 3,
            [background + response @ bins],
        )

    fit = ed.fit_observations(
        counters([20, 60, 20]),
        {"bins": counters},
        covariance=4 * ((1 - correlation) * np.eye(3) + correlation),
        starts=[start],
    )["bins"]
    assert_allclose(
        fit.predicted.values - background, [[50, 50, 100]], rtol=1e-7, atol=0
    )
    assert fit.parameter_covariance is None


@pytest.mark.parametrize(
    ("start", "total", "order"),
    [
        ([30, 30, 30], 100, [0, 1, 2, 3]),
        ([20, 60, 20], 100, [0, 1, 2, 3]),
        ([30, 30, 30], 1100, [0, 1, 2, 3]),
        ([30, 30, 30], 1100, [3, 0, 1, 2]),
    ],
)
def test_correlated_zero_reference_does_not_resolve_redundancy(
    start, total, order
):
    """Undoing the whitening must not invent sensitivity in a blank channel."""
    response = np.array(
        [[0.8, 0.5, 0.2], [0.2, 0.5, 0.8], [1, 1, 1], [0, 0, 0]]
    )

    def readings(values):
        names = ("a", "b", "total", "blank")
        return ed.Signals(
            [0], tuple(names[i] for i in order), ("cm^-3",) * 4, [values[order]]
        )

    # An inconsistent total leaves nonzero residuals but the blank
    # is still insensitive to every bin, whatever its channel position.
    fit = ed.fit_observations(
        readings(np.array([50, 50, total, 0])),
        {"bins": lambda bins: readings(response @ bins)},
        covariance=2 * (np.eye(4) + 1),
        starts=[start],
    )["bins"]
    assert fit.parameter_covariance is None


def test_repeating_a_rounded_jacobian_does_not_create_information():
    """Tiny differences between redundant slopes repeat with the readings."""
    # Columns of order one, with 0.01 rounding error on a 1e6 background.
    # Duplicating rows adds no new directions to the measurement.
    jacobian = np.tile([[1.0, 1.01], [1.01, 1.0]], (10000, 1))
    fit = SimpleNamespace(jac=jacobian, x=np.ones(2), active_mask=np.zeros(2))
    assert _local_covariance(fit, relative_signal=1e6) is None


@pytest.mark.parametrize(
    ("gain", "factors"), [(1e9, [1]), (1e11, [1]), (1e11, [1, 1.5])]
)
def test_correlated_blank_survives_large_gain_in_another_channel(gain, factors):
    """Unmixing a high-gain counter must not create an independent reading."""
    response = np.array(
        [[1, 1, 1], [8 * gain, 5 * gain, 2 * gain], [0.2, 0.5, 0.8], [0, 0, 0]]
    )

    def counters(bins):
        return ed.Signals(
            np.arange(len(factors)),
            ("total", "a", "b", "blank"),
            ("1",) * 4,
            np.outer(factors, response @ bins),
        )

    fit = ed.fit_observations(
        counters([20, 60, 20]),
        {"bins": counters},
        covariance=4 * (0.9 * np.eye(4) + 0.1),
        starts=[[20, 60, 20]],
    )["bins"]
    assert fit.parameter_covariance is None


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
@pytest.mark.parametrize("background", [0.0, 500.0])
@pytest.mark.parametrize("correlation", [0.0, 0.9])
def test_independent_middle_bin_resolves_covariance_in_parameter_units(
    scale, background, correlation
):
    """Replacing the total with a middle-bin counter resolves all three bins."""
    response = np.array([[0.8, 0.5, 0.2], [0.2, 0.5, 0.8], [0.0, 1.0, 0.0]])
    units = np.array([1.0, scale, 1.0])

    def counters(parameters):
        return ed.Signals(
            [0],
            ("a", "b", "middle"),
            ("cm^-3",) * 3,
            [background + response @ (parameters / units)],
        )

    truth = np.array([20, 60, 20]) * units
    fit = ed.fit_observations(
        counters(truth),
        {"bins": counters},
        covariance=4 * ((1 - correlation) * np.eye(3) + correlation),
        starts=[truth],
    )["bins"]
    # The first bin is 4a/3 - b/3 - middle/2. Swap a and b for the last.
    # Propagate independent variances of 4 cm^-6 through these combinations.
    expected = np.array([[77, -18, -23], [-18, 36, -18], [-23, -18, 77]]) / 9
    # A common calibration shift moves the bins by (1/2, 1, 1/2) times
    # that shift. Split the variance into independent and shared parts.
    common = np.array([0.5, 1.0, 0.5])
    expected = (1 - correlation) * expected + 4 * correlation * np.outer(
        common, common
    )
    assert_allclose(
        fit.parameter_covariance,
        expected * np.outer(units, units),
        rtol=1e-7,
        atol=0,
    )


@pytest.mark.parametrize("gain", [1.0, 1e8])
def test_independent_channels_with_different_signal_scales(gain):
    """An intense channel cannot hide a separately measured parameter."""

    def readings(parameters):
        return ed.Signals(
            [0],
            ("total", "trace", "reference"),
            ("cm^-3",) * 3,
            [[gain * parameters[0], parameters[1], 1e7]],
        )

    fit = ed.fit_observations(
        readings([2, 3]),
        {"bins": readings},
        covariance=np.eye(3),
        starts=[[1, 1]],
    )["bins"]
    assert_allclose(
        fit.parameter_covariance, np.diag([gain**-2, 1]), rtol=1e-7, atol=0
    )


def test_sparse_channel_keeps_information_when_other_readings_repeat():
    """A single independent measurement still determines the first bin."""
    times = np.arange(1001)

    def readings(parameters):
        values = np.zeros((times.size, 2))
        values[0, 0] = 1e5 + parameters[0]
        values[1:, 1] = parameters[1]
        return ed.Signals(times, ("a", "b"), ("cm^-3",) * 2, values)

    fit = ed.fit_observations(
        readings([1, 1]),
        {"bins": readings},
        covariance=np.eye(2),
        starts=[[1, 1]],
    )["bins"]
    assert_allclose(
        fit.parameter_covariance, np.diag([1, 1e-3]), rtol=1e-8, atol=0
    )


def test_repeated_total_cannot_swamp_a_single_independent_reading():
    """Only the total's variance changes when the total is repeated."""
    count = 1000

    def readings(parameters):
        first, second = parameters
        values = np.full(count + 1, first + second, dtype=float)
        values[-1] = 1e5 + second
        return ed.Signals(
            np.arange(count + 1), ("count",), ("cm^-3",), values[:, None]
        )

    fit = ed.fit_observations(
        readings([2, 3]), {"bins": readings}, covariance=[[1]], starts=[[2, 3]]
    )["bins"]
    # Subtracting the second-bin reading from the average total adds
    # its unit variance and gives a covariance of -1 with the second bin.
    assert_allclose(
        fit.parameter_covariance,
        [[1 + 1 / count, -1], [-1, 1]],
        rtol=1e-7,
        atol=0,
    )


@pytest.mark.parametrize("order", [[0, 1, 2], [1, 0, 2], [2, 1, 0]])
@pytest.mark.parametrize("sign", [1, -1])
def test_tied_pivots_preserve_a_weak_contrast_across_channel_orders(
    order, sign
):
    """Three unit-length responses tie, but only two sense the contrast."""
    contrast = 2.0**-20
    common = np.sqrt(1 - contrast**2)
    response = np.array([[1, 0], [common, contrast], [common, -contrast]])
    response[2] *= sign

    def readings(parameters):
        names = ("center", "plus", "minus")
        return ed.Signals(
            [0],
            tuple(names[i] for i in order),
            ("1",) * 3,
            [response[order] @ parameters],
        )

    fit = ed.fit_observations(
        readings([0, 0]),
        {"model": readings},
        covariance=np.eye(3),
        starts=[[0, 0]],
    )["model"]
    # Adding the two symmetric contributions cancels the cross term.
    expected = np.diag([1 / (1 + 2 * common**2), 1 / (2 * contrast**2)])
    assert_allclose(fit.parameter_covariance, expected, rtol=1e-12, atol=1e-8)


def test_stationary_response_does_not_resolve_two_offsets():
    """The square of the total deviation adds no independent direction."""

    def readings(parameters):
        total = sum(parameters)
        return ed.Signals(
            [0], ("total", "square"), ("1", "1"), [[total, (total - 5) ** 2]]
        )

    fit = ed.fit_observations(
        readings([2, 3]),
        {"model": readings},
        covariance=np.eye(2),
        starts=[[2, 3]],
    )["model"]
    assert fit.parameter_covariance is None


def test_bounded_fit_cannot_separate_factors_of_a_product():
    """Two nonlinear readings of the same product leave its factors free."""

    def readings(factors):
        product = factors[0] * factors[1]
        return ed.Signals(
            [0], ("product", "square"), ("1", "1"), [[product, product**2]]
        )

    fit = ed.fit_observations(
        readings([2, 3]),
        {"product": readings},
        covariance=np.eye(2),
        starts=[[1, 2]],
        bounds=([0, 0], [10, 10]),
    )["product"]
    assert np.all((fit.parameters > 0.1) & (fit.parameters < 9.9))
    assert_allclose(fit.predicted.values, [[6, 36]], rtol=1e-7, atol=0)
    assert fit.parameter_covariance is None


def test_exponential_decay_cannot_resolve_two_additive_rates():
    """Only the net rate affects the decay, even for opposing contributions."""
    times = np.array([0.0, 1.0, 2.0, 5.0])

    def decay(rates):
        return ed.Signals(
            times, ("fraction",), ("1",), np.exp(-sum(rates) * times[:, None])
        )

    observed = decay([0.1, 0.2])
    fit = ed.fit_observations(
        observed, {"decay": decay}, covariance=[[1e-4]], starts=[[1.0, 0.0]]
    )["decay"]
    assert_allclose(fit.predicted.values, observed.values, rtol=1e-7, atol=0)
    assert fit.parameter_covariance is None


def test_resolved_but_unrepresentable_covariance_is_unavailable():
    """Changing units can push a resolved variance outside float64 range."""
    # Both scaled sensitivities equal 1e-15, but variance two is 1e320.
    fit = SimpleNamespace(
        jac=np.diag([1e-15, 1e-160]),
        x=np.array([1.0, 1e145]),
        active_mask=np.zeros(2),
    )
    assert _local_covariance(fit) is None


def test_large_step_and_sensitivity_preserve_representable_variance():
    """The variance is finite even when the unscaled rounding floor is not."""

    def readings(parameters):
        value = 2e165 * (parameters[0] - 1e150)
        return ed.Signals(
            [0], tuple("abcdefghij"), ("1",) * 10, np.full((1, 10), value)
        )

    fit = ed.fit_observations(
        readings([1e150]),
        {"model": readings},
        covariance=1e308 * np.eye(10),
        starts=[[1e150]],
    )["model"]
    # Ten independent readings with whitened sensitivity 2e11 each.
    assert_allclose(fit.parameter_covariance, [[2.5e-24]], rtol=1e-12, atol=0)


def test_small_reading_and_residual_retain_their_combined_scale():
    """The scaled sum can be representable when each term rounds to zero."""
    reading = 3 * 2.0**-532
    observed = ed.Signals(
        [0], ("a", "b", "c"), ("1",) * 3, [[2.0**16, reading, -reading]]
    )
    blocks = _GaussianBlocks(observed, 2.0**-1074 * np.eye(3), None)
    # Use the exact whitened fit to avoid overflowing the optimizer's
    # initial trust-region norm. The second parameter has two readings.
    fit = SimpleNamespace(
        x=np.array([2.0**545, 0.0]),
        jac=256.0 * np.array([[1, 0], [0, 1], [0, 1]]),
        fun=np.array([0.0, -96.0, 96.0]),
        active_mask=np.zeros(2),
    )
    assert_allclose(
        _local_covariance(fit, *blocks.rank_inputs(fit, observed.values)),
        np.diag([2.0**-16, 2.0**-17]),
        rtol=1e-14,
        atol=0,
    )


def test_small_relative_step_preserves_independent_channel():
    """A large first parameter must not erase the second rounding scale."""
    observed = ed.Signals([0], ("a", "b"), ("1", "1"), [[0, 0]])
    blocks = _GaussianBlocks(observed, np.diag([1.0, 1e-236]), None)
    fit = SimpleNamespace(
        x=np.array([1e206, 0.0]),
        jac=np.diag([1.0, 1e12]),
        fun=np.zeros(2),
        active_mask=np.zeros(2),
    )
    assert_allclose(
        _local_covariance(fit, *blocks.rank_inputs(fit, observed.values)),
        np.diag([1.0, 1e-24]),
        rtol=1e-14,
        atol=0,
    )


def test_large_reading_and_residual_preserve_representable_variance():
    """The magnitudes overflow when added before scaling the reading."""
    start = 2.0**500
    observed = 1.75 * 2.0**1023

    def readings(values):
        return ed.Signals([0], ("a", "b"), ("1",) * 2, [values])

    def model(parameters):
        change = 2.0**521 * (parameters[0] - start)
        return readings((observed - 2.0**1021) + np.array([change, -change]))

    fit = ed.fit_observations(
        readings([observed, observed]),
        {"model": model},
        covariance=2.0**1022 * np.eye(2),
        starts=[[start]],
    )["model"]
    # Opposite whitened slopes of magnitude 2**10 give information 2**21.
    assert_allclose(fit.parameter_covariance, [[2.0**-21]], rtol=1e-12, atol=0)


def test_unrepresentable_whitened_column_norm_withholds_covariance():
    """Finite entries can have a column norm outside float64 range."""
    fit = SimpleNamespace(
        jac=np.full((4, 1), 1e308), x=np.zeros(1), active_mask=np.zeros(1)
    )
    assert _local_covariance(fit, rank_jacobian=np.ones((4, 1))) is None


@pytest.mark.parametrize("contrast", [2.0**-16, 2.0**-30])
def test_weak_contrast_near_finite_difference_precision(contrast):
    """Only the difference between the two readings isolates the second bin."""

    def counters(bins):
        first, second = bins
        return ed.Signals(
            [0],
            ("a", "b"),
            ("cm^-3",) * 2,
            [[first + second, first + (1 + contrast) * second]],
        )

    fit = ed.fit_observations(
        counters([0, 0]),
        {"bins": counters},
        covariance=np.eye(2),
        starts=[[0, 0]],
    )["bins"]
    if contrast == 2.0**-30:
        assert fit.parameter_covariance is None
    else:
        # The difference has variance 2 and response contrast * second.
        assert_allclose(
            fit.parameter_covariance[1, 1], 2 / contrast**2, rtol=1e-9
        )


def test_training_cannot_resolve_two_constant_offsets():
    """Only the sum of two offsets is identifiable from repeated readings."""
    observations = ed.Signals(
        [0, 1, 2], ("diameter",), ("nm",), [[2], [4], [6]]
    )

    def constant(parameters):
        return ed.Signals(
            observations.schedule,
            observations.names,
            observations.units,
            np.full((3, 1), parameters.sum()),
        )

    model = ed.fit_observations(
        observations,
        {"offsets": constant},
        covariance=[[4.0]],
        starts=[[0, 0]],
    )["offsets"]
    # The two equal Jacobian columns leave the difference unconstrained.
    # At the common mean the standardized residuals are +1, 0 and -1.
    assert model.parameter_covariance is None
    assert model.heldout_score is None
    assert_allclose(model.predicted.values, 4.0, rtol=1e-7)
    assert_allclose(model.train_score, 1.0, rtol=1e-12)


def test_calibration_rejects_only_eligible_exchangeable_null_ranks():
    """For eight distinct ranks and alpha below 1/4, only the largest rejects."""
    scores = np.array([3.0, 9.0, 0.0, 7.0, 1.0, 4.0, 2.0, 6.0])
    calls = []
    for index, held_out in enumerate(scores):
        result = ed.calibrate_test(
            np.delete(scores, index), [held_out], [20.0], alpha=0.24
        )
        calls.append(result.table[0, 1])
    assert_array_equal(calls, [0, 1, 0, 0, 0, 0, 0, 0])


def test_monte_carlo_tail_counts_every_tied_score_and_the_observation():
    """Ties carry multiplicity, and the smallest attainable p-value is finite."""
    scores = [2.0, 0.0, 2.0, 1.0, 2.0, 5.0, 4.0]
    assert ed.monte_carlo_pvalue(scores, 2.0) == 6 / 8
    assert ed.monte_carlo_pvalue(scores, 6.0) == 1 / 8


def test_qualifying_designs_check_the_upper_false_positive_bound():
    """Equal point estimates can have different strength of evidence."""
    # Equal point estimates of 5% use different independent campaign counts.
    # At 95% Wilson confidence their upper bounds are about 24% and 11%.
    calibration_scores = np.arange(39)
    small = ed.calibrate_test(
        calibration_scores, np.r_[np.ones(19), 40], np.full(20, 50)
    )
    large = ed.calibrate_test(
        calibration_scores, np.r_[np.ones(95), np.full(5, 40)], np.full(100, 50)
    )
    designs = {"limited": small, "replicated": large}
    kwargs = dict(target_power=0.8, maximum_false_positive_rate=0.15)
    assert ed.qualifying_designs(designs, **kwargs) == ("replicated",)
    assert ed.qualifying_designs(designs, use_intervals=False, **kwargs) == (
        "limited",
        "replicated",
    )


def test_design_calibration_and_evaluation_use_distinct_random_streams():
    """Audit stream separation using three deterministic scores per sample."""
    calls = []

    def simulate(setting, truth, campaigns, rng):
        assert campaigns == 3
        calls.append((setting, truth, tuple(rng.bit_generator.random_raw(2))))
        if truth == "null":
            return [0, 1, 2]
        return [3, 4, 5]

    results = ed.evaluate_designs(
        {"reference": "one", "extra channel": "two"},
        simulate,
        campaigns=3,
        seed=42,
        alpha=0.27,
    )
    assert [(setting, truth) for setting, truth, _ in calls] == [
        ("one", "null"),
        ("one", "null"),
        ("one", "alternative"),
        ("two", "null"),
        ("two", "null"),
        ("two", "alternative"),
    ]
    assert len({signature for _, _, signature in calls}) == 6
    for result in results.values():
        assert_array_equal(result.table, [[3, 0], [0, 3]])


def test_detector_applies_digitization_before_its_detection_threshold():
    """The cutoff uses digitized signals in the detector's channel order."""
    data = ed.Signals(
        [0, 3],
        ("mass", "diameter"),
        ("µg/m³", "nm"),
        [[2.11, 0.76], [1.99, 0.74]],
    )
    detector = ed.InstrumentUncertainty(
        ["diameter", "mass"],
        resolution=[0.5, 0.25],
        detection_limit=[1.0, 2.0],
    )
    result = detector.observe(data, seed=0)
    assert result.observed.names == data.names
    assert_array_equal(result.censored, [[False, False], [False, True]])
    assert_array_equal(result.observed.values, [[2, 1], [2, np.nan]])


def test_prediction_averages_a_nonlinear_response_within_overlapping_exposures():
    """Dilution halves number every second before a quadratic observation."""
    initial = state(volume=0.002)
    number_initial = initial.particles.population.sum() / 0.002

    def binary_signal(snapshot):
        return float(snapshot.particles.number_density[0]) ** 2

    response = ed.StateResponse(
        "pair density", "m^-6", ("particles",), binary_signal
    )
    sample = ed.predict(
        initial,
        Dilution(DilutionStrategy(np.log(2))),
        [[0, 2], [1, 3], [4, 4]],
        [response],
        time_step=1,
    )
    # The squared signal drops by 1/4 per second. Trapezoid weights over
    # each two-second exposure are (1, 2, 1)/4 on the sampled signal.
    assert_allclose(
        sample.values[:, 0] / number_initial**2,
        [25 / 64, 25 / 256, 1 / 256],
        rtol=1e-13,
        atol=0,
    )
