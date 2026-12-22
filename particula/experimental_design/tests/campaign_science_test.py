"""Analytical checks for synthetic chamber experiments and model comparison."""

from statistics import NormalDist

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula import experimental_design as ed
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.tests.native_runnable_test import state
from particula.experimental_design.inference import _CovarianceBlock


def test_training_geometry_with_a_withheld_channel():
    """Whitening preserves the precision metric of the training channels.

    NIST/SEMATECH (2012), §6.5.4.2, https://doi.org/10.18434/M32189.
    Synthetic diameter errors in nm have marginal training covariance
    [[4,2],[2,10]]. Its inverse is [[10,-2],[-2,4]] / 36. Compare the
    inner products of two residual vectors to avoid fixing a whitening
    basis. A withheld reading cannot sharpen the training precision.
    """
    block = _CovarianceBlock(
        np.array([[4, 1, 2], [1, 3, -1], [2, -1, 10]]),
        np.ones(3, dtype=bool),
        np.array([False, True, False]),
        3,
    )
    first = block.whiten(np.array([[1, 2, 3], [4, 15, -7]]))
    second = block.whiten(np.array([[8, 3, 1], [2, -20, 4]]))
    # (4, -7) and (2, 4) have coordinates (2, -3) and (1, 1)
    # along the independent errors in X=2u, Y=u+3v.
    white = np.stack([first, second])
    assert_allclose(white @ white.T, [[13, -1], [-1, 2]], rtol=2e-14, atol=0)


def test_conditional_score_combines_unequal_training_blocks():
    """Each holdout conditions only on the training errors in its own scan.

    NIST/SEMATECH (2012), §6.5.4.2, https://doi.org/10.18434/M32189.
    For synthetic Gaussian diameters (nm) subtracting cov(H,T)/var(T)
    times training error T from held error H removes their correlation.
    The first scan only trains. The next innovations are 9 - 4/2 = 7
    and 7 - (-3)(-1/3) = 6, with variances 5 - 1 and 10 - 1 nm².
    Scan four has just a holdout, 5 nm with variance 16 nm². Scan five
    withholds both channels. Its errors (4,-7) = (2u,u+3v) for u=2
    and v=-3 in independent standard units, adding (4+9)/2 to the score.
    """
    data = ed.Signals(
        [0, 1, 3, 4, 6],
        ("a", "b"),
        ("nm", "nm"),
        [[10, 10], [10, 10], [10, 10], [np.nan, 10], [10, 10]],
    )
    forecast = ed.Signals(
        data.schedule,
        data.names,
        data.units,
        [[11, 12], [14, 19], [17, 7], [np.nan, 15], [14, 3]],
    )
    fit = ed.fit_observations(
        data,
        {"fixed": lambda _: forecast},
        starts=[[]],
        covariance=[
            [[1, 0], [0, 1]],
            [[4, 2], [2, 5]],
            [[10, -3], [-3, 9]],
            [[1, 0], [0, 16]],
            [[4, 2], [2, 10]],
        ],
        heldout=[
            [False, False],
            [False, True],
            [True, False],
            [False, True],
            [True, True],
        ],
    )["fixed"]
    assert_allclose(
        fit.heldout_score,
        (49 / 4 + 36 / 9 + 25 / 16 + 13) / 2,
        rtol=2e-14,
        atol=0,
    )


def test_growth_rate_bound_requires_refitting_initial_diameter():
    """Constrained growth changes the intercept and invalidates free errors.

    NIST/SEMATECH (2012), §6.5.4.2, https://doi.org/10.18434/M32189.
    Synthetic independent 1 nm errors give equal weights. At any fixed
    slope the fitted line passes through (1 s, 14 nm). The unconstrained
    4 nm/s exceeds the allowed 1 nm/s, so the minimum is at the upper
    bound with intercept 13 nm. The local unconstrained covariance is
    unavailable at an active bound under Particula's CandidateFit contract
    (Particula, 2026, https://github.com/uncscode/particula/blob/95ce335536bb2705bc5970d75dfff6a4ab6525a5/particula/experimental_design/inference.py).
    """
    data = ed.Signals([0, 1, 2], ("diameter",), ("nm",), [[10], [14], [18]])

    def growth(parameters):
        initial, rate = parameters
        return ed.Signals(
            data.schedule,
            data.names,
            data.units,
            initial + rate * data.schedule[:, 1:],
        )

    fit = ed.fit_observations(
        data,
        {"growth": growth},
        starts=[[11, 0.5]],
        bounds=([0, 0], [30, 1]),
        covariance=[[1]],
    )["growth"]
    # Allow for the finite-difference Jacobian and optimizer stopping error.
    assert_allclose(fit.parameters, [13, 1], rtol=1e-7, atol=0)
    assert_allclose(fit.residuals, [[3], [0], [-3]], rtol=0, atol=1e-6)
    assert_allclose(fit.train_score, 9, rtol=1e-7, atol=0)
    assert fit.parameter_covariance is None


def test_wilson_limits_invert_the_binomial_score_at_both_extremes():
    """Even zero errors in finite validation leave a nonzero error ceiling.

    NIST/SEMATECH (2012), §7.2.4.1, https://doi.org/10.18434/M32189.
    For n independent synthetic trials, solve n(p_hat-p)² = z²p(1-p)
    at p_hat = 0 and 1. At an interior fraction the signed score must
    reach opposite 95% critical values at the two limits.
    """
    z = NormalDist().inv_cdf(0.975)
    n = 13
    # One calibration score at alpha=1/2 sets the strict cutoff at zero.
    none = np.zeros(n)
    all_calls = np.ones(n)
    extremes = ed.calibrate_test([0], none, all_calls, alpha=0.5)
    partial = ed.calibrate_test([0], none, np.arange(n) < 3, alpha=0.5)
    upper = z**2 / (n + z**2)
    assert_allclose(
        extremes.false_positive_interval, [0, upper], rtol=2e-14, atol=1e-15
    )
    assert_allclose(
        extremes.power_interval, [1 - upper, 1], rtol=2e-14, atol=1e-15
    )
    limits = np.array(partial.power_interval)
    scores = (3 - n * limits) / np.sqrt(n * limits * (1 - limits))
    assert_allclose(scores, [z, -z], rtol=2e-14, atol=0)


def test_counting_conserves_events_across_concentration_units():
    """Equivalent sampling volumes must give the same Poisson counts.

    NIST/SEMATECH (2012), §1.3.6.6.19, https://doi.org/10.18434/M32189.
    Synthetic concentrations of 34, 12.125 and 5.125 cm⁻³ in 0.25, 2 and
    4 cm³ give means of 8.5, 24.25 and 20.5 events. Reproduce the same
    draws using unit volumes at these means and the same seed. Integral
    events distinguish counts from their nonintegral expectations.
    """

    def measure(concentrations, volumes, unit):
        data = ed.Signals(
            [1, 4, 6],
            ("diameter", "number"),
            ("nm", unit),
            np.column_stack(([19, 22, 25], concentrations)),
        )
        instrument = ed.InstrumentUncertainty(
            ["number", "diameter"],
            counts_per_unit=np.column_stack((volumes, np.zeros(3))),
        )
        readings = instrument.observe(data, seed=17).observed.values
        assert_array_equal(readings[:, 0], [19, 22, 25])
        return readings[:, 1]

    events = measure([8.5, 24.25, 20.5], np.ones(3), "cm^-3")
    assert_array_equal(events, np.rint(events))
    # The fixed draw must exercise the conversion with nonzero counts.
    assert np.all(events >= 0) and events.sum() > 0
    for scale, unit in [(1, "cm^-3"), (1e6, "m^-3")]:
        volumes = np.array([0.25, 2, 4]) / scale
        density = measure(np.array([34, 12.125, 5.125]) * scale, volumes, unit)
        assert_allclose(density * volumes, events, rtol=2e-14, atol=0)


@pytest.mark.stochastic
def test_detector_shot_noise_at_constant_concentration():
    """Check absolute event rate and shot noise in one seeded time series.

    NIST/SEMATECH (2012), §1.3.6.6.19, https://doi.org/10.18434/M32189.
    A synthetic 4 cm³ sample at 5.125 cm⁻³ has mean λ = 20.5 counts.
    For Poisson X, E[(X-λ)²] = λ and kurtosis 3 + 1/λ gives
    Var[(X-λ)²] = 2λ² + λ. Allow six standard errors for each average
    across independent readings, without fixing the random sequence.
    """
    n = 1024
    expected = ed.Signals(
        np.arange(n), ("number",), ("cm^-3",), np.full((n, 1), 5.125)
    )
    instrument = ed.InstrumentUncertainty(["number"], counts_per_unit=[4])
    counts = 4 * instrument.observe(expected, seed=17).observed.values[:, 0]
    mean = 20.5
    assert abs(counts.mean() - mean) < 6 * np.sqrt(mean / n)
    noise = np.mean((counts - mean) ** 2)
    assert abs(noise - mean) < 6 * np.sqrt((2 * mean**2 + mean) / n)


def test_realized_abundance_and_flush_rate_control_the_forecast():
    """A realized chamber preparation sets both amplitude and half-life.

    Particula (2026), Draw preparations and measurements,
    https://github.com/uncscode/particula/blob/95ce335536bb2705bc5970d75dfff6a4ab6525a5/docs/guide/experimental-design.md
    In a synthetic well-mixed chamber, equal clean inflow and exhaust
    give dN/dt = -(Q/V)N. With Q/V = ln(2)/2 s⁻¹ each two seconds
    halves the density. The realized sample starts with 12 particles
    in 0.25 m³. An ideal detector reports the realized values unchanged.
    """
    initial = state(volume=0.25)
    initial.particles.population[:] = [2, 2]

    def prepare(sample, _process, _rng):
        sample.particles.population *= 3
        return sample, Dilution(DilutionStrategy(np.log(2) / 2))

    number = ed.StateResponse(
        "number",
        "m^-3",
        ("particles",),
        lambda sample: sample.particles.number_density[0],
    )
    run = ed.simulate_experiment(
        initial,
        Dilution(DilutionStrategy(0.1)),
        [0, 2, 6],
        [number],
        ed.InstrumentUncertainty(["number"]),
        time_step=1,
        seed=31,
        realize=prepare,
    )
    assert_allclose(run.expected.values, [[48], [24], [6]], rtol=2e-14, atol=0)
    assert_array_equal(run.observed.values, run.expected.values)
    assert_array_equal(initial.particles.population, [[2, 2]])
