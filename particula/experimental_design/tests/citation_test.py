"""Observed credit follows the statistical calculation that returned."""

import numpy as np
import pytest
from particula import citations
from particula import experimental_design as ed


def _observed(run):
    return {
        scope
        for snap in run.cite().snapshots()
        for scope in snap.data()["observed"]
    }


def _signal(values):
    return ed.Signals([0, 1], ("mass",), ("kg",), np.array(values)[:, None])


def _campaigns(effect, truth, count, rng):
    return rng.normal(effect * (truth == "alternative"), size=count)


def test_fit_and_calibrated_power():
    """A fitted constant with known errors needs no simulation references."""
    power_works = {
        "PhipsonSmyth2010",
        "Romano2019Quantiles",
        "Morris2019Simulation",
        "Wilson1927",
    }
    with citations.collect() as fit:
        result = ed.fit_observations(
            _signal([1, 3]),
            {"constant": lambda x: _signal([x[0], x[0]])},
            covariance=[[1]],
            starts=[[0]],
        )["constant"]
    assert result.train_score == pytest.approx(1)
    np.testing.assert_allclose(result.parameter_covariance, [[0.5]])
    works = fit.cite().data()["works"]
    assert {
        "Do2008Gaussian",
        "SciPyLeastSquares",
        "CeresCovariance",
    } <= works.keys()
    assert power_works.isdisjoint(works)
    assert "design.conditional" not in _observed(fit)

    def simulate():
        return ed.evaluate_designs(
            {"run": 1}, _campaigns, campaigns=19, seed=2116
        )["run"]

    baseline = simulate()
    with citations.collect() as power:
        calibrated = simulate()
    # One rank out of twenty rejects. Independently draw the three sets.
    streams = np.random.SeedSequence(2116).spawn(1)[0].spawn(3)
    reference, null, alt = [
        np.random.default_rng(child).normal(shift, size=19)
        for child, shift in zip(streams, (0, 0, 1), strict=True)
    ]
    assert baseline.threshold == calibrated.threshold == max(reference)
    np.testing.assert_array_equal(baseline.table, calibrated.table)
    assert calibrated.power == np.mean(alt > max(reference))
    assert calibrated.false_positive_rate == np.mean(null > max(reference))
    works = power.cite().data()["works"]
    assert power_works <= works.keys()
    assert {"Do2008Gaussian", "SciPyLeastSquares"}.isdisjoint(works)


def test_ties_and_selection():
    """Ties enter the p-value numerator and never exceed the cutoff."""
    scores = [0, 1, 1]
    with citations.collect() as rank:
        assert ed.monte_carlo_pvalue(scores, 1) == 0.75
    assert _observed(rank) == {"design.pvalue"}
    with citations.collect() as power:
        result = ed.calibrate_test(scores, [1, 2], [2, 2], alpha=0.5)
    assert result.threshold == 1
    assert result.false_positive_rate == 0.5
    assert result.power == 1
    assert "design.calibration" in _observed(power)
    assert "design.pvalue" not in _observed(power)
    with citations.collect() as small:
        assert np.isinf(ed.calibrate_test(scores, [2], [2]).threshold)
    assert "design.calibration" in _observed(small)
    with citations.collect() as selection:
        assert ed.rank_candidates({"x": 0, "y": 0}, minimum_gap=0) is None
        assert ed.rank_candidates({"x": 0, "y": 1}, minimum_gap=1) is None
        targets = dict(target_power=1, maximum_false_positive_rate=0.5)
        assert ed.qualifying_designs({"a": result}, **targets) == ()
        assert ed.qualifying_designs(
            {"a": result}, use_intervals=False, **targets
        ) == ("a",)
    assert _observed(selection) == {
        "design.gap",
        "design.limits",
        "design.points",
    }


def test_fixed_and_grid_predictions():
    """Condition on training residuals only for a joint Gaussian fit."""
    with citations.collect() as fixed:
        result = ed.fit_observations(
            _signal([1, 3]),
            {"zero": lambda _: _signal([0, 0])},
            covariance=[[1, 0.5], [0.5, 1]],
            starts=[[]],
            heldout=[[False], [True]],
        )["zero"]
    assert result.heldout_score == pytest.approx(0.5 * 2.5**2 / 0.75)
    assert _observed(fixed) == {"design.gaussian", "design.conditional"}
    with citations.collect() as independent:
        result = ed.fit_observations(
            _signal([1, 3]),
            {"zero": lambda _: _signal([0, 0])},
            covariance=[[1]],
            starts=[[]],
            heldout=[[False], [True]],
        )["zero"]
    assert result.heldout_score == 4.5
    assert _observed(independent) == {"design.gaussian"}
    with citations.collect() as grid:
        scores = ed.score_template_bank(
            [[[1]]], [[[2]]], [[[[0]], [[2]]]], scale=[1]
        )
    np.testing.assert_array_equal(scores, [[2]])
    assert _observed(grid) == {"design.templates"}


def test_discard_partial_results():
    """A later failure discards earlier successful fits and calibrations."""
    with citations.collect() as failed:
        with pytest.raises(ValueError, match="nonfinite predictions"):
            ed.fit_observations(
                _signal([1, 2]),
                {
                    "a": lambda _: _signal([0, 1]),
                    "b": lambda _: _signal([0, np.nan]),
                },
                covariance=[[1]],
                starts=[[0]],
            )
        with pytest.raises(ValueError, match="finite score"):
            ed.evaluate_designs(
                {"a": 1, "b": np.nan}, _campaigns, campaigns=19, seed=2116
            )
        assert ed.evaluate_designs({}, _campaigns, campaigns=1, seed=5) == {}
    assert not _observed(failed)


def test_simulated_measurements_and_contrast():
    """Only active measurement terms contribute to observed credit."""
    expected = _signal([1, 3])
    with citations.collect() as clean:
        ed.InstrumentUncertainty(["mass"]).observe(expected, seed=1)
    assert not _observed(clean)
    detector = ed.InstrumentUncertainty(
        ["mass"], reading_cov=[[1]], counts_per_unit=[10]
    )
    baseline = detector.observe(expected, seed=1)
    with citations.collect() as noisy:
        sample = detector.observe(expected, seed=1)
    np.testing.assert_array_equal(
        sample.observed.values, baseline.observed.values
    )
    assert _observed(noisy) == {
        "design.noise",
        "design.counts",
        "design.streams",
    }
    with citations.collect() as contrast:
        effect = ed.signal_contrast(expected, [[-1], [1]], np.eye(2))
    assert effect.standard_error == pytest.approx(np.sqrt(2))
    assert _observed(contrast) == {"design.contrast"}


def test_exposure_and_digitization():
    """Point samples skip quadrature, and a detection limit follows rounding."""
    from particula.dynamics import Dilution, DilutionStrategy
    from particula.dynamics.tests.native_runnable_test import state

    response = ed.StateResponse(
        "number",
        "m^-3",
        ("particles",),
        lambda s: s.particles.number_density[0],
    )
    process = Dilution(DilutionStrategy(0.2))
    with citations.collect() as point:
        ed.predict(state(), process, [0], [response], time_step=1)
    assert "design.exposure" not in _observed(point)
    with citations.collect() as mean:
        ed.predict(state(), process, [[0, 1]], [response], time_step=1)
    assert "design.exposure" in _observed(mean)
    with citations.collect() as digitized:
        sample = ed.InstrumentUncertainty(
            ["mass"], resolution=[1], detection_limit=[2]
        ).observe(_signal([0.5, 1.5]), seed=1)
    np.testing.assert_array_equal(sample.observed.values, [[np.nan], [2]])
    assert _observed(digitized) == {"design.rounding", "design.censoring"}


def test_rank_deficient_fit():
    """An unconstrained flat prediction returns no parameter covariance."""
    with citations.collect() as run:
        result = ed.fit_observations(
            _signal([0, 1]),
            {"fixed": lambda _: _signal([0, 0])},
            covariance=[[1]],
            starts=[[1]],
        )["fixed"]
    assert result.parameter_covariance is None
    assert _observed(run) == {"design.gaussian", "design.least_squares"}
