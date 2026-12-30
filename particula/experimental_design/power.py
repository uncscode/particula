"""Finite-simulation calibration and power of process-discrimination tests."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest

from particula.citations._collection import attempt, mark, successful


def _scores(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Supply one finite score per independent campaign")
    return values


def _interval(calls):
    interval = binomtest(int(calls.sum()), calls.size).proportion_ci(
        confidence_level=0.95, method="wilson"
    )
    return float(interval.low), float(interval.high)


@dataclass(frozen=True)
class PowerResult:
    """Rows are null/alternative truth, columns retain/reject the null.

    Wilson intervals describe fresh Monte Carlo trials conditional on the
    realized calibration threshold and the assumed data-generating models.
    """

    threshold: float
    table: np.ndarray
    false_positive_rate: float
    power: float
    false_positive_interval: tuple[float, float]
    power_interval: tuple[float, float]


@successful("design.power")
def calibrate_test(
    calibration_scores, null_scores, alternative_scores, *, alpha=0.05
):
    """Calibrate a one-sided Monte Carlo test and validate it on fresh draws.

    Supply independent groups of scalar campaign scores with large values
    favoring the alternative. Include all fitting, channel selection and
    search within each campaign score. Under exchangeable null draws the
    order-statistic rule bounds the unconditional rejection probability by
    alpha in exact arithmetic. At a rank boundary, rounding before the floor
    can differ from comparing a computed p-value directly to alpha.
    For the plus-one rank see Phipson & Smyth (2010), section 4,
    doi:10.2202/1544-6115.1585 (continuous scores). For the conservative
    bound with ties see Romano et al. (2019), arXiv:1905.03222, Appendix A,
    Lemma 2. A score equal to the cutoff does not reject.
    """
    reference = _scores(calibration_scores)
    null = _scores(null_scores)
    alternative = _scores(alternative_scores)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    # At most floor(alpha*(B+1)) of the B+1 exchangeable ranks reject.
    rank = reference.size - int(np.floor(alpha * (reference.size + 1)))
    cutoff = (
        np.partition(reference, rank)[rank] if rank < reference.size else np.inf
    )
    fp, tp = null > cutoff, alternative > cutoff
    table = np.array([[np.sum(~fp), fp.sum()], [np.sum(~tp), tp.sum()]])
    table.setflags(write=False)
    mark("design.calibration")
    mark("design.wilson")
    return PowerResult(
        float(cutoff),
        table,
        float(fp.mean()),
        float(tp.mean()),
        _interval(fp),
        _interval(tp),
    )


@successful("design.pvalue")
def monte_carlo_pvalue(calibration_scores, observed_score):
    """Return the upper-tail rank p-value, counting ties and the observation."""
    scores = _scores(calibration_scores)
    if not np.isscalar(observed_score) or not np.isfinite(observed_score):
        raise ValueError("Expected a finite scalar observed score")
    return float(
        (1 + np.count_nonzero(scores >= observed_score)) / (1 + scores.size)
    )


def evaluate_designs(designs, simulate_scores, *, campaigns, seed, alpha=0.05):
    """Run the complete analysis with independent calibration and test streams.

    designs maps design names to user settings (e.g. channels, run count and
    precision). simulate_scores(settings, truth, campaigns, rng) must simulate
    and fit entire independent campaigns, returning one score per campaign.
    truth is either 'null' or 'alternative'. Results retain design order.
    """
    if (
        isinstance(campaigns, bool)
        or not isinstance(campaigns, (int, np.integer))
        or campaigns < 1
    ):
        raise ValueError("campaigns must be a positive integer")
    with attempt() as accept:
        results = {}
        for (label, settings), stream in zip(
            designs.items(),
            np.random.SeedSequence(seed).spawn(len(designs)),
            strict=True,
        ):
            scores = []
            for truth, child in zip(
                ("null", "null", "alternative"), stream.spawn(3), strict=True
            ):
                sample = _scores(
                    simulate_scores(
                        settings, truth, campaigns, np.random.default_rng(child)
                    )
                )
                if len(sample) != campaigns:
                    raise ValueError(
                        "Simulation returned the wrong number of "
                        "campaign scores"
                    )
                scores.append(sample)
            results[label] = calibrate_test(*scores, alpha=alpha)
        if results:
            mark("design.streams")
        accept()
    return results


def qualifying_designs(
    results, *, target_power, maximum_false_positive_rate, use_intervals=True
):
    """Select designs meeting both operating targets on fresh validation.

    By default compare the lower 95% Wilson power limit and upper 95% false
    positive limit to the targets. These are separate pointwise intervals.
    Validate the chosen design again if it was selected across a broad sweep.
    Set use_intervals=False to select by point estimates.
    """
    if not (0 <= target_power <= 1 and 0 <= maximum_false_positive_rate <= 1):
        raise ValueError("Operating targets must be probabilities")
    with attempt() as accept:
        chosen = []
        for name, result in results.items():
            if use_intervals:
                power = result.power_interval[0]
                false_positive = result.false_positive_interval[1]
                mark("design.limits")
            else:
                power = result.power
                false_positive = result.false_positive_rate
                mark("design.points")
            if (
                power >= target_power
                and false_positive <= maximum_false_positive_rate
            ):
                chosen.append(name)
        accept()
    return tuple(chosen)
