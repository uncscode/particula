"""Prospective discrimination of two radial laws in reference particles."""

import numpy as np
import polars as pl
from particula.experimental_design import calibrate_test
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import binom, binomtest

ERRORS = (0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15)
N = 135
DRAWS = 20000


def cdf(z, mix):
    """Fraction at or below z for a mixture with proportion mix at the rim."""
    t = np.maximum(1.0 - np.clip(z, 0.0, 1.0) ** 2, 0.0)
    return 1 - ((1 - mix) * t + mix) * np.sqrt(t)


def threshold(mix):
    """Smallest maximum displacement that makes the laws indistinguishable."""

    def difference(x):
        p = cdf(x, mix)
        return x - np.sqrt(max(0, 1 - (1 - p) ** (2 / 3)))

    result = minimize_scalar(
        lambda x: -difference(x),
        bounds=(0, 1),
        method="bounded",
        options=dict(xatol=1.0e-13),
    )
    z = result.x
    bound = -result.fun / 2
    assert abs(cdf(z, mix) - cdf(z - 2 * bound, 0)) < 1.0e-8
    return bound, z


def decision(mix, error):
    """Maximize the guaranteed difference in probabilities above a cutoff."""

    def contrast(t):
        return cdf(t - error, 0) - cdf(t + error, mix)

    result = minimize_scalar(
        lambda t: -contrast(t),
        bounds=(error, 1 - error),
        method="bounded",
        options=dict(xatol=1.0e-13),
    )
    t = result.x
    assert (
        contrast(t)
        >= max(contrast(np.linspace(error, 1 - error, 10001))) - 1.0e-6
    )
    return t, 1 - cdf(t - error, 0.0), 1 - cdf(t + error, mix)


def design(p0, p1):
    """Exact integer threshold, conditional on independent orientations."""
    n = np.arange(1, 5001)
    k = binom.isf(0.05, n, p0).astype(int) + 1
    fp = binom.sf(k - 1, n, p0)
    power = binom.sf(k - 1, n, p1)
    assert np.all(fp <= 0.05 + 1.0e-10) and np.all(
        binom.sf(k - 2, n, p0) > 0.05 - 1.0e-10
    )
    hit = np.flatnonzero(power >= 0.9)
    j = N - 1
    return dict(
        k=int(k[j]),
        alpha=fp[j],
        power=power[j],
        first=int(n[hit[0]]) if len(hit) else None,
        first_k=int(k[hit[0]]) if len(hit) else None,
        first_power=power[hit[0]] if len(hit) else None,
        first_alpha=fp[hit[0]] if len(hit) else None,
    )


def sample(rng, mix, error, t):
    """Simulate the projected displacement directly, one view per carrier."""
    scores = []
    for _ in range(DRAWS // 500):
        mu = rng.random((500, N))
        radial = np.cbrt(rng.random(mu.shape))
        if mix:
            radial[rng.random(mu.shape) < mix] = 1.0
        z = np.sqrt(1 - mu**2) * radial + error
        scores.extend(np.sum(z >= t, axis=1))
    assert len(scores) == DRAWS
    return np.array(scores)


def confirmation(mix, error, t, k, seeds):
    """Check the exact design, then calibrate a separate rank test."""
    calibration, null, alt = [
        sample(np.random.default_rng(s), v, offset, t)
        for s, v, offset in zip(
            seeds, (0.0, 0.0, mix), (error, error, -error), strict=True
        )
    ]
    mc = calibrate_test(calibration, null, alt, alpha=0.05)

    def tally(values):
        n = int(np.sum(values >= k))
        ci = binomtest(n, len(values)).proportion_ci(method="wilson")
        return n, ci.low, ci.high

    fp, low, high = tally(null)
    tp, lower, upper = tally(alt)
    return dict(
        mix=mix,
        error=error,
        n=DRAWS,
        fp=fp,
        fp_lo=low,
        fp_hi=high,
        tp=tp,
        tp_lo=lower,
        tp_hi=upper,
        mc_k=int(mc.threshold) + 1,
        mc_fp=int(mc.table[0, 1]),
        mc_tp=int(mc.table[1, 1]),
        mc_fp_low=mc.false_positive_interval[0],
        mc_fp_high=mc.false_positive_interval[1],
        mc_tp_low=mc.power_interval[0],
        mc_tp_high=mc.power_interval[1],
    )


def prospective():
    rows = []
    trials = []
    curves = []
    stream = np.random.SeedSequence(127911)
    for mix in (1.0, 0.5):
        bound, z = threshold(mix)
        for u in np.linspace(0, 1, 201):
            v = np.sqrt(1 - (1 - u) ** (2 / 3))
            s = brentq(lambda a, mix=mix, u=u: cdf(a, mix) - u, 0, 1)
            assert abs(s - v) <= 2 * bound + 1.0e-9
            curves.append(
                dict(
                    mix=mix,
                    probability=u,
                    volume=v,
                    alternative=s,
                    common=(s + v) / 2,
                )
            )
        for error in ERRORS:
            common = dict(
                mix=mix, error=error, overlap_at=bound, quantile_max=z, n=N
            )
            if error >= bound:
                rows.append(dict(**common, separable=False))
                continue
            t, p0, p1 = decision(mix, error)
            rule = design(p0, p1)
            k = rule["k"]
            # A completely shared orientation and radius in groups of five.
            fp_cluster = binom.sf((k - 1) // 5, N // 5, p0)
            power_cluster = binom.sf((k - 1) // 5, N // 5, p1)
            # 5% arbitrary replacements under each model, independent draws.
            contaminated = design(0.95 * p0 + 0.05, 0.95 * p1)
            rows.append(
                dict(
                    **common,
                    separable=True,
                    t=t,
                    p0=p0,
                    p1=p1,
                    **rule,
                    cluster_alpha=fp_cluster,
                    cluster_power=power_cluster,
                    contaminated_power=contaminated["power"],
                )
            )
            trials.append(confirmation(mix, error, t, k, stream.spawn(3)))
    return dict(
        prospective=pl.DataFrame(rows, infer_schema_length=None),
        confirmation=pl.DataFrame(trials),
        quantiles=pl.DataFrame(curves),
    )
