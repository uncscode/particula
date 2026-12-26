"""Check propagated errors against direct influence sums and known cases."""

import numpy as np
import pytest

pytest.importorskip("warp")

import large_sample as ls  # noqa: E402
from feasibility import allowance  # noqa: E402
from metrics_gpu import METRICS  # noqa: E402
from numpy.testing import assert_allclose, assert_array_equal  # noqa: E402


def _samples(seed=1, n=400):
    """Make correlated synthetic rows with unequal group sizes."""
    rng = np.random.default_rng(seed)
    result = []
    for g in range(7):
        x = rng.gamma(4, 0.05, (n + 30 * g, 1, 32)) + 0.2
        x = x + rng.normal(0.002 * g, 0.02, (len(x), 4, 32))
        x[..., 1] *= 10
        x[..., 2] *= 1e-31
        x[..., 4:8] *= 1e-22
        result.append(x)
    return result


def _direct(samples):
    """Evaluate all terms from plain means and the original allowances."""
    means = np.array([x.mean(axis=0) for x in samples])
    ref = dict(zip(METRICS, means[0, 0], strict=True))
    scale = np.array([allowance(name, ref) for name in METRICS])
    result = means.copy()
    result[:, 1:] -= means[:, :1]
    result[1:, 0] -= means[0, 0]
    result[0, 0] = 0
    return result / scale


def test_points_and_blocks():
    """Match original allowances for any accumulation block length."""
    samples = _samples()
    sizes = [len(x) for x in samples]
    point, half = ls.intervals(ls.moments(samples), sizes)
    assert point.size == ls.FAMILY
    assert_allclose(point, _direct(samples), rtol=1e-11, atol=1e-13)
    other = ls.intervals(ls.moments(samples, block=37), sizes)
    assert_allclose(other[0], point, rtol=1e-11, atol=1e-13)
    assert_allclose(other[1], half, rtol=1e-10)


def test_widths_match_jackknife():
    """Delete one path at a time without using the variance formula."""
    samples = _samples(n=300)
    sizes = np.array([len(x) for x in samples])
    _, half = ls.intervals(ls.moments(samples), sizes)
    variance = np.zeros((7, 4, 32))
    truth = samples[0][:, 0].mean(axis=0)
    for g, x in enumerate(samples):
        means = np.array([y.mean(axis=0) for y in samples])
        total = x.sum(axis=0)
        rows = []
        for path in x:
            means[g] = (total - path) / (len(x) - 1)
            ref = dict(zip(METRICS, means[0, 0], strict=True))
            scale = np.array([allowance(name, ref) for name in METRICS])
            term = means.copy()
            term[:, 1:] -= means[:, :1]
            term[1:, 0] -= means[0, 0]
            term[0, 0] -= truth
            rows.append(term / scale)
        rows = np.array(rows)
        variance += (len(x) - 1) * ((rows - rows.mean(axis=0)) ** 2).mean(
            axis=0
        )
    assert_allclose(half, ls.Z * np.sqrt(variance), rtol=5e-3)


def test_unpaired_or_unshared_errors_differ():
    """Detect lost pairing and an allowance treated as exact."""
    samples = _samples()
    sizes = [len(x) for x in samples]
    m = ls.moments(samples)
    _, half = ls.intervals(m, sizes)
    broken = [x.copy() for x in samples]
    broken[3][:, 1] = np.roll(broken[3][:, 1], 1, axis=0)
    _, unpaired = ls.intervals(ls.moments(broken), sizes)
    assert (unpaired[3, 1] > 2 * half[3, 1]).all()
    assert_allclose(unpaired[3, 2:], half[3, 2:], rtol=1e-12)
    m.mean[2, 0, 0] *= 3
    wide = ls.intervals(m, sizes)[1][2, 0, 0]
    m.scale_var[:] = m.cov[:] = 0
    assert wide > 1.2 * ls.intervals(m, sizes)[1][2, 0, 0]


def test_holds_and_rejection():
    """Keep the scorer's support flags and reject unusable tables."""
    samples = _samples()
    samples[2][:, :, 31] = 0
    samples[4][:, :, 30] = 0
    samples[4][:9, :, 30] = 0.5
    samples[5] = samples[5][:127]
    flags = ls.holds(samples)
    assert flags[2, :, 31].all() and flags[4, :, 30].all() and flags[5].all()
    assert not flags[[0, 1, 3, 6]].any()
    point, half = ls.intervals(ls.moments(samples), [len(x) for x in samples])
    assert_array_equal(half[2, 1:, 31], 0)
    assert np.isfinite(point).all()
    samples[1][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        ls.moments(samples)
    with pytest.raises(ValueError, match="six cells"):
        ls.moments(samples[:6])


def test_constants_and_collapsed_intervals():
    """A constant raw variant or paired shift can be far from zero or one."""
    samples = _samples()
    samples[1][:, 2, 12] = 0.5
    samples[2][:, 0, 13] = np.arange(len(samples[2])) % 3 / 4
    samples[2][:, 3, 13] = samples[2][:, 0, 13] + 0.25
    flags = ls.holds(samples)
    assert flags[1, 2, 12] and flags[2, 3, 13]
    assert not flags[2, 0, 13]
    assert_array_equal(
        ls.collapsed(np.ones(3), np.array([0, 1e-20, 0.1])), [True, True, False]
    )
    with pytest.raises(ArithmeticError, match="Nonfinite"):
        ls.collapsed(np.ones(1), np.array([np.nan]))


def test_complete_simulation_blocks():
    """Never report more comparisons than the sampler generated."""
    from large_sample_check import BLOCK, _blocks

    assert len(_blocks(2 * BLOCK)) == 2
    for count in (0, BLOCK - 1, BLOCK + 1):
        with pytest.raises(ValueError, match="positive multiple"):
            _blocks(count)
