"""Large-sample intervals for the 896 terms in scoring.md."""

from dataclasses import dataclass

import numpy as np
from metrics_gpu import METRICS
from scipy.stats import norm

FAMILY = 896
Z = norm.isf(0.025 / FAMILY)
GROSS = [METRICS.index(name) for name in ("uptake", "release")]
# Full allowance = SLOPE * scale mean + OFFSET, following feasibility.py.
SLOPE = np.zeros(32)
OFFSET = np.full(32, 0.02)
for _name, _slope in dict(
    number=0.01, area=0.01, moment=0.03, sink=0.01, gain=0.01,
    uptake=0.01, release=0.01,
).items():  # fmt: skip
    SLOPE[METRICS.index(_name)] = _slope
    OFFSET[METRICS.index(_name)] = 0
LIMITS = np.full((7, 4, 32), 0.25)
LIMITS[1:, 0] = 1


def scales(baseline):
    """Return each metric's allowance variable from raw reference rows."""
    result = np.array(baseline)
    for name in ("sink", "gain", "uptake", "release"):
        result[..., METRICS.index(name)] = baseline[..., GROSS].sum(axis=-1)
    return result


def columns(values):
    """Return the baseline and three paired differences for each path."""
    result = np.array(values)
    result[:, 1:] -= values[:, :1]
    return result


@dataclass
class Moments:
    """Means and population (co)variances, with optional leading axes.

    mean and var have axes (..., group, variant, metric). The scale terms
    use the reference baseline only, so cov covers reference variants.
    """

    mean: np.ndarray
    var: np.ndarray
    scale: np.ndarray
    scale_var: np.ndarray
    cov: np.ndarray


def moments(samples, block=65_536):
    """Accumulate centered sums from seven (paths, 4, 32) tables."""
    if len(samples) != 7:
        raise ValueError("Expected the reference and six cells")
    means, variances = [], []
    scale = scale_var = cov = None
    for group, x in enumerate(samples):
        if x.ndim != 3 or x.shape[1:] != (4, 32) or len(x) < 2:
            raise ValueError("Expected (paths, 4, 32) metric tables")
        # Shift by one path, keeping the small shifts of large values.
        origin = columns(x[:1])
        first = scales(x[:1, 0])
        n = len(x)
        total, square = np.zeros((2, 4, 32))
        extra = np.zeros((6, 32))
        for i in range(0, n, block):
            y = columns(x[i : i + block]) - origin
            total += y.sum(axis=0)
            square += (y * y).sum(axis=0)
            if not group:
                g = scales(x[i : i + block, 0]) - first
                extra[0] += g.sum(axis=0)
                extra[1] += (g * g).sum(axis=0)
                extra[2:] += (y * g[:, None]).sum(axis=0)
        if not (np.isfinite(total).all() and np.isfinite(square).all()):
            raise ValueError("Nonfinite metrics")
        mean = total / n
        means.append(origin[0] + mean)
        variances.append(np.maximum(square / n - mean**2, 0))
        if not group:
            shift = extra[0] / n
            scale = first[0] + shift
            scale_var = np.maximum(extra[1] / n - shift**2, 0)
            cov = extra[2:] / n - mean * shift
    return Moments(np.array(means), np.array(variances), scale, scale_var, cov)


def points(mean, scale, truth=None):
    """Return signed terms in full-allowance units.

    A reference baseline has no independent target, so its own term is zero.
    Supply the known reference means to center it in a simulation.
    """
    allowance = SLOPE * scale + OFFSET
    if not (np.isfinite(allowance).all() and (allowance > 0).all()):
        raise ArithmeticError("Invalid allowance")
    result = np.array(mean)
    result[..., 1:, 0, :] -= mean[..., :1, 0, :]
    if truth is None:
        result[..., 0, 0, :] = 0
    else:
        result[..., 0, 0, :] -= truth
    return result / allowance[..., None, None, :]


def intervals(m, sizes):
    """Return points and half-widths from propagated sampling variances."""
    sizes = np.asarray(sizes, dtype=float)
    if sizes.shape != (7,) or not (sizes >= 2).all():
        raise ValueError("Expected seven sample sizes")
    point = points(m.mean, m.scale)
    allowance = (SLOPE * m.scale + OFFSET)[..., None, None, :]
    # Moving the shared allowance moves every term in proportion to it.
    pull = point * SLOPE
    shared = m.scale_var[..., None, None, :]
    variance = m.var / (sizes[:, None, None] - 1)
    variance += pull**2 * shared / (sizes[0] - 1)
    cov = m.cov[..., None, :, :]
    variance[..., :1, 1:, :] -= (
        2 * pull[..., :1, 1:, :] * cov[..., 1:, :] / (sizes[0] - 1)
    )
    base = m.var[..., :1, :1, :] + 2 * pull[..., 1:, :1, :] * cov[..., :1, :]
    variance[..., 1:, :1, :] += base / (sizes[0] - 1)
    return point, Z * np.sqrt(np.maximum(variance, 0)) / allowance


def collapsed(point, half):
    """Identify intervals whose ends coincide at working precision."""
    if not (np.isfinite(point).all() and np.isfinite(half).all()):
        raise ArithmeticError("Nonfinite interval")
    return point - half == point + half


def _unsupported(x):
    """Apply the archive screen to both raw and paired columns."""
    sparse = np.minimum((x != 0).sum(axis=0), (x != 1).sum(axis=0)) < 10
    return sparse | (x.min(axis=0) == x.max(axis=0))


def holds(samples):
    """Screen archived support only. New populations need separate checks."""
    return np.array(
        [
            _unsupported(x) | _unsupported(columns(x)) | (len(x) < 128)
            for x in samples
        ]
    )
