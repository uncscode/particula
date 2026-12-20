"""Bounded CUDA reductions for the two-effect development screen only."""

import numpy as np
import warp as wp
from scipy.stats import t

DEVICE = "cuda:0"
_D = wp.float64
_MAGNITUDE = wp.constant(wp.int64(2**63 - 1))


@wp.kernel(enable_backward=False)
def _reduce(x: wp.array2d(dtype=_D), out: wp.array2d(dtype=_D)):
    j = wp.tid()
    total = _D(0)
    peak = _D(0)
    for i in range(x.shape[0]):
        total += x[i, j]
        peak = wp.max(peak, wp.abs(x[i, j]))
    mean = total / _D(x.shape[0])
    ss = _D(0)
    for i in range(x.shape[0]):
        diff = x[i, j] - mean
        ss += diff * diff
    out[0, j] = mean
    out[1, j] = wp.sqrt(ss / _D(x.shape[0] - 1))
    out[2, j] = peak


def stats(values):
    """Return column means, sample SDs and maximum absolute values."""
    if not np.isfinite(values).all() or len(values) != 32:
        raise ValueError("Expected 32 finite rows")
    x = wp.array(values, dtype=_D, device=DEVICE)
    out = wp.full((3, x.shape[1]), value=np.nan, dtype=_D, device=DEVICE)
    wp.launch(_reduce, x.shape[1], [x, out], device=DEVICE)
    wp.synchronize_device(DEVICE)
    result = out.numpy()
    if not np.isfinite(result).all():
        raise ArithmeticError("Incomplete reduction")
    return result


@wp.kernel(enable_backward=False)
def _resample(
    effects: wp.array(dtype=wp.vec2d),
    words: wp.array2d(dtype=wp.uint64),
    area: wp.array(dtype=_D),
    sink: wp.array(dtype=_D),
):
    r = wp.tid()
    total = wp.vec2d(_D(0))
    for i in range(4):
        word = words[r, i]
        for j in range(8):
            # Disjoint five-bit indices. Keep both effects of each path.
            index = (word >> wp.uint64(5 * j)) & wp.uint64(31)
            total += effects[int(index)]
    area[r] = total[0] / _D(32)
    sink[r] = total[1] / _D(32)


@wp.kernel(enable_backward=False)
def _flip_negative(keys: wp.array(dtype=wp.int64)):
    # Signed radix sort already places negative doubles first. Reverse
    # their magnitude bits before sorting and undo the transform after.
    i = wp.tid()
    if keys[i] < wp.int64(0):
        keys[i] = keys[i] ^ _MAGNITUDE


def bootstrap(sample, words):
    """Sort two signed binary64 bootstrap distributions on CUDA."""
    n = len(words)
    if (
        sample.shape != (32, 2)
        or not np.isfinite(sample).all()
        or words.shape != (n, 4)
        or words.dtype != np.uint64
        or not 1 <= n <= 20_000
    ):
        raise ValueError("Invalid paired sample or resampling stream")
    values = wp.array(sample, dtype=wp.vec2d, device=DEVICE)
    bits = wp.array(words, dtype=wp.uint64, device=DEVICE)
    draws = [
        wp.full(2 * n, value=np.nan, dtype=_D, device=DEVICE) for _ in range(2)
    ]
    wp.launch(_resample, n, [values, bits, *draws], device=DEVICE)
    indices = wp.zeros(2 * n, dtype=wp.int32, device=DEVICE)
    with wp.ScopedDevice(DEVICE):
        for column in draws:
            keys = column.view(wp.int64)
            wp.launch(_flip_negative, n, [keys], device=DEVICE)
            wp.utils.radix_sort_pairs(keys, indices, n)
            wp.launch(_flip_negative, n, [keys], device=DEVICE)
    wp.synchronize_device(DEVICE)
    ordered = np.column_stack([column.numpy()[:n] for column in draws])
    if not np.isfinite(ordered).all() or (np.diff(ordered, axis=0) < 0).any():
        raise ArithmeticError("Incomplete bootstrap sort")
    return ordered


def envelope(mean, sd, margin, ordered):
    """Interpolate the four adjacent ranks and widen both outer limits."""
    if ordered.shape != (20_000, 2):
        raise ValueError("Incomplete bootstrap")
    half = t.ppf(0.9875, 31) * sd / np.sqrt(32)
    student = np.stack([mean - half, mean + half])
    pos = (len(ordered) - 1) * np.array([0.0125, 0.9875])
    i = pos.astype(int)
    pct = ordered[i] + (pos - i)[:, None] * (ordered[i + 1] - ordered[i])
    low = np.minimum(student[0], pct[0]) - margin
    high = np.maximum(student[1], pct[1]) + margin
    return dict(
        student=student, percentile=pct, margin=margin, low=low, high=high
    )
