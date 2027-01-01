"""Binned Shima sampling on Warp, one serial reference worker per box.

See Shima et al. (2009), §5.1.3, https://doi.org/10.1002/qj.441.
The stable arrays belong to one plan. Stage all boxes before publishing
either material or stream positions so a rejected batch can be retried.
"""

# mypy: disable-error-code="valid-type"

from typing import no_type_check

import warp as wp

from particula.gpu.dynamics.van_der_waals import CaptureData
from particula.gpu.kernels._statistical_coagulation_rate import (
    pair_statistical_rate,
)

# Rounded debits and residuals must be separate fp64 operations.
wp.set_module_options({"enable_backward": False, "fuse_fp": False})

F = wp.float64
U = wp.uint64
_GOLDEN = wp.constant(U(0x9E3779B97F4A7C15))
_MIX1 = wp.constant(U(0xBF58476D1CE4E5B9))
_MIX2 = wp.constant(U(0x94D049BB133111EB))
_ZERO = wp.constant(F(0.0))
_ONE = wp.constant(F(1.0))
_LIMIT = wp.constant(F(9007199254740992.0))
_TOL = wp.constant(F(1e-7))
_EPS = wp.constant(F(2.220446049250313e-16))
_SPHERE = wp.constant(F(4.1887902047863905))


@wp.struct
class Buffers:
    """Store count, dry masses, water and charge in consecutive lanes."""

    mask: wp.int32
    capture: CaptureData
    forcing: wp.array(dtype=F)
    live: wp.array3d(dtype=F)
    staged: wp.array3d(dtype=F)
    volume: wp.array(dtype=F)
    density: wp.array(dtype=F)
    grid: wp.array(dtype=F)
    table: wp.array2d(dtype=F)
    rng: wp.array(dtype=U)
    cursor: wp.array(dtype=U)
    radius: wp.array2d(dtype=F)
    bins: wp.array2d(dtype=int)
    used: wp.array2d(dtype=int)
    occupied: wp.array2d(dtype=int)
    order: wp.array2d(dtype=int)
    left: wp.array2d(dtype=int)
    right: wp.array2d(dtype=int)
    error: wp.array(dtype=int)
    tape: wp.array(dtype=F)


@no_type_check
@wp.func
def _draw(s: Buffers, box: int):
    # Private deterministic draw tape for differential tests only.
    x = s.cursor[box]
    if s.tape.shape[0] > 0:
        if x >= U(s.tape.shape[0]):
            wp.atomic_max(s.error, 0, 4)
            return _ZERO
        s.cursor[box] = x + U(1)
        return s.tape[int(x)]
    # SplitMix64, Steele, Lea & Flood (2014), doi:10.1145/2660193.2660195.
    x = x + _GOLDEN
    s.cursor[box] = x
    x = (x ^ (x >> U(30))) * _MIX1
    x = (x ^ (x >> U(27))) * _MIX2
    x = x ^ (x >> U(31))
    return F(x >> U(11)) / _LIMIT


@no_type_check
@wp.func
def _shuffle(s: Buffers, box: int, values: wp.array2d(dtype=int), n: int):
    for i in range(n - 1, 0, -1):
        j = int(_draw(s, box) * F(i + 1))
        tmp = values[box, i]
        values[box, i] = values[box, j]
        values[box, j] = tmp


@no_type_check
@wp.func
def _radius(s: Buffers, box: int, slot: int):
    volume = F(0.0)
    for lane in range(s.density.shape[0]):
        volume += s.staged[box, slot, lane + 1] / s.density[lane]
    return wp.cbrt(volume / _SPHERE)


@no_type_check
@wp.func
def _fraction(s: Buffers, box: int, slot: int, idx: int):
    low = s.grid[idx]
    high = s.grid[idx + 1]
    return (wp.clamp(s.radius[box, slot], low, high) - low) / (high - low)


@no_type_check
@wp.func
def _rate(s: Buffers, box: int, i: int, j: int):
    if s.mask != 0:
        last = s.live.shape[2] - 1
        mi = F(0.0)
        mj = F(0.0)
        for lane in range(1, last):
            mi += s.live[box, i, lane]
            mj += s.live[box, j, lane]
        if not wp.isfinite(mi) or not wp.isfinite(mj):
            return F(-1.0)
        return pair_statistical_rate(
            s.mask,
            s.radius[box, i],
            s.radius[box, j],
            mi,
            mj,
            s.live[box, i, last],
            s.live[box, j, last],
            s.forcing[0],
            s.forcing[1],
            s.forcing[2],
            s.forcing[3],
            _ZERO,
            s.capture,
        )
    a = s.bins[box, i]
    b = s.bins[box, j]
    x = _fraction(s, box, i, a)
    y = _fraction(s, box, j, b)
    if (
        s.table[a, b] == s.table[a, b + 1]
        and s.table[a, b] == s.table[a + 1, b]
        and s.table[a, b] == s.table[a + 1, b + 1]
    ):
        return s.table[a, b]
    low = (_ONE - y) * s.table[a, b] + y * s.table[a, b + 1]
    high = (_ONE - y) * s.table[a + 1, b] + y * s.table[a + 1, b + 1]
    return (_ONE - x) * low + x * high


@no_type_check
@wp.func
def _debit(a: F, b: F, k: F):
    debit = b * k
    # For normal floats, eps * smaller lies between one and two ulps.
    # Never absorb a whole donor or a one-collection residual.
    gap = wp.abs(debit - a)
    if k > _ONE and wp.floor(b) != b and gap < _ONE:
        if gap <= wp.min(debit, a) * _EPS:
            return a
    return debit


@no_type_check
@wp.func
def _collect(s: Buffers, box: int, d: int, c: int, k: F):  # noqa: C901
    a = s.live[box, d, 0]
    b = s.live[box, c, 0]
    debit = _debit(a, b, k)
    remain = a - debit
    if remain < _ZERO or wp.abs((a - remain) - debit) > _TOL * debit:
        return 3
    share = F(0.0)
    if remain == _ZERO:
        share = b / F(2.0)
        if wp.floor(b) == b:
            share = wp.floor(share)
        elif share + share != b:
            return 3
        s.staged[box, c, 0] = b - share
    s.staged[box, d, 0] = remain + share
    for lane in range(1, s.live.shape[2]):
        original = s.live[box, c, lane]
        gain = k * s.live[box, d, lane]
        product = original + gain
        if not wp.isfinite(product) or not wp.isfinite(gain):
            return 3
        if wp.abs((product - original) - gain) > _TOL * wp.abs(gain):
            return 3
        if wp.abs((product - gain) - original) > _TOL * wp.abs(original):
            return 3
        s.staged[box, c, lane] = product
        if remain == _ZERO:
            s.staged[box, d, lane] = wp.where(share > _ZERO, product, _ZERO)
    wet_mass = F(0.0)
    for lane in range(1, s.live.shape[2] - 1):
        wet_mass += s.staged[box, c, lane]
    if not wp.isfinite(wet_mass) or not wp.isfinite(_radius(s, box, c)):
        return 3
    s.used[box, d] = 1
    s.used[box, c] = 1
    return 0


@no_type_check
@wp.func
def _trial(
    s: Buffers, box: int, i: int, j: int, scale: F, dt: F, multiple: int
):
    if s.used[box, i] != 0 or s.used[box, j] != 0:
        return 0
    first = s.live[box, i, 0] >= s.live[box, j, 0]
    d = wp.where(first, i, j)
    c = wp.where(first, j, i)
    a = s.live[box, d, 0]
    b = s.live[box, c, 0]
    rate = _rate(s, box, i, j)
    if rate < _ZERO:
        return 1
    intensity = rate * a * scale * dt / s.volume[box]
    if not wp.isfinite(intensity) or (rate > _ZERO and intensity == _ZERO):
        return 1
    if intensity > _LIMIT or (multiple == 0 and intensity > _ONE):
        return 2
    if _debit(a, b, wp.ceil(intensity)) > a:
        return 2
    k = wp.floor(intensity)
    if _draw(s, box) < intensity - k:
        k += _ONE
    if k > _ZERO:
        return _collect(s, box, d, c, k)
    return 0


@no_type_check
@wp.func
def _match(s: Buffers, box: int, lo: int, hi: int, dt: F, multiple: int):
    n = int(0)
    m = int(0)
    for slot in range(s.live.shape[1]):
        if s.bins[box, slot] == lo:
            s.left[box, n] = slot
            n += 1
        elif s.bins[box, slot] == hi:
            s.right[box, m] = slot
            m += 1
    trials = wp.min(n, m)
    pairs = F(n) * F(m)
    if lo == hi:
        trials = n // 2
        pairs = F(n) * F(n - 1) / F(2.0)
    if trials == 0:
        return 0
    _shuffle(s, box, s.left, n)
    _shuffle(s, box, s.right, m)
    for t in range(trials):
        j = int(0)
        if lo == hi:
            j = s.left[box, t + trials]
        else:
            j = s.right[box, t]
        err = _trial(s, box, s.left[box, t], j, pairs / F(trials), dt, multiple)
        if err != 0:
            return err
    return 0


@no_type_check
@wp.kernel(enable_backward=False)
def stage(s: Buffers, dt: F, multiple: int):  # noqa: C901
    box = wp.tid()
    # Even after a previous failure, no live writes occur until commit.
    s.cursor[box] = s.rng[box]
    bins = s.grid.shape[0] - 1
    for idx in range(bins):
        s.occupied[box, idx] = 0
    for slot in range(s.live.shape[1]):
        for lane in range(s.live.shape[2]):
            s.staged[box, slot, lane] = s.live[box, slot, lane]
        s.used[box, slot] = 0
        s.bins[box, slot] = -1
        if s.live[box, slot, 0] > _ZERO:
            r = _radius(s, box, slot)
            if not wp.isfinite(r) or r <= _ZERO:
                wp.atomic_max(s.error, 0, 3)
                return
            s.radius[box, slot] = r
            idx = int(0)
            while idx < bins - 1 and r > s.grid[idx + 1]:
                idx += 1
            s.bins[box, slot] = idx
            s.occupied[box, idx] = 1
    size = int(0)
    for lo in range(bins):
        if s.occupied[box, lo] == 0:
            continue
        for hi in range(lo, bins):
            if s.occupied[box, hi] == 0:
                continue
            s.order[box, size] = lo * bins + hi
            size += 1
    _shuffle(s, box, s.order, size)
    for p in range(size):
        pair = s.order[box, p]
        err = _match(s, box, pair // bins, pair % bins, dt, multiple)
        if err != 0:
            wp.atomic_max(s.error, 0, err)
            return


@no_type_check
@wp.kernel(enable_backward=False)
def commit(s: Buffers):
    box, slot = wp.tid()
    if s.error[0] == 0:
        for lane in range(s.live.shape[2]):
            s.live[box, slot, lane] = s.staged[box, slot, lane]
        if slot == 0:
            s.rng[box] = s.cursor[box]
