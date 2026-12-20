"""One supplied-ticket flight for four individuals. See cuda_clock.md."""

from dataclasses import dataclass
from math import pi

import cuda_growth as growth
import numpy as np
import warp as wp
from cuda_growth import _BOX, _D, _State
from scipy.constants import Boltzmann

MAX_CLOCK = 65536
MAX_ROOT = 96
_KERNELS = {
    "brownian": 0,
    "zero": 1,
    "constant": 2,
    "linear": 3,
    "shares": 4,
    "curved": 5,
    "falling": 6,
}
_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_Rates = wp.types.vector(length=6, dtype=_D)
_PI = wp.constant(_D(pi))
_AIR = wp.constant(_D(6.502269421801076e-8))
_DIFF = wp.constant(_D(Boltzmann * 293 / (6 * pi * 1.8126042751588682e-5)))
_SPEED = wp.constant(_D(8 * Boltzmann * 293 / pi))
_SLIP = wp.constant(_D(1.257))
_SCALE = wp.constant(_D(0.4))
_DECAY = wp.constant(_D(-1.1))
_ATOL = wp.constant(_D(0.01))
_TIE = wp.constant(_D(1e-13))
_TIME_ATOL = wp.constant(_D(2e-15))
_TIME_RTOL = wp.constant(_D(2e-13))
_ROUND = wp.constant(_D(64 * np.finfo(float).eps))


@wp.struct
class _Segment:
    t: _D
    h: _D
    trial_h: _D
    start: _State
    end: _State
    left: _State
    right: _State


@wp.kernel(enable_backward=False)
def _record(
    a: wp.array(dtype=wp.vec4d),
    b: wp.array(dtype=wp.vec4d),
    initial: wp.array(dtype=_State),
    duration: _D,
    rtol: _D,
    law: int,
    limit: int,
    history: wp.array2d(dtype=_Segment),
    work: wp.array2d(dtype=int),
):
    p = wp.tid()
    counts = _segments(
        a[p], b[p], initial[p], duration, rtol, law, limit, history, p
    )
    for i in range(3):
        work[p, i] = counts[i]


@wp.func
def _segments(
    a: wp.vec4d,
    b: wp.vec4d,
    y: _State,
    duration: _D,
    rtol: _D,
    law: int,
    limit: int,
    history: wp.array2d(dtype=_Segment),
    p: int,
):
    # Stream the same RK23 trials as growth._solve into accepted segments.
    inventory = _BOX * y[4]
    members = growth._members(a, b)
    for i in range(members):
        inventory += y[i]
    atol = growth._ATOL_SCALE * rtol * inventory + growth._ATOL_FLOOR
    t = _D(0)
    h = wp.min(duration, growth._FIRST_STEP)
    count = int(0)
    for attempt in range(limit):
        h = growth._step_size(t, h, duration)
        if h <= _D(0):
            return wp.vec3i(count, attempt + 1, 2)
        delta, error, left, right, valid = growth._trial(a, b, law, t, y, h)
        end = y + delta
        ratio = growth._error(y, end, error, atol, rtol)
        if not valid or ratio < _D(0):
            return wp.vec3i(count, attempt + 1, 2)
        if ratio > _D(1):
            h *= _D(0.5)
            continue
        _, balanced = growth._audit(y, end, delta, members)
        if not balanced:
            return wp.vec3i(count, attempt + 1, 4)
        segment = _Segment()
        segment.t = t
        # Clock coordinates use the actual represented endpoints. The
        # slopes belong to the original RK trial, even if t + h rounded.
        segment.trial_h = h
        segment.h = (t + h) - t
        if h == duration - t:
            segment.h = h
        segment.start = y
        segment.end = end
        segment.left = left
        segment.right = right
        history[p, count] = segment
        count += 1
        if h == duration - t:
            return wp.vec3i(count, attempt + 1, 1)
        y = end
        t += h
        if ratio < _D(0.125):
            h *= _D(2)
    return wp.vec3i(count, limit, 3)


@wp.func
def _transport(a: _D, b: _D, film: _D):
    volume = a / _D(1400) + b / _D(1800) + film / _D(1200)
    r = wp.cbrt(growth._VOLUME_FACTOR * volume)
    kn = _AIR / r
    slip = _D(1) + kn * (_SLIP + _SCALE * wp.exp(_DECAY / kn))
    d = _DIFF * slip / r
    v = wp.sqrt(_SPEED / (a + b + film))
    path = _D(8) * d / (_PI * v)
    diameter = _D(2) * r
    diagonal = wp.sqrt(diameter * diameter + path * path)
    total = diameter + path + diagonal
    gap = _D(2) * diameter * path / total
    reach = (path + path * path / (diagonal + diameter)) / _D(2)
    reach += gap * gap / (_D(6) * total)
    return wp.vec4d(r, d, reach, v)


@wp.func
def _brownian(x: wp.vec4d, y: wp.vec4d):
    radius = x[0] + y[0]
    reach = wp.sqrt(x[2] * x[2] + y[2] * y[2])
    speed = wp.sqrt(x[3] * x[3] + y[3] * y[3])
    continuum = _D(4) * _PI * (x[1] + y[1]) * (radius + reach)
    ballistic = _PI * radius * radius * speed
    return _D(1) / (_D(1) / continuum + _D(1) / ballistic) / _BOX


@wp.func
def _pair_index(i: int, j: int):
    # Lexicographic index in the full four-member triangle.
    return i * (7 - i) // 2 + j - i - 1


@wp.func
def _rates(a: wp.vec4d, b: wp.vec4d, y: _State, time: _D, kernel: int):
    rates = _Rates()
    members = growth._members(a, b)
    if kernel == 0:
        terms = wp.mat44d()
        for i in range(members):
            terms[i] = _transport(a[i], b[i], y[i])
        # Keep fixed pair indices even with holes, e.g. (1,2) is
        # channel 3 also when the active prefix has length three.
        for i in range(members - 1):
            for j in range(i + 1, members):
                k = _pair_index(i, j)
                rate = _brownian(terms[i], terms[j])
                if not (rate > _D(0)):
                    rate = _D(-1)
                rates[k] = rate
        return rates
    if kernel == 2 and members < 4:
        if members == 3:
            rates[0] = _D(0.5)
            rates[3] = _D(0.5)
        elif members == 2:
            rates[0] = _D(1)
        return rates
    return _manufactured(time, kernel)


@wp.func
def _manufactured(time: _D, kernel: int):
    rates = _Rates()
    if kernel == 2:
        rates[1] = _D(0.5)
        rates[4] = _D(0.5)
    elif kernel == 3:
        rates[0] = _D(1) + _D(2) * time
    elif kernel == 4:
        rates[0] = _D(1) - time
        rates[5] = time
    elif kernel == 5:
        rates[0] = wp.exp(time)
    elif kernel == 6:
        rates[0] = _D(1) - time
    return rates


@wp.func
def _total(rates: _Rates):
    total = _D(0)
    for k in range(6):
        new = total + rates[k]
        if (
            not wp.isfinite(new)
            or rates[k] < _D(0)
            or (rates[k] > _D(0) and new == total)
        ):
            return _D(-1)
        total = new
    return total


@wp.func
def _sample(
    a: wp.vec4d,
    b: wp.vec4d,
    s: _Segment,
    dt: _D,
    anchor: _D,
    kernel: int,
    final: bool,
):
    # Only the physical reservoirs have dense output.
    x = dt / s.h
    z = _D(1) - x
    y = _State()
    for i in range(5):
        y[i] = (
            s.start[i]
            + x * x * (_D(3) - _D(2) * x) * (s.end[i] - s.start[i])
            + s.trial_h * x * z * (z * s.left[i] - x * s.right[i])
        )
        if dt == s.h:
            y[i] = s.end[i]
    if not growth._valid(y):
        return _D(-1)
    # Anchor interior samples at the flight start. For the declining law,
    # rounding absolute time first can erase much of the remaining rate.
    time = anchor
    if not final:
        if kernel == 6:
            return (_D(1) - anchor) - (s.t + dt)
        time = anchor + (s.t + dt)
    return _total(_rates(a, b, y, time, kernel))


@wp.struct
class _Bracket:
    start: _D
    width: _D
    left: _D
    mid: _D
    right: _D
    needed: _D


@wp.func
def _inverse(width: _D, low: _D, high: _D, target: _D):
    # The squared rate is affine in spent hazard. Normalize before squaring
    # and rationalize the quadratic root to avoid subtracting nearly equal
    # values when the crossing is just inside the bracket.
    scale = wp.max(low, high)
    area = width * (_D(0.5) * (low + high))
    if scale <= _D(0) or area <= _D(0):
        return _D(-1)
    q = wp.clamp(target / area, _D(0), _D(1))
    a = low / scale
    b = high / scale
    rate = scale * wp.sqrt((_D(1) - q) * a * a + q * b * b)
    if low + rate <= _D(0):
        return _D(-1)
    return target / (_D(0.5) * (low + rate))


@wp.func
def _spent(dt: _D, width: _D, low: _D, high: _D):
    rate = low + (high - low) * (dt / width)
    return dt * (_D(0.5) * (low + rate))


@wp.func
def _resolved(panel: _Bracket, stop: _D, threshold: _D, estimate: _D):
    # Check the actual elapsed binary64 time, including any rounding across
    # the midpoint or back to the left edge of a later panel.
    width = panel.width
    dt = stop - panel.start
    spent = _spent(wp.min(dt, width), width, panel.left, panel.mid)
    if dt > width:
        spent += _spent(dt - width, width, panel.mid, panel.right)
    return (
        wp.isfinite(stop)
        and stop > _D(0)
        and dt >= _D(0)
        and stop <= panel.start + _D(2) * width
        and wp.abs(spent - panel.needed) <= _TIE * threshold
        and (
            estimate == _D(0)
            or wp.abs(stop - estimate) <= _TIME_ATOL + _TIME_RTOL * stop
        )
    )


@wp.func
def _narrow(lo: _D, hi: _D, width: _D, low: _D, high: _D, target: _D):
    # Inverting and then evaluating can round in opposite directions.
    # Bisect a few ulps around the estimate only if they still bracket.
    seed = _inverse(width, low, high, target)
    if wp.isfinite(seed) and lo <= seed and seed <= hi:
        radius = _D(4) * growth._spacing(seed)
        lower = wp.max(lo, seed - radius)
        upper = wp.min(hi, seed + radius)
        if (
            _spent(lower, width, low, high) <= target
            and _spent(upper, width, low, high) >= target
        ):
            return lower, upper
    return lo, hi


@wp.func
def _root_time(panel: _Bracket, offset: _D, t: _D, reverse: bool):
    if reverse:
        return offset - t
    return panel.start + (offset + t)


@wp.func
def _direction(panel: _Bracket, threshold: _D, backward: wp.vec4d):
    # Prefer local inversion unless roundoff can dominate low-rate timing.
    duration = backward[0]
    tolerance = _TIME_ATOL + _TIME_RTOL * panel.start
    if duration == _D(0) or panel.right * tolerance >= _ROUND * threshold:
        return False, _D(0)
    distance = _inverse(duration, backward[1], backward[2], backward[3])
    estimate = duration - distance
    # A reverse estimate can round outside an internal panel edge. There
    # keep the forward solve and use the estimate only as a timing veto.
    pad = _D(8) * growth._spacing(duration)
    right = panel.start + _D(2) * panel.width
    inside = panel.start + pad < estimate and estimate < right - pad
    return inside, estimate


@wp.func
def _root(panel: _Bracket, threshold: _D, backward: wp.vec4d, limit: int):
    width = panel.width
    first = width * (_D(0.5) * (panel.left + panel.mid))
    offset = _D(0)
    low = panel.left
    high = panel.mid
    target = panel.needed
    reverse, estimate = _direction(panel, threshold, backward)
    if reverse:
        # Only a single affine rate spans the full reverse interval.
        width = backward[0]
        offset = width
        low = backward[1]
        high = backward[2]
        target = backward[3]
    elif target > first:
        offset = width
        low = panel.mid
        high = panel.right
        target -= first
    lo = _D(0)
    hi = width
    for k in range(limit):
        if k == 1:
            lo, hi = _narrow(lo, hi, width, low, high, target)
        t = lo + (hi - lo) * _D(0.5)
        spent = _spent(t, width, low, high)
        stop = _root_time(panel, offset, t, reverse)
        if (
            spent == target
            or stop == _root_time(panel, offset, lo, reverse)
            or stop == _root_time(panel, offset, hi, reverse)
        ):
            if t > _D(0) and _resolved(panel, stop, threshold, estimate):
                return stop, k + 1
        if spent < target:
            lo = t
        else:
            hi = t
    return _D(-1), limit


@wp.func
def _panel(
    a: wp.vec4d,
    b: wp.vec4d,
    s: _Segment,
    x: _D,
    h: _D,
    start: _D,
    end: _D,
    final: bool,
    kernel: int,
):
    half = h * _D(0.5)
    right_dt = wp.min(x + h, s.h)
    anchor = start
    if final:
        anchor = end
    left = _sample(a, b, s, x, start, kernel, False)
    mid = _sample(a, b, s, x + half, start, kernel, False)
    right = _sample(a, b, s, right_dt, anchor, kernel, final)
    first = half * (_D(0.5) * (left + mid))
    fine = first + half * (_D(0.5) * (mid + right))
    error = wp.abs(fine - half * (left + right)) / _D(3)
    return left, mid, right, fine, error


@wp.func
def _simpson(
    a: wp.vec4d,
    b: wp.vec4d,
    s: _Segment,
    x: _D,
    h: _D,
    start: _D,
    kernel: int,
    left: _D,
    mid: _D,
    right: _D,
):
    u = x + h * _D(0.25)
    v = x + h * _D(0.75)
    first = _sample(a, b, s, u, start, kernel, False)
    last = _sample(a, b, s, v, start, kernel, False)
    if first < _D(0) or last < _D(0):
        return _D(-1), _D(0)
    coarse = h * ((left + _D(4) * mid + right) / _D(6))
    fine = h * ((left + _D(4) * (first + last) + _D(2) * mid + right) / _D(12))
    return fine, wp.abs(fine - coarse)


@wp.func
def _moving(s: _Segment):
    for i in range(4):
        if s.start[i] != s.end[i] or s.left[i] != _D(0) or s.right[i] != _D(0):
            return True
    return False


@wp.func
def _width(x: _D, h: _D, duration: _D):
    # Use the distance traversed. Repeated addition can change every
    # interior width by an ulp. Keep the full rounded final remainder.
    step = growth._step_size(x, h, duration)
    if step == duration - x:
        return step
    return (x + step) - x


@wp.func
def _sum_parts(a: _D, b: _D):
    # FastTwoSum with the larger magnitude first.
    big = a
    small = b
    if wp.abs(b) > wp.abs(a):
        big = b
        small = a
    total = big + small
    return total, small - (total - big)


@wp.func
def _reached(
    kernel: int, start: _D, elapsed: _D, threshold: _D, hazard: _D, final: bool
):
    # Only resolve the side of an ambiguous interior edge. For a linear
    # decline, the mean rate is the initial rate minus half the elapsed
    # time. Retain its low bits through subtraction of the threshold.
    if (
        kernel == 6
        and not final
        and wp.abs(hazard - threshold) <= _ROUND * hazard
    ):
        left, dl = _sum_parts(_D(1), -start)
        mean, dm = _sum_parts(left, -_D(0.5) * elapsed)
        gap = _product_minus(elapsed, mean, threshold) + elapsed * (dl + dm)
        return gap >= _D(0)
    return hazard >= threshold


@wp.func
def _scan(
    a: wp.vec4d,
    b: wp.vec4d,
    history: wp.array2d(dtype=_Segment),
    p: int,
    count: int,
    start: _D,
    end: _D,
    threshold: _D,
    kernel: int,
    rtol: _D,
    atol: _D,
    limit: int,
    refine: bool,
):
    # Finish the observation integral even after finding a bracket. A
    # provisional crossing can precede the last (possibly very short) step.
    bracket = _Bracket()
    crossed = bool(False)
    index = int(0)
    x = _D(0)
    hazard = _D(0)
    correction = _D(0)
    defect = _D(0)
    moving = bool(False)
    h = history[p, 0].h
    for trial in range(limit):
        s = history[p, index]
        h = _width(x, h, s.h)
        if h <= _D(0) or s.t + (x + h) <= s.t + x:
            return bracket, hazard, defect, moving, trial + 1, 5
        edge = h == s.h - x
        final = edge and index + 1 == count
        left, mid, right, area, error = _panel(
            a, b, s, x, h, start, end, final, kernel
        )
        if (
            left < _D(0)
            or mid < _D(0)
            or right < _D(0)
            or not wp.isfinite(area)
            or not wp.isfinite(error)
        ):
            return bracket, hazard, defect, moving, trial + 1, 6
        if error > rtol * area + atol * (h / (end - start)):
            h *= _D(0.5)
            continue
        moving = moving or _moving(s)
        increment = area
        if refine:
            increment, difference = _simpson(
                a, b, s, x, h, start, kernel, left, mid, right
            )
            defect += difference
        partial, lost = _sum_parts(hazard, increment)
        updated, remainder = _sum_parts(partial, correction + lost)
        positive = wp.max(left, wp.max(mid, right)) > _D(0)
        if (
            increment < _D(0)
            or not wp.isfinite(updated)
            or not wp.isfinite(defect)
            or updated < hazard
            or (positive and (area <= _D(0) or increment == _D(0)))
            or (updated == hazard and positive and hazard < threshold)
            or (increment > _D(0) and area <= _D(0))
            or (final and updated > _D(0) and threshold - updated == threshold)
        ):
            return bracket, hazard, defect, moving, trial + 1, 6
        # Decide each shared edge once. Keep the debit from the scan.
        if not crossed and _reached(
            kernel, start, s.t + (x + h), threshold, updated, final
        ):
            crossed = True
            scale = increment / area
            bracket.start = s.t + x
            bracket.width = h * _D(0.5)
            bracket.left = left * scale
            bracket.mid = mid * scale
            bracket.right = right * scale
            bracket.needed = (threshold - hazard) - correction
        correction = remainder
        hazard = updated
        if final:
            return bracket, hazard, defect, moving, trial + 1, 1
        if edge:
            index += 1
            x = _D(0)
            h = history[p, index].h
        else:
            x += h
            h *= _D(2)
    return bracket, hazard, defect, moving, limit, 8


@wp.func_native("""
    #if defined(__CUDA_ARCH__)
    return __fma_rn(a, b, -c);
    #else
    return __builtin_fma(a, b, -c);
    #endif
""")
def _product_minus(
    a: wp.float64, b: wp.float64, c: wp.float64
) -> wp.float64: ...


@wp.func
def _check_scan(
    status: int, kernel: int, start: _D, end: _D, threshold: _D, hazard: _D
):
    if status != 1 or kernel != 6:
        return wp.vec4d(), status
    # One trapezoid integrates an affine rate. Keep the low parts through
    # subtraction, since a small unspent area controls the low-rate time.
    left, dl = _sum_parts(_D(1), -start)
    right, dr = _sum_parts(_D(1), -end)
    width, dw = _sum_parts(end, -start)
    total, dt = _sum_parts(left, right)
    mean = _D(0.5) * total
    # Fuse subtraction directly. CUDA can otherwise contract the product
    # into this difference even if we also add its rounding correction.
    error = dw * mean + width * (_D(0.5) * (dt + dl + dr))
    excess = _product_minus(width, mean, threshold) + error
    discrepancy = _product_minus(width, mean, hazard) + error
    if not wp.isfinite(excess) or wp.abs(discrepancy) > _ROUND * hazard:
        return wp.vec4d(), 7
    if excess > _D(0) and excess < threshold:
        return wp.vec4d(width, right, left, excess), 1
    return wp.vec4d(), 1


@wp.func
def _decision(
    ticket: wp.vec4d,
    hazard: _D,
    growth_error: _D,
    defect: _D,
    tie: _D,
    budget: _D,
    check: int,
):
    gap = ticket[0] - hazard
    margin = ticket[2] + (_ROUND + growth_error) * hazard
    if hazard < _D(0) or not wp.isfinite(margin):
        return margin, 7
    if growth_error > _D(0) and wp.abs(gap) <= margin + tie:
        return margin, 7
    # Every positive residual needs an error estimate for later flights.
    if check == 0 and hazard > _D(0) and gap >= -(margin + tie + budget):
        return margin, 0
    if wp.abs(wp.abs(gap) - tie) <= margin + defect:
        return margin, 7
    return margin + defect, 1


@wp.func
def _integrate(
    a: wp.vec4d,
    b: wp.vec4d,
    history: wp.array2d(dtype=_Segment),
    p: int,
    count: int,
    start: _D,
    end: _D,
    ticket: wp.vec4d,
    kernel: int,
    gr: _D,
    rtol: _D,
    limit: int,
    root_limit: int,
):
    # Return the actual observation hazard too, for path-level checks.
    # Ticket = residual, uniform, absolute hazard allowance, growth allowance.
    # Stop = elapsed time, residual, absolute allowance, growth allowance.
    threshold = ticket[0]
    duration = end - start
    atol = _ATOL * rtol * wp.min(_D(1), threshold)
    tie = _TIE * threshold
    hazard = _D(0)
    trials = int(0)
    for check in range(2):
        bracket, hazard, defect, moving, used, status = _scan(
            a,
            b,
            history,
            p,
            count,
            start,
            end,
            threshold,
            kernel,
            rtol,
            atol,
            limit - trials,
            check == 1,
        )
        trials += used
        backward, status = _check_scan(
            status, kernel, start, end, threshold, hazard
        )
        if status != 1:
            return wp.vec4d(), trials, 0, status, hazard
        gap = threshold - hazard
        allowance = ticket[3] + _D(8) * gr * _D(moving)
        margin, decision = _decision(
            ticket,
            hazard,
            allowance * _D(kernel == 0),
            defect,
            tie,
            _D(4) * (rtol * hazard + atol),
            check,
        )
        if decision == 0:
            continue
        if decision != 1:
            return wp.vec4d(), trials, 0, decision, hazard
        if wp.abs(gap) <= tie:
            return (
                wp.vec4d(duration, _D(0), margin, allowance),
                trials,
                0,
                1,
                hazard,
            )
        if gap > _D(0):
            uncertainty = margin
            if hazard > _D(0):
                uncertainty += _D(0.5) * growth._spacing(gap)
            if not wp.isfinite(uncertainty) or uncertainty >= gap:
                return wp.vec4d(), trials, 0, 7, hazard
            return (
                wp.vec4d(duration, gap, uncertainty, allowance),
                trials,
                0,
                1,
                hazard,
            )
        stop, roots = _root(bracket, threshold, backward, root_limit)
        if stop <= _D(0) or stop > duration:
            return wp.vec4d(), trials, roots, 7, hazard
        return (
            wp.vec4d(stop, _D(0), margin, allowance),
            trials,
            roots,
            1,
            hazard,
        )
    return wp.vec4d(), trials, 0, 7, hazard


@wp.kernel(enable_backward=False)
def _race(
    a: wp.array(dtype=wp.vec4d),
    b: wp.array(dtype=wp.vec4d),
    history: wp.array2d(dtype=_Segment),
    work: wp.array2d(dtype=int),
    tickets: wp.array(dtype=wp.vec4d),
    start: _D,
    end: _D,
    kernel: int,
    gr: _D,
    rtol: _D,
    limit: int,
    root_limit: int,
    stops: wp.array(dtype=wp.vec4d),
    clock: wp.array2d(dtype=int),
):
    p = wp.tid()
    if work[p, 2] != 1:
        return
    stop, trials, roots, status, _ = _integrate(
        a[p],
        b[p],
        history,
        p,
        work[p, 0],
        start,
        end,
        tickets[p],
        kernel,
        gr,
        rtol,
        limit,
        root_limit,
    )
    if start + stop[0] <= start and status == 1:
        status = 5
    if (
        status == 1
        and kernel == 6
        and stop[1] == _D(0)
        and tickets[p][2] > _D(0)
    ):
        # Even a tie can have uncertain timing. Bound exposure on the
        # later (lower-rate) side of the candidate arrival.
        time = start + stop[0]
        if stop[0] == end - start:
            time = end
        tolerance = _TIME_ATOL + _TIME_RTOL * time
        if tickets[p][2] >= tolerance * (_D(1) - time - tolerance):
            status = 7
    stops[p] = stop
    clock[p, 0] = trials
    clock[p, 1] = roots
    clock[p, 2] = status


@wp.kernel(enable_backward=False)
def _finish(
    a: wp.array(dtype=wp.vec4d),
    b: wp.array(dtype=wp.vec4d),
    initial: wp.array(dtype=_State),
    gas: wp.array(dtype=wp.vec2d),
    stops: wp.array(dtype=wp.vec4d),
    clock: wp.array2d(dtype=int),
    rtol: _D,
    law: int,
    limit: int,
    output: wp.array2d(dtype=_D),
    counts: wp.array2d(dtype=int),
):
    p = wp.tid()
    if clock[p, 2] != 1:
        return
    y, rounding, accepted, attempts, status = growth._solve(
        a[p], b[p], law, initial[p], stops[p][0], rtol, limit
    )
    for i in range(4):
        output[p, i] = y[i]
    output[p, 4] = gas[p][0]
    output[p, 5] = y[4]
    for i in range(2):
        output[p, 6 + i] = y[5 + i]
        output[p, 8 + i] = rounding[i]
    counts[p, 0] = accepted
    counts[p, 1] = attempts
    counts[p, 2] = status


@wp.func
def _select(rates: _Rates, uniform: _D, margin: _D):
    total = _total(rates)
    if total <= _D(0):
        return -1
    cumulative = _D(0)
    for i in range(6):
        cumulative += rates[i]
        probability = cumulative / total
        if (
            margin > _D(0)
            and cumulative < total
            and rates[i] > _D(0)
            and wp.abs(uniform - probability) <= margin
        ):
            return -3
        if rates[i] > _D(0) and uniform < probability:
            return i
    return -1


@wp.func
def _shares(start: _D, elapsed: _D, uniform: _D, inherited: _D):
    # The first share is 1 - time. Compare time + uniform with one
    # without losing the low bits in the absolute-time addition.
    time, offset = _sum_parts(start, elapsed)
    total, error = _sum_parts(time, uniform)
    diff = (_D(1) - total) - (error + offset)
    if inherited > _D(0) and wp.abs(diff) <= inherited:
        return -3
    if diff > _D(0):
        return 0
    return 5


@wp.func
def _channel(
    rates: _Rates, ticket: wp.vec4d, stop: wp.vec4d, kernel: int, cr: _D
):
    margin = _D(0)
    if kernel == 0 and stop[3] > _D(0):
        margin = _ROUND + stop[3] + _D(4) * cr + ticket[2] / ticket[0]
    return _select(rates, ticket[1], margin)


@wp.kernel(enable_backward=False)
def _choose(
    a: wp.array(dtype=wp.vec4d),
    b: wp.array(dtype=wp.vec4d),
    tickets: wp.array(dtype=wp.vec4d),
    stops: wp.array(dtype=wp.vec4d),
    output: wp.array2d(dtype=_D),
    counts: wp.array2d(dtype=int),
    start: _D,
    end: _D,
    kernel: int,
    cr: _D,
    selection: wp.array(dtype=int),
):
    p = wp.tid()
    if counts[p, 2] != 1:
        return
    if stops[p][1] > _D(0):
        selection[p] = 6
        return
    y = _State()
    for i in range(4):
        y[i] = output[p, i]
    time = start + stops[p][0]
    if stops[p][0] == end - start:
        time = end
    rates = _rates(a[p], b[p], y, time, kernel)
    choice = _channel(rates, tickets[p], stops[p], kernel, cr)
    if kernel == 4 and choice >= 0:
        if stops[p][0] == end - start:
            choice = _shares(_D(0), end, tickets[p][1], tickets[p][2])
        else:
            choice = _shares(start, stops[p][0], tickets[p][1], tickets[p][2])
    selection[p] = choice


@dataclass(frozen=True)
class Carry:
    """One unspent ticket with absolute hazard and relative film allowances."""

    remaining: float
    uniform: float
    uncertainty: float
    growth_allowance: float


@dataclass(frozen=True)
class Flight:
    """Pre-jump growth, absolute stops and per-box solver work."""

    growth: growth.Result
    time_s: np.ndarray
    pair: tuple[tuple[int, int] | None, ...]
    carry: tuple[Carry | None, ...]
    provisional_attempts: np.ndarray
    clock_trials: np.ndarray
    root_iterations: np.ndarray


_FAILURE = {
    **growth._FAILURE,
    5: "no time progress",
    6: "invalid rate or hazard",
    7: "unresolved crossing",
    8: "clock limit",
}


def _check_work(work, clock, limits):
    for p, (record, race) in enumerate(zip(work, clock, strict=True)):
        for status in (record[2], race[2]):
            if status != 1:
                reason = _FAILURE.get(status, "invalid status")
                raise ArithmeticError(f"Box {p}: {reason}")
        if not (
            0 < record[0] <= record[1] <= limits[0]
            and 0 < race[0] <= limits[1]
            and 0 <= race[1] <= limits[2]
        ):
            raise ArithmeticError(f"Box {p}: invalid work counts")


def _result(stops, selected, tickets, start, end, result, work, clock):
    pairs, carry = [], []
    elapsed, remaining, errors, growth_errors = stops.T
    times = np.where(elapsed == end - start, end, start + elapsed)
    for p, k in enumerate(selected):
        if k == -3:
            raise ArithmeticError(f"Box {p}: unresolved selection")
        if not (
            start < times[p] <= end
            and 0 <= remaining[p] <= tickets[p, 0]
            and np.isfinite(stops[p]).all()
            and errors[p] >= tickets[p, 2]
            and growth_errors[p] >= tickets[p, 3]
        ):
            raise ArithmeticError(f"Box {p}: invalid stop")
        if remaining[p] > 0:
            if k != 6 or elapsed[p] != end - start or clock[p, 1]:
                raise ArithmeticError(f"Box {p}: incomplete observation")
            pairs.append(None)
            carry.append(
                Carry(remaining[p], tickets[p, 1], errors[p], growth_errors[p])
            )
        else:
            if not 0 <= k < 6 or (elapsed[p] < end - start and not clock[p, 1]):
                raise ArithmeticError(f"Box {p}: missing or invalid selection")
            pairs.append(_PAIRS[k])
            carry.append(None)
    return Flight(
        result,
        times,
        tuple(pairs),
        tuple(carry),
        work[:, 1],
        clock[:, 0],
        clock[:, 1],
    )


def _ticket(row):
    if isinstance(row, Carry):
        values = (
            row.remaining,
            row.uniform,
            row.uncertainty,
            row.growth_allowance,
        )
    else:
        if np.shape(row) != (2,):
            raise ValueError("Expected a fresh pair or Carry")
        values = (*row, 0.0, 0.0)
    return [growth._scalar(v) for v in values]


def _inputs(cores, film, gas, tickets):
    if cores.ndim != 3 or not 1 <= len(cores) <= 33:
        raise ValueError("Expected 1–33 four-member chambers")
    if len(tickets) != len(cores):
        raise ValueError("Expected one ticket per box")
    draws = np.array([_ticket(row) for row in tickets])
    if (
        not np.isfinite(draws).all()
        or (draws[:, 0] <= 0).any()
        or (draws[:, 1] < 0).any()
        or (draws[:, 1] >= 1).any()
        or (draws[:, 2:] < 0).any()
        or (draws[:, 2] >= draws[:, 0]).any()
    ):
        raise ValueError("Invalid threshold or uniform")
    n = len(cores)
    if cores.shape != (n, 4, 2) or film.shape != (n, 4) or gas.shape != (n, 2):
        raise ValueError("Expected 1–33 four-member chambers")
    if not cores.any(axis=2).all() or any(
        not np.isfinite(x).all() or (x < 0).any() for x in (cores, film, gas)
    ):
        raise ValueError("Invalid reservoirs or missing core")
    return draws


def flight(
    cores_kg,
    film_kg,
    gas_kg_m3,
    end_s,
    tickets,
    *,
    start_s=0.0,
    growth_rtol=1e-8,
    clock_rtol=1e-8,
    law="wet",
    kernel="brownian",
    max_attempts=growth.MAX_ATTEMPTS,
    max_clock=MAX_CLOCK,
    max_root=MAX_ROOT,
    device="cuda:0",
):
    """Stop each independent four-member box at its first event or end_s.

    Args:
        cores_kg: (boxes, 4, 2) A and B masses in kg.
        film_kg: (boxes, 4) condensate masses in kg.
        gas_kg_m3: (boxes, 2) inert and vapor concentrations in kg/m³.
        end_s: Absolute observation time in seconds.
        tickets: One fresh (positive threshold, uniform in [0, 1)) pair
            or intact Carry per box. Pass non-events from Flight.carry
            directly when resuming with their corresponding growth states.
        start_s: Absolute initial time in seconds.
        growth_rtol: RK23 relative tolerance.
        clock_rtol: Scalar hazard relative tolerance.
        law: Growth law. Non-wet options are fixtures.
        kernel: Pair law. Non-Brownian options are fixtures.
        max_attempts: Trial cap per growth solve.
        max_clock: Clock trial cap per box.
        max_root: Bisection cap per box.
        device: CUDA device or explicit "cpu" for Warp fixtures.

    Returns:
        Synchronized Flight with growth in standalone order. A non-event
        carries the remaining threshold and original uniform.
    """
    cores, film, gas = (
        np.array(x, dtype=np.float64, order="C", copy=True)
        for x in (cores_kg, film_kg, gas_kg_m3)
    )
    draws = _inputs(cores, film, gas, tickets)
    start, end, gr, cr = map(
        growth._scalar, (start_s, end_s, growth_rtol, clock_rtol)
    )
    if not (0 <= start < end < np.inf and 0 < gr < 1 and 0 < cr < 1):
        raise ValueError("Invalid times or tolerances")
    limits = (max_attempts, max_clock, max_root)
    caps = (growth.MAX_ATTEMPTS, MAX_CLOCK, MAX_ROOT)
    if any(
        type(v) is not int or not 1 <= v <= cap
        for v, cap in zip(limits, caps, strict=True)
    ):
        raise ValueError("Invalid work limit")
    if law not in growth._LAWS or kernel not in _KERNELS:
        raise ValueError("Unknown law")
    if device != "cpu" and not wp.get_device(device).is_cuda:
        raise ValueError("Expected CUDA device")

    n = len(cores)

    def upload(data, dtype):
        return wp.array(np.ascontiguousarray(data), dtype=dtype, device=device)

    def counters():
        return upload(np.zeros((n, 3), dtype=np.int32), int)

    a, b = (upload(cores[:, :, i], wp.vec4d) for i in range(2))
    initial = upload(
        np.column_stack((film, gas[:, 1], np.zeros((n, 2)))), _State
    )
    ticket = upload(draws, wp.vec4d)
    gases = upload(gas, wp.vec2d)
    history = wp.empty((n, max_attempts), dtype=_Segment, device=device)
    work, clock, counts = counters(), counters(), counters()
    stops = upload(np.full((n, 4), np.nan), wp.vec4d)
    output = upload(np.full((n, 10), np.nan), _D)
    choice = upload(np.full(n, -2, dtype=np.int32), int)
    growth_args = [gr, growth._LAWS[law], max_attempts]
    rate_args = [start, end, _KERNELS[kernel]]
    wp.launch(
        _record,
        n,
        [a, b, initial, end - start, *growth_args],
        [history, work],
        device=device,
    )
    wp.launch(
        _race,
        n,
        [a, b, history, work, ticket, *rate_args, gr, cr, max_clock, max_root],
        [stops, clock],
        device=device,
    )
    wp.launch(
        _finish,
        n,
        [a, b, initial, gases, stops, clock, *growth_args],
        [output, counts],
        device=device,
    )
    wp.launch(
        _choose,
        n,
        [a, b, ticket, stops, output, counts, *rate_args, cr],
        [choice],
        device=device,
    )
    wp.synchronize_device(device)
    recorded, integrated = work.numpy(), clock.numpy()
    _check_work(recorded, integrated, limits)
    result = growth._checked(
        output.numpy(), counts.numpy(), film, gas, 1, max_attempts
    )
    return _result(
        stops.numpy(),
        choice.numpy(),
        draws,
        start,
        end,
        result,
        recorded,
        integrated,
    )
