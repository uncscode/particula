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


@wp.struct
class _Segment:
    t: _D
    h: _D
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
    # Stream the same RK23 trials as growth._solve into accepted segments.
    p = wp.tid()
    y = initial[p]
    inventory = _BOX * y[4]
    for i in range(4):
        inventory += y[i]
    atol = growth._ATOL_SCALE * rtol * inventory + growth._ATOL_FLOOR
    t = _D(0)
    h = wp.min(duration, growth._FIRST_STEP)
    count = int(0)
    work[p, 2] = 3
    for attempt in range(limit):
        work[p, 1] = attempt + 1
        h = growth._step_size(t, h, duration)
        if h <= _D(0):
            work[p, 2] = 2
            return
        delta, error, left, right, valid = growth._trial(
            a[p], b[p], law, t, y, h
        )
        end = y + delta
        ratio = growth._error(y, end, error, atol, rtol)
        if not valid or ratio < _D(0):
            work[p, 2] = 2
            return
        if ratio > _D(1):
            h *= _D(0.5)
            continue
        _, balanced = growth._audit(y, end, delta)
        if not balanced:
            work[p, 2] = 4
            return
        segment = _Segment()
        segment.t = t
        segment.h = h
        segment.start = y
        segment.end = end
        segment.left = left
        segment.right = right
        history[p, count] = segment
        count += 1
        work[p, 0] = count
        if h == duration - t:
            work[p, 2] = 1
            return
        y = end
        t += h
        if ratio < _D(0.125):
            h *= _D(2)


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
def _rates(a: wp.vec4d, b: wp.vec4d, y: _State, time: _D, kernel: int):
    rates = _Rates()
    if kernel == 0:
        terms = wp.mat44d()
        for i in range(4):
            terms[i] = _transport(a[i], b[i], y[i])
        k = int(0)
        for i in range(3):
            for j in range(i + 1, 4):
                rate = _brownian(terms[i], terms[j])
                if not (rate > _D(0)):
                    rate = _D(-1)
                rates[k] = rate
                k += 1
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
    a: wp.vec4d, b: wp.vec4d, s: _Segment, dt: _D, time: _D, kernel: int
):
    # Only the physical reservoirs have dense output.
    x = dt / s.h
    z = _D(1) - x
    y = _State()
    for i in range(5):
        y[i] = (
            s.start[i]
            + x * x * (_D(3) - _D(2) * x) * (s.end[i] - s.start[i])
            + s.h * x * z * (z * s.left[i] - x * s.right[i])
        )
        if dt == s.h:
            y[i] = s.end[i]
    if not growth._valid(y):
        return _D(-1)
    return _total(_rates(a, b, y, time, kernel))


@wp.func
def _root(
    h: _D,
    left: _D,
    mid: _D,
    right: _D,
    first: _D,
    needed: _D,
    threshold: _D,
    limit: int,
):
    # Integrate the linearly interpolated rate on the bracketed half.
    width = h * _D(0.5)
    offset = _D(0)
    low = left
    high = mid
    target = needed
    if needed > first:
        offset = width
        low = mid
        high = right
        target -= first
    lo = _D(0)
    hi = width
    for k in range(limit):
        t = (lo + hi) * _D(0.5)
        rate = low + (high - low) * (t / width)
        spent = t * (_D(0.5) * (low + rate))
        if spent == target or t == lo or t == hi:
            if wp.abs(spent - target) <= _TIE * threshold:
                return offset + t, k + 1
            break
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
    time = start + (s.t + right_dt)
    if final:
        time = end
    left = _sample(a, b, s, x, start + (s.t + x), kernel)
    mid = _sample(a, b, s, x + half, start + (s.t + (x + half)), kernel)
    right = _sample(a, b, s, right_dt, time, kernel)
    first = half * (_D(0.5) * (left + mid))
    fine = first + half * (_D(0.5) * (mid + right))
    error = wp.abs(fine - half * (left + right)) / _D(3)
    return left, mid, right, first, fine, error


@wp.func
def _integrate(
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
    limit: int,
    root_limit: int,
):
    duration = end - start
    atol = _ATOL * rtol * wp.min(_D(1), threshold)
    index = int(0)
    x = _D(0)
    hazard = _D(0)
    h = history[p, 0].h
    for trial in range(limit):
        s = history[p, index]
        h = growth._step_size(x, h, s.h)
        if h <= _D(0) or s.t + (x + h) <= s.t + x:
            return _D(0), hazard, trial + 1, 0, 5
        edge = h == s.h - x
        final = edge and index + 1 == count
        left, mid, right, first, area, error = _panel(
            a, b, s, x, h, start, end, final, kernel
        )
        updated = hazard + area
        if (
            left < _D(0)
            or mid < _D(0)
            or right < _D(0)
            or not wp.isfinite(updated)
            or not wp.isfinite(error)
            or (final and updated > _D(0) and threshold - updated == threshold)
            or (updated == hazard and wp.max(left, wp.max(mid, right)) > _D(0))
        ):
            return _D(0), hazard, trial + 1, 0, 6
        if error > rtol * area + atol * (h / duration):
            h *= _D(0.5)
            continue
        if final and wp.abs(updated - threshold) <= _TIE * threshold:
            return duration, _D(0), trial + 1, 0, 1
        if updated >= threshold:
            dt, roots = _root(
                h,
                left,
                mid,
                right,
                first,
                threshold - hazard,
                threshold,
                root_limit,
            )
            stop = s.t + (x + dt)
            if dt <= _D(0) or stop <= s.t + x or stop > duration:
                return _D(0), hazard, trial + 1, roots, 7
            return stop, _D(0), trial + 1, roots, 1
        hazard = updated
        if final:
            return duration, threshold - hazard, trial + 1, 0, 1
        if edge:
            index += 1
            x = _D(0)
            h = history[p, index].h
        else:
            x += h
            h *= _D(2)
    return _D(0), hazard, limit, 0, 8


@wp.kernel(enable_backward=False)
def _race(
    a: wp.array(dtype=wp.vec4d),
    b: wp.array(dtype=wp.vec4d),
    history: wp.array2d(dtype=_Segment),
    work: wp.array2d(dtype=int),
    tickets: wp.array(dtype=wp.vec2d),
    start: _D,
    end: _D,
    kernel: int,
    rtol: _D,
    limit: int,
    root_limit: int,
    stops: wp.array(dtype=wp.vec2d),
    clock: wp.array2d(dtype=int),
):
    p = wp.tid()
    if work[p, 2] != 1:
        return
    elapsed, remaining, trials, roots, status = _integrate(
        a[p],
        b[p],
        history,
        p,
        work[p, 0],
        start,
        end,
        tickets[p][0],
        kernel,
        rtol,
        limit,
        root_limit,
    )
    if start + elapsed <= start and status == 1:
        status = 5
    stops[p] = wp.vec2d(elapsed, remaining)
    clock[p, 0] = trials
    clock[p, 1] = roots
    clock[p, 2] = status


@wp.kernel(enable_backward=False)
def _finish(
    a: wp.array(dtype=wp.vec4d),
    b: wp.array(dtype=wp.vec4d),
    initial: wp.array(dtype=_State),
    gas: wp.array(dtype=wp.vec2d),
    stops: wp.array(dtype=wp.vec2d),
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
def _select(rates: _Rates, uniform: _D):
    total = _total(rates)
    if total <= _D(0):
        return -1
    cumulative = _D(0)
    for i in range(6):
        cumulative += rates[i]
        if rates[i] > _D(0) and uniform < cumulative / total:
            return i
    return -1


@wp.kernel(enable_backward=False)
def _choose(
    a: wp.array(dtype=wp.vec4d),
    b: wp.array(dtype=wp.vec4d),
    tickets: wp.array(dtype=wp.vec2d),
    stops: wp.array(dtype=wp.vec2d),
    output: wp.array2d(dtype=_D),
    counts: wp.array2d(dtype=int),
    start: _D,
    end: _D,
    kernel: int,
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
    selection[p] = _select(rates, tickets[p][1])


@dataclass(frozen=True)
class Flight:
    """Pre-jump growth, absolute stops and per-box solver work."""

    growth: growth.Result
    time_s: np.ndarray
    pair: tuple[tuple[int, int] | None, ...]
    carry: tuple[tuple[float, float] | None, ...]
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
    elapsed, remaining = stops.T
    times = np.where(elapsed == end - start, end, start + elapsed)
    for p, k in enumerate(selected):
        if not (start < times[p] <= end and 0 <= remaining[p] <= tickets[p, 0]):
            raise ArithmeticError(f"Box {p}: invalid stop")
        if remaining[p] > 0:
            if k != 6 or elapsed[p] != end - start or clock[p, 1]:
                raise ArithmeticError(f"Box {p}: incomplete observation")
            pairs.append(None)
            carry.append((remaining[p], tickets[p, 1]))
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


def _inputs(cores, film, gas, tickets):
    if cores.ndim != 3 or not 1 <= len(cores) <= 33:
        raise ValueError("Expected 1–33 four-member chambers")
    raw = np.asarray(tickets, dtype=object)
    if raw.shape != (len(cores), 2):
        raise ValueError("Expected one threshold and uniform per box")
    draws = np.array([[growth._scalar(v) for v in row] for row in raw])
    if (
        not np.isfinite(draws).all()
        or (draws[:, 0] <= 0).any()
        or (draws[:, 1] < 0).any()
        or (draws[:, 1] >= 1).any()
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
        tickets: (boxes, 2) positive thresholds and uniforms in [0, 1).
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
    ticket = upload(draws, wp.vec2d)
    gases = upload(gas, wp.vec2d)
    history = wp.empty((n, max_attempts), dtype=_Segment, device=device)
    work, clock, counts = counters(), counters(), counters()
    stops = upload(np.full((n, 2), np.nan), wp.vec2d)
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
        [a, b, history, work, ticket, *rate_args, cr, max_clock, max_root],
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
        [a, b, ticket, stops, output, counts, *rate_args],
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
