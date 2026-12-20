"""Independent fp64 chamber growth. See cuda_growth.md for laws and limits."""

from dataclasses import dataclass
from math import pi, sqrt
from numbers import Real

import numpy as np
import warp as wp
from scipy.constants import R

VOLUME = 4e-16
MAX_ATTEMPTS = 16384
_LAWS = {"wet": 0, "zero": 1, "sink": 2, "reversal": 3, "lost_debit": 4}
_FAILURE = {
    0: "missing launch",
    2: "invalid trial",
    3: "step limit",
    4: "budget",
}

# Four films (kg), mapped vapor (kg/m³), gross U and E (kg). The inert
# lane never participates in arithmetic, including the error controller.
_State = wp.types.vector(length=7, dtype=wp.float64)
_D = wp.float64
# Warp first rounds untyped kernel literals to float32. Bind non-dyadic
# inputs on the host so that the device receives binary64 constants.
_M_A = wp.constant(_D(0.100))
_M_B = wp.constant(_D(0.200))
_M_C = wp.constant(_D(0.150))
_TRANSITION = wp.constant(_D(1.283))
_REVERSAL_RATE = wp.constant(_D(1e-22))
_RELEASE_RATE = wp.constant(_D(-5e-23))
_BALANCE_RTOL = wp.constant(_D(1e-9))
_ATOL_SCALE = wp.constant(_D(1e-5))
_ATOL_FLOOR = wp.constant(_D(1e-40))
_FIRST_STEP = wp.constant(_D(1e-6))
_BOX = wp.constant(_D(VOLUME))
_SAT = wp.constant(_D(0.01 * 0.150 / (R * 293)))
_KELVIN = wp.constant(_D(2 * 0.035 * 0.150 / (1200 * R * 293)))
_PATH = wp.constant(
    _D(1.8126042751588682e-5 / 101325 * sqrt(pi * R * 293 / (2 * 0.150)))
)
_VOLUME_FACTOR = wp.constant(_D(3 / (4 * pi)))
_DIFFUSION = wp.constant(_D(4 * pi * 7e-6))


@wp.func
def _wet(a: _D, b: _D, film: _D, vapor: _D):
    volume = a / _D(1400) + b / _D(1800) + film / _D(1200)
    radius = wp.cbrt(_VOLUME_FACTOR * volume)
    moles = film / _M_C
    activity = moles / (a / _M_A + b / _M_B + moles)
    surface = _SAT * activity * wp.exp(_KELVIN / radius)
    kn = _PATH / radius
    beta = _D(0.75) * (_D(1) + kn) / (kn * (kn + _TRANSITION) + _D(0.75))
    return _DIFFUSION * radius * beta * (vapor - surface)


@wp.func
def _valid(y: _State):
    for i in range(7):
        if not wp.isfinite(y[i]) or y[i] < _D(0):
            return False
    return True


@wp.func
def _members(a: wp.vec4d, b: wp.vec4d):
    # A merged box packs live cores at the front. Public growth and
    # single-flight inputs still require all four cores.
    for i in range(4):
        if a[i] == _D(0) and b[i] == _D(0):
            return i
    return 4


@wp.func
def _rhs(a: wp.vec4d, b: wp.vec4d, law: int, t: _D, y: _State):
    rate = _State()
    if not _valid(y):
        return rate, False
    for i in range(_members(a, b)):
        flux = _D(0)
        if law == 0:
            flux = _wet(a[i], b[i], y[i], y[4])
        elif law == 2 or law == 4:
            flux = _D(5 * (i + 1)) * _BOX * y[4]
        elif law == 3:
            if i == 0:
                flux = (_D(1) - _D(2) * t) * _REVERSAL_RATE
            elif i == 1:
                flux = _RELEASE_RATE
        rate[i] = flux
        rate[4] -= flux / _BOX
        rate[5] += wp.max(flux, _D(0))
        rate[6] += wp.max(-flux, _D(0))
    if law == 4:
        # Manufactured sink with a missing debit to exercise the device audit.
        rate[4] = _D(0)
    return rate, wp.isfinite(rate)


@wp.func
def _trial(a: wp.vec4d, b: wp.vec4d, law: int, t: _D, y: _State, h: _D):
    # Bogacki–Shampine 3(2). Keep the endpoint slopes separate for
    # interpolation of physical reservoirs between accepted endpoints.
    k1, ok1 = _rhs(a, b, law, t, y)
    half = h * _D(0.5)
    k2, ok2 = _rhs(a, b, law, t + half, y + half * k1)
    three_quarters = h * _D(0.75)
    k3, ok3 = _rhs(a, b, law, t + three_quarters, y + three_quarters * k2)
    delta = (h / _D(9)) * (_D(2) * k1 + _D(3) * k2 + _D(4) * k3)
    k4, ok4 = _rhs(a, b, law, t + h, y + delta)
    error = (h / _D(72)) * (_D(5) * k1 - _D(6) * k2 - _D(8) * k3 + _D(9) * k4)
    return delta, error, k1, k4, ok1 and ok2 and ok3 and ok4


@wp.func
def _error(y: _State, end: _State, error: _State, atol: _D, rtol: _D):
    largest = _D(0)
    for i in range(7):
        scale = atol
        if i == 4:
            scale = atol / _BOX
        scale += rtol * wp.max(y[i], end[i])
        ratio = wp.abs(error[i]) / scale
        if not wp.isfinite(ratio) or not wp.isfinite(scale):
            return _D(-1)
        largest = wp.max(largest, ratio)
    return largest


@wp.func_native("""
    // Nonnegative binary64 encodings are ordered. Clear the sign of -0.
    #if defined(__CUDA_ARCH__)
    long long bits = __double_as_longlong(x) & 0x7fffffffffffffffLL;
    return __longlong_as_double(bits + 1) - x;
    #else
    unsigned long long bits;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    bits = (bits & 0x7fffffffffffffffULL) + 1;
    double next;
    __builtin_memcpy(&next, &bits, sizeof(next));
    return next - x;
    #endif
""")
def _spacing(x: wp.float64) -> wp.float64: ...


@wp.func
def _audit(start: _State, end: _State, delta: _State, members: int):
    rounding = wp.vec2d()
    gain = _D(0)
    for i in range(members):
        gain += end[i] - start[i]
        rounding[0] += _spacing(end[i])
    rounding[0] *= _D(0.5)
    rounding[1] = _BOX * _D(0.5) * _spacing(end[4])
    loss = _BOX * (start[4] - end[4])
    net = delta[5] - delta[6]
    tolerance = _BALANCE_RTOL * (delta[5] + delta[6])
    valid = (
        wp.isfinite(rounding)
        and wp.isfinite(tolerance)
        and end[5] >= start[5]
        and end[6] >= start[6]
        and wp.abs(gain - net) <= rounding[0] + tolerance
        and wp.abs(loss - net) <= rounding[1] + tolerance
    )
    return rounding, valid


@wp.func
def _step_size(t: _D, h: _D, duration: _D):
    remaining = duration - t
    step = wp.min(h, remaining)
    if t + step <= t:
        return _D(0)
    if step < remaining and t + step >= duration:
        # Addition rounded up to the endpoint. Integrate the full remainder
        # unless we just halved a rejected final trial and cannot subdivide.
        if step <= _D(0.5) * remaining:
            return _D(0)
        return remaining
    return step


@wp.func
def _solve(
    a: wp.vec4d,
    b: wp.vec4d,
    law: int,
    start: _State,
    duration: _D,
    rtol: _D,
    limit: int,
):
    inventory = _BOX * start[4]
    members = _members(a, b)
    for i in range(members):
        inventory += start[i]
    atol = _ATOL_SCALE * rtol * inventory + _ATOL_FLOOR
    y = start
    t = _D(0)
    h = wp.min(duration, _FIRST_STEP)
    rounding = wp.vec2d()
    accepted = int(0)
    for attempt in range(limit):
        h = _step_size(t, h, duration)
        if h <= _D(0):
            return y, rounding, accepted, attempt + 1, 2
        delta, error, _, _, valid = _trial(a, b, law, t, y, h)
        end = y + delta
        ratio = _error(y, end, error, atol, rtol)
        if not valid or ratio < _D(0):
            return y, rounding, accepted, attempt + 1, 2
        if ratio > _D(1):
            h *= _D(0.5)
            continue
        allowance, balanced = _audit(y, end, delta, members)
        if not balanced:
            return y, rounding, accepted, attempt + 1, 4
        rounding += allowance
        accepted += 1
        y = end
        if h == duration - t:
            return y, rounding, accepted, attempt + 1, 1
        t += h
        if ratio < _D(0.125):
            h *= _D(2)
    return y, rounding, accepted, limit, 3


@wp.kernel(enable_backward=False)
def _batch(
    cores: wp.array3d(dtype=_D),
    film: wp.array2d(dtype=_D),
    gas: wp.array2d(dtype=_D),
    lane: int,
    duration: _D,
    rtol: _D,
    law: int,
    limit: int,
    output: wp.array2d(dtype=_D),
    counts: wp.array2d(dtype=int),
):
    p = wp.tid()
    a = wp.vec4d()
    b = wp.vec4d()
    start = _State()
    for i in range(4):
        a[i] = cores[p, i, 0]
        b[i] = cores[p, i, 1]
        start[i] = film[p, i]
    start[4] = gas[p, lane]
    end, rounding, accepted, attempts, status = _solve(
        a, b, law, start, duration, rtol, limit
    )
    for i in range(4):
        output[p, i] = end[i]
    output[p, 4 + lane] = end[4]
    output[p, 5 - lane] = gas[p, 1 - lane]
    for i in range(2):
        output[p, 6 + i] = end[5 + i]
        output[p, 8 + i] = rounding[i]
    counts[p, 0] = accepted
    counts[p, 1] = attempts
    counts[p, 2] = status


@dataclass(frozen=True)
class Result:
    """Per-box endpoint in growth.py order, phase allowances and work."""

    state: np.ndarray
    rounding_kg: np.ndarray
    accepted: np.ndarray
    attempts: np.ndarray


def _checked(output, counts, film, gas, lane, limit):
    """Require all completion markers and independently audit both phases."""
    if counts.shape != (len(film), 3) or output.shape != (len(film), 10):
        raise ArithmeticError("Incomplete batch")
    for i, (accepted, attempts, status) in enumerate(counts):
        if status != 1 or not 0 < accepted <= attempts <= limit:
            reason = _FAILURE.get(status, "invalid completion")
            raise ArithmeticError(
                f"Box {i}: {reason} ({accepted} accepted, {attempts} attempts)"
            )
    if not np.isfinite(output).all() or (output < 0).any():
        raise ArithmeticError("Invalid result")
    if not np.array_equal(output[:, 5 - lane], gas[:, 1 - lane]):
        raise ArithmeticError("Changed inert gas")
    gain = (output[:, :4] - film).sum(axis=1)
    loss = (gas[:, lane] - output[:, 4 + lane]) * VOLUME
    net = output[:, 6] - output[:, 7]
    gross = output[:, 6] + output[:, 7]
    tol = 1e-9 * gross
    if not np.isfinite(gross).all():
        raise ArithmeticError("Nonfinite gross transfer")
    for measured, rounding in zip((gain, loss), output[:, 8:].T, strict=True):
        if (
            (abs(measured - net) > tol + rounding).any()
            or ((net > tol) & (measured <= 0)).any()
            or ((net < -tol) & (measured >= 0)).any()
        ):
            raise ArithmeticError("Unresolved exchange budget")
    zero = gross == 0
    if not np.array_equal(output[zero, :4], film[zero]) or not np.array_equal(
        output[zero, 4:6], gas[zero]
    ):
        raise ArithmeticError("Nonzero exchange at zero flux")
    return Result(output[:, :8], output[:, 8:], counts[:, 0], counts[:, 1])


def _scalar(value):
    """Accept real scalar controls only, excluding Python and NumPy booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError("Expected a real scalar interval or tolerance")
    return float(value)


def grow(
    cores_kg,
    film_kg,
    gas_kg_m3,
    duration_s,
    *,
    vapor_lane=1,
    rtol=1e-8,
    law="wet",
    max_attempts=MAX_ATTEMPTS,
    device="cuda:0",
):
    """Synchronously grow independent boxes and reject any incomplete batch.

    Args:
        cores_kg: (boxes, 4, 2) nonvolatile A and B masses in kg.
        film_kg: (boxes, 4) initial condensate masses in kg.
        gas_kg_m3: (boxes, 2) gas concentrations in kg/m³.
        duration_s: Positive growth interval in seconds.
        vapor_lane: Index of condensable gas, 0 or 1.
        rtol: Relative error tolerance.
        law: Wet flux by default. Other laws are manufactured fixtures.
        max_attempts: Trial cap per box, including rejected steps.
        device: CUDA device. Explicit "cpu" is for Warp fixture tests only.

    Returns:
        Detached Result with four films, two gases and gross U, E in kg
        per box. Gas units remain kg/m³. Inputs are never updated.
    """
    cores, film, gas = (
        np.array(x, dtype=np.float64, order="C", copy=True)
        for x in (cores_kg, film_kg, gas_kg_m3)
    )
    if cores.ndim != 3 or cores.shape[1:] != (4, 2) or not len(cores):
        raise ValueError("Expected four cores per box")
    n = len(cores)
    if film.shape != (n, 4) or gas.shape != (n, 2):
        raise ValueError("Expected four films and two gases per box")
    if any(
        not np.isfinite(x).all() or (x < 0).any() for x in (cores, film, gas)
    ):
        raise ValueError("Invalid reservoir")
    if not cores.any(axis=2).all():
        raise ValueError("Missing core")
    if type(vapor_lane) is not int or vapor_lane not in (0, 1):
        raise ValueError("Invalid vapor lane")
    duration_s = _scalar(duration_s)
    rtol = _scalar(rtol)
    if not np.isfinite(duration_s) or duration_s <= 0 or not 0 < rtol < 1:
        raise ValueError("Invalid interval or tolerance")
    if type(max_attempts) is not int or not 1 <= max_attempts <= MAX_ATTEMPTS:
        raise ValueError("Invalid attempt limit")
    if law not in _LAWS:
        raise ValueError("Unknown law")
    if device != "cpu" and not wp.get_device(device).is_cuda:
        raise ValueError("Expected a CUDA device")
    inputs = [wp.array(x, dtype=_D, device=device) for x in (cores, film, gas)]
    output = wp.array(np.full((n, 10), np.nan), dtype=_D, device=device)
    counts = wp.array(
        np.zeros((n, 3), dtype=np.int32), dtype=int, device=device
    )
    wp.launch(
        _batch,
        dim=n,
        inputs=[
            *inputs,
            vapor_lane,
            duration_s,
            rtol,
            _LAWS[law],
            max_attempts,
        ],
        outputs=[output, counts],
        device=device,
    )
    wp.synchronize_device(device)
    return _checked(
        output.numpy(), counts.numpy(), film, gas, vapor_lane, max_attempts
    )
