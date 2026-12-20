"""Observe audited wet endpoints of the four-member study on CUDA."""

from math import pi

import numpy as np
import warp as wp
from growth import DENSITY
from pilot import FILM, GAS, UNIT, VOLUME

DEVICE = "cuda:0"
METRICS = (
    "number",
    "area",
    "moment",
    "mixed",
    "sink",
    "gain",
    "uptake",
    "release",
    *(
        f"{name}_{edge}"
        for edge in (12, 15, 16, "inf")
        for name in (("count", "A", "B", "C") if edge != "inf" else ())
        + ("joint_A", "joint_B", "joint_mixed")
    ),
)
_D = wp.float64
_AREA = wp.constant(_D(4 * pi))
_VOLUME = wp.constant(_D(VOLUME))
_UNIT = wp.constant(wp.vec2d(*UNIT))
_RHO = wp.constant(wp.vec3d(*DENSITY))
_EDGES = wp.constant(wp.vec3d(*(i * 1e-9 for i in (12, 15, 16))))
_INITIAL = wp.constant(_D(sum(FILM)))
_VAPOR = wp.constant(_D(GAS[1]))


@wp.func
def _bin(radius: _D):
    index = int(0)
    for j in range(3):
        if radius > _EDGES[j]:
            index += 1
    return index


@wp.func
def _add_film(gain: _D, correction: _D, c: _D, weight: int):
    # Compensate cancellation against the four starting films.
    total = gain
    error = correction
    for _rep in range(weight):
        t = total + c
        if wp.abs(total) >= c:
            error += (total - t) + c
        else:
            error += (c - t) + total
        total = t
    return total, error


@wp.kernel(enable_backward=False)
def _observe(
    slots: wp.array2d(dtype=wp.vec4d),
    gases: wp.array(dtype=wp.vec2d),
    gross: wp.array(dtype=wp.vec2d),
    out: wp.array2d(dtype=_D),
    done: wp.array(dtype=int),
):
    p = wp.tid()
    totals = wp.vec4d()
    gain = _D(0) - _INITIAL
    correction = _D(0)
    for i in range(4):
        s = slots[p, i]
        w = s[0]
        a = s[1] * _UNIT[0]
        b = s[2] * _UNIT[1]
        c = s[3]
        if w > _D(0):
            volume = a / _RHO[0] + b / _RHO[1] + c / _RHO[2]
            radius = wp.cbrt(_D(3) * volume / _AREA)
            out[p, 1] += w * radius * radius
            out[p, 2] += w * volume * volume
            kind = int(a == _D(0))
            if a > _D(0) and b > _D(0):
                kind = 2
                out[p, 3] += w
            contribution = wp.vec4d(w, w * a, w * b, w * c)
            totals += contribution
            band = _bin(radius)
            for j in range(3):
                if j >= band:
                    for k in range(4):
                        out[p, 8 + 7 * j + k] += contribution[k]
            out[p, wp.min(12 + 7 * band, 29) + kind] += w
            gain, correction = _add_film(gain, correction, c, int(w))
    out[p, 0] = totals[0]
    out[p, 1] *= _AREA / _VOLUME
    out[p, 2] /= _VOLUME
    out[p, 3] /= totals[0]
    out[p, 4] = _VOLUME * (_VAPOR - gases[p][1])
    out[p, 5] = gain + correction
    out[p, 6] = gross[p][0]
    out[p, 7] = gross[p][1]
    for j in range(3):
        for k in range(4):
            out[p, 8 + 7 * j + k] /= totals[k]
        for k in range(3):
            out[p, 12 + 7 * j + k] /= totals[0]
        out[p, 29 + j] /= totals[0]
    done[p] = 1


def observe(slots, gases, gross):
    """Return N × 32 metrics in pilot order from a bounded audited batch.

    Four slots per row contain integer weight, A/B monomer counts and C
    kg per member. Padding is all zero. Supply [inert, C] kg/m³ and
    accepted whole-box [uptake, release] kg. The caller owns trajectory,
    ID, clock and exchange audits, including film addition roundoff.
    """
    n = len(slots)
    for x, shape in ((slots, (n, 4, 4)), (gases, (n, 2)), (gross, (n, 2))):
        if (
            not 1 <= n <= 8192
            or x.shape != shape
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
        ):
            raise ValueError("Invalid endpoint batch")
    counts = slots[:, :, :3]
    w = counts[:, :, 0]
    if (
        (counts > 4).any()
        or (counts != np.floor(counts)).any()
        or (slots[w == 0] != 0).any()
        or (counts[:, :, 1:].sum(2)[w > 0] == 0).any()
        or ((counts[:, :, 1:] * w[:, :, None]).sum(1) != 2).any()
        or (gases[:, 0] != GAS[0]).any()
    ):
        raise ValueError("Invalid multiplicities, cores or inert lane")
    out = wp.zeros((n, 32), dtype=_D, device=DEVICE)
    done = wp.zeros(n, dtype=int, device=DEVICE)
    args = [
        wp.array(x, dtype=t, device=DEVICE)
        for x, t in ((slots, wp.vec4d), (gases, wp.vec2d), (gross, wp.vec2d))
    ]
    wp.launch(_observe, n, [*args, out, done], device=DEVICE)
    wp.synchronize_device(DEVICE)
    values = out.numpy()
    if (done.numpy() != 1).any() or not np.isfinite(values).all():
        raise ArithmeticError("Missing observation or invalid metric")
    return values


def check_zero(values, film_rounding):
    """Check separate no-flux controls using audited merge error in kg."""
    n = len(values)
    if (
        not n
        or values.shape != (n, 32)
        or film_rounding.shape != (n,)
        or not np.isfinite(values).all()
        or not np.isfinite(film_rounding).all()
        or (film_rounding < 0).any()
        or (film_rounding > 1.5 * np.spacing(sum(FILM))).any()
        or values[:, [4, 6, 7]].any()
        or (abs(values[:, 5]) > film_rounding).any()
    ):
        raise ArithmeticError("Invalid exact zero-exchange control")
