"""Closed-box cloud-to-rain mass transfer from WRF option 1 (Kessler).

Cloud water qc and rainwater qr are kg water per kg dry air. With no
sedimentation the rain available to receive production is the initial qr.
Evaluate both terms on the initial state, before any saturation adjustment.
There is no vapor exchange, fallout, heat tendency or drop number here.

Let A = max(qc - 0.001, 0) / 1000 s and b = 2.2 qr**0.875 per second,
with qr expressed in kg/kg. The accretion coefficient has units
(kg/kg)**(-0.875) / s. WRF uses the full interval dt and f = 1/(1 + b dt).
Its production P = qc (1 - f) + f A dt satisfies

    P / dt = (A + b qc) / (1 + b dt).

The limit as dt tends to zero gives the continuous sensitivity law.
WRF clamps negative rain to zero in b and clips both updated masses at
zero. In exact arithmetic for nonnegative inputs, P <= qc exactly when
A dt <= qc. Outside that domain WRF can clip cloud without reducing the
rain credit. Particula rejects computed A dt > qc. At nominal equality
rounding can also cause rejection, e.g. qc = 0.009 kg/kg and dt = 1125 s.

The law has no positive rain floor. In IEEE binary32 round-to-nearest,
1 + b dt can round to 1 for b dt at or below about 2**-24, erasing
accretion in 1 - 1/(1 + b dt). The corresponding qr scale is
(2**-24 / (2.2 dt))**(1/0.875), about 2.09e-11 kg/kg at 60 s.
For qc = 9e-4 and qr = 1e-11 kg/kg, a NumPy float32 transcription leaves
qr unchanged after 30 such steps. Particula evaluates the fraction
directly in float64 and reaches qr about 3.17764e-4 kg/kg. This example
illustrates precision dependence only. Compiled WRF behavior can vary
with precision and evaluation order.

References:
    Edwin Kessler (1969), historical origin of the warm-cloud scheme
    as credited in the ARW technical note (NCAR/TN–475+STR, §8.1.1, p. 66).
    https://doi.org/10.1007/978-1-935704-36-2
    https://www2.mmm.ucar.edu/wrf/users/docs/attic/arw_v3_bw.pdf#page=78
    The collection equations, coefficients and finite step were verified
    against the WRF source below. The monograph was not checked for them.
    NCAR, WRF v4.6.1, Registry/Registry.EM_COMMON line 3015 (option 1),
    phys/module_mp_kessler.F lines 23-26, 78 and 205-212.
    https://github.com/wrf-model/WRF/blob/d66e442fccc04111067e29274c9f9eaccc3cef28/phys/module_mp_kessler.F#L205-L212
    ARW technical note, section 2.3 (dry-air mixing ratios).
    https://www2.mmm.ucar.edu/wrf/users/docs/attic/arw_v3_bw.pdf#page=21

Examples:
    >>> import numpy as np
    >>> from particula.dynamics.bulk.kessler import (
    ...     get_kessler_collection_rates, get_wrf_kessler_transfer,
    ... )
    >>> qc, qr = np.array([0.001, 0.002]), np.zeros(2)
    >>> conversion, accretion = get_kessler_collection_rates(qc, qr)
    >>> conversion.tolist(), accretion.tolist()
    ([0.0, 1e-06], [0.0, 0.0])
    >>> transfer = get_wrf_kessler_transfer(qc, qr, 100.0)
    >>> (qc - transfer).tolist(), (qr + transfer).tolist()
    ([0.001, 0.0019], [0.0, 0.0001])
"""

import sys

import numpy as np
from numpy.typing import NDArray

from particula.citations._collection import mark

_Vector = NDArray[np.float64]
_CLOUD_THRESHOLD = 0.001  # kg/kg dry air
_CONVERSION_TIME = 1000.0  # s
_ACCRETION_COEFFICIENT = 2.2
_RAIN_EXPONENT = 0.875


def _collection_inputs(qc: _Vector, qr: _Vector) -> tuple[_Vector, _Vector]:
    """Return excess cloud water (kg/kg) and accretion frequency (1/s)."""
    for name, field in (("qc", qc), ("qr", qr)):
        if type(field) is not np.ndarray or field.dtype != np.float64:
            raise TypeError(f"{name} must be a float64 NumPy array")
        if field.ndim != 1 or not field.size or field.shape != qc.shape:
            raise ValueError("qc and qr require matching nonempty vectors")
        if not np.all(np.isfinite(field)) or np.any(field < 0):
            raise ValueError(f"{name} must be finite and nonnegative")
    excess = np.maximum(qc - _CLOUD_THRESHOLD, 0.0)
    frequency = _ACCRETION_COEFFICIENT * qr**_RAIN_EXPONENT
    return excess, frequency


def get_kessler_collection_rates(
    qc: _Vector, qr: _Vector
) -> tuple[_Vector, _Vector]:
    """Compute instantaneous autoconversion and accretion for sensitivity work.

    Args:
        qc: Nonnegative finite cloud water in kg/kg dry air, shape (boxes,).
        qr: Nonnegative finite rainwater in kg/kg dry air, same shape.

    Returns:
        Two new float64 vectors (autoconversion, accretion) in kg/kg/s.
        Their sum is the rain tendency and its negative the cloud tendency.
        Multiplication by dt alone omits the WRF finite-step denominator.

    Raises:
        TypeError: Inputs are not plain float64 NumPy arrays.
        ValueError: Vectors are empty, mismatched or outside the domain.
        FloatingPointError: A rate overflows float64.
    """
    excess, frequency = _collection_inputs(qc, qr)
    with np.errstate(over="raise", under="ignore"):
        conversion = excess / _CONVERSION_TIME
        accretion = frequency * qc
    mark("bulk.kessler.continuous")
    return conversion, accretion


def _time_step_seconds(time_step: float) -> float:
    """Validate one shared collection interval for either integration rule."""
    if type(time_step) not in (float, int, np.float64):
        raise TypeError("time_step requires a scalar number of seconds")
    if not 0 <= time_step <= sys.float_info.max:
        raise ValueError("time_step must be finite and nonnegative")
    return float(time_step)


def get_wrf_kessler_transfer(
    qc: _Vector, qr: _Vector, time_step: float
) -> _Vector:
    """Compute one conservative WRF v4.6.1 collection increment per box.

    Args:
        qc: Nonnegative finite cloud water in kg/kg dry air, shape (boxes,).
        qr: Nonnegative finite rainwater in kg/kg dry air, same shape.
        time_step: Finite nonnegative seconds shared by all boxes. Steps
            up to 1000 s satisfy the donor bound for every cloud amount.

    Returns:
        A new float64 vector P in kg/kg dry air. Apply as (qc - P, qr + P).
        Keep P for diagnostics since it can be smaller than a spacing of qc.
        Zero time returns zeros. Inputs are unchanged.

    Raises:
        TypeError: Inputs are not plain float64 NumPy arrays or the interval
            is not a Python float, int or NumPy float64.
        ValueError: Vectors are empty, mismatched or outside the domain,
            the interval is invalid or autoconversion exceeds available cloud.
        FloatingPointError: Production or the updated rain overflows float64.
    """
    excess, frequency = _collection_inputs(qc, qr)
    dt = _time_step_seconds(time_step)
    if dt == 0:
        return np.zeros_like(qc)

    with np.errstate(over="raise", under="ignore"):
        conversion = (dt / _CONVERSION_TIME) * excess
        if np.any(conversion > qc):
            raise ValueError("Autoconversion exceeds available cloud water")
        # Evaluate 1 - f without subtracting nearly equal numbers. Scaling
        # by 1/dt for long steps also avoids overflow of b dt.
        if dt >= 1:
            fraction = frequency / (frequency + 1 / dt)
        else:
            scaled = frequency * dt
            fraction = scaled / (1 + scaled)
        # Convex combination of A dt and qc. Cap only final roundoff.
        transfer = np.minimum(qc, conversion + (qc - conversion) * fraction)
        np.add(qr, transfer)  # Require a representable rain update.
    mark("bulk.kessler.wrf461")
    return transfer
