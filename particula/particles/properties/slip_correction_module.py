"""Cunningham slip correction for a spherical particle in a gas."""

from functools import wraps
from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import call_unobserved, native_real, seen_marks
from particula.util.validate_inputs import (
    _validation_value,
    validate_finite,
    validate_inputs,
    validate_nonnegative,
)

_SCOPE = "particle.transport.slip.numpy"


def _validate_and_calculate(calculate, kn):
    """Apply the same nonnegative and finite constraints as validate_inputs."""
    if kn is not None:
        value = _validation_value(kn)
        validate_nonnegative(value, "knudsen_number")
        validate_finite(value, "knudsen_number")
    return calculate(kn)


def _opaque_call(func, *args, **kwargs):
    """Mask conversions and arithmetic that can execute arbitrary Python."""
    from particula.citations._collection import suppress

    with suppress():
        return call_unobserved(func, *args, **kwargs)


def _isolated_slip(calculate, kn, seen):
    """Keep conversions, ufunc error handlers and warnings inside this call."""
    from particula.citations._collection import _current

    if _current() is None:
        return call_unobserved(_validate_and_calculate, calculate, kn)
    eligible = _SCOPE not in seen and native_real(kn)
    result = _opaque_call(_validate_and_calculate, calculate, kn)
    if eligible:
        _record_slip(result)
    return result


def _invoke_with_arguments(checked, args, kwargs):
    """Unpack caller keywords only at the original validated function."""
    return checked(*args, **kwargs)


def _slip_query(calculate):
    """Place validation and the formula inside the same citation boundary."""
    # Retain the normal validator's binding and errors for unusual calls.
    checked = validate_inputs({"knudsen_number": "nonnegative"})(calculate)

    @wraps(calculate)
    def wrapped(*args, **kwargs):
        seen = seen_marks()
        if len(args) == 1 and not kwargs:
            kn = args[0]
        elif (
            not args
            and len(kwargs) == 1
            and type(next(iter(kwargs))) is str
            and "knudsen_number" in kwargs
        ):
            kn = kwargs["knudsen_number"]
        else:
            if seen is None:
                return checked(*args, **kwargs)
            return _opaque_call(_invoke_with_arguments, checked, args, kwargs)

        # For a Python float in this interval, the exponent lies between
        # -110 and -1.1e-300. Every intermediate is finite and normal, so
        # neither an arithmetic overload nor a NumPy FP handler can run.
        # Other values use the same formula inside the isolated boundary.
        if seen is not None and not (type(kn) is float and 0.01 <= kn <= 1e300):
            return _isolated_slip(calculate, kn, seen)
        result = _validate_and_calculate(calculate, kn)
        if seen is not None and _SCOPE not in seen:
            _record_slip(result)
        return result

    return wrapped


@_slip_query
def get_cunningham_slip_correction(
    knudsen_number: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the Cunningham slip correction factor for small particles in a
    fluid.

    The slip correction factor (C_c) accounts for non-continuum effects on
    small particles, correcting for the no-slip assumption used in Stokes'
    law. It is calculated using:

    - C_c = 1 + Kn × (1.257 + 0.4 × exp(-1.1 / Kn))
        - Kn is the molecular mean free path divided by sphere radius
          (twice the mean free path divided by diameter). At zero, C_c = 1.

    Args:
        knudsen_number: Knudsen number (dimensionless).

    Returns:
        Slip correction factor (dimensionless).

    Examples:
        ``` py title="Example"
        import particula as par
        par.particles.get_cunningham_slip_correction(0.1)
        # Output: 1.1257006680680317
        ```

    References:
        - C. N. Davies (1945), Definitive equations for the fluid resistance
          of spheres, abstract, slip correction in gases.
          https://doi.org/10.1088/0959-5309/57/4/301
        - Mailler et al. (2023), AerSett v1.0, Section 5, Eqs. (19), (22).
          https://doi.org/10.5194/gmd-16-1119-2023
    """
    # At Kn = 0 the exponent tends to negative infinity and Cc tends to one.
    exponent = np.divide(
        -1.1,
        knudsen_number,
        out=np.full_like(knudsen_number, -np.inf, dtype=np.float64),
        where=knudsen_number != 0,
    )
    return 1 + knudsen_number * (1.257 + 0.4 * np.exp(exponent))


def _record_slip(result):
    """Record a nonempty finite result from an ordinary numeric operand."""
    from particula.citations._collection import _current, mark

    if _current() is None:
        return
    # The fit is >= 1 for nonnegative inputs. Only its upper end can overflow.
    if native_real(result) and np.size(result) and np.isfinite(np.max(result)):
        mark(_SCOPE)
