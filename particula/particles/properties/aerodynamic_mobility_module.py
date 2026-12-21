"""Mechanical mobility of a sphere under slip-corrected Stokes drag."""

from functools import wraps
from math import isfinite
from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import call_unobserved, native_real, seen_marks
from particula.util.validate_inputs import (
    validate_finite,
    validate_inputs,
    validate_nonnegative,
    validate_positive,
)

_SCOPE = "particle.transport.mobility.numpy"


def _invoke(checked, args, kwargs):
    """Bind arguments only at the original validated function."""
    return checked(*args, **kwargs)


def _observed_mobility(checked, args, kwargs):
    """Isolate conversions, overloaded arithmetic and NumPy error handlers."""
    from particula.citations._collection import _current, mark, suppress

    if _current() is None:
        return call_unobserved(_invoke, checked, args, kwargs)
    with suppress():
        result = call_unobserved(_invoke, checked, args, kwargs)
    if (
        all(type(key) is str for key in kwargs)
        and all(native_real(value) for value in args)
        and all(native_real(value) for value in kwargs.values())
        and native_real(result)
        and np.size(result)
        and np.isfinite(np.max(result))
    ):
        mark(_SCOPE)
    return result


def _mobility_query(checked):
    """Keep the common scalar calculation free of array and binding work."""
    calculate = checked.__wrapped__

    @wraps(checked)
    def wrapped(*args, **kwargs):
        seen = seen_marks()
        if len(args) == 3 and not kwargs:
            radius, slip, mu = args
            if type(radius) is type(slip) is type(mu) is float:
                # The validator passes exact Python floats through unchanged.
                validate_positive(radius, "particle_radius")
                validate_finite(radius, "particle_radius")
                validate_nonnegative(slip, "slip_correction_factor")
                validate_finite(slip, "slip_correction_factor")
                validate_positive(mu, "dynamic_viscosity")
                validate_finite(mu, "dynamic_viscosity")
                result = calculate(radius, slip, mu)
                if seen is not None and _SCOPE not in seen and isfinite(result):
                    from particula.citations._collection import mark

                    mark(_SCOPE)
                return result
        if seen is None:
            return checked(*args, **kwargs)
        return _observed_mobility(checked, args, kwargs)

    return wrapped


@_mobility_query
@validate_inputs(
    {
        "particle_radius": "positive",
        "slip_correction_factor": "nonnegative",
        "dynamic_viscosity": "positive",
    }
)
def get_aerodynamic_mobility(
    particle_radius: Union[float, NDArray[np.float64]],
    slip_correction_factor: Union[float, NDArray[np.float64]],
    dynamic_viscosity: float,
) -> Union[float, NDArray[np.float64]]:
    """Return steady speed per unit applied force for a sphere.

    Assume slip-corrected Stokes drag at low Reynolds number.
    With diameter d = 2r, mechanical mobility B = C / (3πμd) = C / (6πμr).
    For positive slip factor C, the friction coefficient is 1/B. Electrical
    mobility is qB for charge q, and diffusivity is k_B T B in m²/s.

    Args:
        particle_radius: Positive radius r in m.
        slip_correction_factor: Supplied nonnegative factor C (dimensionless).
        dynamic_viscosity: Positive dynamic viscosity μ in Pa·s.

    Returns:
        Mechanical mobility in m/(N·s) = s/kg, with NumPy broadcasting.

    Raises:
        ValueError: For nonfinite inputs or values outside the stated bounds.

    Examples:
        ```py
        from particula import particles
        particles.get_aerodynamic_mobility(100e-9, 1.5, 1.8e-5)
        # Approximately 4.42e10 s/kg.
        ```

    References:
        - Donnelly and Mulholland (2003), NISTIR 6935, Section 2, Eq. (2).
          https://doi.org/10.6028/NIST.IR.6935
        - Song et al. (2022), Section 2.1.1, Eq. (1) and Appendix A.
          https://doi.org/10.5194/amt-15-3513-2022
    """
    return slip_correction_factor / (
        6 * np.pi * dynamic_viscosity * particle_radius
    )


# Keep input validation for consumers outside the reviewed query boundary.
_unobserved_mobility = get_aerodynamic_mobility.__wrapped__
