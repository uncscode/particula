"""Scalar friction of a sphere under slip-corrected Stokes drag."""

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

_SCOPE = "particle.transport.friction.numpy"


def _invoke(checked, args, kwargs):
    """Bind arguments only at the original validated function."""
    return checked(*args, **kwargs)


def _observed_friction(checked, args, kwargs):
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


def _friction_query(checked):
    """Keep the common scalar calculation free of array and binding work."""
    calculate = checked.__wrapped__

    @wraps(checked)
    def wrapped(*args, **kwargs):
        seen = seen_marks()
        if len(args) == 3 and not kwargs:
            radius, mu, slip = args
            if type(radius) is type(mu) is type(slip) is float:
                # The validator passes exact Python floats through unchanged.
                validate_nonnegative(radius, "particle_radius")
                validate_finite(radius, "particle_radius")
                validate_positive(mu, "dynamic_viscosity")
                validate_finite(mu, "dynamic_viscosity")
                validate_positive(slip, "slip_correction")
                validate_finite(slip, "slip_correction")
                result = calculate(radius, mu, slip)
                if seen is not None and _SCOPE not in seen and isfinite(result):
                    from particula.citations._collection import mark

                    mark(_SCOPE)
                return result
        if seen is None:
            return checked(*args, **kwargs)
        return _observed_friction(checked, args, kwargs)

    return wrapped


@_friction_query
@validate_inputs(
    {
        "particle_radius": "nonnegative",
        "dynamic_viscosity": "positive",
        "slip_correction": "positive",
    }
)
def get_friction_factor(
    particle_radius: Union[float, NDArray[np.float64]],
    dynamic_viscosity: float,
    slip_correction: Union[float, NDArray[np.float64]],
):
    """Return drag force per unit relative speed for a sphere.

    At low Reynolds and Mach numbers, the force on the particle is
    F_drag = f (u_fluid − u_particle), where the scalar coefficient is
    f = 6πμr/C. For positive radius it is the reciprocal of mechanical
    mobility under the same conditions.

    Args:
        particle_radius: Nonnegative radius r in m. Zero gives zero friction
            for finite intermediate values.
        dynamic_viscosity: Positive fluid dynamic viscosity μ in Pa·s.
        slip_correction: Supplied positive slip factor C (dimensionless).

    Returns:
        Friction in N·s/m = kg/s, with NumPy broadcasting.

    Raises:
        ValueError: For nonfinite inputs or values outside the stated bounds.

    Examples:
        ```py
        from particula import particles
        particles.get_friction_factor(100e-9, 1.8e-5, 1.5)
        # Approximately 2.26e-11 kg/s.
        ```

    References:
        - Zhang et al. (2012), Section 1, pp. 1065–1066, Eqs. (1) and (4a).
          https://doi.org/10.1080/02786826.2012.690543
        - Donnelly and Mulholland (2003), NISTIR 6935, Section 2, Eq. (2).
          https://doi.org/10.6028/NIST.IR.6935
    """
    return 6 * np.pi * dynamic_viscosity * particle_radius / slip_correction


# Retain validation for callers without a reviewed acceptance boundary.
_unobserved_friction = get_friction_factor.__wrapped__


def _unqualified_friction(law):
    """Preserve dynamic dispatch in the coagulation strategy."""
    return _unobserved_friction if law is get_friction_factor else law
