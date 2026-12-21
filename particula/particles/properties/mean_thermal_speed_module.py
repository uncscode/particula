"""Mean translational speed of a particle in thermal equilibrium."""

from functools import wraps
from math import isfinite
from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import call_unobserved, native_real, seen_marks
from particula.util.constants import BOLTZMANN_CONSTANT
from particula.util.validate_inputs import (
    validate_finite,
    validate_inputs,
    validate_nonnegative,
    validate_positive,
)

_SCOPE = "particle.transport.mean_thermal_speed.numpy"


def _invoke(checked, args, kwargs):
    """Bind keyword arguments only at the validated function."""
    return checked(*args, **kwargs)


def _observed_speed(checked, args, kwargs):
    """Isolate validation, numeric overloads and NumPy error handlers."""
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
        and np.min(result) > 0
        and np.isfinite(np.max(result))
    ):
        mark(_SCOPE)
    return result


def _speed_query(checked):
    """Keep the common two-float calculation free of array reductions."""
    calculate = checked.__wrapped__

    @wraps(checked)
    def wrapped(*args, **kwargs):
        seen = seen_marks()
        if len(args) == 2 and not kwargs:
            mass, temperature = args
            if type(mass) is type(temperature) is float:
                # Exact floats pass through the input validator unchanged.
                validate_nonnegative(mass, "particle_mass")
                validate_finite(mass, "particle_mass")
                validate_positive(temperature, "temperature")
                validate_finite(temperature, "temperature")
                result = calculate(mass, temperature)
                if seen is not None and _SCOPE not in seen:
                    if result > 0 and isfinite(result):
                        from particula.citations._collection import mark

                        mark(_SCOPE)
                return result
        if seen is None:
            return checked(*args, **kwargs)
        return _observed_speed(checked, args, kwargs)

    return wrapped


@_speed_query
@validate_inputs(
    {
        "particle_mass": "nonnegative",
        "temperature": "positive",
    }
)
def get_mean_thermal_speed(
    particle_mass: Union[float, NDArray[np.float64]],
    temperature: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Return the mean speed relative to the surrounding fluid at equilibrium.

    The Maxwell–Boltzmann mean is √(8 k_B T / (π m)). The most probable
    speed is √(2 k_B T / m) and the RMS speed is √(3 k_B T / m).

    Args:
        particle_mass: Mass m of one particle or molecule in kg. Divide a
            molar mass in kg/mol by the Avogadro constant before calling.
            A physical speed requires positive mass. Zero passes validation
            and leads to division by zero.
        temperature: Positive absolute temperature T in K.

    Returns:
        Mean speed in m/s, with NumPy broadcasting.

    Raises:
        ValueError: For negative mass, nonpositive temperature or nonfinite
            inputs.
        ZeroDivisionError: For zero mass in Python float division.

    Examples:
        ```py
        from particula import particles
        particles.get_mean_thermal_speed(1e-17, 300.0)
        # Approximately 0.03248 m/s.
        ```

    References:
        - Moebs, Ling and Sanny, University Physics Volume 2, Section 2.4,
          pp. 90–91, Eqs. (2.16)–(2.17) and intervening RMS expression.
        - Alonso and Alguacil (2008), p. 373, Eq. (6).
          https://doi.org/10.4209/aaqr.2008.07.0029
    """
    return np.sqrt(
        (8 * BOLTZMANN_CONSTANT * temperature) / (np.pi * particle_mass)
    )
