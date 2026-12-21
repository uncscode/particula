"""Dynamic viscosity of air from Sutherland's dilute-gas temperature law."""

from functools import wraps
from math import isfinite

import numpy as np

from particula._citation_guard import call_unobserved, native_real, seen_marks
from particula.util.constants import (
    REF_TEMPERATURE_STP,
    REF_VISCOSITY_AIR_STP,
    SUTHERLAND_CONSTANT,
)
from particula.util.validate_inputs import (
    validate_finite,
    validate_inputs,
    validate_positive,
)

_LAW = "gas.viscosity.sutherland.numpy"
_CONSTANT = "gas.viscosity.air_constant"
_VISCOSITY = "gas.viscosity.reference_viscosity"
_TEMPERATURE = "gas.viscosity.reference_temperature"
_DEFAULT_USES = frozenset((_LAW, _CONSTANT, _VISCOSITY, _TEMPERATURE))


def _positive_real(value):
    """Require positive finite native values without coercing user objects."""
    if type(value) is int:
        return value > 0
    return (
        native_real(value)
        and np.size(value)
        and np.min(value) > 0
        and np.isfinite(np.max(value))
    )


def _invoke(checked, args, kwargs):
    """Bind caller arguments only at the original validated function."""
    return checked(*args, **kwargs)


def _isolated_query(checked, args, kwargs):
    """Keep conversions, overloaded arithmetic and warnings out of capture."""
    from particula.citations._collection import _current, mark, suppress

    if _current() is None:
        return call_unobserved(_invoke, checked, args, kwargs)
    with suppress():
        result = call_unobserved(_invoke, checked, args, kwargs)
    if (
        all(type(key) is str for key in kwargs)
        and all(_positive_real(value) for value in args)
        and all(_positive_real(value) for value in kwargs.values())
        and _positive_real(result)
    ):
        mark(_LAW)
        mark(_CONSTANT)
        if len(args) < 2 and "reference_viscosity" not in kwargs:
            mark(_VISCOSITY)
        if len(args) < 3 and "reference_temperature" not in kwargs:
            mark(_TEMPERATURE)
    return result


def _viscosity_query(checked):
    """Specialize the common single-float call and preserve general binding."""
    calculate = checked.__wrapped__

    @wraps(checked)
    def wrapped(*args, **kwargs):
        seen = seen_marks()
        if len(args) == 1 and not kwargs and type(args[0]) is float:
            # Exact Python floats need no coercion or NumPy error handling.
            temperature = args[0]
            validate_positive(temperature, "temperature")
            validate_finite(temperature, "temperature")
            result = calculate(temperature)
            if seen is not None and not _DEFAULT_USES <= seen:
                if result > 0 and isfinite(result):
                    from particula.citations._collection import _current, mark

                    if _current() is not None:
                        for scope in _DEFAULT_USES:
                            mark(scope)
            return result
        if seen is None:
            return checked(*args, **kwargs)
        return _isolated_query(checked, args, kwargs)

    return wrapped


@_viscosity_query
@validate_inputs({"temperature": "positive"})
def get_dynamic_viscosity(
    temperature: float,
    reference_viscosity: float = REF_VISCOSITY_AIR_STP,
    reference_temperature: float = REF_TEMPERATURE_STP,
) -> float:
    """Calculate the dynamic viscosity of air using Sutherland's formula.

    - μ(T) = μ₀ × (T / T₀)^(3/2) × (T₀ + S) / (T + S)
        - μ(T) is the dynamic viscosity at temperature T (Pa·s).
        - μ₀ is the reference viscosity (Pa·s).
        - T is the temperature in Kelvin.
        - T₀ is the reference temperature in Kelvin.
        - S is fixed at 110.4 K, including with custom reference values.

    Args:
        temperature: Desired air temperature in Kelvin. Must be > 0.
        reference_viscosity: Dynamic viscosity in Pa·s at the reference
            temperature (default 1.716e-5 Pa·s).
        reference_temperature: Gas temperature in Kelvin for the reference
            viscosity (default 273.15 K).

    Returns:
        Dynamic viscosity of air at the given temperature in Pa·s.

    Examples:
        ``` py title="Example Float Usage"
        import particula as par
        par.gas.get_dynamic_viscosity(300.0)
        # Output (approx.): 1.846e-05
        ```

    References:
        - W. Sutherland (1893), p. 513, Eq. (3), temperature dependence.
          https://doi.org/10.1080/14786449308620508
        - B. J. Cantwell (2024), Aircraft and Rocket Propulsion, AA283
          course reader, Section 1.3.4, Eq. (1.40), air parameters.
    """
    return (
        reference_viscosity
        * (temperature / reference_temperature) ** 1.5
        * (reference_temperature + SUTHERLAND_CONSTANT)
        / (temperature + SUTHERLAND_CONSTANT)
    )


# Internal consumers without an accepted-use boundary retain the original
# validated calculation. Only the outer decorator collects evidence.
_unobserved_viscosity = get_dynamic_viscosity.__wrapped__


def _unqualified_law(law):
    """Keep dynamic dispatch while withholding credit from unaudited paths."""
    return _unobserved_viscosity if law is get_dynamic_viscosity else law
