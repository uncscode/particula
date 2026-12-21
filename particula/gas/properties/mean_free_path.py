"""Viscosity-based molecular mean free path in a dilute gas."""

import logging
from functools import wraps
from typing import Optional, Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import call_unobserved, seen_marks
from particula.gas.properties.dynamic_viscosity import (
    _DEFAULT_USES as _AIR_VISCOSITY,
)
from particula.gas.properties.dynamic_viscosity import (
    _positive_real,
    get_dynamic_viscosity,
)
from particula.util.constants import (
    GAS_CONSTANT,
    MOLECULAR_WEIGHT_AIR,
)  # type: ignore

logger = logging.getLogger("particula")

_SCOPE = "gas.mean_free_path.numpy"
_AIR_MASS = "gas.mean_free_path.air_molar_mass"
_DEFAULT_USES = frozenset((_SCOPE, _AIR_MASS))
_NATIVE_VISCOSITY = get_dynamic_viscosity


def _path_query(calculate):
    """Distinguish an omitted air mass from an equal caller-supplied value."""
    missing = object()
    air, default_temperature, default_pressure, _ = calculate.__defaults__

    @wraps(calculate)
    def wrapped(
        molar_mass=missing,
        temperature=default_temperature,
        pressure=default_pressure,
        dynamic_viscosity=None,
    ):
        default_air = molar_mass is missing
        mass = air if default_air else molar_mass
        # Defaults are known positive scalars. Check only overrides before
        # skipping isolation for repeated scalar queries.
        seen = seen_marks()
        if seen is None or (
            _SCOPE in seen
            and (
                _AIR_MASS in seen
                if default_air
                else type(mass) is float and mass > 0
            )
            and (
                _AIR_VISCOSITY <= seen
                if dynamic_viscosity is None
                else type(dynamic_viscosity) is float
            )
            and (
                temperature is default_temperature
                or (type(temperature) is float and temperature > 0)
            )
            and (
                pressure is default_pressure
                or (
                    (type(pressure) is int or type(pressure) is float)
                    and pressure > 0
                )
            )
        ):
            return calculate(mass, temperature, pressure, dynamic_viscosity)
        return _observed_path(
            calculate,
            default_air,
            mass,
            temperature,
            pressure,
            dynamic_viscosity,
        )

    return wrapped


def _observed_path(calculate, default_air, mass, temperature, pressure, mu):
    """Publish the nested viscosity only after accepting the final length."""
    from particula.citations._collection import _current, mark, suppress

    if _current() is None:
        return call_unobserved(calculate, mass, temperature, pressure, mu)
    with suppress():
        result = call_unobserved(calculate, mass, temperature, pressure, mu)
    if all(
        _positive_real(v) for v in (mass, temperature, pressure, result)
    ) and (mu is None or _positive_real(mu)):
        mark(_SCOPE)
        if default_air:
            mark(_AIR_MASS)
        if mu is None and get_dynamic_viscosity is _NATIVE_VISCOSITY:
            for scope in _AIR_VISCOSITY:
                mark(scope)
    return result


@_path_query
def get_molecule_mean_free_path(
    molar_mass: Union[float, NDArray[np.float64]] = MOLECULAR_WEIGHT_AIR,  # type: ignore
    temperature: float = 298.15,
    pressure: float = 101325,
    dynamic_viscosity: Optional[float] = None,
) -> Union[float, NDArray[np.float64]]:
    """Calculate the viscosity-based molecular mean free path in a dilute gas.

    The specific gas constant is R/M. Changing M alone retains the air
    viscosity model unless you supply the gas viscosity separately.

    - λ = (μ / P) √(π R T / (2 M))
        - λ is Mean free path [m].
        - μ is Dynamic viscosity [Pa·s].
        - P is Gas pressure [Pa].
        - M is Molar mass [kg/mol].
        - R is Universal gas constant [J/(mol·K)].
        - T is Gas temperature [K].

    Args:
        molar_mass: Positive gas molar mass [kg/mol], scalar or array.
            Defaults to 0.0289644 kg/mol for dry air.
        temperature: The temperature of the gas [K].
        pressure: The pressure of the gas [Pa].
        dynamic_viscosity: The dynamic viscosity of the gas [Pa·s].
            If None, it will be calculated based on the temperature.

    Returns:
        Mean free path [m], elementwise for an array of molar masses.

    Raises:
        ValueError: For nonpositive temperature, pressure or molar mass.

    Examples:
        ```py title="Example usage"
        import particula as par
        par.gas.get_molecule_mean_free_path()
        # Returns mean free path at ~298K and 101325Pa, ~6.65e-8 m
        ```

    References:
        - N. G. Hadjiconstantinou (2006), p. 111301-4, Eq. (8).
          https://doi.org/10.1063/1.2393436
        - U.S. Standard Atmosphere, 1976, §1.2.4, p. 9, after Eq. (21).
          https://ntrs.nasa.gov/citations/19770009539
    """
    # check inputs are positive
    if temperature <= 0:
        logger.error("Temperature must be positive [Kelvin]")
        raise ValueError("Temperature must be positive [Kelvin]")
    if pressure <= 0:
        logger.error("Pressure must be positive [Pascal]")
        raise ValueError("Pressure must be positive [Pascal]")
    # A plain float comparison already gives the scalar truth value.
    invalid: bool | np.bool_ | NDArray[np.bool_] = molar_mass <= 0
    if type(molar_mass) is not float:
        invalid = np.any(invalid)
    if invalid:
        logger.error("Molar mass must be positive [kg/mol]")
        raise ValueError("Molar mass must be positive [kg/mol]")
    if dynamic_viscosity is None:
        dynamic_viscosity = get_dynamic_viscosity(temperature)
    gas_constant = float(GAS_CONSTANT)

    return (2 * dynamic_viscosity / pressure) / (
        8 * molar_mass / (np.pi * gas_constant * temperature)
    ) ** 0.5


# Unreviewed consumers supply viscosity and use the calculation directly.
_unobserved_path = get_molecule_mean_free_path.__wrapped__


def _unqualified_path(path):
    """Preserve dynamic dispatch on unreviewed paths."""
    return _unobserved_path if path is get_molecule_mean_free_path else path
