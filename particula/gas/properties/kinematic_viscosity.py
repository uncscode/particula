"""Kinematic viscosity for fluids.

Long Description:
    The kinematic viscosity (ν) is the ratio of the dynamic viscosity (μ)
    to the density (ρ).

Equation:
    - ν = μ / ρ

Where:
    - ν : Kinematic viscosity [m²/s].
    - μ : Dynamic viscosity [Pa·s].
    - ρ : Fluid density [kg/m³].

References:
    - IUPAC, Gold Book, "kinematic viscosity" (2025).
      https://doi.org/10.1351/goldbook.K03395

"""

from particula._citation_guard import call_unobserved, current_witness
from particula.gas._citations import gas_query
from particula.gas.properties import dynamic_viscosity as viscosity
from particula.gas.properties.dynamic_viscosity import (
    _positive_real,
    _unobserved_viscosity,
)
from particula.util.constants import (
    REF_TEMPERATURE_STP,
    REF_VISCOSITY_AIR_STP,
)
from particula.util.validate_inputs import validate_inputs

_KINEMATIC = "gas.viscosity.kinematic"
_AIR_USES = viscosity._DEFAULT_USES | {_KINEMATIC}
_NATIVE_LAW = _unobserved_viscosity


def _native_air_dispatch(_=None):
    """Check the law and conversion before and after a direct query."""
    return (
        _unobserved_viscosity is _NATIVE_LAW
        and get_kinematic_viscosity is _NATIVE_CONVERSION
        and _unobserved_conversion is _NATIVE_RATIO
    )


def _air_uses(supplied, result):
    """Distinguish explicit reference values from the air defaults."""
    if (
        not _native_air_dispatch()
        or not _positive_real(result)
        or not all(_positive_real(value) for value in supplied.values())
    ):
        return ()
    uses = set(_AIR_USES)
    if "reference_viscosity" in supplied:
        uses.remove(viscosity._VISCOSITY)
    if "reference_temperature" in supplied:
        uses.remove(viscosity._TEMPERATURE)
    return uses


@gas_query(_KINEMATIC)
@validate_inputs({"dynamic_viscosity": "positive", "fluid_density": "positive"})
def get_kinematic_viscosity(
    dynamic_viscosity: float,
    fluid_density: float,
) -> float:
    """Calculate the kinematic viscosity of a fluid.

    The function calculates ν by dividing the dynamic viscosity (μ)
    by the fluid density (ρ).

    - ν = μ / ρ
        - ν is Kinematic viscosity [m²/s].
        - μ is Dynamic viscosity [Pa·s].
        - ρ is Fluid density [kg/m³].

    Args:
        dynamic_viscosity: Dynamic viscosity of the fluid [Pa·s].
        fluid_density: Density of the fluid [kg/m³].

    Returns:
        The kinematic viscosity [m²/s].

    Examples:
        ```py title="Example usage"
        import particula as par
        par.gas.get_kinematic_viscosity(1.8e-5, 1.2)
        # Output: ~1.5e-5
        ```

    References:
        - IUPAC, Gold Book, entry K03395.
          https://doi.org/10.1351/goldbook.K03395
    """
    return dynamic_viscosity / fluid_density


@gas_query(select=_air_uses, check_dispatch=_native_air_dispatch)
@validate_inputs({"temperature": "positive", "fluid_density": "positive"})
def get_kinematic_viscosity_via_system_state(
    temperature: float,
    fluid_density: float,
    reference_viscosity: float = REF_VISCOSITY_AIR_STP,
    reference_temperature: float = REF_TEMPERATURE_STP,
) -> float:
    """Calculate the kinematic viscosity of air by first computing its dynamic
    viscosity.

    The calculation divides the Sutherland dynamic viscosity by the
    supplied density. Only omitted reference values earn default credit.

    - ν = μ / ρ
        - ν is Kinematic viscosity [m²/s].
        - μ is Dynamic viscosity [Pa·s].
        - ρ is Fluid density [kg/m³].

    Where:
        - ν is Kinematic viscosity [m²/s].
        - μ is Dynamic viscosity [Pa·s].
        - ρ is Fluid density [kg/m³].

    Args:
        temperature: Desired air temperature [K]. Must be > 0.
        fluid_density: Density of the fluid [kg/m³].
        reference_viscosity: Reference dynamic viscosity [Pa·s].
        reference_temperature: Reference temperature [K].

    Returns:
        The kinematic viscosity of air [m²/s].

    Examples:
        ```py title="Example usage"
        import particula as par
        par.gas.get_kinematic_viscosity_via_system_state(300, 1.2)
        # Output: ~1.5e-5
        ```

    References:
        - W. Sutherland (1893), p. 513, Eq. (3).
          https://doi.org/10.1080/14786449308620508
    """
    law = _unobserved_viscosity
    # A floating-point diagnostic may run another full shear calculation.
    # Keep the step's witness private until both operations have returned.
    dynamic_viscosity = call_unobserved(
        law,
        temperature=temperature,
        reference_viscosity=reference_viscosity,
        reference_temperature=reference_temperature,
    )
    convert = get_kinematic_viscosity
    # Only the outer query or accepted shear step can publish this use.
    calculate = (
        _unobserved_conversion if convert is _NATIVE_CONVERSION else convert
    )
    result = call_unobserved(
        calculate,
        dynamic_viscosity=dynamic_viscosity,
        fluid_density=fluid_density,
    )
    if witness := current_witness():
        witness.viscosity(law, calculate, dynamic_viscosity, result)
    return result


_NATIVE_CONVERSION = get_kinematic_viscosity
_NATIVE_RATIO = get_kinematic_viscosity.__wrapped__
_unobserved_conversion = _NATIVE_RATIO
_unobserved_air = get_kinematic_viscosity_via_system_state.__wrapped__
