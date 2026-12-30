"""Vapor pressure modules for calculating the vapor pressure of a gas."""

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula.gas._citations import gas_query
from particula.gas.properties.dynamic_viscosity import _positive_real
from particula.util.constants import GAS_CONSTANT
from particula.util.validate_inputs import validate_inputs


@gas_query("gas.vapor_pressure.antoine")
@validate_inputs(
    {
        "a": "finite",
        "b": "finite",
        "c": "finite",
        "temperature": "positive",
    }
)
def get_antoine_vapor_pressure(
    a: Union[float, NDArray[np.float64]],
    b: Union[float, NDArray[np.float64]],
    c: Union[float, NDArray[np.float64]],
    temperature: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate vapor pressure using the Antoine equation.

    Use coefficients for log10(P / mmHg) = a - b / (T - c), with T in K.
    The function converts the resulting mmHg to Pa (1 mmHg ≈ 133.3224 Pa).

    For the water fit at 1–100 °C, the denominator is T_C + 233.426.
    Since T_C = T_K - 273.15, this becomes T_K - 39.724. The shift leaves
    the coefficient b unchanged at 1730.63 K.

    Args:
        a: Antoine parameter a (dimensionless).
        b: Antoine temperature coefficient [K].
        c: Temperature offset subtracted from T [K].
        temperature: Temperature in Kelvin [K].

    Returns:
        Vapor pressure in Pascals [Pa].

    Examples:
        ```py title="Example usage"
        import particula as par
        pressure_pa = par.gas.get_antoine_vapor_pressure(
            8.07131, 1730.63, 39.724, 373.15
        )
        print(round(pressure_pa), "Pa")  # 101337 Pa
        ```

    References:
        - Water coefficients in °C and mmHg, Table 1.1, University of Maribor,
          Laboratory Manual for Thermodynamics.
          https://www.fkkt.um.si/egradiva/fajli/english/laboratory_manual_for_thermodynamics.pdf#page=8
        - https://en.wikipedia.org/wiki/Antoine_equation
        - Kelvin conversion details:
          https://onlinelibrary.wiley.com/doi/pdf/10.1002/9781118135341.app1
    """
    vapor_pressure_log = a - (b / (temperature - c))
    vapor_pressure = 10**vapor_pressure_log
    return vapor_pressure * 133.32238741499998  # Convert mmHg to Pa


@gas_query("gas.vapor_pressure.clausius_clapeyron")
@validate_inputs(
    {
        "latent_heat": "positive",
        "temperature_initial": "positive",
        "pressure_initial": "nonnegative",
        "temperature": "positive",
    }
)
def get_clausius_clapeyron_vapor_pressure(
    latent_heat: Union[float, NDArray[np.float64]],
    temperature_initial: Union[float, NDArray[np.float64]],
    pressure_initial: Union[float, NDArray[np.float64]],
    temperature: Union[float, NDArray[np.float64]],
    gas_constant: float = GAS_CONSTANT,
) -> Union[float, NDArray[np.float64]]:
    """Calculate vapor pressure using Clausius-Clapeyron equation.

    Estimate vapor pressure from a reference temperature and pressure.
    This approximation assumes an ideal vapor, constant molar heat of
    vaporization and negligible liquid molar volume compared with the vapor.

    - P_final = P_initial × exp( (L / R) × (1 / T_initial - 1 / T_final) )
        - P_final is Final vapor pressure [Pa].
        - P_initial is Initial vapor pressure [Pa].
        - L is Latent heat of vaporization [J/mol].
        - R is Universal gas constant [J/(mol·K)].
        - T_initial is Initial temperature [K].
        - T_final is Final temperature [K].

    Args:
        latent_heat: Latent heat of vaporization [J/mol].
        temperature_initial: Initial temperature [K].
        pressure_initial: Initial vapor pressure [Pa].
        temperature: Final temperature [K].
        gas_constant: Gas constant (default 8.314 J/(mol·K)).

    Returns:
        Pure vapor pressure [Pa].

    Examples:
        ```py title="Example usage"
        import particula as par
        pressure_pa = par.gas.get_clausius_clapeyron_vapor_pressure(
            40660, 373.15, 101325, 300
        )
        print(round(pressure_pa), "Pa")  # 4149 Pa
        ```

    References:
        - Flowers et al. (2019), Chemistry 2e, Section 10.3, two-point form.
          https://openstax.org/books/chemistry-2e/pages/10-3-phase-transitions
    """
    return pressure_initial * np.exp(
        (latent_heat / gas_constant)
        * (1 / temperature_initial - 1 / temperature)
    )


def _validate_buck_phase(phase: str) -> str:
    """Require one reference surface or the historical temperature switch."""
    if not isinstance(phase, str) or phase not in ("auto", "liquid", "ice"):
        raise ValueError("Buck phase must be 'auto', 'liquid' or 'ice'")
    return phase


def _buck_uses(supplied, result):
    """Credit only surfaces selected in the returned pressure array."""
    phase = supplied.get("phase", "auto")
    temperature = supplied["temperature"]
    if type(phase) is not str or not (
        _positive_real(temperature) and _positive_real(result)
    ):
        return
    if phase != "auto":
        yield f"gas.vapor_pressure.buck.{phase}"
        return
    celsius = np.asarray(temperature) - 273.15
    if np.any(celsius < 0.0):
        yield "gas.vapor_pressure.buck.ice"
    if np.any(celsius >= 0.0):
        yield "gas.vapor_pressure.buck.liquid"


@gas_query(select=_buck_uses)
@validate_inputs({"temperature": "positive"})
def get_buck_vapor_pressure(
    temperature: Union[float, NDArray[np.float64]],
    phase: str = "auto",
) -> Union[float, NDArray[np.float64]]:
    """Calculate Buck saturation vapor pressure over liquid water or ice.

    The fits use temperature T in °C and give pressure in Pa without a
    moist-air enhancement factor.

    - Ice: p = 6.1115 × exp((23.036 - T/333.7) × T / (279.82 + T)) × 100
    - Liquid: p = 6.1121 × exp((18.678 - T/234.5) × T / (257.14 + T)) × 100

    Args:
        temperature: Positive absolute temperature in K, scalar or array.
        phase: "auto" uses ice below 273.15 K and liquid at and above it.
            "liquid" includes supercooled water. "ice" always uses the ice
            fit, an extrapolation above 273.15 K.

    Returns:
        Saturation vapor pressure in Pa with the input temperature shape.

    Raises:
        ValueError: If the phase is unknown or temperature is invalid.

    References:
        Buck Research Instruments, CR-1A User's Manual, Appendix 1, Note 1.
        https://www.hygrometers.com/wp-content/uploads/CR-1A-users-manual-2009-12.pdf#page=21
    """
    _validate_buck_phase(phase)
    temp = np.array(temperature) - 273.15
    ice = (
        6.1115 * np.exp((23.036 - temp / 333.7) * temp / (279.82 + temp)) * 100
    )
    if phase == "ice":
        return ice
    liquid = (
        6.1121 * np.exp((18.678 - temp / 234.5) * temp / (257.14 + temp)) * 100
    )
    if phase == "liquid":
        return liquid
    return ice * (temp < 0.0) + liquid * (temp >= 0.0)
