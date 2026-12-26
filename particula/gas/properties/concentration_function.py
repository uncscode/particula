"""Function for calculating the gas concentrations."""

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula.util.constants import GAS_CONSTANT
from particula.util.validate_inputs import validate_inputs


@validate_inputs(
    {
        "partial_pressure": "nonnegative",
        "molar_mass": "positive",
        "temperature": "positive",
    }
)
def get_concentration_from_pressure(
    partial_pressure: Union[float, NDArray[np.float64]],
    molar_mass: Union[float, NDArray[np.float64]],
    temperature: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the concentration of a gas using the ideal gas law.

    The concentration is determined from the partial pressure, molar mass,
    and temperature using the ideal gas equation:

    - C = (P × M) / (R × T)
        - C is the concentration in kg/m³,
        - P is the partial pressure in Pascals (Pa),
        - M is the molar mass in kg/mol,
        - R is the universal gas constant (J/(mol·K)),
        - T is the temperature in Kelvin.

    Args:
        partial_pressure: Nonnegative species partial pressure in Pa.
        molar_mass: Positive molar mass of the gas in kg/mol.
        temperature: Positive absolute temperature in K.

    Examples:
        ```py title="Floating-point Example Usage"
        import particula as par
        par.gas.get_concentration_from_pressure(101325, 0.02897, 298.15)
        # Output: ≈ 1.184121 kg/m³
        ```

    Returns:
        Mass concentration in kg/m³ with the broadcast shape of the inputs.
        Zero partial pressure gives zero concentration.

    Raises:
        ValueError: If any input is nonfinite, any partial pressure is
            negative, or any molar mass or temperature is zero or negative.
    """
    return (partial_pressure * molar_mass) / (float(GAS_CONSTANT) * temperature)
