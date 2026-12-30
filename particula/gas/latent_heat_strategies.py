"""Latent heat strategies for gas species.

Latent heat values are expressed in J/kg for per-species mass-based
calculations. Strategies return scalars for scalar temperature inputs and
arrays matching the input shape for array temperature inputs.
"""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from particula.gas._citations import _finite, gas_query
from particula.gas.properties.dynamic_viscosity import _positive_real
from particula.util.validate_inputs import validate_inputs


def _heat_uses(supplied, result):
    """Separate evaluated temperature laws from supplied values and limits."""
    law = supplied["self"]
    temperature = supplied["temperature"]
    if not _positive_real(temperature):
        return
    if type(law) is ConstantLatentHeat:
        if _positive_real(law.latent_heat_ref):
            yield "gas.latent_heat.constant"
    elif type(law) is LinearLatentHeat:
        if not all(
            _finite(x)
            for x in (law.latent_heat_ref, law.slope, law.temperature_ref)
        ):
            return
        yield from _active_heat(
            "gas.latent_heat.linear", np.asarray(result) > 0
        )
    elif type(law) is PowerLawLatentHeat:
        if not all(
            _finite(x)
            for x in (law.latent_heat_ref, law.beta, law.critical_temperature)
        ):
            return
        below = (
            np.asarray(temperature, dtype=np.float64) < law.critical_temperature
        )
        yield from _active_heat("gas.latent_heat.power", below)


def _active_heat(scope, active):
    """Preserve both reasons when a vector includes a zero limit."""
    if np.any(active):
        yield scope
    if not np.all(active):
        yield "gas.latent_heat.zero_limit"


class LatentHeatStrategy(ABC):
    """Abstract base class for latent heat calculations.

    Subclasses implement :meth:`latent_heat` to return the latent heat of
    vaporization in J/kg for scalar or array temperature inputs.
    """

    @abstractmethod
    def latent_heat(
        self, temperature: float | NDArray[np.float64]
    ) -> float | NDArray[np.float64]:
        """Return latent heat of vaporization for the given temperature.

        Args:
            temperature: Temperature in Kelvin.

        Returns:
            Latent heat of vaporization in J/kg with shape matching the input.
        """


class ConstantLatentHeat(LatentHeatStrategy):
    """Latent heat strategy that returns a constant value.

    Attributes:
        latent_heat_ref: Reference latent heat in J/kg returned by the
            strategy.

    Examples:
        ```py title="ConstantLatentHeat usage example"
        import numpy as np
        from particula.gas.latent_heat_strategies import ConstantLatentHeat

        strategy = ConstantLatentHeat(latent_heat_ref=2.26e6)
        print(strategy.latent_heat(298.15))
        print(strategy.latent_heat(np.array([280.0, 300.0])))
        ```
    """

    @validate_inputs({"latent_heat_ref": "positive"})
    def __init__(self, latent_heat_ref: float) -> None:
        """Initialize the constant latent heat strategy.

        Args:
            latent_heat_ref: Reference latent heat in J/kg.
        """
        self.latent_heat_ref: float = latent_heat_ref

    @gas_query(select=_heat_uses)
    def latent_heat(
        self, temperature: float | NDArray[np.float64]
    ) -> float | NDArray[np.float64]:
        """Return a constant latent heat value.

        Args:
            temperature: Temperature in Kelvin. Accepted for interface
                consistency.

        Returns:
            Latent heat in J/kg. Returns a scalar for scalar input or an array
            matching the input shape.
        """
        temperature_array = np.asarray(temperature, dtype=np.float64)
        if temperature_array.shape == ():
            return float(self.latent_heat_ref)
        return np.full_like(
            temperature_array,
            self.latent_heat_ref,
            dtype=np.float64,
        )


class LinearLatentHeat(LatentHeatStrategy):
    """Latent heat strategy using a linear temperature dependence.

    Computes a linear relation for each temperature:
    :math:`L(T) = L_{ref} - slope * (T - T_{ref})`.

    Attributes:
        latent_heat_ref: Reference latent heat in J/kg at the reference
            temperature.
        slope: Linear temperature slope in J/(kg·K).
        temperature_ref: Reference temperature in Kelvin.
    """

    @validate_inputs(
        {
            "latent_heat_ref": "positive",
            "slope": "finite",
            "temperature_ref": "positive",
        }
    )
    def __init__(
        self,
        latent_heat_ref: float,
        slope: float,
        temperature_ref: float,
    ) -> None:
        """Initialize the linear latent heat strategy.

        Args:
            latent_heat_ref: Reference latent heat in J/kg.
            slope: Linear slope in J/(kg·K).
            temperature_ref: Reference temperature in Kelvin.
        """
        self.latent_heat_ref: float = latent_heat_ref
        self.slope: float = slope
        self.temperature_ref: float = temperature_ref

    @gas_query(select=_heat_uses)
    def latent_heat(
        self, temperature: float | NDArray[np.float64]
    ) -> float | NDArray[np.float64]:
        """Return the latent heat for the given temperature.

        Uses the linear relation
        :math:`L(T) = L_{ref} - slope * (T - T_{ref})`.

        Args:
            temperature: Temperature in Kelvin.

        Returns:
            Latent heat in J/kg. Returns a scalar for scalar input or an array
            matching the input shape.
        """
        temperature_array = np.asarray(temperature, dtype=np.float64)
        latent_heat_value = self.latent_heat_ref - self.slope * (
            temperature_array - self.temperature_ref
        )
        latent_heat_value = np.maximum(latent_heat_value, 0.0)
        if temperature_array.shape == ():
            return float(latent_heat_value)
        return latent_heat_value


class PowerLawLatentHeat(LatentHeatStrategy):
    """Latent heat strategy using a power-law temperature dependence.

    Computes a power-law relation:
    :math:`L(T) = L_{ref} * (1 - T / T_c)^{beta}`.
    The ratio is clipped to [0, 1] to enforce non-negative latent heat values.

    Attributes:
        latent_heat_ref: Reference latent heat in J/kg.
        critical_temperature: Critical temperature in Kelvin.
        beta: Power-law exponent (dimensionless).
    """

    @validate_inputs(
        {
            "latent_heat_ref": "positive",
            "critical_temperature": "positive",
            "beta": "nonnegative",
        }
    )
    def __init__(
        self,
        latent_heat_ref: float,
        critical_temperature: float,
        beta: float,
    ) -> None:
        """Initialize the power-law latent heat strategy.

        Args:
            latent_heat_ref: Reference latent heat in J/kg.
            critical_temperature: Critical temperature in Kelvin.
            beta: Power-law exponent (dimensionless).
        """
        self.latent_heat_ref: float = latent_heat_ref
        self.critical_temperature: float = critical_temperature
        self.beta: float = beta

    @gas_query(select=_heat_uses)
    def latent_heat(
        self, temperature: float | NDArray[np.float64]
    ) -> float | NDArray[np.float64]:
        """Return the latent heat for the given temperature.

        Temperatures are normalized by the critical temperature and clipped
        to the range [0, 1], ensuring latent heat values stay non-negative.

        Args:
            temperature: Temperature in Kelvin.

        Returns:
            Latent heat in J/kg. Returns a scalar for scalar input or an array
            matching the input shape.
        """
        temperature_array = np.asarray(temperature, dtype=np.float64)
        if temperature_array.shape == ():
            temperature_value = float(temperature_array)
            if temperature_value >= self.critical_temperature:
                return 0.0
            ratio = temperature_value / self.critical_temperature
            ratio = float(np.clip(ratio, 0.0, 1.0))
            return float(self.latent_heat_ref * (1.0 - ratio) ** self.beta)
        latent_heat_value = np.zeros_like(temperature_array, dtype=np.float64)
        below_critical = temperature_array < self.critical_temperature
        if np.any(below_critical):
            ratio_array = (
                temperature_array[below_critical] / self.critical_temperature
            )
            ratio_array = np.clip(ratio_array, 0.0, 1.0)
            latent_heat_value[below_critical] = (
                self.latent_heat_ref * (1.0 - ratio_array) ** self.beta
            )
        return latent_heat_value
