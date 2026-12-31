"""Vapor Pressure Module.

This module calculates the vapor pressure of substances based on different
strategies. These strategies are interchangeable and can be used to calculate
the vapor pressure of a substance at a given temperature.

All units are in base SI units (kg, m, s).
"""

# pylint: disable=too-many-arguments, too-many-positional-arguments

from abc import ABC, abstractmethod
from contextvars import ContextVar
from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import unqualified
from particula.gas._citations import _finite, gas_query
from particula.gas.properties.concentration_function import (
    get_concentration_from_pressure,
)
from particula.gas.properties.dynamic_viscosity import _positive_real
from particula.gas.properties.pressure_function import (
    get_partial_pressure,
)
from particula.gas.properties.vapor_pressure_module import (
    _validate_buck_phase,
    get_antoine_vapor_pressure,
    get_buck_vapor_pressure,
    get_clausius_clapeyron_vapor_pressure,
)

_hybrid_dispatch: ContextVar[bool | None] = ContextVar(
    "hybrid_dispatch", default=None
)


def _native_polynomial(law):
    """Only inspect a native coefficient tuple after the calculation."""
    return (
        type(law) is ArblasterLiquidVaporPressureStrategy
        and type(law.coefficients) is tuple
        and all(_finite(value) for value in law.coefficients)
    )


def _native_hybrid(law):
    """Check both child implementations without invoking descriptors."""
    if type(law) is not LiquidClausiusHybridStrategy:
        return False
    liquid = vars(law).get("liquid_strategy")
    clausius = vars(law).get("clausius_strategy")
    return (
        type(liquid) is ArblasterLiquidVaporPressureStrategy
        and type(clausius) is ClausiusClapeyronStrategy
        and "pure_vapor_pressure" not in vars(liquid)
        and "pure_vapor_pressure" not in vars(clausius)
        and vars(type(liquid)).get("pure_vapor_pressure") is _LIQUID_METHOD
        and vars(type(clausius)).get("pure_vapor_pressure") is _CLAUSIUS_METHOD
        and get_clausius_clapeyron_vapor_pressure is _CLAUSIUS_HELPER
    )


def _pressure_uses(supplied, result):
    """Identify direct strategies that do not delegate to a single helper."""
    law = supplied["self"]
    if not _positive_real(supplied["temperature"]) or np.min(result) < 0:
        return
    if type(law) is ConstantVaporPressureStrategy:
        if _finite(law.vapor_pressure):
            yield "gas.vapor_pressure.constant"
    elif type(law) is TableVaporPressureStrategy:
        if (
            _positive_real(law.temperatures)
            and np.all(law.temperatures[1:] > law.temperatures[:-1])
            and _finite(law.vapor_pressures)
            and np.min(law.vapor_pressures) >= 0
        ):
            yield "gas.vapor_pressure.table"
    elif not _positive_real(result):
        # A zero can be prescribed, but an exponential fit underflowed.
        return
    elif _native_polynomial(law):
        yield "gas.vapor_pressure.liquid_polynomial"
    elif _native_hybrid(law):
        liquid = law.liquid_strategy
        clausius = law.clausius_strategy
        if (
            _native_polynomial(liquid)
            and _positive_real(clausius.latent_heat)
            and _positive_real(clausius.temperature_initial)
            and _positive_real(clausius.pressure_initial)
            and _positive_real(law.boiling_point)
            and _positive_real(law.transition_width)
        ):
            yield "gas.vapor_pressure.hybrid"


class VaporPressureStrategy(ABC):
    """Base class for vapor pressure calculations.

    This abstract class defines standard methods for partial pressure,
    concentration, saturation ratio, saturation concentration, and pure vapor
    pressure. Subclasses must implement the pure_vapor_pressure method
    with specific formulae or empirical correlations for vapor pressure.

    Methods:
    - partial_pressure: Compute partial pressure from concentration.
    - concentration: Compute concentration from partial pressure.
    - saturation_ratio: Compute ratio of partial pressure to saturation
      pressure.
    - saturation_concentration: Compute concentration at saturation pressure.
    - pure_vapor_pressure: Abstract method to compute pure (saturation) vapor
      pressure.

    Examples:
        ```py title="General Usage"
        # Cannot instantiate directly:
        #    strategy = VaporPressureStrategy()  # Error (abstract)
        # Use a derived strategy class instead.
        ```

    References:
        - "Vapor Pressure,"
        [Wikipedia](https://en.wikipedia.org/wiki/Vapor_pressure).
    """

    def partial_pressure(
        self,
        concentration: Union[float, NDArray[np.float64]],
        molar_mass: Union[float, NDArray[np.float64]],
        temperature: Union[float, NDArray[np.float64]],
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate partial pressure from concentration, molar mass, T.

        Args:
            concentration: Concentration of the gas in kg/m^3.
            molar_mass: Molar mass of the gas in kg/mol.
            temperature: Temperature in Kelvin.

        Returns:
            Partial pressure of the gas in Pascals.

        Examples:
            ``` py title="Partial Pressure Calculation"
            partial_pressure = strategy.partial_pressure(
                concentration=5.0,
                molar_mass=18.01528,
                temperature=298.15
            )
            ```
        """
        return get_partial_pressure(concentration, molar_mass, temperature)

    def concentration(
        self,
        partial_pressure: Union[float, NDArray[np.float64]],
        molar_mass: Union[float, NDArray[np.float64]],
        temperature: Union[float, NDArray[np.float64]],
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate the concentration of the gas at a given pressure and
        temperature.

        Args:
            partial_pressure: Pressure in Pascals.
            molar_mass: Molar mass of the gas in kg/mol.
            temperature: Temperature in Kelvin.

        Returns:
            The concentration of the gas in kg/m^3.

        Examples:
            ``` py title="Concentration Calculation"
            concentration = strategy.concentration(
                partial_pressure=101325,
                molar_mass=18.01528,
                temperature=298.15
            )
            ```
        """
        return get_concentration_from_pressure(
            partial_pressure, molar_mass, temperature
        )

    @unqualified
    def saturation_ratio(
        self,
        concentration: Union[float, NDArray[np.float64]],
        molar_mass: Union[float, NDArray[np.float64]],
        temperature: Union[float, NDArray[np.float64]],
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate the saturation ratio of the gas from its concentration and
        molar mass at a given temperature.

        Args:
            concentration: Concentration of the gas in kg/m^3.
            molar_mass: Molar mass of the gas in kg/mol.
            temperature: Temperature in Kelvin.

        Returns:
            The saturation ratio of the gas.

        Examples:
            ``` py title="Saturation Ratio Calculation"
            saturation_ratio = strategy.saturation_ratio(
                concentration=5.0,
                molar_mass=18.01528,
                temperature=298.15
            )
            ```
        """
        return self.partial_pressure(
            concentration, molar_mass, temperature
        ) / self.pure_vapor_pressure(temperature)

    @unqualified
    def saturation_concentration(
        self,
        molar_mass: Union[float, NDArray[np.float64]],
        temperature: Union[float, NDArray[np.float64]],
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate the saturation concentration of the gas at a given
        temperature.

        Args:
            molar_mass: Molar mass of the gas in kg/mol.
            temperature: Temperature in Kelvin.

        Returns:
            The saturation concentration of the gas in kg/m^3.

        Examples:
            ``` py title="Saturation Concentration Calculation"
            saturation_concentration = strategy.saturation_concentration(
                molar_mass=18.01528,
                temperature=298.15
            )
            ```
        """
        return self.concentration(
            self.pure_vapor_pressure(temperature), molar_mass, temperature
        )

    @abstractmethod
    def pure_vapor_pressure(
        self, temperature: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate the pure (saturation) vapor pressure at a given
        temperature. Units are in Pascals Pa=kg/(m·s²).

        Args:
            temperature: Temperature in Kelvin.
        """


class ConstantVaporPressureStrategy(VaporPressureStrategy):
    """Vapor pressure strategy with a constant value.

    This class returns a single, unchanging vapor pressure value regardless of
    the temperature. It is useful for scenarios that require a simplified
    model.

    Attributes:
        vapor_pressure: The constant vapor pressure in Pascals.

    Methods:
    - partial_pressure: Compute partial pressure from concentration.
    - concentration: Compute concentration from partial pressure.
    - saturation_ratio: Compute ratio of partial pressure to saturation
      pressure.
    - saturation_concentration: Compute concentration at saturation pressure.
    - pure_vapor_pressure: Returns the constant vapor pressure.

    Examples:
        ```py title="Constant Vapor Pressure Example"
        import particula as par
        strategy = par.gas.ConstantVaporPressureStrategy(101325.0)
        vp = strategy.pure_vapor_pressure(temperature=300)
        # vp is 101325.0
        ```

    References:
        - None
    """

    def __init__(self, vapor_pressure: Union[float, NDArray[np.float64]]):
        """Initialize the Constant Vapor Pressure strategy.

        Args:
            vapor_pressure: The constant vapor pressure value in Pascals.
        """
        self.vapor_pressure = vapor_pressure

    @gas_query(select=_pressure_uses)
    def pure_vapor_pressure(
        self, temperature: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Return the constant vapor pressure value.

        Args:
            temperature: Temperature in Kelvin. Only its shape is used.

        Returns:
            Vapor pressure in Pascals on the broadcast shape of the configured
            pressure and input temperature.

        Examples:
            ``` py title="Constant Vapor Pressure Calculation"
            vapor_pressure = strategy.pure_vapor_pressure(
                temperature=300
            )
            ```
        """
        shape = np.broadcast_shapes(
            np.shape(temperature), np.shape(self.vapor_pressure)
        )
        return np.full(shape, self.vapor_pressure, dtype=np.float64)


class AntoineVaporPressureStrategy(VaporPressureStrategy):
    """Vapor pressure strategy using the Antoine equation.

    The fit gives log10(P / mmHg) = a - b / (T - c) for T in K.
    The strategy returns pressure in Pa.

    Attributes:
        a: Dimensionless intercept for pressure in mmHg.
        b: Antoine temperature coefficient [K].
        c: Temperature offset subtracted from T [K].

    Methods:
    - partial_pressure: Compute partial pressure from concentration.
    - concentration: Compute concentration from partial pressure.
    - saturation_ratio: Compute ratio of partial pressure to saturation
      pressure.
    - saturation_concentration: Compute concentration at saturation pressure.
    - pure_vapor_pressure: Computes vapor pressure from the Antoine equation.

    Examples:
        ```py title="Water at 100 °C (fit range 1–100 °C)"
        import particula as par
        strategy = par.gas.AntoineVaporPressureStrategy(
            a=8.07131, b=1730.63, c=39.724
        )
        pressure_pa = strategy.pure_vapor_pressure(temperature=373.15)
        print(round(pressure_pa), "Pa")  # 101337 Pa
        ```

    References:
        - "Antoine Equation,"
          [Wikipedia](https://en.wikipedia.org/wiki/Antoine_equation).
        - Kelvin-based adaptation:
          https://onlinelibrary.wiley.com/doi/pdf/10.1002/9781118135341.app1
    """

    MMHG_TO_PA = 133.322  # Conversion factor from mmHg to Pascal

    def __init__(
        self,
        a: Union[float, NDArray[np.float64]] = 0.0,
        b: Union[float, NDArray[np.float64]] = 0.0,
        c: Union[float, NDArray[np.float64]] = 0.0,
    ):
        """Initialize the Antoine Vapor Pressure strategy.

        Args:
            a: Coefficient 'a' in the Antoine equation.
            b: Coefficient 'b' in the Antoine equation (K).
            c: Coefficient 'c' in the Antoine equation (K).
        """
        self.a = a
        self.b = b
        self.c = c

    def pure_vapor_pressure(
        self, temperature: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate vapor pressure using the Antoine equation.

        Args:
            temperature: Temperature in Kelvin.

        Returns:
            Vapor pressure in Pascals.

        Examples:
            ``` py title="Antoine Vapor Pressure Calculation"
            vapor_pressure = strategy.pure_vapor_pressure(
                temperature=300
            )
            ```

        References:
            - Equation: log10(P) = a - b / (T - c)
            - https://en.wikipedia.org/wiki/Antoine_equation (but in Kelvin)
            - Kelvin form:
                https://onlinelibrary.wiley.com/doi/pdf/10.1002/9781118135341.app1
        """
        return get_antoine_vapor_pressure(
            a=self.a, b=self.b, c=self.c, temperature=temperature
        )


class ClausiusClapeyronStrategy(VaporPressureStrategy):
    """Vapor pressure strategy using the Clausius-Clapeyron equation.

    This class calculates vapor pressure by applying the Clausius-Clapeyron
    relation, which relates how the vapor pressure of a substance changes
    with temperature, given latent heat data and a reference point.

    Attributes:
        latent_heat: Latent heat of vaporization (J/mol).
        temperature_initial: Reference temperature (K).
        pressure_initial: Reference pressure (Pa).

    Methods:
    - partial_pressure: Compute partial pressure from concentration.
    - concentration: Compute concentration from partial pressure.
    - saturation_ratio: Compute ratio of partial pressure to saturation
      pressure.
    - saturation_concentration: Compute concentration at saturation pressure.
    - pure_vapor_pressure: Computes vapor pressure via Clausius-Clapeyron
      relation.

    Examples:
        ```py title="Clausius-Clapeyron Example"
        strategy = ClausiusClapeyronStrategy(
            latent_heat=4.07e4,
            temperature_initial=298.15,
            pressure_initial=3167.0
        )
        vp = strategy.pure_vapor_pressure(temperature=310)
        ```

    References:
        - "Clausius–Clapeyron relation,"
          [Wikipedia](https://en.wikipedia.org/wiki/Clausius%E2%80%93Clapeyron_relation).
    """

    def __init__(
        self,
        latent_heat: Union[float, NDArray[np.float64]],
        temperature_initial: Union[float, NDArray[np.float64]],
        pressure_initial: Union[float, NDArray[np.float64]],
    ):
        """Initializes the Clausius-Clapeyron strategy with the specific latent
        heat of vaporization and the specific gas constant of the substance.

        Args:
            latent_heat: Latent heat of vaporization in J/mol.
            temperature_initial: Initial temperature in Kelvin.
            pressure_initial: Initial vapor pressure in Pascals.
        """
        self.latent_heat = latent_heat
        self.temperature_initial = temperature_initial
        self.pressure_initial = pressure_initial

    def pure_vapor_pressure(
        self, temperature: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate vapor pressure using Clausius-Clapeyron equation.

        Args:
            temperature: Final temperature in Kelvin.

        Returns:
            Pure vapor pressure in Pascals.

        Examples:
            ``` py title="Clausius-Clapeyron Vapor Pressure Calculation"
            vapor_pressure = strategy.pure_vapor_pressure(
                temperature=300
            )
            ```

        References:
            - https://en.wikipedia.org/wiki/Clausius%E2%80%93Clapeyron_relation
        """
        return get_clausius_clapeyron_vapor_pressure(
            latent_heat=self.latent_heat,
            temperature_initial=self.temperature_initial,
            pressure_initial=self.pressure_initial,
            temperature=temperature,
        )


class WaterBuckStrategy(VaporPressureStrategy):
    """Use Buck saturation pressure over the chosen water surface.

    Args:
        phase: "auto" uses ice below 273.15 K and liquid at and above it.
            "liquid" includes supercooled droplets. "ice" extrapolates the
            ice fit above 273.15 K. The choice does not model freezing.

    Examples:
        ```py
        strategy = WaterBuckStrategy(phase="liquid")
        pressure_pa = strategy.pure_vapor_pressure(258.15)  # 191.41 Pa
        ```
    """

    def __init__(self, phase: str = "auto") -> None:
        """Select the saturation reference for all evaluations."""
        self.phase = phase

    @property
    def phase(self) -> str:
        """Return the configured Buck reference surface or "auto"."""
        return self._phase

    @phase.setter
    def phase(self, phase: str) -> None:
        """Reject unsupported phases before CPU evaluation or GPU planning."""
        self._phase = _validate_buck_phase(phase)

    def pure_vapor_pressure(
        self, temperature: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Evaluate the configured Buck fit.

        Args:
            temperature: Positive scalar or array of temperatures in K.

        Returns:
            Saturation vapor pressure in Pa with the temperature shape.
        """
        return get_buck_vapor_pressure(temperature, phase=self.phase)


class TableVaporPressureStrategy(VaporPressureStrategy):
    """Vapor pressure strategy using interpolation of a lookup table.

    This strategy accepts a set of temperatures and corresponding vapor
    pressures and linearly interpolates between the points to determine
    the vapor pressure at arbitrary temperatures.

    Attributes:
        vapor_pressures: NDArray[np.float64]
            Vapor pressure values in Pascals.
        temperatures: NDArray[np.float64]
            Temperatures in Kelvin corresponding to the vapor pressures.

    Methods:
    - partial_pressure: Compute partial pressure from concentration.
    - concentration: Compute concentration from partial pressure.
    - saturation_ratio: Compute ratio of partial pressure to saturation
      pressure.
    - saturation_concentration: Compute concentration at saturation pressure.
    - pure_vapor_pressure: Interpolate the vapor pressure for the
      given temperature.

    Examples:
        ```py title="Table Vapor Pressure Example"
        import numpy as np
        from particula.gas import TableVaporPressureStrategy

        table_vp = [100.0, 200.0, 300.0, 400.0]  # Pa
        table_t = [270.0, 280.0, 290.0, 300.0]   # K
        strategy = TableVaporPressureStrategy(
            vapor_pressures=table_vp,
            temperatures=table_t
        )
        vp = strategy.pure_vapor_pressure(295.0)
        ```
    """

    def __init__(
        self,
        vapor_pressures: NDArray[np.float64],
        temperatures: NDArray[np.float64],
    ) -> None:
        """Initialize the Table Vapor Pressure strategy.

        Args:
            vapor_pressures: Array of vapor pressure values in Pascals.
            temperatures: Array of corresponding temperatures in Kelvin.

        Raises:
            ValueError: If temperature and pressure tables differ in length.
        """
        table_pressures = np.asarray(vapor_pressures, dtype=float)
        table_temps = np.asarray(temperatures, dtype=float)
        if table_pressures.size != table_temps.size:
            raise ValueError(
                "Temperature and pressure tables must be the same length"
            )
        idx = np.argsort(table_temps)
        self.vapor_pressures = table_pressures[idx]
        self.temperatures = table_temps[idx]

    @gas_query(select=_pressure_uses)
    def pure_vapor_pressure(
        self, temperature: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Interpolate the vapor pressure for the given temperature."""
        return np.interp(
            np.asarray(temperature, dtype=float),
            self.temperatures,
            self.vapor_pressures,
            left=self.vapor_pressures[0],
            right=self.vapor_pressures[-1],
        )


class ArblasterLiquidVaporPressureStrategy(VaporPressureStrategy):
    r"""Vapor pressure strategy using a 5-term logarithmic polynomial.

    This strategy applies the five-term form of Arblaster (2007) for
    liquid metals. The relationship is expressed as:

    - ln(P[bar]) = A + B ln(T) + C ∕ T + D T + E T²
        - P is the vapor pressure in bar,
        - T is the temperature in kelvin,
        - A, B, C, D and E are empirical coefficients.

    Methods:
    - pure_vapor_pressure: Compute the vapor pressure using the coefficients.

    References:
        - J. W. Arblaster (2007), Eq. (i), p. 130, for the equation form.
          https://doi.org/10.1595/147106707X213830

    Examples:
        ```py title="Instantiate the Arblaster strategy"
        coeffs = (7.5, 1.0, -2000.0, 0.002, -1e-6)
        strategy = ArblasterLiquidVaporPressureStrategy(coeffs)
        vp = strategy.pure_vapor_pressure(3000.0)
        ```
    """

    def __init__(self, coefficients: tuple[float, float, float, float, float]):
        """Initialize with the 5-term polynomial coefficients.

        Args:
            coefficients: Tuple ``(A, B, C, D, E)`` for the correlation.
        """
        self.coefficients = coefficients

    @gas_query(select=_pressure_uses)
    def pure_vapor_pressure(
        self, temperature: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate vapor pressure from the 5-term polynomial.

        Args:
            temperature: Temperature in Kelvin.

        Returns:
            Vapor pressure in Pascals.

        Examples:
            ``` py title="Vapor pressure from polynomial"
            vp = strategy.pure_vapor_pressure(3000.0)
            ```
        """
        a, b, c, d, e = self.coefficients
        ln_p_bar = (
            a
            + b * np.log(temperature)
            + c / temperature
            + d * temperature
            + e * temperature**2
        )
        return np.exp(ln_p_bar) * 1e5


class LiquidClausiusHybridStrategy(VaporPressureStrategy):
    """Hybrid strategy blending liquid and Clausius–Clapeyron methods.

    This strategy uses the 5-term liquid polynomial at low temperature and
    gradually transitions to the Clausius–Clapeyron relation above the
    boiling point. A logistic weight provides a smooth changeover.

    Methods:
    - pure_vapor_pressure: Compute the blended vapor pressure.
    """

    def __init__(
        self,
        coefficients: tuple[float, float, float, float, float],
        latent_heat: float,
        temperature_initial: float,
        pressure_initial: float,
        boiling_point: float,
        transition_width: float = 10.0,
    ) -> None:
        """Initialize the hybrid vapor pressure strategy.

        Args:
            coefficients: Polynomial coefficients ``(A, B, C, D, E)``.
            latent_heat: Latent heat of vaporization in J/mol.
            temperature_initial: Reference temperature in Kelvin.
            pressure_initial: Reference pressure in Pascals.
            boiling_point: Temperature where weighting is 0.5.
            transition_width: Width of the logistic transition in Kelvin.
        """
        self.liquid_strategy = ArblasterLiquidVaporPressureStrategy(
            coefficients
        )
        self.clausius_strategy = ClausiusClapeyronStrategy(
            latent_heat, temperature_initial, pressure_initial
        )
        self.boiling_point = boiling_point
        self.transition_width = transition_width

    @gas_query(select=_pressure_uses, dispatch=_hybrid_dispatch)
    def pure_vapor_pressure(
        self, temperature: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Smoothly combine liquid and Clausius–Clapeyron approaches.

        Args:
            temperature: Temperature in Kelvin.

        Returns:
            Vapor pressure in Pascals.

        Examples:
            ``` py title="Hybrid vapor pressure"
            vp = strategy.pure_vapor_pressure(boiling_point + 50.0)
            ```
        """
        temp = np.array(temperature, dtype=float)
        observing = _hybrid_dispatch.get() is not None
        native = observing and _native_hybrid(self)
        p_liq = self.liquid_strategy.pure_vapor_pressure(temp)
        # A floating-point callback in the liquid fit can change the next law.
        native = native and _native_hybrid(self)
        p_claus = self.clausius_strategy.pure_vapor_pressure(temp)
        # Evaluate both logistic weights from the decaying exponential. A
        # narrow transition can saturate the ratio without either law failing.
        with np.errstate(over="ignore", under="ignore"):
            offset = (temp - self.boiling_point) / self.transition_width
            tail = np.exp(-np.abs(offset))
        # A vanishing weighted term can underflow even with a finite total.
        with np.errstate(under="ignore"):
            liquid_weight = np.where(offset < 0, 1.0, tail) / (1.0 + tail)
            clausius_weight = np.where(offset < 0, tail, 1.0) / (1.0 + tail)
            result = liquid_weight * p_liq + clausius_weight * p_claus
        if observing:
            _hybrid_dispatch.set(native)
        return result


_LIQUID_METHOD = ArblasterLiquidVaporPressureStrategy.pure_vapor_pressure
_CLAUSIUS_METHOD = ClausiusClapeyronStrategy.pure_vapor_pressure
_CLAUSIUS_HELPER = get_clausius_clapeyron_vapor_pressure
