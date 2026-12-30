"""Common interface for activity calculations.

Class strategies for activities and vapor pressure over mixture of liquids
surface Using Raoult's Law, and strategies ideal, non-ideal, kappa hygroscopic
parameterizations.
"""

# pyright: reportArgumentType=false

from abc import ABC, abstractmethod
from typing import List, Optional, Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import unqualified
from particula.activity._capture import activity_query
from particula.activity.activity_coefficients import (
    get_bat_activity_coefficients,
)
from particula.activity.ratio import get_molar_mass_ratio
from particula.particles.properties.activity_module import (
    get_ideal_activity_mass,
    get_ideal_activity_molar,
    get_ideal_activity_volume,
    get_kappa_activity,
    get_surface_partial_pressure,
)


class ActivityStrategy(ABC):
    """Abstract base class for vapor pressure and activity calculations.

    This interface is used by subclasses for computing particle activity
    and partial pressures. General methods include activity() and
    partial_pressure().

    Methods:
    - get_name : Return the type of the activity strategy.
    - activity : Calculate the activity of a species. (abstract method)
    - partial_pressure : Calculate the partial pressure of a species
        using its pure vapor pressure and computed activity.

    Examples:
        ```py title="Example Subclass"
        class CustomActivity(ActivityStrategy):
            def activity(self, mass_concentration):
                return 1.0

        my_activity = CustomActivity()
        pvap = my_activity.partial_pressure(101325.0, 1.0)
        # pvap -> 101325.0
        ```

    References:
    - "Vapor Pressure,"
        [Wikipedia](https://en.wikipedia.org/wiki/Vapor_pressure).
    """

    provider_interface_version = 1

    def neutral_activities(
        self, masses, temperature, targets, active
    ) -> NDArray[np.float64]:
        """Return dimensionless activity in requested material order.

        Version 1 receives full particle-by-material masses (kg), the current
        temperature in K and a boolean particle occupancy mask. Existing
        strategies retain their full-composition unit-pressure evaluation.
        """
        fractions = self.partial_pressure(
            pure_vapor_pressure=np.ones(masses.shape[-1]),
            mass_concentration=masses,
        )
        full = np.broadcast_to(fractions, masses.shape)
        if not np.all(np.isfinite(full)) or np.any(full < 0):
            raise ValueError("particle activity must be finite and nonnegative")
        return full[:, targets]

    def activities_at_temperature(
        self, masses, temperature, species, *, material_names=None
    ):
        """Return named neutral activities on the last material axis.

        Pass native material names for strategies without an intrinsic mixture.
        Temperature is in K and all masses use a common unit.
        """
        values = np.asarray(masses, dtype=float)
        if values.ndim == 0:
            raise ValueError("expected a material axis")
        if material_names is None:
            resolver = getattr(self, "material_lanes", None)
            if resolver is None:
                raise ValueError(
                    "material_names are required for this activity strategy"
                )
            targets = resolver(species)
        else:
            names = tuple(material_names)
            if len(names) != values.shape[-1] or len(set(names)) != len(names):
                raise ValueError(
                    "material_names must uniquely label the material axis"
                )
            validate = getattr(self, "validate_material_names", None)
            if validate is not None:
                validate(names)
            targets = tuple(names.index(name) for name in species)
            resolver = getattr(self, "material_lanes", None)
            if resolver is not None and targets != resolver(species):
                raise ValueError(
                    "material_names disagree with the configured mixture"
                )
        shape = values.shape[:-1]
        rows = values.reshape(-1, values.shape[-1])
        tk = np.broadcast_to(
            np.asarray(temperature, dtype=float), shape
        ).reshape(-1)
        if np.any(~np.isfinite(tk) | (tk <= 0)):
            raise ValueError("temperature must be finite and positive in K")
        result = self.neutral_activities(
            rows, tk, list(targets), np.ones(len(rows), dtype=bool)
        )
        return result.reshape(shape + (len(targets),))

    def partial_pressures_at_temperature(
        self,
        masses,
        temperature,
        species,
        pure_vapor_pressures,
        *,
        material_names=None,
    ):
        """Return flat-surface partial pressures in Pa, in target order."""
        activities = self.activities_at_temperature(
            masses, temperature, species, material_names=material_names
        )
        pressure = np.broadcast_to(pure_vapor_pressures, activities.shape)
        if not np.isfinite(pressure).all() or np.any(pressure < 0):
            raise ValueError("invalid pure vapor pressure")
        return activities * pressure

    @abstractmethod
    def activity(
        self, mass_concentration: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate the activity of a species based on its mass concentration.

        Args:
            mass_concentration: Concentration of the species in kg/m^3.

        Returns:
            Activity of the species, unitless.
        """

    def get_name(self) -> str:
        """Return the type of the activity strategy."""
        return self.__class__.__name__

    @unqualified
    def partial_pressure(
        self,
        pure_vapor_pressure: Union[float, NDArray[np.float64]],
        mass_concentration: Union[float, NDArray[np.float64]],
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate the vapor pressure of species in the particle phase.

        Args:
            pure_vapor_pressure: Pure vapor pressure of the species in Pa.
            mass_concentration: Concentration of the species in kg/m^3.

        Returns:
            Vapor pressure of the particle in Pa.
        """
        return get_surface_partial_pressure(
            pure_vapor_pressure=pure_vapor_pressure,
            activity=self.activity(mass_concentration),
        )


class ActivityIdealMolar(ActivityStrategy):
    """Calculate ideal activity based on mole fractions (Raoult's Law).

    Attributes:
        molar_mass: Molar mass of the species in kg/mol.

    Methods:
        - activity : Computes ideal activity from mass concentration
            and molar mass.

    Examples:
        ```py title="Example Usage"
        import particula as par
        strategy = par.particles.ActivityIdealMolar(molar_mass=0.018)
        # mass_concentration in kg/m^3
        a = strategy.activity(np.array([1.2, 2.5, 3.0]))
        # a -> ...
        ```

    References:
        - "Raoult's Law,"
        [Wikipedia](https://en.wikipedia.org/wiki/Raoult%27s_law).
    """

    def __init__(self, molar_mass: Union[float, NDArray[np.float64]] = 0.0):
        """Initialize the ActivityIdealMolar strategy.

        Args:
            molar_mass: Molar mass in kg/mol.
        """
        self.molar_mass = molar_mass

    def activity(
        self, mass_concentration: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate the activity of a species based on mass concentration.

        Args:
            mass_concentration: Concentration of the species in kg/m^3.

        Returns:
            Activity of the species, unitless.
        """
        return get_ideal_activity_molar(
            mass_concentration=mass_concentration, molar_mass=self.molar_mass
        )


class ActivityIdealMass(ActivityStrategy):
    """Calculate ideal activity based on mass fractions (Raoult's Law).

    Methods:
    - activity : Computes activity from mass concentration,
        treating mass fractions as ideal.

    Examples:
        ```py title="Example Usage"
        import particula as par
        strategy = par.particles.ActivityIdealMass()
        a = strategy.activity([0.5, 1.0, 1.5])
        # a -> ...
        ```

    References:
    - "Raoult's Law,"
        [Wikipedia](https://en.wikipedia.org/wiki/Raoult%27s_law).
    """

    def activity(
        self, mass_concentration: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate the activity of a species based on mass concentration.

        Args:
            mass_concentration: Concentration of the species in kg/m^3.

        Returns:
            Activity of the species, unitless.
        """
        return get_ideal_activity_mass(mass_concentration=mass_concentration)


class ActivityIdealVolume(ActivityStrategy):
    """Calculate ideal activity based on volume fractions (Raoult's Law).

    Attributes:
        density: The density of the species in kg/m^3, used to
            derive volume fractions from mass concentrations.

    Methods:
    - activity : Computes activity from mass concentration and density.

    Examples:
        ```py title="Example Usage"
        strategy = ActivityIdealVolume(density=1000.0)
        a = strategy.activity(2.5)
        # a -> ...
        ```

    References:
    - "Raoult's Law,"
        [Wikipedia](https://en.wikipedia.org/wiki/Raoult%27s_law).
    """

    def __init__(self, density: Union[float, NDArray[np.float64]] = 0.0):
        """Initialize the ActivityIdealVolume strategy.

        Args:
            density: Density of the species in kg/m^3.
        """
        self.density = density

    def activity(
        self, mass_concentration: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate the activity of a species based on mass concentration.

        Args:
            mass_concentration: Concentration of the species in kg/m^3.

        Returns:
            Activity of the species, unitless.
        """
        return get_ideal_activity_volume(
            mass_concentration=mass_concentration, density=self.density
        )


# Non-ideal activity strategies
class ActivityNonIdealBinary(ActivityStrategy):
    """Non-ideal activity for binary organic-water mixtures using BAT model.

    Uses the Binary Activity Thermodynamics model (Gorkowski et al., 2019)
    to compute organic activity coefficients for organic-water mixtures
    given mass concentrations. Assumes the last dimension of input is
    ordered as [water, organic].

    Args:
        molar_mass: Organic species molar mass in kg/mol.
        oxygen2carbon: Oxygen to carbon atomic ratio (dimensionless).
        density: Organic species density in kg/m^3.
        functional_group: Optional functional group identifier for OH-
            equivalent conversion in the BAT helper.

    Examples:
        >>> import numpy as np
        >>> from particula.particles.activity_strategies import (
        ...     ActivityNonIdealBinary,
        ... )
        >>> strategy = ActivityNonIdealBinary(
        ...     molar_mass=0.2,
        ...     oxygen2carbon=0.5,
        ...     density=1400.0,
        ...     functional_group="carboxylic_acid",
        ... )
        >>> mass_concentration = np.array([0.5, 0.5])
        >>> activity = strategy.activity(mass_concentration)
        >>> float(activity)  # doctest: +ELLIPSIS
        0.0...

    References:
        Gorkowski, K., Preston, T. C., & Zuend, A. (2019).
        Relative-humidity-dependent organic aerosol thermodynamics via an
        efficient reduced-complexity model. Atmospheric Chemistry and
        Physics, 19(19), 13383-13410. https://doi.org/10.5194/acp-19-13383-2019
    """

    def __init__(
        self,
        molar_mass: float,
        oxygen2carbon: float,
        density: float,
        functional_group: Optional[Union[str, List[str]]] = None,
    ) -> None:
        """Initialize the binary non-ideal activity strategy."""
        self.molar_mass_kg = float(molar_mass)
        self.molar_mass_g = self.molar_mass_kg * 1000.0
        self.oxygen2carbon = oxygen2carbon
        self.density = density
        self.functional_group = functional_group

    @activity_query(method=True)
    def activity(
        self, mass_concentration: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate organic activity using the BAT model.

        Args:
            mass_concentration: Binary mass concentrations with last
                dimension size 2 ordered as [water, organic], in kg/m^3.

        Returns:
            Organic activity (dimensionless) matching the BAT helper.

        Raises:
            ValueError: If the input is scalar or last dimension is not 2.
            ValueError: If any total moles are non-positive.
        """
        return self._activity_pair(mass_concentration)[1]

    def _activity_pair(self, mass_concentration):
        """Evaluate water and organic activities at the same composition."""
        mass_array = np.asarray(mass_concentration, dtype=np.float64)
        if mass_array.ndim == 0 or mass_array.shape[-1] != 2:
            raise ValueError(
                "ActivityNonIdealBinary expects mass_concentration with last "
                "dimension of size 2."
            )

        water_moles = mass_array[..., 0] / 0.01801528
        organic_moles = mass_array[..., 1] / self.molar_mass_kg
        total_moles = water_moles + organic_moles

        if np.any(total_moles <= 0):
            raise ValueError(
                "Total moles must be positive for activity calculation."
            )

        organic_mole_fraction = organic_moles / total_moles
        molar_mass_ratio = get_molar_mass_ratio(self.molar_mass_g)

        (
            activity_water,
            activity_organic,
            _mass_water,
            _mass_organic,
            _gamma_water,
            _gamma_organic,
        ) = get_bat_activity_coefficients(
            molar_mass_ratio=molar_mass_ratio,
            organic_mole_fraction=organic_mole_fraction,
            oxygen2carbon=self.oxygen2carbon,
            density=self.density,
            functional_group=self.functional_group,
        )

        return activity_water, activity_organic

    def get_name(self) -> str:
        """Return the strategy identifier."""
        return "ActivityNonIdealBinary"


class ActivityBAT(ActivityNonIdealBinary):
    """Homogeneous binary BAT activities in [water, organic] material order.

    Configure organic properties as for ActivityNonIdealBinary. Both species
    activities enter the kinetic condensation surface-pressure calculation.
    """

    @activity_query(method=True)
    def activity(self, mass_concentration):
        """Return [water, organic] activities on the final material axis.

        Masses share a common mass basis. Empty rows represent unused slots
        and contribute zero surface pressure to both lanes.
        """
        mass = np.asarray(mass_concentration, dtype=np.float64)
        if mass.ndim == 0 or mass.shape[-1] != 2:
            raise ValueError("BAT requires [water, organic] material order")
        if not np.all(np.isfinite(mass)) or np.any(mass < 0):
            raise ValueError("BAT masses must be finite and nonnegative")
        active = np.any(mass > 0, axis=-1)
        result = np.zeros_like(mass)
        if np.any(active):
            result[active] = np.stack(
                self._activity_pair(mass[active]), axis=-1
            )
        return result

    def get_name(self) -> str:
        """Return the two-species strategy identifier."""
        return type(self).__name__


class ActivityKappaParameter(ActivityStrategy):
    """Non-ideal activity strategy using the kappa hygroscopic parameter.

    Attributes:
        kappa: Kappa hygroscopic parameters (array or scalar).
        density: Densities (array or scalar) in kg/m^3.
        molar_mass: Molar masses (array or scalar) in kg/mol.
        water_index: Index identifying the water species in arrays.

    Methods:
    - activity : Computes non-ideal activity using kappa
      hygroscopicity approach.

    Examples:
        ```py title="Example Usage"
        import particula as par
        import numpy as np
        strategy = par.particles.ActivityKappaParameter(
            kappa=np.array([0.1, 0.0]),
            density=np.array([1000.0, 1200.0]),
            molar_mass=np.array([0.018, 0.058]),
            water_index=0,
        )
        a = strategy.activity(np.array([1.0, 2.0]))
        # a -> ...
        ```

    References:
        - Petters, M. D., & Kreidenweis, S. M. (2007). A single parameter
          representation of hygroscopic growth and cloud condensation
          nucleus activity. Atmospheric Chemistry and Physics, 7(8),
          1961-1971. [DOI](https://doi.org/10.5194/acp-7-1961-2007).
    """

    def __init__(
        self,
        kappa: Optional[NDArray[np.float64]] = None,
        density: Optional[NDArray[np.float64]] = None,
        molar_mass: Optional[NDArray[np.float64]] = None,
        water_index: int = 0,
    ):
        """Initialize the ActivityKappaParameter strategy.

        Args:
            kappa: Kappa hygroscopic parameters (array or scalar).
            density: Densities in kg/m^3 (array or scalar).
            molar_mass: Molar masses in kg/mol (array or scalar).
            water_index: Index of the water species.
        """
        self.kappa = (
            kappa if kappa is not None else np.array([0.0], dtype=np.float64)
        )
        self.density = (
            density
            if density is not None
            else np.array([0.0], dtype=np.float64)
        )
        self.molar_mass = (
            molar_mass
            if molar_mass is not None
            else np.array([0.0], dtype=np.float64)
        )
        self.water_index = water_index

    def activity(
        self, mass_concentration: Union[float, NDArray[np.float64]]
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate the activity of a species based on mass concentration.

        Args:
            mass_concentration: Concentration of the species in kg/m^3.

        Returns:
            Activity of the species, unitless.

        References:
            - Petters, M. D., & Kreidenweis, S. M. (2007). A single parameter
              representation of hygroscopic growth and cloud condensation
              nucleus activity. Atmospheric Chemistry and Physics, 7(8),
              1961-1971. [DOI](https://doi.org/10.5194/acp-7-1961-2007).
        """
        return get_kappa_activity(
            mass_concentration=mass_concentration,
            kappa=self.kappa,
            density=self.density,
            molar_mass=self.molar_mass,
            water_index=self.water_index,
        )
