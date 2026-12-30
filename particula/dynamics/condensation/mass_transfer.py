"""Particle Vapor Equilibrium, condensation, and evaporation based on partial
pressures to calculate dm/dt or other forms of particle growth and decay.

Equation:
    - dm/dt = 4π × radius × Di × Mi × f(Kn, α) × delta_pi / (R × T)
      - radius : The particle radius in m.
      - Di : The diffusion coefficient of species i in m²/s.
      - Mi : The molar mass of species i in kg/mol.
      - f(Kn, α) : Transition function based on Knudsen number and
          accommodation coefficient.
      - delta_pi : Difference in partial pressures between gas and particle
          phases in Pa.
      - R : Gas constant in J/(mol·K).
      - T : Temperature in K.

References:
    - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric Chemistry and
      Physics: From Air Pollution to Climate Change (3rd ed.). John
      Wiley & Sons, Inc.
    - Topping, D., & Bane, M. (2022). Introduction to Aerosol Modelling
      (D. Topping & M. Bane, Eds.). Wiley. https://doi.org/10.1002/9781119625728
    - Aerosol Modeling: Chapter 2, Equation 2.40
"""

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula.dynamics.condensation._citations import (
    record_heat_corrections,
    transfer_query,
)
from particula.dynamics.condensation.mass_transfer_utils import (
    apply_condensation_limit,
    apply_evaporation_limit,
    apply_per_bin_limit,
    calc_mass_to_change,
)

# particula imports
from particula.util.constants import GAS_CONSTANT  # type: ignore
from particula.util.validate_inputs import validate_inputs


@transfer_query("condensation.transport")
@validate_inputs(
    {
        "particle_radius": "nonnegative",
    }
)
def get_first_order_mass_transport_k(
    particle_radius: Union[float, NDArray[np.float64]],
    vapor_transition: Union[float, NDArray[np.float64]],
    diffusion_coefficient: Union[float, NDArray[np.float64]] = 2e-5,
) -> Union[float, NDArray[np.float64]]:
    """Calculate the first-order mass transport coefficient per particle.

    This function computes the coefficient K that governs how fast mass is
    transported to or from a particle in a vapor. The equation is:

    - K = 4π × radius × D × X
        - K : Mass transport coefficient [m³/s].
        - radius : Particle radius [m].
        - D : Diffusion coefficient of the vapor [m²/s].
        - X : Vapor transition correction factor [unitless].

    Args:
        particle_radius: The radius of the particle [m].
        vapor_transition: The vapor transition correction factor [unitless].
        diffusion_coefficient: The diffusion coefficient of the vapor [m²/s].
            Defaults to 2e-5 (approx. air).

    Returns:
        The first-order mass transport coefficient per particle [m³/s].

    Examples:
        ```py title="Float input"
        import particula as par
        par.dynamics.get_first_order_mass_transport_k(
            particle_radius=1e-6,
            vapor_transition=0.6,
            diffusion_coefficient=2e-9
        )
        # Output: 1.5079644737231005e-14
        ```

        ```py title="Array input"
        import numpy as np
        import particula as par
        par.dynamics.get_first_order_mass_transport_k(
            particle_radius=np.array([1e-6, 2e-6]),
            vapor_transition=np.array([0.6, 0.6]),
            diffusion_coefficient=2e-9
        )
        # Output: array([1.50796447e-14, 3.01592895e-14])
        ```

    References:
        - Aerosol Modeling: Chapter 2, Equation 2.49
        - Wikipedia contributors, "Mass diffusivity,"
          https://en.wikipedia.org/wiki/Mass_diffusivity
    """
    if (
        isinstance(vapor_transition, np.ndarray)
        and vapor_transition.dtype == np.float64
        and vapor_transition.ndim == 2
    ):  # extent radius
        particle_radius = particle_radius[:, np.newaxis]  # type: ignore
    return (
        4 * np.pi * particle_radius * diffusion_coefficient * vapor_transition
    )


@transfer_query("condensation.flux")
@validate_inputs(
    {
        "pressure_delta": "finite",
        "first_order_mass_transport": "finite",
        "temperature": "positive",
        "molar_mass": "positive",
    }
)
def get_mass_transfer_rate(
    pressure_delta: Union[float, NDArray[np.float64]],
    first_order_mass_transport: Union[float, NDArray[np.float64]],
    temperature: Union[float, NDArray[np.float64]],
    molar_mass: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the mass transfer rate for a particle.

    This function calculates the mass transfer rate dm/dt, leveraging the
    difference in partial pressure (pressure_delta) and the first-order
    mass transport coefficient (K). The equation is:

    - dm/dt = (K × Δp × M) / (R × T)
        - dm/dt : Mass transfer rate [kg/s].
        - K : First-order mass transport coefficient [m³/s].
        - Δp : Partial pressure difference [Pa].
        - M : Molar mass [kg/mol].
        - R : Universal gas constant [J/(mol·K)].
        - T : Temperature [K].

    Args:
        pressure_delta: The difference in partial pressure [Pa].
        first_order_mass_transport: The mass transport coefficient [m³/s].
        temperature: The temperature [K].
        molar_mass: The molar mass [kg/mol].

    Returns:
        The mass transfer rate [kg/s].

    Examples:
        ```py title="Single value input"
        import particula as par
        rate = par.dynamics.get_mass_transfer_rate(
            pressure_delta=10.0,
            first_order_mass_transport=1e-17,
            temperature=300.0,
            molar_mass=0.02897
        )
        print(f"{rate:.8e} kg/s")
        # Output: 1.16143004e-21 kg/s
        ```

        ```py title="Array input"
        import numpy as np
        import particula as par
        rate = par.dynamics.get_mass_transfer_rate(
            pressure_delta=np.array([10.0, 15.0]),
            first_order_mass_transport=np.array([1e-17, 2e-17]),
            temperature=300.0,
            molar_mass=0.02897
        )
        print(rate)  # kg/s
        # Output: [1.16143004e-21 3.48429013e-21]
        ```

    References:
        - Aerosol Modeling: Chapter 2, Equation 2.41
        - Seinfeld and Pandis, "Atmospheric Chemistry and Physics,"
            Equation 13.3
    """
    return np.array(
        first_order_mass_transport
        * pressure_delta
        * molar_mass
        / (GAS_CONSTANT * temperature),
        dtype=np.float64,
    )


@transfer_query(None)
@validate_inputs(
    {
        "diffusion_coefficient": "nonnegative",
        "latent_heat": "nonnegative",
        "vapor_pressure_surface": "nonnegative",
        "thermal_conductivity": "positive",
        "temperature": "positive",
        "molar_mass": "positive",
    }
)
def get_thermal_resistance_factor(
    diffusion_coefficient: Union[float, NDArray[np.float64]],
    latent_heat: Union[float, NDArray[np.float64]],
    vapor_pressure_surface: Union[float, NDArray[np.float64]],
    thermal_conductivity: Union[float, NDArray[np.float64]],
    temperature: Union[float, NDArray[np.float64]],
    molar_mass: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the thermal resistance factor for mass transfer.

    Uses the non-isothermal correction from Topping & Bane (2022),
    Equation 2.36. Inputs include diffusion coefficient D [m²/s],
    latent heat L [J/kg], vapor pressure at the surface p_surf [Pa],
    thermal conductivity kappa [W/(m·K)], temperature T [K], and
    molar mass M [kg/mol]. When latent_heat is zero, the factor
    reduces to r_specific * temperature.

    Args:
        diffusion_coefficient: Vapor diffusion coefficient D [m²/s].
        latent_heat: Latent heat of vaporization L [J/kg].
        vapor_pressure_surface: Equilibrium vapor pressure at the surface
            [Pa].
        thermal_conductivity: Gas thermal conductivity kappa [W/(m·K)].
        temperature: Temperature T [K].
        molar_mass: Molar mass M [kg/mol].

    Returns:
        Thermal resistance factor for non-isothermal mass transfer [J/kg],
        matching the broadcasted input shape.

    Raises:
        ValueError: If any validated inputs violate positive/nonnegative
            constraints.
        ValueError: If the thermal resistance factor is non-positive.

    References:
        - Topping, D., & Bane, M. (2022). Introduction to Aerosol
          Modelling. Equation 2.36.
    """
    diffusion_coefficient = np.asarray(diffusion_coefficient)
    latent_heat = np.asarray(latent_heat)
    vapor_pressure_surface = np.asarray(vapor_pressure_surface)
    thermal_conductivity = np.asarray(thermal_conductivity)
    temperature = np.asarray(temperature)
    molar_mass = np.asarray(molar_mass)

    excess = _thermal_excess(
        diffusion_coefficient,
        latent_heat,
        vapor_pressure_surface,
        thermal_conductivity,
        temperature,
        molar_mass,
    )
    thermal_factor = excess + (GAS_CONSTANT / molar_mass * temperature)
    if np.any(thermal_factor <= 0):
        raise ValueError(
            "Thermal resistance factor must be positive; check inputs."
        )
    return np.asarray(thermal_factor, dtype=np.float64)


def _thermal_excess(
    diffusion_coefficient,
    latent_heat,
    vapor_pressure_surface,
    thermal_conductivity,
    temperature,
    molar_mass,
):
    """Return H times the specific gas constant and temperature [J/kg]."""
    inv_temperature = 1.0 / temperature
    r_specific = GAS_CONSTANT / molar_mass
    diffusion_term = (
        diffusion_coefficient
        * latent_heat
        * vapor_pressure_surface
        * inv_temperature
        / thermal_conductivity
    )
    correction_term = latent_heat * inv_temperature / r_specific - 1.0
    return diffusion_term * correction_term


def _independent_heat_rate(isothermal_rate, excess, base, vapor, heat):
    """Scale both conductances before division to avoid overflow in f_v/f_h."""
    record_heat_corrections(excess, vapor, heat)
    scale = np.maximum(vapor, heat)
    sensible = base * (heat / scale)
    resistance = sensible + excess * (vapor / scale)
    if not np.all(np.isfinite(resistance) & (resistance > 0)):
        raise ValueError(
            "Thermal resistance factor must be positive and finite"
        )
    return isothermal_rate * (sensible / resistance)


def _ventilated_heat_rate(
    pressure, transport, base, excess, vapor, heat, vapor_flow, heat_flow
):
    """Evaluate K Δp / (base/Fv + excess βv/(βh Fh)) in binary scales.

    Keep each power of two separate until the two resistances are added.
    Even when the final flux fits in float64, the unventilated flux may
    underflow or a product of transition and ventilation factors may overflow.
    """
    record_heat_corrections(excess, vapor, heat, heat_flow)
    gas, gas_exp = np.frexp(base)
    thermal, thermal_exp = np.frexp(excess)
    fv, fv_exp = np.frexp(vapor_flow)
    fh, fh_exp = np.frexp(heat_flow)
    bv, bv_exp = np.frexp(vapor)
    bh, bh_exp = np.frexp(heat)
    gas_exp = gas_exp - fv_exp
    thermal_exp = thermal_exp + bv_exp - bh_exp - fh_exp

    # A zero thermal term has no meaningful exponent to align.
    scale = np.where(thermal == 0, gas_exp, np.maximum(gas_exp, thermal_exp))
    resistance = np.ldexp(gas / fv, gas_exp - scale) + np.ldexp(
        thermal * bv / (bh * fh), thermal_exp - scale
    )
    if not np.all(np.isfinite(resistance) & (resistance > 0)):
        raise ValueError(
            "Thermal resistance factor must be positive and finite"
        )
    k, k_exp = np.frexp(np.asarray(transport, dtype=np.float64))
    delta, delta_exp = np.frexp(np.asarray(pressure, dtype=np.float64))
    return np.ldexp(k * delta / resistance, k_exp + delta_exp - scale)


def _transition_factor(value, name: str) -> NDArray[np.float64]:
    """Validate a dimensionless transition reduction before broadcasting."""
    raw = np.asarray(value)
    if not raw.size or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} requires nonempty real numeric values")
    factor = np.asarray(raw, dtype=np.float64)
    if not np.all((factor > 0.0) & (factor <= 1.0)):
        raise ValueError(f"{name} must be finite and in (0, 1]")
    return factor


def _ventilation_factor(
    value: float | NDArray[np.float64] | None,
    name: str,
    slots: int | None = None,
    *,
    broadcast: bool = False,
) -> float | NDArray[np.float64] | None:
    """Check a dimensionless enhancement and optional particle slot count."""
    if value is None:
        return None
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or not raw.size:
        raise ValueError(f"{name} requires nonempty real numeric values")
    if not broadcast and raw.ndim > 1:
        raise ValueError(f"{name} must be a scalar or one value per slot")
    factor = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(factor) & (factor >= 1)):
        raise ValueError(f"{name} must be finite and at least 1")
    if factor.ndim and slots is not None and factor.size != slots:
        raise ValueError(f"{name} must have one value per particle slot")
    return factor if factor.ndim else float(factor)


@transfer_query("condensation.flux", thermal_excess=_thermal_excess)
@validate_inputs(
    {
        "pressure_delta": "finite",
        "first_order_mass_transport": "finite",
        "temperature": "positive",
        "molar_mass": "positive",
        "latent_heat": "nonnegative",
        "thermal_conductivity": "positive",
        "vapor_pressure_surface": "nonnegative",
        "diffusion_coefficient": "nonnegative",
    }
)
def get_mass_transfer_rate_latent_heat(
    pressure_delta: Union[float, NDArray[np.float64]],
    first_order_mass_transport: Union[float, NDArray[np.float64]],
    temperature: Union[float, NDArray[np.float64]],
    molar_mass: Union[float, NDArray[np.float64]],
    latent_heat: Union[float, NDArray[np.float64]],
    thermal_conductivity: Union[float, NDArray[np.float64]],
    vapor_pressure_surface: Union[float, NDArray[np.float64]],
    diffusion_coefficient: Union[float, NDArray[np.float64]],
    *,
    vapor_transition_factor: float | NDArray[np.float64] | None = None,
    heat_transition_factor: float | NDArray[np.float64] | None = None,
    vapor_ventilation_factor: float | NDArray[np.float64] | None = None,
    heat_ventilation_factor: float | NDArray[np.float64] | None = None,
) -> Union[float, NDArray[np.float64]]:
    """Calculate non-isothermal mass transfer rate with latent heat.

    The isothermal rate already includes vapor transition. By default
    heat shares that factor. To model separate conductances, supply both
    dimensionless factors in (0, 1], broadcastable with the rate inputs.
    Only the excess thermal resistance H is scaled, giving a divisor
    1 + H * vapor_transition_factor / heat_transition_factor. Airflow
    multiplies the isothermal rate by the vapor ventilation factor and H
    by the ratio of vapor to heat ventilation. This linearization assumes
    a small surface temperature change and fixed activity and curvature.
    Zero latent heat gives the isothermal rate.

    Args:
        pressure_delta: Difference in partial pressure [Pa].
        first_order_mass_transport: Mass transport coefficient K [m³/s].
        temperature: Temperature T [K].
        molar_mass: Molar mass M [kg/mol].
        latent_heat: Latent heat of vaporization L [J/kg].
        thermal_conductivity: Gas thermal conductivity kappa [W/(m·K)].
        vapor_pressure_surface: Equilibrium vapor pressure at the
            surface [Pa].
        diffusion_coefficient: Bulk vapor diffusion coefficient D [m²/s].
        vapor_transition_factor: Factor already in K = 4πrD f_v.
        heat_transition_factor: Factor multiplying bulk thermal conductivity.
            A value of 1 means continuum heat transport.
        vapor_ventilation_factor: Airflow multiplier for unventilated K.
            Dimensionless scalar or array ≥ 1, broadcastable with the
            rate inputs. For (particles, species) rates, use a (particles, 1)
            column to vary airflow by particle. A vector acts on species.
            None gives 1. Keep D and the molecular path fixed.
        heat_ventilation_factor: Airflow multiplier for heat conduction,
            with the same shape rules. None independently gives 1.

    Returns:
        Non-isothermal mass transfer rate [kg/s], matching the broadcasted
            input shape.

    Raises:
        ValueError: If transition factors are unpaired or outside (0, 1],
            ventilation factors are invalid, or the physical inputs or
            resistance are invalid.
    """
    pressure_delta = np.asarray(pressure_delta)
    first_order_mass_transport = np.asarray(first_order_mass_transport)
    temperature = np.asarray(temperature)
    molar_mass = np.asarray(molar_mass)
    latent_heat = np.asarray(latent_heat)
    thermal_conductivity = np.asarray(thermal_conductivity)
    vapor_pressure_surface = np.asarray(vapor_pressure_surface)
    diffusion_coefficient = np.asarray(diffusion_coefficient)

    if (vapor_transition_factor is None) != (heat_transition_factor is None):
        raise ValueError("Supply both vapor and heat transition factors")
    transitions = vapor_transition_factor is not None
    if transitions:
        vapor = _transition_factor(
            vapor_transition_factor, "vapor_transition_factor"
        )
        heat = _transition_factor(
            heat_transition_factor, "heat_transition_factor"
        )
    ventilation = (
        vapor_ventilation_factor is not None
        or heat_ventilation_factor is not None
    )
    if ventilation:
        vapor_flow = _ventilation_factor(
            vapor_ventilation_factor, "vapor_ventilation_factor", broadcast=True
        )
        heat_flow = _ventilation_factor(
            heat_ventilation_factor, "heat_ventilation_factor", broadcast=True
        )
        vapor_flow = 1.0 if vapor_flow is None else vapor_flow
        heat_flow = 1.0 if heat_flow is None else heat_flow
        if np.any(vapor_flow != 1) or np.any(heat_flow != 1):
            # A shared transition factor cancels in the conductance ratio.
            if not transitions:
                vapor = heat = np.asarray(1.0)
            excess = _thermal_excess(
                diffusion_coefficient,
                latent_heat,
                vapor_pressure_surface,
                thermal_conductivity,
                temperature,
                molar_mass,
            )
            return np.asarray(
                _ventilated_heat_rate(
                    pressure_delta,
                    first_order_mass_transport,
                    GAS_CONSTANT / molar_mass * temperature,
                    excess,
                    vapor,
                    heat,
                    vapor_flow,
                    heat_flow,
                ),
                dtype=np.float64,
            )
        # Preserve the unventilated arithmetic for explicit unit factors.
        first_order_mass_transport = np.broadcast_arrays(
            first_order_mass_transport, vapor_flow, heat_flow
        )[0]

    isothermal_rate = get_mass_transfer_rate(
        pressure_delta=pressure_delta,
        first_order_mass_transport=first_order_mass_transport,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    if transitions:
        if not np.all(vapor == heat):
            excess = _thermal_excess(
                diffusion_coefficient,
                latent_heat,
                vapor_pressure_surface,
                thermal_conductivity,
                temperature,
                molar_mass,
            )
            return np.asarray(
                _independent_heat_rate(
                    isothermal_rate,
                    excess,
                    GAS_CONSTANT / molar_mass * temperature,
                    vapor,
                    heat,
                ),
                dtype=np.float64,
            )
        # Equal factors preserve the original arithmetic and broadcast shape.
        diffusion_coefficient = np.broadcast_arrays(
            diffusion_coefficient, vapor, heat
        )[0]

    thermal_factor = get_thermal_resistance_factor(
        diffusion_coefficient=diffusion_coefficient,
        latent_heat=latent_heat,
        vapor_pressure_surface=vapor_pressure_surface,
        thermal_conductivity=thermal_conductivity,
        temperature=temperature,
        molar_mass=molar_mass,
    )
    if (transitions or ventilation) and not np.all(np.isfinite(thermal_factor)):
        raise ValueError(
            "Thermal resistance factor must be positive and finite"
        )
    r_specific = GAS_CONSTANT / molar_mass
    correction = thermal_factor / (r_specific * temperature)
    return np.asarray(isothermal_rate / correction, dtype=np.float64)


@validate_inputs(
    {
        "mass_transfer": "finite",
        "latent_heat": "nonnegative",
    }
)
def get_latent_heat_energy_released(
    mass_transfer: Union[float, NDArray[np.float64]],
    latent_heat: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate latent heat energy released during phase change.

    This diagnostic function converts the mass transferred in a time step into
    energy released to (or absorbed from) the gas phase:

    - Q = dm × L
        - Q : Latent heat energy [J].
        - dm : Mass transferred per step [kg].
        - L : Latent heat of vaporization [J/kg].

    Positive mass transfer (condensation) yields Q > 0, while negative mass
    transfer (evaporation) yields Q < 0.

    Args:
        mass_transfer: Mass transferred per step [kg].
        latent_heat: Latent heat of vaporization [J/kg].

    Returns:
        Latent heat energy released or absorbed [J].

    Examples:
        ```py title="Condensation releases heat"
        import particula as par

        par.dynamics.get_latent_heat_energy_released(
            mass_transfer=1.0e-15,
            latent_heat=2.454e6,
        )
        # Output: 2.454e-09
        ```

        ```py title="Evaporation absorbs heat"
        import particula as par

        par.dynamics.get_latent_heat_energy_released(
            mass_transfer=-1.0e-15,
            latent_heat=2.454e6,
        )
        # Output: -2.454e-09
        ```

    Raises:
        ValueError: If mass_transfer is non-finite or latent_heat is negative.

    Notes:
        Large magnitudes may overflow following NumPy's float64 behavior.
    """
    mass_transfer = np.asarray(mass_transfer, dtype=np.float64)
    latent_heat = np.asarray(latent_heat, dtype=np.float64)
    if not np.all(np.isfinite(latent_heat)):
        raise ValueError(
            "Argument 'latent_heat' must be finite (no inf or NaN)."
        )
    return np.asarray(mass_transfer * latent_heat, dtype=np.float64)


@validate_inputs(
    {
        "mass_rate": "finite",
        "particle_radius": "nonnegative",
        "density": "positive",
    }
)
def get_radius_transfer_rate(
    mass_rate: Union[float, NDArray[np.float64]],
    particle_radius: Union[float, NDArray[np.float64]],
    density: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Convert mass rate to radius growth/evaporation rate.

    This function converts the mass transfer rate (dm/dt) into a radius
    change rate (dr/dt). The equation is:

    - dr/dt = (1 / 4πr²ρ) × dm/dt
        - dr/dt : Radius change rate [m/s].
        - r : Particle radius [m].
        - ρ : Particle density [kg/m³].
        - dm/dt : Mass change rate [kg/s].

    Args:
        mass_rate: The mass transfer rate [kg/s].
        particle_radius: The radius of the particle [m].
        density: The density of the particle [kg/m³].

    Returns:
        The radius growth (or evaporation) rate [m/s].

    Examples:
        ```py title="Single value input"
        import particula as par
        rate = par.dynamics.get_radius_transfer_rate(
            mass_rate=1e-21,
            particle_radius=1e-6,
            density=1000
        )
        print(f"{rate:.8e} m/s")
        # Output: 7.95774715e-14 m/s
        ```

        ```py title="Array input"
        import numpy as np
        import particula as par
        rate = par.dynamics.get_radius_transfer_rate(
            mass_rate=np.array([1e-21, 2e-21]),
            particle_radius=np.array([1e-6, 2e-6]),
            density=1000
        )
        print(rate)  # m/s
        # Output: [7.95774715e-14 3.97887358e-14]
        ```
    """
    # Type narrowing: handle 2D mass_rate with array particle_radius
    radius_for_calc: Union[float, NDArray[np.float64]] = particle_radius
    if isinstance(mass_rate, np.ndarray) and mass_rate.ndim == 2:
        if isinstance(particle_radius, np.ndarray):
            radius_for_calc = particle_radius[:, np.newaxis]
    return mass_rate / (density * 4 * np.pi * radius_for_calc**2)


@validate_inputs(
    {
        "mass_rate": "finite",
        "time_step": "positive",
        "gas_mass": "nonnegative",
        "particle_mass": "nonnegative",
        "particle_concentration": "nonnegative",
    }
)
def get_mass_transfer(
    mass_rate: NDArray[np.float64],
    time_step: float,
    gas_mass: NDArray[np.float64],
    particle_mass: NDArray[np.float64],
    particle_concentration: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Route mass transfer calculation to single or multiple-species routines.

    Multiply the per-particle rate by duration and number concentration.
    For each species, uptake can use the initial gas and only the mass
    actually released after the aggregate and per-bin evaporation limits.

    Args:
        mass_rate: The rate of mass transfer per particle [kg/s].
        time_step: The time step for the mass transfer calculation [s].
        gas_mass: Available gas mass concentration [kg/m³].
        particle_mass: The mass of each particle [kg].
        particle_concentration: The concentration of particles [#/m³].

    Returns:
        Signed transfer to particles [kg/m³], shaped like particle_mass.

    Examples:
        ```py title="Single species input"
        import particula as par
        par.dynamics.get_mass_transfer(
            mass_rate=np.array([0.1, 0.5]),
            time_step=10,
            gas_mass=np.array([0.5]),
            particle_mass=np.array([1.0, 50]),
            particle_concentration=np.array([1, 0.5])
        )
        ```

        ```py title="Multiple species input"
        import particula as par
        par.dynamics.get_mass_transfer(
            mass_rate=np.array([[0.1, 0.05, 0.03], [0.2, 0.15, 0.07]]),
            time_step=10,
            gas_mass=np.array([1.0, 0.8, 0.5]),
            particle_mass=np.array([[1.0, 0.9, 0.8], [1.2, 1.0, 0.7]]),
            particle_concentration=np.array([5, 4])
        )
        ```
    """
    if gas_mass.size == 1:  # Single species case
        return get_mass_transfer_of_single_species(
            mass_rate,
            time_step,
            gas_mass,
            particle_mass,
            particle_concentration,
        )
    # Multiple species case
    return get_mass_transfer_of_multiple_species(
        mass_rate,
        time_step,
        gas_mass,
        particle_mass,
        particle_concentration,
    )


@validate_inputs(
    {
        "mass_rate": "finite",
        "time_step": "positive",
        "gas_mass": "nonnegative",
        "particle_mass": "nonnegative",
        "particle_concentration": "nonnegative",
    }
)
def get_mass_transfer_of_single_species(
    mass_rate: NDArray[np.float64],
    time_step: float,
    gas_mass: NDArray[np.float64],
    particle_mass: NDArray[np.float64],
    particle_concentration: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate mass transfer for a single gas species.

    This function assumes gas_mass has a size of 1 (single species).
    It first computes the requested mass concentration change per bin:

    - mass_to_change = mass_rate × time_step × particle_concentration

    Limit evaporation by total and per-bin inventories before sharing
    the available gas plus actual release among condensing bins.

    Args:
        mass_rate: Mass transfer rate per particle [kg/s].
        time_step: The time step [s].
        gas_mass: Available gas mass concentration [kg/m³].
        particle_mass: The mass of each particle [kg].
        particle_concentration: Particle concentration [#/m³].

    Returns:
        Signed transfer to particles [kg/m³], shaped like particle_mass.

    Examples:
        ```py title="Single species input"
        import particula as par
        par.dynamics.get_mass_transfer_of_single_species(
            mass_rate=np.array([0.1, 0.5]),
            time_step=10,
            gas_mass=np.array([0.5]),
            particle_mass=np.array([1.0, 50]),
            particle_concentration=np.array([1, 0.5])
        )
        # Output: array([...])
        ```
    """
    return _limited_mass_transfer(
        mass_rate, time_step, gas_mass, particle_mass, particle_concentration
    )


# pylint: disable=too-many-locals
@validate_inputs(
    {
        "mass_rate": "finite",
        "time_step": "positive",
        "gas_mass": "nonnegative",
        "particle_mass": "nonnegative",
        "particle_concentration": "nonnegative",
    }
)
def get_mass_transfer_of_multiple_species(
    mass_rate: NDArray[np.float64],
    time_step: float,
    gas_mass: NDArray[np.float64],
    particle_mass: NDArray[np.float64],
    particle_concentration: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate mass transfer for multiple gas species.

    Here, gas_mass has multiple elements (each species). For each species,
    this function calculates mass_to_change for all particle bins:

    - mass_to_change = mass_rate × time_step × particle_concentration

    Scale evaporation by each species' total particle inventory, then
    clip each bin's release to its own inventory. Share initial gas plus
    that release in proportion to positive demand within each species.

    Args:
        mass_rate: The mass transfer rate per particle for each gas
            species [kg/s].
        time_step: The time step [s].
        gas_mass: Available gas mass concentration per species [kg/m³].
        particle_mass: The mass of each particle for each gas species [kg].
        particle_concentration: The concentration of particles [#/m³].

    Returns:
        Signed transfer to particles [kg/m³], shaped like particle_mass.

    Examples:
        ```py title="Multiple species input"
        import particula as par
        par.dynamics.get_mass_transfer_of_multiple_species(
            mass_rate=np.array([[0.1, 0.05, 0.03], [0.2, 0.15, 0.07]]),
            time_step=10,
            gas_mass=np.array([1.0, 0.8, 0.5]),
            particle_mass=np.array([[1.0, 0.9, 0.8], [1.2, 1.0, 0.7]]),
            particle_concentration=np.array([5, 4])
        )
        # Output: array([...])
        ```
    """
    return _limited_mass_transfer(
        mass_rate, time_step, gas_mass, particle_mass, particle_concentration
    )


def _limited_mass_transfer(
    mass_rate: NDArray[np.float64],
    time_step: float,
    gas_mass: NDArray[np.float64],
    particle_mass: NDArray[np.float64],
    particle_concentration: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Credit only evaporation that survives both particle inventory limits."""
    requested = calc_mass_to_change(
        mass_rate, time_step, particle_concentration
    )
    donors = requested < 0
    bounded = apply_evaporation_limit(
        requested,
        particle_mass,
        particle_concentration,
        np.where(donors, requested, 0.0).sum(axis=0),
        donors,
    )
    realized = apply_per_bin_limit(
        bounded, particle_mass, particle_concentration
    )
    return apply_condensation_limit(realized, gas_mass)[0]
