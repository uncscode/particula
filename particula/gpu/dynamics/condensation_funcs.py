"""Warp GPU condensation composite functions.

These functions mirror NumPy implementations in
``particula.particles.properties`` and
``particula.dynamics.condensation.mass_transfer``. Private thermal helpers
use fp64 non-isothermal equations during each fixed substep in
``particula.gpu.kernels.condensation``. The correction uses the same
activity- and Kelvin-adjusted surface vapor pressure as the mass-transfer
driving pressure; zero latent heat retains the isothermal rate.
"""

import warp as wp

_PI = wp.constant(wp.float64(3.141592653589793))
_THERMAL_CONDUCTIVITY_SCALE = wp.constant(wp.float64(1.0e-3))
_THERMAL_CONDUCTIVITY_INTERCEPT = wp.constant(wp.float64(4.39))
_THERMAL_CONDUCTIVITY_GRADIENT = wp.constant(wp.float64(0.071))


@wp.func
def first_order_mass_transport_k_wp(
    particle_radius: wp.float64,
    vapor_transition: wp.float64,
    diffusion_coefficient: wp.float64,
) -> wp.float64:
    """Calculate the first-order mass transport coefficient.

    Port of
    ``particula.dynamics.condensation.mass_transfer.get_first_order_mass_transport_k``.

    Args:
        particle_radius: Particle radius [m].
        vapor_transition: Vapor transition correction factor (dimensionless).
        diffusion_coefficient: Diffusion coefficient [m²/s].

    Returns:
        First-order mass transport coefficient [m³/s].
    """
    return (
        wp.float64(4.0)
        * _PI
        * particle_radius
        * diffusion_coefficient
        * vapor_transition
    )


@wp.func
def mass_transfer_rate_wp(
    pressure_delta: wp.float64,
    first_order_mass_transport: wp.float64,
    temperature: wp.float64,
    molar_mass: wp.float64,
    gas_constant: wp.float64,
) -> wp.float64:
    """Calculate the condensation mass transfer rate.

    Port of
    ``particula.dynamics.condensation.mass_transfer.get_mass_transfer_rate``.

    Args:
        pressure_delta: Partial pressure difference [Pa].
        first_order_mass_transport: Mass transport coefficient [m³/s].
        temperature: Temperature [K].
        molar_mass: Molar mass [kg/mol].
        gas_constant: Universal gas constant [J/(mol·K)].

    Returns:
        Mass transfer rate [kg/s].
    """
    return (
        first_order_mass_transport
        * pressure_delta
        * molar_mass
        / (gas_constant * temperature)
    )


@wp.func
def _thermal_conductivity_wp(temperature: wp.float64) -> wp.float64:
    """Calculate air thermal conductivity from temperature.

    Args:
        temperature: Air temperature [K].

    Returns:
        Air thermal conductivity [W/(m·K)].

    References:
        Seinfeld, J. H., & Pandis, S. N. (2016). *Atmospheric Chemistry
        and Physics*, Equation 17.54.
    """
    return _THERMAL_CONDUCTIVITY_SCALE * (
        _THERMAL_CONDUCTIVITY_INTERCEPT
        + _THERMAL_CONDUCTIVITY_GRADIENT * temperature
    )


@wp.func
def _thermal_resistance_factor_wp(
    diffusion_coefficient: wp.float64,
    latent_heat: wp.float64,
    vapor_pressure_surface: wp.float64,
    thermal_conductivity: wp.float64,
    temperature: wp.float64,
    molar_mass: wp.float64,
    gas_constant: wp.float64,
) -> wp.float64:
    """Calculate the latent-heat thermal resistance factor.

    Args:
        diffusion_coefficient: Vapor diffusion coefficient [m²/s].
        latent_heat: Species latent heat [J/kg].
        vapor_pressure_surface: Surface vapor pressure [Pa].
        thermal_conductivity: Air thermal conductivity [W/(m·K)].
        temperature: Gas temperature [K].
        molar_mass: Species molar mass [kg/mol].
        gas_constant: Universal gas constant [J/(mol·K)].

    Returns:
        Thermal resistance factor [J/kg].

    References:
        Topping, D. O., & Bane, M. K. (2022), Equation 2.36.
    """
    r_specific = gas_constant / molar_mass
    diffusion_term = (
        diffusion_coefficient
        * latent_heat
        * vapor_pressure_surface
        / temperature
        / thermal_conductivity
    )
    correction_term = latent_heat / temperature / r_specific - wp.float64(1.0)
    return diffusion_term * correction_term + r_specific * temperature


@wp.func
def _mass_transfer_rate_latent_heat_wp(
    pressure_delta: wp.float64,
    first_order_mass_transport: wp.float64,
    temperature: wp.float64,
    molar_mass: wp.float64,
    latent_heat: wp.float64,
    thermal_conductivity: wp.float64,
    vapor_pressure_surface: wp.float64,
    diffusion_coefficient: wp.float64,
    gas_constant: wp.float64,
) -> wp.float64:
    """Calculate the latent-corrected condensation mass transfer rate.

    The non-isothermal correction uses the supplied activity- and
    Kelvin-adjusted surface vapor pressure. A zero latent heat returns
    ``mass_transfer_rate_wp`` exactly, preserving the isothermal result.

    Args:
        pressure_delta: Gas-to-particle partial-pressure difference [Pa].
        first_order_mass_transport: First-order mass transport coefficient
            [m³/s].
        temperature: Gas temperature [K].
        molar_mass: Species molar mass [kg/mol].
        latent_heat: Species latent heat [J/kg].
        thermal_conductivity: Air thermal conductivity [W/(m·K)].
        vapor_pressure_surface: Surface vapor pressure [Pa].
        diffusion_coefficient: Vapor diffusion coefficient [m²/s].
        gas_constant: Universal gas constant [J/(mol·K)].

    Returns:
        Latent-corrected mass transfer rate [kg/s].

    References:
        Topping, D. O., & Bane, M. K. (2022), Equation 2.36.
    """
    isothermal_rate = mass_transfer_rate_wp(
        pressure_delta,
        first_order_mass_transport,
        temperature,
        molar_mass,
        gas_constant,
    )
    if latent_heat == wp.float64(0.0):
        return isothermal_rate
    if (
        latent_heat < wp.float64(0.0)  # type: ignore[operator]
        or not wp.isfinite(latent_heat)
        or not wp.isfinite(isothermal_rate)
    ):
        return wp.float64(0.0)
    thermal_factor = _thermal_resistance_factor_wp(
        diffusion_coefficient,
        latent_heat,
        vapor_pressure_surface,
        thermal_conductivity,
        temperature,
        molar_mass,
        gas_constant,
    )
    r_specific = gas_constant / molar_mass
    denominator = r_specific * temperature
    correction = thermal_factor / denominator
    if (
        not wp.isfinite(thermal_factor)
        or not wp.isfinite(denominator)
        or denominator <= wp.float64(0.0)
        or not wp.isfinite(correction)
        or correction <= wp.float64(0.0)
    ):
        return isothermal_rate
    corrected_rate = isothermal_rate / correction
    if not wp.isfinite(corrected_rate):
        return isothermal_rate
    return corrected_rate


@wp.func
def _transition_rate_wp(
    delta: wp.float64,
    transport: wp.float64,
    temperature: wp.float64,
    molar: wp.float64,
    latent: wp.float64,
    conductivity: wp.float64,
    surface: wp.float64,
    diffusion: wp.float64,
    gas_constant: wp.float64,
    vapor: wp.float64,
    heat_factors: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    independent: wp.int32,
    source: int,
) -> wp.float64:
    """Return kg/s or flag an invalid independent balance for the caller."""
    if independent == 0:
        return _mass_transfer_rate_latent_heat_wp(
            delta,
            transport,
            temperature,
            molar,
            latent,
            conductivity,
            surface,
            diffusion,
            gas_constant,
        )
    heat = heat_factors[source]
    scale = wp.max(vapor, heat)
    specific = gas_constant / molar
    sensible = specific * temperature * (heat / scale)
    excess = (diffusion * latent * surface / temperature / conductivity) * (
        latent / temperature / specific - wp.float64(1.0)
    )
    resistance = sensible + excess * (vapor / scale)
    if not wp.isfinite(resistance) or resistance <= wp.float64(0.0):
        return wp.float64(wp.nan)
    iso = mass_transfer_rate_wp(
        delta, transport, temperature, molar, gas_constant
    )
    return iso * (sensible / resistance)


@wp.func
def effective_surface_tension_wp(
    masses: wp.array(dtype=wp.float64, ndim=3),  # type: ignore[valid-type]
    densities: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    surface_tensions: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    box_idx: int,
    particle_idx: int,
    requested_species_idx: int,
    composition_weighted: bool,
) -> wp.float64:
    """Return static or composition-weighted surface tension for one particle.

    In static mode, immediately return the requested species tension [N/m]
    without reading ``masses`` or ``densities``. In composition-weighted mode,
    ignore ``requested_species_idx`` and calculate the single-phase value as
    ``sum(surface_tension * mass / density) / sum(mass / density)`` across the
    fixed ``n_species`` axis. If the total volume is zero, return the
    unweighted arithmetic mean of all supplied species tensions instead.

    Args:
        masses: Species masses [kg] with fixed shape
            ``(n_boxes, n_particles, n_species)``.
        densities: Species densities [kg/m³] with fixed shape ``(n_species,)``.
        surface_tensions: Species surface tensions [N/m] with fixed shape
            ``(n_species,)``.
        box_idx: Index of the particle box.
        particle_idx: Index of the particle within ``box_idx``.
        requested_species_idx: Species index used only in static mode.
        composition_weighted: Selects composition-weighted mode when true;
            otherwise selects static mode.

    Returns:
        Effective surface tension [N/m].
    """
    if not composition_weighted:
        return surface_tensions[requested_species_idx]

    total_volume = wp.float64(0.0)
    tension_volume_sum = wp.float64(0.0)
    tension_sum = wp.float64(0.0)
    for species_idx in range(masses.shape[2]):  # type: ignore[attr-defined]
        species_volume = (
            masses[box_idx, particle_idx, species_idx]  # type: ignore[index]
            / densities[species_idx]
        )
        total_volume += species_volume
        tension_volume_sum += surface_tensions[species_idx] * species_volume
        tension_sum += surface_tensions[species_idx]

    if total_volume == wp.float64(0.0):
        return tension_sum / wp.float64(
            masses.shape[2]  # type: ignore[attr-defined]
        )
    return tension_volume_sum / total_volume


@wp.func
def water_activity_ideal_wp(
    masses: wp.array(dtype=wp.float64, ndim=3),  # type: ignore[valid-type]
    molar_masses: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    box_idx: int,
    particle_idx: int,
    water_index: int,
) -> wp.float64:
    """Calculate ideal water activity for one particle from its mole fraction.

    This Warp helper mirrors
    ``particula.particles.properties.activity_module.get_ideal_activity_molar``.
    It returns zero when the selected particle has zero total moles.

    Args:
        masses: Species masses [kg], shaped
            ``(n_boxes, n_particles, n_species)``.
        molar_masses: Species molar masses [kg/mol].
        box_idx: Index of the particle box (dimensionless).
        particle_idx: Particle index in the box.
        water_index: Index of the water species (dimensionless).

    Returns:
        Dimensionless water mole fraction, or zero for zero total moles.
    """
    total_moles = wp.float64(0.0)
    for species_idx in range(masses.shape[2]):  # type: ignore[attr-defined]
        total_moles += (
            masses[box_idx, particle_idx, species_idx]  # type: ignore[index]
            / molar_masses[species_idx]
        )

    if total_moles == wp.float64(0.0):
        return wp.float64(0.0)

    water_moles = (
        masses[box_idx, particle_idx, water_index]  # type: ignore[index]
        / molar_masses[water_index]
    )
    return water_moles / total_moles


@wp.func
def water_activity_kappa_wp(
    masses: wp.array(dtype=wp.float64, ndim=3),  # type: ignore[valid-type]
    densities: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    kappas: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    box_idx: int,
    particle_idx: int,
    water_index: int,
) -> wp.float64:
    """Calculate κ-model water activity for one particle.

    This Warp helper mirrors
    ``particula.particles.properties.activity_module.get_kappa_activity``.
    It returns zero when water volume is zero and one when solute volume is
    zero.

    Args:
        masses: Species masses [kg], shaped
            ``(n_boxes, n_particles, n_species)``.
        densities: Species densities [kg/m³].
        kappas: Species hygroscopicity parameters (dimensionless).
        box_idx: Index of the particle box (dimensionless).
        particle_idx: Particle index in the box.
        water_index: Index of the water species (dimensionless).

    Returns:
        Dimensionless water activity.

    References:
        Petters, M. D., & Kreidenweis, S. M. (2007). A single parameter
        representation of hygroscopic growth and cloud condensation nucleus
        activity. Atmospheric Chemistry and Physics, 7(8), 1961-1971.
        https://doi.org/10.5194/acp-7-1961-2007
    """
    water_volume = wp.float64(0.0)
    solute_volume = wp.float64(0.0)
    kappa_times_solute_volume = wp.float64(0.0)
    for species_idx in range(masses.shape[2]):  # type: ignore[attr-defined]
        species_volume = (
            masses[box_idx, particle_idx, species_idx]  # type: ignore[index]
            / densities[species_idx]
        )
        if species_idx == water_index:
            water_volume = species_volume
        else:
            solute_volume += species_volume
            kappa_times_solute_volume += kappas[species_idx] * species_volume

    if water_volume == wp.float64(0.0):
        return wp.float64(0.0)
    if solute_volume == wp.float64(0.0):
        return wp.float64(1.0)
    return wp.float64(1.0) / (
        wp.float64(1.0) + kappa_times_solute_volume / water_volume
    )
