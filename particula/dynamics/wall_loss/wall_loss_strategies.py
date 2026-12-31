"""Wall loss strategy abstractions and implementations.

Defines abstract and concrete strategies for modeling particle wall
loss processes in different chamber geometries. Strategies operate on
:class:`~particula.particles.particle_data.ParticleData`
objects with explicit distribution metadata. Implementations are
provided for spherical, rectangular, and upright cylindrical chambers.

Strategies require explicitly tagged single-box ``ParticleData``.
Discrete and resolved populations store counts. A radius PDF stores
represented number per metre of radius. Dividing by air volume [m³] gives
the corresponding density c. For each slot, the wall loss rate is -k c,
where k is the nonnegative deposition coefficient [s⁻¹]. Native steps
stage updates before writing to caller-owned arrays.

Coupled strategies project uniform horizontal electric drift and settling
onto absorbing walls. They use signed charge numbers from the current
particle data. Only the separate charged strategy uses a heuristic
image multiplier.

References:
    Crump, J. G., & Seinfeld, J. H. (1981). Turbulent deposition and
    gravitational sedimentation of an aerosol in a vessel of arbitrary
    shape. Journal of Aerosol Science, 12(5), 405–415.
"""

import warnings
from abc import ABC, abstractmethod
from typing import Callable, Tuple, Union, cast

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import unqualified
from particula.dynamics._loss_citations import (
    isolated_arithmetic as _isolated_arithmetic,
)
from particula.dynamics._settling import SettlingShape
from particula.dynamics.mass_mobility import MassMobility, MobilityStrategy
from particula.dynamics.properties.wall_loss_coefficient import (
    _absorbing_face_velocities,
    _curved_film_speed,
    get_cylindrical_wall_loss_coefficient,
    get_rectangle_wall_loss_coefficient,
    get_rectangle_wall_loss_coefficient_via_system_state,
    get_spherical_wall_loss_coefficient,
    get_spherical_wall_loss_coefficient_via_system_state,
)
from particula.gas.properties.dynamic_viscosity import _unobserved_viscosity
from particula.particles.particle_data import ParticleData
from particula.particles.properties.coulomb_enhancement import (
    _unobserved_potential,
)
from particula.particles.properties.diffusion_coefficient import (
    get_diffusion_coefficient_via_system_state,
)
from particula.particles.properties.settling_velocity import (
    ShapeFactor,
    get_particle_settling_velocity_via_system_state,
)
from particula.util.constants import (
    BOLTZMANN_CONSTANT,
    ELECTRIC_PERMITTIVITY,
    ELEMENTARY_CHARGE_VALUE,
)
from particula.util.validate_inputs import validate_inputs

from . import _native


def _validate_chamber_dimensions(dimensions: object) -> None:
    if (
        not isinstance(dimensions, (tuple, list, np.ndarray))
        or np.ndim(dimensions) != 1
        or len(dimensions) != 3
    ):
        raise ValueError("chamber_dimensions must have three positive lengths")
    for dimension in dimensions:
        _native._scalar(dimension, "chamber_dimensions", positive=True)


def get_particle_resolved_wall_loss_step(
    particle_radius: NDArray[np.float64],
    particle_density: NDArray[np.float64],
    concentration: NDArray[np.float64],
    loss_coefficient_func: Callable[
        [NDArray[np.float64], NDArray[np.float64]],
        NDArray[np.float64],
    ],
    time_step: float,
    random_generator: np.random.Generator,
) -> NDArray[np.float64]:
    """Perform particle-resolved wall loss step with stochastic removal.

    For particle-resolved simulations, each computational particle survives
    with probability ``exp(-k * dt)``, where ``k`` is the size-dependent wall
    loss coefficient. Binomial draws determine which particles are lost to the
    walls.

    Args:
        particle_radius: Array of particle radii [m].
        particle_density: Array of particle densities [kg/m^3].
        concentration: Array of particle concentrations [#/m^3].
        loss_coefficient_func: Callable returning wall loss coefficient for
            provided particle radius and density. Temperature, pressure, and
            geometry should be bound via closure.
        time_step: Time step [s].
        random_generator: Random number generator for stochastic draws.

    Returns:
        Array of survival indicators (1.0 for survived, 0.0 for lost).

    Examples:
        >>> import numpy as np
        >>> from particula.dynamics.wall_loss.wall_loss_strategies import (
        ...     get_particle_resolved_wall_loss_step,
        ... )
        >>> radius = np.array([1e-7, 2e-7, 3e-7])
        >>> density = np.array([1000.0, 1000.0, 1000.0])
        >>> concentration = np.array([1e6, 1e6, 1e6])
        >>> def coeff_func(r, d):
        ...     return 1e-4 * np.ones_like(r)
        >>> rng = np.random.default_rng(42)
        >>> survived = get_particle_resolved_wall_loss_step(
        ...     particle_radius=radius,
        ...     particle_density=density,
        ...     concentration=concentration,
        ...     loss_coefficient_func=coeff_func,
        ...     time_step=1.0,
        ...     random_generator=rng,
        ... )
        >>> print(survived)
        [1. 1. 1.]
    """
    # Only calculate for active particles (radius > 0)
    active_particles = particle_radius > 0

    if not np.any(active_particles):
        # No active particles, all lost
        return np.zeros_like(concentration, dtype=np.float64)

    # Calculate loss coefficient only for active particles
    active_radius = particle_radius[active_particles]
    active_density = particle_density[active_particles]
    active_coefficient = loss_coefficient_func(active_radius, active_density)

    # Calculate survival probability for active particles
    # survival_probability = exp(-k * dt)
    survival_probability_active = np.exp(-active_coefficient * time_step)
    # Clamp to [0, 1] for numerical safety
    survival_probability_active = np.clip(survival_probability_active, 0.0, 1.0)

    # Draw survival for each active particle using binomial(1, p)
    survived = np.zeros_like(concentration, dtype=np.float64)
    survived[active_particles] = random_generator.binomial(
        n=1,
        p=survival_probability_active,
    )

    return survived


class WallLossStrategy(MobilityStrategy, SettlingShape, ABC):
    """Abstract base class for wall loss strategies.

    Wall loss strategies compute wall loss coefficients and associated
    rates for different distribution types.

    Subclasses can extend ``_validate_configuration`` to check their own
    geometry and other mutable inputs before native CPU evaluation. Call
    ``super()._validate_configuration()`` to retain the common check.

    Attributes:
        wall_eddy_diffusivity: Wall eddy diffusivity [1/s].
        distribution_type: Distribution type ("discrete",
            "continuous_pdf", or "particle_resolved").
        random_generator: Random number generator for stochastic
            particle-resolved simulations.
    """

    wall_eddy_diffusivity: float
    distribution_type: str
    random_generator: np.random.Generator

    @validate_inputs({"wall_eddy_diffusivity": "positive"})
    def __init__(
        self,
        wall_eddy_diffusivity: float,
        distribution_type: str,
        *,
        shape_factor: ShapeFactor = 1.0,
    ) -> None:
        """Initialize the wall loss strategy.

        Args:
            wall_eddy_diffusivity: Wall eddy diffusivity [1/s].
            shape_factor: Settling drag ratio ≥ 1 at the volume-equivalent
                diameter. Use a scalar for resolved particles or a scalar
                or one value per bin for fixed grids.
            distribution_type: Distribution type ("discrete",
                "continuous_pdf", or "particle_resolved").

        Raises:
            ValueError: If ``distribution_type`` is not supported.
        """
        if distribution_type not in [
            "discrete",
            "continuous_pdf",
            "particle_resolved",
        ]:
            raise ValueError(
                "Invalid distribution type. Must be one of 'discrete', "
                + "'continuous_pdf', or 'particle_resolved'."
            )

        self.wall_eddy_diffusivity = wall_eddy_diffusivity
        self.distribution_type = distribution_type
        self.shape_factor = shape_factor
        self.random_generator = np.random.default_rng()

    def _validate_configuration(self) -> None:
        """Check mixing and settling before evaluating or preparing."""
        self._validate_shape_mode()
        _native._scalar(
            self.wall_eddy_diffusivity, "wall_eddy_diffusivity", positive=True
        )

    def _transport_sphere(self, radius, density):
        """Match mobility and mass for diffusion and Stokes settling only."""
        relation = self.mobility_diameter
        if relation is None:
            return radius, density
        for value in (radius, density):
            array = np.asarray(value)
            if (
                array.dtype.kind not in "iuf"
                or np.ma.is_masked(value)
                or not np.all(np.isfinite(array) & (array > 0))
            ):
                raise ValueError(
                    "material radius and density must be finite and positive"
                )
        # The neutral wall laws neglect buoyancy, so changing the sphere
        # volume while preserving mass leaves the gravitational force intact.
        with np.errstate(
            over="ignore", under="ignore", invalid="ignore", divide="ignore"
        ):
            mass = (
                (4 * np.pi / 3) * np.asarray(radius, dtype=float) ** 3 * density
            )
            transport_radius = relation.radius(mass)
            transport_density = mass / ((4 * np.pi / 3) * transport_radius**3)
        if not np.all(np.isfinite(transport_density) & (transport_density > 0)):
            raise ValueError(
                "mobility sphere density must be finite and positive"
            )
        return transport_radius, transport_density

    @abstractmethod
    def loss_coefficient(
        self,
        particle: ParticleData,
        temperature: float,
        pressure: float,
    ) -> Union[float, NDArray[np.float64]]:
        """Return the wall loss coefficient for the given state.

        Args:
            particle: Native particle data to evaluate.
            temperature: Gas temperature [K].
            pressure: Gas pressure [Pa].

        Returns:
            Wall loss coefficient [1/s].
        """

    @abstractmethod
    def loss_coefficient_for_particles(
        self,
        particle_radius: NDArray[np.float64],
        particle_density: NDArray[np.float64],
        temperature: float,
        pressure: float,
    ) -> NDArray[np.float64]:
        """Return the wall loss coefficient for given particle properties.

        This method is used for particle-resolved simulations where we
        need to calculate coefficients for a subset of active particles.

        Args:
            particle_radius: Particle radii [m].
            particle_density: Particle densities [kg/m^3].
            temperature: Gas temperature [K].
            pressure: Gas pressure [Pa].

        Returns:
            Wall loss coefficient [1/s] for each particle.
        """

    def loss_rate(
        self,
        particle: ParticleData,
        temperature: float,
        pressure: float,
    ) -> Union[float, NDArray[np.float64]]:
        """Return the wall loss rate for the given state.

        Each entry is ``-k * population / volume``, where ``k`` is the wall
        loss coefficient [s⁻¹] and ``volume`` is the represented air volume
        [m³]. Negative values indicate loss.

        For the total number rate [m⁻³ s⁻¹], sum the rates over discrete
        bins or resolved slots. A continuous PDF gives rates per metre of
        radius. Use ``np.trapezoid(rates, particle.radius_grid)``
        to account for nonuniform spacing.

        Args:
            particle: Native particle data to evaluate.
            temperature: Gas temperature [K].
            pressure: Gas pressure [Pa].

        Returns:
            Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].
        """
        return _native.rate(self, particle, temperature, pressure)

    def rate(
        self,
        particle: ParticleData,
        temperature: float,
        pressure: float,
    ) -> NDArray[np.float64]:
        """Return the wall loss rate as an array.

        For the total number rate [m⁻³ s⁻¹], sum the signed rates over
        discrete bins or resolved slots. For a continuous radius PDF, use
        ``np.trapezoid(rates, particle.radius_grid)`` to integrate over the
        radius nodes in metres.

        Args:
            particle: Native particle data to evaluate.
            temperature: Gas temperature [K].
            pressure: Gas pressure [Pa].

        Returns:
            Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].
        """
        return np.asarray(
            self.loss_rate(
                particle=particle,
                temperature=temperature,
                pressure=pressure,
            )
        )

    def step(
        self,
        particle: ParticleData,
        temperature: float,
        pressure: float,
        time_step: float,
    ) -> ParticleData:
        """Advance the native particle data by one wall loss step.

        For ``"discrete"`` and ``"continuous_pdf"`` distributions, this
        applies a deterministic first-order loss to the number
        concentration in each bin. For ``"particle_resolved"``, it
        applies a stochastic removal process using binomial random draws
        based on survival probability.

        Args:
            particle: Native particle data to update.
            temperature: Gas temperature [K].
            pressure: Gas pressure [Pa].
            time_step: Time step [s].

        Returns:
            Updated native particle data (same instance).

        Raises:
            ValueError: If ``distribution_type`` is not supported.
        """
        return _native.step(self, particle, temperature, pressure, time_step)


class SphericalWallLossStrategy(WallLossStrategy):
    """Wall loss strategy for spherical chambers.

    Calculates particle wall deposition in spherical chamber geometry
    using turbulent diffusion and gravitational settling.

    Attributes:
        wall_eddy_diffusivity: Wall eddy diffusivity [1/s].
        chamber_radius: Radius of the spherical chamber [m].
        distribution_type: Distribution type ("discrete",
            "continuous_pdf", or "particle_resolved").

    Examples:
        >>> from particula.dynamics.wall_loss.wall_loss_strategies import (
        ...     SphericalWallLossStrategy,
        ... )
        >>> strategy = SphericalWallLossStrategy(
        ...     wall_eddy_diffusivity=0.001,
        ...     chamber_radius=0.5,
        ...     distribution_type="discrete",
        ... )
        >>> rate = strategy.rate(
        ...     particle=particle,
        ...     temperature=298.0,
        ...     pressure=101325.0,
        ... )
        >>> particle = strategy.step(
        ...     particle=particle,
        ...     temperature=298.0,
        ...     pressure=101325.0,
        ...     time_step=1.0,
        ... )
    """

    chamber_radius: float

    @validate_inputs(
        {
            "wall_eddy_diffusivity": "positive",
            "chamber_radius": "positive",
        }
    )
    def __init__(
        self,
        wall_eddy_diffusivity: float,
        chamber_radius: float,
        distribution_type: str = "discrete",
        *,
        shape_factor: ShapeFactor = 1.0,
        mobility_diameter: MassMobility | None = None,
    ) -> None:
        """Initialize spherical wall loss strategy.

        Args:
            wall_eddy_diffusivity: Wall eddy diffusivity [1/s].
            chamber_radius: Radius of the spherical chamber [m].
            mobility_diameter: CPU mass–mobility law for diffusion and
                settling. Requires unity shape factor.
            shape_factor: Settling drag ratio ≥ 1 at the volume-equivalent
                diameter. Use a scalar for resolved particles or a scalar
                or one value per bin for fixed grids.
            distribution_type: Distribution type ("discrete",
                "continuous_pdf", or "particle_resolved").
        """
        self._set_mobility(mobility_diameter)
        super().__init__(
            wall_eddy_diffusivity=wall_eddy_diffusivity,
            distribution_type=distribution_type,
            shape_factor=shape_factor,
        )
        self.chamber_radius = chamber_radius

    def _validate_configuration(self) -> None:
        super()._validate_configuration()
        _native._scalar(self.chamber_radius, "chamber_radius", positive=True)

    def loss_coefficient(
        self,
        particle: ParticleData,
        temperature: float,
        pressure: float,
    ) -> Union[float, NDArray[np.float64]]:
        """Return the spherical wall loss coefficient for the given state.

        The neutral strategy evaluates the first Debye function.
        The coupled strategy also reads the current particle charges and
        integrates the resultant drift over the sphere.

        Args:
            particle: Single-box particle data matching the distribution type.
                Coupled loss uses the signed charge number in each slot.
            temperature: Positive gas temperature [K].
            pressure: Positive gas pressure [Pa].

        Returns:
            Loss coefficients [s⁻¹] of shape (n_slots,).

        Raises:
            TypeError: If particle is not native ParticleData.
            ValueError: For invalid state, configuration or gas conditions.
        """
        return _native.coefficient(self, particle, temperature, pressure)

    @unqualified
    def loss_coefficient_for_particles(
        self,
        particle_radius: NDArray[np.float64],
        particle_density: NDArray[np.float64],
        temperature: float,
        pressure: float,
    ) -> NDArray[np.float64]:
        """Return the wall loss coefficient for given particle properties.

        This method is used for particle-resolved simulations where we
        need to calculate coefficients for a subset of active particles.

        Args:
            particle_radius: Particle radii [m].
            particle_density: Particle densities [kg/m^3].
            temperature: Gas temperature [K].
            pressure: Gas pressure [Pa].

        Returns:
            Wall loss coefficient [1/s] for each particle.
        """
        particle_radius, particle_density = self._transport_sphere(
            particle_radius, particle_density
        )
        coefficient = get_spherical_wall_loss_coefficient_via_system_state(
            shape_factor=self.shape_factor,
            wall_eddy_diffusivity=self.wall_eddy_diffusivity,
            particle_radius=particle_radius,
            particle_density=particle_density,
            temperature=temperature,
            pressure=pressure,
            chamber_radius=self.chamber_radius,
        )
        return np.asarray(coefficient)


class ChargedWallLossStrategy(WallLossStrategy):
    """Wall loss strategy with electrostatic effects.

    The image multiplier uses a particle-pair contact energy. Its validity
    for deposition is unestablished, especially at high charge or small
    radius. McMurry and Rader (1985), Eqs. (4)–(5), distinguish image
    attraction and field drift and omit image forces from their chamber
    calculation. Their results do not validate this multiplier.

    CPU evaluations warn when the enhanced diffusion-only film speed
    exceeds the incident flux per unit concentration of a Maxwellian.
    This diagnostic leaves the coefficient unchanged. Warp does not warn.

    Like Warp ``mode="charged"``, this adds signed no-slip Stokes drift to
    the image-enhanced neutral coefficient. At fixed temperature the drift
    is independent of pressure. Diffusion and settling still depend on
    pressure, so the total loss can change. Zero charge gives neutral loss.

    Omitting the Cunningham factor underestimates drift speed for a 100 nm
    diameter particle in air at 298.15 K by a factor of 2.90 at 101325 Pa
    and 22.6 at 10132.5 Pa. For slip-corrected drift, the coupled wall loss
    strategies use a uniform horizontal field and perfectly absorbing films.
    They exclude image forces and wall potential.

    References:
        McMurry, P. H., & Rader, D. J. (1985). Aerosol wall losses in
        electrically charged chambers. Aerosol Science and Technology, 4(3),
        249–268. https://doi.org/10.1080/02786828508959054
        Lai, A. C. K., & Nazaroff, W. W. (2000). Modeling indoor particle
        deposition from turbulent flow onto smooth surfaces. J. Aerosol Sci.,
        31(4), 463–476.
        Hinds, W. C. (1999). *Aerosol Technology*. Wiley.
    """

    chamber_geometry: str
    chamber_radius: Union[float, None]
    chamber_dimensions: Union[Tuple[float, float, float], None]
    wall_potential: float
    wall_electric_field: Union[float, Tuple[float, float, float]]

    @validate_inputs(
        {
            "wall_eddy_diffusivity": "positive",
            "wall_potential": "finite",
            "wall_electric_field": "finite",
            "chamber_radius": "positive",
            "chamber_dimensions": "positive",
        }
    )
    def __init__(
        self,
        wall_eddy_diffusivity: float,
        chamber_geometry: str,
        chamber_radius: Union[float, None] = None,
        chamber_dimensions: Union[Tuple[float, float, float], None] = None,
        wall_potential: float = 0.0,
        wall_electric_field: Union[float, Tuple[float, float, float]] = 0.0,
        distribution_type: str = "discrete",
        *,
        shape_factor: ShapeFactor = 1.0,
    ) -> None:
        """Initialize charged wall loss strategy.

        Args:
            wall_eddy_diffusivity: Wall eddy diffusivity [1/s].
            chamber_geometry: Geometry string ("spherical" or "rectangular").
            chamber_radius: Radius for spherical chambers [m].
            chamber_dimensions: Dimensions (length, width, height) for
                rectangular chambers [m].
            wall_potential: Wall potential [V]; zero keeps image-charge term.
            wall_electric_field: Scalar field [V/m] or three-vector whose
                magnitude is added to the potential-derived field. A scalar
                retains its sign.
            shape_factor: Settling drag ratio ≥ 1 at the volume-equivalent
                diameter. Use a scalar for resolved particles or a scalar
                or one value per bin for fixed grids.
            distribution_type: Distribution type.

        Raises:
            ValueError: If geometry is invalid or required geometry parameters
                are missing.
        """
        super().__init__(
            wall_eddy_diffusivity=wall_eddy_diffusivity,
            distribution_type=distribution_type,
            shape_factor=shape_factor,
        )
        geometry = chamber_geometry.lower()
        if geometry not in {"spherical", "rectangular"}:
            raise ValueError(
                "chamber_geometry must be 'spherical' or 'rectangular'."
            )
        if geometry == "spherical":
            if chamber_radius is None:
                raise ValueError("chamber_radius is required for spherical.")
            self.chamber_radius = float(chamber_radius)
            self.chamber_dimensions = None
        else:
            if chamber_dimensions is None:
                raise ValueError(
                    "chamber_dimensions are required for rectangular."
                )
            if len(chamber_dimensions) != 3:
                raise ValueError(
                    "chamber_dimensions must be length, width, height."
                )
            if any(dimension <= 0 for dimension in chamber_dimensions):
                raise ValueError("All chamber dimensions must be positive")
            self.chamber_dimensions = (
                float(chamber_dimensions[0]),
                float(chamber_dimensions[1]),
                float(chamber_dimensions[2]),
            )
            self.chamber_radius = None
        self.chamber_geometry = geometry
        self.wall_potential = float(wall_potential)
        self.wall_electric_field = wall_electric_field

    def _validate_configuration(self) -> None:
        super()._validate_configuration()
        if self.chamber_geometry == "spherical":
            _native._scalar(
                self.chamber_radius, "chamber_radius", positive=True
            )
        elif self.chamber_geometry == "rectangular":
            _validate_chamber_dimensions(self.chamber_dimensions)
        else:
            raise ValueError("unsupported wall-loss chamber_geometry")

        _native._scalar(self.wall_potential, "wall_potential")
        field = self.wall_electric_field
        if isinstance(field, (tuple, list, np.ndarray)):
            if np.ndim(field) != 1 or len(field) != 3:
                raise ValueError(
                    "wall_electric_field must be scalar or length three"
                )
            for component in field:
                _native._scalar(component, "wall_electric_field")
        else:
            _native._scalar(field, "wall_electric_field")

    @property
    def _geometry_scale(self) -> float:
        """Return characteristic geometry length for field scaling."""
        if self.chamber_geometry == "spherical" and self.chamber_radius:
            return self.chamber_radius
        if self.chamber_dimensions is not None:
            return float(np.min(self.chamber_dimensions))
        return 1.0

    @unqualified
    def _neutral_transport(
        self,
        particle_radius: NDArray[np.float64],
        particle_density: NDArray[np.float64],
        temperature: float,
        pressure: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return neutral loss [s⁻¹] and its Brownian diffusivity [m²/s]."""
        diffusion = get_diffusion_coefficient_via_system_state(
            particle_radius=particle_radius,
            temperature=temperature,
            pressure=pressure,
        )
        settling = get_particle_settling_velocity_via_system_state(
            shape_factor=self.shape_factor,
            particle_radius=particle_radius,
            particle_density=particle_density,
            temperature=temperature,
            pressure=pressure,
        )
        if self.chamber_geometry == "spherical":
            neutral = get_spherical_wall_loss_coefficient(
                self.wall_eddy_diffusivity,
                diffusion,
                settling,
                cast(float, self.chamber_radius),
            )
        else:
            neutral = get_rectangle_wall_loss_coefficient(
                self.wall_eddy_diffusivity,
                diffusion,
                settling,
                cast(Tuple[float, float, float], self.chamber_dimensions),
            )
        return np.asarray(neutral), np.asarray(diffusion)

    @unqualified
    def _electrostatic_factor(
        self,
        particle_radius: NDArray[np.float64],
        particle_charge: NDArray[np.float64],
        temperature: float,
    ) -> NDArray[np.float64]:
        """Return the heuristic image multiplier, including at zero field.

        Exponentiate the absolute self-pair contact energy in thermal units,
        capped at 50 for numerical reasons. Zero charge gives exactly one.

        Args:
            particle_radius: Particle radii in meters.
            particle_charge: Particle charge in elementary charges.
            temperature: Gas temperature in kelvin.

        Returns:
            Multiplicative electrostatic factor for the wall loss coefficient.
        """
        if not np.any(particle_charge):
            return np.ones_like(particle_radius, dtype=np.float64)
        radius = np.asarray(particle_radius)
        if radius.ndim == 0:
            # Preserve NumPy scalar overflow handling on the original charge.
            phi = np.asarray(
                _unobserved_potential(radius[()], particle_charge, temperature)
            )
        else:
            # Only self-pairs contribute. At separation 2r the contact energy
            # magnitude is z²e²/(8πεr), so no pair matrix is needed.
            charge = np.asarray(particle_charge)
            numerator = -1 * charge * charge * ELEMENTARY_CHARGE_VALUE**2
            denominator = 4 * np.pi * ELECTRIC_PERMITTIVITY * (radius + radius)
            phi = numerator / (denominator * BOLTZMANN_CONSTANT * temperature)
            # Keep the pair law's dtype promotion before exp. Even below the
            # image cap, float32 rounding can change the flux warning.
            phi = np.clip(phi, -200, np.finfo(np.float64).max)
        factor = np.exp(np.minimum(np.abs(phi), 50.0))
        return np.where(particle_charge == 0, 1.0, factor)

    def _resolve_electric_field(self) -> float:
        """Return resolved electric field magnitude in V/m.

        Combines the configured wall electric field (scalar or vector) with a
        geometry-scaled potential-derived field; returns zero when both are
        zero.

        Returns:
            Total electric field magnitude in volts per meter.
        """
        if isinstance(self.wall_electric_field, (tuple, list, np.ndarray)):
            magnitude = float(np.linalg.norm(self.wall_electric_field))
        else:
            magnitude = float(self.wall_electric_field)
        potential_field = 0.0
        if self.wall_potential != 0 and self._geometry_scale > 0:
            potential_field = self.wall_potential / self._geometry_scale
        return magnitude + potential_field

    def _drift_term(
        self,
        particle_radius: NDArray[np.float64],
        particle_charge: NDArray[np.float64],
        temperature: float,
        pressure: float,
    ) -> NDArray[np.float64]:
        """Compute electric-field drift contribution.

        Returns zero when charge is zero or when the resolved electric field
        is zero.

        Args:
            particle_radius: Particle radii in meters.
            particle_charge: Particle charge in elementary charges.
            temperature: Gas temperature in kelvin.
            pressure: Gas pressure in pascals.

        Returns:
            Additive drift term in 1/s for the wall loss coefficient.
        """
        del pressure  # pressure currently unused for drift approximation
        if not np.any(particle_charge):
            return np.zeros_like(particle_radius, dtype=np.float64)
        electric_field = self._resolve_electric_field()
        if electric_field == 0:
            return np.zeros_like(particle_radius, dtype=np.float64)
        viscosity = _unobserved_viscosity(temperature=temperature)
        diameter = 2.0 * np.clip(particle_radius, 1e-30, None)
        mobility = (
            np.abs(particle_charge)
            * ELEMENTARY_CHARGE_VALUE
            / (3.0 * np.pi * viscosity * diameter)
        )
        drift_velocity = mobility * electric_field * np.sign(particle_charge)
        drift_term = drift_velocity / max(self._geometry_scale, 1e-30)
        return np.nan_to_num(drift_term, nan=0.0)

    def _combine_coefficients(
        self,
        neutral: NDArray[np.float64],
        electrostatic_factor: NDArray[np.float64],
        drift_term: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Combine neutral, electrostatic, and drift contributions.

        Args:
            neutral: Neutral wall loss coefficient in 1/s.
            electrostatic_factor: Multiplicative factor from image charge.
            drift_term: Additive drift term in 1/s.

        Returns:
            Combined wall loss coefficient clipped to non-negative finite
            values.
        """
        combined = neutral * electrostatic_factor + drift_term
        return np.clip(
            np.nan_to_num(combined, nan=0.0),
            0.0,
            np.finfo(np.float64).max,
        )

    def loss_coefficient(
        self,
        particle: ParticleData,
        temperature: float,
        pressure: float,
    ) -> Union[float, NDArray[np.float64]]:
        """Compute charged wall loss coefficient from particle properties.

        Applies image-charge enhancement even when ``wall_potential`` is zero
        and computes drift from the applied and potential-derived fields.
        Zero charge gives the neutral coefficient. Particle-resolved active
        subsets are supported.

        Args:
            particle: Native particle data providing radius, density, and
                charge.
            temperature: Gas temperature in kelvin.
            pressure: Gas pressure in pascals.

        Returns:
            Wall loss coefficient in 1/s as a scalar or array.

        Warns:
            RuntimeWarning: If the image multiplier takes diffusion above
                the one-sided thermal flux benchmark.
        """
        return _native.coefficient(self, particle, temperature, pressure)

    def loss_coefficient_for_particles(
        self,
        particle_radius: NDArray[np.float64],
        particle_density: NDArray[np.float64],
        temperature: float,
        pressure: float,
    ) -> NDArray[np.float64]:
        """Compute charged wall loss coefficient for provided particle arrays.

        This charge-free interface assumes neutral particles. For charged
        material, use ``compute_coefficient_from_arrays`` with explicit charge
        arrays. No earlier particle evaluation supplies implicit charge state.

        Args:
            particle_radius: Particle radii in meters.
            particle_density: Particle densities in kg/m³.
            temperature: Gas temperature in kelvin.
            pressure: Gas pressure in pascals.

        Returns:
            Wall loss coefficient in 1/s for each particle.
        """
        return self.compute_coefficient_from_arrays(
            particle_radius,
            particle_density,
            np.zeros_like(particle_radius, dtype=np.float64),
            temperature,
            pressure,
        )

    def compute_coefficient_from_arrays(
        self,
        particle_radius: NDArray[np.float64],
        particle_density: NDArray[np.float64],
        particle_charge: NDArray[np.float64],
        temperature: float,
        pressure: float,
    ) -> NDArray[np.float64]:
        """Compute charged wall loss coefficient from explicit arrays.

        Public method for computing coefficients with explicit charge arrays,
        useful for rate helpers and direct calculations without cached state.

        A RuntimeWarning flags enhanced diffusion above the one-sided
        thermal flux benchmark, independently of settling and field drift.
        Smaller enhancements can also be physically inaccurate.

        Args:
            particle_radius: Particle radii in meters.
            particle_density: Particle densities in kg/m³.
            particle_charge: Particle charge in elementary charges.
            temperature: Gas temperature in kelvin.
            pressure: Gas pressure in pascals.

        Returns:
            Wall loss coefficient in 1/s for each particle.
        """
        neutral, diffusion = self._neutral_transport(
            particle_radius=particle_radius,
            particle_density=particle_density,
            temperature=temperature,
            pressure=pressure,
        )
        electrostatic_factor = self._electrostatic_factor(
            particle_radius=particle_radius,
            particle_charge=particle_charge,
            temperature=temperature,
        )
        # NumPy callbacks and warning handlers may run unrelated queries.
        with _isolated_arithmetic():
            if np.any(electrostatic_factor > 1):
                # Compare the diffusion-only film speed with the positive normal
                # moment of a Maxwellian. Neither settling nor applied drift is
                # part of this scale check. It does not cap the coefficient.
                mass = (
                    (4 * np.pi / 3)
                    * np.asarray(particle_radius, dtype=np.float64) ** 3
                    * particle_density
                )
                film = (
                    2 * np.sqrt(self.wall_eddy_diffusivity * diffusion) / np.pi
                )
                # Cross-multiply to avoid dividing by a zero-density bin.
                thermal = np.sqrt(
                    BOLTZMANN_CONSTANT * temperature / (2 * np.pi)
                )
                if np.any(
                    (electrostatic_factor > 1)
                    & (film * electrostatic_factor * np.sqrt(mass) > thermal)
                ):
                    warnings.warn(
                        "Charged wall loss image multiplier raises the "
                        "diffusion estimate above the one-sided thermal "
                        "flux. The multiplier is unvalidated in this regime. "
                        "Check the wall model before interpreting the "
                        "returned loss.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        drift_term = self._drift_term(
            particle_radius=particle_radius,
            particle_charge=particle_charge,
            temperature=temperature,
            pressure=pressure,
        )
        return self._combine_coefficients(
            neutral=neutral,
            electrostatic_factor=electrostatic_factor,
            drift_term=drift_term,
        )

    def step(
        self,
        particle: ParticleData,
        temperature: float,
        pressure: float,
        time_step: float,
    ) -> ParticleData:
        """Advance particle-resolved concentration with charged wall loss.

        Computes survival probabilities using neutral, image-charge, and
        optional drift contributions. Clamps probabilities to [0, 1] and
        updates particle concentrations and distributions.

        Args:
            particle: Native particle data to update.
            temperature: Gas temperature in kelvin.
            pressure: Gas pressure in pascals.
            time_step: Time step in seconds.

        Returns:
            Updated native particle data.
        """
        return _native.step(self, particle, temperature, pressure, time_step)


class RectangularWallLossStrategy(WallLossStrategy):
    """Wall loss strategy for rectangular (box) chambers.

    Calculates particle wall deposition in rectangular chamber geometry
    using turbulent diffusion and gravitational settling. Supports
    discrete, continuous PDF, and particle-resolved distributions.

    Attributes:
        wall_eddy_diffusivity: Wall eddy diffusivity [1/s].
        chamber_dimensions: Chamber dimensions (length, width, height) [m].
        distribution_type: Distribution type ("discrete",
            "continuous_pdf", or "particle_resolved").

    Examples:
        >>> import particula as par
        >>> particle = par.particles.create_lognormal_binned_particle_data(
        ...     distribution_type="discrete",
        ... )
        >>> strategy = par.dynamics.RectangularWallLossStrategy(
        ...     wall_eddy_diffusivity=0.001,
        ...     chamber_dimensions=(1.0, 0.5, 0.5),
        ...     distribution_type="discrete",
        ... )
        >>> rate = strategy.rate(
        ...     particle=particle,
        ...     temperature=298.0,
        ...     pressure=101325.0,
        ... )
        >>> _ = strategy.step(
        ...     particle=particle,
        ...     temperature=298.0,
        ...     pressure=101325.0,
        ...     time_step=0.1,
        ... )

    References:
        Crump, J. G., & Seinfeld, J. H. (1981). Turbulent deposition and
        gravitational sedimentation of an aerosol in a vessel of arbitrary
        shape. Journal of Aerosol Science, 12(5), 405–415.
        McMurry, P. H., & Rader, D. J. (1985). Aerosol wall losses in
        electrically charged chambers. Aerosol Science and Technology, 4(3),
        249–268.
    """

    chamber_dimensions: Tuple[float, float, float]

    @validate_inputs({"wall_eddy_diffusivity": "positive"})
    def __init__(
        self,
        wall_eddy_diffusivity: float,
        chamber_dimensions: Tuple[float, float, float],
        distribution_type: str = "discrete",
        *,
        shape_factor: ShapeFactor = 1.0,
        mobility_diameter: MassMobility | None = None,
    ) -> None:
        """Initialize rectangular wall loss strategy.

        Args:
            wall_eddy_diffusivity: Wall eddy diffusivity [1/s].
            chamber_dimensions: Chamber dimensions (length, width, height)
                in meters. All must be positive.
            mobility_diameter: CPU mass–mobility law for diffusion and
                settling. Requires unity shape factor.
            shape_factor: Settling drag ratio ≥ 1 at the volume-equivalent
                diameter. Use a scalar for resolved particles or a scalar
                or one value per bin for fixed grids.
            distribution_type: Distribution type ("discrete",
                "continuous_pdf", or "particle_resolved").

        Raises:
            ValueError: If ``chamber_dimensions`` does not contain exactly
                three positive values.
            ValueError: If ``distribution_type`` is not supported.
        """
        self._set_mobility(mobility_diameter)
        super().__init__(
            wall_eddy_diffusivity=wall_eddy_diffusivity,
            distribution_type=distribution_type,
            shape_factor=shape_factor,
        )
        if len(chamber_dimensions) != 3:
            raise ValueError(
                "chamber_dimensions must be a tuple of length, width, height"
            )
        if any(dimension <= 0 for dimension in chamber_dimensions):
            raise ValueError("All chamber dimensions must be positive")
        self.chamber_dimensions = (
            float(chamber_dimensions[0]),
            float(chamber_dimensions[1]),
            float(chamber_dimensions[2]),
        )

    def _validate_configuration(self) -> None:
        super()._validate_configuration()
        _validate_chamber_dimensions(self.chamber_dimensions)

    def loss_coefficient(
        self,
        particle: ParticleData,
        temperature: float,
        pressure: float,
    ) -> Union[float, NDArray[np.float64]]:
        """Return the rectangular wall loss coefficient for the state.

        Args:
            particle: Single-box particle data matching the distribution type.
                Coupled loss uses the signed charge number in each slot.
            temperature: Positive gas temperature [K].
            pressure: Positive gas pressure [Pa].

        Returns:
            Loss coefficients [s⁻¹] of shape (n_slots,).

        Raises:
            TypeError: If particle is not native ParticleData.
            ValueError: For invalid state, configuration or gas conditions.
        """
        return _native.coefficient(self, particle, temperature, pressure)

    @unqualified
    def loss_coefficient_for_particles(
        self,
        particle_radius: NDArray[np.float64],
        particle_density: NDArray[np.float64],
        temperature: float,
        pressure: float,
    ) -> NDArray[np.float64]:
        """Return wall loss coefficient for provided particle properties.

        This charge-free interface assumes neutral particles. Use
        compute_coefficient_from_arrays on the coupled strategy to supply
        signed charge numbers.

        Args:
            particle_radius: Particle radii [m].
            particle_density: Particle densities [kg/m^3].
            temperature: Gas temperature [K].
            pressure: Gas pressure [Pa].

        Returns:
            Wall loss coefficient [1/s] for each particle.
        """
        particle_radius, particle_density = self._transport_sphere(
            particle_radius, particle_density
        )
        coefficient = get_rectangle_wall_loss_coefficient_via_system_state(
            shape_factor=self.shape_factor,
            wall_eddy_diffusivity=self.wall_eddy_diffusivity,
            particle_radius=particle_radius,
            particle_density=particle_density,
            temperature=temperature,
            pressure=pressure,
            chamber_dimensions=self.chamber_dimensions,
        )
        return np.asarray(coefficient)


class _CoupledFilm(WallLossStrategy):
    """Common charge-aware transport for a uniform horizontal field."""

    field_axis: str
    wall_electric_field: float

    @abstractmethod
    def _integrate_films(self, diffusion, settling, speed, drift):
        """Integrate the normal flux over the specific chamber surface."""

    def _validate_configuration(self) -> None:
        super()._validate_configuration()
        if not isinstance(self.field_axis, str) or self.field_axis not in (
            "x",
            "y",
        ):
            raise ValueError("field_axis must be 'x' or 'y'")
        _native._scalar(self.wall_electric_field, "wall_electric_field")

    @unqualified
    def compute_coefficient_from_arrays(
        self,
        particle_radius: NDArray[np.float64],
        particle_density: NDArray[np.float64],
        particle_charge: NDArray[np.float64],
        temperature: float,
        pressure: float,
    ) -> NDArray[np.float64]:
        """Return the whole-chamber loss coefficient [s⁻¹] for each particle.

        Args:
            particle_radius: Positive radii [m], shape (n,).
            particle_density: Positive material densities [kg/m³], shape (n,).
            particle_charge: Signed elementary charges per particle, shape (n,).
            temperature: Positive gas temperature [K].
            pressure: Positive gas pressure [Pa].

        Returns:
            Loss coefficients [s⁻¹] of shape (n,). Reversing charge exchanges
            the collecting and opposing surfaces and preserves total loss.

        Raises:
            ValueError: For invalid inputs or unrepresentable transport.
        """
        self._validate_configuration()
        _native._scalar(temperature, "temperature", positive=True)
        _native._scalar(pressure, "pressure", positive=True)
        radius = np.asarray(particle_radius)
        density = np.asarray(particle_density)
        charge = np.asarray(particle_charge)
        if radius.ndim != 1 or not (
            radius.shape == density.shape == charge.shape
        ):
            raise ValueError(
                "radius, density and charge must be matching vectors"
            )
        for values in (radius, density, charge):
            if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
                raise ValueError("wall-loss inputs must be finite real vectors")

        if np.any(radius <= 0) or np.any(density <= 0):
            raise ValueError("radius and density must be positive")
        radius = radius.astype(np.float64, copy=False)
        density = density.astype(np.float64, copy=False)
        charge = charge.astype(np.float64, copy=False)
        diffusion = get_diffusion_coefficient_via_system_state(
            particle_radius=radius, temperature=temperature, pressure=pressure
        )
        settling = get_particle_settling_velocity_via_system_state(
            shape_factor=self.shape_factor,
            particle_radius=radius,
            particle_density=density,
            temperature=temperature,
            pressure=pressure,
        )
        # Einstein relation uses the same slip-corrected mechanical mobility
        # as Brownian transport, including its pressure dependence.
        mobility = diffusion / (BOLTZMANN_CONSTANT * temperature)
        with np.errstate(over="ignore", invalid="ignore"):
            drift = (
                charge
                * ELEMENTARY_CHARGE_VALUE
                * mobility
                * self.wall_electric_field
            )
            speed = 2 * np.sqrt(self.wall_eddy_diffusivity * diffusion) / np.pi
        if not np.all(np.isfinite(drift) & np.isfinite(speed) & (speed > 0)):
            raise ValueError("wall transport velocities must be representable")
        coefficient = self._integrate_films(diffusion, settling, speed, drift)
        if not np.isfinite(coefficient).all():
            raise ValueError("wall loss coefficient must be finite")
        return np.asarray(coefficient)


class CoupledRectangularWallLossStrategy(
    _CoupledFilm, RectangularWallLossStrategy
):
    """Couple diffusion and electric drift across one vertical wall pair.

    The field is uniform and the two absorbing films are identical. Particle
    charge is signed in elementary charges. There is no image force or wall
    potential. The other four faces retain the neutral rectangular law.
    See Crump and Seinfeld (1981), doi:10.1016/0021-8502(81)90036-7, for
    neutral transport and the process guide for the two-film derivation.
    """

    def __init__(
        self,
        wall_eddy_diffusivity: float,
        chamber_dimensions: tuple[float, float, float],
        *,
        field_axis: str,
        wall_electric_field: float,
        distribution_type: str = "discrete",
        shape_factor: ShapeFactor = 1.0,
    ) -> None:
        """Configure a signed, uniform field normal to opposing side walls.

        Args:
            wall_eddy_diffusivity: Positive near-wall eddy coefficient [s⁻¹].
            chamber_dimensions: Positive length, width and height [m].
            field_axis: "x" along length or "y" along width.
            wall_electric_field: Signed field along that axis [V/m].
            shape_factor: Settling drag ratio ≥ 1 at the volume-equivalent
                diameter. Use a scalar for resolved particles or a scalar
                or one value per bin for fixed grids.
            distribution_type: Native discrete, continuous_pdf or
                particle_resolved population.

        Raises:
            ValueError: For invalid geometry, field, mixing or representation.
        """
        _validate_chamber_dimensions(chamber_dimensions)
        super().__init__(
            wall_eddy_diffusivity,
            chamber_dimensions,
            distribution_type,
            shape_factor=shape_factor,
        )
        self.field_axis = field_axis
        self.wall_electric_field = wall_electric_field
        self._validate_configuration()

    def _integrate_films(self, diffusion, settling, speed, drift):
        """Replace the neutral loss on the field-aligned wall pair [s⁻¹]."""
        neutral = get_rectangle_wall_loss_coefficient(
            self.wall_eddy_diffusivity,
            diffusion,
            settling,
            self.chamber_dimensions,
        )
        low, high = _absorbing_face_velocities(speed, drift)
        spacing = self.chamber_dimensions[0 if self.field_axis == "x" else 1]
        # Replace exactly one pair. At zero drift the correction is exactly 0.
        return neutral + (low + high - 2 * speed) / spacing


class CylindricalWallLossStrategy(WallLossStrategy):
    """Model neutral deposition in a closed, upright circular cylinder.

    Args:
        wall_eddy_diffusivity: Coefficient of near-wall eddy diffusion [s^-1].
        chamber_radius: Internal cylinder radius [m].
        chamber_height: Internal cylinder height [m].
        distribution_type: Particle distribution used by the strategy.
    """

    def __init__(
        self,
        wall_eddy_diffusivity: float,
        chamber_radius: float,
        chamber_height: float,
        distribution_type: str = "discrete",
        *,
        shape_factor: ShapeFactor = 1.0,
        mobility_diameter: MassMobility | None = None,
    ) -> None:
        """Initialize the upright cylinder with dimensions in metres.

        Use a scalar settling shape factor ≥ 1 for resolved particles.
        Fixed bins also accept one drag ratio per volume-equivalent radius.
        Optional mobility_diameter sets diffusion and settling from a CPU
        mass–mobility law and requires unity shape factor.
        """
        self._set_mobility(mobility_diameter)
        super().__init__(
            wall_eddy_diffusivity, distribution_type, shape_factor=shape_factor
        )
        self.chamber_radius = chamber_radius
        self.chamber_height = chamber_height
        self._validate_configuration()

    def _validate_configuration(self) -> None:
        super()._validate_configuration()
        _native._scalar(self.chamber_radius, "chamber_radius", positive=True)
        _native._scalar(self.chamber_height, "chamber_height", positive=True)

    def loss_coefficient(
        self, particle: ParticleData, temperature: float, pressure: float
    ) -> NDArray[np.float64]:
        """Return the cylindrical loss coefficient for each native slot.

        Args:
            particle: Single-box particle data matching the distribution type.
                Coupled loss uses the signed charge number in each slot.
            temperature: Positive gas temperature [K].
            pressure: Positive gas pressure [Pa].

        Returns:
            Loss coefficients [s⁻¹] of shape (n_slots,).

        Raises:
            TypeError: If particle is not native ParticleData.
            ValueError: For invalid state, configuration or gas conditions.
        """
        return _native.coefficient(self, particle, temperature, pressure)

    @unqualified
    def loss_coefficient_for_particles(
        self,
        particle_radius: NDArray[np.float64],
        particle_density: NDArray[np.float64],
        temperature: float,
        pressure: float,
    ) -> NDArray[np.float64]:
        """Return neutral cylindrical loss coefficients for particle arrays.

        Args:
            particle_radius: Positive particle radii [m].
            particle_density: Positive material densities [kg/m³].
            temperature: Positive gas temperature [K].
            pressure: Positive gas pressure [Pa].

        Returns:
            Loss coefficients [s⁻¹] broadcast over the particle inputs.
        """
        particle_radius, particle_density = self._transport_sphere(
            particle_radius, particle_density
        )
        diffusion = get_diffusion_coefficient_via_system_state(
            particle_radius=particle_radius,
            temperature=temperature,
            pressure=pressure,
        )
        settling = get_particle_settling_velocity_via_system_state(
            shape_factor=self.shape_factor,
            particle_radius=particle_radius,
            particle_density=particle_density,
            temperature=temperature,
            pressure=pressure,
        )
        return np.asarray(
            get_cylindrical_wall_loss_coefficient(
                self.wall_eddy_diffusivity,
                diffusion,
                settling,
                self.chamber_radius,
                self.chamber_height,
            )
        )


class CoupledSphericalWallLossStrategy(_CoupledFilm, SphericalWallLossStrategy):
    """Integrate the resultant of horizontal drift and settling on a sphere.

    The uniform field is projected onto the local outward normal. Rotational
    symmetry permits the same surface average for either horizontal axis.
    At zero charge, this surface integral is equivalent to the neutral
    strategy's first Debye function formulation.
    Image forces and wall potential are excluded.
    """

    def __init__(
        self,
        wall_eddy_diffusivity: float,
        chamber_radius: float,
        *,
        field_axis: str,
        wall_electric_field: float,
        distribution_type: str = "discrete",
        shape_factor: ShapeFactor = 1.0,
    ) -> None:
        """Configure a sphere in a uniform horizontal field.

        Args:
            wall_eddy_diffusivity: Positive near-wall eddy coefficient [s⁻¹].
            chamber_radius: Positive internal radius [m].
            field_axis: Horizontal axis, "x" or "y".
            wall_electric_field: Finite signed field along that axis [V/m].
            shape_factor: Settling drag ratio ≥ 1 at the volume-equivalent
                diameter. Use a scalar for resolved particles or a scalar
                or one value per bin for fixed grids.
            distribution_type: Native discrete, continuous_pdf or
                particle_resolved population.

        Raises:
            ValueError: For invalid geometry, field, mixing or representation.
        """
        self.field_axis = field_axis
        self.wall_electric_field = wall_electric_field
        super().__init__(
            wall_eddy_diffusivity,
            chamber_radius,
            distribution_type,
            shape_factor=shape_factor,
        )
        self._validate_configuration()

    def _integrate_films(self, diffusion, settling, speed, drift):
        """Integrate the combined drift over all surface normals [s⁻¹]."""
        resultant = np.hypot(settling, drift)
        return (
            3
            * _curved_film_speed(speed, resultant, cylinder=False)
            / self.chamber_radius
        )

    def loss_coefficient_for_particles(
        self,
        particle_radius: NDArray[np.float64],
        particle_density: NDArray[np.float64],
        temperature: float,
        pressure: float,
    ) -> NDArray[np.float64]:
        """Evaluate the full spherical surface integral for neutral particles.

        Use compute_coefficient_from_arrays to supply signed charge numbers.

        Args:
            particle_radius: Positive particle radii [m], shape (n,).
            particle_density: Positive material densities [kg/m³], shape (n,).
            temperature: Positive gas temperature [K].
            pressure: Positive gas pressure [Pa].

        Returns:
            Loss coefficients [s⁻¹] of shape (n,).

        Raises:
            ValueError: For invalid inputs or unrepresentable transport.
        """
        return self.compute_coefficient_from_arrays(
            particle_radius,
            particle_density,
            np.zeros_like(particle_radius),
            temperature,
            pressure,
        )


class CoupledCylindricalWallLossStrategy(
    _CoupledFilm, CylindricalWallLossStrategy
):
    """Average horizontal electric drift around an upright circular cylinder.

    The field has no normal component on the absorbing floor and ceiling.
    Only the side wall responds to the field. Both horizontal axes give the
    same integrated loss. Image forces and wall potential are excluded.
    """

    def __init__(
        self,
        wall_eddy_diffusivity: float,
        chamber_radius: float,
        chamber_height: float,
        *,
        field_axis: str,
        wall_electric_field: float,
        distribution_type: str = "discrete",
        shape_factor: ShapeFactor = 1.0,
    ) -> None:
        """Configure a closed upright cylinder in a uniform horizontal field.

        Args:
            wall_eddy_diffusivity: Positive near-wall eddy coefficient [s⁻¹].
            chamber_radius: Positive internal radius [m].
            chamber_height: Positive internal height [m].
            field_axis: Horizontal axis, "x" or "y".
            wall_electric_field: Finite signed field along that axis [V/m].
            shape_factor: Settling drag ratio ≥ 1 at the volume-equivalent
                diameter. Use a scalar for resolved particles or a scalar
                or one value per bin for fixed grids.
            distribution_type: Native discrete, continuous_pdf or
                particle_resolved population.

        Raises:
            ValueError: For invalid geometry, field, mixing or representation.
        """
        self.field_axis = field_axis
        self.wall_electric_field = wall_electric_field
        super().__init__(
            wall_eddy_diffusivity,
            chamber_radius,
            chamber_height,
            distribution_type,
            shape_factor=shape_factor,
        )

    def _integrate_films(self, diffusion, settling, speed, drift):
        """Replace the side-wall flux and retain neutral cap loss [s⁻¹]."""
        neutral = get_cylindrical_wall_loss_coefficient(
            self.wall_eddy_diffusivity,
            diffusion,
            settling,
            self.chamber_radius,
            self.chamber_height,
        )
        side = _curved_film_speed(speed, drift, cylinder=True)
        return neutral + 2 * (side - speed) / self.chamber_radius
