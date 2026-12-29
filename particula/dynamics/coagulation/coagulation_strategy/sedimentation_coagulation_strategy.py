"""Sedimentation coagulation strategies for aerosols.

Provides a sedimentation-based collision kernel following Seinfeld & Pandis
(2016). Implements a strategy class for gravitational-settling-driven
particle collisions.
"""

import logging
from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula.dynamics._settling import SettlingShape
from particula.particles.particle_data import ParticleData
from particula.particles.properties.settling_velocity import ShapeFactor

from ..sedimentation_kernel import (
    CollisionEfficiency,
    _normalize_efficiency,
    _validate_settling_model,
)
from ..sedimentation_kernel import (
    get_sedimentation_kernel_sp2016_via_system_state as get_kernel_sp2016,
)
from ._native_validation import native_kernel
from .coagulation_strategy_abc import (
    CoagulationStrategyABC,
    _get_mean_effective_density,
    _get_radius,
)

logger = logging.getLogger("particula")


class SedimentationCoagulationStrategy(SettlingShape, CoagulationStrategyABC):
    """Compute collisions from differential settling and pair efficiency.

    Both laws use the arithmetic mean effective density of positive-mass
    particles, independent of population counts. The default slip-corrected
    Stokes law neglects buoyancy. The CPU drag option uses a sphere drag law
    and ideal dry-air density for buoyancy and Reynolds number. Prepared
    Warp supports spherical Stokes settling with no supplied efficiency.

    Attributes:
        distribution_type: Particle representation for this strategy.
        settling_model: "stokes" (default) or "drag". CPU checkpoints
            require the same law on resume.
        shape_factor: Drag multiplier for settling at equal volume.
        collision_efficiency: Optional constant or radius-pair function.
            CPU checkpoints support constants only.

    Examples:
        ```py
        import particula as par
        strategy = par.dynamics.SedimentationCoagulationStrategy(
            "discrete", settling_model="drag"
        )
        ```

    References:
        - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric Chemistry and
          Physics, Chapter 13, Equation 13A.4, Wiley.
    """

    def __init__(
        self,
        distribution_type: str,
        *,
        settling_model: str = "stokes",
        shape_factor: ShapeFactor = 1.0,
        collision_efficiency: CollisionEfficiency | None = None,
    ):
        """Initialize the sedimentation coagulation strategy.

        Args:
            distribution_type: Type of particle distribution ("discrete",
                "continuous_pdf", or "particle_resolved").
            settling_model: "stokes" (default) or "drag" for particles
                with mean effective density greater than air density.
            shape_factor: Drag ratio ≥ 1 at the volume-equivalent diameter.
                Scalar or one per fixed bin. Resolved particles need a scalar.
            collision_efficiency: Dimensionless constant or deterministic
                function of (smaller radius, larger radius) in metres with
                finite nonnegative values. None uses unit efficiency.

        Raises:
            ValueError: Invalid distribution, settling law or constant.
        """
        super().__init__(distribution_type=distribution_type)
        _validate_settling_model(settling_model)
        self.settling_model = settling_model
        self.shape_factor = shape_factor
        self.collision_efficiency = collision_efficiency

    @property
    def collision_efficiency(self) -> CollisionEfficiency | None:
        """Return the configured collision efficiency or radius-pair law."""
        return self._collision_efficiency

    @collision_efficiency.setter
    def collision_efficiency(self, value: CollisionEfficiency | None) -> None:
        self._collision_efficiency = _normalize_efficiency(value)

    def dimensionless_kernel(
        self,
        diffusive_knudsen: NDArray[np.float64],
        coulomb_potential_ratio: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Raise NotImplementedError for dimensionless kernel in sedimentation
        strategy.

        This method is not applicable to sedimentation-based collisions.

        Args:
            diffusive_knudsen: The diffusive Knudsen number [dimensionless].
            coulomb_potential_ratio: The Coulomb potential ratio
                [dimensionless].

        Raises:
            NotImplementedError: Always raised for this strategy.
        """
        message = (
            "Dimensionless kernel not implemented in sedimentation "
            + "coagulation strategy."
        )
        logger.error(message)
        raise NotImplementedError(message)

    @native_kernel
    def kernel(
        self,
        particle: ParticleData,
        temperature: float,
        pressure: float,
    ) -> Union[float, NDArray[np.float64]]:
        """Compute the sedimentation coagulation kernel [m^3/s].

        Uses the Seinfeld & Pandis (2016) sedimentation kernel via
        `get_sedimentation_kernel_sp2016_via_system_state`.

        Args:
            particle: Particle data providing particle radius
                and density.
            temperature: The system temperature [K].
            pressure: The system pressure [Pa].

        Returns:
            The sedimentation coagulation kernel.

        Examples:
            ```py
            k_values = strategy.kernel(
                particle_data, temperature=298.15, pressure=101325
            )
            # k_values may be a single float or an array
            ```
        """
        efficiency = self.collision_efficiency
        return get_kernel_sp2016(
            particle_radius=_get_radius(particle),
            particle_density=np.full_like(
                _get_radius(particle), _get_mean_effective_density(particle)
            ),
            temperature=temperature,
            pressure=pressure,
            calculate_collision_efficiency=efficiency is not None,
            collision_efficiency=efficiency,
            settling_model=self.settling_model,
            shape_factor=self.shape_factor,
        )
