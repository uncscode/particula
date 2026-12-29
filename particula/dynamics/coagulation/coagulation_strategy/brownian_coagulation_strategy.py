"""Brownian coagulation strategy class."""

import logging
from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import current_witness, strategy_query
from particula.dynamics.coagulation.brownian_kernel import (
    get_brownian_kernel_via_system_state,
)
from particula.dynamics.mass_mobility import MassMobility, MobilityStrategy
from particula.particles.particle_data import ParticleData

from ._native_validation import native_kernel
from .coagulation_strategy_abc import (
    CoagulationStrategyABC,
    _get_mass,
    _get_radius,
)

logger = logging.getLogger("particula")


class BrownianCoagulationStrategy(MobilityStrategy, CoagulationStrategyABC):
    """Discrete Brownian coagulation strategy class for aerosol simulations.

    This class implements methods defined in CoagulationStrategyABC
    to simulate Brownian coagulation in particle populations. It calculates
    coagulation rates via a Brownian kernel that depends on properties such
    as temperature, pressure, and particle radius.

    Attributes:
        distribution_type: Defines how particles are represented
            (e.g., "discrete", "continuous_pdf", or "particle_resolved").

    Methods:
    - kernel : Calculate the Brownian coagulation kernel (dimensioned).
    - loss_rate : Calculate the coagulation loss rate (not shown here).
    - gain_rate : Calculate the coagulation gain rate (not shown here).
    - net_rate : Calculate the net coagulation rate (not shown here).
    - dimensionless_kernel : Not implemented, raises NotImplementedError.
    - step : Perform a single step of coagulation.
    - diffusive_knudsen : Calculate the diffusive Knudsen number.
    - coulomb_potential_ratio : Compute Coulomb potential ratio.
    - friction_factor : Compute the effective friction factor.

    Examples:
        ```py title="Example Usage of BrownianCoagulationStrategy"
        import particula as par
        brownian_strat = par.dynamics.BrownianCoagulationStrategy(
            distribution_type="discrete"
        )
        particle_data = par.particles.create_lognormal_binned_particle_data(
            distribution_type="discrete"
        )
        kernel_values = brownian_strat.kernel(
            particle_data, temperature=298, pressure=101325
        )
        ```

    References:
        - `get_brownian_kernel_via_system_state`
        - Jacobson et al. (1994), §3.3, Eqs. (17), (20)–(22),
          doi:10.1016/1352-2310(94)90280-1.
    """

    def __init__(
        self,
        distribution_type: str,
        *,
        mobility_diameter: MassMobility | None = None,
    ):
        """Initialize the BrownianCoagulationStrategy.

        Args:
            distribution_type: String specifying the distribution type
                (e.g., "discrete", "continuous_pdf", "particle_resolved").
            mobility_diameter: Optional CPU mass–mobility law. Its radius
                sets both slip drag and the assumed collision radius.
                With this law, diffusive_knudsen reports neutral transport
                even for charged rows. Omitting it preserves the original
                spherical diagnostics including the Coulomb correction.
        """
        super().__init__(distribution_type=distribution_type)
        self._set_mobility(mobility_diameter)

    def _transport_radius(self, particle: ParticleData) -> NDArray[np.float64]:
        """Use the kernel's mobility sphere for drag and pair diagnostics."""
        relation = self.mobility_diameter
        if relation is None:
            return _get_radius(particle)
        return relation.radius(_get_mass(particle))

    def _diffusive_potential_ratio(
        self, particle: ParticleData, temperature: float
    ) -> float | NDArray[np.float64]:
        """Keep neutral aggregate contact independent of material charge."""
        if self.mobility_diameter is not None:
            return 0.0
        return super()._diffusive_potential_ratio(particle, temperature)

    def dimensionless_kernel(
        self,
        diffusive_knudsen: NDArray[np.float64],
        coulomb_potential_ratio: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Not implemented for BrownianCoagulationStrategy.

        This method raises NotImplementedError since dimensionless
        Brownian kernels are not defined here.

        Args:
            diffusive_knudsen: Knudsen number array (unused).
            coulomb_potential_ratio: Coulomb ratio array (unused).

        Raises:
            NotImplementedError: Always, as no dimensionless kernel is
                provided.
        """
        message = (
            "Dimensionless kernel not implemented in simple "
            + "coagulation strategy."
        )
        logger.error(message)
        raise NotImplementedError(message)

    @strategy_query
    @native_kernel
    def kernel(
        self,
        particle: ParticleData,
        temperature: float,
        pressure: float,
        *,
        algorithm_mode: str = "optimized",
    ) -> Union[float, NDArray[np.float64]]:
        """Calculate the dimensioned Brownian coagulation kernel.

        Leverages the `get_brownian_kernel_via_system_state` function to
        compute the kernel, which accounts for particle size, temperature,
        and pressure. The kernel typically has units of volume per time.

        Args:
            particle: Particle data containing the distribution
                and density or mass data needed for the kernel calculation.
            temperature: System temperature in Kelvin.
            pressure: System pressure in Pascals.
            algorithm_mode: Implementation mode: ``"optimized"`` (default) or
                ``"reference"``.

        Returns:
            Brownian coagulation kernel values. Shape depends on the
                underlying distribution.

        Examples:
            ```py
            kernel_matrix = brownian_strat.kernel(particle_rep, 300, 101325)
            ```
        """
        law = _material_kernel
        system_kernel = get_brownian_kernel_via_system_state
        result = law(
            self,
            particle,
            temperature,
            pressure,
            algorithm_mode=algorithm_mode,
            system_kernel=system_kernel,
        )
        witness = current_witness()
        if witness is not None:
            witness.material(law, system_kernel, result)
        return result


def _material_kernel(
    self,
    particle,
    temperature,
    pressure,
    *,
    algorithm_mode="optimized",
    system_kernel,
):
    """Apply the supplied system kernel to the admitted material rows."""
    mass = _get_mass(particle)
    relation = self.mobility_diameter
    return system_kernel(
        particle_radius=(
            _get_radius(particle) if relation is None else relation.radius(mass)
        ),
        particle_mass=mass,
        temperature=temperature,
        pressure=pressure,
        algorithm_mode=algorithm_mode,
    )


# Raw identities for configuration inspection without descriptor execution.
_NATIVE_RATE_HOOKS = {
    name: getattr(CoagulationStrategyABC, name)
    for name in ("step", "net_rate", "gain_rate", "loss_rate")
}
_NATIVE_KERNEL = BrownianCoagulationStrategy.kernel
_NATIVE_LAW = vars(_NATIVE_KERNEL)["_coagulation_material_kernel"]

_NATIVE_SYSTEM_KERNEL = get_brownian_kernel_via_system_state
_NATIVE_MATERIAL = _material_kernel
