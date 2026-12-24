"""Charged particle coagulation strategy."""

import logging
from collections.abc import Callable
from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula import gas, particles
from particula._citation_guard import current_witness, strategy_query
from particula.dynamics.coagulation import charged_dimensional_kernel as laws
from particula.dynamics.coagulation import charged_dimensionless_kernel
from particula.dynamics.coagulation._optimized_cpu import (
    MODEL_CHAHL_2019,
    MODEL_DYACHKOV_2007,
    MODEL_GATTI_2008,
    MODEL_GOPALAKRISHNAN_2012,
    MODEL_HARD_SPHERE,
    charged_kernel_matrix_optimized,
    validate_algorithm_mode,
)
from particula.dynamics.coagulation.charged_kernel_strategy import (
    ChargedKernelStrategyABC,
    CoulombDyachkov2007KernelStrategy,
    CoulombGatti2008KernelStrategy,
    CoulombGopalakrishnan2012KernelStrategy,
    CoulumbChahl2019KernelStrategy,
    HardSphereKernelStrategy,
)
from particula.particles.particle_data import ParticleData
from particula.util.reduced_quantity import get_reduced_self_broadcast

from ._native_validation import native_kernel
from .coagulation_strategy_abc import (
    CoagulationStrategyABC,
    _get_charge,
    _get_mass,
    _get_radius,
)

logger = logging.getLogger("particula")

# Matrix and direct pair evaluation must select the same collision law.
_SystemKernel = Callable[..., NDArray[np.float64]]
_CHARGED_MODELS: dict[
    type[ChargedKernelStrategyABC], tuple[int, _SystemKernel]
] = {
    HardSphereKernelStrategy: (
        MODEL_HARD_SPHERE,
        laws.get_hard_sphere_kernel_via_system_state,
    ),
    CoulombDyachkov2007KernelStrategy: (
        MODEL_DYACHKOV_2007,
        laws.get_coulomb_kernel_dyachkov2007_via_system_state,
    ),
    CoulombGatti2008KernelStrategy: (
        MODEL_GATTI_2008,
        laws.get_coulomb_kernel_gatti2008_via_system_state,
    ),
    CoulombGopalakrishnan2012KernelStrategy: (
        MODEL_GOPALAKRISHNAN_2012,
        laws.get_coulomb_kernel_gopalakrishnan2012_via_system_state,
    ),
    CoulumbChahl2019KernelStrategy: (
        MODEL_CHAHL_2019,
        laws.get_coulomb_kernel_chahl2019_via_system_state,
    ),
}
_CHARGED_MODEL_IDS = {
    cls: model_id for cls, (model_id, _) in _CHARGED_MODELS.items()
}


def _direct_charged_model(
    kernel_type: type,
) -> tuple[int | None, _SystemKernel] | None:
    """Resolve the current pair law, reserving optimized IDs for built-ins."""
    model = _CHARGED_MODELS.get(kernel_type)
    if model is None:
        return None
    model_id, original = model
    # A replacement law may implement different physics and need not accept
    # algorithm_mode. Only the original can use the optimized pair evaluator.
    builder = getattr(laws, original.__name__)
    if builder is None:
        return None
    return (model_id if builder is original else None, builder)


def _unmodified_charged_model_id(
    strategy: "ChargedCoagulationStrategy",
) -> int | None:
    """Return built-in charged model ID only when no physics hook is overridden.

    Checks both class-level method identity (for subclasses) and instance
    attributes (for monkeypatches) on ``strategy`` and its ``kernel_strategy``.
    """
    kernel_strategy = getattr(strategy, "kernel_strategy", None)
    if not isinstance(kernel_strategy, ChargedKernelStrategyABC):
        return None
    model_id = _CHARGED_MODEL_IDS.get(type(kernel_strategy))
    if model_id is None:
        return None
    strategy_cls = type(strategy)
    if (
        strategy_cls.diffusive_knudsen
        is not CoagulationStrategyABC.diffusive_knudsen
        or strategy_cls.coulomb_potential_ratio
        is not CoagulationStrategyABC.coulomb_potential_ratio
        or strategy_cls.friction_factor
        is not CoagulationStrategyABC.friction_factor
        or strategy_cls.dimensionless_kernel
        is not ChargedCoagulationStrategy.dimensionless_kernel
        or type(kernel_strategy).kernel is not ChargedKernelStrategyABC.kernel
    ):
        return None
    if (
        "dimensionless" in vars(kernel_strategy)
        or "kernel" in vars(kernel_strategy)
        or "diffusive_knudsen" in vars(strategy)
        or "coulomb_potential_ratio" in vars(strategy)
        or "friction_factor" in vars(strategy)
        or "dimensionless_kernel" in vars(strategy)
    ):
        return None
    return model_id


class ChargedCoagulationStrategy(CoagulationStrategyABC):
    """Charged Brownian coagulation strategy using a dimensionless kernel.

    This class implements the methods defined in the CoagulationStrategyABC
    abstract class. A ChargedKernelStrategyABC instance is passed to define
    how the dimensionless kernel is calculated. This approach allows flexible
    handling of Coulomb interactions under various regimes.

    Attributes:
        kernel_strategy: Instance of ChargedKernelStrategyABC used to
            calculate dimensionless and dimensioned kernels.

    Methods:
    - dimensionless_kernel : Compute dimensionless kernel values for
      charged coagulation.
    - kernel : Convert dimensionless kernel values into a dimensioned
      coagulation kernel.
    - loss_rate : Calculate the coagulation loss rate.
    - gain_rate : Calculate the coagulation gain rate.
    - net_rate : Get the net coagulation rate (gain - loss).
    - step : Perform a single step of coagulation.
    - diffusive_knudsen : Calculate the diffusive Knudsen number.
    - coulomb_potential_ratio : Compute Coulomb potential ratio.
    - friction_factor : Compute the effective friction factor.

    Examples:
        ```py title="Example Usage"
        import numpy as np
        import particula as par
        kernel_strategy = par.dynamics.HardSphereKernelStrategy()
        charged_coag = par.dynamics.ChargedCoagulationStrategy(
            distribution_type="discrete", kernel_strategy=kernel_strategy
        )
        particle_data = par.particles.create_lognormal_binned_particle_data(
            distribution_type="discrete"
        )
        kernel_values = charged_coag.kernel(particle_data, 298.15, 101325)
        ```

    References:
        - Seinfeld, J. H., & Pandis, S. N. "Atmospheric Chemistry and
          Physics: From Air Pollution to Climate Change." Wiley, 2016.
    """

    def __init__(
        self,
        distribution_type: str,
        kernel_strategy: ChargedKernelStrategyABC,
        use_direct_kernel: bool = False,
    ):
        """Initialize the ChargedCoagulationStrategy.

        Args:
            distribution_type: The distribution type representing how
                particles are tracked (e.g., "discrete", "continuous_pdf",
                or "particle_resolved").
            kernel_strategy: A ChargedKernelStrategyABC instance used to
                calculate dimensionless/dimensioned kernels for charged
                coagulation.
            use_direct_kernel: Whether to compute kernel values directly for
                particle-resolved coagulation instead of using interpolation.

        Returns:
            result (None): No return value.
        """
        super().__init__(
            distribution_type=distribution_type,
            use_direct_kernel=use_direct_kernel,
        )
        self.kernel_strategy = kernel_strategy

    def dimensionless_kernel(
        self,
        diffusive_knudsen: NDArray[np.float64],
        coulomb_potential_ratio: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute the dimensionless kernel for charged coagulation.

        This method delegates computation to the provided kernel strategy. It
        returns the dimensionless kernel (H) as a function of the diffusive
        Knudsen number and the Coulomb potential ratio.

        Args:
            diffusive_knudsen: Dimensionless Knudsen number(s) describing
                particle diffusive behavior.
            coulomb_potential_ratio: Dimensionless ratio(s) incorporating
                electrostatic interactions.

        Returns:
            NDArray[np.float64]: Array of dimensionless kernel values.

        Examples:
            ```py title="Dimensionless Kernel Example"
            kn = np.array([0.1, 0.2])
            phi = np.array([1.0, 2.0])
            dim_kernel = charged_coag.dimensionless_kernel(kn, phi)
            # dim_kernel -> array of dimensionless kernel values
            ```
        """
        return self.kernel_strategy.dimensionless(
            diffusive_knudsen=diffusive_knudsen,
            coulomb_potential_ratio=coulomb_potential_ratio,
        )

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
        """Compute the dimensioned coagulation kernel for charged particles.

        This method converts the dimensionless kernel into a dimensioned
        coagulation kernel by combining Coulomb parameters, the pairwise
        radii of particles, reduced mass, and friction factors.

        Args:
            particle: Particle data containing
                distribution, density, and concentration data.
            temperature: Float specifying the system temperature (K).
            pressure: Float specifying the system pressure (Pa).
            algorithm_mode: Implementation mode: ``"optimized"`` (default,
                algebraically equivalent fast path with per-particle transport
                reuse, exact zero-charge-product limits, and tiled symmetric
                evaluation) or ``"reference"`` (textbook step-by-step path).

        Returns:
            float or NDArray[np.float64]: The dimensioned coagulation
                kernel value(s).

        Examples:
            ```py title="Dimensioned Kernel Example"
            kernel_matrix = charged_coag.kernel(
                particle=my_particle, temperature=300, pressure=101325
            )
            # kernel_matrix -> 2D array of size (n_particles, n_particles)
            ```

        References:
        - For the Gopalakrishnan and Hogan model, see Coulomb-influenced
          collisions in aerosols and dusty plasmas (2012), Eqs. (5), (8),
          (17) and (18). https://doi.org/10.1103/PhysRevE.85.026410
        """
        mode = validate_algorithm_mode(algorithm_mode)
        model_id = (
            _unmodified_charged_model_id(self) if mode == "optimized" else None
        )
        if model_id is not None:
            optimized = charged_kernel_matrix_optimized(
                model=model_id,
                particle_radius=_get_radius(particle),
                particle_mass=_get_mass(particle),
                particle_charge=_get_charge(particle),
                temperature=temperature,
                pressure=pressure,
            )
            if optimized is not None:
                if witness := current_witness():
                    witness.charged_result(optimized, "optimized")
                return optimized

        # Reference textbook implementation (also used for custom kernel
        # strategies and fallback outside the qualified normal range).
        diffusive_knudsen = self.diffusive_knudsen(
            particle=particle, temperature=temperature, pressure=pressure
        )
        coulomb_potential_ratio = self.coulomb_potential_ratio(
            particle=particle, temperature=temperature
        )
        dimensionless_kernel = self.dimensionless_kernel(
            diffusive_knudsen=diffusive_knudsen,
            coulomb_potential_ratio=coulomb_potential_ratio,
        )
        # A NumPy diagnostic during pair reduction or conversion can call
        # another kernel. Keep the selected dimensionless terms intact.
        witness = current_witness()
        guard = (
            charged_dimensionless_kernel._mask_diagnostics()
            if witness is not None
            else None
        )
        try:
            friction_factor = self.friction_factor(
                particle=particle, temperature=temperature, pressure=pressure
            )
            # Calculate the pairwise sum of radii
            radius = _get_radius(particle)
            sum_of_radii = radius[:, np.newaxis] + radius
            # square matrix of mass
            reduced_mass = get_reduced_self_broadcast(_get_mass(particle))
            # square matrix of friction factor
            reduced_friction_factor = get_reduced_self_broadcast(
                friction_factor
            )

            result = self.kernel_strategy.kernel(
                dimensionless_kernel=dimensionless_kernel,
                coulomb_potential_ratio=coulomb_potential_ratio,
                sum_of_radii=sum_of_radii,
                reduced_mass=reduced_mass,
                reduced_friction_factor=reduced_friction_factor,
            )
        finally:
            if guard is not None:
                guard.close()
        if witness is not None:
            witness.charged_strategy_result(result)
        return result


# Retain the defining callables for passive inspection, including when a class
# method is replaced before the first configuration preview.
_NATIVE_MODEL_DIMENSIONLESS = {
    cls: cls.dimensionless for cls in _CHARGED_MODEL_IDS
}
_NATIVE_KERNEL = ChargedCoagulationStrategy.kernel
_NATIVE_DIMENSIONLESS_KERNEL = ChargedCoagulationStrategy.dimensionless_kernel
_NATIVE_LAW = vars(_NATIVE_KERNEL)["_coagulation_material_kernel"]

# The reference strategy looks up these laws through public namespaces.
# The optimized implementation and direct system query bind their own laws.
_REFERENCE_HOOKS = tuple(
    (vars(module), name, vars(module)[name])
    for module, names in (
        (gas, ("get_dynamic_viscosity", "get_molecule_mean_free_path")),
        (
            particles,
            (
                "get_knudsen_number",
                "get_cunningham_slip_correction",
                "get_friction_factor",
                "get_coulomb_enhancement_ratio",
                "get_diffusive_knudsen_number",
            ),
        ),
        (
            charged_dimensionless_kernel,
            (
                "get_coulomb_kernel_gopalakrishnan2012",
                "get_dimensional_kernel",
            ),
        ),
    )
    for name in names
)
