"""Combine multiple coagulation strategies into a single, aggregated approach.

The kernel from each strategy is summed to form a unified coagulation
kernel. All strategies must share the same distribution type.

Classes:
    - CombineCoagulationStrategy : Inherits from CoagulationStrategyABC
        and aggregates multiple strategies.

"""

import logging
from typing import List, Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import strategy_query
from particula.dynamics.coagulation._optimized_cpu import (
    validate_algorithm_mode,
)
from particula.particles.particle_data import ParticleData

from ._native_validation import (
    _check_lookup_rates,
    _evaluate_material_kernel,
    _sum_observer,
    _thermal_mechanisms,
    native_kernel,
    validate_controls,
)
from .coagulation_strategy_abc import CoagulationStrategyABC

logger = logging.getLogger("particula")


class CombineCoagulationStrategy(CoagulationStrategyABC):
    """Combine multiple coagulation strategies into one.

    This class takes a list of coagulation strategies and merges their
    kernels by summing them. Each included strategy must share the same
    distribution type.

    Attributes:
        distribution_type: Matches the distribution_type of the first
            strategy.
        strategies: A list of individual CoagulationStrategyABC
            instances.

    Methods:
    - dimensionless_kernel : Raises NotImplementedError, as not supported here.
    - kernel : Compute the sum of all strategy kernels.
    - loss_rate : Calculate the coagulation loss rate.
    - gain_rate : Calculate the coagulation gain rate.
    - net_rate : Get the net coagulation rate (gain - loss).
    - step : Perform a single step of coagulation.
    - diffusive_knudsen : Calculate the diffusive Knudsen number.
    - coulomb_potential_ratio : Compute Coulomb potential ratio.
    - friction_factor : Compute the effective friction factor.


    Examples:
        ```py title="Example Usage of CombineCoagulationStrategy"
        import particula as par
        combined_strategy = par.dynamics.CombineCoagulationStrategy(
            [strategy1, strategy2]
        )
        k_value = combined_strategy.kernel(
            particle=aerosol.particles, temperature=300, pressure=101325
        ) # combined kernel value
        ```

    References:
        - No specific references. Summation approach is straightforward.
    """

    def __init__(self, strategies: List[CoagulationStrategyABC]):
        """Initialize the combined coagulation strategy.

        Args:
            strategies: A list of CoagulationStrategyABC instances to
                combine.

        Returns:
            result (None): No return value.

        Raises:
            ValueError: If no strategies are provided or if they have
                mismatched distribution types.
        """
        if not strategies:
            raise ValueError("At least one strategy must be provided.")

        distribution_type = strategies[0].distribution_type
        for strategy in strategies:
            if strategy.distribution_type != distribution_type:
                raise ValueError(
                    "All strategies must have the same distribution type."
                )

        super().__init__(distribution_type=distribution_type)
        self.strategies = strategies
        validate_controls(self, distribution_type)

    def dimensionless_kernel(
        self,
        diffusive_knudsen: NDArray[np.float64],
        coulomb_potential_ratio: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Raise NotImplementedError for dimensionless kernel in combined
        strategy.

        Dimensionless kernels must be handled individually by the underlying
        strategies. This method logs an error and raises NotImplementedError.

        Args:
            diffusive_knudsen: The diffusive Knudsen number(s)
                [dimensionless].
            coulomb_potential_ratio: The Coulomb potential ratio(s)
                [dimensionless].

        Raises:
            NotImplementedError: This method is not supported in the
                combined strategy.
        """
        message = (
            "Dimensionless kernel not implemented in combined "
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
        exclude_self_pairs: bool = False,
        algorithm_mode: str = "optimized",
    ) -> Union[float, NDArray[np.float64]]:
        """Compute the total coagulation kernel by summing the kernels from all
        underlying strategies.

        Args:
            particle: The particle data instance containing
                particle data (radii, distribution, etc.).
            temperature: The temperature in Kelvin [K].
            pressure: The pressure in Pascals [Pa].
            exclude_self_pairs: Omit a resolved slot paired with itself.
            algorithm_mode: Implementation mode: ``"optimized"`` (default) or
                ``"reference"``, forwarded to child strategies that support it.

        Returns:
            float or NDArray[np.float64]: The combined coagulation kernel,
                equal to the sum of each strategy's kernel.

        Examples:
            ```py
            k_combined = combined_strategy.kernel(
                particle=my_particle,
                temperature=300.0,
                pressure=101325
            )
            # k_combined is the sum of kernels from each strategy in
            # combined_strategy
            ```
        """
        observer = _sum_observer.get()
        children = self.strategies
        if observer is not None and observer.admits(children):
            return observer.sum(
                children,
                particle,
                temperature,
                pressure,
                exclude_self_pairs,
                algorithm_mode,
            )
        return _sum_children(
            children,
            particle,
            temperature,
            pressure,
            exclude_self_pairs,
            algorithm_mode,
            _evaluate_material_kernel,
        )


def _sum_children(
    strategies,
    particle,
    temperature,
    pressure,
    exclude_self_pairs,
    algorithm_mode,
    evaluate,
):
    mode = validate_algorithm_mode(algorithm_mode)
    # Type narrowing: initialize as Union type to match return signature
    combined_kernel: Union[float, NDArray[np.float64]] = 0.0
    for strategy in strategies:
        options: dict[str, object] = {"algorithm_mode": mode}
        if exclude_self_pairs and "van_der_waals" in _thermal_mechanisms(
            strategy
        ):
            options["exclude_self_pairs"] = True
        child = evaluate(strategy, particle, temperature, pressure, **options)
        # Preserve the public kernel's summation precision. Rounding each
        # term to float64 first can move the total across the trial cap.
        _check_lookup_rates(particle, child)
        combined_kernel += child
    if exclude_self_pairs and isinstance(combined_kernel, np.ndarray):
        np.fill_diagonal(combined_kernel, 0.0)
    return combined_kernel


_NATIVE_COMBINE_KERNEL = CombineCoagulationStrategy.kernel
_NATIVE_COMBINE_LAW = vars(_NATIVE_COMBINE_KERNEL)[
    "_coagulation_material_kernel"
]
