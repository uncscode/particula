"""Evaluate native material encounter laws on wet statistical member states."""

import numpy as np

from particula.dynamics.coagulation._optimized_cpu import (
    validate_algorithm_mode,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    _native_validation,
    coagulation_strategy_abc,
)
from particula.particles.particle_data import ParticleData


def validate_statistical_kernel_strategy(
    strategy: coagulation_strategy_abc.CoagulationStrategyABC,
) -> None:
    """Check the encounter law and its controls even in an empty parcel.

    Args:
        strategy: Native coagulation strategy used only for its material law.

    Raises:
        TypeError: If the supplied object is not a coagulation strategy.
        ValueError: If its distribution mode, child laws or controls disagree.
    """
    if not isinstance(
        strategy, coagulation_strategy_abc.CoagulationStrategyABC
    ):
        raise TypeError(
            "statistical coagulation requires a coagulation strategy"
        )
    _native_validation.validate_controls(strategy, "particle_resolved")


def _eligible_kernel(
    strategy,
    members,
    temperature,
    pressure,
    excluded_groups,
    *,
    algorithm_mode="optimized",
):
    """Evaluate dispersion only for physically possible weighted encounters.

    Other material laws retain the complete parcel for density-dependent terms.
    A combined kernel can contain a nested dispersion strategy.
    """
    from particula.dynamics.coagulation.van_der_waals_kernel import (
        get_van_der_waals_kernel_via_system_state,
    )

    from .coagulation_strategy.combine_coagulation_strategy import (
        CombineCoagulationStrategy,
    )
    from .coagulation_strategy.van_der_waals_coagulation_strategy import (
        VanDerWaalsCoagulationStrategy,
    )

    # Only specialize the built-in kernels. A custom strategy owns its
    # material law and can change the sticking efficiency or combine terms.
    kernel_method = getattr(strategy.kernel, "__func__", None)
    if kernel_method is CombineCoagulationStrategy.kernel:
        return sum(
            _eligible_kernel(
                child,
                members,
                temperature,
                pressure,
                excluded_groups,
                algorithm_mode=algorithm_mode,
            )
            for child in strategy.strategies
        )
    if kernel_method is VanDerWaalsCoagulationStrategy.kernel:
        return get_van_der_waals_kernel_via_system_state(
            members.radii[0],
            members.masses[0].sum(1),
            members.charge[0],
            temperature,
            pressure,
            strategy.hamaker_constant,
            strategy.relative_permittivity,
            excluded_groups=excluded_groups,
        )
    if _native_validation._supports_algorithm_mode(strategy):
        return strategy.kernel(
            members, temperature, pressure, algorithm_mode=algorithm_mode
        )
    return strategy.kernel(members, temperature, pressure)


def get_statistical_kernel(
    strategy,
    member_mass,
    density,
    charge,
    temperature,
    pressure,
    *,
    excluded_groups=None,
    algorithm_mode="optimized",
):
    """Return the square encounter matrix for a parcel's wet member states.

    Args:
        strategy: Native particle-resolved coagulation kernel or combination.
        member_mass: Nonnegative wet component masses (kg/member), with shape
            (members, materials). Every supplied member must be occupied.
        density: Positive material densities (kg/m³) in component order.
        charge: Signed elementary charge per member in the same order as rows.
        temperature: Parcel temperature (K).
        pressure: Parcel pressure (Pa).
        excluded_groups: Optional subgroup index per cohort, with -1 for
            unrestricted cohorts. A nonnegative index identifies subgroups
            with at most one physical member. Dispersion skips the undefined
            self encounters within such subgroups.
        algorithm_mode: Implementation mode: ``"optimized"`` (default) or
            ``"reference"``.

    Returns:
        Pair encounter rates (m³/s), including equal-state encounters.
        Counts and volume are applied separately by the event sampler.
    """
    mode = validate_algorithm_mode(algorithm_mode)
    member_mass = np.asarray(member_mass, dtype=np.float64)
    if member_mass.ndim != 2:
        raise ValueError("member_mass must have shape (members, materials)")
    members = ParticleData(
        masses=member_mass[None, :, :],
        density=np.asarray(density, dtype=np.float64),
        charge=np.asarray(charge, dtype=np.float64)[None, :],
        population=np.ones((1, member_mass.shape[0])),
        volume=np.ones(1),
        distribution_type="particle_resolved",
    )
    if excluded_groups is not None and "van_der_waals" in (
        _native_validation._thermal_mechanisms(strategy)
    ):
        kernel = _eligible_kernel(
            strategy,
            members,
            temperature,
            pressure,
            excluded_groups,
            algorithm_mode=mode,
        )
    elif _native_validation._supports_algorithm_mode(strategy):
        kernel = strategy.kernel(
            members, temperature, pressure, algorithm_mode=mode
        )
    else:
        kernel = strategy.kernel(members, temperature, pressure)
    return _native_validation.validate_rate_kernel(members, kernel)


def _get_weighted_rates(kernel, first_weight, second_weight):
    """Multiply encounter rates by two nonnegative weights without squaring.

    Args:
        kernel: Pair encounter rates (m³/s), optionally finite-count corrected.
        first_weight: Scaled weights of the first cohorts or bins.
        second_weight: Scaled weights of the second cohorts or bins.

    Returns:
        Weighted pair rates. Multiplication starts with the factor that offsets
        the kernel's scale when weights differ greatly in magnitude.
    """
    smaller = np.minimum(first_weight, second_weight)
    larger = np.maximum(first_weight, second_weight)
    small_kernel = kernel <= 1
    return (
        kernel
        * np.where(small_kernel, larger, smaller)
        * np.where(small_kernel, smaller, larger)
    )
