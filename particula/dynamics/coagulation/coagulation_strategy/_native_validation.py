"""Read-only admission for explicitly tagged native coagulation state.

Public kernels require explicit population metadata. Kernel evaluation
uses a private material-only view for positive-mass lanes, then restores the
full slot matrix with zero rows/columns for zero-mass lanes. This does not
select collisions, mutate a population, or assign it a different representation.
"""

from contextvars import ContextVar
from copy import copy
from functools import wraps
from numbers import Real
from typing import Any, Callable, TypeVar, cast

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import current_witness
from particula.dynamics._settling import SettlingShape
from particula.dynamics.coagulation.particle_resolved_step import (
    particle_resolved_method,
)
from particula.particles._population import slot_density
from particula.particles.particle_data import ParticleData

_sum_observer: ContextVar = ContextVar("native_composite_sum", default=None)

# The temporary occupied-bin carrier and its untagged material view share
# this array. Restrict strict conversion to this lookup, including its
# combined children, without changing independent queries or density rates.
_binned_masses: ContextVar[NDArray[np.float64] | None] = ContextVar(
    "binned_lookup_masses", default=None
)


def _check_lookup_rates(particle: ParticleData, values: Any) -> None:
    """Check binned rates before a cast or an in-place sum can lose them."""
    if _binned_masses.get() is particle.masses:
        particle_resolved_method._validate_binned_range(values)


_KernelMethod = TypeVar("_KernelMethod", bound=Callable[..., Any])


def positive_scalar(
    value: Any, name: str, *, zero_allowed: bool = False
) -> None:
    """Require a finite physical scalar, excluding boolean/array coercions."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(float(value))
        or (value < 0 if zero_allowed else value <= 0)
    ):
        qualifier = "nonnegative" if zero_allowed else "positive"
        raise ValueError(f"{name} must be a finite {qualifier} real scalar")


def validate_particle(particle: ParticleData, distribution_type: str) -> None:
    """Check current representation, layout, physics and strategy agreement."""
    if not isinstance(particle, ParticleData):
        raise TypeError("coagulation requires ParticleData")
    if particle.distribution_type is None:
        raise ValueError("coagulation requires explicit distribution_type")
    particle.validate_representation()
    if particle.n_boxes != 1:
        raise ValueError(
            "ParticleData must have n_boxes=1 for CPU coagulation strategies; "
            f"got n_boxes={particle.n_boxes}"
        )
    if distribution_type != particle.distribution_type:
        raise ValueError(
            "coagulation strategy distribution_type must match particle data"
        )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mass = np.sum(particle.masses, axis=2)
        material_volume = np.sum(particle.masses / particle.density, axis=2)
        density = slot_density(particle)
    if not all(
        np.all(np.isfinite(values))
        for values in (mass, material_volume, density)
    ):
        raise ValueError("native coagulation derived quantities must be finite")
    if np.any((mass > 0) & (material_volume <= 0)):
        raise ValueError(
            "positive mass must have representable particle volume"
        )
    if np.any((particle.population > 0) & (mass == 0)):
        raise ValueError("occupied coagulation particles require positive mass")


def _thermal_mechanisms(strategy):
    """Yield thermal encounter laws inside a validated, acyclic combination."""
    from .brownian_coagulation_strategy import BrownianCoagulationStrategy
    from .charged_coagulation_strategy import ChargedCoagulationStrategy
    from .van_der_waals_coagulation_strategy import (
        VanDerWaalsCoagulationStrategy,
    )

    if isinstance(strategy, VanDerWaalsCoagulationStrategy):
        yield "van_der_waals"
    elif isinstance(strategy, BrownianCoagulationStrategy):
        yield (
            "aggregate"
            if strategy.mobility_diameter is not None
            else "brownian"
        )
    elif isinstance(strategy, ChargedCoagulationStrategy):
        yield "brownian"
    else:
        for child in getattr(strategy, "strategies", ()):
            yield from _thermal_mechanisms(child)


def validate_controls(  # noqa: C901
    strategy: Any, kind: str, visiting: set[int] | None = None
) -> None:
    """Revalidate mutable mechanism controls and composed distribution modes."""
    if strategy.distribution_type != kind:
        raise ValueError(
            "combined coagulation distributions must match native data"
        )
    for name in ("fluid_density", "reynolds_lambda", "turbulent_dissipation"):
        if hasattr(strategy, name):
            positive_scalar(
                getattr(strategy, name),
                name,
                zero_allowed=name == "turbulent_dissipation"
                and not hasattr(strategy, "reynolds_lambda"),
            )
    if isinstance(strategy, SettlingShape):
        strategy._validate_shape_mode()
    if hasattr(strategy, "settling_model"):
        from ..sedimentation_kernel import _validate_settling_model

        _validate_settling_model(strategy.settling_model)
    if hasattr(strategy, "hamaker_constant"):
        from particula.dynamics.coagulation.van_der_waals_kernel import (
            validate_material,
        )

        validate_material(
            strategy.hamaker_constant, strategy.relative_permittivity
        )
    if hasattr(strategy, "relative_velocity"):
        positive_scalar(
            strategy.relative_velocity, "relative_velocity", zero_allowed=True
        )
    if hasattr(strategy, "kernel_strategy"):
        from particula.dynamics.coagulation.charged_kernel_strategy import (
            ChargedKernelStrategyABC,
        )

        if not isinstance(strategy.kernel_strategy, ChargedKernelStrategyABC):
            raise ValueError(
                "kernel_strategy must be a charged kernel strategy"
            )
    if hasattr(strategy, "strategies"):
        children = strategy.strategies
        if not isinstance(children, (list, tuple)) or not children:
            raise ValueError(
                "combined coagulation requires nonempty strategies"
            )
        visiting = set() if visiting is None else visiting
        if id(strategy) in visiting:
            raise ValueError("combined coagulation must not contain a cycle")
        visiting.add(id(strategy))
        for child in children:
            if not callable(getattr(child, "kernel", None)) or not hasattr(
                child, "distribution_type"
            ):
                raise ValueError(
                    "combined coagulation requires compatible strategies"
                )
            validate_controls(child, kind, visiting)
        visiting.remove(id(strategy))
        if not visiting:
            mechanisms = list(_thermal_mechanisms(strategy))
            if "van_der_waals" in mechanisms and len(mechanisms) > 1:
                raise ValueError(
                    "van_der_waals already includes the Brownian encounter rate"
                )


def _select_settling_bins(strategy, selected):
    """Keep per-bin drag factors aligned through nested material kernels."""
    if isinstance(strategy, SettlingShape):
        return strategy._select_bins(selected.size, selected)
    if hasattr(strategy, "strategies"):
        children = [
            _select_settling_bins(child, selected)
            for child in strategy.strategies
        ]
        if any(
            a is not b
            for a, b in zip(children, strategy.strategies, strict=True)
        ):
            strategy = copy(strategy)
            strategy.strategies = children
    return strategy


def native_kernel(method: _KernelMethod) -> _KernelMethod:
    """Admit native state and retain the full kernel slot layout."""

    @wraps(method)
    def evaluate(
        self: Any,
        particle: Any,
        temperature: float,
        pressure: float,
        **options: Any,
    ) -> Any:
        validate_particle(particle, self.distribution_type)
        positive_scalar(temperature, "temperature")
        positive_scalar(pressure, "pressure")
        validate_controls(self, particle.distribution_type)
        selected = np.sum(particle.masses[0], axis=1) > 0
        self = _select_settling_bins(self, selected)
        indices = np.flatnonzero(selected)
        if indices.size == 0:
            matrix = np.zeros(
                (particle.n_particles, particle.n_particles), dtype=np.float64
            )
            witness = current_witness() or _sum_observer.get()
            if witness is not None:
                witness.kernel(method, None, matrix)
            return matrix
        all_occupied = indices.size == particle.n_particles
        # This view is only a material argument to the existing kernel law.
        # Admission above owns population semantics; no density or weight is
        # inferred from this temporary untagged, non-authoritative carrier.
        if all_occupied:
            material = ParticleData(
                masses=particle.masses,
                population=particle.population,
                charge=particle.charge,
                density=particle.density,
                volume=particle.volume,
            )
        else:
            material = ParticleData(
                masses=particle.masses[:, indices, :],
                population=particle.population[:, indices],
                charge=particle.charge[:, indices],
                density=particle.density,
                volume=particle.volume,
            )
        result = method(self, material, temperature, pressure, **options)
        _check_lookup_rates(particle, result)
        values = np.asarray(result, dtype=np.float64)
        if (
            values.shape != (indices.size, indices.size)
            or not np.all(np.isfinite(values))
            or np.any(values < 0)
        ):
            raise ValueError(
                "native coagulation kernel must be finite, nonnegative "
                "and square"
            )
        if all_occupied:
            if (
                np.shares_memory(values, particle.masses)
                or np.shares_memory(values, particle.population)
                or np.shares_memory(values, particle.charge)
            ):
                matrix = values.copy()
            else:
                matrix = values
        else:
            matrix = np.zeros(
                (particle.n_particles, particle.n_particles), dtype=np.float64
            )
            matrix[np.ix_(indices, indices)] = values
        witness = current_witness() or _sum_observer.get()
        if witness is not None:
            witness.kernel(method, result, matrix)
        return matrix

    # Private composition hook: outer admission has already validated the
    # population and all child controls. This evaluates material laws only.
    evaluate._coagulation_material_kernel = method  # type: ignore[attr-defined]
    return cast(_KernelMethod, evaluate)


def validate_rate_kernel(
    particle: ParticleData, kernel: Any
) -> NDArray[np.float64]:
    """Require one finite nonnegative pair value per original slot pair."""
    values = np.asarray(kernel)
    if (
        values.shape != (particle.n_particles, particle.n_particles)
        or not np.issubdtype(values.dtype, np.number)
        or np.iscomplexobj(values)
    ):
        raise ValueError(
            "native coagulation kernel must be a real square matrix"
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(
            "native coagulation kernel must be finite and nonnegative"
        )
    _check_lookup_rates(particle, values)
    return np.asarray(values, dtype=np.float64)


def rate_radius(particle: ParticleData) -> NDArray[np.float64]:
    """Use the explicit PDF coordinate, otherwise the physical particle size."""
    if particle.distribution_type == "continuous_pdf":
        if particle.radius_grid is None:
            raise ValueError("native PDF requires radius_grid")
        return particle.radius_grid
    return particle.radii[0]


def _supports_algorithm_mode(strategy: Any) -> bool:
    """Return True when ``strategy.kernel`` is an un-patched built-in."""
    if "kernel" in vars(strategy):
        return False
    from .brownian_coagulation_strategy import BrownianCoagulationStrategy
    from .charged_coagulation_strategy import ChargedCoagulationStrategy
    from .combine_coagulation_strategy import CombineCoagulationStrategy

    return type(strategy).kernel in (
        BrownianCoagulationStrategy.kernel,
        ChargedCoagulationStrategy.kernel,
        CombineCoagulationStrategy.kernel,
    )


def _evaluate_material_kernel(
    strategy: Any,
    material: ParticleData,
    temperature: float,
    pressure: float,
    *,
    _dispatch: Callable | None = None,
    **options: Any,
) -> Any:
    """Evaluate an admitted combination's child without public re-admission.

    Decorated built-ins expose their material law privately. Custom kernels
    retain their existing direct material-input contract. This helper is used
    only inside a combined kernel after the outer population/control checks.
    """
    if "algorithm_mode" in options and not _supports_algorithm_mode(strategy):
        options = {k: v for k, v in options.items() if k != "algorithm_mode"}
    method = strategy.kernel
    law = getattr(method, "_coagulation_material_kernel", None)
    if _dispatch is not None:
        return _dispatch(
            strategy, method, law, material, temperature, pressure, options
        )
    if law is not None:
        return law(strategy, material, temperature, pressure, **options)
    return method(
        particle=material, temperature=temperature, pressure=pressure, **options
    )
