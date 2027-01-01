"""Validated, vectorized CPU calculations for chamber dilution.

This module uses chamber volume ``V`` [m³], inlet flow ``Q`` [m³/s], and
dilution coefficient ``alpha`` [s⁻¹], where ``alpha = Q / V``. For
particle-number or gas-mass concentration ``c`` [1/m³ or kg/m³], it evaluates
``dc/dt = -alpha * c`` and the exact finite update
``c_new = c * exp(-alpha * time_step)`` for elapsed time [s].

The helpers validate finite physical domains, use ordinary NumPy broadcasting,
and do not mutate caller-owned arrays. All-scalar inputs return a scalar;
inputs including an array return a broadcast-shape array. The concrete
``dilute_aerosol`` intentionally mutates its ``Aerosol`` argument in place.
It completely validates supported particle and gas concentration state and all
updates before its first write, then restores prior backing state if a later
write fails. ``DilutionStrategy`` is the supported public strategy and
delegates this atomic update to the primitive. The low-level
``dilute_aerosol`` and ``get_dilution_step`` helpers remain concrete-module
APIs and are not exported from ``particula.dynamics``. This module provides no
GPU behavior.
"""

from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from numbers import Number

import numpy as np
from numpy.typing import NDArray

from particula._array_validation import validate_writable_arrays
from particula._citation_guard import unqualified
from particula._cpu_batch import arrays as _aerosol_arrays
from particula._cpu_batch import require_layout
from particula.aerosol import Aerosol
from particula.aerosol_validation import validate_aerosol_structure
from particula.dynamics._loss_citations import loss_query
from particula.extension_fields import field_dimensions
from particula.particles._population import slot_density
from particula.util.validate_inputs import validate_inputs


@unqualified
def _preflight_native_dilution(
    aerosol: Aerosol,
    coefficient: np.float64,
    time_step: np.float64,
    *,
    writable: bool = True,
) -> dict[str, np.ndarray]:
    """Stage single-box dilution for represented particle counts or PDF density
    and gas concentrations.

    Args:
        aerosol: CPU aerosol containing the single box to dilute.
        coefficient: Nonnegative first-order dilution rate (s⁻¹).
        time_step: Duration of the step (s).
        writable: Require writable targets when staging a step that will be
            committed.

    Returns:
        Staged concentrations keyed by destination name.

    Raises:
        TypeError: The aggregate is not a native Aerosol.
        ValueError: A concentration, coefficient, storage layout or destination
            is invalid.
        NotImplementedError: Dilution requires ordinary particle storage.
    """
    if not isinstance(aerosol, Aerosol):
        raise TypeError("dilution requires a native Aerosol")
    particles, gas, environment = (
        aerosol.particles,
        aerosol.gas,
        aerosol.environment,
    )
    from particula.particles.statistical_particle_data import (
        _reject_statistical_dynamics,
    )

    require_layout(aerosol)
    _reject_statistical_dynamics(particles, "dilution")
    validate_aerosol_structure(particles, gas, environment)
    particles.validate_representation()
    if particles.n_boxes != 1:
        raise ValueError("CPU dilution requires exactly one box.")
    coefficient = _validate_nonnegative_scalar(coefficient, "coefficient")
    targets = _aerosol_arrays(aerosol)
    writers = ("particles.population", "gas.concentration")
    if writable:
        validate_writable_arrays(targets, writers)
    elif any(
        np.shares_memory(targets[name], other)
        for name in writers
        for key, other in targets.items()
        if key != name
    ):
        raise ValueError("native dilution destinations must not alias state")
    candidates = {}
    for name in writers:
        target = targets[name]
        _preflight_concentration(target, target, "concentration")
        candidates[name] = _preflight_concentration(
            get_dilution_step(coefficient, target, time_step),
            target,
            "concentration",
        )
    return candidates


def _stage_field_removal(
    aerosol: Aerosol, after_counts: np.ndarray
) -> dict[str, np.ndarray]:
    """Stage per-box removal and slot retirement from represented counts."""
    fields = aerosol.fields
    particles = aerosol.particles
    dimensions = field_dimensions(particles, aerosol.gas)
    kind = particles.distribution_type
    fields.validate_layout(dimensions, kind, particles.population > 0)
    names = fields.particle_names()
    if not names or np.array_equal(particles.population, after_counts):
        return {}
    staged = fields.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        staged.retire_particles(particles.population, after_counts)
    staged.validate_layout(dimensions, kind, after_counts > 0)
    candidates = {name: staged[name] for name in names}
    candidates.update(staged.transaction_arrays())
    # Custom processes can protect surviving tags and source ledgers.
    targets = _aerosol_arrays(aerosol)
    changes = {
        name: values
        for name, values in candidates.items()
        if not np.array_equal(values, targets[name])
    }
    for name, ledger in fields.transaction_arrays():
        if name in changes and not ledger.flags.writeable:
            raise ValueError(
                "The additive removal ledger must be writable. "
                "For a custom process, run a separate Dilution in the "
                "process sequence outside the callback."
            )
    validate_writable_arrays(targets, changes)
    return changes


def _commit_native_dilution(
    aerosol: Aerosol, updates: dict[str, np.ndarray]
) -> None:
    """Publish losses and newly freed resolved slots in one transaction."""
    targets = _aerosol_arrays(aerosol)
    particles = aerosol.particles
    # The outer runnable owns retirement on provisional single-box views.
    if particles.distribution_type == "particle_resolved" and not np.any(
        aerosol.fields._defer_dilution_removal
    ):
        retired = (particles.population > 0) & (
            updates["particles.population"] == 0
        )
        if np.any(retired):
            for name in ("particles.masses", "particles.charge"):
                if np.any(targets[name][retired] != 0):
                    validate_writable_arrays(targets, (name,))
                    updates[name] = targets[name].copy()
                    updates[name][retired] = 0
    snapshots = {name: targets[name].copy() for name in updates}
    written = []
    try:
        for name, candidate in updates.items():
            written.append((targets[name], snapshots[name]))
            np.copyto(targets[name], candidate)
    except Exception as original_error:
        rollback_error = None
        for target, snapshot in reversed(written):
            try:
                target[...] = snapshot
            except Exception as error:
                rollback_error = error
        if rollback_error is not None:
            raise original_error from rollback_error
        raise


def _return_scalar_if_appropriate(
    result: NDArray[np.float64],
    *operands: float | NDArray[np.float64],
) -> float | NDArray[np.float64]:
    """Return a scalar result only when every operand is scalar.

    Args:
        result: NumPy result array from a broadcast calculation.
        *operands: Original calculation operands used to determine scalar mode.

    Returns:
        The scalar value in ``result`` if all operands are scalars; otherwise,
        ``result`` unchanged.
    """
    if all(np.isscalar(operand) for operand in operands):
        return result.item()
    return result


def _require_finite_result(
    result: NDArray[np.float64],
    name: str,
) -> NDArray[np.float64]:
    """Raise when a computed dilution quantity is nonfinite.

    Args:
        result: Computed dilution quantity.
        name: Quantity name included in the validation error.

    Returns:
        The validated result.

    Raises:
        ValueError: If any computed value is nonfinite.
    """
    if not np.all(np.isfinite(result)):
        raise ValueError(f"Computed {name} must be finite.")
    return result


@loss_query("dilution.exchange")
@validate_inputs({"volume": "positive", "input_flow_rate": "nonnegative"})
def get_volume_dilution_coefficient(
    volume: float | NDArray[np.float64],
    input_flow_rate: float | NDArray[np.float64],
) -> float | NDArray[np.float64]:
    """Calculate the volume dilution coefficient ``alpha = Q / V``.

    Finite inputs are validated and broadcast with NumPy before division. The
    function does not mutate inputs; all-scalar inputs return a scalar, and any
    array input returns an array with the broadcast shape.

    Args:
        volume: Chamber volume ``V`` [m³], strictly positive and finite.
        input_flow_rate: Inlet flow rate ``Q`` [m³/s], nonnegative and finite.

    Returns:
        Dilution coefficient [s⁻¹] as a scalar for scalar inputs, otherwise an
        array with the broadcast shape.

    Raises:
        TypeError: If an operand is ``None`` or is not numeric.
        ValueError: If an operand is outside its finite physical domain or the
            operand shapes cannot be broadcast.
    """
    if volume is None:
        raise TypeError("Argument 'volume' must not be None.")
    if input_flow_rate is None:
        raise TypeError("Argument 'input_flow_rate' must not be None.")

    volume_array, input_flow_rate_array = np.broadcast_arrays(
        np.asarray(volume, dtype=np.float64),
        np.asarray(input_flow_rate, dtype=np.float64),
    )
    try:
        with np.errstate(over="raise", invalid="raise"):
            result = np.asarray(input_flow_rate_array / volume_array)
    except FloatingPointError as error:
        raise ValueError(
            "Computed dilution coefficient must be finite."
        ) from error
    result = _require_finite_result(result, "dilution coefficient")
    return _return_scalar_if_appropriate(result, volume, input_flow_rate)


@loss_query("dilution.rate")
@validate_inputs({"coefficient": "nonnegative", "concentration": "nonnegative"})
def get_dilution_rate(
    coefficient: float | NDArray[np.float64],
    concentration: float | NDArray[np.float64],
) -> float | NDArray[np.float64]:
    """Calculate the instantaneous dilution rate ``dc/dt = -alpha * c``.

    Finite inputs are validated and broadcast with NumPy before multiplication.
    The function does not mutate inputs; all-scalar inputs return a scalar, and
    any array input returns an array with the broadcast shape.

    Args:
        coefficient: Dilution coefficient ``alpha`` [s⁻¹], nonnegative and
            finite.
        concentration: Particle-number or gas-mass concentration [1/m³ or
            kg/m³], nonnegative and finite.

    Returns:
        Concentration rate of change [1/(m³ s) or kg/(m³ s)] as a scalar for
        scalar inputs, otherwise an array with the broadcast shape.

    Raises:
        TypeError: If an operand is ``None`` or is not numeric.
        ValueError: If an operand is outside its finite physical domain or the
            operand shapes cannot be broadcast.
    """
    if coefficient is None:
        raise TypeError("Argument 'coefficient' must not be None.")
    if concentration is None:
        raise TypeError("Argument 'concentration' must not be None.")

    coefficient_array, concentration_array = np.broadcast_arrays(
        np.asarray(coefficient, dtype=np.float64),
        np.asarray(concentration, dtype=np.float64),
    )
    try:
        with np.errstate(over="raise", invalid="raise"):
            result = np.asarray(-coefficient_array * concentration_array)
    except FloatingPointError as error:
        raise ValueError("Computed dilution rate must be finite.") from error
    result = _require_finite_result(result, "dilution rate")
    return _return_scalar_if_appropriate(result, coefficient, concentration)


def _deep_survivors(
    rate: NDArray[np.float64],
    initial: NDArray[np.float64],
    duration: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Resolve deep decay and subnormal rounding from original inputs."""
    # Native slots share one decay factor and may repeat the same amount.
    inverse = None
    if np.all(rate == rate[0]) and np.all(duration == duration[0]):
        amounts, inverse = np.unique(initial, return_inverse=True)
        rate, initial, duration = np.broadcast_arrays(
            rate[0], amounts, duration[0]
        )
    # The factor can be much smaller than the product. Keep both in range
    # regardless of the caller's Decimal settings.
    context = Context(
        prec=80,
        rounding=ROUND_HALF_EVEN,
        Emin=-999999,
        Emax=999999,
        capitals=1,
        clamp=0,
        flags=[],
        traps=[],
    )
    result = np.empty_like(initial)
    factors: dict[tuple[float, float], Decimal] = {}
    with localcontext(context):
        for i, (alpha, dt) in enumerate(zip(rate, duration, strict=True)):
            key = (alpha, dt)
            if key not in factors:
                depth = Decimal.from_float(alpha) * Decimal.from_float(dt)
                # Bound temporary Decimal storage on heterogeneous grids.
                if len(factors) == 1024:
                    factors.clear()
                factors[key] = (-depth).exp()
            result[i] = float(Decimal.from_float(initial[i]) * factors[key])
    return result if inverse is None else result[inverse]


@loss_query("dilution.decay")
@validate_inputs(
    {
        "coefficient": "nonnegative",
        "concentration": "nonnegative",
        "time_step": "nonnegative",
    }
)
def get_dilution_step(
    coefficient: float | NDArray[np.float64],
    concentration: float | NDArray[np.float64],
    time_step: float | NDArray[np.float64],
) -> float | NDArray[np.float64]:
    """Calculate the exact finite-step concentration, rather than a delta.

    This evaluates ``c_new = c * exp(-alpha * time_step)`` for constant
    exchange with clean air (Persily, 1988, NBSIR 88-3708, Eq. 5).
    Higher precision preserves representable products when the float64
    factor is subnormal or zero. It also resolves ambiguous rounding of
    small subnormal products. Zero coefficient, concentration,
    or elapsed time is an exact no-op. NumPy broadcasts the validated
    inputs without mutating them. All-scalar inputs return a scalar.
    Any array input returns an array with the broadcast shape. This helper
    is module-only and is not exported from ``particula.dynamics``.

    Args:
        coefficient: Dilution coefficient ``alpha`` [s⁻¹], nonnegative and
            finite.
        concentration: Initial concentration [1/m³ or kg/m³], nonnegative and
            finite.
        time_step: Elapsed time [s], nonnegative and finite.

    Returns:
        Updated concentration ``c * exp(-alpha * time_step)`` as a scalar for
        scalar inputs, otherwise an array with the broadcast shape.

    Raises:
        TypeError: If an operand is ``None`` or is not numeric.
        ValueError: If an operand is outside its finite physical domain or the
            operand shapes cannot be broadcast.
    """
    if coefficient is None:
        raise TypeError("Argument 'coefficient' must not be None.")
    if concentration is None:
        raise TypeError("Argument 'concentration' must not be None.")
    if time_step is None:
        raise TypeError("Argument 'time_step' must not be None.")

    coefficient_array = np.asarray(coefficient, dtype=np.float64)
    concentration_array = np.asarray(concentration, dtype=np.float64)
    time_step_array = np.asarray(time_step, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore"):
        factor = np.exp(-coefficient_array * time_step_array)
        result = np.asarray(concentration_array * factor)
        info = np.finfo(np.float64)
        deep = factor < info.tiny
        refine = deep
        # For normal factors, rounding alpha * dt (at most 709) shifts
        # the exponent by at most 2**-44. Double that allowance for exp
        # and multiplication. Check only where half a subnormal spacing
        # exceeds this relative error budget.
        margin = 2.0**-43
        limit = info.smallest_subnormal / (2 * margin)
        small = (result < limit) & (concentration_array > 0) & ~deep
        if np.any(small):
            # Scale before multiplying to measure in units of 2**-1074.
            # Only products close to a half-integer need higher precision.
            amounts, factors = np.broadcast_arrays(concentration_array, factor)
            units = (amounts[small] * 2.0**1022) * (factors[small] * 2.0**52)
            distance = np.abs(np.modf(units)[0] - 0.5)
            refine = np.broadcast_to(deep, result.shape).copy()
            refine[small] = distance <= units * margin
        if np.any(refine):
            rate, initial, duration = np.broadcast_arrays(
                coefficient_array, concentration_array, time_step_array
            )
            # For initial < 2**e, decay beyond (e + 1075) ln(2) leaves
            # less than half a quantum. Pad the bound for rounding in
            # the depth and cutoff (each below 1455 near the boundary).
            exponent = np.frexp(initial)[1]
            cutoff = (exponent + 1075) * np.log(2.0) + 1e-12
            in_range = coefficient_array * time_step_array < cutoff
            scale = refine & in_range & (initial != 0)
            if np.any(scale):
                # A one-ulp error even in a normal survivor can change
                # whether the next step retires a resolved slot.
                result[scale] = _deep_survivors(
                    rate[scale], initial[scale], duration[scale]
                )
    result = _require_finite_result(result, "dilution step")
    return _return_scalar_if_appropriate(
        result,
        coefficient,
        concentration,
        time_step,
    )


def _validate_nonnegative_scalar(value: object, argument: str) -> np.float64:
    """Validate and convert a finite, nonnegative numeric scalar.

    Zero-dimensional NumPy numeric arrays are accepted; arrays with other
    shapes are rejected so container dilution always has one shared decay.

    Args:
        value: Python or NumPy numeric scalar to validate.
        argument: Argument name included in validation error messages.

    Returns:
        Validated scalar converted to ``np.float64``.

    Raises:
        TypeError: If ``value`` is ``None`` or is not numeric.
        ValueError: If ``value`` is nonscalar, nonfinite, or negative.
    """
    if value is None:
        raise TypeError(f"Argument '{argument}' must be numeric, not None.")

    value_array = np.asarray(value)
    if value_array.ndim != 0:
        raise ValueError(
            f"Argument '{argument}' must be a finite nonnegative scalar."
        )
    if isinstance(value, (bool, np.bool_)) or np.issubdtype(
        value_array.dtype, np.bool_
    ):
        raise TypeError(f"Argument '{argument}' must be numeric, not boolean.")
    if np.issubdtype(value_array.dtype, np.complexfloating):
        raise TypeError(f"Argument '{argument}' must be real-valued.")
    if not isinstance(value, Number) and not np.issubdtype(
        value_array.dtype, np.number
    ):
        raise TypeError(f"Argument '{argument}' must be numeric.")
    try:
        scalar = np.float64(value_array)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(f"Argument '{argument}' must be numeric.") from error
    if not np.isfinite(scalar):
        raise ValueError(f"Argument '{argument}' must be finite.")
    if scalar < 0.0:
        raise ValueError(f"Argument '{argument}' must be nonnegative.")
    return scalar


def _preflight_concentration(
    candidate: object,
    source: object,
    name: str,
) -> NDArray[np.float64]:
    """Validate a concentration candidate before an in-place commit.

    Args:
        candidate: Proposed updated concentration.
        source: Original concentration that determines the required shape.
        name: Concentration name used in a validation error message.

    Returns:
        The finite, nonnegative candidate as a float64 array.

    Raises:
        ValueError: If the candidate is nonfinite, negative, or has a shape
            different from ``source``.
    """
    try:
        candidate_array = np.asarray(candidate, dtype=np.float64)
        source_array = np.asarray(source, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be numeric.") from error
    if (
        candidate_array.shape != source_array.shape
        or not np.all(np.isfinite(candidate_array))
        or np.any(candidate_array < 0.0)
    ):
        raise ValueError(
            f"{name} candidate must be finite, nonnegative, and match "
            "the source shape."
        )
    return candidate_array


def dilute_aerosol(
    aerosol: "Aerosol",
    coefficient: float | np.number,
    time_step: float | np.number,
) -> "Aerosol":
    """Dilute an aerosol's particle and gas concentrations in place.

    Applies ``c_new = c * exp(-coefficient * time_step)`` to physical
    particle concentration storage and every gas lane, including inert species.
    Direct calls stage particle fields and additive removal inventories
    alongside these updates. On a runnable's staged box, the driver handles
    removal after the strategy returns. Validation precedes writes. A
    write failure restores attempted writes from snapshots before reraising
    the original exception. Construct :class:`DilutionStrategy` for the
    public API.

    Args:
        aerosol: Aerosol whose concentrations are updated in place.
        coefficient: Scalar chamber dilution coefficient [s⁻¹], finite and
            nonnegative.
        time_step: Scalar elapsed time [s], finite and nonnegative.

    Returns:
        The identical, mutated ``aerosol`` instance.

    Raises:
        TypeError: If a scalar or required supported aerosol concentration or
            storage value is not numeric.
        ValueError: If either scalar is nonfinite, negative, or nonscalar, or
            supported aerosol state or a concentration candidate cannot be
            safely committed.
    """
    coefficient_scalar = _validate_nonnegative_scalar(
        coefficient,
        "coefficient",
    )
    time_step_scalar = _validate_nonnegative_scalar(time_step, "time_step")

    updates = _preflight_native_dilution(
        aerosol,
        coefficient_scalar,
        time_step_scalar,
    )
    if aerosol.fields.specs and not aerosol.fields._defer_dilution_removal[0]:
        updates.update(
            _stage_field_removal(aerosol, updates["particles.population"])
        )
    if coefficient_scalar == 0.0 or time_step_scalar == 0.0:
        return aerosol
    _commit_native_dilution(aerosol, updates)
    return aerosol


class DilutionStrategy:
    """Apply a shared, validated chamber dilution coefficient to an aerosol.

    The strategy reports particle-number rates and delegates atomic particle
    and gas concentration updates to the concrete dilution primitive. A step
    validates its elapsed time and the supported aerosol state before the first
    concentration write; malformed state therefore leaves it unchanged. This
    strategy is exported from :mod:`particula.dynamics`.

    Args:
        coefficient: Scalar chamber dilution coefficient [s⁻¹], finite and
            nonnegative.
    """

    def __init__(self, coefficient: float | np.number):
        """Initialize the strategy with a validated dilution coefficient.

        Args:
            coefficient: Scalar chamber dilution coefficient [s⁻¹], finite and
                nonnegative.
        """
        self.coefficient = _validate_nonnegative_scalar(
            coefficient, "coefficient"
        )

    @unqualified
    def rate(self, aerosol: "Aerosol") -> float | NDArray[np.float64]:
        """Calculate the particle-number dilution rate.

        Args:
            aerosol: Aerosol providing physical particle-number concentration.

        Returns:
            Per-slot number-density rate [m⁻³ s⁻¹], or the rate of change
            of the radius PDF [m⁻⁴ s⁻¹] at its nodes.
        """
        _preflight_native_dilution(
            aerosol, self.coefficient, np.float64(0), writable=False
        )
        with np.errstate(over="ignore", invalid="ignore"):
            concentration = slot_density(aerosol.particles)[0]
        return get_dilution_rate(self.coefficient, concentration)

    def _preflight(self, aerosol: "Aerosol", time_step: np.float64) -> None:
        """Validate supported aerosol state before runnable substeps.

        Args:
            aerosol: Aerosol whose dilution state is validated without writes.
            time_step: Validated total elapsed time [s].

        Raises:
            TypeError: If required supported aerosol state is missing or not
                numeric.
            ValueError: If supported aerosol state cannot be safely diluted.
        """
        _preflight_native_dilution(aerosol, self.coefficient, time_step)

    def step(
        self,
        aerosol: "Aerosol",
        time_step: float | np.number,
    ) -> "Aerosol":
        """Apply one validated, atomic in-place aerosol dilution step.

        Direct calls record additive removal from each slot's lost count.
        In a strategy override called by a runnable, the box remains
        provisional until the driver records removal and clears retired
        slots. For a snapshot of the result, copy the caller's aerosol
        after the outer ``Dilution.execute`` succeeds.
        Surviving particles retain their individual properties. A resolved
        count that falls from positive to zero releases its slot by clearing
        all individual masses and charge. A preflight failure leaves the
        aerosol unchanged. A later write failure restores attempted writes.

        Args:
            aerosol: Aerosol whose particle and gas concentrations are diluted.
            time_step: Elapsed time [s], finite, nonnegative, and scalar.

        Returns:
            The identical, mutated aerosol instance.

        Raises:
            TypeError: If ``time_step`` is not numeric.
            ValueError: If ``time_step`` is nonfinite, negative, or nonscalar,
                or supported aerosol state cannot be safely committed.
        """
        return dilute_aerosol(aerosol, self.coefficient, time_step)
