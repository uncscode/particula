"""Apply fixed-shape direct GPU dilution to caller-owned concentrations.

The dilution coefficient is ``alpha = Q / V`` [s^-1], where ``Q`` is flow
rate and ``V`` is volume. This finite-step execution module applies
``c_new = c * exp(-alpha * time_step)`` in place to particle and gas
concentrations and returns the identical containers.

Before allocating scalar/factor storage, launching an update kernel, or
mutating concentrations, the entry point validates the coefficient, time step,
particle-mass schema, and particle and gas concentration schemas and values.
Device-resident validation scans may allocate or launch, but rejected calls do
not launch update kernels or mutate caller-owned state.
Valid same-device per-box coefficients retain caller ownership and identity;
scalar coefficients are broadcast into private active-device ``wp.float64``
storage only after preflight. Zero scalar coefficients and zero time steps are
write-free no-ops only after full preflight. Rollback after a successfully
launched kernel failure is not promised.

Prepared private execution preserves this validation and scalar-allocation
ordering; retained-reference enqueue performs no validation, allocation,
readback, transfer, synchronization, lookup, rebinding, or recovery. Rejection
is pre-writer; rollback is not promised after an update writer launches.
"""

# mypy: disable-error-code="valid-type, misc"

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any, cast, no_type_check

import numpy as np

try:
    import warp as wp
except ImportError as exc:  # pragma: no cover - handled via import guards
    raise ImportError(
        "Warp is required for GPU dilution helpers. "
        "Install with: pip install warp-lang"
    ) from exc

from particula.gpu.kernels.environment import _is_warp_array_like
from particula.gpu.population_metadata import particle_distribution_type


@wp.kernel
def _dilution_factors(
    coefficient: wp.array(dtype=wp.float64),
    time_step: wp.float64,
    factors: wp.array(dtype=wp.float64),
) -> None:
    """Calculate one exponential dilution factor for each simulation box.

    Args:
        coefficient: Per-box dilution coefficients in inverse seconds.
        time_step: Duration of the dilution step in seconds.
        factors: Output array receiving ``exp(-coefficient × time_step)``.
    """
    box = wp.tid()
    factors[box] = wp.exp(-coefficient[box] * time_step)


@no_type_check
@wp.func
def _apply_particle_dilution_body(
    concentration: wp.array2d(dtype=wp.float64),
    masses: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.float64),
    resolved: bool,
    coefficient: wp.array(dtype=wp.float64),
    factors: wp.array(dtype=wp.float64),
    box: wp.int32,
    particle: wp.int32,
) -> None:
    """Apply precomputed factors to particle concentration in place.

    Args:
        concentration: Per-box, per-particle concentration array.
        masses: Individual particle masses in kg, by material.
        charge: Individual particle charge in elementary charges.
        resolved: Whether a newly empty slot can be reused.
        coefficient: Per-box coefficients used to skip zero-coefficient boxes.
        factors: Precomputed per-box exponential dilution factors.
    """
    if coefficient[box] != 0.0:
        before = concentration[box, particle]
        after = before * factors[box]
        concentration[box, particle] = after
        if resolved and before > wp.float64(0) and after == wp.float64(0):
            for species in range(masses.shape[2]):
                masses[box, particle, species] = wp.float64(0)
            charge[box, particle] = wp.float64(0)


@no_type_check
@wp.kernel
def _apply_particle_dilution(
    concentration: wp.array2d(dtype=wp.float64),
    masses: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.float64),
    resolved: bool,
    coefficient: wp.array(dtype=wp.float64),
    factors: wp.array(dtype=wp.float64),
) -> None:
    """Run the shared device operation through the direct kernel API."""
    box, particle = wp.tid()
    _apply_particle_dilution_body(
        concentration,
        masses,
        charge,
        resolved,
        coefficient,
        factors,
        box,
        particle,
    )


@no_type_check
@wp.kernel
def _apply_particle_dilution_guarded(
    concentration: wp.array2d(dtype=wp.float64),
    masses: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.float64),
    resolved: bool,
    coefficient: wp.array(dtype=wp.float64),
    factors: wp.array(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
) -> None:
    """Skip this resident writer after a latched simulation failure."""
    if failure[0] != 0:
        return
    box, particle = wp.tid()
    _apply_particle_dilution_body(
        concentration,
        masses,
        charge,
        resolved,
        coefficient,
        factors,
        box,
        particle,
    )


@no_type_check
@wp.func
def _apply_gas_dilution_body(
    concentration: wp.array2d(dtype=wp.float64),
    coefficient: wp.array(dtype=wp.float64),
    factors: wp.array(dtype=wp.float64),
    box: wp.int32,
    species: wp.int32,
) -> None:
    """Apply precomputed factors to gas concentration in place.

    Args:
        concentration: Per-box, per-species concentration array.
        coefficient: Per-box coefficients used to skip zero-coefficient boxes.
        factors: Precomputed per-box exponential dilution factors.
    """
    if coefficient[box] != 0.0:
        concentration[box, species] = concentration[box, species] * factors[box]


@no_type_check
@wp.kernel
def _apply_gas_dilution(
    concentration: wp.array2d(dtype=wp.float64),
    coefficient: wp.array(dtype=wp.float64),
    factors: wp.array(dtype=wp.float64),
) -> None:
    """Run the shared device operation through the direct kernel API."""
    box, species = wp.tid()
    _apply_gas_dilution_body(concentration, coefficient, factors, box, species)


@no_type_check
@wp.kernel
def _apply_gas_dilution_guarded(
    concentration: wp.array2d(dtype=wp.float64),
    coefficient: wp.array(dtype=wp.float64),
    factors: wp.array(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
) -> None:
    """Skip this resident writer after a latched simulation failure."""
    if failure[0] != 0:
        return
    box, species = wp.tid()
    _apply_gas_dilution_body(concentration, coefficient, factors, box, species)


@wp.kernel
def _scan_nonnegative_finite_1d(
    values: wp.array(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
) -> None:
    """Record whether a one-dimensional array has an invalid value."""
    index = wp.tid()
    if not wp.isfinite(values[index]) or values[index] < 0.0:
        wp.atomic_add(invalid, 0, 1)


@wp.kernel
def _scan_nonnegative_finite_2d(
    values: wp.array2d(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
) -> None:
    """Record whether a two-dimensional array has an invalid value."""
    row, column = wp.tid()
    if not wp.isfinite(values[row, column]) or values[row, column] < 0.0:
        wp.atomic_add(invalid, 0, 1)


def _coerce_nonnegative_real(value: Any, name: str) -> float:
    """Return one supported finite, nonnegative real scalar.

    Args:
        value: Candidate Python or NumPy scalar.
        name: Input label used in stable validation messages.

    Returns:
        The scalar as a Python float.

    Raises:
        TypeError: If ``value`` is not a supported real scalar form.
        ValueError: If ``value`` is non-finite or negative.
    """
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind not in "iuf":
            raise TypeError(f"{name} must be a real scalar.")
        value = value.item()

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar.")

    try:
        scalar = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite and nonnegative.") from exc
    if not np.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return scalar


def _validate_warp_coefficient_form(coefficient: Any) -> Any:
    """Validate Warp coefficient metadata independent of particle metadata.

    Shape and device compatibility require particle metadata and are checked by
    ``_normalize_coefficient`` after time-step validation. Dtype and rank are
    checked first so malformed coefficient inputs fail before time or container
    access.
    """
    warp_coefficient = cast(Any, coefficient)
    if warp_coefficient.dtype != wp.float64:
        raise ValueError("coefficient must use dtype float64.")
    if warp_coefficient.ndim != 1:
        raise ValueError("coefficient must have rank 1.")
    return warp_coefficient


def _normalize_coefficient(
    coefficient: float | Any,
    n_boxes: int,
    device: Any,
) -> Any:
    """Normalize an already validated coefficient into a Warp array.

    A valid per-box Warp array is returned by identity. Scalar inputs allocate
    private ``wp.float64`` storage of shape ``(n_boxes,)`` without caching.

    Args:
        coefficient: Real scalar [s^-1] or per-box Warp coefficient array.
        n_boxes: Number of simulation boxes.
        device: Active particle-mass device.

    Returns:
        A private scalar broadcast or the original valid Warp array.

    Notes:
        This helper assumes the public entry point has completed all input
        validation. It performs allocation only for valid scalar inputs.
    """
    if _is_warp_array_like(coefficient):
        return coefficient

    scalar = cast(float, coefficient)
    return wp.full(
        n_boxes,
        wp.float64(scalar),
        dtype=wp.float64,
        device=device,
    )


def _normalize_time_step(time_step: float | Any) -> float:
    """Validate and return a finite, nonnegative time step in seconds.

    Args:
        time_step: Candidate Python or NumPy scalar duration [s].

    Returns:
        The duration as a Python float.

    Raises:
        TypeError: If ``time_step`` is not a supported real scalar.
        ValueError: If ``time_step`` is non-finite or negative.
    """
    return _coerce_nonnegative_real(time_step, "time_step")


def _get_required_field(container: Any, field: str, name: str) -> Any:
    """Return a required container field with a stable schema failure."""
    try:
        return getattr(container, field)
    except AttributeError as exc:
        raise ValueError(f"{name} must be a Warp array.") from exc


def _validate_mass_schema(particles: Any) -> tuple[Any, int, int, int, Any]:
    """Validate masses before deriving authoritative dimensions and device."""
    masses = _get_required_field(particles, "masses", "particles.masses")
    if not _is_warp_array_like(masses):
        raise ValueError("particles.masses must be a Warp array.")
    if masses.dtype != wp.float64:
        raise ValueError("particles.masses must use dtype float64.")
    if masses.ndim != 3:
        raise ValueError("particles.masses must have rank 3.")
    n_boxes, n_particles, n_species = masses.shape
    return masses, n_boxes, n_particles, n_species, masses.device


def _validate_nonnegative_finite_values(values: Any, name: str) -> None:
    """Reject non-finite or negative values with a device-resident scan.

    The single integer result is the only validation state copied to the host;
    caller-owned arrays are never materialized on the host during preflight.
    """
    invalid = wp.zeros(1, dtype=wp.int32, device=values.device)
    scan_kernel = (
        _scan_nonnegative_finite_1d
        if values.ndim == 1
        else _scan_nonnegative_finite_2d
    )
    wp.launch(
        scan_kernel,
        dim=values.shape,
        inputs=[values, invalid],
        device=values.device,
    )
    if invalid.numpy()[0] != 0:
        raise ValueError(f"{name} must be finite and nonnegative.")


def _validate_per_box_coefficient(
    coefficient: Any,
    n_boxes: int,
    device: Any,
) -> Any:
    """Validate exact same-device coefficient schema and physical values."""
    if coefficient.shape != (n_boxes,):
        raise ValueError("coefficient shape must match expected (n_boxes,).")
    if str(coefficient.device) != str(device):
        raise ValueError("coefficient device must match particle device.")
    _validate_nonnegative_finite_values(coefficient, "coefficient")
    return coefficient


def _validate_concentration_schema(
    values: Any,
    name: str,
    n_boxes: int,
    device: Any,
    expected_width: int | None = None,
) -> None:
    """Validate concentration schema and physical values read-only."""
    if not _is_warp_array_like(values):
        raise ValueError(f"{name} must be a Warp array.")
    if values.ndim != 2:
        raise ValueError(f"{name} must have rank 2.")
    if values.dtype != wp.float64:
        raise ValueError(f"{name} must use dtype float64.")
    if str(values.device) != str(device):
        raise ValueError(f"{name} device must match particle device.")
    if values.shape[0] != n_boxes:
        raise ValueError(f"{name} box dimension must match particle masses.")
    if expected_width is not None and values.shape[1] != expected_width:
        raise ValueError(f"{name} shape must match particle masses.")
    _validate_nonnegative_finite_values(values, name)


def _warp_array_memory_range(array: Any) -> tuple[int, int]:
    """Return a contiguous Warp array's byte range for ownership checks."""
    if getattr(array, "strides", None) is not None:
        itemsize = np.dtype(np.float64).itemsize
        expected_strides: list[int] = []
        stride = itemsize
        for dimension in reversed(array.shape):
            expected_strides.insert(0, stride)
            stride *= dimension
        if tuple(array.strides) != tuple(expected_strides):
            raise ValueError(
                "overlap-checked Warp arrays must be contiguous, non-view "
                "arrays"
            )
    item_count = int(np.prod(array.shape, dtype=np.int64))
    if item_count == 0:
        return 0, 0
    start = int(array.ptr)
    return start, start + item_count * np.dtype(np.float64).itemsize


def _validate_no_overlap(
    read_side_arrays: tuple[Any, ...],
    mutable_arrays: tuple[Any, ...],
) -> None:
    """Reject caller storage that aliases a concentration update target."""
    for read_side in read_side_arrays:
        read_start, read_end = _warp_array_memory_range(read_side)
        for mutable in mutable_arrays:
            write_start, write_end = _warp_array_memory_range(mutable)
            if read_side is mutable or (
                read_start < write_end and write_start < read_end
            ):
                raise ValueError(
                    "dilution read-side and mutable concentration storage must "
                    "not overlap"
                )


@dataclass(frozen=True)
class _PreparedDilutionCall:
    """Privately freeze one validated dilution launch and its references.

    Enqueue uses only these pinned field references; replacing a container
    attribute after preparation therefore cannot redirect a writer. Validation,
    normalization, and private allocation are complete before enqueue, which
    performs no readback, transfer, synchronization, lookup, rebinding, or
    recovery. The no-op path is write-free; rollback is not promised after a
    writer launches.

    Attributes:
        particles: Caller-owned particle container returned by the operation.
        gas: Caller-owned gas container returned by the operation.
        coefficient: Frozen per-box coefficient array, or ``None`` for a no-op.
        time_step: Validated duration in seconds.
        particle_concentration: Frozen particle concentration target.
        masses: Pinned individual masses for resolved retirement.
        charge: Pinned individual charges for resolved retirement.
        resolved: Whether newly emptied slots must be freed.
        gas_concentration: Frozen gas concentration target.
        factors: Private factor array, or ``None`` for a no-op.
        n_boxes: Number of simulation boxes.
        n_particles: Number of particle slots per box.
        n_gas_species: Number of gas species per box.
        device: Active Warp device for the launches.
        no_op: Whether validation completed for a write-free call.
    """

    particles: Any
    gas: Any
    coefficient: Any | None
    time_step: float
    particle_concentration: Any
    masses: Any
    charge: Any
    resolved: bool
    gas_concentration: Any
    factors: Any | None
    n_boxes: int
    n_particles: int
    n_gas_species: int
    device: Any
    no_op: bool
    failure: Any = None


def _prepare_dilution_step_gpu(
    particles: Any,
    gas: Any,
    coefficient: float | Any,
    time_step: float,
    *,
    factors: Any | None = None,
) -> _PreparedDilutionCall:
    """Privately prepare GPU dilution after complete entry-point preflight.

    Arguments are positional in the order ``particles``, ``gas``,
    ``coefficient``, and ``time_step``. The coefficient ``alpha = Q / V`` has
    SI units [s^-1], and ``time_step`` is in seconds. The matching private
    enqueue helper applies ``c_new = c * exp(-alpha * time_step)`` in place.

    Finite-step execution retains coefficient validation's coefficient-input
    contract: a finite, nonnegative
    Python/NumPy real scalar or a caller-owned, active-device ``wp.float64``
    array shaped ``(n_boxes,)``. Valid per-box arrays are retained by identity
    and their values are read only during preflight. Masses must be a
    same-device ``wp.float64`` rank-3 array. Particle and gas concentrations
    must be same-device ``wp.float64`` rank-2 arrays. Particle concentration
    width matches the particle dimension; gas concentration has an independent
    width but must share the mass-derived box count. Coefficients and
    concentrations must be finite and nonnegative.
    Newly emptied resolved slots also have their masses and charge cleared.
    Other individual properties and fixed-grid pivots are preserved.

    After explicit population admission, validation order is coefficient form,
    time step, particle-mass schema,
    per-box coefficient schema and values, particle concentration schema and
    values, then gas concentration schema and values. Array values are scanned
    on their active device, with only a scalar validation result observed by the
    host; preflight never materializes a caller-owned array on the CPU.
    validation scans may allocate or launch, but rejected calls perform no
    update-kernel launch or caller mutation. A zero scalar coefficient or zero
    time step returns only after full preflight, without private scalar/factor
    allocation or an update launch. This atomicity guarantee applies only
    before an update launch; rollback after a launched kernel failure is not
    promised.

    Args:
        particles: Particle container with fixed-shape concentration storage.
        gas: Gas container with fixed-shape concentration storage.
        coefficient: Dilution coefficient [s^-1], scalar or per-box Warp array.
        time_step: Finite, nonnegative duration [s].
        factors: Optional caller-owned prepared factor storage. This private
            argument is supplied only by a validated resident resource view;
            direct calls omit it and retain fallback allocation behavior.

    Returns:
        A private frozen call record for the matching enqueue helper.

    Raises:
        TypeError: If a scalar coefficient or ``time_step`` is not a supported
            real scalar.
        ValueError: If a schema, shape, device, or physical domain is invalid.
    """
    resolved = particle_distribution_type(particles) == "particle_resolved"
    is_per_box_coefficient = _is_warp_array_like(coefficient)
    if is_per_box_coefficient:
        validated_coefficient = _validate_warp_coefficient_form(coefficient)
    else:
        scalar_coefficient = _coerce_nonnegative_real(
            coefficient, "coefficient"
        )
    normalized_time_step = _normalize_time_step(time_step)

    _, n_boxes, n_particles, _, device = _validate_mass_schema(particles)
    if is_per_box_coefficient:
        normalized_coefficient = _validate_per_box_coefficient(
            validated_coefficient,
            n_boxes,
            device,
        )

    particle_concentration = _get_required_field(
        particles,
        "population",
        "particles.population",
    )
    _validate_concentration_schema(
        particle_concentration,
        "particles.population",
        n_boxes,
        device,
        n_particles,
    )
    gas_concentration = _get_required_field(
        gas,
        "concentration",
        "gas.concentration",
    )
    _validate_concentration_schema(
        gas_concentration,
        "gas.concentration",
        n_boxes,
        device,
    )
    _validate_no_overlap((particle_concentration,), (gas_concentration,))
    if is_per_box_coefficient:
        _validate_no_overlap(
            (normalized_coefficient,),
            (particle_concentration, gas_concentration),
        )

    from particula.gpu.kernels._population_validation import (
        array_field,
        reject_writer_aliases,
        validate_population,
    )

    primary = validate_population(particles)
    gas_width = gas_concentration.shape[1]
    protected: tuple[Any, ...] = (
        primary[3],
        primary[4],
        array_field(gas, "molar_mass", (gas_width,), wp.float64, device),
        array_field(
            gas, "vapor_pressure", (n_boxes, gas_width), wp.float64, device
        ),
        array_field(
            gas, "partitioning", (n_boxes, gas_width), wp.int32, device
        ),
    )
    if is_per_box_coefficient:
        protected += (normalized_coefficient,)
    writers: tuple[Any, ...] = (particle_concentration, gas_concentration)
    masses, charge = primary[0], primary[2]
    if resolved:
        writers += (masses, charge)
    else:
        protected += (masses, charge)
    if factors is not None:
        # Caller-owned resident work storage is also a writer.
        from types import SimpleNamespace

        array_field(
            SimpleNamespace(factors=factors),
            "factors",
            (n_boxes,),
            wp.float64,
            device,
        )
        writers += (factors,)
    reject_writer_aliases(writers, protected)

    if (
        n_boxes == 0
        or normalized_time_step == 0.0
        or (not is_per_box_coefficient and scalar_coefficient == 0.0)
    ):
        return _PreparedDilutionCall(
            particles,
            gas,
            validated_coefficient if is_per_box_coefficient else None,
            normalized_time_step,
            particle_concentration,
            masses,
            charge,
            resolved,
            gas_concentration,
            factors,
            n_boxes,
            n_particles,
            gas_concentration.shape[1],
            device,
            True,
        )

    if not is_per_box_coefficient:
        normalized_coefficient = _normalize_coefficient(
            scalar_coefficient,
            n_boxes,
            device,
        )

    if factors is None:
        factors = wp.empty(n_boxes, dtype=wp.float64, device=device)
    return _PreparedDilutionCall(
        particles,
        gas,
        normalized_coefficient,
        normalized_time_step,
        particle_concentration,
        masses,
        charge,
        resolved,
        gas_concentration,
        factors,
        n_boxes,
        n_particles,
        gas_concentration.shape[1],
        device,
        False,
    )


def _enqueue_prepared_dilution_call(
    prepared: _PreparedDilutionCall,
) -> tuple[Any, Any]:
    """Issue only the frozen dilution launches for one prepared call.

    This private enqueue boundary performs no validation, allocation,
    normalization, readback, transfer, synchronization, lookup, rebinding, or
    recovery. Its no-op path is write-free; rollback is not promised after a
    writer launches.

    Args:
        prepared: Validated dilution record produced by
            ``_prepare_dilution_step_gpu``.

    Returns:
        The pinned particle and gas containers, unchanged in identity.
    """
    if prepared.no_op:
        return prepared.particles, prepared.gas
    wp.launch(
        _dilution_factors,
        dim=prepared.n_boxes,
        inputs=[prepared.coefficient, prepared.time_step, prepared.factors],
        device=prepared.device,
    )
    if prepared.n_particles > 0:
        wp.launch(
            _apply_particle_dilution
            if prepared.failure is None
            else _apply_particle_dilution_guarded,
            dim=(prepared.n_boxes, prepared.n_particles),
            inputs=(
                [
                    prepared.particle_concentration,
                    prepared.masses,
                    prepared.charge,
                    prepared.resolved,
                    prepared.coefficient,
                    prepared.factors,
                ]
            )
            + ([] if prepared.failure is None else [prepared.failure]),
            device=prepared.device,
        )
    if prepared.n_gas_species > 0:
        wp.launch(
            _apply_gas_dilution
            if prepared.failure is None
            else _apply_gas_dilution_guarded,
            dim=(prepared.n_boxes, prepared.n_gas_species),
            inputs=(
                [
                    prepared.gas_concentration,
                    prepared.coefficient,
                    prepared.factors,
                ]
            )
            + ([] if prepared.failure is None else [prepared.failure]),
            device=prepared.device,
        )
    return prepared.particles, prepared.gas


def dilution_step_gpu(
    particles: Any,
    gas: Any,
    coefficient: float | Any,
    time_step: float,
) -> tuple[Any, Any]:
    """Prepare and enqueue GPU dilution after complete entry-point preflight.

    The wrapper preserves the direct API while the private prepared record
    isolates validation and allocation from device enqueue. A positive
    resolved count that decays to zero frees its slot, clearing all
    individual masses and charge. Fixed-grid pivots remain unchanged.

    Args:
        particles: Caller-owned particle container with Warp concentration
            storage.
        gas: Caller-owned gas container with Warp concentration storage.
        coefficient: Nonnegative dilution coefficient in ``s^-1``, either a
            scalar or a per-box ``wp.float64`` array.
        time_step: Nonnegative dilution duration in seconds.

    Returns:
        The original ``particles`` and ``gas`` containers, in that order.

    Raises:
        TypeError: If a scalar input has an unsupported type.
        ValueError: If schemas, devices, values, or storage overlap are invalid.
    """
    return _enqueue_prepared_dilution_call(
        _prepare_dilution_step_gpu(particles, gas, coefficient, time_step)
    )
