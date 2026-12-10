"""Define concrete-only GPU-resident sessions and lifecycle bookkeeping.

Immutable carriers retain caller-owned Warp containers and CPU gas-name
metadata. ``setup_resident_session`` is the sole CPU-to-Warp upload boundary;
it preflights locally, then converts particles, gas, and environment once in
that order before publishing an ACTIVE session. Gas names remain CPU metadata.

``ResidentStepGuard`` and ``ResidentStepToken`` track one open timestep for an
exact active session-registry binding. They execute no adapters and perform no
implicit transfer, synchronization, allocation, fallback, or payload work.
Direct owners explicitly classify failures: read-only failures release the open
 token and retain ACTIVE state, while possible post-launch writer failures fault
 the session without rollback. Exact writer and terminal lifecycle events lazily
 notify an attached graph-capture owner to stale and release issued handles.
 ``close`` and ``discard`` only perform terminal lifecycle transitions after the
 guard closes; they never restore, synchronize, or mutate resident payloads.
 Checkpoint, restart, and raw low-level helpers remain separate concrete-only
 boundaries.

Each factory-created session also retains immutable host-only session metadata
stream
metadata. Setup validates that metadata before importing conversion helpers or
uploading CPU carriers; it does not allocate, initialize, inspect, or persist
an RNG sidecar. First coagulation resource acquisition owns that later,
coagulation-only initialization.
"""

from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral, Real
from threading import RLock, get_ident
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from particula.execution import Backend, Device, _isfinite_real

if TYPE_CHECKING:
    from particula.execution.gpu_resources import GPUResourceRegistry
    from particula.gas import EnvironmentData, GasData
    from particula.particles import ParticleData


def _validate_dimension(value: object, name: str, *, positive: bool) -> None:
    """Validate one immutable resident dimension.

    Args:
        value: Candidate dimension value.
        name: Dimension name used in validation errors.
        positive: Whether the value must be greater than zero instead of
            nonnegative.

    Raises:
        TypeError: If ``value`` is not an integral value or is a boolean.
        ValueError: If ``value`` violates its required lower bound.
    """
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integral, not bool.")
    if positive and value <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    if not positive and value < 0:
        raise ValueError(f"{name} must be nonnegative.")


def _validate_gas_names(gas_names: object) -> None:
    """Validate an exact tuple of exact string gas names.

    Args:
        gas_names: Candidate ordered gas-name metadata.

    Raises:
        TypeError: If the metadata is not an exact tuple of exact strings.
    """
    if type(gas_names) is not tuple:
        raise TypeError("gas_names must be an exact tuple.")
    if not all(type(name) is str for name in gas_names):
        raise TypeError("gas_names entries must be exact str instances.")


def _validate_cpu_shape(
    value: object,
    name: str,
    expected_shape: tuple[int, ...],
) -> None:
    """Validate one CPU field shape without reading or copying values.

    Args:
        value: Candidate CPU-backed field.
        name: Field name used in validation errors.
        expected_shape: Required immutable shape.

    Raises:
        ValueError: If the value does not expose the required shape.
    """
    if getattr(value, "shape", None) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}.")


def _require_native_population_kind(particles: "ParticleData") -> None:
    """Reject ambiguous or unsupported population tags before payload access."""
    if particles.distribution_type is None:
        raise ValueError("resident population requires explicit metadata")
    if particles.distribution_type == "continuous_pdf":
        raise ValueError("GPU continuous_pdf populations are unsupported")


def _validate_native_cpu_population(particles: "ParticleData") -> None:
    """Check explicit population admission before upload."""
    _require_native_population_kind(particles)
    with np.errstate(over="ignore", invalid="ignore"):
        density = particles.slot_concentration_density
    if not np.all(np.isfinite(density)):
        raise ValueError("resident population density must be finite")


def _gas_shape(gas: "GasData") -> tuple[int, int]:
    """Validate gas rank before using its independent width."""
    gas_shape = getattr(gas.concentration, "shape", None)
    if not isinstance(gas_shape, tuple) or len(gas_shape) != 2:
        raise ValueError("gas.concentration must have shape (B, G).")
    return gas_shape


def _preflight_cpu_session(
    particles: object,
    gas: object,
    environment: object,
    device: object,
) -> tuple[
    "ParticleData",
    "GasData",
    "EnvironmentData",
    "ResidentDimensions",
    tuple[str, ...],
]:
    """Validate the CPU state before binding it to a Warp session.

    Args:
        particles: Candidate CPU particle population.
        gas: CPU gas state with ordered material names.
        environment: CPU per-box environment.
        device: Previously capability-checked Warp device descriptor.

    Returns:
        Validated particles, gas, environment, resident dimensions and ordered
        gas names.

    Raises:
        TypeError: A supplied device or CPU container has the wrong type.
        ValueError: The backend, population metadata or array layout is
            unsupported.
        NotImplementedError: The particle population uses statistical storage.
    """
    if type(device) is not Device:
        raise TypeError("device must be an exact Device.")
    if device.backend is not Backend.WARP:
        raise ValueError("device.backend must be Backend.WARP.")

    from particula.gas import EnvironmentData, GasData
    from particula.particles import ParticleData
    from particula.particles.statistical_particle_data import (
        _reject_statistical_dynamics,
    )

    _reject_statistical_dynamics(particles, "prepared dynamics")
    if not isinstance(particles, ParticleData):
        raise TypeError("particles must be a ParticleData.")
    _require_native_population_kind(particles)
    if not isinstance(gas, GasData):
        raise TypeError("gas must be a GasData.")
    if not isinstance(environment, EnvironmentData):
        raise TypeError("environment must be an EnvironmentData.")

    masses_shape = getattr(particles.masses, "shape", None)
    if not isinstance(masses_shape, tuple) or len(masses_shape) != 3:
        raise ValueError("particles.masses must have rank 3.")
    gas_shape = _gas_shape(gas)
    dimensions = ResidentDimensions(
        *masses_shape,
        gas_shape[1],
    )
    boxes = dimensions.n_boxes
    if boxes == 0:
        raise ValueError(
            "n_boxes must be greater than zero for resident sessions."
        )
    particle_count = dimensions.n_particles
    species = dimensions.n_species

    _validate_cpu_shape(
        particles.population,
        "particles.population",
        (boxes, particle_count),
    )
    _validate_cpu_shape(
        particles.charge,
        "particles.charge",
        (boxes, particle_count),
    )
    _validate_cpu_shape(particles.density, "particles.density", (species,))
    _validate_cpu_shape(particles.volume, "particles.volume", (boxes,))
    _validate_cpu_shape(
        gas.molar_mass, "gas.molar_mass", (dimensions.gas_species,)
    )
    _validate_cpu_shape(
        gas.partitioning, "gas.partitioning", (dimensions.gas_species,)
    )
    _validate_cpu_shape(
        gas.concentration,
        "gas.concentration",
        (boxes, dimensions.gas_species),
    )
    if isinstance(gas.name, str):
        raise TypeError("gas.name must be an ordered collection of strings.")
    if len(gas.name) != dimensions.gas_species:
        raise ValueError("gas.name length must match n_species.")
    _validate_cpu_shape(
        environment.temperature,
        "environment.temperature",
        (boxes,),
    )
    _validate_cpu_shape(
        environment.pressure,
        "environment.pressure",
        (boxes,),
    )
    _validate_cpu_shape(
        environment.saturation_ratio,
        "environment.saturation_ratio",
        (boxes, dimensions.gas_species),
    )
    gas_names = tuple(gas.name)
    _validate_gas_names(gas_names)
    _validate_native_cpu_population(particles)
    return particles, gas, environment, dimensions, gas_names


@dataclass(frozen=True)
class ResidentDimensions:
    """Declare immutable dimensions for caller-owned resident state.

    Attributes:
        n_boxes: Nonnegative number of resident boxes.
        n_particles: Nonnegative fixed particle capacity per box.
        n_species: Nonnegative number of particle material species.
        n_gas_species: Explicit independent nonnegative gas width.
    """

    n_boxes: int
    n_particles: int
    n_species: int
    n_gas_species: int

    @property
    def gas_species(self) -> int:
        """Return the explicitly declared independent gas width."""
        return self.n_gas_species

    def __post_init__(self) -> None:
        """Validate the immutable resident dimensions.

        Raises:
            TypeError: If a dimension is not an integral value or is boolean.
            ValueError: If a dimension violates its required lower bound.
        """
        _validate_dimension(self.n_boxes, "n_boxes", positive=False)
        _validate_dimension(self.n_particles, "n_particles", positive=False)
        _validate_dimension(self.n_species, "n_species", positive=False)
        _validate_dimension(self.n_gas_species, "n_gas_species", positive=False)


@dataclass(frozen=True)
class ResidentStreamMetadata:
    """Retain immutable host-only session metadata stream identity for one
        session.

    This metadata validates session metadata root-seed, logical-box-ID, and
    lane-permutation
    rules without importing Warp. It identifies a future resident coagulation
    stream but does not allocate, initialize, inspect, reset, synchronize, or
    persist any native RNG state.

    Attributes:
        n_boxes: Number of resident boxes represented by the metadata.
        root_seed: Unsigned session metadata root seed.
        logical_box_ids: Unique logical identifiers in box order.
        lanes: session metadata lane permutation for the resident boxes.
    """

    n_boxes: int
    root_seed: int
    logical_box_ids: tuple[str, ...]
    lanes: tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate the host-only session metadata stream manifest metadata.

        Raises:
            TypeError: If metadata fields have invalid exact container or scalar
                types.
            ValueError: If the seed, ID uniqueness, lengths, or lane permutation
                violates the session metadata contract.
        """
        from particula.execution.rng import MAX_ROOT_SEED

        _validate_dimension(self.n_boxes, "n_boxes", positive=False)
        self._validate_root_seed(MAX_ROOT_SEED)
        self._validate_stream_arrays()

    def _validate_root_seed(self, maximum: int) -> None:
        """Validate the immutable root seed against the session metadata
        unsigned range.
        """
        if isinstance(self.root_seed, bool) or not isinstance(
            self.root_seed, Integral
        ):
            raise TypeError("root_seed must be a non-boolean Integral.")
        if not 0 <= self.root_seed <= maximum:
            raise ValueError(f"root_seed must be in [0, {maximum}].")

    def _validate_stream_arrays(self) -> None:
        """Validate logical IDs and lane ordering against the box count."""
        if type(self.logical_box_ids) is not tuple:
            raise TypeError("logical_box_ids must be an exact tuple.")
        if type(self.lanes) is not tuple:
            raise TypeError("lanes must be an exact tuple.")
        if (
            len(self.logical_box_ids) != self.n_boxes
            or len(self.lanes) != self.n_boxes
        ):
            raise ValueError(
                "logical_box_ids and lanes must have n_boxes entries."
            )
        from particula.execution.rng import _validate_logical_box_id

        for logical_box_id in self.logical_box_ids:
            _validate_logical_box_id(logical_box_id, "logical_box_ids entries")
        if len(set(self.logical_box_ids)) != self.n_boxes:
            raise ValueError("logical_box_ids must be unique.")
        for lane in self.lanes:
            if isinstance(lane, bool) or not isinstance(lane, Integral):
                raise TypeError("lanes entries must be a non-boolean Integral.")
        if set(self.lanes) != set(range(self.n_boxes)):
            raise ValueError("lanes must be a permutation of range(n_boxes).")


class ResidentLifecycle(Enum):
    """Declare resident lifecycle vocabulary.

    ``ResidentSession`` starts ACTIVE. Checkpoint finalization transitions
    ACTIVE to FINALIZED after caching an immutable checkpoint. A direct owner
    can transition ACTIVE to FAULTED after a writer may have launched; close or
    discard transitions ACTIVE or FAULTED to CLOSED. Faulting and closing do
    not roll back resident payloads.
    """

    ACTIVE = "active"
    FAULTED = "faulted"
    FINALIZED = "finalized"
    CLOSED = "closed"


class _ResidentOperationOutcome(Enum):
    """Classify an operation-owner failure without inspecting its exception.

    Direct operation owners must explicitly select this classification. A
    read-only failure leaves a successfully aborted session active; a failure
    after a writer may have launched faults it because resident payload mutation
    is observable and no rollback is available.
    """

    READ_ONLY = "read_only"
    WRITER_MAY_HAVE_LAUNCHED = "writer_may_have_launched"


@dataclass(frozen=True)
class ResidentMetadata:
    """Retain declared Warp-device and ordered gas-name metadata by identity.

    Attributes:
        device: Exact Warp-backed execution device declaration.
        gas_names: Ordered caller-declared gas names; entries are not inspected
            or normalized at this boundary.
        stream: Immutable host-only session metadata stream identity matching
            resident boxes.
    """

    device: Device
    gas_names: tuple[str, ...]
    stream: ResidentStreamMetadata = ResidentStreamMetadata(0, 0, (), ())
    distribution_type: str = ""

    def __post_init__(self) -> None:
        """Validate fixed-cost metadata declarations without normalizing names.

        Raises:
            TypeError: If the device or name tuple has the wrong type.
            ValueError: If the device does not declare the Warp backend.
        """
        if type(self.device) is not Device:
            raise TypeError("device must be an exact Device.")
        if self.device.backend is not Backend.WARP:
            raise ValueError("device.backend must be Backend.WARP.")
        _validate_gas_names(self.gas_names)
        if self.distribution_type not in (
            "discrete",
            "particle_resolved",
        ):
            raise ValueError("resident distribution_type is unsupported.")
        if type(self.stream) is not ResidentStreamMetadata:
            raise TypeError("stream must be an exact ResidentStreamMetadata.")
        self.stream.__post_init__()


def _validate_array(
    name: str,
    array: Any,
    dtype: Any,
    shape: tuple[int, ...],
    device: Any,
) -> None:
    """Validate only one Warp primary-array metadata declaration.

    Args:
        name: Fully qualified primary-array name for validation errors.
        array: Candidate Warp array whose metadata is inspected.
        dtype: Required Warp dtype.
        shape: Required immutable array shape.
        device: Required shared Warp device.

    Raises:
        ValueError: If the array metadata is absent or differs from the schema.
    """
    if not all(
        hasattr(array, attribute) for attribute in ("dtype", "shape", "device")
    ):
        raise ValueError(f"{name} must be a Warp array.")
    if array.dtype != dtype:
        raise ValueError(f"{name} must use dtype {dtype}.")
    if type(array.shape) is not tuple:
        raise ValueError(f"{name} must provide a tuple shape.")
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}.")
    if array.device != device:
        raise ValueError(f"{name} device must match particles.masses device.")
    if not (
        type(array).__module__.startswith("warp")
        and type(array).__name__ == "array"
    ):
        raise ValueError(f"{name} must be a Warp array.")
    _validate_contiguous_array(
        name,
        array,
        shape,
        8 if getattr(dtype, "__name__", None) == "float64" else 4,
    )


def _validate_contiguous_array(
    name: str,
    array: Any,
    shape: tuple[int, ...],
    item_size: int,
) -> None:
    """Validate contiguous-stride primary metadata and nonempty pointers.

    Args:
        name: Fully qualified array name used in validation errors.
        array: Candidate Warp array.
        shape: Required immutable shape.
        item_size: Element size in bytes.

    Raises:
        ValueError: If the array is not contiguous or its nonempty storage has
            invalid pointer, alignment, or capacity metadata. Canonical empty
            schemas require no pointer.
    """
    expected: list[int] = []
    stride = item_size
    for length in reversed(shape):
        expected.insert(0, stride)
        stride *= length
    if getattr(array, "strides", None) != tuple(expected):
        raise ValueError(f"{name} must be contiguous.")
    count = 1
    for length in shape:
        count *= length
    if count == 0:
        return
    pointer = getattr(array, "ptr", None)
    if not isinstance(pointer, Integral) or pointer <= 0:
        raise ValueError(f"{name} must have a valid pointer.")
    if pointer % item_size:
        raise ValueError(f"{name} pointer must be {item_size}-byte aligned.")
    capacity = getattr(array, "capacity", None)
    required = count * item_size
    if (
        isinstance(capacity, bool)
        or not isinstance(capacity, Integral)
        or capacity < required
        or capacity % item_size
    ):
        raise ValueError(
            f"{name} must have sufficient integral storage capacity."
        )


def _validate_generated_containers(
    particles: object,
    gas: object,
    environment: object,
) -> None:
    """Validate generated Warp structs without reading their payloads.

    Args:
        particles: Candidate generated particle container.
        gas: Candidate generated gas container.
        environment: Candidate generated environment container.

    Raises:
        TypeError: If a container is not its required generated Warp struct.
    """
    from particula.gpu.warp_types import (
        WarpEnvironmentData,
        WarpGasData,
        WarpParticleData,
    )

    particle_type = cast(Any, WarpParticleData).cls
    gas_type = cast(Any, WarpGasData).cls
    environment_type = cast(Any, WarpEnvironmentData).cls
    if not isinstance(particles, particle_type):
        raise TypeError("particles must be a WarpParticleData.")
    if not isinstance(gas, gas_type):
        raise TypeError("gas must be a WarpGasData.")
    if not isinstance(environment, environment_type):
        raise TypeError("environment must be a WarpEnvironmentData.")


def _validate_schema(
    particles: object,
    gas: object,
    environment: object,
    dimensions: ResidentDimensions,
    metadata: ResidentMetadata,
    wp: Any,
) -> None:
    """Validate fixed primary schemas and shared Warp-device metadata.

    Args:
        particles: Validated generated particle container.
        gas: Validated generated gas container.
        environment: Validated generated environment container.
        dimensions: Declared resident dimensions to match the particle schema.
        metadata: Declared device metadata to match the shared Warp device.
        wp: Lazily imported Warp module.

    Raises:
        ValueError: If a primary array has incompatible metadata or device.
    """
    masses = cast(Any, particles).masses
    if not all(
        hasattr(masses, attribute) for attribute in ("dtype", "shape", "device")
    ):
        raise ValueError("particles.masses must be a Warp array.")
    if masses.dtype != wp.float64:
        raise ValueError(f"particles.masses must use dtype {wp.float64}.")
    if type(masses.shape) is not tuple:
        raise ValueError("particles.masses must provide a tuple shape.")
    if len(masses.shape) != 3:
        raise ValueError("particles.masses must have rank 3.")
    dimensions_from_masses = ResidentDimensions(
        *masses.shape, dimensions.n_gas_species
    )
    if dimensions_from_masses != dimensions:
        raise ValueError(
            "particles.masses shape must match ResidentDimensions."
        )
    device = masses.device
    boxes = dimensions_from_masses.n_boxes
    particle_count = dimensions_from_masses.n_particles
    species = dimensions_from_masses.n_species
    _validate_array(
        "particles.masses",
        masses,
        wp.float64,
        (boxes, particle_count, species),
        device,
    )
    _validate_array(
        "particles.population",
        cast(Any, particles).population,
        wp.float64,
        (boxes, particle_count),
        device,
    )
    _validate_array(
        "particles.charge",
        cast(Any, particles).charge,
        wp.float64,
        (boxes, particle_count),
        device,
    )
    _validate_array(
        "particles.density",
        cast(Any, particles).density,
        wp.float64,
        (species,),
        device,
    )
    _validate_array(
        "particles.volume",
        cast(Any, particles).volume,
        wp.float64,
        (boxes,),
        device,
    )
    _validate_array(
        "gas.molar_mass",
        cast(Any, gas).molar_mass,
        wp.float64,
        (dimensions.gas_species,),
        device,
    )
    _validate_array(
        "gas.concentration",
        cast(Any, gas).concentration,
        wp.float64,
        (boxes, dimensions.gas_species),
        device,
    )
    _validate_array(
        "gas.vapor_pressure",
        cast(Any, gas).vapor_pressure,
        wp.float64,
        (boxes, dimensions.gas_species),
        device,
    )
    _validate_array(
        "gas.partitioning",
        cast(Any, gas).partitioning,
        wp.int32,
        (boxes, dimensions.gas_species),
        device,
    )
    _validate_array(
        "environment.temperature",
        cast(Any, environment).temperature,
        wp.float64,
        (boxes,),
        device,
    )
    _validate_array(
        "environment.pressure",
        cast(Any, environment).pressure,
        wp.float64,
        (boxes,),
        device,
    )
    _validate_array(
        "environment.saturation_ratio",
        cast(Any, environment).saturation_ratio,
        wp.float64,
        (boxes, dimensions.gas_species),
        device,
    )
    if str(device) != metadata.device.native:
        raise ValueError(
            "particles.masses device must match metadata.device.native."
        )
    from particula.gpu.population_metadata import particle_distribution_type

    if particle_distribution_type(particles) != metadata.distribution_type:
        raise ValueError("particle population metadata does not match session.")
    _reject_primary_aliases(particles, gas, environment)


def _reject_primary_aliases(
    particles: object, gas: object, environment: object
) -> None:
    """Reject overlapping primary storage before publishing a session."""
    arrays = (
        cast(Any, particles).masses,
        cast(Any, particles).population,
        cast(Any, particles).charge,
        cast(Any, particles).density,
        cast(Any, particles).volume,
        cast(Any, gas).molar_mass,
        cast(Any, gas).concentration,
        cast(Any, gas).vapor_pressure,
        cast(Any, gas).partitioning,
        cast(Any, environment).temperature,
        cast(Any, environment).pressure,
        cast(Any, environment).saturation_ratio,
    )
    ranges: list[tuple[int, int] | None] = []
    for array in arrays:
        count = 1
        for length in array.shape:
            count *= length
        if count == 0:
            ranges.append(None)
            continue
        item_size = 8 if array.dtype.__name__ == "float64" else 4
        ranges.append((array.ptr, array.ptr + count * item_size))
    for index, left in enumerate(ranges):
        if left is None:
            continue
        for right in ranges[index + 1 :]:
            if right is not None and left[0] < right[1] and right[0] < left[1]:
                raise ValueError("resident primary arrays must not alias.")


def _validate_resident_carriers(
    dimensions: object,
    metadata: object,
    lifecycle: object,
) -> tuple[ResidentDimensions, ResidentMetadata, ResidentLifecycle]:
    """Validate exact resident carrier declarations.

    Args:
        dimensions: Declared resident dimensions.
        metadata: Declared resident metadata.
        lifecycle: Declared lifecycle value.

    Returns:
        The validated resident carriers.
    """
    if type(dimensions) is not ResidentDimensions:
        raise TypeError("dimensions must be an exact ResidentDimensions.")
    dimensions.__post_init__()
    if type(metadata) is not ResidentMetadata:
        raise TypeError("metadata must be an exact ResidentMetadata.")
    if type(metadata.device) is not Device:
        raise TypeError("device must be an exact Device.")
    if metadata.device.backend is not Backend.WARP:
        raise ValueError("device.backend must be Backend.WARP.")
    _validate_gas_names(metadata.gas_names)
    metadata.__post_init__()
    if len(metadata.gas_names) != dimensions.gas_species:
        raise ValueError("metadata.gas_names length must match n_species.")
    if metadata.stream.n_boxes not in (0, dimensions.n_boxes):
        raise ValueError(
            "metadata.stream.n_boxes must match dimensions.n_boxes."
        )
    if type(lifecycle) is not ResidentLifecycle:
        raise TypeError("lifecycle must be an exact ResidentLifecycle.")
    return (
        cast(ResidentDimensions, dimensions),
        cast(ResidentMetadata, metadata),
        cast(ResidentLifecycle, lifecycle),
    )


def _validate_resident_imports() -> Any:
    """Import Warp for resident checks and preserve missing-runtime errors.

    Returns:
        The imported Warp module.

    Raises:
        RuntimeError: If Warp is unavailable.
        ModuleNotFoundError: If a different import name is missing.
    """
    try:
        import warp as wp
    except ModuleNotFoundError as error:
        if error.name != "warp":
            raise
        raise RuntimeError(
            "ResidentSession requires the optional Warp runtime."
        ) from error
    return wp


@dataclass(frozen=True, eq=False)
class ResidentSession:
    """Retain one validated caller-owned GPU-resident session by identity.

    Construction performs only O(1) schema and device metadata validation. It
    neither reads resident payloads nor transfers, allocates, synchronizes,
    schedules, or operates on the retained lifecycle state. Concrete-only
    checkpoint methods bind exact session, registry, and guard identities;
    checkpoint is nonterminal, whereas successful finalization caches a
    checkpoint and makes the session FINALIZED. They neither select a device nor
    provide migration, CPU fallback, or rollback after launched device work.

    Attributes:
        particles: Caller-owned generated Warp particle container.
        gas: Caller-owned generated Warp gas container.
        environment: Caller-owned generated Warp environment container.
        dimensions: Immutable dimensions that describe the retained containers.
        metadata: Immutable device, gas-name, and host-only stream metadata.
        lifecycle: Current lifecycle value. Checkpoint finalization can change
            ACTIVE to FINALIZED; classified writer failures can fault ACTIVE;
            and close or discard can close ACTIVE or FAULTED.
    """

    particles: object
    gas: object
    environment: object
    dimensions: ResidentDimensions
    metadata: ResidentMetadata
    lifecycle: ResidentLifecycle
    _lifecycle_lock: Any = field(init=False, repr=False, compare=False)
    _terminal_intent: tuple[str, object, int] | None = field(
        init=False, repr=False, compare=False, default=None
    )
    _native_operation: object | None = field(
        init=False, repr=False, compare=False, default=None
    )

    def __post_init__(self) -> None:
        """Perform ordered O(1) metadata-only resident-session preflight.

        Raises:
            TypeError: If carrier, lifecycle, or generated container types are
                invalid.
            ValueError: If declared metadata, schema, or device values disagree.
            RuntimeError: If resident validation requires an unavailable Warp
                runtime.
        """
        (
            dimensions,
            metadata,
            lifecycle,
        ) = _validate_resident_carriers(
            self.dimensions, self.metadata, self.lifecycle
        )
        if self.particles is self.gas:
            raise ValueError("particles and gas must not be identical.")
        if self.particles is self.environment:
            raise ValueError("particles and environment must not be identical.")
        if self.gas is self.environment:
            raise ValueError("gas and environment must not be identical.")
        wp = _validate_resident_imports()
        _validate_generated_containers(
            self.particles, self.gas, self.environment
        )
        _validate_schema(
            self.particles,
            self.gas,
            self.environment,
            dimensions,
            metadata,
            wp,
        )
        # Registry validation deliberately re-runs ``__post_init__`` to detect
        # fabricated frozen carriers. Preserve live synchronization state on
        # those validation passes instead of silently replacing the lock and
        # forgetting an admitted operation.
        if not hasattr(self, "_lifecycle_lock"):
            object.__setattr__(self, "_lifecycle_lock", RLock())
            object.__setattr__(self, "_terminal_intent", None)
            object.__setattr__(self, "_native_operation", None)

    def _acquire_native_operation(self, kind: str) -> object:
        """Acquire this session's private capture/replay lifecycle lease."""
        with self._lifecycle_lock:
            if (
                self.lifecycle is not ResidentLifecycle.ACTIVE
                or self._terminal_intent is not None
            ):
                raise ValueError(
                    "resident session is entering a terminal state."
                )
            if self._native_operation is not None:
                raise RuntimeError(
                    "A native resident operation is already active."
                )
            lease = (kind, get_ident(), object())
            object.__setattr__(self, "_native_operation", lease)
            return lease

    def _release_native_operation(self, lease: object) -> None:
        """Release the exact private capture/replay lifecycle lease."""
        with self._lifecycle_lock:
            if self._native_operation != lease:
                return
            object.__setattr__(self, "_native_operation", None)

    def _begin_terminal_transition(self, intent: str) -> object:
        """Publish terminal intent before any caller-controlled callback."""
        with self._lifecycle_lock:
            if self._terminal_intent is not None:
                raise RuntimeError("A resident terminal transition is active.")
            if self._native_operation is not None:
                raise RuntimeError("A native resident operation is active.")
            token = object()
            object.__setattr__(
                self, "_terminal_intent", (intent, token, get_ident())
            )
            return token

    def _end_terminal_transition(self, token: object) -> None:
        """Clear the exact private terminal-transition intent."""
        with self._lifecycle_lock:
            current = self._terminal_intent
            if current is None:
                return
            if current[1] is not token:
                raise ValueError("resident terminal transition does not match.")
            object.__setattr__(self, "_terminal_intent", None)

    def _checkpoint_controller(
        self, registry: "GPUResourceRegistry", guard: "ResidentStepGuard"
    ) -> Any:
        """Return the exact checkpoint controller bound to this session.

        The controller is intentionally attached outside the frozen data-carrier
        fields so construction remains a metadata-only operation. Its binding is
        exact: a different registry or guard is rejected rather than rebinding
        the session or transferring ownership.
        """
        from particula.execution.checkpoint import ResidentCheckpointController

        controller = getattr(self, "_resident_checkpoint_controller", None)
        if controller is None:
            controller = ResidentCheckpointController(self, registry, guard)
            object.__setattr__(
                self, "_resident_checkpoint_controller", controller
            )
        elif (
            controller._registry is not registry
            or controller._guard is not guard
        ):
            raise ValueError("checkpoint controller binding does not match.")
        return controller

    def checkpoint(
        self, registry: "GPUResourceRegistry", guard: "ResidentStepGuard"
    ) -> Any:
        """Create a nonterminal immutable in-memory resident checkpoint.

        The session, registry, and closed guard must be the controller's exact
        active binding. The returned concrete-only record owns detached host
        inspection carriers and canonical primary/sidecar bytes; this session
        and all resident identities remain active and caller-owned.

        Args:
            registry: Exact registry pinned to this active session.
            guard: Exact closed guard bound to the same session and registry.

        Returns:
            A fresh immutable checkpoint record.
        """
        return self._checkpoint_controller(registry, guard).checkpoint()

    def finalize(
        self, registry: "GPUResourceRegistry", guard: "ResidentStepGuard"
    ) -> Any:
        """Create or return the terminal cached resident checkpoint.

        The first successful call snapshots the exact active binding, caches the
        resulting record, and transitions this session to FINALIZED. Later calls
        return that identical record without further device work. A failure
        before the transition leaves this session active; no rollback is
        guaranteed after an already-launched device operation.

        Args:
            registry: Exact registry pinned to this active session.
            guard: Exact closed guard bound to the same session and registry.

        Returns:
            The immutable cached terminal checkpoint.
        """
        return self._checkpoint_controller(registry, guard).finalize()

    def inspect_streams(
        self, registry: "GPUResourceRegistry", guard: "ResidentStepGuard"
    ) -> Any:
        """Return immutable metadata for published binding RNG streams."""
        _validate_active_stream_binding(self, registry, guard)
        return registry.inspect_published_streams(self)

    def initialize_streams(
        self,
        registry: "GPUResourceRegistry",
        guard: "ResidentStepGuard",
        *,
        process_ids: tuple[str, ...] | None = None,
        logical_box_ids: tuple[str, ...] | None = None,
    ) -> None:
        """Explicitly reinitialize selected published resident RNG streams.

        The exact active session, registry, and closed guard are validated
        before stream work. A stream-writer failure faults the exact binding
        and notifies any attached graph-capture owner; no rollback is promised.

        Args:
            registry: Exact registry pinned to this active session.
            guard: Exact closed guard bound to this session and registry.
            process_ids: Optional published processes to initialize.
            logical_box_ids: Optional stable logical box IDs to initialize.

        Raises:
            TypeError: If the binding or stream selection has an invalid type.
            ValueError: If the binding, lifecycle, or stream selection is
                invalid.
            BaseException: Propagates a stream-writer failure after faulting the
                binding.
        """
        _validate_active_stream_binding(self, registry, guard)
        registry.initialize_published_streams(
            self,
            guard=guard,
            process_ids=process_ids,
            logical_box_ids=logical_box_ids,
        )

    def reset_streams(
        self,
        registry: "GPUResourceRegistry",
        guard: "ResidentStepGuard",
        *,
        process_ids: tuple[str, ...] | None = None,
        logical_box_ids: tuple[str, ...] | None = None,
    ) -> None:
        """Alias :meth:`initialize_streams` for deliberate stream resets."""
        self.initialize_streams(
            registry,
            guard,
            process_ids=process_ids,
            logical_box_ids=logical_box_ids,
        )

    def _finalize_checkpoint(self) -> None:
        """Transition this exact active session to its terminal lifecycle.

        This checkpoint-only helper performs no transfer, allocation, or
        payload mutation.  Its narrow transition prevents a controller from
        silently overwriting any lifecycle state other than ``ACTIVE``.
        """
        if self.lifecycle is not ResidentLifecycle.ACTIVE:
            raise ValueError("session.lifecycle must be ACTIVE.")
        object.__setattr__(self, "lifecycle", ResidentLifecycle.FINALIZED)

    def close(
        self, registry: "GPUResourceRegistry", guard: "ResidentStepGuard"
    ) -> None:
        """Terminally discard this binding without touching resident payloads.

        An active session validates its exact pinned binding once and requires a
        closed guard before becoming CLOSED. A faulted session uses only exact
        identity checks because active-only registry validation is deliberately
        unavailable after a possible writer failure. CLOSED and FINALIZED are
        idempotent write-free no-ops. Finalization retains its cached
         checkpoint. If attached graph-handle teardown fails, the session closes
         and the teardown error propagates.

        Args:
            registry: Exact registry pinned to this session.
            guard: Exact closed guard bound to this session and registry.

        Raises:
            TypeError: If the registry or guard is not an exact concrete type.
            ValueError: If the binding is wrong or the lifecycle is invalid.
            RuntimeError: If a resident timestep remains open.
            BaseException: Propagates an attached graph-handle teardown failure
                after transitioning this session to CLOSED.
        """
        with self._lifecycle_lock:
            if self.lifecycle in {
                ResidentLifecycle.CLOSED,
                ResidentLifecycle.FINALIZED,
            }:
                return
        _validate_terminal_binding(self, registry, guard)
        terminal_token = self._begin_terminal_transition("close")
        transitioned = False
        try:
            if self.lifecycle is ResidentLifecycle.ACTIVE:
                registry.validate_pinned_session(self)
            elif self.lifecycle is not ResidentLifecycle.FAULTED:
                raise ValueError("session.lifecycle must be ACTIVE or FAULTED.")
            registry.assert_step_closed()
            # Make terminal intent observable before caller-controlled release.
            object.__setattr__(self, "lifecycle", ResidentLifecycle.CLOSED)
            transitioned = True
            _notify_resident_graph_capture(
                self, registry, guard, "session_closed"
            )
        finally:
            if transitioned:
                object.__setattr__(self, "lifecycle", ResidentLifecycle.CLOSED)
            self._end_terminal_transition(terminal_token)

    def discard(
        self, registry: "GPUResourceRegistry", guard: "ResidentStepGuard"
    ) -> None:
        """Discard this binding using the same terminal semantics as ``close``.

        This alias only changes lifecycle state when ``close`` permits it. It
        does not restore, synchronize, allocate, or mutate resident payloads.

        Args:
            registry: Exact registry pinned to this session.
            guard: Exact closed guard bound to this session and registry.

        Raises:
            TypeError: If the registry or guard is not an exact concrete type.
            ValueError: If the binding is wrong or the lifecycle is invalid.
            RuntimeError: If a resident timestep remains open.
        """
        self.close(registry, guard)


@dataclass(frozen=True, eq=False)
class ResidentStepToken:
    """Retain one guard-owned timestep identity and validated duration.

    A token is opaque to scheduler callers. ``complete_step`` accepts only the
    exact outstanding token by identity. Its private origin and duration fields
    are guard bookkeeping, not a process-execution interface.
    This concrete-only token does not execute work, transfer data, synchronize,
    allocate resources, or provide a fallback.

    Attributes:
        _guard: Guard that created this token.
        _duration: Validated nonnegative finite duration retained without
            coercion.
    """

    _guard: object
    _duration: Any


class ResidentStepGuard:
    """Track one open timestep for one pinned active resident session.

    The guard retains one exact :class:`ResidentSession` and
    :class:`GPUResourceRegistry` binding by identity. A successful
    :meth:`begin_step` creates the sole open token; only successful matching
    :meth:`complete_step` advances completed-step and simulated-time metadata.
    The private failure seam can instead abort the exact token without advancing
    either counter.

    This concrete-only scheduler bookkeeping does not execute adapters,
    transfer or restore data, synchronize Warp, acquire sidecars, resize
    resident state, evolve the environment, or provide a CPU fallback. Future
    checkpoint, finalize, close, conversion, resize, rebind, and fault
    boundaries must call :meth:`assert_step_closed` before their own work. The
    gate does not intercept callers that bypass those lifecycle boundaries with
    raw low-level helpers.
    """

    def __init__(
        self, session: ResidentSession, registry: "GPUResourceRegistry"
    ) -> None:
        """Create a closed guard for one exact active session-registry binding.

        Construction validates the pinned binding without acquiring sidecars or
        executing, transferring, synchronizing, or mutating resident state.

        Args:
            session: Exact active resident session retained by ``registry``.
            registry: Exact resource registry pinned to ``session``.

        Raises:
            TypeError: If either argument is not its exact concrete type.
            ValueError: If the registry does not retain ``session`` or its
                active metadata-only signature is invalid.
        """
        from particula.execution.gpu_resources import GPUResourceRegistry

        if type(session) is not ResidentSession:
            raise TypeError("session must be an exact ResidentSession.")
        if type(registry) is not GPUResourceRegistry:
            raise TypeError("registry must be an exact GPUResourceRegistry.")
        registry.validate_pinned_session(session)
        self._session = session
        self._registry = registry
        self._open_token: ResidentStepToken | None = None
        self._completed_steps = 0
        # ``numbers.Real`` lacks static numeric-tower support in mypy. Values
        # enter only through ``_validate_duration``, which enforces the runtime
        # Real invariant while preserving finite Rational values without casts.
        self._simulated_time: Any = 0

    @property
    def completed_steps(self) -> int:
        """Return the number of successfully completed guarded timesteps.

        Returns:
            Count advanced only after successful matching completion.
        """
        return self._completed_steps

    @property
    def simulated_time(self) -> Real:
        """Return the sum of successfully completed timestep durations.

        Returns:
            Uncoerced-real sum advanced only after successful matching
            completion.
        """
        return cast(Real, self._simulated_time)

    @staticmethod
    def _validate_duration(duration: object) -> Any:
        """Validate one nonnegative finite real duration without coercion.

        Args:
            duration: Candidate timestep duration.

        Returns:
            The validated duration unchanged.

        Raises:
            TypeError: If the duration is boolean or not a real number.
            ValueError: If the duration is negative or non-finite.
        """
        if isinstance(duration, bool) or not isinstance(duration, Real):
            raise TypeError("duration must be a non-boolean real.")
        if not _isfinite_real(duration) or duration < 0:
            raise ValueError("duration must be finite and nonnegative.")
        return duration

    def begin_step(self, duration: object) -> ResidentStepToken:
        """Open and return the sole token for a validated timestep duration.

        The guard validates duration before its pinned active session-registry
        binding. It performs bookkeeping only; callers execute any process work
        outside this method and must complete the returned exact token only
        after that work succeeds.

        Args:
            duration: Nonnegative finite real timestep duration.

        Returns:
            The new opaque token for the sole open timestep.

        Raises:
            TypeError: If ``duration`` is boolean or not a real number.
            ValueError: If ``duration`` is invalid or the pinned session binding
                is no longer valid and active.
            RuntimeError: If another timestep is already open.
        """
        validated_duration = self._validate_duration(duration)
        with self._session._lifecycle_lock:
            if self._session._terminal_intent is not None:
                raise ValueError(
                    "resident session is entering a terminal state."
                )
            self._registry.validate_pinned_session(self._session)
            if self._open_token is not None:
                raise RuntimeError("A resident timestep is already open.")
            token = ResidentStepToken(self, validated_duration)
            self._registry.reserve_open_step(token)
            self._open_token = token
            return token

    def complete_step(self, token: ResidentStepToken) -> None:
        """Complete the exact outstanding token and advance bookkeeping.

        Completed-step count and simulated time change only after the current
        pinned binding validates and ``token`` is the exact open token. This
        method executes no adapter and supplies no failure recovery or rollback
        for external process work.

        Args:
            token: Exact opaque token returned by this guard's open step.

        Raises:
            ValueError: If the pinned session binding is invalid or ``token``
                does not match the open token by identity.
            RuntimeError: If no timestep is open.
        """
        self._registry.validate_pinned_session(self._session)
        if self._open_token is None:
            raise RuntimeError("No resident timestep is open.")
        if token is not self._open_token:
            raise ValueError("token does not match the open resident timestep.")
        if token is not self._registry._open_step_token:
            raise ValueError("token does not match the open resident timestep.")
        simulated_time = self._simulated_time + token._duration
        if not _isfinite_real(simulated_time) or simulated_time < 0:
            raise ValueError("completed simulated time must be finite.")
        self._completed_steps += 1
        self._simulated_time = simulated_time
        self._open_token = None
        self._registry.release_open_step(token)

    def _abort_step(self, token: ResidentStepToken) -> None:
        """Release an exact open token without advancing timestep bookkeeping.

        This private failure seam only closes the token held by this guard and
        its pinned registry. It does not execute work, allocate, transfer,
        synchronize, or roll back any device payload mutation.

        Args:
            token: Exact outstanding token owned by this guard.

        Raises:
            ValueError: If the active pinned binding or token identity is
                invalid.
            RuntimeError: If no resident timestep is open.
        """
        self._registry.validate_pinned_session(self._session)
        if self._open_token is None:
            raise RuntimeError("No resident timestep is open.")
        if token is not self._open_token:
            raise ValueError("token does not match the open resident timestep.")
        if token is not self._registry._open_step_token:
            raise ValueError("token does not match the open resident timestep.")
        self._open_token = None
        self._registry.release_open_step(token)

    def assert_step_closed(self) -> None:
        """Reject a lifecycle boundary while a guarded timestep remains open.

        Future checkpoint, finalize, close, conversion, resize, rebind, and
        fault boundaries must call this side-effect-free gate before their own
        transfer, synchronization, mutation, or state transition. It does not
        globally intercept direct raw helper calls.

        Raises:
            RuntimeError: If this guard has an outstanding timestep token.
        """
        if self._open_token is not None:
            raise RuntimeError("A resident timestep is open.")

    def _restore_checkpoint_counters(
        self, completed_steps: object, simulated_time: object
    ) -> None:
        """Restore counters only into a fresh closed active guard binding.

        This private restart seam changes bookkeeping only after a checkpoint
        restart has established every fresh primary and acquired sidecar. It
        does not restore arrays, synchronize, launch device work, or roll back a
        launched device operation.

        Args:
            completed_steps: Nonnegative count to restore exactly.
            simulated_time: Finite nonnegative real duration to restore without
                coercion.

        Raises:
            ValueError: If the guard is not fresh and closed, its pinned binding
                is inactive, or a counter violates its invariant.
        """
        if (
            self._open_token is not None
            or self._completed_steps != 0
            or self._simulated_time != 0
        ):
            raise ValueError(
                "guard must be fresh and closed for checkpoint restore."
            )
        self._registry.validate_pinned_session(self._session)
        if (
            isinstance(completed_steps, bool)
            or not isinstance(completed_steps, Integral)
            or completed_steps < 0
        ):
            raise ValueError(
                "completed_steps must be a non-boolean nonnegative int."
            )
        validated_time = self._validate_duration(simulated_time)
        self._completed_steps = int(completed_steps)
        self._simulated_time = validated_time


def _validate_terminal_binding(
    session: ResidentSession,
    registry: "GPUResourceRegistry",
    guard: ResidentStepGuard,
) -> None:
    """Validate exact session, registry, and guard ownership identities.

    Unlike ``GPUResourceRegistry.validate_pinned_session``, this local check is
    valid for a FAULTED session and intentionally performs no lifecycle/schema
    validation or runtime work.
    """
    from particula.execution.gpu_resources import GPUResourceRegistry

    if type(session) is not ResidentSession:
        raise TypeError("session must be an exact ResidentSession.")
    if type(registry) is not GPUResourceRegistry:
        raise TypeError("registry must be an exact GPUResourceRegistry.")
    if type(guard) is not ResidentStepGuard:
        raise TypeError("guard must be an exact ResidentStepGuard.")
    if (
        registry._session is not session
        or guard._session is not session
        or guard._registry is not registry
    ):
        raise ValueError("guard must match the resident session and registry.")


def _validate_active_stream_binding(
    session: ResidentSession,
    registry: "GPUResourceRegistry",
    guard: ResidentStepGuard,
) -> None:
    """Require an exact active, closed session/registry/guard stream binding."""
    from particula.execution.gpu_resources import GPUResourceRegistry

    if type(session) is not ResidentSession:
        raise TypeError("session must be an exact ResidentSession.")
    if type(registry) is not GPUResourceRegistry:
        raise TypeError("registry must be an exact GPUResourceRegistry.")
    if type(guard) is not ResidentStepGuard:
        raise TypeError("guard must be an exact ResidentStepGuard.")
    if (
        registry._session is not session
        or guard._session is not session
        or guard._registry is not registry
    ):
        raise ValueError("guard must match the resident session and registry.")
    if session.lifecycle is not ResidentLifecycle.ACTIVE:
        raise ValueError("session.lifecycle must be ACTIVE.")
    registry.validate_pinned_session(session)
    guard.assert_step_closed()
    registry.assert_step_closed()


def _fault_resident_session(session: ResidentSession) -> None:
    """Mark one resident session as faulted without any recovery work."""
    object.__setattr__(session, "lifecycle", ResidentLifecycle.FAULTED)


def _notify_resident_graph_capture(
    session: ResidentSession,
    registry: "GPUResourceRegistry",
    guard: ResidentStepGuard,
    cause: str,
) -> None:
    """Lazily route an exact lifecycle event to graph-capture ownership.

    This seam transfers no native handle and does not inspect graph state. The
    graph-capture module validates the exact context and owns all teardown.

    Args:
        session: Resident session reporting the event.
        registry: Exact registry pinned to ``session``.
        guard: Exact closed guard bound to ``session`` and ``registry``.
        cause: Graph-capture teardown cause.
    """
    from particula.execution.graph_capture import (
        _notify_resident_graph_capture as notify,
    )

    notify(session, registry, guard, cause)


def _fault_resident_session_with_context(
    session: ResidentSession,
    registry: "GPUResourceRegistry",
    guard: ResidentStepGuard,
) -> None:
    """Notify graph capture, then fault even if notification fails.

    Args:
        session: Resident session to fault.
        registry: Exact registry pinned to ``session``.
        guard: Exact closed guard bound to ``session`` and ``registry``.

    Raises:
        BaseException: Propagates a graph-capture notification failure after
            marking ``session`` faulted.
    """
    try:
        _notify_resident_graph_capture(session, registry, guard, "writer_fault")
    finally:
        _fault_resident_session(session)


def _validate_failed_operation_context(
    session: ResidentSession,
    registry: "GPUResourceRegistry",
    guard: ResidentStepGuard,
    token: ResidentStepToken,
    outcome: _ResidentOperationOutcome,
) -> None:
    """Validate the exact resident failure context before cleanup."""
    from particula.execution.gpu_resources import GPUResourceRegistry

    if type(session) is not ResidentSession:
        raise TypeError("session must be an exact ResidentSession.")
    if type(registry) is not GPUResourceRegistry:
        raise TypeError("registry must be an exact GPUResourceRegistry.")
    if type(guard) is not ResidentStepGuard:
        raise TypeError("guard must be an exact ResidentStepGuard.")
    if type(token) is not ResidentStepToken:
        raise TypeError("token must be an exact ResidentStepToken.")
    if type(outcome) is not _ResidentOperationOutcome:
        raise TypeError("outcome must be an exact _ResidentOperationOutcome.")
    if (
        registry._session is not session
        or guard._session is not session
        or guard._registry is not registry
    ):
        raise ValueError("guard must match the resident session and registry.")
    if session.lifecycle is not ResidentLifecycle.ACTIVE:
        raise ValueError("session.lifecycle must be ACTIVE.")
    if token is not guard._open_token or token is not registry._open_step_token:
        raise ValueError("token does not match the open resident timestep.")


def _handle_failed_resident_operation(
    session: ResidentSession,
    registry: "GPUResourceRegistry",
    guard: ResidentStepGuard,
    token: ResidentStepToken,
    outcome: _ResidentOperationOutcome,
) -> None:
    """Release a failed operation token and apply its explicit outcome.

    Direct operation owners call this only after opening ``token``. They retain
    their operational exception while calling this seam, so a cleanup exception
    can be chained as diagnostic context without replacing the operation error.
    Classification is explicit rather than inferred from exception type.
    READ_ONLY failures leave the session active after aborting the token; a
    possible writer launch faults the session after that same abort. If writer
    cleanup or active-binding validation fails, the session is faulted before
    that cleanup error propagates. No device payload rollback, transfer,
    synchronization, retry, or recovery occurs here.

    Args:
        session: Exact resident session owning the failure.
        registry: Exact registry pinned to ``session``.
        guard: Exact guard bound to ``session`` and ``registry``.
        token: Exact open timestep token created by ``guard``.
        outcome: Explicit classification chosen by the direct owner.

    Raises:
        TypeError: If any argument is not the exact required concrete type.
        ValueError: If the binding, lifecycle, or token identity is invalid.
    """
    _validate_failed_operation_context(session, registry, guard, token, outcome)

    try:
        registry.validate_pinned_session(session)
        guard._abort_step(token)
    except BaseException:
        if outcome is _ResidentOperationOutcome.WRITER_MAY_HAVE_LAUNCHED:
            _fault_resident_session_with_context(session, registry, guard)
        raise
    if outcome is _ResidentOperationOutcome.WRITER_MAY_HAVE_LAUNCHED:
        _fault_resident_session_with_context(session, registry, guard)


def setup_resident_session(
    particles: "ParticleData",
    gas: "GasData",
    environment: "EnvironmentData",
    device: Device,
    *,
    root_seed: int = 0,
    logical_box_ids: tuple[str, ...] | None = None,
    lanes: tuple[int, ...] | None = None,
) -> ResidentSession:
    """Upload CPU carriers once and publish one active resident session.

    This concrete-only, unexported factory is session creation's only
    CPU-to-Warp upload
    point. Local CPU preflight completes before conversion helpers are imported.
    It then converts particles, gas, and environment once in that order,
    snapshots ordered gas names into immutable CPU-owned tuple metadata, and
    publishes one complete, validated ACTIVE session retaining converted
    containers by identity. It provides no lifecycle operations, fallback,
    synchronization, restore, or process sidecars. The selected native Warp
    device must already be availability-approved by upstream execution
    capability policy; this
    revision does not probe it.

    Args:
        particles: CPU particle carrier to upload.
        gas: CPU gas carrier to upload; its ordered names remain CPU metadata.
        environment: CPU environment carrier to upload.
        device: Exact, upstream-approved Warp device declaration.
        root_seed: Unsigned session metadata root seed retained in immutable
            session metadata.
        logical_box_ids: Optional unique session metadata box IDs. ``None`` uses
            stringified
            ascending box indices.
        lanes: Optional session metadata lane permutation. ``None`` uses
            ascending box lanes.

    Returns:
        One complete ACTIVE session retaining conversion results by identity.

    Raises:
        TypeError: If a local device, carrier, gas-name, or stream declaration
            is invalid.
        ValueError: If the backend, CPU schema, or session metadata stream
            metadata is
            invalid.
        RuntimeError: If optional Warp conversion or session validation requires
            an unavailable runtime.
    """
    (
        validated_particles,
        validated_gas,
        validated_environment,
        dimensions,
        gas_names,
    ) = _preflight_cpu_session(particles, gas, environment, device)

    if logical_box_ids is None:
        logical_box_ids = tuple(
            str(index) for index in range(dimensions.n_boxes)
        )
    if lanes is None:
        lanes = tuple(range(dimensions.n_boxes))
    stream = ResidentStreamMetadata(
        dimensions.n_boxes, root_seed, logical_box_ids, lanes
    )

    from particula.gpu.conversion import (
        to_warp_environment_data,
        to_warp_gas_data,
        to_warp_particle_data,
    )

    warp_particles = to_warp_particle_data(
        validated_particles,
        device=device.native,
    )
    warp_gas = to_warp_gas_data(validated_gas, device=device.native)
    warp_environment = to_warp_environment_data(
        validated_environment,
        device=device.native,
    )
    metadata = ResidentMetadata(
        device,
        gas_names,
        stream,
        cast(str, validated_particles.distribution_type),
    )
    return ResidentSession(
        warp_particles,
        warp_gas,
        warp_environment,
        dimensions,
        metadata,
        ResidentLifecycle.ACTIVE,
    )
