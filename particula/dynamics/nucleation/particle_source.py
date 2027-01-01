"""Plan and atomically commit CPU particle-source transactions.

The concrete-module-only demand planning boundary converts survival-adjusted
potential event
rates [#/m³/s] and a duration [s] into immutable, gas-admitted source-demand
records without accessing particle capacity or mutating caller state. The source
transaction
boundary consumes those records, stages slot activation and exhaustion policy on
a private ``ParticleData`` copy, and writes validated particle and gas arrays
atomically. Source transaction scales pre-existing particle and gas
concentrations for
selected representative-volume rows before removing finalized source mass.
Neither demand planning nor source transaction is exported through public
package namespaces.
"""

from copy import copy
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Real
from typing import cast

import numpy as np
from numpy.typing import NDArray

from particula.dynamics.nucleation.nucleation_strategies import (
    InjectionComposition,
)
from particula.dynamics.nucleation.species_mapping import (
    NucleationSpeciesMap,
    validate_nucleation_mapping,
)
from particula.extension_fields import ExtensionFields, field_dimensions
from particula.gas.gas_data import GasData
from particula.particles.exhaustion import (
    POLICY_RESAMPLE_DEFERRED,
    POLICY_SCALE_DEFERRED,
    ExhaustionControls,
    ExhaustionInputs,
    _weighted_species_mass,
    apply_representative_volume_scaling,
    apply_resampling,
    plan_resampling,
    resolve_exhaustion,
)
from particula.particles.particle_data import ParticleData
from particula.particles.slot_management import (
    activate_slots,
    get_slot_diagnostics,
)
from particula.util.constants import AVOGADRO_NUMBER


def _readonly_copy(
    values: object,
    dtype: type[np.generic],
    name: str,
    ndim: int | None = None,
) -> NDArray[np.generic]:
    """Copy an array payload into owned, read-only storage.

    This helper ensures that frozen record attributes cannot be changed through
    an aliased caller-owned NumPy array.

    Args:
        values: Array-compatible payload.
        dtype: Required output NumPy dtype.
        name: Field name for validation errors.
        ndim: Optional required number of dimensions.

    Returns:
        A fresh, owned, read-only NumPy array with the requested dtype.

    Raises:
        TypeError: If the value cannot be converted to the requested dtype.
        ValueError: If the array rank differs from ``ndim``.
    """
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be float64-compatible") from error
    if raw.dtype.kind in "bOSUc":
        raise TypeError(f"{name} must be float64-compatible")
    try:
        array = np.array(values, dtype=dtype, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(f"{name} must be float64-compatible") from error
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must be rank {ndim}")
    array.setflags(write=False)
    return array


def _readonly_vector(
    values: object,
    dtype: type[np.generic],
    name: str,
) -> NDArray[np.generic]:
    """Copy a rank-one record payload into owned, read-only storage.

    Args:
        values: Array-compatible rank-one payload.
        dtype: Required output NumPy dtype.
        name: Field name for validation errors.

    Returns:
        A fresh, owned, read-only rank-one NumPy array.

    Raises:
        TypeError: If ``values`` cannot be converted to ``dtype``.
        ValueError: If ``values`` is not rank one.
    """
    return _readonly_copy(values, dtype, name, ndim=1)


def _is_real_scalar(value: object) -> bool:
    """Return whether a value is a non-Boolean real scalar."""
    return (
        isinstance(value, (Real, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and not isinstance(value, np.ndarray)
    )


@dataclass(frozen=True)
class PotentialEventData:
    """Potential particle-formation rate and source duration.

    Attributes:
        potential_rate: Survival-adjusted event rate [#/m³/s] with shape
            ``(n_boxes,)``. The record owns a fresh read-only float64 copy.
        duration: Finite nonnegative source duration [s].
    """

    potential_rate: NDArray[np.float64]
    duration: float

    def __post_init__(self) -> None:
        """Validate and defensively own the potential-source inputs."""
        rate = cast(
            NDArray[np.float64],
            _readonly_copy(
                self.potential_rate,
                np.float64,
                "potential_rate",
                ndim=1,
            ),
        )
        if not np.all(np.isfinite(rate)):
            raise ValueError("potential_rate must be finite")
        if np.any(rate < 0.0):
            raise ValueError("potential_rate must be nonnegative")
        if not _is_real_scalar(self.duration):
            raise TypeError("duration must be a real scalar")
        try:
            duration = float(self.duration)
        except OverflowError as error:
            raise ValueError("duration must be finite") from error
        if not np.isfinite(duration):
            raise ValueError("duration must be finite")
        if duration < 0.0:
            raise ValueError("duration must be nonnegative")
        object.__setattr__(self, "potential_rate", rate)
        object.__setattr__(self, "duration", duration)


@dataclass(frozen=True)
class SourceDemandData:
    """Immutable demand planning gas mass demand for one common event count per
        box.

    Attributes:
        per_event_mass: Species mass per formed event [kg/event] with shape
            ``(n_species,)``. The record owns a fresh read-only float64 copy.
        gas_mass_removed: Provisional gas demand [kg/m³], shape
            ``(n_boxes, n_species)``. The record owns a fresh read-only
            float64 copy. Demand planning does not apply this demand to gas.
    """

    per_event_mass: NDArray[np.float64]
    gas_mass_removed: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Defensively own immutable float64 output payloads."""
        object.__setattr__(
            self,
            "per_event_mass",
            _readonly_vector(self.per_event_mass, np.float64, "per_event_mass"),
        )
        object.__setattr__(
            self,
            "gas_mass_removed",
            _readonly_copy(
                self.gas_mass_removed,
                np.float64,
                "gas_mass_removed",
                ndim=2,
            ),
        )


@dataclass(frozen=True)
class SourceDiagnostics:
    """Immutable source counts and limiting-species diagnostics.

    All payloads are fresh, read-only arrays owned by this record. A
    limiting-species index of ``-1`` means no limiter is reported, including
    zero-potential and zero-admitted rows.

    Attributes:
        potential_event_count: Potential events [#/m³] with shape
            ``(n_boxes,)``.
        gas_admitted_event_count: Inventory-admitted events [#/m³] with shape
            ``(n_boxes,)``.
        gas_limited_event_count: Potential events not admitted by gas [#/m³]
            with shape ``(n_boxes,)``.
        limiting_species_index: Participating gas species that limits each box,
            with shape ``(n_boxes,)`` and ``-1`` as the no-limiting sentinel.
    """

    potential_event_count: NDArray[np.float64]
    gas_admitted_event_count: NDArray[np.float64]
    gas_limited_event_count: NDArray[np.float64]
    limiting_species_index: NDArray[np.int32]

    def __post_init__(self) -> None:
        """Defensively own immutable output payloads."""
        for name, dtype in (
            ("potential_event_count", np.float64),
            ("gas_admitted_event_count", np.float64),
            ("gas_limited_event_count", np.float64),
            ("limiting_species_index", np.int32),
        ):
            object.__setattr__(
                self,
                name,
                _readonly_vector(getattr(self, name), dtype, name),
            )


def _validate_gas(  # noqa: C901
    gas: GasData, n_boxes: int, n_species: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate gas schema and physical inventory inputs without mutation.

    Args:
        gas: Gas inventory whose molar masses are [kg/mol] and concentrations
            are [kg/m³].
        n_boxes: Required number of gas concentration rows.
        n_species: Required number of gas species columns.

    Returns:
        Float64 views or conversions of validated molar masses [kg/mol] and
        concentrations [kg/m³]. Neither result is written by this module.

    Raises:
        ValueError: If gas schemas, dtypes, or physical values are invalid.
    """
    if (
        not isinstance(gas.name, list)
        or len(gas.name) != n_species
        or not all(isinstance(name, str) for name in gas.name)
    ):
        raise ValueError("gas name must be a list of n_species strings")
    if not isinstance(gas.molar_mass, np.ndarray) or gas.molar_mass.shape != (
        n_species,
    ):
        raise ValueError("gas molar_mass must have shape (n_species,)")
    if not isinstance(
        gas.concentration, np.ndarray
    ) or gas.concentration.shape != (n_boxes, n_species):
        raise ValueError("gas concentration shape must match potential_rate")
    if not isinstance(
        gas.partitioning, np.ndarray
    ) or gas.partitioning.shape != (n_species,):
        raise ValueError("gas partitioning must have shape (n_species,)")
    if gas.partitioning.dtype != np.bool_:
        raise ValueError("gas partitioning must be a boolean array")
    if (
        gas.molar_mass.dtype.kind in "bOSUc"
        or gas.concentration.dtype.kind in "bOSUc"
    ):
        raise ValueError("gas fields must be float64-compatible")
    try:
        molar_mass = np.asarray(gas.molar_mass, dtype=np.float64)
        concentration = np.asarray(gas.concentration, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("gas fields must be float64-compatible") from error
    if not np.all(np.isfinite(molar_mass)):
        raise ValueError("gas molar_mass must be finite")
    if not np.all(np.isfinite(concentration)):
        raise ValueError("gas concentration must be finite")
    if np.any(concentration < 0.0):
        raise ValueError("gas concentration must be nonnegative")
    return molar_mass, concentration


def get_nucleation_event_mass(molecule_counts, molar_mass):
    """Return per-event species masses [kg] used as exact source-point keys.

    Args:
        molecule_counts: Molecules of each gas species in one event.
        molar_mass: Species molar masses [kg/mol] in the same order.

    Returns:
        Float64 mass per species. Convert molecules to moles first to match
        the operation order used for gas demand and slot admission on Warp.
    """
    return (
        np.asarray(molecule_counts, dtype=np.float64) / AVOGADRO_NUMBER
    ) * molar_mass


def finalize_particle_source(
    potential_events: PotentialEventData,
    composition: InjectionComposition,
    gas: GasData,
) -> tuple[SourceDemandData, SourceDiagnostics]:
    """Finalize immutable, inventory-limited source demand records.

    Every box receives one common admitted event count constrained by its
    tightest participating gas inventory. The returned records own fresh,
    read-only arrays. This concrete demand planning boundary only plans demand:
    it neither
    mutates inputs or ``gas`` nor accesses particle slots or exhaustion state.

    Args:
        potential_events: Survival-adjusted potential source rate [#/m³/s] and
            source duration [s]. Survival is not applied again.
        composition: Nonnegative molecule counts by gas species for each
            formed event.
        gas: Read-only source inventory with molar masses [kg/mol] and
            concentrations [kg/m³].

    Returns:
        Immutable per-event mass [kg/event] and provisional gas demand [kg/m³],
        followed by event-count diagnostics [#/m³] and limiting species indices.

    Raises:
        TypeError: If a top-level input has an invalid type.
        ValueError: If schemas, physical values, or derived quantities are
            invalid or cannot be made inventory-safe after four ULP corrections.
    """
    return _plan_particle_source(potential_events, composition, gas)


def _plan_particle_source(  # noqa: C901
    potential_events: PotentialEventData,
    composition: InjectionComposition,
    gas: GasData,
    balances: dict[int, Fraction] | None = None,
) -> tuple[SourceDemandData, SourceDiagnostics]:
    """Include any subnormal product balances from this resolved box."""
    if not isinstance(potential_events, PotentialEventData):
        raise TypeError("potential_events must be PotentialEventData")
    if not isinstance(composition, InjectionComposition):
        raise TypeError("composition must be InjectionComposition")
    if not isinstance(gas, GasData):
        raise TypeError("gas must be GasData")

    potential_rate = potential_events.potential_rate
    with np.errstate(over="raise", invalid="raise"):
        try:
            potential_count = potential_rate * potential_events.duration
        except FloatingPointError as error:
            raise ValueError("potential_event_count must be finite") from error
    if not np.all(np.isfinite(potential_count)):
        raise ValueError("potential_event_count must be finite")

    n_boxes = potential_count.size
    n_species = len(composition.molecule_counts)
    molar_mass, concentration = _validate_gas(gas, n_boxes, n_species)
    if any(count > 2**53 for count in composition.molecule_counts):
        raise ValueError("molecule_counts must be representable as float64")
    try:
        counts = np.asarray(composition.molecule_counts, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "molecule_counts must be representable as float64"
        ) from error
    if not np.all(np.isfinite(counts)):
        raise ValueError("molecule_counts must be representable as float64")
    participating = np.flatnonzero(counts > 0.0)
    if np.any(molar_mass[participating] <= 0.0):
        raise ValueError("participating gas molar_mass must be positive")

    with np.errstate(over="raise", invalid="raise", under="ignore"):
        try:
            per_event_mass = get_nucleation_event_mass(counts, molar_mass)
        except FloatingPointError as error:
            raise ValueError("per_event_mass must be finite") from error
    if not np.all(np.isfinite(per_event_mass)):
        raise ValueError("per_event_mass must be finite")
    if np.any(per_event_mass[participating] <= 0.0):
        raise ValueError(
            "per_event_mass must be positive for participating gas"
        )

    if n_boxes == 0:
        admitted = np.empty(0, dtype=np.float64)
        limiting_indices = np.empty(0, dtype=np.intp)
    elif participating.size == 0:
        admitted = potential_count.copy()
        limiting_indices = np.full(n_boxes, -1, dtype=np.intp)
    else:
        with np.errstate(over="ignore", divide="ignore", invalid="raise"):
            try:
                ratios = (
                    concentration[:, participating]
                    / per_event_mass[participating]
                )
            except FloatingPointError as error:
                raise ValueError(
                    "gas inventory ratio must be finite"
                ) from error
        if np.any(np.isnan(ratios)) or np.any(ratios < 0.0):
            raise ValueError("gas inventory ratio must be nonnegative")
        if balances:
            # A positive remainder may even have rounded to zero in GasData.
            # Compare in events before rounding a demand to kg/m³.
            for column, index in enumerate(participating):
                lane = int(index)
                if lane in balances:
                    limit = balances[lane] / Fraction(per_event_mass[lane])
                    ratios[0, column] = (
                        float(limit) if limit <= potential_count[0] else np.inf
                    )
        minimum_ratio = np.min(ratios, axis=1)
        limiting_indices = participating[np.argmin(ratios, axis=1)]
        admitted = np.minimum(potential_count, minimum_ratio)
    if not np.all(np.isfinite(admitted)):
        raise ValueError("gas_admitted_event_count must be finite")

    # Carried inventories already limit admission in events. Their rounded
    # debit can exceed the published gas by one spacing. The staged commit
    # checks those lanes against the exact balance using the stored counts.
    rounded_lanes = participating
    if balances:
        rounded_lanes = participating[
            [lane not in balances for lane in participating]
        ]
    for _ in range(4):
        with np.errstate(over="raise", invalid="raise"):
            try:
                demand = admitted[:, None] * per_event_mass[None, :]
            except FloatingPointError as error:
                raise ValueError("gas_mass_removed must be finite") from error
        overshot = np.any(
            demand[:, rounded_lanes] > concentration[:, rounded_lanes], axis=1
        )
        if not np.any(overshot):
            break
        admitted[overshot] = np.nextafter(admitted[overshot], -np.inf)
    with np.errstate(over="raise", invalid="raise"):
        try:
            demand = admitted[:, None] * per_event_mass[None, :]
        except FloatingPointError as error:
            raise ValueError("gas_mass_removed must be finite") from error
    if np.any(demand[:, rounded_lanes] > concentration[:, rounded_lanes]):
        raise ValueError("gas demand remains out of inventory after correction")
    if not np.all(np.isfinite(demand)) or np.any(demand < 0.0):
        raise ValueError("gas_mass_removed must be finite and nonnegative")

    gas_limited = potential_count - admitted
    reduced = potential_count > admitted
    limiting = np.full(n_boxes, -1, dtype=np.int32)
    limiting[reduced & (admitted > 0.0)] = limiting_indices[
        reduced & (admitted > 0.0)
    ]

    return (
        SourceDemandData(per_event_mass, demand),
        SourceDiagnostics(potential_count, admitted, gas_limited, limiting),
    )


@dataclass(frozen=True)
class _SourceCommitControls:
    """Validate and own the controls shared by native particle sources."""

    maximum_slot_weight: float
    source_charge: float
    exhaustion_controls: ExhaustionControls
    requested_scale: NDArray[np.float64]
    minimum_scale: NDArray[np.float64]
    minimum_volume: NDArray[np.float64]
    radius_cubed_relative_error: float = 1.0
    mean_radius_relative_error: float = 1.0
    surface_relative_error: float = 1.0
    diversity_absolute_error: float = 1.0

    def __post_init__(self) -> None:
        """Validate commit controls and copy per-box arrays."""
        for name, positive in (
            ("maximum_slot_weight", True),
            ("source_charge", False),
        ):
            value = getattr(self, name)
            if not _is_real_scalar(value):
                raise TypeError(f"{name} must be a real scalar")
            value = float(value)
            if not np.isfinite(value) or (positive and value <= 0.0):
                qualifier = "positive" if positive else "finite"
                raise ValueError(f"{name} must be finite and {qualifier}")
            object.__setattr__(self, name, value)
        if not isinstance(self.exhaustion_controls, ExhaustionControls):
            raise TypeError("exhaustion_controls must be ExhaustionControls")
        for name in (
            "radius_cubed_relative_error",
            "mean_radius_relative_error",
            "surface_relative_error",
            "diversity_absolute_error",
        ):
            value = getattr(self, name)
            if type(value) is not float:
                raise TypeError(f"{name} must be an exact Python float")
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("requested_scale", "minimum_scale", "minimum_volume"):
            object.__setattr__(
                self,
                name,
                _readonly_vector(getattr(self, name), np.float64, name),
            )


@dataclass(frozen=True)
class ParticleSourceCommitConfig(_SourceCommitControls):
    """Own commit controls and species mapping for a source transaction.

    The configuration owns read-only float64 public construction sidecars. Their
    length is checked against the box count by ``commit_particle_source``.
    The four resampling bounds require exact Python ``float`` values to
    match the exhaustion-policy boundary.

    Attributes:
        maximum_slot_weight: Positive maximum represented events per activated
            slot: counts for native resolved storage, #/m³ for legacy.
        source_charge: Finite charge assigned to each activated source slot
            [elementary-charge counts].
        exhaustion_controls: Immutable controls selecting exhaustion policies.
        requested_scale: Requested representative-volume scale per box,
            shape ``(n_boxes,)``. This record owns a read-only float64 copy.
        minimum_scale: Minimum permitted representative-volume scale per box,
            shape ``(n_boxes,)``. This record owns a read-only float64 copy.
        minimum_volume: Minimum particle representative volume per box [m³],
            shape ``(n_boxes,)``. This record owns a read-only float64 copy.
        radius_cubed_relative_error: Permitted resampling relative error for
            radius cubed.
        mean_radius_relative_error: Permitted resampling relative error for
            mean radius.
        surface_relative_error: Permitted resampling relative error for surface
            area.
        diversity_absolute_error: Permitted resampling absolute diversity error.
        species_map: Gas and particle lane mapping for the source.
    """

    species_map: NucleationSpeciesMap | None = None


@dataclass
class _GasCarry:
    """Per-box subtraction errors and sparse exact gas balances [kg/m³]."""

    roundoff: NDArray[np.float64]
    balances: dict[int, Fraction] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class _SubstepCommitConfig(ParticleSourceCommitConfig):
    """Bind the resolved runner's private gas rounding errors [kg/m³]."""

    carry: _GasCarry | None

    def available_gas(self, gas: GasData) -> GasData:
        """Bound admission by the inventory rounded toward zero."""
        if self.carry is None or not np.any(self.carry.roundoff < 0):
            return gas
        # Rates use the published concentration. Where that rounded up,
        # the largest safe float64 debit is its predecessor.
        available = copy(gas)
        available.concentration = np.nextafter(
            gas.concentration,
            0.0,
            out=gas.concentration.copy(),
            where=self.carry.roundoff < 0,
        )
        return available


@dataclass(frozen=True)
class FinalizedSourceDiagnostics:
    """Own immutable diagnostics from a committed source transaction source
        transaction.

    All arrays are fresh read-only copies. ``event_count_units`` is ``count``
    for native resolved storage and ``m^-3`` for legacy. Gas mass fields are
    [kg/m³]; slot counts and policy codes are ``int32``. Native conservation
    residuals compare mapped particle-plus-gas density before and after, with
    particle-only lanes included. Legacy residuals use the scaled-domain sum.

    Attributes:
        potential_event_count: demand planning potential event count, shape
            ``(n_boxes,)``.
        gas_admitted_event_count: demand planning gas-admitted event count,
            shape
            ``(n_boxes,)``.
        represented_event_count: Final event count represented in particle
            storage, shape ``(n_boxes,)``.
        gas_limited_event_count: demand planning event count excluded by gas
            inventory,
            shape ``(n_boxes,)``.
        representation_reduction_event_count: Event count removed by
            representative-volume scaling, shape ``(n_boxes,)``.
        residual_event_count: Unpackaged final source demand, shape
            ``(n_boxes,)``; successful transactions report zero.
        limiting_species_index: demand planning limiting gas-species index or
            ``-1``, shape
            ``(n_boxes,)``.
        gas_mass_removed: Final gas transfer for this substep [kg/m³],
            shape ``(n_boxes, n_species)``. Rounding the transfer and the
            remaining concentration separately can give a different
            result from subtracting the published concentrations.
        requested_slot_count: Final equal-weight source-slot request count,
            shape ``(n_boxes,)``.
        activated_slot_count: Number of source slots activated, shape
            ``(n_boxes,)``.
        released_slot_count: Number of slots released by resampling, shape
            ``(n_boxes,)``.
        exhaustion_policy_code: Resolved exhaustion-policy code, shape
            ``(n_boxes,)``.
        representative_volume_scale: Applied representative-volume scale,
            shape ``(n_boxes,)``.
        conservation_residual: Final particle-plus-gas scaled-domain mass
            residual, shape ``(n_boxes, n_species)``.
    """

    potential_event_count: NDArray[np.float64]
    gas_admitted_event_count: NDArray[np.float64]
    represented_event_count: NDArray[np.float64]
    gas_limited_event_count: NDArray[np.float64]
    representation_reduction_event_count: NDArray[np.float64]
    residual_event_count: NDArray[np.float64]
    limiting_species_index: NDArray[np.int32]
    gas_mass_removed: NDArray[np.float64]
    requested_slot_count: NDArray[np.int32]
    activated_slot_count: NDArray[np.int32]
    released_slot_count: NDArray[np.int32]
    exhaustion_policy_code: NDArray[np.int32]
    representative_volume_scale: NDArray[np.float64]
    conservation_residual: NDArray[np.float64]
    event_count_units: str = "m^-3"

    def __post_init__(self) -> None:
        """Defensively own all finalized diagnostic arrays."""
        vectors = (
            "potential_event_count",
            "gas_admitted_event_count",
            "represented_event_count",
            "gas_limited_event_count",
            "representation_reduction_event_count",
            "residual_event_count",
            "limiting_species_index",
            "requested_slot_count",
            "activated_slot_count",
            "released_slot_count",
            "exhaustion_policy_code",
            "representative_volume_scale",
        )
        int_names = {
            "limiting_species_index",
            "requested_slot_count",
            "activated_slot_count",
            "released_slot_count",
            "exhaustion_policy_code",
        }
        for name in vectors:
            dtype = np.int32 if name in int_names else np.float64
            object.__setattr__(
                self, name, _readonly_vector(getattr(self, name), dtype, name)
            )
        for name in ("gas_mass_removed", "conservation_residual"):
            object.__setattr__(
                self,
                name,
                _readonly_copy(getattr(self, name), np.float64, name, ndim=2),
            )


def _validate_commit_particle_schema(  # noqa: C901
    particles: object,
) -> ParticleData:
    """Validate writable, physically valid, non-overlapping source transaction
        particle storage.

    Args:
        particles: Candidate fixed-capacity particle container.

    Returns:
        The validated particle container without modifying its arrays.

    Raises:
        TypeError: If ``particles`` or a required field has an invalid type.
        ValueError: If field schemas, mutability, aliasing, or physical values
            violate the source transaction transaction boundary.
    """
    if not isinstance(particles, ParticleData):
        raise TypeError("particles must be a ParticleData")
    fields = (
        ("masses", particles.masses, 3),
        ("concentration", particles.population, 2),
        ("charge", particles.charge, 2),
        ("density", particles.density, 1),
        ("volume", particles.volume, 1),
    )
    for name, value, rank in fields:
        if not isinstance(value, np.ndarray):
            raise TypeError(f"{name} must be a numpy array")
        if value.dtype != np.float64:
            raise ValueError(f"{name} must have dtype float64")
        if value.ndim != rank:
            raise ValueError(f"{name} must have rank {rank}")
        if not value.flags.writeable:
            raise ValueError(f"{name} must be writable")
        if not value.flags.c_contiguous:
            raise ValueError(f"{name} must be contiguous")
    boxes, capacity, species = particles.masses.shape
    if capacity == 0 or species == 0:
        raise ValueError(
            "particle capacity and species capacity must be positive"
        )
    if (
        particles.population.shape != (boxes, capacity)
        or particles.charge.shape != (boxes, capacity)
        or particles.density.shape != (species,)
        or particles.volume.shape != (boxes,)
    ):
        raise ValueError("particle fields have incompatible shapes")
    arrays = tuple(value for _, value, _ in fields)
    if any(
        np.shares_memory(left, right)
        for index, left in enumerate(arrays)
        for right in arrays[index + 1 :]
    ):
        raise ValueError("particle fields must not share storage")
    if (
        not np.all(np.isfinite(particles.masses))
        or np.any(particles.masses < 0.0)
        or not np.all(np.isfinite(particles.population))
        or np.any(particles.population < 0.0)
        or not np.all(np.isfinite(particles.charge))
        or not np.all(np.isfinite(particles.density))
        or np.any(particles.density <= 0.0)
        or not np.all(np.isfinite(particles.volume))
        or np.any(particles.volume <= 0.0)
    ):
        raise ValueError("particle fields must contain finite physical values")
    return particles


def _validate_commit_inputs(  # noqa: C901
    demand: object,
    diagnostics: object,
    particles: object,
    gas: object,
    config: object,
) -> tuple[
    SourceDemandData,
    SourceDiagnostics,
    ParticleData,
    GasData,
    ParticleSourceCommitConfig,
]:
    """Validate immutable demand planning records and mutable source transaction
        state before staging.

    This read-only preflight verifies record consistency, writable particle and
    gas schemas, nonaliasing, and representative-volume sidecars. It performs
    no caller-visible mutation, preserving the transaction's all-or-nothing
    boundary if validation fails.

    Args:
        demand: Candidate demand planning per-event mass and provisional
            gas-demand record.
        diagnostics: Candidate demand planning event-count diagnostic record.
        particles: Candidate writable fixed-capacity particle container.
        gas: Candidate writable gas inventory.
        config: Candidate source transaction capacity and scaling configuration.

    Returns:
        Validated, type-narrowed demand planning records, particle data, gas
        data, and
        transaction configuration.

    Raises:
        TypeError: If a top-level boundary object has an invalid type.
        ValueError: If records, schemas, aliasing, physical values, or scaling
            controls violate the source transaction transaction boundary.
    """
    if not isinstance(demand, SourceDemandData):
        raise TypeError("demand must be SourceDemandData")
    if not isinstance(diagnostics, SourceDiagnostics):
        raise TypeError("diagnostics must be SourceDiagnostics")
    particles = _validate_commit_particle_schema(particles)
    if not isinstance(gas, GasData):
        raise TypeError("gas must be GasData")
    if not isinstance(config, ParticleSourceCommitConfig):
        raise TypeError("config must be ParticleSourceCommitConfig")
    boxes, _, species = particles.masses.shape
    if particles.distribution_type is not None:
        validate_nucleation_mapping(
            particles, gas, config.species_map, demand.per_event_mass
        )
        species = gas.n_species
        if any(
            np.shares_memory(writer, metadata)
            for writer in (
                particles.masses,
                particles.population,
                particles.charge,
                particles.volume,
            )
            for metadata in (gas.molar_mass, gas.partitioning)
        ):
            raise ValueError("particle writers must not alias gas metadata")
    if gas.concentration.shape != (boxes, species):
        raise ValueError("gas concentration shape must match particles")
    _validate_gas(gas, boxes, species)
    if (
        gas.concentration.dtype != np.float64
        or not gas.concentration.flags.writeable
        or not gas.concentration.flags.c_contiguous
    ):
        raise ValueError(
            "gas concentration must be writable contiguous float64"
        )
    if any(
        np.shares_memory(gas.concentration, field)
        for field in (
            particles.masses,
            particles.population,
            particles.charge,
            particles.density,
            particles.volume,
        )
    ):
        raise ValueError("gas concentration must not share particle storage")
    if any(
        np.shares_memory(gas.concentration, field)
        for field in (
            gas.molar_mass,
            gas.partitioning,
        )
    ):
        raise ValueError(
            "gas concentration must not share gas metadata storage"
        )
    arrays = (
        demand.per_event_mass,
        demand.gas_mass_removed,
        diagnostics.potential_event_count,
        diagnostics.gas_admitted_event_count,
        diagnostics.gas_limited_event_count,
        diagnostics.limiting_species_index,
    )
    if any(array.flags.writeable for array in arrays):
        raise ValueError("P2 records must have read-only arrays")
    if (
        demand.per_event_mass.dtype != np.float64
        or demand.gas_mass_removed.dtype != np.float64
        or diagnostics.potential_event_count.dtype != np.float64
        or diagnostics.gas_admitted_event_count.dtype != np.float64
        or diagnostics.gas_limited_event_count.dtype != np.float64
        or diagnostics.limiting_species_index.dtype != np.int32
    ):
        raise ValueError("P2 records must have documented dtypes")
    if (
        demand.per_event_mass.shape != (species,)
        or demand.gas_mass_removed.shape != (boxes, species)
        or any(
            array.shape != (boxes,)
            for array in (
                diagnostics.potential_event_count,
                diagnostics.gas_admitted_event_count,
                diagnostics.gas_limited_event_count,
                diagnostics.limiting_species_index,
            )
        )
    ):
        raise ValueError("P2 record shapes are inconsistent")
    if (
        not np.all(np.isfinite(demand.per_event_mass))
        or np.any(demand.per_event_mass < 0.0)
        or not np.all(np.isfinite(demand.gas_mass_removed))
        or np.any(demand.gas_mass_removed < 0.0)
        or any(
            not np.all(np.isfinite(array)) or np.any(array < 0.0)
            for array in (
                diagnostics.potential_event_count,
                diagnostics.gas_admitted_event_count,
                diagnostics.gas_limited_event_count,
            )
        )
    ):
        raise ValueError("P2 records must be finite and nonnegative")
    if not np.allclose(
        diagnostics.gas_admitted_event_count
        + diagnostics.gas_limited_event_count,
        diagnostics.potential_event_count,
        rtol=1e-12,
        atol=1e-30,
    ) or not np.array_equal(
        demand.gas_mass_removed,
        diagnostics.gas_admitted_event_count[:, None]
        * demand.per_event_mass[None, :],
    ):
        raise ValueError("P2 records are mutually inconsistent")
    if np.any(
        (diagnostics.limiting_species_index < -1)
        | (diagnostics.limiting_species_index >= species)
    ):
        raise ValueError("P2 limiting species indices are invalid")
    for name in ("requested_scale", "minimum_scale", "minimum_volume"):
        values = getattr(config, name)
        if values.shape != (boxes,):
            raise ValueError(f"{name} must have shape (B,)")
    if (
        not np.all(np.isfinite(config.requested_scale))
        or not np.all(np.isfinite(config.minimum_scale))
        or not np.all(np.isfinite(config.minimum_volume))
        or np.any(config.minimum_scale <= 0.0)
        or np.any(config.minimum_scale > config.requested_scale)
        or np.any(config.requested_scale > 1.0)
        or np.any(config.minimum_volume <= 0.0)
    ):
        raise ValueError("invalid representative-volume scaling configuration")
    return demand, diagnostics, particles, gas, config


def _request_counts(
    event_count: NDArray[np.float64],
    maximum_slot_weight: float,
    capacity: int,
    *,
    native: bool = False,
    enforce_capacity: bool = True,
) -> NDArray[np.int32]:
    """Calculate checked equal-weight source-slot requests per box.

    A positive event count requests ``ceil(event_count / maximum_slot_weight)``
    slots; zero count requests zero slots.

    Args:
        event_count: Provisional or final represented counts (legacy #/m³).
        maximum_slot_weight: Positive per-slot limit in the same units.
        capacity: Fixed particle-slot capacity available in each box.
        native: Enforce the exact ceiling for a single native resolved box.
        enforce_capacity: Whether to reject requests above ``capacity``. Policy
            resolution uses unchecked provisional requests before scaling;
            activation always enforces capacity.

    Returns:
        Int32 source-slot request count for each box.

    Raises:
        ValueError: If the derived request count is nonfinite, negative, or
            exceeds fixed particle capacity when ``enforce_capacity`` is true.
    """
    with np.errstate(over="raise", invalid="raise"):
        try:
            # A positive count still needs a slot if the ratio underflows.
            ratio = event_count / maximum_slot_weight
            requested = np.maximum(np.ceil(ratio), event_count > 0)
        except FloatingPointError as error:
            raise ValueError("requested slot count must be finite") from error
    if not np.all(np.isfinite(requested)) or np.any(requested < 0.0):
        raise ValueError("requested slot count exceeds particle capacity")
    maximum_int32 = np.iinfo(np.int32).max
    # Division can round a ratio just above an integer down to it. A
    # float64 product of that integer and the cap can hide the same excess.
    if native and 1 <= ratio[0] <= maximum_int32 and ratio[0].is_integer():
        count_num, count_den = event_count[0].as_integer_ratio()
        cap_num, cap_den = maximum_slot_weight.as_integer_ratio()
        if count_num * cap_den > int(ratio[0]) * cap_num * count_den:
            requested[0] += 1
    if enforce_capacity and (
        np.any(requested > maximum_int32) or np.any(requested > capacity)
    ):
        raise ValueError("requested slot count exceeds particle capacity")
    if not enforce_capacity:
        requested = np.minimum(requested, maximum_int32)
    return requested.astype(np.int32)


def _weighted_particle_mass(particles: ParticleData) -> NDArray[np.float64]:
    """Return population-weighted mass per box and species, in kg for counts."""
    return _weighted_species_mass(particles.population, particles.masses)


def _validate_scaled_counts(
    original: ParticleData, scaled: ParticleData
) -> None:
    """Check density preservation before adding births to a scaled box."""
    # Normal products preserve relative precision. A subnormal volume
    # affects every active slot, even those with normal counts.
    tiny = np.finfo(float).tiny
    check = (original.population[0] > 0) & (
        (scaled.population[0] < tiny) | (scaled.volume[0] < tiny)
    )
    for slot in np.flatnonzero(check):
        expected = Fraction(original.population[0, slot]) * Fraction(
            scaled.volume[0]
        )
        actual = Fraction(scaled.population[0, slot]) * Fraction(
            original.volume[0]
        )
        if abs(actual - expected) > expected / 10**12:
            raise ValueError("scaled particle count lost precision")


# Below this scale, even the spacing of a normal debit is subnormal.
# A float64 correction can then lose relative precision or vanish.
_NORMAL_SPACING = np.finfo(float).tiny / np.finfo(float).eps


def _conservation_mass(particles: ParticleData) -> NDArray[np.float64]:
    """Sum all slots independently of the source debit, in native kg/m³."""
    if particles.distribution_type is None:
        return _weighted_particle_mass(particles)
    # Native transactions contain one box. Above this volume, even one
    # subnormal spacing per slot contributes at most eps² kg/m³ in total.
    volume = particles.volume[0]
    if volume > _NORMAL_SPACING * particles.population.shape[1]:
        return _weighted_particle_mass(particles) / volume

    # Count * mass can underflow, while count / volume can overflow for
    # an existing slot. Combine the binary exponents before rounding either.
    scale, volume_exp = np.frexp(volume)
    count, count_exp = np.frexp(particles.population[0])
    totals = np.empty((1, particles.masses.shape[2]), dtype=np.float64)
    for species in range(totals.shape[1]):
        mass, mass_exp = np.frexp(particles.masses[0, :, species])
        density = np.ldexp(
            count * mass / scale, count_exp + mass_exp - volume_exp
        )
        totals[0, species] = np.sum(density)
    return totals


def _stage_small_debits(
    carry: _GasCarry,
    gas: NDArray[np.float64],
    mass: NDArray[np.float64],
    diagnostics: SourceDiagnostics,
    density: Fraction,
    lanes: set[int],
    gas_mass_removed: NDArray[np.float64],
    staged: NDArray[np.float64],
    next_roundoff: NDArray[np.float64],
) -> dict[int, Fraction]:
    """Round the realized transfer and remaining balance independently."""
    if density <= 0:
        raise ValueError("represented source density underflowed")
    admitted = diagnostics.gas_admitted_event_count[0]
    potential = Fraction(diagnostics.potential_event_count[0])
    target = potential
    balances = carry.balances.copy()
    # Find the common event limit before deciding which species exhausted
    # its supply. Distinct capacities can round to the same float64 value.
    limits: dict[int, Fraction] = {}
    for lane in lanes:
        if lane not in balances:
            balances[lane] = Fraction(gas[0, lane]) + Fraction(
                carry.roundoff[0, lane]
            )
        limits[lane] = balances[lane] / Fraction(mass[lane])
        target = min(target, limits[lane])
    for lane, limit in limits.items():
        available = balances[lane]
        debit = density * Fraction(mass[lane])
        remaining = available - debit
        # Even an affordable event density just below the gas limit can
        # cross it when split into equal float64 counts. Apply the same
        # relative tolerance to that packing error as to a rounded limit.
        if remaining < 0:
            affordable = Fraction(admitted) <= limit
            rounded_limit = limit <= potential and admitted <= float(limit)
            if (
                not (affordable or rounded_limit)
                or -remaining > available / 10**12
            ):
                raise ValueError("source demand exceeds remaining gas")
            remaining = Fraction(0)
        elif (
            limit == target
            and float(remaining) == 0
            and remaining <= available / 10**12
        ):
            # Only a limiting species can discard this rounding remnant.
            # Other species may still fund a birth despite displaying zero.
            remaining = Fraction(0)
        balances[lane] = remaining
        gas_mass_removed[0, lane] = float(debit)
        staged[0, lane] = float(remaining)
        next_roundoff[0, lane] = 0
    # Even a normal admission can produce subnormal slot weights. Bound
    # both errors against the same unrounded minimum, including potential.
    error = max(abs(Fraction(admitted) - target), abs(density - target))
    if error > target / 10**12:
        raise ValueError("source cannot represent remaining gas")
    return balances


def commit_particle_source(  # noqa: C901, PLR0914, PLR0915
    demand: SourceDemandData,
    diagnostics: SourceDiagnostics,
    particles: ParticleData,
    gas: GasData,
    config: ParticleSourceCommitConfig,
    *,
    extension_fields: ExtensionFields | None = None,
) -> FinalizedSourceDiagnostics:
    """Commit a gas-admitted source into staged fixed-capacity particle storage.

    Demand planning event counts are [#/m³]; native commits convert them to
    counts at the
    current volume. Native representative scaling preserves gas density and
    scales existing counts with volume. Legacy commits retain density events
    and scale pre-existing gas. Demand planning demand and
    final gas removal are mass concentrations [kg/m³], while per-event particle
    mass is [kg/event] and ``source_charge`` is in elementary-charge counts.
    Policy resolution, resampling, representative-volume scaling, and
    activation operate on a private ``ParticleData.copy()``.
    A selected representative-volume row scales pre-existing particle and gas
    concentrations before final source mass is subtracted. Returned diagnostics
    own read-only arrays. Only caller ``masses``, ``concentration``, ``charge``,
    ``volume``, and gas concentration arrays are mutated, after all validation.

    Args:
        demand: Immutable demand planning per-event mass and provisional
            gas-demand record.
        diagnostics: Immutable demand planning event-count diagnostics.
        particles: Writable fixed-capacity particle data.
        gas: Writable gas concentration inventory.
        config: Immutable capacity, resampling, and public construction scaling
            controls.
        extension_fields: Optional registered state staged and committed with
            the native source; particle births use descriptor defaults.

    Returns:
        Immutable final event, slot, policy, gas-transfer, and conservation
        diagnostics.

    Raises:
        TypeError: If a boundary object has the wrong type.
        ValueError: If schemas, physical values, demand planning records,
            capacity policy,
            scaling, activation, gas inventory, or conservation are invalid.
    """
    demand, diagnostics, particles, gas, config = _validate_commit_inputs(
        demand, diagnostics, particles, gas, config
    )
    staged_fields = None
    if extension_fields is not None and extension_fields.particle_names():
        extension_fields.validate_layout(
            field_dimensions(particles, gas),
            particles.distribution_type,
            particles.population > 0,
        )
        if config.exhaustion_controls.representative_volume_scaling:
            raise ValueError(
                "particle fields forbid representative volume scaling"
            )
        staged_fields = extension_fields.copy()
    native = particles.distribution_type is not None
    source_mass = demand.per_event_mass
    event_volume = np.ones(particles.n_boxes, dtype=np.float64)
    if native:
        source_mass = validate_nucleation_mapping(
            particles, gas, config.species_map, demand.per_event_mass
        )
        event_volume = particles.volume.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        admitted_events = diagnostics.gas_admitted_event_count * event_volume
        potential_events = diagnostics.potential_event_count * event_volume
        limited_events = diagnostics.gas_limited_event_count * event_volume
    if not all(
        np.all(np.isfinite(values))
        for values in (admitted_events, potential_events, limited_events)
    ):
        raise ValueError("represented source counts must be finite")
    if native and np.any(
        (diagnostics.gas_admitted_event_count > 0) & (admitted_events == 0)
    ):
        raise ValueError("represented source counts underflowed")
    particle_pre = _conservation_mass(particles)
    gas_pre = gas.concentration.copy()
    staged_particles = particles.copy()
    boxes, capacity, species = staged_particles.masses.shape

    provisional_counts = _request_counts(
        admitted_events,
        config.maximum_slot_weight,
        capacity,
        native=native,
        enforce_capacity=False,
    )
    free_indices, active_counts, free_counts = get_slot_diagnostics(
        staged_particles
    )
    releasable = np.maximum(active_counts - 1, 0).astype(np.int32)
    exhaustion_plan = resolve_exhaustion(
        ExhaustionInputs(
            provisional_counts,
            free_counts,
            releasable,
            free_indices,
        ),
        config.exhaustion_controls,
        allow_oversized_requests=True,
    )
    selected_resampling = any(
        plan.policy_code == POLICY_RESAMPLE_DEFERRED
        for plan in exhaustion_plan.box_plans
    )
    if selected_resampling:
        resampling_plan = plan_resampling(
            staged_particles,
            exhaustion_plan,
            radius_cubed_relative_error=config.radius_cubed_relative_error,
            mean_radius_relative_error=config.mean_radius_relative_error,
            surface_relative_error=config.surface_relative_error,
            diversity_absolute_error=config.diversity_absolute_error,
        )
        apply_resampling(staged_particles, resampling_plan)
        if staged_fields is not None:
            staged_fields._resample_particles(resampling_plan)
        released_counts = np.asarray(
            [len(plan.released_indices) for plan in resampling_plan.box_plans],
            dtype=np.int32,
        )
    else:
        released_counts = np.zeros(boxes, dtype=np.int32)
    policy_codes = np.asarray(
        [plan.policy_code for plan in exhaustion_plan.box_plans], dtype=np.int32
    )

    provisional_demand = np.ascontiguousarray(
        admitted_events.copy(), dtype=np.float64
    )
    scaling_required = np.ascontiguousarray(
        policy_codes == POLICY_SCALE_DEFERRED, dtype=np.bool_
    )
    requested_scale = np.array(
        config.requested_scale, dtype=np.float64, copy=True
    )
    minimum_scale = np.array(config.minimum_scale, dtype=np.float64, copy=True)
    minimum_volume = np.array(
        config.minimum_volume, dtype=np.float64, copy=True
    )
    resolved_scale = np.zeros(boxes, dtype=np.float64)
    _, represented_events, resolved_scale = apply_representative_volume_scaling(
        staged_particles,
        provisional_demand,
        scaling_required,
        requested_scale,
        minimum_scale,
        minimum_volume,
        resolved_scale,
    )
    if native and scaling_required[0]:
        _validate_scaled_counts(particles, staged_particles)
    reduction = admitted_events - represented_events
    if (
        not np.all(np.isfinite(represented_events))
        or np.any(represented_events < 0.0)
        or not np.all(np.isfinite(reduction))
        or np.any(reduction < 0.0)
    ):
        raise ValueError(
            "represented source demand must be finite and nonnegative"
        )
    requested_counts = _request_counts(
        represented_events, config.maximum_slot_weight, capacity, native=native
    )
    request_capacity = max(1, int(np.max(requested_counts, initial=0)))
    request_masses = np.zeros(
        (boxes, request_capacity, species), dtype=np.float64
    )
    request_concentration = np.zeros(
        (boxes, request_capacity), dtype=np.float64
    )
    request_charge = np.zeros((boxes, request_capacity), dtype=np.float64)
    subnormal_transfer = False
    for box_index, count in enumerate(requested_counts):
        prefix = int(count)
        if prefix:
            request_masses[box_index, :prefix] = source_mass
            request_concentration[box_index, :prefix] = (
                represented_events[box_index] / prefix
            )
            request_charge[box_index, :prefix] = config.source_charge
        weight = request_concentration[box_index, 0]
        if native and weight > config.maximum_slot_weight:
            raise ValueError("source slot weight exceeds maximum_slot_weight")
        admitted = diagnostics.gas_admitted_event_count[box_index]
        volume = staged_particles.volume[box_index]
        if native and min(weight, admitted, volume) < np.finfo(float).tiny:
            subnormal_transfer = True
            # Dividing the rounded count by volume can round straight
            # back to the admitted density and conceal a large error.
            actual = Fraction(weight) * prefix
            expected = Fraction(admitted) * Fraction(volume)
            if abs(actual - expected) > expected / 10**12:
                raise ValueError("represented source count lost precision")
    counts_before_birth = (
        staged_particles.population.copy()
        if staged_fields is not None
        else None
    )
    activated_counts = activate_slots(
        staged_particles,
        request_masses,
        request_concentration,
        request_charge,
        requested_counts,
    )
    if staged_fields is not None and counts_before_birth is not None:
        staged_fields._activate_particles(
            counts_before_birth, staged_particles.population
        )
        staged_fields.validate_layout(
            field_dimensions(staged_particles, gas),
            staged_particles.distribution_type,
            staged_particles.population > 0,
        )
    density_events = represented_events
    if native:
        density_events = np.minimum(
            represented_events / staged_particles.volume,
            diagnostics.gas_admitted_event_count,
        )
    gas_mass_removed = density_events[:, None] * demand.per_event_mass[None, :]
    gas_scale = np.ones_like(resolved_scale) if native else resolved_scale
    staged_gas = gas_scale[:, None] * gas_pre - gas_mass_removed
    carry = (
        config.carry
        if native and isinstance(config, _SubstepCommitConfig)
        else None
    )
    lanes: set[int] = set()
    if native and diagnostics.gas_admitted_event_count[0] > 0:
        # Screen both the debit and the balance. Allow twice the 1e-12
        # slot tolerance for packaging and intermediate float64 rounding.
        # Near exhaustion, rounding the density can even change the sign
        # of the remaining gas, at any scale. Bill those slots exactly.
        debit = gas_mass_removed[0]
        with np.errstate(under="ignore"):
            bound = _NORMAL_SPACING + 2e-12 * debit
        # With subnormal counts or volume, the pre-split count can even
        # hide the limiting gas. Bill every reactant from the stored slots.
        small = (demand.per_event_mass > 0) & (
            (debit <= bound) | (staged_gas[0] <= bound) | subnormal_transfer
        )
        lanes.update(np.flatnonzero(small))
        if carry is not None:
            lanes.update(carry.balances)
    # Even a single gas-limited step can round a subnormal event density
    # upward too far to pay for the represented births.
    if lanes and carry is None:
        carry = _GasCarry(np.zeros_like(gas_pre))
    if carry is not None:
        roundoff = carry.roundoff
        # Admission ensures gas >= debit, so FastTwoSum recovers the part
        # lost to subtraction. Both terms are densities even after scaling.
        error = (gas_pre - staged_gas) - gas_mass_removed
        correction = roundoff + error
        corrected = np.where(
            gas_mass_removed > 0, staged_gas + correction, staged_gas
        )
        next_roundoff = (staged_gas - corrected) + correction
        staged_gas = corrected
        next_balances = carry.balances
        if lanes:
            # All activated slots share one stored weight. Rounding the
            # density before billing can flip a half-spacing gas debit.
            exact_density = (
                Fraction(request_concentration[0, 0])
                * int(activated_counts[0])
                / Fraction(staged_particles.volume[0])
            )
            next_balances = _stage_small_debits(
                carry,
                gas_pre,
                demand.per_event_mass,
                diagnostics,
                exact_density,
                lanes,
                gas_mass_removed,
                staged_gas,
                next_roundoff,
            )
    if (
        not np.all(np.isfinite(staged_gas))
        or np.any(staged_gas < 0.0)
        or not np.all(np.isfinite(gas_mass_removed))
    ):
        raise ValueError(
            "final gas concentration must be finite and nonnegative"
        )
    particle_post = _conservation_mass(staged_particles)
    if native:
        mapped_pre = np.zeros_like(particle_pre)
        mapped_post = np.zeros_like(particle_post)
        mapping = cast(NucleationSpeciesMap, config.species_map)
        for gas_index, particle_index in mapping.gas_to_particle:
            mapped_pre[:, particle_index] = gas_pre[:, gas_index]
            mapped_post[:, particle_index] = staged_gas[:, gas_index]
        expected_total = particle_pre + mapped_pre
        post_total = particle_post + mapped_post
    else:
        expected_total = resolved_scale[:, None] * (particle_pre + gas_pre)
        post_total = particle_post + staged_gas
    residual = post_total - expected_total
    if not np.all(np.isfinite(residual)) or not np.allclose(
        post_total, expected_total, rtol=1e-12, atol=1e-30
    ):
        raise ValueError(
            "particle and gas source transaction must conserve mass"
        )
    residual_events = np.zeros(boxes, dtype=np.float64)
    finalized = FinalizedSourceDiagnostics(
        potential_event_count=potential_events,
        gas_admitted_event_count=admitted_events,
        represented_event_count=represented_events,
        gas_limited_event_count=limited_events,
        representation_reduction_event_count=reduction,
        residual_event_count=residual_events,
        limiting_species_index=diagnostics.limiting_species_index,
        gas_mass_removed=gas_mass_removed,
        requested_slot_count=requested_counts,
        activated_slot_count=activated_counts,
        released_slot_count=released_counts,
        exhaustion_policy_code=policy_codes,
        representative_volume_scale=resolved_scale,
        conservation_residual=residual,
        event_count_units="count" if native else "m^-3",
    )
    targets: tuple[NDArray[np.generic], ...] = (
        particles.masses,
        particles.population,
        particles.charge,
        particles.volume,
        gas.concentration,
    )
    candidates: tuple[NDArray[np.generic], ...] = (
        staged_particles.masses,
        staged_particles.population,
        staged_particles.charge,
        staged_particles.volume,
        staged_gas,
    )
    if carry is not None:
        targets += (carry.roundoff,)
        candidates += (next_roundoff,)
    if staged_fields is not None and extension_fields is not None:
        targets += tuple(array for _, array in extension_fields.items())
        targets += tuple(
            array for _, array in extension_fields.transaction_arrays()
        )
        candidates += tuple(array for _, array in staged_fields.items())
        candidates += tuple(
            array for _, array in staged_fields.transaction_arrays()
        )
    snapshots = tuple(target.copy() for target in targets)
    attempted = 0
    try:
        for target, candidate in zip(targets, candidates, strict=True):
            attempted += 1
            np.copyto(target, candidate)
    except Exception as error:
        try:
            for index in reversed(range(attempted)):
                targets[index][...] = snapshots[index]
        except Exception as rollback_error:
            raise error from rollback_error
        raise
    if carry is not None:
        carry.balances = next_balances
    return finalized
