"""Resident, finite-population coagulation of weighted statistical particles."""

import json
from copy import copy
from numbers import Integral, Real

import numpy as np
import warp as wp

from particula.dynamics.coagulation.statistical_coagulation import (
    DEFAULT_MAX_EVENTS,
    DEFAULT_MAX_PAIR_EVALUATIONS,
    StatisticalCoagulationLayout,
    get_max_statistical_cohorts,
    validate_statistical_cohorts,
)
from particula.gpu.dynamics.van_der_waals import (
    DISTANCES,
    RATIO_INTERVALS,
    CaptureData,
    prepare_capture,
)
from particula.gpu.kernels import _statistical_coagulation as kernels
from particula.gpu.kernels import _statistical_coagulation_opt as opt_kernels
from particula.gpu.kernels import _statistical_size_first as sized
from particula.gpu.kernels._coagulation_config import (
    BROWNIAN_MECHANISM_FLAG,
    CHARGED_HARD_SPHERE_MECHANISM_FLAG,
    COAGULATION_ALGORITHM_MODES,
    SEDIMENTATION_SP2016_MECHANISM_FLAG,
    VAN_DER_WAALS_MECHANISM_FLAG,
    CoagulationMechanismConfig,
    resolve_coagulation_mechanism_config,
    validate_coagulation_mechanism_capabilities,
)
from particula.particles._statistical.condensation_shape import (
    _get_condensation_shape,
)
from particula.particles.statistical_archive import pack, unpack

DEFAULT_MAX_WORKSPACE_BYTES = 256 * 1024**2
_FIELDS = {
    "mass": np.float64,
    "count": np.float64,
    "charge": np.int64,
    "origin": np.int32,
    "subgroup": np.int32,
}
_MAX_INT = np.iinfo(np.int32).max


class StatisticalCoagulationEventBudgetError(OverflowError):
    """The sampled path required more events than the configured budget."""


def _positive_integer(name, value, maximum):
    """Validate one positive work limit before allocating or launching."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 < value <= maximum
    ):
        raise ValueError(f"{name} must be a positive integer up to {maximum}")
    return int(value)


def _dimensions(particles, intervals, pair_budget, sampler):
    """Preflight refined cohort widths before subdividing shapes."""
    if sampler == "size_first":
        initial = 0
        for box in particles.boxes:
            packet = _get_condensation_shape(box.packet)
            continuous = (packet["node_count"] > 0).all(axis=1)
            parts = 1 + (intervals - 1) // packet["resolution"][continuous]
            initial = max(initial, int(parts.sum()) + int((~continuous).sum()))
        slots = max(1, initial)
        if slots > _MAX_INT:
            raise OverflowError("statistical cohort capacity exceeds int32")
        return particles.n_boxes, slots, particles.n_species + 1
    slots = get_max_statistical_cohorts(pair_budget)
    for box in particles.boxes:
        validate_statistical_cohorts(
            _get_condensation_shape(box.packet), intervals, pair_budget
        )
    return particles.n_boxes, slots, particles.n_species + 1


def _workspace_bytes(boxes, slots, materials):
    """Bound device array bytes including an outer transaction."""
    # Three live ledgers (source, candidate, staged update), counters, one
    # reusable race, forcing, material density, immutable geometry and keys.
    ledger_bytes = boxes * (slots * (8 * materials + 24) + 8)
    return 3 * ledger_bytes + boxes * (32 * slots + 84) + 8 * materials


def _clone_cohorts(state):
    """Clone all mutable cohort arrays directly on their owning device."""
    result = kernels.Cohorts()
    for field in _FIELDS:
        setattr(result, field, wp.clone(getattr(state, field)))
    return result


def _check_status(status):
    """Translate device failure codes while the caller still owns its inputs."""
    failed = np.flatnonzero(status < 0)
    if not len(failed):
        return
    box = failed[0]
    code = status[box]
    message = f"statistical coagulation in box {box}: "
    if code == -1:
        raise StatisticalCoagulationEventBudgetError(
            message + "event budget exceeded"
        )
    if code == -8:
        raise OverflowError(message + "size-first proposal budget exceeded")
    if code == -2:
        raise OverflowError(message + "pair or cohort capacity exceeded")
    if code == -4:
        raise OverflowError(message + "RNG counter exhausted")
    if code == -5:
        raise FloatingPointError(
            message + "event is below representable precision"
        )
    if code == -7:
        raise OverflowError(message + "daughter charge exceeds int64")
    if code == -6:
        raise ValueError(
            message
            + "invalid temperature, pressure, dissipation or fluid density"
        )
    raise ValueError(
        message + "invalid member, charge, pair rate or capture domain"
    )


def _validate_checkpoint_arrays(state, template, owner):
    """Check ledger array dimensions, units and finiteness before device upload.

    Args:
        state: Flat numeric checkpoint fields.
        template: Original CPU shape used to identify surviving parents.
        owner: Validated controls and planned device dimensions.
    """
    for field, dtype in _FIELDS.items():
        shape = owner._shape if field == "mass" else owner._shape[:2]
        if state[field].shape != shape or state[field].dtype != dtype:
            raise ValueError(
                f"invalid statistical coagulation checkpoint {field}"
            )
    for field, dtype, shape in (
        ("counter", np.uint64, (owner.n_boxes,)),
        ("stream_keys", np.uint64, (owner.n_boxes,)),
        ("elapsed", np.float64, ()),
        ("last_events", np.int32, (owner.n_boxes,)),
    ):
        if state[field].shape != shape or state[field].dtype != dtype:
            raise ValueError(
                f"invalid statistical coagulation checkpoint {field}"
            )
    elapsed = state["elapsed"].item()
    if (
        not np.isfinite(elapsed)
        or elapsed < 0
        or not np.isfinite(state["count"]).all()
        or np.any(state["count"] < 0)
        or not np.isfinite(state["mass"]).all()
        or np.any(state["mass"] < 0)
        or np.unique(state["stream_keys"]).size != owner.n_boxes
        or np.any(state["last_events"] < 0)
        or np.any(state["last_events"] > owner.max_events)
    ):
        raise ValueError(
            "invalid statistical coagulation checkpoint physical values"
        )
    layout = StatisticalCoagulationLayout.from_particles(
        template,
        flank_intervals=owner.flank_intervals,
        **owner._layout_options(),
    )
    for box in range(owner.n_boxes):
        _validate_checkpoint_box(
            state, layout, box, elapsed, owner.max_batch_size
        )


def _validate_checkpoint_box(state, layout, box, elapsed, max_batch_size):
    """Verify one parcel's physical inventory and shape-cohort provenance.

    Args:
        state: Flat host checkpoint arrays.
        layout: Original statistical shape and physical parent cohorts.
        box: Positional parcel index.
        elapsed: Accumulated duration since binding (s).
        max_batch_size: Maximum initial multiplicity of any daughter cohort.
    """
    initial = layout.template.boxes[box]
    initial_mass, initial_count, initial_charge, initial_group = (
        layout.box_arrays(box)
    )
    count = state["count"][box]
    live = count > 0
    if np.any(np.diff(live.astype(int)) > 0):
        raise ValueError(
            "invalid statistical coagulation checkpoint cohort order"
        )
    mass, charge, origin, group = (
        state[field][box, live]
        for field in ("mass", "charge", "origin", "subgroup")
    )
    parent = origin >= 0
    source = origin[parent]
    if (
        np.any(origin < -1)
        or np.any(source >= len(initial_count))
        or np.any(np.diff(source) <= 0)
        or np.any(np.diff(parent.astype(int)) > 0)
        or (
            elapsed == 0
            and (
                not np.array_equal(count[live], initial_count)
                or not np.array_equal(origin, np.arange(len(initial_count)))
                or state["counter"][box] != initial.rng[1]
                or state["last_events"][box]
            )
        )
        or np.any(count[live][~parent] > max_batch_size)
        or count.sum() > initial_count.sum() * (1.0 + 1e-13)
        or np.any(group[~parent] != -1)
        or np.any(mass.sum(axis=1) <= 0)
        or not np.array_equal(mass[parent], initial_mass[source])
        or not np.array_equal(charge[parent], initial_charge[source])
        or not np.array_equal(group[parent], initial_group[source])
        or np.any(count[live][parent] > initial_count[source])
        or state["counter"][box] < initial.rng[1]
        or not np.isfinite(initial.clock + elapsed)
    ):
        raise ValueError(
            "invalid statistical coagulation checkpoint cohort lineage"
        )
    if not np.allclose(
        count[live] @ mass,
        initial_count @ initial_mass,
        rtol=1e-10,
        atol=0,
    ):
        raise ValueError("statistical species inventory mismatch")
    charge_scale = np.dot(initial_count, np.abs(initial_charge.astype(float)))
    if (
        abs(
            count[live] @ charge.astype(float)
            - initial_count @ initial_charge.astype(float)
        )
        > 1e-10 * charge_scale
    ):
        raise ValueError("statistical coagulation checkpoint charge mismatch")


class WarpStatisticalCoagulation:
    """Retain statistical shape cohorts on one Warp device between collisions.

    Rates use wet member radii, integer charges, physical multiplicities and
    parcel volume. Races evaluate the occupied unordered pairs exactly without
    allocating a square kernel matrix. The operation commits all boxes together.
    """

    def __init__(
        self,
        particles,
        *,
        device,
        stream_keys=None,
        sampler="full_pairs",
        max_batch_size=1,
        algorithm_mode="optimized",
        flank_intervals=1,
        max_events=DEFAULT_MAX_EVENTS,
        max_pair_evaluations=DEFAULT_MAX_PAIR_EVALUATIONS,
        max_workspace_bytes=DEFAULT_MAX_WORKSPACE_BYTES,
    ):
        """Bind CPU shape cohorts and keyed streams to one device.

        Args:
            particles: Statistical particles, with independent physical box IDs.
            device: Warp device, such as "cuda:0".
            sampler: "full_pairs" for an exact pair CDF or "size_first" for
                Brownian size-bin thinning.
            max_batch_size: Physical pair cap per full-pair jump. Above one,
                group whole collisions with inverse-frequency weighting.
                This changes fluctuations and can shift later means. The
                optimized mode uses tiled full-pair rebuilds for batches.
            algorithm_mode: Kernel evaluation mode: ``"optimized"`` (default,
                reusing parcel gas properties and exact zero-charge-product
                limits) or ``"reference"`` (textbook per-pair evaluation).
            stream_keys: Optional distinct unsigned 64-bit keys by logical box.
                Default keys combine the saved root seed and physical box ID.
            flank_intervals: Minimum equal-number segments per fitted flank.
            max_events: Maximum accepted packet events per parcel per step.
            max_pair_evaluations: Maximum unordered pairs per full-pair
                race or in-interval proposals per size-first parcel and step.
            max_workspace_bytes: Limit on planned device workspace bytes,
                including
                staging for an outer candidate and its atomic event step.
        """
        if sampler not in ("full_pairs", "size_first"):
            raise ValueError("sampler must be full_pairs or size_first")
        if (
            not isinstance(algorithm_mode, str)
            or algorithm_mode not in COAGULATION_ALGORITHM_MODES
        ):
            raise ValueError(
                "algorithm_mode must be 'optimized' or 'reference'"
            )
        self.max_batch_size = _positive_integer(
            "max_batch_size", max_batch_size, 2**53
        )
        if self.max_batch_size > 1 and sampler != "full_pairs":
            raise ValueError("max_batch_size > 1 requires full_pairs")
        self.sampler = sampler
        self.algorithm_mode = algorithm_mode
        self._set_options(
            flank_intervals,
            max_events,
            max_pair_evaluations,
            max_workspace_bytes,
        )
        particles.validate_representation()
        self._shape = _dimensions(
            particles,
            self.flank_intervals,
            self.max_pair_evaluations,
            self.sampler,
        )
        if self.workspace_bytes > self.max_workspace_bytes:
            raise MemoryError(
                "statistical coagulation workspace exceeds byte limit"
            )
        self.device = str(wp.get_device(device))
        self._layout = StatisticalCoagulationLayout.from_particles(
            particles,
            flank_intervals=self.flank_intervals,
            **self._layout_options(),
        )
        boxes, slots, _ = self._shape
        host = {
            field: np.zeros(
                self._shape if field == "mass" else (boxes, slots), dtype=dtype
            )
            for field, dtype in _FIELDS.items()
        }
        for box in range(boxes):
            mass, count, charge, subgroup = self._layout.box_arrays(box)
            end = len(count)
            for field, values in (
                ("mass", mass),
                ("count", count),
                ("charge", charge),
                ("origin", np.arange(end)),
                ("subgroup", subgroup),
            ):
                host[field][box, :end] = values
        self._state = self._upload(host)
        self._volume = wp.array(particles.volume, device=self.device)
        self._density = wp.array(
            np.r_[particles.density, 1000.0], device=self.device
        )
        if stream_keys is None:
            stream_keys = [
                np.random.SeedSequence(
                    (int(box.rng[0]), box_id)
                ).generate_state(1, dtype=np.uint64)[0]
                for box, box_id in zip(
                    particles.boxes, particles.box_ids, strict=True
                )
            ]
        if (
            len(stream_keys) != boxes
            or len(set(stream_keys)) != boxes
            or any(
                isinstance(key, bool)
                or not isinstance(key, Integral)
                or not 0 <= int(key) < 2**64
                for key in stream_keys
            )
        ):
            raise ValueError(
                "box stream keys must be distinct unsigned 64-bit integers"
            )
        self._key = wp.array(
            np.asarray(stream_keys, dtype=np.uint64), device=self.device
        )
        self._counter = wp.array(
            np.asarray(
                [box.rng[1] for box in particles.boxes], dtype=np.uint64
            ),
            device=self.device,
        )
        self._elapsed = 0.0
        self.last_events = np.zeros(boxes, np.int32)
        self._live_slots = int((host["count"] > 0).sum(axis=1).max())
        self._opt_cache = None

    def _layout_options(self):
        """Bind size-first shapes against linear cohort storage."""
        if self.sampler == "size_first":
            return {"max_cohorts": self._shape[1]}
        return {"pair_budget": self.max_pair_evaluations}

    def _set_options(
        self,
        flank_intervals,
        max_events,
        max_pair_evaluations,
        max_workspace_bytes,
    ):
        """Bind work limits to device index ranges."""
        self.flank_intervals = _positive_integer(
            "flank_intervals", flank_intervals, _MAX_INT
        )
        self.max_events = _positive_integer("max_events", max_events, _MAX_INT)
        self.max_pair_evaluations = _positive_integer(
            "max_pair_evaluations", max_pair_evaluations, _MAX_INT
        )
        self.max_workspace_bytes = _positive_integer(
            "max_workspace_bytes", max_workspace_bytes, np.iinfo(np.int64).max
        )

    @property
    def n_boxes(self):
        """Number of independently sampled physical boxes."""
        return self._shape[0]

    @property
    def workspace_bytes(self):
        """Peak planned device array bytes for ordinary thermal mechanisms."""
        base = _workspace_bytes(*self._shape)
        boxes, slots, _ = self._shape
        if self.algorithm_mode == "optimized":
            # Cached transport, row/subgroup/tile scratch, and forcing fields.
            base += boxes * (72 * slots + 8 * opt_kernels.BOX_BLOCK_DIM + 116)
        if self.sampler == "size_first":
            tiles = (slots + sized.TILE_SLOTS - 1) // sized.TILE_SLOTS
            base += boxes * (
                16
                + 8 * sized.BIN_COUNT * tiles
                + 4 * slots
                + sized.BIN_COUNT * 5 * 8
                + sized.BIN_COUNT**2 * 8
                + 4
            )
        return base

    def _resolve_mechanism(self, mechanism_config):
        """Validate mechanism_config and enforce carrier algorithm_mode."""
        config = (
            CoagulationMechanismConfig(algorithm_mode=self.algorithm_mode)
            if mechanism_config is None
            else mechanism_config
        )
        resolved = resolve_coagulation_mechanism_config(config)
        validate_coagulation_mechanism_capabilities(resolved)
        if resolved.algorithm_mode != self.algorithm_mode:
            raise ValueError(
                "mechanism_config.algorithm_mode must match carrier "
                "algorithm_mode"
            )
        return config, resolved

    def get_workspace_bytes(self, mechanism_config=None):
        """Return peak bytes including the dispersion capture table.

        Args:
            mechanism_config: Optional native additive mechanism selection.

        Returns:
            Conservative device array byte bound (excluding Warp runtime and
            JIT).
        """
        config, resolved = self._resolve_mechanism(mechanism_config)
        extra = 0
        if resolved.mask & VAN_DER_WAALS_MECHANISM_FLAG:
            extra += DISTANCES.nbytes * (
                1
                + 3
                * (RATIO_INTERVALS + 1)
                * (config.relative_permittivity != 1)
            )
        if self.algorithm_mode == "optimized" and (
            resolved.mask & CHARGED_HARD_SPHERE_MECHANISM_FLAG
        ):
            boxes, slots, _ = self._shape
            extra += boxes * (44 * slots + 12 * opt_kernels.BOX_BLOCK_DIM + 16)
        return self.workspace_bytes + extra

    def _upload(self, fields):
        """Copy cohort arrays from a validated host ledger."""
        state = kernels.Cohorts()
        for field in _FIELDS:
            setattr(state, field, wp.array(fields[field], device=self.device))
        return state

    def copy(self):
        """Create an independent device-to-device fork for outer transactions.

        Returns:
            Carrier with independent mutable cohorts, RNG counters and
            diagnostics.
        """
        result = copy(self)
        result._state = _clone_cohorts(self._state)
        result._counter = wp.clone(self._counter)
        result.last_events = self.last_events.copy()
        result._opt_cache = None
        return result

    def _field(self, value, name):
        """Bind one fp64 scalar or per-box field on the bound device."""
        if isinstance(value, wp.array):
            if (
                value.dtype != wp.float64
                or value.shape != (self.n_boxes,)
                or str(value.device) != self.device
            ):
                raise ValueError(
                    f"{name} requires one fp64 device value per box"
                )
            return value
        raw = np.asarray(value)
        if raw.dtype.kind not in "fiu" or raw.shape not in (
            (),
            (self.n_boxes,),
        ):
            raise ValueError(f"{name} must be numeric and scalar or per-box")
        return wp.array(
            np.broadcast_to(raw, (self.n_boxes,)).astype(np.float64),
            device=self.device,
        )

    def _field_into(self, value, name, target):
        """Bind fp64 forcing reusing preallocated target for host inputs."""
        if isinstance(value, wp.array):
            if (
                value.dtype != wp.float64
                or value.shape != (self.n_boxes,)
                or str(value.device) != self.device
            ):
                raise ValueError(
                    f"{name} requires one fp64 device value per box"
                )
            return value
        raw = np.asarray(value)
        if raw.dtype.kind not in "fiu" or raw.shape not in (
            (),
            (self.n_boxes,),
        ):
            raise ValueError(f"{name} must be numeric and scalar or per-box")
        target.assign(
            np.ascontiguousarray(
                np.broadcast_to(raw, (self.n_boxes,)), dtype=np.float64
            )
        )
        return target

    def _prepare(
        self,
        temperature,
        pressure,
        mechanism_config,
        turbulent_dissipation,
        fluid_density,
        settling_density,
        *,
        reuse_race=None,
        reuse_cache=None,
    ):
        """Bind forcing, scratch and a native kernel."""
        config, resolved = self._resolve_mechanism(mechanism_config)
        if self.sampler == "size_first" and resolved.mask != 1:
            raise ValueError("size_first requires the Brownian mechanism alone")
        if self.get_workspace_bytes(config) > self.max_workspace_bytes:
            raise MemoryError(
                "statistical coagulation workspace exceeds byte limit"
            )
        if isinstance(settling_density, str) and settling_density == "mean":
            density_override = -1.0
        elif (
            isinstance(settling_density, Real)
            and np.isfinite(settling_density)
            and settling_density >= 0
        ):
            density_override = float(settling_density)
        else:
            raise ValueError(
                "settling_density requires a nonnegative density or 'mean'"
            )
        forcing = kernels.Forcing()
        if reuse_cache is not None:
            forcing.temperature = self._field_into(
                temperature, "temperature", reuse_cache["f_temp"]
            )
            forcing.pressure = self._field_into(
                pressure, "pressure", reuse_cache["f_press"]
            )
            forcing.dissipation = self._field_into(
                turbulent_dissipation,
                "turbulent_dissipation",
                reuse_cache["f_diss"],
            )
            forcing.fluid_density = self._field_into(
                fluid_density, "fluid_density", reuse_cache["f_fluid"]
            )
        else:
            forcing.temperature = self._field(temperature, "temperature")
            forcing.pressure = self._field(pressure, "pressure")
            forcing.dissipation = self._field(
                turbulent_dissipation, "turbulent_dissipation"
            )
            forcing.fluid_density = self._field(fluid_density, "fluid_density")
        forcing.volume = self._volume
        forcing.max_batch_size = float(self.max_batch_size)
        if reuse_race is not None:
            race = reuse_race
            race.status.zero_()
            race.events.zero_()
            race.extent.zero_()
            race.elapsed.zero_()
            race.rate.zero_()
            race.settling_density.zero_()
        else:
            race = kernels.Race()
            for name in ("status", "events", "extent"):
                setattr(
                    race,
                    name,
                    wp.zeros(self.n_boxes, dtype=wp.int32, device=self.device),
                )
            for name in ("elapsed", "rate", "settling_density"):
                setattr(
                    race,
                    name,
                    wp.zeros(
                        self.n_boxes, dtype=wp.float64, device=self.device
                    ),
                )
            for name in ("radius", "wet_mass", "row_rate", "subgroup_count"):
                setattr(
                    race,
                    name,
                    wp.empty(
                        self._shape[:2], dtype=wp.float64, device=self.device
                    ),
                )
        wp.launch(
            kernels.validate_forcing,
            self.n_boxes,
            inputs=[forcing, race.status],
            device=self.device,
        )
        capture = (
            prepare_capture(
                config.hamaker_constant,
                config.relative_permittivity,
                self.device,
            )
            if resolved.mask & VAN_DER_WAALS_MECHANISM_FLAG
            else CaptureData()
        )
        mask = resolved.mask | (resolved.charged_model << 8)
        use_optimized = wp.int32(
            1 if resolved.algorithm_mode == "optimized" else 0
        )
        return race, forcing, mask, capture, density_override, use_optimized

    def _get_opt_scratch(self, shape):
        """Allocate or reuse device scratch for algorithm_mode='optimized'."""
        boxes, slots, _ = shape
        cache = getattr(self, "_opt_cache", None)
        if cache is not None and cache["shape"] == shape:
            return cache
        device = self.device
        transport = opt_kernels.Transport()
        transport.gas = wp.empty((boxes, 6), dtype=wp.float64, device=device)
        transport.diffusivity = wp.empty(
            (boxes, slots), dtype=wp.float64, device=device
        )
        transport.collection_length = wp.empty(
            (boxes, slots), dtype=wp.float64, device=device
        )
        transport.thermal_speed = wp.empty(
            (boxes, slots), dtype=wp.float64, device=device
        )
        transport.settling_speed = wp.empty(
            (boxes, slots), dtype=wp.float64, device=device
        )
        transport.collection_length_sq = wp.empty(
            (boxes, slots), dtype=wp.float64, device=device
        )
        transport.thermal_speed_sq = wp.empty(
            (boxes, slots), dtype=wp.float64, device=device
        )
        transport.row_sed_rate = wp.zeros(
            (boxes, slots), dtype=wp.float64, device=device
        )
        race = kernels.Race()
        for name in ("status", "events", "extent"):
            setattr(race, name, wp.zeros(boxes, dtype=wp.int32, device=device))
        for name in ("elapsed", "rate", "settling_density"):
            setattr(
                race, name, wp.zeros(boxes, dtype=wp.float64, device=device)
            )
        for name in ("radius", "wet_mass", "row_rate", "subgroup_count"):
            setattr(
                race,
                name,
                wp.empty((boxes, slots), dtype=wp.float64, device=device),
            )
        staged = kernels.Cohorts()
        for field, dtype in _FIELDS.items():
            setattr(
                staged,
                field,
                wp.zeros(
                    shape if field == "mass" else (boxes, slots),
                    dtype=wp.dtype_from_numpy(dtype),
                    device=device,
                ),
            )
        cache = {
            "shape": shape,
            "transport": transport,
            "race": race,
            "staged": staged,
            "staged_counter": wp.empty(boxes, dtype=wp.uint64, device=device),
            "col_scratch": wp.empty(
                (boxes, slots), dtype=wp.float64, device=device
            ),
            "row_recompute": wp.empty(
                (boxes, slots), dtype=wp.int32, device=device
            ),
            "sg_last": wp.empty((boxes, slots), dtype=wp.int32, device=device),
            "slice_sums": wp.empty(
                (boxes, opt_kernels.BOX_BLOCK_DIM),
                dtype=wp.float64,
                device=device,
            ),
            "event_meta": wp.empty((boxes, 6), dtype=wp.int32, device=device),
            "step_summary": wp.empty((boxes, 3), dtype=wp.int32, device=device),
            "f_temp": wp.empty(boxes, dtype=wp.float64, device=device),
            "f_press": wp.empty(boxes, dtype=wp.float64, device=device),
            "f_diss": wp.empty(boxes, dtype=wp.float64, device=device),
            "f_fluid": wp.empty(boxes, dtype=wp.float64, device=device),
            "charge_buckets": None,
            "envelope": self._envelope_for(shape)
            if self.sampler == "size_first"
            else None,
        }
        self._opt_cache = cache
        return cache

    def _get_charge_buckets(self, cache):
        """Lazily allocate packed charge-sign buckets for charged kernels."""
        buckets = cache.get("charge_buckets")
        if buckets is not None:
            return buckets
        from particula.gpu.kernels import _statistical_coagulation_v3 as v3

        boxes, slots, _ = cache["shape"]
        device = self.device
        buckets = v3.ChargeBuckets()
        buckets.slot = wp.empty((boxes, slots), dtype=wp.int32, device=device)
        buckets.radius = wp.empty(
            (boxes, slots), dtype=wp.float64, device=device
        )
        buckets.diffusivity = wp.empty(
            (boxes, slots), dtype=wp.float64, device=device
        )
        buckets.thermal_speed_sq = wp.empty(
            (boxes, slots), dtype=wp.float64, device=device
        )
        buckets.charge = wp.empty(
            (boxes, slots), dtype=wp.float64, device=device
        )
        buckets.count = wp.empty(
            (boxes, slots), dtype=wp.float64, device=device
        )
        buckets.offsets = wp.zeros((boxes, 4), dtype=wp.int32, device=device)
        buckets.thread_counts = wp.zeros(
            (boxes, 3 * v3.BOX_BLOCK_DIM), dtype=wp.int32, device=device
        )
        cache["charge_buckets"] = buckets
        return buckets

    def _envelope_for(self, shape):
        """Allocate size-first envelope buffers for the requested shape."""
        result = sized.Envelope()
        boxes, slots, _ = shape
        result.bin_index = wp.empty(
            (boxes, slots), dtype=wp.int32, device=self.device
        )
        result.maxima = wp.empty(
            (boxes, sized.BIN_COUNT, 5), dtype=wp.float64, device=self.device
        )
        result.cumulative = wp.empty(
            (boxes, sized.BIN_COUNT**2), dtype=wp.float64, device=self.device
        )
        result.radius_range = wp.empty(
            (boxes, 2), dtype=wp.float64, device=self.device
        )
        tiles = (slots + sized.TILE_SLOTS - 1) // sized.TILE_SLOTS
        result.tile_prefix = wp.empty(
            (boxes, sized.BIN_COUNT, tiles),
            dtype=wp.float64,
            device=self.device,
        )
        result.proposals = wp.zeros(boxes, dtype=wp.int32, device=self.device)
        return result

    def _rates_optimized(
        self,
        state,
        race,
        forcing,
        mask,
        capture,
        density_override,
        cache,
        row_dim,
    ):
        """Evaluate occupied upper-triangle pair hazards via tiled kernels."""
        boxes = self.n_boxes
        transport = cache["transport"]
        sg_last = cache["sg_last"]
        if row_dim > 0:
            wp.launch(
                kernels.member_properties,
                (boxes, row_dim),
                inputs=[state, self._density, race],
                device=self.device,
            )
        wp.launch_tiled(
            opt_kernels.admit_pairs_tiled,
            dim=[boxes],
            inputs=[
                forcing.max_batch_size,
                state,
                race,
                self.max_pair_evaluations,
                density_override,
                sg_last,
            ],
            block_dim=opt_kernels.BOX_BLOCK_DIM,
            device=self.device,
        )
        wp.launch(
            opt_kernels.prepare_gas_transport,
            boxes,
            inputs=[forcing, race, mask, transport],
            device=self.device,
        )
        if row_dim > 0:
            wp.launch(
                opt_kernels.prepare_member_transport,
                (boxes, row_dim),
                inputs=[state, race, forcing, mask, transport],
                device=self.device,
            )
            # Specialized tiles assume unit transfers in their bulk sums.
            unit = self.max_batch_size == 1
            if unit and mask == BROWNIAN_MECHANISM_FLAG:
                from particula.gpu.kernels import (
                    _statistical_coagulation_v3 as v3,
                )

                n_rblk = (row_dim + 3) // 4
                wp.launch(
                    v3.row_hazards_brownian_prefix,
                    (boxes, row_dim),
                    inputs=[state, race, forcing, transport, sg_last],
                    device=self.device,
                )
                wp.launch_tiled(
                    v3.row_hazards_brownian_4rows_tiled,
                    dim=[boxes, n_rblk],
                    inputs=[state, race, forcing, transport, sg_last],
                    block_dim=v3.ROW_BLOCK_DIM,
                    device=self.device,
                )
                wp.launch_tiled(
                    v3.row_hazards_brownian_fallback_tiled,
                    dim=[boxes, (row_dim + 15) // 16],
                    inputs=[state, race, forcing, transport],
                    block_dim=v3.ROW_BLOCK_DIM,
                    device=self.device,
                )
            elif unit and (mask & 0xFF) == CHARGED_HARD_SPHERE_MECHANISM_FLAG:
                from particula.gpu.kernels import (
                    _statistical_coagulation_v3 as v3,
                )

                buckets = self._get_charge_buckets(cache)
                wp.launch_tiled(
                    v3.pack_charge_buckets_tiled,
                    dim=[boxes],
                    inputs=[state, race, transport, buckets],
                    block_dim=v3.BOX_BLOCK_DIM,
                    device=self.device,
                )
                if (mask >> 8) == 2:
                    wp.launch(
                        v3.row_hazards_gatti_prefix,
                        (boxes, row_dim),
                        inputs=[state, race, forcing, transport, sg_last],
                        device=self.device,
                    )
                    wp.launch_tiled(
                        v3.row_hazards_gatti_bucketed_tiled,
                        dim=[boxes, row_dim],
                        inputs=[
                            state,
                            race,
                            forcing,
                            transport,
                            sg_last,
                            buckets,
                        ],
                        block_dim=v3.ROW_BLOCK_DIM,
                        device=self.device,
                    )
                elif (mask >> 8) == 0:
                    wp.launch(
                        v3.row_hazards_hardsphere_prefix,
                        (boxes, row_dim),
                        inputs=[state, race, forcing, transport, sg_last],
                        device=self.device,
                    )
                    wp.launch_tiled(
                        v3.row_hazards_hardsphere_bucketed_tiled,
                        dim=[boxes, row_dim],
                        inputs=[
                            state,
                            race,
                            forcing,
                            transport,
                            sg_last,
                            buckets,
                        ],
                        block_dim=v3.ROW_BLOCK_DIM,
                        device=self.device,
                    )
                else:
                    wp.launch(
                        v3.row_hazards_charged_prefix,
                        (boxes, row_dim),
                        inputs=[state, race, forcing, mask, transport, sg_last],
                        device=self.device,
                    )
                    wp.launch_tiled(
                        v3.row_hazards_charged_bucketed_tiled,
                        dim=[boxes, row_dim],
                        inputs=[
                            state,
                            race,
                            forcing,
                            mask,
                            transport,
                            sg_last,
                            buckets,
                        ],
                        block_dim=v3.ROW_BLOCK_DIM,
                        device=self.device,
                    )
                wp.launch_tiled(
                    v3.row_hazards_charged_fallback_tiled,
                    dim=[boxes, (row_dim + 15) // 16],
                    inputs=[state, race, forcing, mask],
                    block_dim=v3.ROW_BLOCK_DIM,
                    device=self.device,
                )
            elif unit and (mask & ~0xD) == 0 and mask != 0:
                from particula.gpu.kernels import (
                    _statistical_coagulation_v3 as v3,
                )

                n_rblk = (row_dim + 3) // 4
                wp.launch(
                    v3.row_hazards_additive_neutral_prefix,
                    (boxes, row_dim),
                    inputs=[state, race, forcing, mask, transport, sg_last],
                    device=self.device,
                )
                wp.launch_tiled(
                    v3.row_hazards_additive_neutral_4rows_tiled,
                    dim=[boxes, n_rblk],
                    inputs=[state, race, forcing, mask, transport, sg_last],
                    block_dim=v3.ROW_BLOCK_DIM,
                    device=self.device,
                )
                wp.launch_tiled(
                    v3.row_hazards_general_fallback_tiled,
                    dim=[boxes, (row_dim + 15) // 16],
                    inputs=[state, race, forcing, mask, capture, transport],
                    block_dim=v3.ROW_BLOCK_DIM,
                    device=self.device,
                )
            else:
                wp.launch_tiled(
                    opt_kernels.row_hazards_general_tiled,
                    dim=[boxes, row_dim],
                    inputs=[state, race, forcing, mask, capture, transport],
                    block_dim=opt_kernels.ROW_BLOCK_DIM,
                    device=self.device,
                )
        wp.launch_tiled(
            opt_kernels.sum_hazards_tiled,
            dim=[boxes],
            inputs=[race],
            block_dim=opt_kernels.BOX_BLOCK_DIM,
            device=self.device,
        )

    def _copy_state_into(self, target, shape):
        """Copy live cohorts into preallocated staging storage."""
        boxes, previous, materials = self._shape
        if self._shape == shape:
            for field in _FIELDS:
                wp.copy(getattr(target, field), getattr(self._state, field))
            return
        for field in _FIELDS:
            source = getattr(self._state, field)
            dest = getattr(target, field)
            dest.zero_()
            lanes = materials if field == "mass" else 1
            for box in range(boxes):
                wp.copy(
                    dest,
                    source,
                    dest_offset=box * shape[1] * lanes,
                    src_offset=box * previous * lanes,
                    count=previous * lanes,
                )

    def _rates(
        self,
        state,
        race,
        forcing,
        mask,
        capture,
        density_override,
        use_optimized,
    ):
        """Evaluate the occupied pair hazards with linear workspace."""
        for kernel, shape, args in (
            (
                kernels.member_properties,
                self._shape[:2],
                [state, self._density, race],
            ),
            (
                kernels.admit_pairs,
                self.n_boxes,
                [state, race, self.max_pair_evaluations, density_override],
            ),
            (
                kernels.row_hazards,
                self._shape[:2],
                [state, race, forcing, mask, capture, use_optimized],
            ),
            (kernels.sum_hazards, self.n_boxes, [race]),
        ):
            wp.launch(kernel, shape, inputs=args, device=self.device)

    def _stage_owner(self):
        """Plan linear daughter storage up to the byte cap for this step.

        One accepted event adds at most one live cohort. Retrying is unnecessary
        because the staged ledger reserves as many of these potential slots as
        the configured byte ceiling admits before drawing any ticket.
        """
        if self.sampler == "full_pairs":
            return self
        staged = copy(self)
        boxes, slots, materials = self._shape
        budget = min(self.max_events, self.max_pair_evaluations)
        needed = self._live_slots + budget
        if needed <= slots:
            return self
        low = slots
        high = min(_MAX_INT, max(slots, needed + budget))
        while low < high:
            midpoint = (low + high + 1) // 2
            staged._shape = (boxes, midpoint, materials)
            if staged.workspace_bytes <= self.max_workspace_bytes:
                low = midpoint
            else:
                high = midpoint - 1
        staged._shape = (boxes, low, materials)
        return staged

    def _stage_cohorts(self, shape):
        """Copy the current ledger to device staging with optional new slots."""
        if self._shape == shape:
            return _clone_cohorts(self._state)
        boxes, previous, materials = self._shape
        result = kernels.Cohorts()
        for field in _FIELDS:
            source = getattr(self._state, field)
            lanes = materials if field == "mass" else 1
            target = wp.zeros(
                shape if field == "mass" else shape[:2],
                dtype=source.dtype,
                device=self.device,
            )
            for box in range(boxes):
                wp.copy(
                    target,
                    source,
                    dest_offset=box * shape[1] * lanes,
                    src_offset=box * previous * lanes,
                    count=previous * lanes,
                )
            setattr(result, field, target)
        return result

    def _envelope(self):
        """Allocate cohort labels and fixed size bins for one transaction."""
        result = sized.Envelope()
        boxes, slots, _ = self._shape
        result.bin_index = wp.empty(
            (boxes, slots), dtype=wp.int32, device=self.device
        )
        result.maxima = wp.empty(
            (boxes, sized.BIN_COUNT, 5), dtype=wp.float64, device=self.device
        )
        result.cumulative = wp.empty(
            (boxes, sized.BIN_COUNT**2), dtype=wp.float64, device=self.device
        )
        result.radius_range = wp.empty(
            (boxes, 2), dtype=wp.float64, device=self.device
        )
        tiles = (slots + sized.TILE_SLOTS - 1) // sized.TILE_SLOTS
        result.tile_prefix = wp.empty(
            (boxes, sized.BIN_COUNT, tiles),
            dtype=wp.float64,
            device=self.device,
        )
        result.proposals = wp.zeros(boxes, dtype=wp.int32, device=self.device)
        return result

    def _proposal_rates(self, state, context, envelope):
        """Build a Brownian envelope from occupied cohorts in linear space."""
        race, forcing, _, _, density_override, _ = context
        for kernel, shape, args in (
            (
                kernels.member_properties,
                self._shape[:2],
                [state, self._density, race],
            ),
            (
                kernels.admit_pairs,
                self.n_boxes,
                [state, race, 2**63 - 1, density_override],
            ),
            (sized.reset_ranges, (self.n_boxes, sized.BIN_COUNT), [envelope]),
            (sized.radius_bounds, self._shape[:2], [race, envelope]),
            (sized.group_members, self._shape[:2], [race, forcing, envelope]),
            (
                sized.tile_weights,
                envelope.tile_prefix.shape,
                [state, race, envelope],
            ),
            (sized.prefix_tiles, (self.n_boxes, sized.BIN_COUNT), [envelope]),
            (
                sized.group_hazards,
                (self.n_boxes, sized.BIN_COUNT**2),
                [race, forcing, envelope],
            ),
            (sized.prefix_hazards, self.n_boxes, [race, envelope]),
        ):
            wp.launch(kernel, shape, inputs=args, device=self.device)

    def proposal_rate(
        self,
        temperature,
        pressure,
        *,
        mechanism_config=None,
        turbulent_dissipation=0.0,
        fluid_density=1.2,
        settling_density=0.0,
    ):
        """Evaluate the current candidate rate for adaptive work estimation.

        Args:
            temperature: Scalar or per-parcel temperature (K).
            pressure: Scalar or per-parcel pressure (Pa).
            mechanism_config: Optional native mechanism selection.
            turbulent_dissipation: Dissipation (m²/s³), scalar or per parcel.
            fluid_density: Gas density (kg/m³), scalar or per parcel.
            settling_density: Member, mean or fixed settling density (kg/m³).

        Returns:
            Per-parcel rates (s⁻¹). Size-first includes rejected candidates.
        """
        if self.algorithm_mode == "optimized":
            cache = self._get_opt_scratch(self._shape)
            context = self._prepare(
                temperature,
                pressure,
                mechanism_config,
                turbulent_dissipation,
                fluid_density,
                settling_density,
                reuse_race=cache["race"],
                reuse_cache=cache,
            )
            race, forcing, mask, capture, density_override, _ = context
            if self.sampler == "size_first":
                wp.launch_tiled(
                    opt_kernels.size_first_proposal_rate_tiled,
                    dim=[self.n_boxes],
                    inputs=[
                        self._state,
                        self._density,
                        race,
                        forcing,
                        cache["transport"],
                        cache["envelope"],
                    ],
                    block_dim=opt_kernels.BOX_BLOCK_DIM,
                    device=self.device,
                )
            else:
                self._rates_optimized(
                    self._state,
                    race,
                    forcing,
                    mask,
                    capture,
                    density_override,
                    cache,
                    self._live_slots,
                )
            _check_status(race.status.numpy())
            return race.rate.numpy().copy()
        context = self._prepare(
            temperature,
            pressure,
            mechanism_config,
            turbulent_dissipation,
            fluid_density,
            settling_density,
        )
        if self.sampler == "size_first":
            self._proposal_rates(self._state, context, self._envelope())
        else:
            self._rates(self._state, *context)
        race = context[0]
        _check_status(race.status.numpy())
        return race.rate.numpy()

    def total_propensity(
        self,
        temperature,
        pressure,
        *,
        mechanism_config=None,
        turbulent_dissipation=0.0,
        fluid_density=1.2,
        settling_density=0.0,
    ):
        """Evaluate event intensities without advancing RNG.

        Args:
            temperature: Temperature (K), scalar or one per parcel.
            pressure: Pressure (Pa), scalar or one per parcel.
            mechanism_config: Optional native thermal, settling and shear
                selection.
            turbulent_dissipation: Dissipation rate (m²/s³), scalar or per
                parcel.
            fluid_density: Carrier gas density (kg/m³), scalar or per parcel.
            settling_density: Member-specific (zero), parcel mean ("mean") or
                fixed
                settling reference density (kg/m³).

        Returns:
            Per-parcel event rates (s⁻¹) on the host.
        """
        if self.algorithm_mode == "optimized":
            cache = self._get_opt_scratch(self._shape)
            context = self._prepare(
                temperature,
                pressure,
                mechanism_config,
                turbulent_dissipation,
                fluid_density,
                settling_density,
                reuse_race=cache["race"],
                reuse_cache=cache,
            )
            race, forcing, mask, capture, density_override, _ = context
            self._rates_optimized(
                self._state,
                race,
                forcing,
                mask,
                capture,
                density_override,
                cache,
                self._live_slots,
            )
            _check_status(race.status.numpy())
            return race.rate.numpy().copy()
        context = self._prepare(
            temperature,
            pressure,
            mechanism_config,
            turbulent_dissipation,
            fluid_density,
            settling_density,
        )
        self._rates(self._state, *context)
        race = context[0]
        _check_status(race.status.numpy())
        return race.rate.numpy()

    def step(
        self,
        temperature,
        pressure,
        time_step,
        *,
        mechanism_config=None,
        turbulent_dissipation=0.0,
        fluid_density=1.2,
        settling_density=0.0,
    ):
        """Advance all supplied boxes atomically through a physical interval.

        Args:
            temperature: Scalar or per-parcel temperature (K).
            pressure: Scalar or per-parcel pressure (Pa).
            time_step: Nonnegative physical duration (s).
            mechanism_config: Optional native thermal, settling and shear
                selection.
            turbulent_dissipation: Dissipation (m²/s³), scalar or per parcel.
            fluid_density: Gas density (kg/m³), scalar or per parcel.
            settling_density: Zero for member densities, "mean" for the current
                arithmetic mean of cohort densities, or fixed density (kg/m³).

        Returns:
            This carrier. Its last_events field gives accepted events per box.

        Raises:
            OverflowError: A work, cohort or RNG limit was exceeded.
            ValueError: A rate, forcing field or physical input is invalid.
            FloatingPointError: A physical decrement or time increment
                underflows.
        """
        if (
            not isinstance(time_step, Real)
            or not np.isfinite(time_step)
            or time_step < 0
        ):
            raise ValueError("time_step must be finite and nonnegative")
        if time_step == 0:
            _, resolved = self._resolve_mechanism(mechanism_config)
            if self.sampler == "size_first" and resolved.mask != 1:
                raise ValueError("size_first requires Brownian alone")
            self.last_events = np.zeros(self.n_boxes, dtype=np.int32)
            return self
        elapsed = self._elapsed + float(time_step)
        if (
            elapsed <= self._elapsed
            or not np.isfinite(elapsed)
            or any(
                not np.isfinite(box.clock + elapsed)
                or box.clock + elapsed <= box.clock + self._elapsed
                for box in self._layout.template.boxes
            )
        ):
            raise ValueError("statistical coagulation clock cannot advance")
        staged = self._stage_owner()
        if self.algorithm_mode == "optimized":
            return self._step_optimized(
                staged,
                temperature,
                pressure,
                time_step,
                elapsed,
                mechanism_config,
                turbulent_dissipation,
                fluid_density,
                settling_density,
            )
        context = staged._prepare(
            temperature,
            pressure,
            mechanism_config,
            turbulent_dissipation,
            fluid_density,
            settling_density,
        )
        race, forcing, mask, capture, _, use_optimized = context
        state, counter = (
            self._stage_cohorts(staged._shape),
            wp.clone(self._counter),
        )
        envelope = staged._envelope() if self.sampler == "size_first" else None
        while True:
            if envelope is None:
                self._rates(state, *context)
                kernel = kernels.select_and_collide
                inputs = [
                    state,
                    race,
                    forcing,
                    mask,
                    capture,
                    use_optimized,
                    self._key,
                    counter,
                    time_step,
                    self.max_events,
                ]
            else:
                staged._proposal_rates(state, context, envelope)
                kernel = sized.thin_until_collision
                inputs = [
                    state,
                    race,
                    forcing,
                    envelope,
                    self._key,
                    counter,
                    time_step,
                    self.max_events,
                    self.max_pair_evaluations,
                    capture,
                ]
            wp.launch(kernel, self.n_boxes, inputs=inputs, device=self.device)
            status = race.status.numpy()
            _check_status(status)
            if np.all(status == 1):
                break
        if envelope is not None:
            wp.launch(
                sized.live_extents,
                self.n_boxes,
                inputs=[state, race.extent],
                device=self.device,
            )
            self._live_slots = int(race.extent.numpy().max())
        self._shape = staged._shape
        self.last_events = race.events.numpy()
        self._state, self._counter, self._elapsed = state, counter, elapsed
        return self

    def _step_optimized(  # noqa: C901
        self,
        staged,
        temperature,
        pressure,
        time_step,
        elapsed,
        mechanism_config,
        turbulent_dissipation,
        fluid_density,
        settling_density,
    ):
        """Advance all boxes atomically via transport-reusing tiled kernels."""
        cache = self._get_opt_scratch(staged._shape)
        context = staged._prepare(
            temperature,
            pressure,
            mechanism_config,
            turbulent_dissipation,
            fluid_density,
            settling_density,
            reuse_race=cache["race"],
            reuse_cache=cache,
        )
        race, forcing, mask, capture, density_override, _ = context
        state = cache["staged"]
        counter = cache["staged_counter"]
        self._copy_state_into(state, staged._shape)
        wp.copy(counter, self._counter)
        transport = cache["transport"]
        if self.sampler == "size_first":
            envelope = cache["envelope"]
            envelope.proposals.zero_()
            wp.launch_tiled(
                opt_kernels.size_first_device_loop_tiled,
                dim=[self.n_boxes],
                inputs=[
                    state,
                    self._density,
                    race,
                    forcing,
                    transport,
                    envelope,
                    self._key,
                    counter,
                    float(time_step),
                    self.max_events,
                    self.max_pair_evaluations,
                    self._live_slots,
                    cache["row_recompute"],
                    cache["slice_sums"],
                ],
                block_dim=opt_kernels.BOX_BLOCK_DIM,
                device=self.device,
            )
            from particula.gpu.kernels import _statistical_coagulation_v3 as v3

            wp.launch_tiled(
                v3.collect_step_summary_tiled,
                dim=[self.n_boxes],
                inputs=[state, race, cache["step_summary"]],
                block_dim=v3.BOX_BLOCK_DIM,
                device=self.device,
            )
            summary = cache["step_summary"].numpy()
            _check_status(summary[:, 0])
            self._live_slots = int(summary[:, 2].max())
            events_out = summary[:, 1].copy()
        else:
            row_dim = min(staged._shape[1], self._live_slots)
            staged._rates_optimized(
                state,
                race,
                forcing,
                mask,
                capture,
                density_override,
                cache,
                row_dim,
            )
            mean_settling = (
                mask & SEDIMENTATION_SP2016_MECHANISM_FLAG
            ) != 0 and density_override < 0.0
            is_additive_neutral = (mask & ~0xD) == 0 and mask != 0
            is_charged_only = (
                mask & 0xFF
            ) == CHARGED_HARD_SPHERE_MECHANISM_FLAG
            if (
                self.max_batch_size > 1
                or mask == BROWNIAN_MECHANISM_FLAG
                or is_charged_only
                or is_additive_neutral
            ):
                from particula.gpu.kernels import (
                    _statistical_coagulation_v3 as v3,
                )

                if self.max_batch_size > 1:
                    # Rebuild every row on device after each grouped jump.
                    loop_k = opt_kernels.pipeline_general_races_tiled
                    loop_inputs = [
                        state,
                        self._density,
                        race,
                        forcing,
                        mask,
                        capture,
                        transport,
                        self._key,
                        counter,
                        float(time_step),
                        self.max_events,
                        self.max_pair_evaluations,
                        density_override,
                        cache["col_scratch"],
                        cache["row_recompute"],
                        cache["slice_sums"],
                    ]
                elif mask == BROWNIAN_MECHANISM_FLAG:
                    loop_k = opt_kernels.multi_event_brownian_tiled
                    loop_inputs = [
                        state,
                        self._density,
                        race,
                        forcing,
                        transport,
                        self._key,
                        counter,
                        float(time_step),
                        self.max_events,
                        self.max_pair_evaluations,
                        cache["col_scratch"],
                        cache["row_recompute"],
                        cache["sg_last"],
                        cache["slice_sums"],
                    ]
                elif is_charged_only:
                    loop_k = v3.multi_event_charged_tiled
                    loop_inputs = [
                        state,
                        self._density,
                        race,
                        forcing,
                        mask,
                        transport,
                        self._key,
                        counter,
                        float(time_step),
                        self.max_events,
                        self.max_pair_evaluations,
                        cache["col_scratch"],
                        cache["row_recompute"],
                        cache["sg_last"],
                        cache["slice_sums"],
                    ]
                else:
                    loop_k = v3.multi_event_additive_neutral_tiled
                    loop_inputs = [
                        state,
                        self._density,
                        race,
                        forcing,
                        mask,
                        mean_settling,
                        transport,
                        self._key,
                        counter,
                        float(time_step),
                        self.max_events,
                        self.max_pair_evaluations,
                        cache["col_scratch"],
                        cache["row_recompute"],
                        cache["sg_last"],
                        cache["slice_sums"],
                    ]
                wp.launch_tiled(
                    loop_k,
                    dim=[self.n_boxes],
                    inputs=loop_inputs,
                    block_dim=opt_kernels.BOX_BLOCK_DIM,
                    device=self.device,
                )
                wp.launch_tiled(
                    v3.collect_step_summary_tiled,
                    dim=[self.n_boxes],
                    inputs=[state, race, cache["step_summary"]],
                    block_dim=v3.BOX_BLOCK_DIM,
                    device=self.device,
                )
                summary = cache["step_summary"].numpy()
                _check_status(summary[:, 0])
                self._live_slots = int(summary[:, 2].max())
                events_out = summary[:, 1].copy()
            else:
                batch = 1 if mean_settling else 8
                while True:
                    for _ in range(batch):
                        wp.launch_tiled(
                            opt_kernels.general_select_and_collide_tiled,
                            dim=[self.n_boxes],
                            inputs=[
                                state,
                                self._density,
                                race,
                                forcing,
                                mask,
                                capture,
                                transport,
                                self._key,
                                counter,
                                float(time_step),
                                self.max_events,
                                self.max_pair_evaluations,
                                density_override,
                                cache["col_scratch"],
                                cache["row_recompute"],
                                cache["sg_last"],
                                cache["slice_sums"],
                                cache["event_meta"],
                            ],
                            block_dim=opt_kernels.BOX_BLOCK_DIM,
                            device=self.device,
                        )
                        if mean_settling:
                            staged._rates_optimized(
                                state,
                                race,
                                forcing,
                                mask,
                                capture,
                                density_override,
                                cache,
                                staged._shape[1],
                            )
                        else:
                            wp.launch_tiled(
                                opt_kernels.general_post_update_tiled,
                                dim=[self.n_boxes],
                                inputs=[
                                    state,
                                    race,
                                    forcing,
                                    mask,
                                    capture,
                                    transport,
                                    cache["row_recompute"],
                                    cache["event_meta"],
                                ],
                                block_dim=opt_kernels.BOX_BLOCK_DIM,
                                device=self.device,
                            )
                    status = race.status.numpy()
                    _check_status(status)
                    if np.all(status == 1):
                        break
                from particula.gpu.kernels import (
                    _statistical_coagulation_v3 as v3,
                )

                wp.launch_tiled(
                    v3.collect_step_summary_tiled,
                    dim=[self.n_boxes],
                    inputs=[state, race, cache["step_summary"]],
                    block_dim=v3.BOX_BLOCK_DIM,
                    device=self.device,
                )
                summary = cache["step_summary"].numpy()
                self._live_slots = int(summary[:, 2].max())
                events_out = summary[:, 1].copy()
        # Swap staged state into live carrier; keep cache arrays distinct.
        if self._shape == staged._shape:
            cache["staged"] = self._state
            cache["staged_counter"] = self._counter
        else:
            self._opt_cache = None
        self._shape = staged._shape
        self.last_events = events_out
        self._state, self._counter, self._elapsed = state, counter, elapsed
        return self

    def to_cpu(self):
        """Download the surviving shapes and daughters.

        Returns:
            Independent CPU statistical population with current inventories, box
            clocks and RNG counters.
        """
        arrays = {name: getattr(self._state, name).numpy() for name in _FIELDS}
        counter = self._counter.numpy()
        result = self._layout.template.copy()
        boxes = []
        for box in range(self.n_boxes):
            restored = self._layout.restore_box(
                box,
                arrays["mass"][box],
                arrays["count"][box],
                arrays["charge"][box],
                arrays["origin"][box],
                elapsed=self._elapsed,
            )
            restored.rng[1] = counter[box]
            boxes.append(restored)
        result.boxes = tuple(boxes)
        result.validate_representation()
        return result

    def checkpoint_state(self):
        """Export detached numeric arrays for bit-exact simulation continuation.

        Returns:
            Initial native geometry and current resident ledger, including RNG
            counters, exact cohort order, duration, options and diagnostic
            counts.
        """
        header, arrays = pack(self._layout.template)
        option_values = [
            self.flank_intervals,
            self.max_events,
            self.max_pair_evaluations,
            self.max_workspace_bytes,
        ]
        # Preserve the original option vectors for all unit-event runs.
        if self.max_batch_size > 1:
            option_values.extend(
                [
                    0,
                    int(self.algorithm_mode == "reference"),
                    self.max_batch_size,
                ]
            )
        elif self.algorithm_mode == "reference":
            option_values.extend([1 if self.sampler == "size_first" else 0, 1])
        elif self.sampler == "size_first":
            option_values.append(1)
        state = {
            "initial_header": np.frombuffer(
                json.dumps(header).encode(), np.uint8
            ).copy(),
            "options": np.array(option_values, dtype=np.int64),
            "elapsed": np.array(self._elapsed),
            "last_events": self.last_events.copy(),
            "counter": self._counter.numpy().copy(),
            "stream_keys": self._key.numpy().copy(),
        }
        state.update(
            {
                "initial." + field: value.copy()
                for field, value in arrays.items()
            }
        )
        state.update(
            {
                field: getattr(self._state, field).numpy().copy()
                for field in _FIELDS
            }
        )
        return state

    @classmethod
    def _read_checkpoint(cls, state, max_workspace_bytes):
        """Validate the complete host ledger before device allocation."""
        limit = _positive_integer(
            "max_workspace_bytes", max_workspace_bytes, np.iinfo(np.int64).max
        )
        required = {
            *_FIELDS,
            "initial_header",
            "options",
            "elapsed",
            "last_events",
            "counter",
            "stream_keys",
        }
        if required != {key for key in state if not key.startswith("initial.")}:
            raise ValueError(
                "invalid statistical coagulation checkpoint fields"
            )
        options = state["options"]
        valid_options = options.dtype == np.int64 and (
            options.shape == (4,)
            or (
                options.shape == (7,)
                and options[4] == 0
                and options[5] in (0, 1)
                and 1 < options[6] <= 2**53
            )
            or (options.shape == (5,) and options[4] == 1)
            or (
                options.shape == (6,)
                and options[4] in (0, 1)
                and options[5] == 1
            )
        )
        if not valid_options:
            raise ValueError(
                "invalid statistical coagulation checkpoint options"
            )
        owner = cls.__new__(cls)
        owner.sampler = (
            "size_first"
            if options.shape[0] >= 5 and options[4] == 1
            else "full_pairs"
        )
        owner.algorithm_mode = (
            "reference"
            if len(options) >= 6 and options[5] == 1
            else "optimized"
        )
        owner.max_batch_size = int(options[6]) if len(options) == 7 else 1
        owner._set_options(*options[:4])
        header = state["initial_header"]
        if header.ndim != 1 or header.dtype != np.uint8:
            raise ValueError(
                "invalid statistical coagulation checkpoint header"
            )
        header = json.loads(header.tobytes().decode())
        template = unpack(
            header,
            {
                key[8:]: value
                for key, value in state.items()
                if key.startswith("initial.")
            },
        )
        owner._shape = _dimensions(
            template,
            owner.flank_intervals,
            owner.max_pair_evaluations,
            owner.sampler,
        )
        if owner.sampler == "size_first":
            observed = state["count"].shape
            boxes, minimum, materials = owner._shape
            if (
                len(observed) != 2
                or observed[0] != boxes
                or not minimum <= observed[1] <= _MAX_INT
            ):
                raise ValueError(
                    "invalid size-first checkpoint cohort capacity"
                )
            owner._shape = (boxes, observed[1], materials)
        if owner.workspace_bytes > min(limit, owner.max_workspace_bytes):
            raise MemoryError(
                "statistical coagulation checkpoint exceeds workspace limit"
            )
        _validate_checkpoint_arrays(state, template, owner)
        return template, owner

    @classmethod
    def validate_checkpoint_state(
        cls, state, *, max_workspace_bytes=DEFAULT_MAX_WORKSPACE_BYTES
    ):
        """Validate a host checkpoint without allocating on a Warp device.

        Args:
            state: Flat numeric ledger returned by checkpoint_state.
            max_workspace_bytes: Restore-time upper bound on planned device
                bytes.

        Returns:
            Number of independent physical boxes in the validated checkpoint.
        """
        _, owner = cls._read_checkpoint(state, max_workspace_bytes)
        return owner.n_boxes

    @classmethod
    def from_checkpoint_state(
        cls, state, *, device, max_workspace_bytes=DEFAULT_MAX_WORKSPACE_BYTES
    ):
        """Restore exact cohort positions, charges, RNG and shape provenance.

        Args:
            state: Flat numeric checkpoint returned by checkpoint_state.
            device: Destination Warp execution device.
            max_workspace_bytes: Restore-time limit on planned device bytes.

        Returns:
            Device carrier that resumes at the next unused box-local RNG ticket.
        """
        template, options = cls._read_checkpoint(state, max_workspace_bytes)
        owner = cls(
            template,
            device=device,
            stream_keys=state["stream_keys"],
            sampler=options.sampler,
            max_batch_size=options.max_batch_size,
            algorithm_mode=options.algorithm_mode,
            flank_intervals=options.flank_intervals,
            max_events=options.max_events,
            max_pair_evaluations=options.max_pair_evaluations,
            max_workspace_bytes=min(
                options.max_workspace_bytes, max_workspace_bytes
            ),
        )
        owner._shape = options._shape
        owner._live_slots = int((state["count"] > 0).sum(axis=1).max())
        owner._state = owner._upload(state)
        owner._counter = wp.array(state["counter"], device=owner.device)
        owner.last_events = state["last_events"].copy()
        owner._elapsed = float(state["elapsed"])
        return owner
