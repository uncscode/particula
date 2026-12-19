"""Private opt-in GPU-resident dry Brownian window for the G2 box.

This module provides a separate, opt-in Warp CUDA (``cuda:0``) resident
execution path for the original dry G2 alternating two-material box
(8192 represented members, 10 nm / 20 nm radii, density 1400 kg/m^3,
weights 1/2/4, 32/64 passes, 293 K, 101325 Pa), supporting both single-box
windows and concurrent multi-box batches sharing the same GPU kernels.

The default optimized mode carries the validated final scan of one pass
into the next within a segment and composes 16 parallel swap sequences.
Reference mode rescans every pass and performs serial swaps. Both
modes scan all slots at each segment boundary, including retries. Optimized
segments use two initial launches and nine more per pass. Reference mode
uses eight launches per pass.

Design and scientific boundary:
- Initial box validation, bounded raw PCG64 pool generation, and 1D integer
  volume-index ``s = a + 8*b`` transport lattice construction happen once on
  the host, followed by a single upfront upload to ``cuda:0``.
- Across passes inside a segment (0 -> 20 s or 20 -> 40 s), ordered counts,
  ordered masses, integer monomer tags, lattice indices, active-slot matching,
  16-bin grouped admission (0.25 ceiling), exact NumPy 2.3.4 PCG64
  Fisher-Yates permutation and ``(uint64 >> 11) * 2**-53`` ticket evaluation,
  disjoint tie-split updates, and Neumaier-compensated conservation checks
  stay entirely on device with no per-pass D2H, H2D, allocations, host
  callbacks, or synchronization waits.
- Batched execution processes independent boxes of identical initial weight
  and time step with launch counts independent of the batch size,
  preserving per-ID PCG64 streams, matching order, tags, debits, conservation,
  and fail-closed whole-segment rollback.
- Explicit host transfers occur only at initial upload, compact end-of-segment
  status checks, and explicit snapshots at 20 s and 40 s.
- Named numerical distinction (``G2-resident-lattice-v1``): single-particle
  Fuchs transport properties are looked up by integer volume index
  ``s = a + 8*b`` on a bounded precomputed lattice rather than re-evaluating
  ``_get_brownian_transport`` from accumulated fp64 species masses each pass.
  Out-of-range volume indices or off-lattice mass drift are rejected on device
  with full rollback to the last committed segment state.
- This path carries no inherited G2/G3/G6b qualification.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from particula.dynamics.coagulation.particle_resolved_step import (
    _brownian_window as baseline,
)
from particula.particles.particle_data import ParticleData

_RESIDENT_LAW = (
    "G2-resident-lattice-v1/293K/101325Pa/PCG64/permutation-random/numpy-2.3.4"
)
_DEFAULT_MAX_VOLUME_INDEX = 4096
_MAX_ALLOWED_VOLUME_INDEX = 4096 + 8 * 4096
_ADMISSION_CEILING = 0.25
_MAX_HOST_POOL_BYTES = 512 * 2**20
_MAX_HOST_INPUT_BYTES = 512 * 2**20

AlgorithmMode = Literal["reference", "optimized"]
_ALGORITHM_MODES: tuple[AlgorithmMode, AlgorithmMode] = (
    "reference",
    "optimized",
)
_DEFAULT_ALGORITHM_MODE: AlgorithmMode = "optimized"


def _validate_algorithm_mode(algorithm_mode: Any) -> AlgorithmMode:
    """Validate an explicit resident algorithm mode without GPU allocation."""
    if (
        type(algorithm_mode) is not str
        or algorithm_mode not in _ALGORITHM_MODES
    ):
        raise ValueError("algorithm_mode must be 'reference' or 'optimized'")
    return "optimized" if algorithm_mode == "optimized" else "reference"


def _resident_identity(
    max_volume_index: int,
    algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE,
) -> str:
    """Return a distinct stream and numerical contract identifier."""
    mode = _validate_algorithm_mode(algorithm_mode)
    return (
        f"{_RESIDENT_LAW}/smax-{max_volume_index}/mode-{mode}"
        f"/{sys.implementation.name}-{sys.version.split()[0]}"
        f"/{np.__version__}/{sys.byteorder}/{np.dtype(np.intp).itemsize}"
        "/cuda:0/warp-1.11.1/RTX5060-sm120/fuse_fp=1/fast_math=0"
    )


def default_pool_size(n_slots: int, passes: int) -> int:
    """Return a conservative bounded raw PCG64 uint64 pool size per box."""
    return int(passes) * (2 * int(n_slots) + 256)


def _check_host_pool_budget(batch_size: int, pool_size: int) -> int:
    """Enforce bounded host raw PCG64 pool bytes for the entire batch."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if type(pool_size) is not int or pool_size <= 0:
        raise ValueError("pool_size must be a positive integer")
    total_pool_bytes = batch_size * pool_size * 8
    if total_pool_bytes > _MAX_HOST_POOL_BYTES:
        raise MemoryError(
            f"resident batch host pool ({total_pool_bytes} B) exceeds "
            f"host pool limit ({_MAX_HOST_POOL_BYTES} B)"
        )
    return total_pool_bytes


def _resolve_pool_size(
    *,
    batch_size: int,
    n_slots: int,
    passes: int,
    pool_size: int | None,
) -> int:
    """Resolve and validate per-box and whole-batch host PCG64 pool bounds."""
    cap = default_pool_size(n_slots, passes)
    resolved = cap if pool_size is None else pool_size
    if resolved > cap:
        raise ValueError("pool_size exceeds the bounded window capacity")
    _check_host_pool_budget(batch_size, resolved)
    return resolved


def _check_host_runtime() -> None:
    """Require the exact pinned Python/NumPy runtime before CUDA work."""
    if (
        sys.version_info[:3] != (3, 12, 12)
        or sys.byteorder != "little"
        or np.__version__ != "2.3.4"
        or np.dtype(np.intp).itemsize != 8
    ):
        raise ValueError("unverified Brownian permutation runtime")


def _validate_box_id(box_id: Any) -> int:
    """Validate one unsigned 32-bit integer box ID."""
    if type(box_id) is not int or not 0 <= box_id < 2**32:
        raise ValueError("invalid box ID")
    return box_id


def _validate_scalar_controls(
    *,
    time_step: float,
    temperature: float,
    pressure: float,
    max_volume_index: int,
    pool_size: int | None,
    ceiling: float,
    algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE,
) -> int:
    """Validate shared scalar controls without allocating GPU resources."""
    _validate_algorithm_mode(algorithm_mode)
    for value in (time_step, temperature, pressure, ceiling):
        if type(value) not in (float, int, np.float64):
            raise TypeError("expected real scalar window controls")
    if (
        time_step not in (1.25, 0.625)
        or temperature != 293
        or pressure != 101325
    ):
        raise ValueError("unsupported Brownian schedule or forcing")
    if (
        type(max_volume_index) is not int
        or not 8 <= max_volume_index <= _MAX_ALLOWED_VOLUME_INDEX
    ):
        raise ValueError("unsupported max_volume_index for G2 lattice")
    if pool_size is not None and (type(pool_size) is not int or pool_size <= 0):
        raise ValueError("pool_size must be a positive integer")
    if not (0.0 < float(ceiling) <= _ADMISSION_CEILING):
        raise ValueError("admission ceiling must lie in (0, 0.25]")
    return int(40 / time_step)


def _validate_controls(
    *,
    box_id: int,
    time_step: float,
    temperature: float,
    pressure: float,
    max_volume_index: int,
    pool_size: int | None,
    ceiling: float,
    algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE,
) -> int:
    """Validate scalar controls strictly without allocating GPU resources."""
    _validate_box_id(box_id)
    return _validate_scalar_controls(
        time_step=time_step,
        temperature=temperature,
        pressure=pressure,
        max_volume_index=max_volume_index,
        pool_size=pool_size,
        ceiling=ceiling,
        algorithm_mode=algorithm_mode,
    )


def _validate_batch_inputs(
    particles: Any,
    box_ids: Any,
) -> tuple[tuple[ParticleData, ...], tuple[int, ...]]:
    """Validate batch sequence containers and unique uint32 box IDs."""
    if not isinstance(particles, Sequence) or isinstance(
        particles, (str, bytes, bytearray)
    ):
        raise TypeError("expected a sequence of ParticleData boxes")
    if not isinstance(box_ids, Sequence) or isinstance(
        box_ids, (str, bytes, bytearray)
    ):
        raise TypeError("expected a sequence of uint32 box IDs")
    size = len(particles)
    if size != len(box_ids):
        raise ValueError("particles and box_ids must have equal length")
    # Even the smallest box has 2048 slots with four float64 values each.
    if size * 2048 * 4 * 8 > _MAX_HOST_INPUT_BYTES:
        raise MemoryError("resident batch exceeds detached input limit")
    boxes = tuple(particles)
    validated_ids = tuple(_validate_box_id(bid) for bid in box_ids)
    if not boxes:
        raise ValueError("expected a nonempty batch of boxes")
    if len(boxes) != size or len(validated_ids) != size:
        raise ValueError("particles and box_ids must have equal length")
    if len(set(validated_ids)) != len(validated_ids):
        raise ValueError("duplicate box ID")
    return boxes, validated_ids


def _matches_initial_box(box: ParticleData, reference: ParticleData) -> bool:
    """Recognize exact copies of a validated, detached dry box.

    Compare raw bits to distinguish signed zeros. Only plain owned arrays
    qualify. Any other layout or representation takes the full validator.
    The upload reads only the detached reference, never the caller's arrays.
    """
    if (
        type(box) is not ParticleData
        or vars(box).keys() != vars(reference).keys()
        or type(box.distribution_type) is not str
        or box.distribution_type != "particle_resolved"
        or box.radius_grid is not None
    ):
        return False
    for name in ("population", "masses", "charge", "density", "volume"):
        value = getattr(box, name)
        expected = getattr(reference, name)
        if (
            type(value) is not np.ndarray
            or value.dtype != np.float64
            or value.shape != expected.shape
            or value.strides != expected.strides
            or not value.flags.owndata
            or not value.flags.c_contiguous
            or (
                name in ("population", "masses", "charge")
                and not value.flags.writeable
            )
            or not np.array_equal(
                value.view(np.uint64), expected.view(np.uint64)
            )
        ):
            return False
    return True


def _device_error(
    status: int,
    failed_pass: int,
    *,
    box_id: int | None = None,
    batch_index: int | None = None,
) -> Exception:
    """Build an exception for one device status, preserving its context."""
    from particula.gpu.kernels import _super_droplet_resident as res

    detail = res.ERROR_MESSAGES.get(status, f"unknown device error ({status})")
    if box_id is not None and batch_index is not None:
        message = (
            f"{detail} (box_id={box_id}, index={batch_index}, "
            f"code={status}, pass={failed_pass})"
        )
    else:
        message = f"{detail} (code={status}, pass={failed_pass})"
    if status in (res.ERR_RNG_POOL_EXHAUSTED, res.ERR_MISSING_STAGE):
        return RuntimeError(message)
    if status in (
        res.ERR_CONSERVATION_COUNT,
        res.ERR_CONSERVATION_PASS,
        res.ERR_CONSERVATION_DRIFT,
    ):
        return ArithmeticError(message)
    return ValueError(message)


def _reconstruct_pcg64_state(
    seed: list[int],
    words_consumed: int,
    has_u32: int,
    u32_cache: int,
) -> dict[str, Any]:
    """Reconstruct exact committed NumPy PCG64 bit-generator state."""
    bg = np.random.PCG64(seed)
    if words_consumed:
        bg.advance(words_consumed)
    state = dict(bg.state)
    state["has_uint32"] = has_u32
    state["uinteger"] = u32_cache
    return state


def _make_inspection(
    counts: NDArray[np.float64],
    masses: NDArray[np.float64],
) -> baseline._Inspection:
    """Wrap detached single-box counts and masses as an inspection carrier."""
    return baseline._Inspection(
        population=counts,
        masses=masses,
        charge=np.zeros_like(counts),
        volume=np.array([baseline._VOLUME], dtype=np.float64),
        density=np.full(2, baseline._DENSITY, dtype=np.float64),
        distribution_type="particle_resolved",
    )


@dataclass(frozen=True, slots=True)
class ResidentStatus:
    """Compact host-side status summary for a committed resident state."""

    box_id: int
    weight: int
    passes: int
    completed: int
    time: float
    members: int
    species: tuple[float, float]
    volume: float
    total_events: int
    total_loss: int
    rng_words_consumed: int
    rng_pool_size: int
    allocated_bytes: int
    max_volume_index: int
    identity: str
    algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE


@dataclass(frozen=True, slots=True)
class ResidentWindowRun:
    """Snapshots and committed statuses from a full 40 s resident run."""

    snapshot_20s: ParticleData
    snapshot_40s: ParticleData
    status_20s: ResidentStatus
    status_40s: ResidentStatus
    pcg64_state_40s: dict[str, Any]
    identity: str
    algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE


class ResidentBrownianWindow:
    """GPU-resident dry G2 Brownian window on Warp ``cuda:0``.

    Use :func:`open_resident_window` or :func:`run_resident_window` rather than
    instantiating this class directly. A window has one owner. Serialize
    all calls, including observation and close, on the same CUDA stream.
    """

    def __init__(
        self,
        *,
        box_id: int,
        weight: int,
        passes: int,
        max_volume_index: int,
        pool_size: int,
        identity: str,
        seed: list[int],
        device_state: Any,
        initial_totals: baseline._Totals,
        algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE,
    ) -> None:
        """Bind host shadow metadata to an initialized device state."""
        mode = _validate_algorithm_mode(algorithm_mode)
        self._passes = passes
        self._seed = list(seed)
        self._device_state = device_state
        self._closed = False
        self._faulted = False

        # Publish the status and residual PCG64 half-word as one unit.
        self._committed = (
            ResidentStatus(
                box_id=box_id,
                weight=weight,
                passes=passes,
                completed=0,
                time=0.0,
                members=int(initial_totals.members),
                species=initial_totals.species,
                volume=float(initial_totals.volume),
                total_events=0,
                total_loss=0,
                rng_words_consumed=0,
                rng_pool_size=pool_size,
                allocated_bytes=int(device_state.allocated_bytes),
                max_volume_index=max_volume_index,
                identity=identity,
                algorithm_mode=mode,
            ),
            0,
            0,
        )

    def __copy__(self):
        """A second host clock cannot own the same mutable device arrays."""
        raise TypeError("cannot copy a resident Brownian window")

    def __reduce_ex__(self, protocol):
        """Device handles are neither restart data nor copyable state."""
        raise TypeError("cannot serialize a resident Brownian window")

    def __enter__(self) -> ResidentBrownianWindow:
        """Return this open resident window."""
        self._require_live()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the window when leaving a context block."""
        self.close()

    def _require_live(self) -> None:
        """Reject operations on closed or faulted resident windows."""
        if self._closed:
            raise RuntimeError("resident Brownian window is closed")
        if self._faulted:
            raise RuntimeError(
                "resident Brownian window is faulted after an unrecoverable "
                "device error"
            )

    @property
    def identity(self) -> str:
        """Return the distinct contract identifier for this resident path."""
        return self.status().identity

    @property
    def algorithm_mode(self) -> AlgorithmMode:
        """Return the explicit algorithm mode for this resident window."""
        return self.status().algorithm_mode

    @property
    def completed(self) -> int:
        """Return the number of committed passes."""
        return self.status().completed

    @property
    def time(self) -> float:
        """Return committed simulated time in seconds."""
        return self.status().time

    @property
    def allocated_bytes(self) -> int:
        """Return requested array bytes, excluding runtime overhead."""
        return self.status().allocated_bytes

    def status(self) -> ResidentStatus:
        """Return the last committed status without synchronizing the device."""
        return self._committed[0]

    def pcg64_state(self) -> dict[str, Any]:
        """Reconstruct the exact committed NumPy PCG64 bit-generator state."""
        status, has_u32, u32_cache = self._committed
        return _reconstruct_pcg64_state(
            self._seed, status.rng_words_consumed, has_u32, u32_cache
        )

    def advance_passes(self, n_passes: int) -> ResidentStatus:
        """Execute ``n_passes`` continuously on device with rollback on error.

        No D2H, H2D, device allocation, host callback, or wait occurs between
        passes. One compact status readback occurs after the final queued pass.
        """
        self._require_live()
        if type(n_passes) is not int or n_passes <= 0:
            raise ValueError("n_passes must be a positive integer")
        if self.completed + n_passes > self._passes:
            raise ValueError("Brownian window ends at 40 s")

        from particula.gpu.kernels import _super_droplet_resident as res

        dev = self._device_state
        # Re-verify pinned host runtime and Warp fp64/device options.
        _check_host_runtime()
        res._device()
        # Until restore or commit completes, interrupted state is unusable.
        self._faulted = True
        try:
            dev.reset_segment_preflight()
            for _ in range(n_passes):
                dev.enqueue_pass()
            code, failed_pass, t_i64, t_f64, r_i64 = dev.sync_and_read_status()
            if code:
                raise _device_error(code, failed_pass)
            expected_completed = self.completed + n_passes
            actual_completed = int(t_i64[0])
            if actual_completed != expected_completed:
                raise ArithmeticError(
                    f"pass count mismatch: expected {expected_completed}, "
                    f"got {actual_completed}"
                )
            status = replace(
                self.status(),
                completed=actual_completed,
                time=actual_completed * (40.0 / self._passes),
                members=int(t_i64[1]),
                total_events=int(t_i64[2]),
                total_loss=int(t_i64[3]),
                species=(float(t_f64[0]), float(t_f64[1])),
                volume=float(t_f64[2]),
                rng_words_consumed=int(r_i64[0]),
            )
            committed = (status, int(r_i64[1]), int(r_i64[2]))
        except BaseException:
            # A host exception can arrive after only some kernels were queued.
            # Restore on the same stream before observation or retry.
            dev.restore_backup()
            self._faulted = False
            raise

        # Only verified states can replace the rollback copy. A partial
        # backup cannot be used for recovery, so leave the owner faulted
        # if any of these copies fails.
        dev.save_backup()
        self._committed = committed
        self._faulted = False
        return status

    def advance_to_midpoint(self) -> ResidentStatus:
        """Advance continuously from 0 s to the 20 s midpoint."""
        self._require_live()
        midpoint = self._passes // 2
        if self.completed != 0:
            raise ValueError("midpoint advance requires time 0 s")
        return self.advance_passes(midpoint)

    def advance_to_end(self) -> ResidentStatus:
        """Advance continuously from the current committed time to 40 s."""
        self._require_live()
        remaining = self._passes - self.completed
        if remaining <= 0:
            raise ValueError("Brownian window ends at 40 s")
        return self.advance_passes(remaining)

    def snapshot(self) -> ParticleData:
        """Read back ordered counts and masses as detached SI ParticleData."""
        self._require_live()
        counts, masses = self._device_state.read_snapshot_arrays()
        return _make_inspection(counts.copy(), masses.copy())

    def close(self) -> None:
        """Drop the owner's device reference and prevent further advances.

        Other references, including retained tracebacks, may extend buffer
        lifetimes beyond this call.
        """
        if not self._closed:
            self._device_state = None
            self._closed = True


class ResidentBrownianBatch:
    """GPU-resident owner for a concurrent batch of dry G2 Brownian boxes.

    Use :func:`open_resident_batch` or :func:`run_resident_batch` rather than
    instantiating this class directly. All boxes share one initial weight,
    step schedule, and read-only transport lattice while retaining distinct
    uint32 box IDs, independent PCG64 streams, and isolated state rows. Any
    box or host error during a segment rolls back the entire batch with no
    partial publication. A failed restore or backup faults the owner.

    A device rejection lists all failed IDs in input order. The first error
    determines the exception type. For a deterministic rejection, start a
    new batch with the original inputs and IDs of the unaffected boxes.
    Retrying the unchanged batch will repeat a deterministic rejection.
    If a launch was missed, retry the entire batch after successful
    rollback and correction of the launch failure.
    """

    def __init__(
        self,
        *,
        box_ids: tuple[int, ...],
        weight: int,
        passes: int,
        max_volume_index: int,
        pool_size: int,
        identity: str,
        seeds: tuple[list[int], ...],
        device_state: Any,
        initial_totals: tuple[baseline._Totals, ...],
        algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE,
    ) -> None:
        """Bind host shadow metadata to an initialized batched device state."""
        mode = _validate_algorithm_mode(algorithm_mode)
        self._box_ids = tuple(box_ids)
        self._batch_size = len(self._box_ids)
        self._passes = passes
        self._seeds = tuple(list(seed) for seed in seeds)
        self._device_state = device_state
        self._closed = False
        self._faulted = False

        allocated = int(device_state.allocated_bytes)
        init_statuses = tuple(
            ResidentStatus(
                box_id=self._box_ids[idx],
                weight=weight,
                passes=passes,
                completed=0,
                time=0.0,
                members=int(initial_totals[idx].members),
                species=initial_totals[idx].species,
                volume=float(initial_totals[idx].volume),
                total_events=0,
                total_loss=0,
                rng_words_consumed=0,
                rng_pool_size=pool_size,
                allocated_bytes=allocated,
                max_volume_index=max_volume_index,
                identity=identity,
                algorithm_mode=mode,
            )
            for idx in range(self._batch_size)
        )
        init_half_words = tuple((0, 0) for _ in range(self._batch_size))
        # Publish all per-box statuses and residual PCG64 half-words together.
        self._committed = (init_statuses, init_half_words)

    def __copy__(self):
        """A second host clock cannot own the same mutable device arrays."""
        raise TypeError("cannot copy a resident Brownian batch")

    def __reduce_ex__(self, protocol):
        """Device handles are neither restart data nor copyable state."""
        raise TypeError("cannot serialize a resident Brownian batch")

    def __enter__(self) -> ResidentBrownianBatch:
        """Return this open resident batch."""
        self._require_live()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the batch when leaving a context block."""
        self.close()

    def _require_live(self) -> None:
        """Reject operations on closed or faulted resident batches."""
        if self._closed:
            raise RuntimeError("resident Brownian batch is closed")
        if self._faulted:
            raise RuntimeError(
                "resident Brownian batch is faulted after an unrecoverable "
                "device error"
            )

    @property
    def batch_size(self) -> int:
        """Return the number of independent boxes in this batch."""
        return self._batch_size

    @property
    def box_ids(self) -> tuple[int, ...]:
        """Return the ordered distinct uint32 box IDs in this batch."""
        return self._box_ids

    @property
    def identity(self) -> str:
        """Return the distinct contract identifier for this resident path."""
        return self._committed[0][0].identity

    @property
    def algorithm_mode(self) -> AlgorithmMode:
        """Return the explicit algorithm mode for this resident batch."""
        return self._committed[0][0].algorithm_mode

    @property
    def completed(self) -> int:
        """Return the number of committed passes across the batch."""
        return self._committed[0][0].completed

    @property
    def time(self) -> float:
        """Return committed simulated time in seconds across the batch."""
        return self._committed[0][0].time

    @property
    def allocated_bytes(self) -> int:
        """Return requested batch device array bytes, excluding overhead."""
        return self._committed[0][0].allocated_bytes

    def statuses(self) -> tuple[ResidentStatus, ...]:
        """Return the last committed per-box statuses in input order."""
        return self._committed[0]

    def pcg64_states(self) -> tuple[dict[str, Any], ...]:
        """Reconstruct committed NumPy PCG64 states for all boxes in order."""
        statuses, half_words = self._committed
        return tuple(
            _reconstruct_pcg64_state(
                self._seeds[idx],
                statuses[idx].rng_words_consumed,
                half_words[idx][0],
                half_words[idx][1],
            )
            for idx in range(self._batch_size)
        )

    def advance_passes(self, n_passes: int) -> tuple[ResidentStatus, ...]:
        """Execute ``n_passes`` concurrently across all boxes with rollback.

        No D2H, H2D, device allocation, host callback, or wait occurs between
        passes. One compact batched status readback occurs after the final
        queued pass. Any error in any box restores the entire batch backup and
        publishes nothing.
        """
        self._require_live()
        if type(n_passes) is not int or n_passes <= 0:
            raise ValueError("n_passes must be a positive integer")
        if self.completed + n_passes > self._passes:
            raise ValueError("Brownian window ends at 40 s")

        from particula.gpu.kernels import _super_droplet_resident as res

        dev = self._device_state
        # Re-verify pinned host runtime and Warp fp64/device options.
        _check_host_runtime()
        res._device()
        # Until restore or commit completes, interrupted state is unusable.
        self._faulted = True
        try:
            dev.reset_segment_preflight()
            for _ in range(n_passes):
                dev.enqueue_pass()
            codes, failed_passes, t_i64, t_f64, r_i64 = (
                dev.sync_and_read_batch_status()
            )
            errors = [
                _device_error(
                    int(code),
                    int(failed_passes[idx]),
                    box_id=self._box_ids[idx],
                    batch_index=idx,
                )
                for idx, code in enumerate(codes)
                if code
            ]
            if errors:
                raise type(errors[0])("\n".join(map(str, errors)))
            expected_completed = self.completed + n_passes
            prev_statuses = self._committed[0]
            next_statuses: list[ResidentStatus] = []
            next_half_words: list[tuple[int, int]] = []
            for idx in range(self._batch_size):
                actual_completed = int(t_i64[idx, 0])
                if actual_completed != expected_completed:
                    raise ArithmeticError(
                        f"pass count mismatch for box_id={self._box_ids[idx]} "
                        f"(index={idx}): expected {expected_completed}, "
                        f"got {actual_completed}"
                    )
                next_statuses.append(
                    replace(
                        prev_statuses[idx],
                        completed=actual_completed,
                        time=actual_completed * (40.0 / self._passes),
                        members=int(t_i64[idx, 1]),
                        total_events=int(t_i64[idx, 2]),
                        total_loss=int(t_i64[idx, 3]),
                        species=(float(t_f64[idx, 0]), float(t_f64[idx, 1])),
                        volume=float(t_f64[idx, 2]),
                        rng_words_consumed=int(r_i64[idx, 0]),
                    )
                )
                next_half_words.append((int(r_i64[idx, 1]), int(r_i64[idx, 2])))
            committed = (tuple(next_statuses), tuple(next_half_words))
        except BaseException:
            # Restore the entire batch on the same stream before observation
            # or retry. If restore fails, leave the owner faulted.
            dev.restore_backup()
            self._faulted = False
            raise

        # Only fully verified whole-batch states can replace the rollback copy.
        # If any backup copy fails, leave the owner faulted without publishing.
        dev.save_backup()
        self._committed = committed
        self._faulted = False
        return committed[0]

    def advance_to_midpoint(self) -> tuple[ResidentStatus, ...]:
        """Advance all boxes continuously from 0 s to the 20 s midpoint."""
        self._require_live()
        midpoint = self._passes // 2
        if self.completed != 0:
            raise ValueError("midpoint advance requires time 0 s")
        return self.advance_passes(midpoint)

    def advance_to_end(self) -> tuple[ResidentStatus, ...]:
        """Advance all boxes continuously from committed time to 40 s."""
        self._require_live()
        remaining = self._passes - self.completed
        if remaining <= 0:
            raise ValueError("Brownian window ends at 40 s")
        return self.advance_passes(remaining)

    def snapshots(self) -> tuple[ParticleData, ...]:
        """Download ordered counts and masses as detached SI ParticleData."""
        self._require_live()
        counts, masses = self._device_state.read_snapshot_arrays()
        return tuple(
            _make_inspection(
                counts[idx : idx + 1].copy(),
                masses[idx : idx + 1].copy(),
            )
            for idx in range(self._batch_size)
        )

    def close(self) -> None:
        """Drop the owner's device reference and prevent further advances.

        Other references, including retained tracebacks, may extend buffer
        lifetimes beyond this call.
        """
        if not self._closed:
            self._device_state = None
            self._closed = True


def open_resident_window(
    particle: ParticleData,
    *,
    box_id: int,
    time_step: float,
    temperature: float = 293.0,
    pressure: float = 101325.0,
    max_volume_index: int = _DEFAULT_MAX_VOLUME_INDEX,
    pool_size: int | None = None,
    algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE,
    _ceiling: float = _ADMISSION_CEILING,
) -> ResidentBrownianWindow:
    """Validate a dry G2 box and upload it once to ``cuda:0``.

    Args:
        particle: One native resolved G2 box of alternating 10 nm and 20 nm
            monomers with density 1400 kg/m^3, 8192 represented members, and
            weight 1, 2, or 4. Input arrays are never mutated.
        box_id: Stable unsigned 32-bit PCG64 stream index.
        time_step: Fixed pass duration in seconds, 1.25 (32 passes) or
            0.625 (64 passes).
        temperature: Air temperature in K (must be 293.0).
        pressure: Air pressure in Pa (must be 101325.0).
        max_volume_index: Inclusive upper bound for the precomputed integer
            volume-index lattice ``s = a + 8*b`` (8..36864, default 4096).
        pool_size: Optional reduced size of the upfront raw PCG64 uint64 pool.
            Defaults to ``passes * (2 * n_slots + 256)``.
        algorithm_mode: Use ``"optimized"`` (default) to reuse validated
            scans within each segment, or ``"reference"`` to rescan
            every pass with the original shuffle.
        _ceiling: Internal admission ceiling in ``(0, 0.25]`` for testing
            stricter admission rejection; cannot weaken 0.25.

    Returns:
        Open :class:`ResidentBrownianWindow` holding preallocated ``cuda:0``
        buffers ready for continuous multi-pass execution.
    """
    passes = _validate_controls(
        box_id=box_id,
        time_step=time_step,
        temperature=temperature,
        pressure=pressure,
        max_volume_index=max_volume_index,
        pool_size=pool_size,
        ceiling=_ceiling,
        algorithm_mode=algorithm_mode,
    )
    detached, weight, totals = baseline._initial_box(particle)
    n_slots = 8192 // weight
    resolved_pool_size = _resolve_pool_size(
        batch_size=1,
        n_slots=n_slots,
        passes=passes,
        pool_size=pool_size,
    )
    _check_host_runtime()

    from particula.gpu.kernels import _super_droplet_resident as res

    device = res._device()
    res._check_vram_budget(
        device,
        res._estimate_device_bytes(
            n_slots, max_volume_index, resolved_pool_size
        ),
    )

    seed = [0x47324201, 2, weight, passes, box_id]
    bg = np.random.PCG64(seed)
    raw_pool = np.asarray(bg.random_raw(resolved_pool_size), dtype=np.uint64)

    tag_a = np.zeros(n_slots, dtype=np.int32)
    tag_b = np.zeros(n_slots, dtype=np.int32)
    vol_idx = np.zeros(n_slots, dtype=np.int32)
    tag_a[::2] = 1
    tag_b[1::2] = 1
    vol_idx[::2] = 1
    vol_idx[1::2] = 8

    device_state = res._ResidentDeviceState(
        counts=detached.population[0],
        masses=detached.masses[0],
        vol_idx=vol_idx,
        tag_a=tag_a,
        tag_b=tag_b,
        raw_pool=raw_pool,
        weight=weight,
        h=40.0 / passes,
        max_volume_index=max_volume_index,
        ceiling=float(_ceiling),
        optimized=algorithm_mode == "optimized",
    )
    return ResidentBrownianWindow(
        box_id=box_id,
        weight=weight,
        passes=passes,
        max_volume_index=max_volume_index,
        pool_size=resolved_pool_size,
        identity=_resident_identity(max_volume_index, algorithm_mode),
        seed=seed,
        device_state=device_state,
        initial_totals=totals,
        algorithm_mode=algorithm_mode,
    )


def run_resident_window(
    particle: ParticleData,
    *,
    box_id: int,
    time_step: float,
    temperature: float = 293.0,
    pressure: float = 101325.0,
    max_volume_index: int = _DEFAULT_MAX_VOLUME_INDEX,
    pool_size: int | None = None,
    algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE,
) -> ResidentWindowRun:
    """Run a full 40 s resident dry G2 window with 20 s and 40 s snapshots.

    Performs one upfront upload, continuous on-device execution from 0 to 20 s,
    one explicit status check and snapshot at 20 s, continuous on-device
    execution from 20 to 40 s, one explicit status check and snapshot at 40 s,
    and closure of the window.
    """
    with open_resident_window(
        particle,
        box_id=box_id,
        time_step=time_step,
        temperature=temperature,
        pressure=pressure,
        max_volume_index=max_volume_index,
        pool_size=pool_size,
        algorithm_mode=algorithm_mode,
    ) as window:
        status_20s = window.advance_to_midpoint()
        snapshot_20s = window.snapshot()
        status_40s = window.advance_to_end()
        snapshot_40s = window.snapshot()
        return ResidentWindowRun(
            snapshot_20s=snapshot_20s,
            snapshot_40s=snapshot_40s,
            status_20s=status_20s,
            status_40s=status_40s,
            pcg64_state_40s=window.pcg64_state(),
            identity=window.identity,
            algorithm_mode=window.algorithm_mode,
        )


def open_resident_batch(
    particles: Sequence[ParticleData],
    *,
    box_ids: Sequence[int],
    time_step: float,
    temperature: float = 293.0,
    pressure: float = 101325.0,
    max_volume_index: int = _DEFAULT_MAX_VOLUME_INDEX,
    pool_size: int | None = None,
    algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE,
    _ceiling: float = _ADMISSION_CEILING,
) -> ResidentBrownianBatch:
    """Validate a batch of dry G2 boxes and upload them once to ``cuda:0``.

    All inputs, IDs, weights, host pool bounds, pinned runtime/device guards,
    and whole-batch VRAM budgets are validated before any PCG64 draw or device
    allocation occurs. The detached input arrays and raw random pool each
    have a 512 MiB limit. These limits exclude temporary array storage.

    Args:
        particles: Nonempty sequence of native resolved dry G2 boxes of
            identical initial weight (1, 2, or 4). Input arrays are never
            mutated.
        box_ids: Sequence of distinct unsigned 32-bit PCG64 stream indices
            aligned with ``particles``.
        time_step: Fixed pass duration in seconds, 1.25 (32 passes) or
            0.625 (64 passes).
        temperature: Air temperature in K (must be 293.0).
        pressure: Air pressure in Pa (must be 101325.0).
        max_volume_index: Inclusive upper bound for the precomputed integer
            volume-index lattice ``s = a + 8*b`` (8..36864, default 4096).
        pool_size: Optional reduced per-box size of the upfront raw PCG64
            uint64 pool. Defaults to ``passes * (2 * n_slots + 256)``.
        algorithm_mode: Use ``"optimized"`` (default) to reuse validated
            scans within each segment, or ``"reference"`` to rescan
            every pass with the original shuffle.
        _ceiling: Internal admission ceiling in ``(0, 0.25]`` for testing
            stricter admission rejection; cannot weaken 0.25.

    Returns:
        Open :class:`ResidentBrownianBatch` holding preallocated ``cuda:0``
        buffers ready for concurrent multi-pass execution.
    """
    particle_seq, validated_ids = _validate_batch_inputs(particles, box_ids)
    passes = _validate_scalar_controls(
        time_step=time_step,
        temperature=temperature,
        pressure=pressure,
        max_volume_index=max_volume_index,
        pool_size=pool_size,
        ceiling=_ceiling,
        algorithm_mode=algorithm_mode,
    )
    batch_size = len(validated_ids)

    first_detached, weight, first_totals = baseline._initial_box(
        particle_seq[0]
    )
    # Reject oversized batches before retaining a copy of every box. A
    # reduced test pool must not bypass the separate input storage budget.
    n_slots = 8192 // weight
    resolved_pool_size = _resolve_pool_size(
        batch_size=batch_size,
        n_slots=n_slots,
        passes=passes,
        pool_size=pool_size,
    )
    input_bytes = sum(
        array.nbytes
        for array in (
            first_detached.population,
            first_detached.masses,
            first_detached.charge,
            first_detached.density,
            first_detached.volume,
        )
    )
    if batch_size * input_bytes > _MAX_HOST_INPUT_BYTES:
        raise MemoryError("resident batch exceeds detached input limit")
    # Every valid input of the same weight has identical initial fields.
    for box in particle_seq[1:]:
        if algorithm_mode == "optimized" and _matches_initial_box(
            box, first_detached
        ):
            continue
        _, box_weight, _ = baseline._initial_box(box)
        if box_weight != weight:
            raise ValueError("mixed initial weights in resident batch")

    _check_host_runtime()

    from particula.gpu.kernels import _super_droplet_resident as res

    device = res._device()
    res._check_vram_budget(
        device,
        res._estimate_device_bytes(
            n_slots,
            max_volume_index,
            resolved_pool_size,
            batch_size=batch_size,
        ),
    )

    # All validation and memory checks passed; draw per-ID PCG64 pools once.
    seeds = tuple([0x47324201, 2, weight, passes, bid] for bid in validated_ids)
    raw_pool = np.empty((batch_size, resolved_pool_size), dtype=np.uint64)
    for idx, seed in enumerate(seeds):
        bg = np.random.PCG64(seed)
        raw_pool[idx] = bg.random_raw(resolved_pool_size)

    counts = np.empty((batch_size, n_slots), dtype=np.float64)
    counts[:] = first_detached.population[0]
    masses = np.empty((batch_size, n_slots, 2), dtype=np.float64)
    masses[:] = first_detached.masses[0]

    tag_a = np.zeros((batch_size, n_slots), dtype=np.int32)
    tag_b = np.zeros((batch_size, n_slots), dtype=np.int32)
    vol_idx = np.zeros((batch_size, n_slots), dtype=np.int32)
    tag_a[:, ::2] = 1
    tag_b[:, 1::2] = 1
    vol_idx[:, ::2] = 1
    vol_idx[:, 1::2] = 8

    device_state = res._ResidentBatchDeviceState(
        counts=counts,
        masses=masses,
        vol_idx=vol_idx,
        tag_a=tag_a,
        tag_b=tag_b,
        raw_pool=raw_pool,
        weight=weight,
        h=40.0 / passes,
        max_volume_index=max_volume_index,
        ceiling=float(_ceiling),
        optimized=algorithm_mode == "optimized",
    )
    return ResidentBrownianBatch(
        box_ids=validated_ids,
        weight=weight,
        passes=passes,
        max_volume_index=max_volume_index,
        pool_size=resolved_pool_size,
        identity=_resident_identity(max_volume_index, algorithm_mode),
        seeds=seeds,
        device_state=device_state,
        initial_totals=(first_totals,) * batch_size,
        algorithm_mode=algorithm_mode,
    )


def run_resident_batch(
    particles: Sequence[ParticleData],
    *,
    box_ids: Sequence[int],
    time_step: float,
    temperature: float = 293.0,
    pressure: float = 101325.0,
    max_volume_index: int = _DEFAULT_MAX_VOLUME_INDEX,
    pool_size: int | None = None,
    algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE,
) -> tuple[ResidentWindowRun, ...]:
    """Run a full 40 s resident batch with 20 s and 40 s snapshots per box.

    Performs one upfront upload for the whole batch, continuous concurrent
    on-device execution from 0 to 20 s, one explicit synchronized status check
    and detached snapshot download at 20 s, continuous concurrent on-device
    execution from 20 to 40 s, one explicit synchronized status check and
    detached snapshot download at 40 s, and closure of the batch.

    Note:
        Each returned :class:`ResidentStatus` records the owning batch's total
        requested device array bytes in ``allocated_bytes``; all physical,
        conservation, and PCG64 stream fields are per-box.

    Args:
        particles: Nonempty sequence of native resolved dry G2 boxes of
            identical initial weight (1, 2, or 4). Input arrays are never
            mutated.
        box_ids: Sequence of distinct unsigned 32-bit PCG64 stream indices
            aligned with ``particles``.
        time_step: Fixed pass duration in seconds, 1.25 (32 passes) or
            0.625 (64 passes).
        temperature: Air temperature in K (must be 293.0).
        pressure: Air pressure in Pa (must be 101325.0).
        max_volume_index: Inclusive upper bound for the precomputed integer
            volume-index lattice ``s = a + 8*b`` (8..36864, default 4096).
        pool_size: Optional reduced per-box size of the upfront raw PCG64
            uint64 pool. Defaults to ``passes * (2 * n_slots + 256)``.
        algorithm_mode: Use ``"optimized"`` (default) to reuse validated
            scans within each segment, or ``"reference"`` to rescan
            every pass with the original shuffle.

    Returns:
        Tuple of :class:`ResidentWindowRun` objects in the same order as
        ``particles`` and ``box_ids``.
    """
    with open_resident_batch(
        particles,
        box_ids=box_ids,
        time_step=time_step,
        temperature=temperature,
        pressure=pressure,
        max_volume_index=max_volume_index,
        pool_size=pool_size,
        algorithm_mode=algorithm_mode,
    ) as batch:
        statuses_20s = batch.advance_to_midpoint()
        snapshots_20s = batch.snapshots()
        statuses_40s = batch.advance_to_end()
        snapshots_40s = batch.snapshots()
        pcg64_states_40s = batch.pcg64_states()
        identity = batch.identity
        mode = batch.algorithm_mode
        return tuple(
            ResidentWindowRun(
                snapshot_20s=snapshots_20s[idx],
                snapshot_40s=snapshots_40s[idx],
                status_20s=statuses_20s[idx],
                status_40s=statuses_40s[idx],
                pcg64_state_40s=pcg64_states_40s[idx],
                identity=identity,
                algorithm_mode=mode,
            )
            for idx in range(batch.batch_size)
        )
