"""Advance warm droplets in a prescribed fixed-density air history.

Use this concrete module when the carrier owns expansion and transport.
Particula integrates water growth and latent feedback, returning a trial
that the caller can discard. See dynamics.parcel for the κ-Köhler law.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, overload

import numpy as np
from numpy.typing import NDArray

from particula.aerosol import Aerosol
from particula.dynamics._parcel_events import (
    ActivationEvent,
    ActivationSample,
    EventState,
    observe,
)
from particula.dynamics._parcel_exchange import (
    Evaluation,
    TrialState,
    WaterParcel,
    _air,
    _Classes,
    _state,
    _Step,
)
from particula.dynamics._parcel_forcing import (
    IntervalControls,
    IntervalForcing,
    ParcelBatch,
    StageCheck,
    background,
    validate,
)
from particula.dynamics.parcel import LATENT, FloatArray
from particula.execution.ode import TrialDomainError, _step_factor
from particula.particles.particle_data import ParticleData

if TYPE_CHECKING:
    from particula.dynamics._parcel_cuda import (
        CudaIntervalTrial,
        CudaParcelBatch,
    )

__all__ = [
    "to_cuda_batch",
    "HostIntervalTrial",
    "IntervalControls",
    "IntervalFailure",
    "IntervalForcing",
    "IntervalTrial",
    "ParcelBatch",
    "StageCheck",
    "WaterParcel",
    "advance_forced_interval",
    "advance_host_interval",
]


@dataclass(frozen=True)
class Attempt:
    """One batch trial. Rejected evaluations never enter transfer totals."""

    start_s: float
    end_s: float
    accepted: bool
    reason: str
    error: float | None
    evaluations: tuple[Evaluation, ...]
    kernel_launches: int = 0


class IntervalFailure(RuntimeError):  # noqa: N818
    """Failure of the whole interval, including any earlier successful steps."""

    def __init__(self, reason, epoch, attempts):
        """Keep the borrowed epoch and attempted steps for diagnosis."""
        super().__init__(reason)
        self.epoch = epoch
        self.attempts = tuple(attempts)

    def __reduce__(self):
        """Reconstruct the complete diagnostic across process boundaries."""
        return type(self), (self.args[0], self.epoch, self.attempts)


@dataclass(frozen=True)
class AcceptedStep:
    """One step between consecutive samples, with signed class gains in kg.

    The cell arrays record vapor at the start, gross uptake, release,
    prescribed change and the residual of the vapor budget, all in kg.
    """

    segment: int
    start_s: float
    end_s: float
    delta_kg: FloatArray
    start_vapor_kg: FloatArray
    gross_kg: FloatArray
    release_kg: FloatArray
    background_change_kg: FloatArray
    residual_kg: FloatArray


@dataclass(frozen=True)
class HostIntervalTrial:
    """Detached proposal for one independent CPU microphysics interval.

    Times are in seconds. Particles retain their native representation and
    slot order. Both transfers are whole-interval totals in cell_id order.
    Positive vapor_kg adds vapor to the air. Positive heat_net_J warms it.
    """

    start_s: float
    end_s: float
    cell_id: NDArray[np.int64]
    particles: ParticleData
    vapor_kg: FloatArray
    heat_net_J: FloatArray  # noqa: N815 - SI symbol for joules


@dataclass(frozen=True)
class IntervalTrial:
    """Detached CPU proposal. Only success returns this record.

    Cell vectors follow cell_id. Class vectors are packed by box then
    increasing class_id, with class_box and slot indexing native storage.
    Vapor is positive for release, heat positive for condensation.
    Gross cooling is signed negative. Net transfers follow the change
    in particle water, so rounded gross heats can sum to a slightly
    different value than heat_net_J. samples contains the initial state
    and every accepted endpoint. Its air fields are diagnostic only.
    Each activation row contains one record per cell in input order.
    """

    epoch: int
    start_s: float
    end_s: float
    cell_id: NDArray[np.int64]
    class_box: NDArray[np.intp]
    slot: NDArray[np.intp]
    class_id: NDArray[np.int64]
    process: WaterParcel
    controls: IntervalControls
    forcing_id: str
    stages: tuple[StageCheck, ...]
    particles: ParticleData
    vapor_kg: FloatArray
    heat_pos_J: FloatArray  # noqa: N815 - SI symbol for joules
    heat_neg_J: FloatArray  # noqa: N815 - SI symbol for joules
    heat_net_J: FloatArray  # noqa: N815 - SI symbol for joules
    class_gain_kg: FloatArray
    class_heat_pos_J: FloatArray  # noqa: N815 - SI symbol for joules
    class_heat_neg_J: FloatArray  # noqa: N815 - SI symbol for joules
    steps: tuple[AcceptedStep, ...]
    attempts: tuple[Attempt, ...]
    samples: tuple[TrialState, ...]
    activation: tuple[tuple[ActivationSample, ...], ...]
    events: tuple[ActivationEvent, ...]
    event_state: tuple[EventState, ...]
    device: str = "cpu"
    revision: str = "forced-water-cpu/1"
    status: str = "success"
    operations: tuple = ()


def _forcing_id(forcing):
    """Identify the exact checked schedule, including coincident stages."""
    digest = sha256()
    for record in (forcing, *forcing.stages):
        for key, value in vars(record).items():
            if key == "stages":
                continue
            if isinstance(value, np.ndarray):
                digest.update(
                    repr((key, value.shape, value.dtype.str)).encode()
                )
                digest.update(value.tobytes())
            else:
                digest.update(repr((key, value)).encode())
    return digest.hexdigest()


def _observe(previous, state, classes, forcing, process):
    histories, diagnostics = [], []
    events: list[ActivationEvent] = []
    for box, group in enumerate(classes.groups):
        history, sample, crossings = observe(
            None if previous is None else previous[box],
            state.time_s,
            int(forcing.cell_id[box]),
            classes.ids[group],
            classes.counts[group],
            forcing.dry_mass[box],
            classes.dry[group],
            state.wet_radius[group],
            state.temperature[box],
            process.kappa,
        )
        histories.append(history)
        diagnostics.append(sample)
        events.extend(crossings)
    return tuple(histories), tuple(diagnostics), events


def _accepted(step, end, *, publication_kg=0.0):
    c = step.classes
    delta = c.counts * (end.water_kg - step.start.water_kg)
    mass = step.forcing.dry_mass
    _, before = background(step.forcing, step.segment, step.start.time_s)
    _, after = background(step.forcing, step.segment, end.time_s)
    external = mass * (after - before)
    residual = mass * (end.q - step.start.q) + c.totals(delta) - external
    scale = mass * (end.q + step.start.q + before + after) + c.totals(
        np.abs(delta)
    )
    # Both endpoint vapor values were computed from changes since the
    # interval began. Opposing classes can cancel at a dry knot, leaving
    # rounding on those operands even for a very small local step.
    for water in (step.start.water_kg, end.water_kg):
        scale += c.totals(c.counts * np.abs(water - c.initial))
    # Only the final recheck also includes rounding from publishing
    # the signed interval ledger. The unmodified step is checked first.
    scale += publication_kg
    if np.any(np.abs(residual) > 64 * np.finfo(float).eps * scale):
        raise ValueError("inconsistent step vapor budget")
    return AcceptedStep(
        step.segment,
        step.start.time_s,
        end.time_s,
        delta,
        mass * step.start.q,
        c.totals(np.maximum(delta, 0)),
        c.totals(np.maximum(-delta, 0)),
        external,
        residual,
    )


def _ledger(classes, steps, end):
    """Sum signed increments before cancellation and verify inventories."""

    def sums(sign):
        return np.array(
            [
                math.fsum(sign(s.delta_kg[j]) for s in steps)
                for j in range(len(classes.ids))
            ]
        )

    step_gain = sums(float)
    pos = sums(lambda x: max(LATENT * x, 0.0))
    neg = sums(lambda x: min(LATENT * x, 0.0))
    # Telescope before weighting. Even compensated sums cannot recover
    # bits lost when rounding each extensive step of a closed cycle.
    gain = classes.counts * (end.water_kg - classes.initial)
    scale = pos - neg
    allowance = 32 * np.finfo(float).eps * scale
    if (
        not np.isfinite((gain, pos, neg, step_gain, scale)).all()
        or np.any(np.abs(gain - step_gain) * LATENT > allowance)
        or np.any(np.abs(pos + neg - LATENT * gain) > allowance)
    ):
        raise ValueError("inconsistent signed exchange totals")
    vapor = -classes.totals(gain)
    heat_pos = classes.totals(pos)
    heat_neg = classes.totals(neg)
    return (
        vapor,
        heat_pos,
        heat_neg,
        -LATENT * vapor,
        gain,
        pos,
        neg,
    )


def _published(step, end, vapor, heat, gross_heat):
    """Observe exactly the boundary a caller obtains by applying the ledger."""
    f = step.forcing
    mass = f.dry_mass
    capacity = mass * step.process.cp
    t0, q0 = f.temperature[-1], f.q[-1]
    # Check the integrated air independently before rounding for publication.
    # Opposing increments can be much larger than their net effect.
    tol = 64 * np.finfo(float).eps
    if np.any(
        np.abs(mass * (end.q - q0) - vapor)
        > tol * (mass * (end.q + q0) + gross_heat / LATENT)
    ) or np.any(
        np.abs(capacity * (end.temperature - t0) - heat)
        > tol * (capacity * (end.temperature + t0) + gross_heat)
    ):
        raise ValueError("inconsistent integrated vapor or latent heat")
    return _air(
        step.process,
        f,
        end.time_s,
        end.water_kg,
        end.wet_radius,
        t0 + heat / capacity,
        q0 + vapor / mass,
    )


def _attempt(step, h, end, attempts):
    """Record every retry while exposing only an accepted endpoint."""
    evaluations: list[Evaluation] = []
    candidate = None
    try:
        candidate, norm = step.trial(h, end, evaluations)
        reason = "accepted" if norm <= 1 else "error tolerance"
    except (TrialDomainError, FloatingPointError, OverflowError) as exc:
        norm = math.inf
        reason = str(exc)
    except RuntimeError as exc:
        # Device errors invalidate the entire interval, even for RK23.
        attempts.append(
            Attempt(
                step.start.time_s,
                end,
                False,
                str(exc),
                None,
                tuple(evaluations),
                step.launches,
            )
        )
        raise
    accepted = norm <= 1
    attempts.append(
        Attempt(
            step.start.time_s,
            end,
            accepted,
            reason,
            norm if math.isfinite(norm) else None,
            tuple(evaluations),
            step.launches,
        )
    )
    if not accepted and step.controls.method == "fixed_relaxed":
        raise ValueError(reason)
    return candidate if accepted else None, norm


def _resolved_stages(start, end):
    """Check both interior RK23 clocks against the represented duration."""
    h = end - start
    for offset in (h / 2, 3 * h / 4):
        stage = start + offset
        if not start < stage < end or not math.isclose(
            stage - start, offset, rel_tol=1e-9
        ):
            return False
    return True


def _split_anchors(start, target, nominal, minimum, growth):
    """Locate the step bounds and changes in the RK23 stage spacing."""
    remaining = target - start
    lower = max(minimum, remaining - nominal)
    yield start + max(lower, remaining / 2)
    yield start + nominal
    yield start + lower

    # Near a power of two the rounding error can double even as the
    # relative tolerance grows. Include the split times for which an
    # interior stage of either step lands on that spacing boundary.
    outer = max((start, target), key=abs)
    _, exponent = math.frexp(outer)
    boundary = math.ldexp(math.copysign(0.5, outer), exponent)
    if start < boundary < target:
        yield boundary
        for fraction in (0.5, 0.75):
            first = (boundary - start) / fraction
            last = (target - boundary) / (1 - fraction)
            if first < remaining:
                yield start + first
            if last < remaining:
                yield target - last

    # For a first step h, the remaining time must fit in growth * h.
    if lower < remaining / (1 + growth):
        yield start + remaining / (1 + growth)


def _rk23_split(start, target, nominal, minimum):
    """Check neighboring clocks at the step bounds and stage transitions."""
    # Even a zero error estimate limits the next proposal. Prefer a
    # split that can reach the target on that proposal. Otherwise keep
    # the longest valid first step found to allow more growth next time.
    growth = _step_factor("rk23", 0.0)
    fallback = None
    # Quarter stages repeat every four spacings on a uniform grid.
    # Check eight neighbors when spacing can double.
    for anchor in _split_anchors(start, target, nominal, minimum, growth):
        left = right = anchor
        for _ in range(9):
            for mid in (left, right):
                if (
                    minimum <= mid - start <= nominal
                    and 0 < target - mid <= nominal
                    and _resolved_stages(start, mid)
                    and _resolved_stages(mid, target)
                ):
                    if target - mid <= growth * (mid - start):
                        return mid
                    if fallback is None or mid > fallback:
                        fallback = mid
            left = math.nextafter(left, start)
            right = math.nextafter(right, target)
    return fallback


def _planned_clock(start, target, nominal, carry, origin, rk):
    """Compensate accepted steps only while the local clock resolves."""
    remaining = target - start
    if nominal == remaining:
        return target, 0.0
    # Repeated decimal steps can drift many spacings from a knot.
    # Snap only within a tiny fraction of one step and integrate the
    # represented duration, including the correction, on every backend.
    # The rounded step size itself can leave a final spacing even
    # after compensated addition. Preserve the clock resolution limit.
    # A span crossing zero can have coarser spacing than either endpoint.
    spacing = max(math.ulp(target), math.ulp(origin), math.ulp(target - origin))
    slack = min(2 * spacing, nominal * 1e-9)
    planned = math.fsum((start, nominal, carry))
    # Rounding an absolute time may hide a close duration or vice versa.
    near = math.isclose(remaining, nominal, rel_tol=1e-12, abs_tol=slack)
    snap = target - planned <= max(1e-12 * nominal, slack) and math.isclose(
        remaining, nominal, rel_tol=1e-9
    )
    end = target if near or snap else min(target, planned)
    # Carry can push a step outside its budget even when the rounded
    # sum lands exactly on the target. Retry the local addition alone.
    if carry and (
        not math.isclose(end - start, nominal, rel_tol=1e-9)
        or (rk and end != target and not _resolved_stages(start, end))
    ):
        return min(target, start + nominal), 0.0
    return end, carry


def _duration(start, target, proposed, controls, occupied, carry, origin):
    """Bind each attempt to its actual elapsed time before evaluating rates."""
    remaining = target - start
    nominal = min(proposed, remaining)
    if nominal < min(controls.min_step_s, remaining):
        raise ValueError("interval cannot advance within min_step_s")
    rk = controls.method == "rk23" and controls.phase_exchange and occupied
    end, carry = _planned_clock(start, target, nominal, carry, origin, rk)
    # Even an addition that rounds to the target can miss the duration
    # budget or an interior stage. Try a bounded split before evaluating
    # rates, keeping the required endpoint and all error checks.
    if (
        rk
        and remaining / 2 < nominal
        and (
            not math.isclose(end - start, nominal, rel_tol=1e-9)
            or not _resolved_stages(start, end)
            or (end < target and not _resolved_stages(end, target))
        )
    ):
        mid = _rk23_split(start, target, nominal, controls.min_step_s)
        if mid is not None:
            end = mid
            nominal = mid - start
            carry = 0.0
    h = end - start
    if not math.isclose(h, nominal, rel_tol=1e-9):
        raise ValueError("unresolved integration clock")
    if rk and not _resolved_stages(start, end):
        raise ValueError("unresolved RK23 stage clock")
    remainder = math.fsum((start, nominal, carry, -end))
    return h, end, remainder


def _check_capacity(records, controls):
    if records > controls.max_records:
        raise ValueError("interval exhausted max_records")


def _walk(
    forcing, process, controls, classes, current, attempts, step_type, events=()
):
    """Share the clock, RK controller and trace reservations on all devices."""
    records = 1 + len(forcing.stages)
    # Reserve one attempt, each possible stage, one step and its sample.
    # Only actual records count once the attempt finishes. Crossings are
    # checked separately because their number depends on the new endpoint.
    probes = 4 if controls.method == "rk23" else 1
    reservation = 3 + (
        probes if controls.phase_exchange and classes.ids.size else 0
    )
    clocks = np.union1d(forcing.time_s, controls.output_s)
    segment = 0
    ceiling = controls.max_step_s
    proposed = ceiling
    for target in clocks[1:]:
        # Start an exact schedule at each required clock. Carry forward
        # only the rounding remainder of accepted time additions.
        carry = 0.0
        origin = current.time_s
        if current.time_s == forcing.time_s[segment + 1]:
            segment += 1
            proposed = ceiling
        while current.time_s < target:
            if len(attempts) >= controls.max_trials:
                raise ValueError("interval exhausted max_trials")
            h, end, remainder = _duration(
                current.time_s,
                target,
                proposed,
                controls,
                classes.ids.size,
                carry,
                origin,
            )
            _check_capacity(records + reservation + len(events), controls)
            step = step_type(
                classes, process, forcing, controls, segment, current
            )
            candidate, norm = _attempt(step, h, end, attempts)
            records += 1 + len(attempts[-1].evaluations)
            if candidate is None:
                proposed = h * _step_factor("rk23", norm)
                continue
            carry = remainder
            if controls.method == "rk23":
                proposed = min(
                    ceiling,
                    max(controls.min_step_s, h * _step_factor("rk23", norm)),
                )
            records += 2
            yield step, candidate, records
            current = candidate


def _integrate(
    batch,
    forcing,
    process,
    controls,
    classes,
    initial,
    attempts,
    step_type,
    *,
    accepted=None,
    totals=_ledger,
):
    current, history, activation = initial
    samples = [current]
    observations = [activation]
    steps: list[AcceptedStep] = []
    events: list[ActivationEvent] = []
    ledger = None
    if accepted is None:
        accepted = _walk(
            forcing,
            process,
            controls,
            classes,
            current,
            attempts,
            step_type,
            events,
        )
    for step, candidate, records in accepted:
        steps.append(_accepted(step, candidate))
        if candidate.time_s == controls.end_s:
            ledger = totals(classes, steps, candidate)
            gross_heat = ledger[1] - ledger[2]
            candidate = _published(
                step, candidate, ledger[0], ledger[3], gross_heat
            )
            steps[-1] = _accepted(
                step, candidate, publication_kg=gross_heat / LATENT
            )
        if history is not None:
            history, activation, crossings = _observe(
                history, candidate, classes, forcing, process
            )
            _check_capacity(records + len(events) + len(crossings), controls)
            events.extend(crossings)
            observations.append(activation)
            samples.append(candidate)
        current = candidate
    if ledger is None:
        raise ValueError("did not reach the interval endpoint")
    particles = batch.state.particles.copy()
    particles.masses[classes.box, classes.slot, process.liquid_lane] = (
        current.water_kg
    )
    vapor, pos, neg, net, gain, class_pos, class_neg = ledger
    if history is None:
        # A fractional count can underflow even when the per-member
        # change is resolved. Never publish it as zero exchange.
        if np.any((current.water_kg != classes.initial) & (gain == 0)):
            raise ValueError("unrepresentable weighted water transfer")
        return HostIntervalTrial(
            start_s=batch.time_s,
            end_s=current.time_s,
            cell_id=batch.cell_id.copy(),
            particles=particles,
            vapor_kg=vapor,
            heat_net_J=net,
        )
    return IntervalTrial(
        epoch=batch.epoch,
        start_s=batch.time_s,
        end_s=current.time_s,
        cell_id=batch.cell_id.copy(),
        class_box=classes.box,
        slot=classes.slot,
        class_id=classes.ids,
        process=process,
        controls=controls,
        forcing_id=_forcing_id(forcing),
        stages=deepcopy(forcing.stages),
        particles=particles,
        vapor_kg=vapor,
        heat_pos_J=pos,
        heat_neg_J=neg,
        heat_net_J=net,
        class_gain_kg=gain,
        class_heat_pos_J=class_pos,
        class_heat_neg_J=class_neg,
        steps=tuple(steps),
        attempts=tuple(attempts),
        samples=tuple(samples),
        activation=tuple(observations),
        events=tuple(events),
        event_state=history,
        device=step_type.device,
        revision=f"forced-water-{step_type.device}/1",
    )


def _backend(device: str) -> type[_Step]:
    """Require an explicit host execution path, with no device fallback."""
    if isinstance(device, str) and device == "cpu":
        return _Step
    if isinstance(device, str) and device == "cuda:0":
        raise ValueError("device='cuda:0' requires a to_cuda_batch snapshot")
    if not isinstance(device, str) or device != "warp:cpu":
        raise ValueError("expected device='cpu' or device='warp:cpu'")
    try:
        from particula.dynamics._parcel_warp import WarpStep
    except ImportError as exc:
        raise ValueError("device='warp:cpu' requires Warp") from exc
    return WarpStep


def _cuda_backend():
    """Load the optional Warp implementation only for explicit CUDA calls."""
    try:
        from particula.dynamics import _parcel_cuda
    except ImportError as exc:
        raise ValueError("device='cuda:0' requires Warp") from exc
    return _parcel_cuda


def to_cuda_batch(
    batch: ParcelBatch,
    *,
    device: str = "cuda:0",
    max_device_bytes: int = 256 << 20,
) -> CudaParcelBatch:
    """Upload a detached native snapshot, including validation mirrors.

    The byte limit covers the upload and one interval's cumulative device
    allocations. Keep the mirrors unchanged for the duration of the call.
    """
    if (
        not isinstance(batch, ParcelBatch)
        or not isinstance(batch.state, Aerosol)
        or not isinstance(device, str)
        or device != "cuda:0"
    ):
        raise ValueError("expected a native ParcelBatch and device='cuda:0'")
    return _cuda_backend().upload(batch, max_device_bytes)


def advance_host_interval(
    batch: ParcelBatch,
    forcing: IntervalForcing,
    *,
    process: WaterParcel,
    controls: IntervalControls,
) -> HostIntervalTrial:
    """Propose warm water exchange after transport on the NumPy CPU.

    Each call starts independently. No activation history is read or built.
    The host owns transport and any change in dry density or volume between
    calls. During growth each box retains its dry density and volume.

    Args:
        batch: Post-transport air and neutral discrete or particle_resolved
            particles with event_state=None. Positive counts may be fractional.
            Supply dry core and water masses in kg per particle.
        forcing: Blank air history starting at the supplied air state. Repeat
            that state for a pure split step. All supplied knots are honored.
        process: Water binding and carrier constants. The warm law requires
            273.15–308.15 K and wet radii at most 30 µm throughout.
        controls: Fixed relaxed or adaptive RK23 stepping and resource limits.

    Returns:
        Detached particles and signed vapor (kg) and heat (J) per box.
        Apply both once to the blank endpoint on acceptance. Caller data
        remain unchanged on success and failure.

    Raises:
        ValueError: Invalid opening state, history, binding or controls.
        IntervalFailure: Growth or the interval checks failed in any box.
    """
    return _advance_interval(
        batch, forcing, process, controls, device="cpu", host=True
    )


@overload
def advance_forced_interval(
    batch: ParcelBatch,
    forcing: IntervalForcing,
    *,
    process: WaterParcel,
    controls: IntervalControls,
    device: str,
) -> IntervalTrial: ...


@overload
def advance_forced_interval(
    batch: CudaParcelBatch,
    forcing: IntervalForcing,
    *,
    process: WaterParcel,
    controls: IntervalControls,
    device: str,
) -> CudaIntervalTrial: ...


def advance_forced_interval(
    batch: ParcelBatch | CudaParcelBatch,
    forcing: IntervalForcing,
    *,
    process: WaterParcel,
    controls: IntervalControls,
    device: str,
) -> IntervalTrial | CudaIntervalTrial:
    """Propose one complete interval for a batch of warm discrete aerosols.

    Args:
        batch: Native boxes and IDs, or their explicit CUDA snapshot.
        forcing: Source-free carrier knots and mandatory stage observations.
        process: Single-water κ law and carrier constants.
        controls: Fixed relaxed or adaptive RK23 stepping and resource limits.
        device: "cpu" for NumPy or "warp:cpu" for Warp kernels on CPU
            views of packed classes. Both use native host containers. The
            controller, air feedback and diagnostics run on the host.
            For "cuda:0" supply a snapshot from to_cuda_batch. Only its
            readback() result is eligible for host acceptance.

    Returns:
        CUDA returns a provisional device result. Call its readback()
        to get the detached trial returned directly on CPU. On
        acceptance the caller adopts the particles
        and event state, and adds vapor_kg / dry_mass and heat_net_J /
        (dry_mass * cp) once to the source-free endpoint. On veto discard
        the trial. No state owned by the caller is written.

    Raises:
        ValueError: Invalid binding, history, controls or device.
        IntervalFailure: A failed trial, ambiguous event or exceeded limit
            prevents a complete proposal for every box.
    """
    return _advance_interval(
        batch, forcing, process, controls, device=device, host=False
    )


def _opening(batch, forcing, process, controls, *, host):
    """Validate and pack the initial state before the first trial."""
    validate(batch, forcing, process, controls, host=host)
    if batch.event_state is not None and any(
        not isinstance(row, EventState) or row.time_s != batch.time_s
        for row in batch.event_state
    ):
        raise ValueError("stale event state")
    try:
        if np.any(forcing.dry_mass * process.cp <= 0):
            raise ValueError("unrepresentable carrier heat capacity")
        classes = _Classes.pack(batch, process)
        start = _state(
            classes, process, forcing, 0, batch.time_s, classes.initial
        )
        # Even a first event-tracked interval builds a history here.
        # Only the independent host path passes None to the integrator.
        history = activation = None
        if not host:
            history, activation, _ = _observe(
                batch.event_state, start, classes, forcing, process
            )
    except ArithmeticError as exc:
        raise ValueError("initial state outside numerical range") from exc
    return classes, (start, history, activation)


def _advance_interval(batch, forcing, process, controls, *, device, host):
    """Share input checks, trial stepping and publication across both calls."""
    if not isinstance(process, WaterParcel):
        raise ValueError("require a WaterParcel")
    cuda = None
    if (
        isinstance(device, str)
        and device == "cuda:0"
        and not isinstance(batch, ParcelBatch)
    ):
        backend = _cuda_backend()
        if not isinstance(batch, backend.CudaParcelBatch):
            raise ValueError("expected a CUDA batch")
        cuda = batch
        batch = cuda._native
    else:
        step_type = _backend(device)
    if not isinstance(batch, ParcelBatch):
        raise ValueError("expected a native batch for this device")
    attempts: list[Attempt] = []
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        classes, initial = _opening(
            batch, forcing, process, controls, host=host
        )
        if cuda is not None:
            return backend.dispatch(
                cuda,
                forcing,
                process,
                controls,
                classes,
                initial,
            )
        try:
            return _integrate(
                batch,
                forcing,
                process,
                controls,
                classes,
                initial,
                attempts,
                step_type,
            )
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            reason = str(exc)
            if host and attempts and not attempts[-1].accepted:
                if reason != attempts[-1].reason:
                    reason += f" (last rejected trial: {attempts[-1].reason})"
            raise IntervalFailure(reason, batch.epoch, attempts) from exc
