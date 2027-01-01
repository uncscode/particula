"""Read-only CPU inputs for a fixed-density, forced warm parcel interval."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from particula.aerosol import Aerosol
from particula.dynamics._forced_parcel import (
    _carried,
    _check_air,
    _check_binding,
    _WaterParcel,
)
from particula.dynamics.parcel import FloatArray

if TYPE_CHECKING:
    from particula.dynamics._parcel_events import EventState


@dataclass(frozen=True)
class ParcelBatch:
    """Borrowed native state at an accepted boundary in seconds.

    Cell IDs index boxes. The Boolean occupied mask and integer class IDs
    follow the native (box, slot) axes. IDs need only be unique within each
    cell's occupied slots. Padding has no class identity. For continuous
    event tracking, carry one history per cell with the accepted particles
    after the first interval. Independent host calls require event_state=None.
    """

    state: Aerosol
    epoch: int
    time_s: float
    cell_id: NDArray[np.int64]
    occupied: NDArray[np.bool_]
    class_id: NDArray[np.int64]
    event_state: tuple[EventState, ...] | None = None


@dataclass(frozen=True)
class StageCheck:
    """Audit sample on one zero-based original segment, including its ends.

    Vectors follow forcing cell order and use the same SI units. Distinct
    stage IDs may share a time and must then agree on T and q exactly.
    Stages never subdivide a segment.
    """

    stage_id: int
    time_s: float
    segment: int
    temperature: FloatArray
    q: FloatArray
    density: FloatArray
    pressure: FloatArray


@dataclass(frozen=True)
class IntervalForcing:
    """Source-free air history on the original piecewise linear segments.

    Volume (m³) and dry air mass (kg) are per cell. On the strictly
    increasing time axis (s), each (knot, cell) supplies temperature (K),
    vapor mixing ratio q (kg/kg dry), constant dry density (kg/m³), and
    an equation-of-state pressure check (Pa). All physical arrays are
    binary64. Only temperature and q are interpolated.
    """

    epoch: int
    cell_id: NDArray[np.int64]
    volume: FloatArray
    dry_mass: FloatArray
    time_s: FloatArray
    temperature: FloatArray
    q: FloatArray
    density: FloatArray
    pressure: FloatArray
    stages: tuple[StageCheck, ...] = ()


@dataclass(frozen=True)
class IntervalControls:
    """Step limits, required stage checks and output clocks.

    All clocks and step sizes are in seconds. Supply audit records in
    manifest order as (stage ID, time, segment), and output times in
    strictly increasing order. RK23 absolute tolerances are in kg per
    particle, kg/kg dry and K, respectively. Relative tolerance is unitless.
    """

    end_s: float
    max_step_s: float
    method: str = "fixed_relaxed"
    phase_exchange: bool = True
    stage_manifest: tuple[tuple[int, float, int], ...] = ()
    output_s: tuple[float, ...] = ()
    min_step_s: float = 1e-12
    max_trials: int = 100000
    max_records: int = 100000
    rtol: float = 1e-5
    atol_water: float = 1e-25
    atol_q: float = 1e-13
    atol_temperature: float = 1e-9
    policy_version: int = 1


def background(
    forcing: IntervalForcing, segment: int, time_s: float
) -> tuple[FloatArray, FloatArray]:
    """Return blank T (K) and q (kg/kg dry) for each box on one segment.

    The result may borrow an original knot. Never modify the returned arrays.
    """
    if not 0 <= segment < len(forcing.time_s) - 1:
        raise ValueError("invalid forcing segment")
    left, right = forcing.time_s[segment : segment + 2]
    if not left <= time_s <= right:
        raise ValueError("time outside forcing segment")
    # Anchor at the nearer knot to preserve small q near a dry endpoint.
    start, end = segment, segment + 1
    if right - time_s < time_s - left:
        start, end = end, start
        left, right = right, left
    temp, q = forcing.temperature, forcing.q
    if time_s == left:
        return temp[start], q[start]
    weight = (time_s - left) / (right - left)
    return (
        temp[start] + weight * (temp[end] - temp[start]),
        q[start] + weight * (q[end] - q[start]),
    )


def _finite(value: float) -> bool:
    return (
        type(value) in (int, float, np.float64)
        and math.isfinite(value)
        and float(value) == value
    )


def _check_controls(controls: IntervalControls) -> None:
    if type(controls.policy_version) is not int or controls.policy_version != 1:
        raise ValueError("unsupported interval policy version")
    if (
        not isinstance(controls.method, str)
        or controls.method not in ("fixed_relaxed", "rk23")
        or type(controls.phase_exchange) is not bool
    ):
        raise ValueError("unsupported method or phase_exchange flag")
    for value in (controls.max_trials, controls.max_records):
        if type(value) is not int or value <= 0:
            raise ValueError(
                "trial and record limits must be positive integers"
            )
    for tolerance in (
        controls.min_step_s,
        controls.max_step_s,
        controls.rtol,
        controls.atol_water,
        controls.atol_q,
        controls.atol_temperature,
    ):
        if not _finite(tolerance) or tolerance <= 0:
            raise ValueError("expected positive finite step and error controls")
    if controls.min_step_s > controls.max_step_s:
        raise ValueError("minimum step exceeds maximum")


def _check_clocks(controls: IntervalControls, start: float) -> None:
    if (
        not _finite(start)
        or not _finite(controls.end_s)
        or start >= controls.end_s
    ):
        raise ValueError("expected a finite increasing interval")
    if not isinstance(controls.output_s, tuple):
        raise ValueError("expected a tuple of output clocks")
    previous = -math.inf
    for time in controls.output_s:
        if (
            not _finite(time)
            or not previous < time <= controls.end_s
            or time < start
        ):
            raise ValueError("invalid or unordered output clocks")
        previous = time


def _array(
    values: np.ndarray, shape: tuple[int, ...], dtype: type = np.float64
) -> None:
    if (
        not isinstance(values, np.ndarray)
        or np.ma.isMaskedArray(values)
        or values.shape != shape
        or values.dtype != dtype
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            f"expected unmasked finite {dtype} data of shape {shape}"
        )


def _check_ids(batch: ParcelBatch, forcing: IntervalForcing) -> None:
    population = batch.state.particles.population
    cells, slots = population.shape
    _array(batch.cell_id, (cells,), np.int64)
    _array(forcing.cell_id, (cells,), np.int64)
    _array(batch.occupied, (cells, slots), np.bool_)
    _array(batch.class_id, (cells, slots), np.int64)
    if (
        type(batch.epoch) is not int
        or type(forcing.epoch) is not int
        or batch.epoch != forcing.epoch
    ):
        raise ValueError("invalid or stale epoch")
    if (
        not cells
        or np.unique(batch.cell_id).size != cells
        or not np.array_equal(batch.cell_id, forcing.cell_id)
    ):
        raise ValueError("duplicate, missing or out-of-order cell IDs")
    if not np.array_equal(batch.occupied, population > 0):
        raise ValueError("occupied mask disagrees with represented counts")
    for row, mask in zip(batch.class_id, batch.occupied, strict=True):
        ids = row[mask]
        if len(np.unique(ids)) != len(ids):
            raise ValueError("duplicate occupied class ID")
    if batch.event_state is not None and (
        not isinstance(batch.event_state, tuple)
        or len(batch.event_state) != cells
    ):
        raise ValueError("expected one event state per cell")


def _match(actual: FloatArray, expected: FloatArray, name: str) -> None:
    # The same relative rounding allowance as the native carrier EOS.
    if not np.allclose(actual, expected, rtol=16 * np.finfo(float).eps, atol=0):
        raise ValueError(f"inconsistent {name}")


def _check_fields(
    data: IntervalForcing | StageCheck,
    shape: tuple[int, ...],
    density: FloatArray,
    process: _WaterParcel,
) -> None:
    for field in (data.temperature, data.q, data.density, data.pressure):
        _array(field, shape)
    if (
        np.any((data.temperature < 273.15) | (data.temperature > 308.15))
        or np.any(data.q < 0)
        or np.any(data.pressure <= 0)
        or np.any(data.density <= 0)
    ):
        raise ValueError("invalid warm air history")
    if np.any(data.density != density):
        raise ValueError("dry density must remain constant")
    pressure = (
        data.density * (process.rd + process.rv * data.q) * data.temperature
    )
    _match(data.pressure, pressure, "background pressure")


def _check_history(
    batch: ParcelBatch,
    forcing: IntervalForcing,
    process: _WaterParcel,
    controls: IntervalControls,
) -> None:
    times = forcing.time_s
    if not isinstance(times, np.ndarray) or times.ndim != 1 or times.size < 2:
        raise ValueError("expected at least two original knots")
    _array(times, (len(times),))
    if (
        times[0] != batch.time_s
        or times[-1] != controls.end_s
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("forcing knots must cover the exact interval in order")
    state = batch.state
    cells = len(batch.cell_id)
    _array(forcing.volume, (cells,))
    if not np.array_equal(forcing.volume, state.particles.volume):
        raise ValueError("forcing volume differs from represented volume")
    _check_air(state, process, forcing.dry_mass)
    _array(forcing.density, (len(times), cells))
    density = forcing.density[0]
    _match(density, forcing.dry_mass / forcing.volume, "dry density")
    _check_fields(forcing, (len(times), cells), density, process)
    _match(
        state.gas.concentration[:, process.vapor_lane],
        density * forcing.q[0],
        "initial vapor density",
    )
    _match(state.environment.temperature, forcing.temperature[0], "initial T")
    _match(state.environment.pressure, forcing.pressure[0], "initial pressure")


def _stage_key(key: tuple[int, float, int]) -> tuple[int, float, int]:
    if (
        not isinstance(key, tuple)
        or len(key) != 3
        or type(key[0]) is not int
        or not _finite(key[1])
        or type(key[2]) is not int
    ):
        raise ValueError("expected integer stage ID, time and integer segment")
    return key


def _check_stages(
    forcing: IntervalForcing, process: _WaterParcel, controls: IntervalControls
) -> None:
    stages, manifest = forcing.stages, controls.stage_manifest
    if (
        not isinstance(stages, tuple)
        or not isinstance(manifest, tuple)
        or len(stages) != len(manifest)
    ):
        raise ValueError("missing or extra audit stages")
    seen: set[int] = set()
    samples: dict[float, StageCheck] = {}
    for stage, expected in zip(stages, manifest, strict=True):
        if not isinstance(stage, StageCheck):
            raise ValueError("expected StageCheck")
        key = _stage_key((stage.stage_id, stage.time_s, stage.segment))
        if key != _stage_key(expected) or key[0] in seen:
            raise ValueError("duplicate or stale audit stage")
        seen.add(key[0])
        temp, q = background(forcing, key[2], key[1])
        _check_fields(stage, temp.shape, forcing.density[0], process)
        _match(stage.temperature, temp, "stage temperature")
        _match(stage.q, q, "stage vapor")
        previous = samples.setdefault(stage.time_s, stage)
        if previous is not stage and (
            not np.array_equal(previous.temperature, stage.temperature)
            or not np.array_equal(previous.q, stage.q)
        ):
            raise ValueError("conflicting coincident audit stages")


def validate(
    batch: ParcelBatch,
    forcing: IntervalForcing,
    process: _WaterParcel,
    controls: IntervalControls,
    *,
    host: bool = False,
) -> None:
    """Reject invalid or stale inputs with ValueError before any trial."""
    if (
        not isinstance(batch, ParcelBatch)
        or not isinstance(forcing, IntervalForcing)
        or not isinstance(process, _WaterParcel)
        or not isinstance(controls, IntervalControls)
    ):
        raise ValueError("invalid parcel interval inputs")
    if host and batch.event_state is not None:
        raise ValueError("independent host intervals require event_state=None")
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            _check_controls(controls)
            _check_clocks(controls, batch.time_s)
            _check_binding(batch.state, process, host=host)
            _check_ids(batch, forcing)
            _check_history(batch, forcing, process, controls)
            _check_stages(forcing, process, controls)
            for cell in range(len(batch.cell_id)):
                _carried(batch.state, process, cell)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("parcel inputs outside numerical range") from exc
    except (TypeError, NotImplementedError, AttributeError) as exc:
        raise ValueError("invalid native parcel input") from exc
