"""Activation histories at accepted warm parcel boundaries.

The equilibrium is Eq. 6 of Petters and Kreidenweis (2007),
doi:10.5194/acp-7-1961-2007, with the Kelvin length expressed as a radius.
"""

from dataclasses import dataclass, replace
from math import exp, expm1, isfinite, log, log1p, sqrt, ulp

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from particula.dynamics.parcel import RHO_W, RV, SIGMA


@dataclass(frozen=True)
class ActivationEvent:
    """A sign change in one class, numbered from one across both directions."""

    cell_id: int
    class_id: int
    direction: str
    ordinal: int
    time_s: float
    count: int
    count_per_kg: float


@dataclass(frozen=True)
class ActivationSample:
    """Class diagnostics and cumulative represented counts at one boundary.

    Radii are in m. Critical supersaturation is the fractional excess over
    saturation. All per-kg counts use dry air mass. A pending equality is
    inactive. From above this includes a provisional downward count, subject
    to confirmation by the next strict sample. A touch from above invalidates
    the trace because replaying crossings alone cannot recover that count.
    """

    cell_id: int
    time_s: float
    class_id: tuple[int, ...]
    counts: tuple[int, ...]
    wet_radius: tuple[float, ...]
    critical_radius: tuple[float, ...]
    critical_supersaturation: tuple[float, ...]
    active_ids: tuple[int, ...]
    pending_ids: tuple[int, ...]
    active_count: int
    active_per_kg: float
    up_count: int
    down_count: int
    up_per_kg: float
    down_per_kg: float


@dataclass(frozen=True)
class _History:
    """Last strict radius difference (m), clock and confirmed transitions."""

    distance: float
    time_s: float
    pending: bool = False
    up: int = 0
    down: int = 0

    @property
    def ordinal(self) -> int:
        """Return the last confirmed ordinal, zero before the first event."""
        return self.up + self.down


@dataclass(frozen=True)
class EventState:
    """Detached continuation in ascending occupied class ID order.

    Resume with exactly the same clock, represented counts, dry air mass
    (kg), radii (m), κ and temperature (K). A pending equality occurred at
    time_s. A zero history distance means the trace began at equality.
    """

    cell_id: int
    time_s: float
    class_id: tuple[int, ...]
    counts: tuple[int, ...]
    dry_mass: float
    dry: tuple[float, ...]
    kappa: float
    temperature: float
    wet: tuple[float, ...]
    history: tuple[_History, ...]


def _softplus(value: float) -> float:
    """Evaluate log(1 + exp(value)) without overflow."""
    return max(value, 0.0) + log1p(exp(-abs(value)))


def _maximum(
    dry: float, temperature: float, kappa: float
) -> tuple[float, float]:
    """Find the global maximum of the full equilibrium in log water volume.

    Write y = (r/d)³ − 1 and a = Kelvin radius / d. The slope of log E
    changes from positive to negative when H = 3κ(1+y)^(4/3)/(y(y+κ))
    crosses a from above. H' has the sign of −2y² + (κ−6)y − 3κ.
    At high κ both decreasing branches can contain a maximum.
    """
    a = 2 * SIGMA / (RHO_W * RV * temperature) / dry
    log_a, log_k = log(a), log(kappa)

    def slope(x: float) -> float:
        # x = log(y). Factor out y above one to reduce cancellation.
        return (
            log(3.0)
            + (x / 3 if x > 0 else -x)
            + (4 / 3) * log1p(exp(-abs(x)))
            - _softplus(x - log_k)
            - log_a
        )

    # These bounds bracket every decreasing crossing for binary64 κ > 0
    # and representable a in the supported warm parcel radius range.
    branches = [(-1024.0, 1200.0)]
    if kappa > 18 + sqrt(288):
        disc = sqrt(max(0.0, 1 - (36 / kappa) * (1 - 1 / kappa)))
        factor = 1 - 6 / kappa + disc
        branches = [
            (-1024.0, log(6 / factor)),
            (log_k + log(factor / 4), 1200.0),
        ]

    peaks = []
    for left, right in branches:
        if slope(left) > 0 > slope(right):
            root = brentq(slope, left, right, xtol=1e-15)
            ratio = exp(_softplus(root) / 3)
            log_equilibrium = a / ratio - _softplus(log_k - root)
            peaks.append((log_equilibrium, dry * ratio))
    if not peaks:
        raise ValueError("unresolved equilibrium maximum")
    peak, radius = max(peaks)
    if len(peaks) == 2 and peak - min(peaks)[0] <= 8 * ulp(peak):
        raise ValueError("unresolved tie between equilibrium maxima")
    if not dry < radius or not isfinite(radius) or not peak > 0:
        raise ValueError("unrepresentable equilibrium maximum")
    try:
        return radius, expm1(peak)
    except OverflowError as error:
        raise ValueError("unrepresentable critical supersaturation") from error


def _advance(
    old: _History, start: float, end: float, distance: float
) -> tuple[_History, float | None]:
    """Resolve adjacent signs, returning the crossing clock if confirmed."""
    if distance == 0:
        if old.pending:
            raise ValueError("unresolved equality plateau")
        return replace(old, pending=True), None

    active = distance > 0
    current = _History(distance, end, False, old.up, old.down)
    if active == (old.distance > 0):
        if active and old.pending:
            raise ValueError("unresolved touch from above")
        return current, None
    if old.distance == 0:
        raise ValueError("unresolved activation from initial equality")
    if old.pending:
        crossing = start
    else:
        fraction = old.distance / (old.distance - distance)
        crossing = start + fraction * (end - start)
        if not start < crossing < end:
            raise ValueError("unresolved crossing clock")
    if active:
        return replace(current, up=old.up + 1), crossing
    return replace(current, down=old.down + 1), crossing


def _validate(
    time_s, cell_id, class_id, counts, dry_mass, dry, wet, temperature, kappa
) -> None:
    """Require a well-formed occupied row, including the empty case."""
    if (
        not isinstance(cell_id, (int, np.integer))
        or isinstance(cell_id, bool)
        or not all(map(isfinite, (time_s, dry_mass, kappa)))
        or not 273.15 <= temperature <= 308.15
        or dry_mass <= 0
        or kappa <= 0
    ):
        raise ValueError("invalid activation cell or conditions")
    if (
        not isinstance(class_id, np.ndarray)
        or class_id.dtype != np.int64
        or class_id.ndim != 1
        or np.any(class_id[1:] <= class_id[:-1])
    ):
        raise ValueError(
            "expected unique occupied class IDs in ascending order"
        )
    for values in (counts, dry, wet):
        if (
            not isinstance(values, np.ndarray)
            or values.dtype != np.float64
            or values.shape != class_id.shape
            or not np.isfinite(values).all()
        ):
            raise ValueError("invalid activation class arrays")
    if np.any((counts <= 0) | (counts != np.floor(counts))):
        raise ValueError("expected positive integer represented counts")
    if np.any((dry <= 0) | (wet < dry) | (wet > 30e-6)):
        raise ValueError("invalid activation radii")


def _check_previous(old: EventState, row: EventState) -> None:
    """Check the cell binding and exact initial state at a resumed clock."""
    if (
        not isinstance(old, EventState)
        or old.cell_id != row.cell_id
        or old.class_id != row.class_id
        or old.counts != row.counts
        or old.dry_mass != row.dry_mass
        or old.dry != row.dry
        or old.kappa != row.kappa
        or not isinstance(old.history, tuple)
        or len(old.history) != len(row.class_id)
        or not isfinite(old.time_s)
        or old.time_s > row.time_s
    ):
        raise ValueError("invalid event continuation binding or clock")
    if old.time_s == row.time_s and (
        old.temperature != row.temperature or old.wet != row.wet
    ):
        raise ValueError("inconsistent event continuation at resumed clock")


def _transition(
    previous: EventState | None, i: int, time_s: float, distance: float
) -> tuple[_History, float | None]:
    """Initialize, resume exactly at a boundary, or advance a class."""
    if previous is None:
        return _History(distance, time_s, distance == 0), None
    prior = previous.history[i]
    if (
        not isinstance(prior, _History)
        or not isfinite(prior.distance)
        or not isfinite(prior.time_s)
        or not isinstance(prior.pending, bool)
        or not all(type(n) is int and n >= 0 for n in (prior.up, prior.down))
        or prior.up - prior.down not in (0, 1 if prior.distance > 0 else -1)
        or (prior.distance == 0 and (prior.ordinal or not prior.pending))
    ):
        raise ValueError("invalid event continuation history")
    if prior.pending and prior.distance != 0:
        if prior.time_s >= previous.time_s:
            raise ValueError("invalid pending event continuation clock")
    elif prior.time_s != previous.time_s:
        raise ValueError("invalid strict event continuation clock")
    if previous.time_s != time_s:
        return _advance(prior, previous.time_s, time_s, distance)
    if distance != (0.0 if prior.pending else prior.distance):
        raise ValueError("invalid event continuation distance")
    return prior, None


def _specific(count: int, mass: float) -> float:
    """Return a finite represented number per kg dry air."""
    try:
        value = count / mass
    except OverflowError as error:
        raise ValueError("activation count overflow") from error
    if not isfinite(value):
        raise ValueError("activation count overflow")
    return value


def observe(
    previous: EventState | None,
    time_s: float,
    cell_id: int,
    class_id: NDArray[np.int64],
    counts: NDArray[np.float64],
    dry_mass: float,
    dry: NDArray[np.float64],
    wet: NDArray[np.float64],
    temperature: float,
    kappa: float,
) -> tuple[EventState, ActivationSample, tuple[ActivationEvent, ...]]:
    """Sample one accepted cell boundary without modifying caller state.

    Supply ascending occupied class IDs, represented integer counts and
    radii in m as equal-length 1D arrays. The dry air mass (kg) and κ
    remain fixed. Temperature (K) sets the local equilibrium maximum.
    Repeating the exact last sample on continuation emits no events.

    Returns:
        Detached continuation, sampled diagnostics and newly confirmed
        crossings in chronological order, including any resolved equality.

    Raises:
        ValueError: Invalid data, ambiguous transition or unresolved order.
    """
    _validate(
        time_s,
        cell_id,
        class_id,
        counts,
        dry_mass,
        dry,
        wet,
        temperature,
        kappa,
    )
    row = EventState(
        int(cell_id),
        float(time_s),
        tuple(map(int, class_id)),
        tuple(map(int, counts)),
        float(dry_mass),
        tuple(map(float, dry)),
        float(kappa),
        float(temperature),
        tuple(map(float, wet)),
        (),
    )
    if previous is not None:
        _check_previous(previous, row)
    history, events, radii, peaks = [], [], [], []
    active_ids, pending_ids = [], []
    active = up = down = 0
    for i, key in enumerate(row.class_id):
        radius, peak = _maximum(row.dry[i], row.temperature, row.kappa)
        radii.append(radius)
        peaks.append(peak)
        distance = row.wet[i] - radius
        count = row.counts[i]
        if distance > 0:
            active_ids.append(key)
            active += count
        if distance == 0:
            pending_ids.append(key)

        current, crossing = _transition(previous, i, row.time_s, distance)
        if crossing is not None:
            events.append(
                ActivationEvent(
                    row.cell_id,
                    key,
                    "up" if distance > 0 else "down",
                    current.ordinal,
                    crossing,
                    count,
                    _specific(count, row.dry_mass),
                )
            )
        history.append(current)
        up += count * current.up
        down += count * (
            current.down + (current.pending and current.distance > 0)
        )

    events.sort(key=lambda event: event.time_s)
    if any(
        a.time_s == b.time_s for a, b in zip(events, events[1:], strict=False)
    ):
        raise ValueError("unresolved simultaneous activation events")
    sample = ActivationSample(
        row.cell_id,
        row.time_s,
        row.class_id,
        row.counts,
        row.wet,
        tuple(radii),
        tuple(peaks),
        tuple(active_ids),
        tuple(pending_ids),
        active,
        _specific(active, row.dry_mass),
        up,
        down,
        _specific(up, row.dry_mass),
        _specific(down, row.dry_mass),
    )
    return replace(row, history=tuple(history)), sample, tuple(events)
