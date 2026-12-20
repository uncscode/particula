"""Validated, right-continuous gas targets for native CPU chemistry.

All series share elapsed seconds and the box's absolute concentration units.
Intervals are closed on the left. The incoming RK23 trial uses the left
limit at the far end, including for the fourth (error-estimating) stage.
"""

import json
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from itertools import accumulate, pairwise
from math import isfinite
from pathlib import Path
from sys import float_info
from types import MappingProxyType

import numpy as np

from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    _fields,
    _number,
    _parse_float,
)
from particula.dynamics.chemistry.catalog.store import _json
from particula.dynamics.chemistry.mechanism import _unique
from particula.util.constants import AVOGADRO_NUMBER


def _vector(values, field):
    """Detach real vectors only after checking masks and individual types."""
    if type(values) is np.ndarray:
        if values.ndim != 1 or values.dtype.kind not in "iuf":
            raise IncompatibleBoxInputError(field, "expected a real vector")
        values = values.tolist()
    if not isinstance(values, (list, tuple)):
        raise IncompatibleBoxInputError(field, "expected an unmasked vector")
    return [_number(value, field) for value in values]


def _valid_origin(origin):
    """Check optional provenance without shifting the simulation clock."""
    try:
        stamp = datetime.strptime(origin, "%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return False
    return stamp.isoformat() + "Z" == origin


def _time_axis(data, duration):
    times = _vector(data["times_s"], "times_s")
    if (
        len(times) < 2
        or times[0] != 0
        or (duration is not None and times[-1] != duration)
    ):
        raise IncompatibleBoxInputError(
            "times_s", "must cover exactly zero through duration_s"
        )
    for left, right in pairwise(times):
        if right <= left:
            raise IncompatibleBoxInputError("times_s", "must increase strictly")
    # Compare the shortest round-trip decimals exactly, without subtracting
    # binary floats or relaxing the limit by an absolute or relative epsilon.
    decimal_times = (Fraction(str(t)) for t in times)
    longest = max(b - a for a, b in pairwise(decimal_times))
    return tuple(times), longest


def _series(row, times, longest, name, column):
    _fields(
        row,
        name,
        ("source", "provenance", "interpolation", "max_gap_s", "values", "qc"),
    )
    for key, choices in (
        ("source", ("measurement", "model")),
        ("interpolation", ("linear", "previous")),
    ):
        if not isinstance(row[key], str) or row[key] not in choices:
            raise IncompatibleBoxInputError(
                name, f"choose {key} from {choices}"
            )
    if not isinstance(row["provenance"], str) or not row["provenance"].strip():
        raise IncompatibleBoxInputError(name, "identify the target source")
    gap = _number(row["max_gap_s"], "max_gap_s", positive=True)
    if longest > Fraction(str(gap)):
        raise IncompatibleBoxInputError(name, "interval exceeds max_gap_s")
    values = _vector(row["values"], name)
    flags = _vector(row["qc"], "qc")
    if len(values) != len(times) or len(flags) != len(times) or any(flags):
        raise IncompatibleBoxInputError(
            name, "need a value and QC 0 at every time"
        )
    if column is not None and values[0] != _number(
        column["initial"], f"{name}.initial"
    ):
        raise IncompatibleBoxInputError(name, "target disagrees with initial")
    return dict(row, values=values, qc=flags, max_gap_s=gap)


@dataclass(frozen=True)
class _Target:
    """One series, indexed in bound gas order, in its original units."""

    index: int
    times: tuple[float, ...]
    values: tuple[float, ...]
    linear: bool
    mass: float
    scale: float | None

    prefix: tuple[Fraction, ...] = field(init=False, repr=False)

    def __post_init__(self):
        # Sum the original interval areas exactly. Subtracting rounded
        # prefixes would lose a trace history after a large earlier dose.
        areas = (
            self._area(i, start, end)
            for i, (start, end) in enumerate(pairwise(self.times))
        )
        prefix = tuple(accumulate(areas, initial=Fraction()))
        object.__setattr__(self, "prefix", prefix)

    def native(self, value):
        """Match the box conversion, retaining supplied kg/m³ exactly."""
        density = (
            value if self.scale is None else value * self.scale * self.mass
        )
        return density / self.mass, density

    def change(self, delta):
        """Defer rounding subnormal shifts until each ledger scale is known."""
        molar, density = self.native(delta)
        if not delta or min(abs(molar), abs(density)) >= float_info.min:
            return molar, density
        # The original difference may retain far more precision than either
        # converted concentration. Keep both products exact through scaling.
        if self.scale is None:
            return Fraction(delta) / Fraction(self.mass), Fraction(delta)
        exact = Fraction(delta) * Fraction(self.scale)
        return exact, exact * Fraction(self.mass)

    def sample(self, value):
        """Require a resolved conversion at knots and requested stops."""
        molar, density = self.native(value)
        if not isfinite(molar) or not isfinite(density):
            raise IncompatibleBoxInputError("target", "outside numeric range")
        if value and (molar < float_info.min or density < float_info.min):
            raise IncompatibleBoxInputError(
                "target",
                "positive concentrations require normal mol/m³ and kg/m³",
            )
        return molar, density

    def value(self, i, time):
        """Evaluate inside interval i, using its incoming limit at the end."""
        left = self.values[i]
        if not self.linear or time == self.times[i]:
            return left
        right = self.values[i + 1]
        end = self.times[i + 1]
        if time == end:
            return right
        value = _interpolate(left, right, time, self.times[i], end)
        if not value and (left or right):
            raise IncompatibleBoxInputError(
                "target", "positive interior concentration underflows"
            )
        return value

    def _area(self, i, start, end):
        """Preserve the original trapezoid, including extreme partial areas."""
        a = self.sample(self.value(i, start))[0]
        b = self.sample(self.value(i, end))[0]
        mean = min(a, b) + abs(b - a) / 2
        area = mean * (end - start)
        if mean and (area < float_info.min or not isfinite(area)):
            width = Fraction(end) - Fraction(start)
            return (Fraction(a) + Fraction(b)) * width / 2
        return Fraction(area)

    def exposure(self, origin, stop):
        """Sum full intervals and up to two partial intervals in mol s/m³."""
        if stop == origin:
            return 0.0
        first = bisect_left(self.times, origin)
        last = bisect_right(self.times, stop) - 1
        if first > last:
            return float(self._area(last, origin, stop))
        total = self.prefix[last] - self.prefix[first]
        if origin < self.times[first]:
            total += self._area(first - 1, origin, self.times[first])
        if stop > self.times[last]:
            total += self._area(last, self.times[last], stop)
        return float(total)


def _interpolate(a, b, time, start, end):
    """Measure from the lower concentration's original endpoint."""
    if time == start or a == b:
        return a
    if time == end:
        return b
    # Subtracting two rounded offsets can erase the last part of a ramp.
    distance = time - start if a < b else end - time
    span = end - start
    weight = distance / span
    if weight < float_info.min:
        # A tiny weight times a large concentration can still be normal.
        increment = float(
            Fraction(abs(b - a)) * Fraction(distance) / Fraction(span)
        )
    else:
        increment = abs(b - a) * weight
    result = min(a, b) + increment
    if result > max(a, b):
        # A rounded increment can overshoot even the largest finite endpoint.
        left, right, cut = map(Fraction, (start, end, time))
        return float(
            ((right - cut) * Fraction(a) + (cut - left) * Fraction(b))
            / (right - left)
        )
    return result


@dataclass(frozen=True)
class _Forcing:
    """Immutable input shared by staged CPU cycles and process copies."""

    record: str
    times: tuple[float, ...]
    targets: Mapping[str, _Target]

    def __deepcopy__(self, memo):
        return self

    def at(self, time, origin):
        """Yield right-continuous amounts and signed baseline shifts."""
        times = self.times
        index = bisect_right(times, time) - 1
        initial = bisect_right(times, origin) - 1
        for target in self.targets.values():
            value = target.value(index, time)
            shift = value - target.value(initial, origin)
            yield target.index, target.sample(value), target.change(shift)

    def validate_volume(self, volume):
        """Check every future sample at the actual represented air volume."""
        for name, target in self.targets.items():
            for value in target.values:
                concentration, density = target.sample(value)
                if value and not all(
                    isfinite(x) and x > 0
                    for x in (density * volume, concentration * volume)
                ):
                    raise IncompatibleBoxInputError(
                        name, "target outside numeric range"
                    )

    def segments(self, start, stop):
        """Split at every knot and express stage offsets in local seconds."""
        times = self.times
        first = bisect_right(times, start) - 1
        last = bisect_left(times, stop)
        for i in range(first, last):
            begin, end = max(times[i], start), min(times[i + 1], stop)
            endpoints = [
                (
                    t.index,
                    t.sample(t.value(i, begin))[0],
                    t.sample(t.value(i, end))[0],
                )
                for t in self.targets.values()
            ]
            yield end - begin, _stage_targets(endpoints, end - begin), None


def _stage_targets(endpoints, span):
    def apply(offset, state):
        for index, a, b in endpoints:
            state[index] = _interpolate(a, b, offset, 0.0, span)

    return apply


def _read_forcing(data, bound, names):
    """Validate the entire schedule, including any future continuation."""
    if isinstance(data, (str, Path)):
        data = json.loads(
            Path(data).read_text(encoding="utf-8"),
            object_pairs_hook=_unique,
            parse_float=_parse_float,
        )
    _fields(
        data,
        "forcing",
        ("format", "times_s", "units", "targets"),
        optional=("origin_utc",),
    )
    if (
        not isinstance(data["format"], str)
        or data["format"] != "particula.gas-targets/1"
    ):
        raise IncompatibleBoxInputError(
            "format", "expected particula.gas-targets/1"
        )
    if "origin_utc" in data and not _valid_origin(data["origin_utc"]):
        raise IncompatibleBoxInputError(
            "origin_utc", "use YYYY-MM-DDTHH:MM:SSZ"
        )
    inputs = (
        json.loads(bound.catalog_record)["inputs"]
        if bound.catalog_record
        else None
    )
    units = data["units"]
    if (
        not isinstance(units, str)
        or (inputs is not None and units != inputs["units"])
        or units not in ("mol/m^3", "molecule/cm^3", "kg/m^3")
    ):
        raise IncompatibleBoxInputError(
            "units", "match absolute box concentrations"
        )
    times, longest = _time_axis(data, inputs["duration_s"] if inputs else None)
    scale = {
        "kg/m^3": None,
        "mol/m^3": 1.0,
        "molecule/cm^3": 1e6 / AVOGADRO_NUMBER,
    }[units]
    if not isinstance(data["targets"], dict) or not data["targets"]:
        raise IncompatibleBoxInputError("targets", "supply named gas targets")
    rows = {}
    targets = {}
    for name, spec in data["targets"].items():
        if not isinstance(name, str) or name not in names:
            raise IncompatibleBoxInputError("targets", "expected a bound gas")
        index = names.index(name)
        column = inputs["columns"][bound.indices[index]] if inputs else None
        row = rows[name] = _series(spec, times, longest, name, column)
        mass = bound.molar_masses[index]
        targets[name] = _Target(
            index,
            times,
            tuple(row["values"]),
            row["interpolation"] == "linear",
            mass,
            scale,
        )
    record = _json(dict(data, times_s=times, targets=rows))
    return _Forcing(record, times, MappingProxyType(targets))
