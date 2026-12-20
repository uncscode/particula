"""Validated, right-continuous gas targets for native CPU chemistry.

All series share elapsed seconds and the box's absolute concentration units.
Intervals are closed on the left. The incoming RK23 trial uses the left
limit at the far end, including for the fourth (error-estimating) stage.
"""

import json
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from itertools import pairwise
from math import fsum, isfinite
from pathlib import Path
from sys import float_info

import numpy as np

from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    _fields,
    _number,
    _parse_float,
)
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


def _time_axis(data, duration):
    origin = data["origin_utc"]
    if (
        not isinstance(origin, str)
        or datetime.strptime(origin, "%Y-%m-%dT%H:%M:%SZ").isoformat() + "Z"
        != origin
    ):
        raise IncompatibleBoxInputError(
            "origin_utc", "use YYYY-MM-DDTHH:MM:SSZ"
        )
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
    return times, longest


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
    times: list[float]
    values: list[float]
    linear: bool
    mass: float
    scale: float | None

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

    def exposure(self, origin, stop):
        """Integrate the target alone in mol s/m³ from initialization."""
        areas = []
        tiny = Fraction()
        for i, left in enumerate(self.times[:-1]):
            if left >= stop:
                break
            end = min(stop, self.times[i + 1])
            start = max(left, origin)
            if start >= end:
                continue
            a = self.sample(self.value(i, start))[0]
            b = self.sample(self.value(i, end))[0]
            mean = min(a, b) + abs(b - a) / 2
            area = mean * (end - start)
            if mean and area < float_info.min:
                # Several individually unrepresentable areas can add up.
                width = Fraction(end) - Fraction(start)
                tiny += (Fraction(a) + Fraction(b)) * width / 2
            else:
                areas.append(area)
        if tiny:
            areas.append(float(tiny))
        return fsum(areas)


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
    record: dict
    targets: dict[str, _Target]

    def at(self, time, origin):
        """Yield right-continuous amounts and signed baseline shifts."""
        times = self.record["times_s"]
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
        times = self.record["times_s"]
        for i, (left, right) in enumerate(pairwise(times)):
            begin, end = max(left, start), min(right, stop)
            if begin < end:
                endpoints = [
                    (
                        t.index,
                        t.sample(t.value(i, begin))[0],
                        t.sample(t.value(i, end))[0],
                    )
                    for t in self.targets.values()
                ]
                yield end - begin, _stage_targets(endpoints, end - begin)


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
        data, "forcing", ("format", "origin_utc", "times_s", "units", "targets")
    )
    if (
        not isinstance(data["format"], str)
        or data["format"] != "particula.gas-targets/1"
    ):
        raise IncompatibleBoxInputError(
            "format", "expected particula.gas-targets/1"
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
            row["values"],
            row["interpolation"] == "linear",
            mass,
            scale,
        )
    return _Forcing(dict(data, times_s=times, targets=rows), targets)
