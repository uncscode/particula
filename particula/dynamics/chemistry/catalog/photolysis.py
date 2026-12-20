"""Channel frequencies in inverse seconds on the native elapsed clock."""

import json
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import partial
from sys import float_info

from particula.dynamics.chemistry.catalog.camx import NO2_PHOTOLYSIS_LOCK
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    _fields,
)
from particula.dynamics.chemistry.catalog.gas_forcing import (
    _interpolate,
    _series,
    _time_axis,
    _valid_origin,
)
from particula.dynamics.chemistry.catalog.store import _fingerprint


@dataclass(frozen=True)
class _Photolysis:
    """One branch-inclusive J history, separate from concentration targets."""

    times: tuple[float, ...]
    values: tuple[float, ...]
    linear: bool

    @classmethod
    def from_binding(cls, bound):
        """Compile from the immutable inputs used for CPU restart."""
        if not bound.catalog_record:
            raise ValueError("photolysis requires a bound catalog record")
        record = json.loads(bound.catalog_record)
        (reaction,) = bound.mechanism.reactions
        if (
            record["selection_sha256"] != NO2_PHOTOLYSIS_LOCK
            or record["mechanism_sha256"]
            != _fingerprint(bound.mechanism.to_dict())
            or bound.catalog_channels != (reaction.name,)
        ):
            raise ValueError("photolysis requires the reviewed selection")
        inputs = record["inputs"]
        history = _read_photolysis(
            inputs["photolysis"], reaction.name, inputs["duration_s"]
        )
        series = history["series"]
        return cls(
            history["times_s"],
            tuple(series["values"]),
            series["interpolation"] == "linear",
        )

    def segments(self, start, stop):
        """Clip at knots before switching to local solver offsets in seconds."""
        first = bisect_right(self.times, start) - 1
        last = bisect_left(self.times, stop)
        for i in range(first, last):
            left, right = self.times[i : i + 2]
            begin, end = max(start, left), min(stop, right)
            a = b = self.values[i]
            if self.linear:
                a, b = self.values[i : i + 2]
                a, b = (
                    _frequency(a, b, begin, left, right),
                    _frequency(a, b, end, left, right),
                )
            # For previous interpolation even stage four sees the incoming
            # limit. A new solver at the knot discards the old derivative.
            span = end - begin
            yield span, None, partial(_frequency, a, b, start=0.0, end=span)


def _frequency(a, b, time, start, end):
    value = _interpolate(a, b, time, start, end)
    if not value and start < time < end and (a or b):
        raise IncompatibleBoxInputError("photolysis", "positive J underflows")
    return value


def _read_photolysis(data, channel, duration):
    """Validate one complete series and detach its replayable source data."""
    _fields(
        data,
        "photolysis",
        (
            "format",
            "channel",
            "branching_included",
            "units",
            "times_s",
            "series",
        ),
        optional=("origin_utc",),
    )
    if data["format"] != "particula.photolysis/1":
        raise IncompatibleBoxInputError(
            "format", "expected particula.photolysis/1"
        )
    if data["channel"] != channel or data["branching_included"] is not True:
        raise IncompatibleBoxInputError(
            "photolysis",
            "supply J including branching for the exact locked channel",
        )
    if data["units"] != "1/s":
        raise IncompatibleBoxInputError("photolysis.units", "expected J in 1/s")
    if "origin_utc" in data and not _valid_origin(data["origin_utc"]):
        raise IncompatibleBoxInputError(
            "origin_utc", "use YYYY-MM-DDTHH:MM:SSZ"
        )
    times, longest = _time_axis(data, duration)
    row = _series(data["series"], times, longest, "photolysis.series", None)
    if any(0 < value < float_info.min for value in row["values"]):
        raise IncompatibleBoxInputError(
            "photolysis", "positive J must be normal"
        )
    return dict(data, times_s=times, series=row)
