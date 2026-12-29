"""Channel frequencies in inverse seconds on the native elapsed clock."""

import json
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass, replace
from functools import partial
from sys import float_info

from particula.dynamics.chemistry.binding import BoundMechanism
from particula.dynamics.chemistry.catalog.camx import (
    NO2_PHOTOLYSIS_LOCK,
    NO2_PHOTOLYSIS_MECHANISM,
)
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    _box_gas,
    _box_record,
    _conditions,
    _fields,
    _species_map,
)
from particula.dynamics.chemistry.catalog.gas_forcing import (
    _interpolate,
    _series,
    _time_axis,
    _valid_origin,
)
from particula.dynamics.chemistry.catalog.inputs import photolysis_inputs
from particula.dynamics.chemistry.catalog.store import _fingerprint
from particula.dynamics.chemistry.mechanism import ReactionMechanism


def _checked_history(bound):
    """Rebuild the pinned channel and layout before caching any stage J."""
    if not bound.catalog_record:
        raise ValueError("photolysis requires a bound catalog record")
    record = json.loads(bound.catalog_record)
    declared = bound.mechanism.to_dict()
    if _fingerprint(declared) != NO2_PHOTOLYSIS_MECHANISM:
        raise ValueError("photolysis requires the reviewed mechanism")
    mechanism = ReactionMechanism.from_dict(declared)
    (reaction,) = mechanism.reactions
    data = record["inputs"]
    temperature, pressure, duration = _conditions(data)
    history = _read_photolysis(data.get("photolysis"), reaction.name, duration)
    gas, _ = _box_gas(data, temperature, pressure)
    requirements = [
        dict(**asdict(item), channels=[reaction.name])
        for item in photolysis_inputs(reaction)
        if item.quantity == "initial concentration"
    ]
    mapping = _species_map(mechanism, {"inputs": requirements}, gas)
    saved = _box_record(
        NO2_PHOTOLYSIS_LOCK, False, mechanism, data, mapping, gas
    )
    expected = replace(
        BoundMechanism.from_gas(mechanism, gas, None),
        catalog_record=saved,
        catalog_channels=(reaction.name,),
    )
    if bound != expected or any(type(i) is not int for i in bound.indices):
        raise ValueError("photolysis binding differs from the locked box")
    return history


@dataclass(frozen=True)
class _Photolysis:
    """One branch-inclusive J history, separate from concentration targets."""

    times: tuple[float, ...]
    values: tuple[float, ...]
    linear: bool

    def __deepcopy__(self, memo):
        """Share the frozen tuples across native cycle copies."""
        return self

    @classmethod
    def from_binding(cls, bound):
        """Compile from the immutable inputs used for CPU restart."""
        return cls.from_history(_checked_history(bound))

    @classmethod
    def from_history(cls, history):
        """Compile a validated channel history for stage interpolation."""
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
            "supply J including branching for the exact channel",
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
