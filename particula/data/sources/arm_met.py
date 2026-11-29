"""Convert a quality-screened ARM surface meteorology observation."""

import operator
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from scipy.io import netcdf_file

from particula.gas import EnvironmentData

_UNITS = {"temp_mean": "degC", "atmos_pressure": "kPa", "rh_mean": "%"}


def _observed_value(name, fields, units, missing_values, row, shape):
    if units.get(name) != _UNITS[name]:
        raise ValueError(f"Expected {name} units of {_UNITS[name]}.")
    values = np.ma.asarray(fields[name])
    qc = np.ma.asarray(fields["qc_" + name])
    if values.shape != shape or qc.shape != shape:
        raise ValueError(
            f"Expected one {name} value and QC flag per timestamp."
        )
    if np.ma.is_masked(qc[row]) or qc[row] != 0:
        raise ValueError(f"Rejected {name} quality flag at selected time.")
    if np.ma.is_masked(values[row]):
        raise ValueError(f"Missing {name} at selected time.")
    value = float(values[row])
    if not np.isfinite(value) or value in missing_values.get(name, ()):
        raise ValueError(f"Missing {name} at selected time.")
    return value


def arm_environment_from_fields(
    times_utc: ArrayLike,
    fields: Mapping[str, ArrayLike],
    units: Mapping[str, str],
    when: datetime,
    *,
    missing_values: Mapping[str, Sequence[float]] | None = None,
    other_saturation_ratios: Sequence[float] = (),
    water_index: int | None = None,
) -> EnvironmentData:
    """Construct one box at an exact timezone-aware observation time.

    times_utc is a 1-D datetime64 array interpreted as UTC. Supply temp_mean
    (degC), atmos_pressure (kPa), rh_mean (%) and their three qc_ fields on
    the same axis. Mask or declare raw missing values before conversion.
    Other species' saturation ratios follow model order with water removed.
    """
    if when.utcoffset() is None:
        raise ValueError("Select a timezone-aware observation time.")
    times = np.ma.asarray(times_utc)
    if times.dtype.kind != "M" or times.ndim != 1:
        raise ValueError("times_utc must be a one-dimensional datetime64 axis.")
    selected = np.datetime64(when.astimezone(UTC).replace(tzinfo=None))
    rows = np.flatnonzero(np.ma.filled(times == selected, False))
    if len(rows) != 1:
        raise ValueError(
            "Expected one observation at the exact requested time."
        )
    temp, pressure, rh = (
        _observed_value(
            name, fields, units, missing_values or {}, rows[0], times.shape
        )
        for name in _UNITS
    )
    ratios = list(other_saturation_ratios)
    if water_index is None and ratios:
        raise ValueError("Specify water_index for a multispecies environment.")
    index = 0 if water_index is None else operator.index(water_index)
    if not 0 <= index <= len(ratios):
        raise ValueError("water_index outside the configured species axis.")
    ratios.insert(index, rh / 100)
    return EnvironmentData([temp + 273.15], [pressure * 1000], [ratios])


def _file_times(variable):
    # ARM classic MET files use CF seconds since a UTC origin; older files
    # spell the offset "0:00". A CF origin without an offset defaults to UTC.
    units = variable.units.decode("ascii")
    prefix = "seconds since "
    if not units.startswith(prefix):
        raise ValueError(
            "Expected an ARM time coordinate in seconds since an epoch."
        )
    epoch = re.sub(r" (?:0:00|UTC)$", "+00:00", units[len(prefix) :])
    origin = datetime.fromisoformat(epoch)
    if origin.tzinfo is not None:
        origin = origin.astimezone(UTC).replace(tzinfo=None)
    offsets = variable[:].astype(float)
    invalid = ~np.isfinite(offsets)
    for attr in ("missing_value", "_FillValue"):
        if hasattr(variable, attr):
            invalid |= offsets == getattr(variable, attr)
    if np.any(invalid):
        raise ValueError("Invalid ARM time coordinate.")
    offsets = offsets * getattr(variable, "scale_factor", 1) + getattr(
        variable, "add_offset", 0
    )
    return np.datetime64(origin) + np.rint(offsets * 1e9).astype(
        "timedelta64[ns]"
    )


def read_arm_environment(
    path: str | Path,
    when: datetime,
    *,
    other_saturation_ratios: Sequence[float] = (),
    water_index: int | None = None,
) -> EnvironmentData:
    """Read one exact UTC time from an ARM MET classic NetCDF file.

    Requires a time coordinate in seconds since a reference epoch. Use
    arm_environment_from_fields for arrays decoded by other file readers.
    """
    with netcdf_file(path, mmap=False) as ds:
        v = ds.variables
        times = _file_times(v["time"])
        for name in _UNITS:
            if (
                getattr(v[name], "scale_factor", 1) != 1
                or getattr(v[name], "add_offset", 0) != 0
            ):
                raise ValueError(
                    "Decode packed MET fields before using the array adapter."
                )
        fields = {
            key: v[key][:] for name in _UNITS for key in (name, "qc_" + name)
        }
        units = {name: v[name].units.decode() for name in _UNITS}
        missing = {
            name: [
                getattr(v[name], attr)
                for attr in ("_FillValue", "missing_value")
                if hasattr(v[name], attr)
            ]
            for name in _UNITS
        }
        return arm_environment_from_fields(
            times,
            fields,
            units,
            when,
            missing_values=missing,
            other_saturation_ratios=other_saturation_ratios,
            water_index=water_index,
        )
