"""Decode shared ARM NetCDF numeric fields and observation timestamps."""

import re
from datetime import UTC, datetime

import numpy as np


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


_ALL = slice(None)
_DEFAULT_FILL = {
    "f4": 9.969209968386869e36,
    "f8": 9.969209968386869e36,
    "i1": -127,
    "i2": -32767,
    "i4": -2147483647,
    "i8": -9223372036854775806,
    "u1": 255,
    "u2": 65535,
    "u4": 4294967295,
    "u8": 18446744073709551614,
}


def _decoded(var, index=_ALL):
    """Mask stored fill/range values before applying CF packing once."""
    raw = np.asarray(var[index])
    # Default fill values are defined by the NetCDF external storage type
    # even when no explicit _FillValue attribute was written.
    fill = getattr(var, "_FillValue", _DEFAULT_FILL.get(raw.dtype.str[1:]))
    invalid = ~np.isfinite(raw) | (raw == fill)
    if _text(getattr(var, "_Unsigned", "")).lower() == "true":
        raise ValueError("Unsupported _Unsigned packing in ARM variable")
    if hasattr(var, "missing_value"):
        invalid |= np.isin(raw, var.missing_value)
    if hasattr(var, "valid_range"):
        low, high = var.valid_range
        invalid |= (raw < low) | (raw > high)
    if hasattr(var, "valid_min"):
        invalid |= raw < var.valid_min
    if hasattr(var, "valid_max"):
        invalid |= raw > var.valid_max
    values = raw.astype(float) * getattr(var, "scale_factor", 1) + getattr(
        var, "add_offset", 0
    )
    return np.where(invalid | ~np.isfinite(values), np.nan, values)


def _file_times(variable):
    # ARM classic MET files use CF seconds since a UTC origin; older files
    # spell the offset "0:00". A CF origin without an offset defaults to UTC.
    units = _text(variable.units)
    prefix = "seconds since "
    if not units.lower().startswith(prefix):
        raise ValueError(
            "Expected an ARM time coordinate in seconds since an epoch."
        )
    epoch = re.sub(r" (?:0:00|UTC)$", "+00:00", units[len(prefix) :])
    origin = datetime.fromisoformat(epoch)
    if origin.tzinfo is not None:
        origin = origin.astimezone(UTC).replace(tzinfo=None)
    offsets = _decoded(variable)
    if variable.dimensions != ("time",) or not np.isfinite(offsets).all():
        raise ValueError("Invalid ARM time coordinate.")
    return np.datetime64(origin) + np.rint(offsets * 1e9).astype(
        "timedelta64[ns]"
    )
