"""Read local ARM NetCDF aerosol observations into measurement products."""

import hashlib
import os
import re
import warnings
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
from scipy.constants import torr, zero_Celsius
from scipy.io import netcdf_file

from particula.citations._collection import mark
from particula.data.measurement import Measurement, measurement
from particula.data.profile import digest
from particula.data.reader import ISSUE_SCHEMA
from particula.instruments._arm_netcdf import _decoded, _file_times, _text
from particula.instruments.arm_aerosol_catalog import (
    ARM_AEROSOL_INSTRUMENTS,
    ArmAerosolInstrument,
    Channel,
)

_PROFILES = {item.stream: item for item in ARM_AEROSOL_INSTRUMENTS}
_ACSM_STREAMS = {"aosacsm.b1", "aosacsmtofspec.b1"}
_SP2_STREAM = "aossp2bc60s.b1"
_POPS_STREAM = "microaospops1m.b1"
_MEASUREMENTS = {
    "aoscpcf.b1": "instrument.cpc",
    "aoscpcuf.b1": "instrument.cpc",
    "aosccn1col.b1": "instrument.ccn",
    "aosccn2cola.b1": "instrument.ccn",
    "aosccn2colb.b1": "instrument.ccn",
    "aossmps.b1": "instrument.smps",
    "aosnanosmps.b1": "instrument.smps",
    "aosaps.b1": "instrument.aps",
    "aosuhsas.b1": "instrument.uhsas",
    "aafpcasp.b1": "instrument.pcasp",
    _SP2_STREAM: "instrument.arm.sp2",
    "aaffims.b1": "instrument.arm.fims.normalization",
}
# Output unit, scale and offset after unpacking. Equal triples are aliases.
_UNITS = {
    "m-3": ("1/m^3", 1.0, 0.0),
    "1/cm^3": ("1/m^3", 1e6, 0.0),
    "ug/m^3": ("kg/m^3", 1e-9, 0.0),
    "ng/m^3": ("kg/m^3", 1e-12, 0.0),
    "ng m-3": ("kg/m^3", 1e-12, 0.0),
    "1/Mm": ("1/m", 1e-6, 0.0),
    "Mm-1": ("1/m", 1e-6, 0.0),
    "%": ("1", 0.01, 0.0),
    "nm": ("m", 1e-9, 0.0),
    "s": ("s", 1.0, 0.0),
    "L/min": ("m^3/s", 1e-3 / 60, 0.0),
    "liter/min": ("m^3/s", 1e-3 / 60, 0.0),
    "count": ("count", 1.0, 0.0),
    "unitless": ("1", 1.0, 0.0),
    "1": ("1", 1.0, 0.0),
    "Pa": ("Pa", 1.0, 0.0),
    "hPa": ("Pa", 100.0, 0.0),
    "torr": ("Pa", torr, 0.0),
    "K": ("K", 1.0, 0.0),
    "degC": ("K", 1.0, zero_Celsius),
}
_LENGTH = {"nm": 1e-9, "um": 1e-6, "m": 1.0}


@contextmanager
def _open(path):
    with path.open("rb") as f:
        signature = f.read(4)
    if signature in (b"CDF\x01", b"CDF\x02"):
        with netcdf_file(path, mmap=False) as dataset:
            yield dataset
    else:
        try:
            from netCDF4 import Dataset
        except ImportError:
            raise ImportError(
                "Install netCDF4 to read NetCDF-4 or CDF-5 aerosol files."
            ) from None
        with Dataset(path) as dataset:
            dataset.set_auto_maskandscale(False)
            yield dataset


def _stream(dataset, path, requested):
    declared = _text(
        getattr(dataset, "datastream", getattr(dataset, "zeb_platform", ""))
    )
    archive = ".".join(path.name.split(".")[:2])
    name = declared or archive
    match = re.fullmatch(
        r"[a-z0-9]{3}([a-z0-9]+)[A-Z]+[0-9]+\.([a-z][0-9])", name
    )
    identified = ".".join(match.groups()) if match else name
    if declared and not match and hasattr(dataset, "data_level"):
        # Some campaign files report site + class and a separate level.
        candidate = declared[3:] + "." + _text(dataset.data_level)
        if candidate in _PROFILES:
            identified = candidate
    if (
        requested
        and (match or declared or identified in _PROFILES)
        and identified != requested
    ):
        raise ValueError(f"Requested {requested} but the file contains {name}")
    key = requested or identified
    if key not in _PROFILES:
        raise ValueError(f"Unsupported ARM aerosol datastream: {key}")
    return name, _PROFILES[key]


def _select_pops_calibration(instrument, variables, profile, requested):
    """Pair one POPS spectrum with its grid and retain ARM's source text."""
    if instrument.stream != _POPS_STREAM:
        if requested is not None:
            raise ValueError(f"pops_calibration requires {_POPS_STREAM}")
        return instrument

    calibration = "psl" if requested is None else requested
    if calibration not in ("psl", "ammonium_sulfate"):
        raise ValueError("pops_calibration must be 'psl' or 'ammonium_sulfate'")

    spectrum, total = instrument.channels
    if calibration == "ammonium_sulfate":
        spectrum = replace(spectrum, variable="dN_dlogDp_AS")
        instrument = replace(
            instrument, axis="diameter_optical_AS", channels=(spectrum, total)
        )

    axis = instrument.axis
    for name in (spectrum.variable, axis):
        if name not in variables or not hasattr(variables[name], "units"):
            raise ValueError(
                f"Missing {name} or its units for POPS {calibration}"
            )
    bounds = _text(getattr(variables[axis], "bounds", ""))
    if (
        calibration == "ammonium_sulfate"
        and bounds != "diameter_optical_bounds_AS"
    ):
        raise ValueError(
            f"Expected {axis} to reference diameter_optical_bounds_AS"
        )
    if bounds not in variables:
        raise ValueError(f"Missing bounds for {axis}: {bounds!r}")

    profile["pops_calibration"] = {
        "material": calibration,
        "source": {
            key: _attribute_value(variables[key].calibration)
            for key in (spectrum.variable, axis, bounds)
            if hasattr(variables[key], "calibration")
        },
    }
    return instrument


def _sp2_grid(variables):
    """Keep ARM's size limits without inventing a diameter or median."""
    axis = variables.get("bin")
    name = _text(getattr(axis, "bounds", "bin_bounds"))
    bounds = variables.get(name)
    if (
        bounds is None
        or bounds.dimensions != ("bin", "bound")
        or bounds.shape[1] != 2
    ):
        raise ValueError(f"Expected two SP2 limits per bin in {name}")
    unit = _text(getattr(axis, "units", getattr(bounds, "units", "")))
    if unit not in _LENGTH or _text(getattr(bounds, "units", unit)) != unit:
        raise ValueError("Unexpected SP2 bin units")
    definition = {"name": "bin", "source_unit": unit, "output_unit": "m"}
    coordinates = {}
    if axis is not None:
        if axis.dimensions != ("bin",):
            raise ValueError("Unexpected SP2 bin dimensions")
        coordinates["bin"] = (_decoded(axis) * _LENGTH[unit]).tolist()
        if hasattr(axis, "long_name"):
            definition["long_name"] = _attribute_value(axis.long_name)
    grid = {
        "axes": [definition],
        "coordinates": coordinates,
        "bounds_m": (_decoded(bounds) * _LENGTH[unit]).tolist(),
        "source_coordinate": "bin" if axis is not None else None,
        "source_bounds": name,
    }
    if hasattr(bounds, "long_name"):
        grid["bounds_long_name"] = _attribute_value(bounds.long_name)
    return definition, grid


def _grid(variables, instrument):
    if instrument.stream == _SP2_STREAM:
        return _sp2_grid(variables)
    name = instrument.axis
    axis = variables[name]
    unit = _text(axis.units)
    bounds_name = _text(axis.bounds)
    bounds = variables[bounds_name]
    if (
        axis.dimensions != (name,)
        or bounds.dimensions != (name, "bound")
        or unit not in _LENGTH
        or _text(getattr(bounds, "units", unit)) != unit
    ):
        raise ValueError(f"Unexpected diameter units or dimensions for {name}")
    definition = {
        "name": "diameter",
        "basis": instrument.basis,
        "source_unit": unit,
        "output_unit": "m",
    }
    grid = {
        "axes": [definition],
        "coordinates": {"diameter": (_decoded(axis) * _LENGTH[unit]).tolist()},
        "bounds_m": (_decoded(bounds) * _LENGTH[unit]).tolist(),
        "source_coordinate": name,
        "source_bounds": bounds_name,
    }
    return definition, grid


def _channel_slice(channel, instrument, variables):
    if channel.is_spectrum:
        return ("time", instrument.axis), slice(None)
    if channel.variable == "equivalent_black_carbon":
        wavelength = variables["wavelength"]
        if (
            wavelength.dimensions != ("wavelength",)
            or _text(wavelength.units) != "nm"
        ):
            raise ValueError("Expected a wavelength axis in nm")
        indices = np.flatnonzero(_decoded(wavelength) == 880)
        if len(indices) != 1:
            raise ValueError(
                "Expected one 880 nm equivalent black carbon channel"
            )
        return ("time", "wavelength"), (slice(None), int(indices[0]))
    return ("time",), slice(None)


def _column(name, array, dtype):
    if array.ndim == 1:
        return pl.Series(name, array, nan_to_null=True).cast(dtype)
    # Build the fixed-size series from a flat nullable column without expanding
    # millions of individual values into Python objects.
    flat = pl.Series(name, array.ravel(), nan_to_null=True).cast(dtype)
    return flat.reshape((array.shape[0], array.shape[1]))


def _quality_flags(variables, name, dims, index):
    """Read one QC code per observation or a separate code per channel."""
    if name not in variables:
        raise ValueError(f"Missing required quality flag {name}")
    var = variables[name]
    if var.dimensions == dims:
        return _decoded(var, index)
    if var.dimensions == ("time",):
        return _decoded(var)
    raise ValueError(f"Unexpected dimensions for {name}")


def _attribute_value(value):
    """Convert classic and NetCDF-4 attributes to portable manifest values."""
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()
    if isinstance(value, list):
        return [_attribute_value(item) for item in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def _acsm_context(dataset, stream, columns, context):
    """Keep efficiencies and both time cell edges attached to each scan."""
    variables = dataset.variables
    for name, variable in variables.items():
        if name != "CE" and not (
            stream == "aosacsm.b1" and name.startswith("RIE_")
        ):
            continue
        unit = _text(variable.units) if hasattr(variable, "units") else None
        if variable.dimensions != ("time",) or unit not in (
            "1",
            "unitless",
            None,
        ):
            raise ValueError(f"Unexpected units or dimensions for {name}")
        values, flags = _screened_values(
            variables, name, variable.dimensions, slice(None)
        )
        columns.update(flags)
        columns[name] = _column(name, values, pl.Float64)
        context[name] = {
            "long_name": _text(getattr(variable, "long_name", name)),
            "source_unit": unit,
            "qc_variable": next(iter(flags), None),
        }

    # Both ACSM definitions timestamp the preceding interval. Its duration
    # cannot be inferred from the spacing between surviving observations.
    timing = {"timestamp": "end"}
    keys = (
        dataset.ncattrs()
        if hasattr(dataset, "ncattrs")
        else dataset._attributes
    )
    for key in keys:
        if key.startswith("averaging_interval"):
            timing[key] = _attribute_value(getattr(dataset, key))
    return _time_bounds(variables, columns, context, timing)


def _time_bounds(variables, columns, context, timing):
    """Keep source interval edges and units without moving scan timestamps."""
    time = variables["time"]
    name = _text(getattr(time, "bounds", "time_bounds"))
    if name not in variables:
        return timing
    bounds = variables[name]
    if (
        len(bounds.dimensions) != 2
        or bounds.dimensions[0] != "time"
        or bounds.shape[1] != 2
    ):
        raise ValueError(f"Expected two bounds per scan in {name}")
    if hasattr(bounds, "bound_offsets"):
        timing["bound_offsets"] = _attribute_value(bounds.bound_offsets)
    # ARM bounds normally inherit the coordinate's seconds-since epoch.
    unit = _text(getattr(bounds, "units", time.units))
    edges = _decoded(bounds)
    for index, key in enumerate(("time_bounds_start", "time_bounds_end")):
        columns[key] = _column(key, edges[:, index], pl.Float64)
        context[key] = {
            "source_variable": name,
            "source_index": index,
            "source_unit": unit,
        }
    return timing


def _acsm_metadata(mass, flag):
    """Keep the file's QC definitions and corresponding stored mass limits."""
    attributes = (
        {name: flag.getncattr(name) for name in flag.ncattrs()}
        if hasattr(flag, "ncattrs")
        else flag._attributes
    )
    return {
        "qc_attributes": {
            key: _attribute_value(value) for key, value in attributes.items()
        },
        "source_limits": {
            key: _attribute_value(getattr(mass, key))
            for key in (
                "_FillValue",
                "missing_value",
                "valid_min",
                "valid_max",
                "valid_range",
                "scale_factor",
                "add_offset",
            )
            if hasattr(mass, key)
        },
    }


def _indeterminate_bits(attributes):
    """ARM numbers the bits of an ACSM integer flag from one."""
    if attributes.get("flag_method", "bit") != "bit":
        return 0
    return sum(
        1 << (bit - 1)
        for bit in range(1, 33)
        if attributes.get(f"bit_{bit}_assessment") == "Indeterminate"
    )


def _screened_values(
    variables, name, dims, index, *, require_qc=False, allowed_bits=0
):
    """Mask a field using its own QC and retain the source codes."""
    values = _decoded(variables[name], index)
    qc_name = f"qc_{name}"
    if not require_qc and qc_name not in variables:
        return values, {}
    qc = _quality_flags(variables, qc_name, dims, index)
    bad = qc != 0
    if allowed_bits:
        # Compare the full code with its allowed subset. Missing, negative
        # and fractional codes cannot match a nonnegative integer subset.
        codes = np.where((qc >= 0) & (qc <= allowed_bits), qc, 0)
        bad = qc != (codes.astype(np.int64) & allowed_bits)
    if bad.ndim < values.ndim:
        bad = bad[:, None]
    return np.where(bad, np.nan, values), {
        qc_name: _column(qc_name, qc, pl.Int64)
    }


def _instrument_context(dataset, profile, columns, context):
    """Keep instrument-specific timing, calibration and spot geometry."""
    stream = profile["id"]
    variables = dataset.variables
    if (
        stream in ("aospsap3w.b1", "aostaprgb.b1")
        and "spot_size_area" in variables
    ):
        profile["spot_size_area"] = _spot_area(
            variables["spot_size_area"], stream
        )
        return
    if stream in _ACSM_STREAMS:
        profile["averaging"] = _acsm_context(dataset, stream, columns, context)
        return
    if stream != _SP2_STREAM:
        return
    profile["sp2_calibration"] = {
        key: _attribute_value(getattr(dataset, key))
        for key in ("Calibration", "cal_values")
        if hasattr(dataset, key)
    }
    profile["averaging"] = _time_bounds(
        variables,
        columns,
        context,
        {"time_unit": _text(variables["time"].units)},
    )


def _select_sp2(instrument, dod_version, variables):
    """Select the available SP2 channels and their revision-specific QC."""
    revision = dod_version.removeprefix("aossp2bc60s-b1-")
    mass, counts = instrument.channels
    if revision in ("1.0", "1.1"):
        mass = replace(mass, qc=False)
        counts = replace(counts, qc=False)
        if revision == "1.0":
            if mass.variable not in variables and "SP2_rBC_conc" in variables:
                mass = replace(mass, variable="SP2_rBC_conc")
            if counts.variable not in variables and "SP2_cnts" in variables:
                counts = replace(counts, variable="SP2_cnts")
    if counts.variable not in variables:
        return replace(instrument, channels=(mass,), axis="")
    qc = variables.get("qc_" + counts.variable)
    if qc is not None and qc.dimensions != ("time", "bin"):
        raise ValueError(f"Expected per-bin QC for {counts.variable}")
    return replace(instrument, channels=(mass, counts))


def _read_channel(
    variables,
    instrument: ArmAerosolInstrument,
    channel: Channel,
    grid,
    *,
    keep_indeterminate,
):
    name = channel.variable
    if name not in variables:
        raise ValueError(f"Missing {name} in {instrument.stream} product")
    v = variables[name]
    dims, index = _channel_slice(channel, instrument, variables)
    unit = _text(getattr(v, "units", ""))
    if v.dimensions != dims or _UNITS.get(unit) != _UNITS[channel.unit]:
        raise ValueError(
            f"Unexpected units or dimensions for {name}: {unit}, {v.dimensions}"
        )
    target, factor, offset = _UNITS[unit]
    qc_name = f"qc_{name}"
    metadata = {}
    allowed_bits = 0
    if instrument.stream in _ACSM_STREAMS and qc_name in variables:
        metadata = _acsm_metadata(v, variables[qc_name])
        if keep_indeterminate:
            allowed_bits = _indeterminate_bits(metadata["qc_attributes"])
    values, columns = _screened_values(
        variables,
        name,
        dims,
        index,
        require_qc=channel.qc,
        allowed_bits=allowed_bits,
    )
    values *= factor
    if offset:
        values += offset
    quantity = channel.quantity
    if quantity == "number_per_bin" and instrument.stream != _SP2_STREAM:
        quantity = "number_per_log10_diameter"
        bounds = np.asarray(grid["bounds_m"])
        if np.any(bounds[:, 0] <= 0) or np.any(bounds[:, 1] <= bounds[:, 0]):
            raise ValueError("Invalid bin bounds for concentration conversion")
        values = values / np.log10(bounds[:, 1] / bounds[:, 0])
    columns[name] = _column(name, values, pl.Float64)
    field = {
        "name": name,
        "quantity": quantity,
        "source_unit": unit,
        "output_unit": target,
        "dtype": "float64",
        "qc_variable": qc_name if qc_name in columns else None,
        **metadata,
    }
    if qc_name in columns:
        field["qc_per_bin"] = isinstance(columns[qc_name].dtype, pl.Array)
    if name == "equivalent_black_carbon":
        field["wavelength_nm"] = 880
    field.update(_channel_metadata(v, channel))
    return field, columns


def _flag_metadata(variable):
    """Keep the source codes paired with their instrument-specific meanings."""
    metadata = {}
    if hasattr(variable, "flag_meanings"):
        metadata["flag_meanings"] = _text(variable.flag_meanings)
    if hasattr(variable, "flag_values"):
        # Classic NetCDF returns text attributes as bytes, which JSON rejects.
        values = np.atleast_1d(variable.flag_values).tolist()
        metadata["flag_values"] = [
            _text(value) if isinstance(value, bytes) else value
            for value in values
        ]
    return metadata


def _channel_metadata(variable, channel):
    """Keep source wavelengths, reference conditions and instrument states."""
    metadata = _flag_metadata(variable)
    if channel.variable == "sample_flow_rate":
        metadata.update(
            {
                key: _attribute_value(getattr(variable, key))
                for key in ("flow_type", "reference_conditions")
                if hasattr(variable, key)
            }
        )
    if channel.quantity == "aerosol_optical_depth":
        band = channel.variable.removeprefix("aod_")
        metadata["nominal_wavelength_nm"] = int(band)
        metadata["wavelength_variable"] = f"wavelength_{band}"
    if channel.quantity in (
        "extinction_coefficient",
        "scattering_coefficient",
        "hemispheric_backscattering_coefficient",
    ):
        for key in ("comment_conditions", "density_correction_comment"):
            if hasattr(variable, key):
                metadata[key] = _attribute_value(getattr(variable, key))
    if channel.optional and hasattr(variable, "long_name"):
        metadata["long_name"] = _attribute_value(variable.long_name)
    if channel.variable == "density_correction_factor" and hasattr(
        variable, "correction_equation"
    ):
        # The source equation uses hPa and degrees Celsius, before conversion.
        metadata["correction_equation"] = _attribute_value(
            variable.correction_equation
        )
    if hasattr(variable, "measured_wavelength"):
        metadata["measured_wavelength"] = _text(variable.measured_wavelength)
    return metadata


def _spot_area(variable, stream):
    """Decode the file-wide filter spot area once, outside the scan schema."""
    if variable.dimensions != ():
        raise ValueError("Expected scalar spot_size_area")
    unit = _text(getattr(variable, "units", ""))
    area: dict = {"source_unit": unit, "output_unit": "m^2", "value": None}
    if stream == "aostaprgb.b1" and unit == "m":
        # The TAP 1.1 definition gives a length. Keep the other observations.
        warnings.warn(
            "Ignoring TAP spot_size_area: 'm' is not an area unit",
            stacklevel=4,
        )
        return area
    factors = {"mm^2": 1e-6, "m^2": 1.0}
    if unit not in factors:
        raise ValueError(f"Unexpected units for spot_size_area: {unit!r}")
    value = _decoded(variable, ()).item()
    if np.isfinite(value):
        if value <= 0:
            raise ValueError("Expected positive spot_size_area")
        area["value"] = value * factors[unit]
    return area


def _profile(stream, keep_indeterminate):
    """Include stream-specific screening in the measurement identity."""
    if not isinstance(keep_indeterminate, bool):
        raise TypeError("keep_indeterminate must be a boolean")
    profile = {"id": stream, "fields": []}
    if stream in _ACSM_STREAMS:
        profile["keep_indeterminate"] = keep_indeterminate
    elif keep_indeterminate:
        raise ValueError("keep_indeterminate requires an ACSM stream")
    if stream == "csphotaodfiltqav3.a1":
        profile["screening_level"] = "AERONET V3 Level 2.0"
    return profile


def read_arm_aerosol(
    path: str | Path,
    *,
    stream: str | None = None,
    keep_indeterminate: bool = False,
    pops_calibration: str | None = None,
) -> Measurement:
    """Process one local NetCDF file from a supported ARM aerosol stream.

    Source fill values, invalid ranges and missing QC become null per
    channel. By default any nonzero QC code also masks the observation.

    Args:
        path: Local file to read into memory.
        stream: Catalog ID for a renamed file without a datastream identifier.
        keep_indeterminate: For ACSM species only, retain a flagged reading
            if its QC variable assesses every set bit as Indeterminate.
        pops_calibration: For microaospops1m.b1 only, select "psl" (default)
            or "ammonium_sulfate". Each uses its own optical diameter bounds.
            The selected source calibration attributes remain in the profile.

    Raises:
        ValueError: The requested calibration is invalid or unavailable,
            or a supplied channel has unexpected dimensions or units.

    Warns:
        UserWarning: TAP spot area labeled in metres is left null.

    Returns:
        Measurement with UTC scans, source QC codes, file SHA-256 and
        measured diameter bounds where applicable. ACSM mass concentrations
        are in kg/m³ with ARM's collection efficiency already applied.
        ACSM timestamps mark interval ends. Supplied efficiencies and time
        bounds remain beside each scan, with averaging and QC metadata
        in the profile. SP2 retains reported number per bin (m⁻³), size
        limits (m), calibration attributes and time bounds when supplied.
        CAPS extinction, nephelometer total scattering and optional
        hemispheric backscattering (m⁻¹) retain their reported reference
        conditions. Optional pressure (Pa), temperature (K) and
        density factors are screened separately. No density correction is
        applied. CAPS ambient temperature is measured near the instrument.
        PSAP and TAP scans retain optional flow (m³/s) and filter IDs.
        The profile holds the reported flow reference conditions and
        scalar spot area (m²). No dilution or absorption correction is applied.
    """
    path = Path(path)
    with path.open("rb") as f:
        original = os.fstat(f.fileno())
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    with _open(path) as dataset:
        name, instrument = _stream(dataset, path, stream)
        profile = _profile(instrument.stream, keep_indeterminate)
        variables = dataset.variables
        instrument = _select_pops_calibration(
            instrument, variables, profile, pops_calibration
        )
        times = _file_times(variables["time"])
        n = len(times)
        scans = pl.DataFrame({"scan_id": np.arange(n, dtype=np.uint64)})
        columns: dict[str, pl.Series | pl.Expr] = {
            "time_utc": pl.Series(times).dt.replace_time_zone("UTC"),
            "repaired": pl.lit(False),
            "source_line_start": pl.lit(None, dtype=pl.UInt64),
            "source_line_end": pl.lit(None, dtype=pl.UInt64),
        }
        dod_version = _text(getattr(dataset, "dod_version", ""))
        if instrument.stream == _SP2_STREAM:
            instrument = _select_sp2(instrument, dod_version, variables)
        grid = {}
        grids = {}
        if instrument.axis:
            axis, grid = _grid(variables, instrument)
            grid_id = digest(grid)
            grids[grid_id] = grid
            columns["grid_id"] = pl.lit(grid_id)
        channels = (
            ch
            for ch in instrument.channels
            if not ch.optional or ch.variable in variables
        )
        for channel in channels:
            field, data = _read_channel(
                variables,
                instrument,
                channel,
                grid,
                keep_indeterminate=keep_indeterminate,
            )
            columns.update(data)
            if channel.is_spectrum:
                profile["spectrum"] = {
                    **field,
                    "axis": axis,
                    "source_quantity": channel.quantity,
                }
            else:
                profile["fields"].append(field)
        context = {}
        parser_version = "arm-aerosol-2"
        for key in (
            "impactor_state",
            "impactor_setting",
            "stack_purge_state",
            "cloud_flag",
            "data_flag",
            "instrument_status",
            "status_pump",
            "temp_unstable",
        ):
            if (
                key not in columns
                and key in variables
                and variables[key].dimensions == ("time",)
            ):
                v = variables[key]
                values, flags = _screened_values(
                    variables, key, v.dimensions, slice(None)
                )
                columns.update(flags)
                columns[key] = _column(key, values, pl.Float64)
                context[key] = {
                    "long_name": _text(getattr(v, "long_name", key)),
                    "qc_variable": next(iter(flags), None),
                }
                if key in ("impactor_state", "impactor_setting"):
                    # Context is outside the profile hash used for product IDs.
                    parser_version = "arm-aerosol-3"
                    if hasattr(v, "units"):
                        context[key]["source_unit"] = _text(v.units)
                    context[key].update(_flag_metadata(v))
        _instrument_context(dataset, profile, columns, context)
        manifest = {
            "context_variables": context,
            "source_format": "netcdf",
            "source_name": path.name,
            "source_sha256": checksum,
            "profile_sha256": digest(profile),
            "parser_version": parser_version,
            "profile": profile,
            "datastream": name,
            "dod_version": dod_version,
            "grids": grids,
            "scan_identity": ["source_sha256", "scan_id"],
        }
    current = path.stat()
    if not os.path.samestat(original, current) or (
        original.st_size,
        original.st_mtime_ns,
    ) != (current.st_size, current.st_mtime_ns):
        raise ValueError("Source file changed during measurement import")
    frame = scans.with_columns(**columns)
    result = measurement(
        frame.lazy(), pl.DataFrame(schema=ISSUE_SCHEMA).lazy(), manifest
    )
    _mark_measurement(instrument.stream, profile)
    return result


def _mark_measurement(stream: str, profile: dict) -> None:
    """Distinguish reported spectra from local per-bin normalization."""
    if stream == _POPS_STREAM:
        mark("instrument.pops." + profile["pops_calibration"]["material"])
    elif stream in _MEASUREMENTS:
        mark(_MEASUREMENTS[stream])
    spectrum = profile.get("spectrum", {})
    if spectrum.get("quantity") == "number_per_log10_diameter":
        if spectrum["source_quantity"] == "number_per_bin":
            mark("instrument.normalize")
        else:
            mark("instrument.per_decade")
