"""Windowed aerosol retrievals, lidar layers and airborne profiles."""

import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from particula.data.sources.earthdata_catalog import (
    EarthdataAerosolProduct,
    aerosol_products,
)
from particula.instruments._earthdata_profiles import (
    _ATOM_TRAJECTORY,
    _PROFILES,
)


@dataclass(frozen=True)
class EarthdataVariable:
    """A masked array with its named axes, units and source attributes."""

    values: np.ma.MaskedArray
    dimensions: tuple[str, ...]
    units: str | None
    attributes: dict


@dataclass(frozen=True)
class EarthdataArrayProduct:
    """Science fields, colocated coordinates, QA and source metadata."""

    product: EarthdataAerosolProduct
    source: Path
    fields: dict[str, EarthdataVariable]
    metadata: dict
    window: dict[str, slice]


def _dimensions(product, field, names):
    """Map native names to axes shared by science and QA fields."""
    # NetCDF synthesizes unrelated names for equal HDF5 axes in CPL groups.
    if product.startswith("FIREXAQ_"):
        if field.startswith("metadata_parameters"):
            return ()
        if len(names) == 1:
            return ("profile",)
        if field.startswith("geolocation/") or field.endswith("Julian_Day"):
            return ("profile", "first_middle_last")
        return ("profile", "layer")
    # CALIOP L3 uses different names for a midpoint coordinate and its axis.
    aliases = {
        "LatGrid": "Latitude",
        "LonGrid": "Longitude",
        "AltGrid": "Altitude",
    }
    return tuple(aliases.get(name, name) for name in names)


@contextmanager
def _dataset(path: Path) -> Iterator[tuple]:
    """Open HDF4 or NetCDF by signature and release the file on exit."""
    with path.open("rb") as stream:
        hdf4 = stream.read(4) == bytes.fromhex("0e031301")
    if hdf4:
        from pyhdf.SD import SD, SDC

        handle = SD(str(path), SDC.READ)
        try:
            yield handle, handle.attributes(), True
        finally:
            handle.end()
    else:
        from netCDF4 import Dataset

        with Dataset(path) as dataset:
            yield (
                dataset,
                {k: dataset.getncattr(k) for k in dataset.ncattrs()},
                False,
            )


@contextmanager
def _field(handle, path, hdf4):
    """Expose a variable with ordered axes, shape and packed attributes."""
    if hdf4:
        var = handle.select(path)
        try:
            dims = var.dimensions(full=1)
            names = sorted(dims, key=lambda key: dims[key][1])
            yield (
                var,
                names,
                tuple(dims[key][0] for key in names),
                var.attributes(),
            )
        finally:
            var.endaccess()
    else:
        var = handle[path]
        yield (
            var,
            var.dimensions,
            var.shape,
            {k: var.getncattr(k) for k in var.ncattrs()},
        )


def _identity(path, metadata):
    """Match granule identity and version metadata to a product profile."""
    # Trust an embedded local granule ID first, including on renamed downloads.
    names = [
        str(metadata[key]).split("/")[-1]
        for key in ("LocalGranuleID", "Local_granule_id", "product_name")
        if key in metadata and str(metadata[key]).strip()
    ]
    for key in ("CoreMetadata.0", "coremetadata"):
        match = re.search(
            r'OBJECT\s*=\s*LOCALGRANULEID\b.*?VALUE\s*=\s*"([^"]+)"',
            str(metadata.get(key, "")),
            re.S | re.I,
        )
        if match:
            names.append(match[1])
    for name in names or [path.name]:
        for short, profile in (
            *_PROFILES.items(),
            ("ATom_Aerosol_Properties_V2_2111", _ATOM_TRAJECTORY),
        ):
            if fnmatchcase(name, profile.filename):
                if short.startswith("ATom_") and "Version 2.2" not in str(
                    metadata.get("title", "")
                ):
                    raise ValueError(
                        "Expected ATom aerosol synthesis version 2.2."
                    )
                if metadata.get("ShortName", short) != short:
                    raise ValueError(
                        "Granule name and collection short name disagree."
                    )
                return short, profile
    raise ValueError("Unknown Earthdata array product or archive revision.")


def _mask_values(data, attrs):
    """Mask nonfinite values, fill codes and out-of-range packed samples."""
    mask = np.zeros(data.shape, dtype=bool)
    if data.dtype.kind == "f":
        mask |= ~np.isfinite(data)
    for key in ("_FillValue", "missing_value"):
        if key in attrs:
            mask |= np.isin(data, np.atleast_1d(attrs[key]))
    if "valid_range" in attrs:
        limits = np.asarray(attrs["valid_range"]).ravel()
        if len(limits) == 2:
            mask |= (data < limits[0]) | (data > limits[1])
    for key in ("valid_min", "valid_max"):
        if key in attrs:
            mask |= (
                data < attrs[key] if key == "valid_min" else data > attrs[key]
            )
    return np.ma.array(data, mask=mask)


def _decode(raw, attrs, hdf4, name):
    """Unpack samples, convert recognized units and retain categorical QA."""
    values = _mask_values(np.asarray(raw), attrs)
    if name == "geophysical_data/Quality_flag_Aerosol_Optical_Depth":
        # OCI UAA v3.1 assigns a distance unit/scale to a categorical flag.
        return values, "archive_code"
    scale, offset = attrs.get("scale_factor", 1), attrs.get("add_offset", 0)
    if scale != 1 or offset != 0:
        values = values.astype(float)
        values = (values - offset) * scale if hdf4 else values * scale + offset
    unit = attrs.get("units")
    # Preserve original units and all packing metadata in attributes.
    conversion = {
        "1/km": ("m^-1", 0.001),
        "km": ("m", 1000.0),
        "ug_m-3": ("kg/m^3", 1e-9),
    }
    if unit in conversion:
        unit, factor = conversion[unit]
        values = values * factor
    return values, unit


def _raw_window(var, attrs, hdf4, key):
    """Read packed samples and honor unsigned NetCDF metadata."""
    if hdf4:
        raw = var.get(
            start=[s.start for s in key],
            count=[s.stop - s.start for s in key],
        )
    else:
        var.set_auto_maskandscale(False)
        raw = var[key]
        if (
            str(attrs.get("_Unsigned", "")).lower() == "true"
            and raw.dtype.kind == "i"
        ):
            unsigned = np.dtype(f"u{raw.dtype.itemsize}")
            # NetCDF samples can use file byte order while metadata is native.
            raw = raw.view(unsigned.newbyteorder(raw.dtype.byteorder))
            attrs = dict(attrs)
            for k in (
                "_FillValue",
                "missing_value",
                "valid_range",
                "valid_min",
                "valid_max",
            ):
                if k not in attrs:
                    continue
                value = np.asarray(attrs[k])
                if (
                    value.dtype.kind == "i"
                    and value.dtype.itemsize == unsigned.itemsize
                ):
                    attrs[k] = value.view(
                        unsigned.newbyteorder(value.dtype.byteorder)
                    )
    return raw, attrs


def _profile_layout(handle, hdf4, short, paths):
    """Collect axis lengths and check consistency across selected fields."""
    axes: dict[str, int] = {}
    for name in paths:
        with _field(handle, name, hdf4) as (_, dims, shape, _attrs):
            for dim, size in zip(
                _dimensions(short, name, dims), shape, strict=True
            ):
                if axes.setdefault(dim, size) != size:
                    raise ValueError(f"Inconsistent archive dimension {dim}.")
    return axes


def _resolve_window(axes, window):
    """Expand native-axis slices to contiguous, nonempty index ranges."""
    selections = dict(window or {})
    if selections.keys() - axes.keys():
        raise ValueError(
            f"Unknown window dimension. Available dimensions: {axes}"
        )
    resolved = {}
    for dim, size in axes.items():
        sel = selections.get(dim, slice(None))
        if not isinstance(sel, slice) or sel.step not in (None, 1):
            raise ValueError("Use contiguous slices for an archive window.")
        start, stop, _ = sel.indices(size)
        if start >= stop:
            raise ValueError(f"Empty window on {dim}.")
        resolved[dim] = slice(start, stop)
    return resolved


def earthdata_array_dimensions(path: str | Path) -> dict[str, int]:
    """Inspect the native axes of a supported granule before selecting a window.

    Args:
        path: Local HDF4 or NetCDF-compatible granule. Keep the archive
            basename for products that omit an embedded granule identifier.

    Returns:
        Dimension names and lengths across the profiled science and
        companion variables. Only metadata is read.
    """
    path = Path(path)
    with _dataset(path) as (handle, metadata, hdf4):
        short, profile = _identity(path, metadata)
        return _profile_layout(
            handle, hdf4, short, profile.science + profile.companions
        )


def read_earthdata_array(
    path: str | Path,
    *,
    window: Mapping[str, slice] | None = None,
    variables: tuple[str, ...] | None = None,
) -> EarthdataArrayProduct:
    """Read a native window of satellite, lidar or ATom synthesis data.

    Args:
        path: Local granule. Keep its archive basename for products that
            omit an embedded granule identifier.
        window: Dimension names mapped to nonempty, unit-stride slices.
            Omitted axes are read in full. A one-cell slice retains its axis.
        variables: Archive paths of the science variables to read. Defaults
            to all profiled science variables. Companions are always included.

    Returns:
        Fields indexed by archive path, with named axes, decoded units,
        packed source attributes and masks. Apply product-specific quality
        criteria using the returned QA fields.

    Raises:
        ValueError: The product or revision is unrecognized, a requested
            variable is unsupported, or the selected window is invalid.
    """
    path = Path(path)
    with _dataset(path) as (handle, metadata, hdf4):
        short, profile = _identity(path, metadata)
        science = profile.science if variables is None else variables
        if not science or not set(science) <= set(profile.science):
            raise ValueError(
                f"Choose science variables from {profile.science}."
            )
        paths = tuple(dict.fromkeys((*science, *profile.companions)))
        axes = _profile_layout(handle, hdf4, short, paths)
        resolved = _resolve_window(axes, window)
        fields = {}
        for name in paths:
            with _field(handle, name, hdf4) as (var, names, _, attrs):
                dims = _dimensions(short, name, names)
                key = tuple(resolved[dim] for dim in dims)
                raw, decode_attrs = _raw_window(var, attrs, hdf4, key)
                values, units = _decode(raw, decode_attrs, hdf4, name)
                fields[name] = EarthdataVariable(values, dims, units, attrs)
        if short.startswith("FIREXAQ_"):
            counts = fields["layer_descriptor/Number_Layers"].values
            indices = np.arange(resolved["layer"].start, resolved["layer"].stop)
            for field in fields.values():
                if field.dimensions == ("profile", "layer"):
                    field.values.mask |= indices[None, :] >= counts[:, None]
        product = next(p for p in aerosol_products() if p.short_name == short)
        return EarthdataArrayProduct(product, path, fields, metadata, resolved)
