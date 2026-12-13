"""Read collocated EarthCARE A-EBD and A-TC profiles on native grids."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from particula.data.sources.earthcare import EarthcarePair

_SUFFIX = {"high": "", "medium": "_medium_resolution", "low": "_low_resolution"}


@dataclass(frozen=True)
class EarthcareProfiles:
    """Selected ATLID profiles in original along-track and vertical order.

    Attributes:
        pair: Original product IDs, processing baseline, coverage and region.
        resolution: Matched high, medium or low horizontal retrieval.
        indices: Zero-based source profile indices inside the requested box.
        time: Native profile timestamps, one per selected profile.
        time_units: Source time unit and epoch, as written by ESA.
        latitude: Profile latitude in degrees north.
        longitude: Profile longitude in degrees east.
        height: Native heights in metres, shaped (profiles, levels).
        extinction: Particle extinction at 355 nm in inverse metres, shaped
            like height. Missing, surface and attenuated bins contain NaN.
        classification: Target codes on the same grid, including -3 (missing),
            -2 (surface), -1 (attenuated) and 0 (clear). Fill values are NaN.
        extinction_flags: Original A-EBD quality and status fields by name.
        classification_flags: Original A-TC quality and status fields by name.
            Both flag mappings retain the native axes after profile selection.
    """

    pair: EarthcarePair
    resolution: str
    indices: NDArray[np.intp]
    time: NDArray[np.float64]
    time_units: str
    latitude: NDArray[np.float64]
    longitude: NDArray[np.float64]
    height: NDArray[np.float64]
    extinction: NDArray[np.float64]
    classification: NDArray[np.float64]
    extinction_flags: dict[str, NDArray]
    classification_flags: dict[str, NDArray]


def _values(field) -> NDArray[np.float64]:
    raw = field[...]
    values = raw.astype(np.float64)
    for attr in ("_FillValue", "missing_value"):
        if attr in field.attrs:
            values[np.isin(raw, field.attrs[attr])] = np.nan
    values *= field.attrs.get("scale_factor", 1.0)
    values += field.attrs.get("add_offset", 0.0)
    values[~np.isfinite(values)] = np.nan
    return values


def _units(field) -> str:
    value = np.asarray(field.attrs.get("units", "")).item()
    return (value.decode() if isinstance(value, bytes) else str(value)).strip()


def _flags(group, mask):
    flags = {}
    for name, field in group.items():
        if any(key in name.lower() for key in ("quality", "status", "flag")):
            if field.shape and field.shape[0] == len(mask):
                flags[name] = field[...][mask]
    return flags


def _check_identity(handle, asset, *, require_header):
    # ESA stores the product name under HeaderData. A local rename must
    # not silently associate a different acquisition with this selection.
    if require_header:
        if "HeaderData/FixedProductHeader/File_Name" not in handle:
            raise ValueError("Missing EarthCARE product name in HDF5 header.")
        if asset.size_bytes is not None and (
            Path(handle.filename).stat().st_size != asset.size_bytes
        ):
            raise ValueError("EarthCARE file size differs from catalog.")
    if "HeaderData" not in handle:
        return

    def check(name, field):
        if name.split("/")[-1] != "File_Name":
            return
        parts = np.asarray(field[...]).astype(str).ravel()
        value = "".join(parts).strip().removesuffix(".h5")
        if value != asset.product_id:
            raise ValueError("EarthCARE header differs from selected product.")

    handle["HeaderData"].visititems(check)


def _profiles(pair, ebd, tc, resolution):
    coords = {}
    for name in ("time", "latitude", "longitude", "height"):
        left, right = ebd[name], tc[name]
        values = _values(left)
        if _units(left) != _units(right) or not np.array_equal(
            values, _values(right), equal_nan=True
        ):
            raise ValueError(f"EarthCARE {name} coordinates differ.")
        coords[name] = values

    time = coords["time"]
    lat, lon = coords["latitude"], coords["longitude"]
    if time.ndim != 1 or lat.shape != time.shape or lon.shape != time.shape:
        raise ValueError(
            "Expected one time, latitude and longitude per profile."
        )
    time_units = _units(ebd["time"])
    if not time_units:
        raise ValueError("Missing EarthCARE time units.")
    west, south, east, north = pair.bbox
    mask = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
    if not np.all(np.isfinite(time[mask])):
        raise ValueError("Missing EarthCARE time inside the selected region.")

    suffix = _SUFFIX[resolution]
    field = ebd["particle_extinction_coefficient_355nm" + suffix]
    classes = _values(tc["classification" + suffix])
    height = coords["height"]
    if (
        classes.ndim != 2
        or classes.shape[0] != time.size
        or classes.shape != field.shape
        or height.shape != classes.shape
    ):
        raise ValueError("Expected a common profile by height grid.")
    if _units(ebd["height"]) != "m" or _units(field) not in (
        "m-1",
        "m^-1",
        "1/m",
        "m**-1",
    ):
        raise ValueError(
            "Expected height in metres and extinction in inverse metres."
        )
    height = height[mask]
    classes = classes[mask]
    extinction = _values(field)[mask]
    extinction[(classes < 0) | np.isnan(classes) | np.isnan(height)] = np.nan
    return EarthcareProfiles(
        pair,
        resolution,
        np.flatnonzero(mask),
        time[mask],
        time_units,
        lat[mask],
        lon[mask],
        height,
        extinction,
        classes,
        _flags(ebd, mask),
        _flags(tc, mask),
    )


def read_earthcare_profiles(
    pair: EarthcarePair,
    directory: str | Path,
    *,
    resolution: str = "high",
    filenames: tuple[str, str] | None = None,
) -> EarthcareProfiles:
    """Check alignment across both full frames before selecting profiles.

    Args:
        pair: Matched A-EBD and A-TC assets with geographic search bounds.
        directory: Directory containing both original HDF5 files.
        resolution: Use the same high, medium or low product in both files.
        filenames: Local A-EBD and A-TC basenames, in that order, for files
            from another archive such as JAXA G-Portal. Explicit names
            require matching ESA product IDs in both fixed headers and
            matching catalog sizes when available. Defaults to ESA names.

    Returns:
        Paired profiles whose centers fall within the closed box. The first
        dimension is zero when the catalog footprint contains no such center.
        Quality flags are retained for analysis-specific screening.

    Raises:
        ValueError: Missing reader, unsupported resolution, absent science
            fields, invalid basenames, inconsistent product identity or size,
            or mismatched coordinates, units or grids.
        OSError: A file is missing or unreadable.
    """
    if resolution not in _SUFFIX:
        raise ValueError("Choose high, medium or low EarthCARE resolution.")
    try:
        import h5py
    except ImportError:
        raise ValueError(
            "Install the reader with particula[earthcare]."
        ) from None

    root = Path(directory)
    if filenames is None:
        names = (pair.extinction.filename, pair.classification.filename)
    else:
        if (
            not isinstance(filenames, tuple)
            or len(filenames) != 2
            or any(
                not isinstance(name, str)
                or name in ("", ".", "..")
                or Path(name).name != name
                for name in filenames
            )
        ):
            raise ValueError("Supply two EarthCARE file basenames.")
        names = filenames
    with (
        h5py.File(root / names[0], "r") as ebd,
        h5py.File(root / names[1], "r") as tc,
    ):
        _check_identity(
            ebd, pair.extinction, require_header=filenames is not None
        )
        _check_identity(
            tc, pair.classification, require_header=filenames is not None
        )
        try:
            return _profiles(
                pair, ebd["ScienceData"], tc["ScienceData"], resolution
            )
        except KeyError as exc:
            raise ValueError(f"Missing EarthCARE science field: {exc}") from exc
