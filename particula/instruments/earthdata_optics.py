"""Read native-grid aerosol diagnostics from local MAIAC or MERRA-2 files."""

import re
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from particula.citations._collection import successful

_FULL_AXIS = slice(None)


@dataclass(frozen=True)
class ColumnOpticalDepth:
    """One native-grid window of dimensionless total column optical depth.

    Values have shape (y, x) with NaN for excluded cells. For MAIAC, y and
    x are tile row and column indices and grid_metadata holds the original
    HDF-EOS grid definition. MERRA-2 supplies latitude and longitude centers
    in degrees. time_utc is the archive timestamp for the identified overpass
    or averaging period. The source path links to the download receipt.
    """

    values: np.ndarray
    y: np.ndarray
    x: np.ndarray
    axes: tuple[str, str]
    time_utc: datetime
    time_support: str
    source: Path
    short_name: str
    version: str
    variable: str
    wavelength_nm: float
    quality_flags: np.ndarray | None
    grid_metadata: str | None


def _window(selection: slice, size: int) -> slice:
    """Resolve a contiguous nonempty selection in native grid coordinates."""
    if not isinstance(selection, slice) or selection.step not in (None, 1):
        raise ValueError("Supply contiguous row and column slices.")
    start, stop, _ = selection.indices(size)
    if start >= stop:
        raise ValueError("The requested grid window is empty.")
    return slice(start, stop)


def _subset(shape, index, rows, columns):
    """Check the time or orbit index and resolve the two spatial slices."""
    if len(shape) != 3 or not 0 <= index < shape[0]:
        raise ValueError("Select a valid zero-based time or orbit index.")
    return _window(rows, shape[1]), _window(columns, shape[2])


@successful("instrument.maiac")
def read_maiac_aod(
    path: str | Path,
    *,
    orbit: int,
    rows: slice = _FULL_AXIS,
    columns: slice = _FULL_AXIS,
) -> ColumnOpticalDepth:
    """Read clear-land, best-quality MCD19A2.061 optical depth at 550 nm.

    Args:
        path: Local HDF4 MAIAC tile, read with pyhdf.
        orbit: Zero-based orbit index within the tile.
        rows: Contiguous tile row indices. Defaults to all rows.
        columns: Contiguous tile column indices. Defaults to all columns.

    Returns:
        Dimensionless AOD on the selected tile pixels, UTC overpass time
        and native grid metadata. Rejected pixels have NaN AOD and retain
        the original packed quality flags.
    """
    from pyhdf.SD import SD, SDC

    path = Path(path)
    dataset = SD(str(path), SDC.READ)
    with ExitStack() as handles:
        handles.callback(dataset.end)
        metadata = dataset.attributes()
        # Some 061 files carry an older .006 DOI in their archive attributes.
        if not re.search(
            r"\bOBJECT\s*=\s*LOCALGRANULEID\s+NUM_VAL\s*=\s*1\s+"
            r'VALUE\s*=\s*"MCD19A2\.A\d{7}\.h\d{2}v\d{2}\.061\.\d+\.hdf"',
            metadata.get("CoreMetadata.0", ""),
        ):
            raise ValueError("Expected a MODIS MAIAC MCD19A2.061 tile.")
        depth = dataset.select("Optical_Depth_055")
        handles.callback(depth.endaccess)
        quality = dataset.select("AOD_QA")
        handles.callback(quality.endaccess)
        shape = depth.info()[2]
        if (
            quality.info()[2] != shape
            or list(depth.dimensions())
            != ["Orbits:grid1km", "YDim:grid1km", "XDim:grid1km"]
            or list(quality.dimensions()) != list(depth.dimensions())
        ):
            raise ValueError(
                "MAIAC AOD and QA must share orbit, row, column axes."
            )
        rows, columns = _subset(shape, orbit, rows, columns)
        raw = depth[orbit, rows, columns]
        qa = quality[orbit, rows, columns]
        attrs = depth.attributes()
        low, high = attrs["valid_range"]
        valid = (
            (raw != attrs["_FillValue"])
            & (raw >= low)
            & (raw <= high)
            & ((qa & 7) == 1)
            & (((qa >> 3) & 3) == 0)
            & (((qa >> 8) & 15) == 0)
        )
        values = (raw.astype(float) - attrs["add_offset"]) * attrs[
            "scale_factor"
        ]
        stamps = metadata["Orbit_time_stamp"].split()
        stamp = datetime.strptime(stamps[orbit][:-1], "%Y%j%H%M").replace(
            tzinfo=timezone.utc
        )
        return ColumnOpticalDepth(
            np.where(valid, values, np.nan),
            np.arange(rows.start, rows.stop),
            np.arange(columns.start, columns.stop),
            ("tile_row", "tile_column"),
            stamp,
            "overpass",
            path,
            "MCD19A2",
            "061",
            "Optical_Depth_055",
            550.0,
            qa,
            metadata["StructMetadata.0"],
        )


@dataclass(frozen=True)
class Merra2AerosolField:
    """One 2-D grid window in native SI units at a model time and level."""

    values: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    time_utc: datetime
    time_support: str
    source: Path
    short_name: str
    version: str
    variable: str
    units: str
    model_level: float | None
    long_name: str


def _merra_timestamp(coord, index):
    """Decode a valid MERRA-2 time coordinate as a UTC datetime."""
    from netCDF4 import default_fillvals, num2date

    # MERRA-2 uses float32 bounds of ±1e15 on its unscaled int32 clock.
    # The range covers every possible int32, but netCDF4 tries to cast it.
    if (
        coord.dtype == np.dtype("int32")
        and np.array_equal(
            getattr(coord, "valid_range", []), np.array([-1e15, 1e15], "f4")
        )
        and "scale_factor" not in coord.ncattrs()
        and "add_offset" not in coord.ncattrs()
    ):
        coord.set_auto_mask(False)
    value = coord[index]
    for attr in ("_FillValue", "missing_value"):
        if np.any(value == getattr(coord, attr, [])):
            raise ValueError("Missing MERRA-2 timestamp.")
    if np.ma.is_masked(value) or value == default_fillvals.get(
        coord.dtype.str[1:]
    ):
        raise ValueError("Missing MERRA-2 timestamp.")
    stamp = num2date(
        value,
        coord.units,
        calendar=getattr(coord, "calendar", "standard"),
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=True,
    )
    return stamp.replace(tzinfo=timezone.utc)


_MERRA_DIAGNOSTICS = {
    "TOTEXTTAU": "1",
    **{
        species + measure: units
        for species in ("BC", "OC", "DU", "SS", "SO4")
        for measure, units in (("SMASS", "kg m-3"), ("CMASS", "kg m-2"))
    },
}


def read_merra2_diagnostic(
    path: str | Path,
    *,
    variable: str,
    time_index: int,
    level_index: int | None = None,
    rows: slice = _FULL_AXIS,
    columns: slice = _FULL_AXIS,
) -> Merra2AerosolField:
    """Read one MERRA-2 version 5.12.4 aerosol field on its native grid.

    Args:
        path: Local hourly or monthly diagnostics, budget or model-level file.
        variable: Archive field name. M2T1NXAER and M2TMNXAER support
            TOTEXTTAU and species SMASS or CMASS for BC, OC, DU, SS and SO4.
            M2T1NXADG supplies signed mass fluxes. M2I3NVAER supplies
            mass mixing ratios, air density (AIRDENS) and pressure
            thickness (DELP).
        time_index: Zero-based time index within the file.
        level_index: Zero-based native model level, required for M2I3NVAER.
            Omit for two-dimensional products.
        rows: Contiguous latitude indices. Defaults to all latitudes.
        columns: Contiguous longitude indices. Defaults to all longitudes.

    Returns:
        A latitude-by-longitude array with its native SI units, degree
        coordinates, UTC timestamp and time support. Missing cells are NaN.
        For model fields, model_level records the selected archive level.

    Raises:
        ValueError: Product version, variable, units, axes or indices
            disagree with the selected diagnostic.
    """
    from netCDF4 import Dataset

    path = Path(path)
    periods = {
        "M2T1NXAER": "hourly_mean",
        "M2TMNXAER": "monthly_mean",
        "M2T1NXADG": "hourly_mean",
        "M2I3NVAER": "instantaneous",
    }
    with Dataset(path) as dataset:
        product = getattr(dataset, "ShortName", "")
        version = getattr(dataset, "VersionID", "")
        if product not in periods or version != "5.12.4":
            raise ValueError("Expected a supported MERRA-2 5.12.4 product.")
        if variable not in dataset.variables:
            raise ValueError(f"{variable!r} is absent from {product}.")
        field = dataset.variables[variable]
        level = None
        axes: tuple[str, ...] = ("time", "lat", "lon")
        if product == "M2I3NVAER":
            axes = ("time", "lev", "lat", "lon")
            units = {"AIRDENS": "kg m-3", "DELP": "Pa"}.get(variable, "kg kg-1")
            if level_index is None or not 0 <= level_index < len(
                dataset.dimensions["lev"]
            ):
                raise ValueError("Select a valid zero-based model level.")
            level = float(dataset.variables["lev"][level_index])
        elif level_index is not None:
            raise ValueError("Only M2I3NVAER has model levels.")
        elif product == "M2T1NXADG":
            units = "kg m-2 s-1"
        elif variable in _MERRA_DIAGNOSTICS:
            units = _MERRA_DIAGNOSTICS[variable]
        else:
            raise ValueError(f"Unsupported MERRA-2 diagnostic {variable!r}.")
        if field.dimensions != axes or getattr(field, "units", None) != units:
            raise ValueError(f"Expected {variable} on {axes} in {units}.")
        rows, columns = _subset(
            (field.shape[0], *field.shape[-2:]), time_index, rows, columns
        )
        selection = (
            (time_index, rows, columns)
            if level is None
            else (time_index, level_index, rows, columns)
        )
        values = np.ma.asarray(field[selection], dtype=float)
        return Merra2AerosolField(
            values.filled(np.nan),
            np.asarray(dataset.variables["lat"][rows]),
            np.asarray(dataset.variables["lon"][columns]),
            _merra_timestamp(dataset.variables["time"], time_index),
            periods[product],
            path,
            product,
            version,
            variable,
            units,
            level,
            getattr(field, "long_name", variable),
        )


def read_merra2_aod(
    path: str | Path,
    *,
    time_index: int,
    rows: slice = _FULL_AXIS,
    columns: slice = _FULL_AXIS,
) -> ColumnOpticalDepth:
    """Read hourly or monthly MERRA-2 total extinction optical depth at 550 nm.

    Args:
        path: Local M2T1NXAER or M2TMNXAER version 5.12.4 file.
        time_index: Zero-based index of the averaging period.
        rows: Contiguous latitude indices. Defaults to all latitudes.
        columns: Contiguous longitude indices. Defaults to all longitudes.

    Returns:
        Dimensionless TOTEXTTAU on latitude and longitude centers in
        degrees, with the archive UTC timestamp and averaging period.
        Missing cells are NaN.
    """
    field = read_merra2_diagnostic(
        path,
        variable="TOTEXTTAU",
        time_index=time_index,
        rows=rows,
        columns=columns,
    )
    return ColumnOpticalDepth(
        field.values,
        field.latitude,
        field.longitude,
        ("latitude", "longitude"),
        field.time_utc,
        field.time_support,
        field.source,
        field.short_name,
        field.version,
        field.variable,
        550.0,
        None,
        None,
    )
