"""Decode the EBAS Level 2 mobility-size spectrum for one sampling interval."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_MEAN = "v_particle_number_size_distribution_amean"


def _utc(value: str | datetime) -> datetime:
    instant = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(instant, datetime) or instant.utcoffset() is None:
        raise ValueError("Supply a timezone-aware EBAS timestamp.")
    return instant.astimezone(UTC)


def _reader():
    try:
        import netCDF4
    except ImportError:
        raise ValueError(
            "Install the EBAS reader with particula[ebas]."
        ) from None
    return netCDF4


def _identity(ds) -> dict[str, str]:
    if (
        str(getattr(ds, "ebas_data_level", "")) != "2"
        or _MEAN not in ds.variables
        or getattr(ds[_MEAN], "ebas_instrument_type", "")
        not in ("dmps", "smps")
    ):
        raise ValueError(
            "Expected an EBAS Level 2 arithmetic-mean size distribution."
        )
    return {
        "doi": ds.doi,
        "station": ds.ebas_station_code,
        "instrument": ds.ebas_instrument_name,
        "citation": ds.citation,
        "license": ds.license,
        "revision": ds.ebas_revision_date,
        "version": str(getattr(ds, "ebas_version", "")),
    }


@dataclass(frozen=True)
class EbasSpectrum:
    """One hourly mobility spectrum with its original sampling conditions.

    Attributes:
        start: Inclusive UTC beginning of the source observation.
        end: Exclusive UTC end of the observation.
        diameter_nm: Mobility-diameter centers in nm, in source channel order.
        diameter_bounds_nm: Reported lower and upper bin edges in nm, shape
            (bins, 2), or None when the provider supplies only centers.
        dndlog10: Arithmetic-mean dN/dlog10(D) per cubic centimeter, one
            value per diameter. Missing values are NaN. Finite flagged values
            retain their original concentrations.
        units: Native concentration unit from the distribution variable.
        flags: Original integer EBAS codes, shape (bins, flag slots). Zero
            denotes an unused slot for this product.
        bin_metadata: Per-channel metadata for the selected metadata epoch,
            including inlet and dryer information where supplied.
        doi: Persistent identifier of the original file.
        citation: Dataset attribution supplied by EBAS.
        license: License supplied by EBAS.
        station: EBAS station code.
        instrument: EBAS instrument name.
    """

    start: datetime
    end: datetime
    diameter_nm: NDArray[np.float64]
    diameter_bounds_nm: NDArray[np.float64] | None
    dndlog10: NDArray[np.float64]
    units: str
    flags: NDArray[np.integer]
    bin_metadata: tuple[dict, ...]
    doi: str
    citation: str
    license: str
    station: str
    instrument: str

    def integrated_number(self) -> float:
        """Sum dN/dlog10(D) times each reported log10 width, in cm⁻³.

        Raises:
            ValueError: Bounds are unavailable or a bin is flagged or missing.
        """
        if self.diameter_bounds_nm is None:
            raise ValueError("This spectrum has no reported diameter bounds.")
        if np.any(self.flags) or not np.all(np.isfinite(self.dndlog10)):
            raise ValueError("The spectrum contains flagged or missing bins.")
        lower, upper = self.diameter_bounds_nm.T
        return float(np.dot(self.dndlog10, np.log10(upper / lower)))


def _interval(ds, name: str, instant: datetime):
    ec = _reader()
    coord = ds[name]
    calendar = getattr(coord, "calendar", "standard")
    units = coord.units
    bounds = np.ma.asarray(ds[coord.bounds][:], dtype=float).filled(np.nan)
    when = ec.date2num(instant, units, calendar)
    selected = np.flatnonzero((bounds[:, 0] <= when) & (when < bounds[:, 1]))
    if len(selected) != 1:
        raise ValueError(
            f"Expected one {name} interval at {instant.isoformat()}."
        )
    i = int(selected[0])
    dates = ec.num2date(
        bounds[i],
        units,
        calendar,
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=True,
    )
    return i, [v.replace(tzinfo=UTC) for v in dates]


def _grid(ds, epoch: int):
    coord = ds["d_D"]
    centers = np.asarray(np.ma.filled(coord[:], np.nan), dtype=float)
    metadata = tuple(
        json.loads(item)
        for item in ds["meta_particle_number_size_distribution_amean"][:, epoch]
    )
    # EBAS encodes the unit in each channel's metadata in this collection.
    for center, attributes in zip(centers, metadata, strict=True):
        descriptor = attributes.get("ebas_characteristic D", "").split()
        if len(descriptor) != 2:
            raise ValueError("Missing EBAS channel diameter or unit.")
        value, unit = descriptor
        if unit != "nm" or not np.isclose(
            float(value), center, rtol=1e-6, atol=0
        ):
            raise ValueError(
                "EBAS channel metadata disagrees with its diameter coordinate."
            )
    if (
        not centers.size
        or not np.all(np.isfinite(centers))
        or np.any(centers <= 0)
        or np.any(np.diff(centers) <= 0)
    ):
        raise ValueError("Invalid EBAS diameter grid.")
    bounds = None
    if getattr(coord, "units", "nm") != "nm":
        raise ValueError("Expected mobility-diameter centers in nm.")
    if hasattr(coord, "bounds"):
        source = ds[coord.bounds]
        if getattr(source, "units", "nm") != "nm":
            raise ValueError("Expected diameter bounds in nm.")
        bounds = np.asarray(np.ma.filled(source[:], np.nan), dtype=float)
        if (
            bounds.shape != (centers.size, 2)
            or not np.all(np.isfinite(bounds))
            or np.any(bounds[:, 0] <= 0)
            or np.any(bounds[:, 0] >= centers)
            or np.any(centers >= bounds[:, 1])
            or np.any(bounds[:-1, 1] > bounds[1:, 0])
        ):
            raise ValueError("Invalid EBAS diameter bounds.")
    return centers, bounds, metadata


def read_ebas_spectrum(path: str | Path, at: str | datetime) -> EbasSpectrum:
    """Read one Level 2 Birkenes DMPS spectrum at a timezone-aware instant.

    Args:
        path: Local original EBAS NetCDF file, including its native QC data.
        at: UTC or offset-aware instant within the observation's half-open
            time bounds. Each file retains its own diameter grid.

    Returns:
        Arithmetic-mean spectrum, original flags and interval-specific metadata.

    Raises:
        ValueError: Missing or ambiguous interval, unsupported data layout,
            invalid grid, or inconsistent metadata.
    """
    instant = _utc(at)
    with _reader().Dataset(path) as ds:
        identity = _identity(ds)
        field = ds[_MEAN]
        if (
            field.dimensions != ("d_D", "time")
            or field.units != "1/cm3"
            or field.ebas_statistics != "arithmetic mean"
        ):
            raise ValueError(
                "Unsupported EBAS distribution dimensions, units or statistic."
            )
        row, (start, end) = _interval(ds, "time", instant)
        epoch, (meta_start, meta_end) = _interval(ds, "metadata_time", instant)
        if start < meta_start or end > meta_end:
            raise ValueError(
                "Sampling interval crosses an EBAS metadata boundary."
            )
        centers, bounds, metadata = _grid(ds, epoch)
        qc = ds["qc_particle_number_size_distribution_amean"]
        if (
            qc.ndim != 3
            or qc.dimensions[::2] != ("d_D", "time")
            or not np.issubdtype(qc.dtype, np.integer)
            or getattr(qc, "_FillValue", None) != 0
        ):
            raise ValueError("Unsupported EBAS quality flag layout.")
        qc.set_auto_mask(False)
        return EbasSpectrum(
            start,
            end,
            centers,
            bounds,
            np.ma.asarray(field[:, row], dtype=float).filled(np.nan),
            field.units,
            np.asarray(qc[:, :, row]),
            metadata,
            identity["doi"],
            identity["citation"],
            identity["license"],
            identity["station"],
            identity["instrument"],
        )
