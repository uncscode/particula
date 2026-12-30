"""ATom observed and collocated model particle number on their native bins."""

import re
from dataclasses import dataclass
from datetime import date
from itertools import chain, islice
from pathlib import Path

import numpy as np

from particula.citations._collection import mark


@dataclass(frozen=True)
class FlightNumberDistribution:
    """Dry diameter bins and number per bin per m³ at 0 °C and 1013 hPa."""

    origin: str
    time_utc: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    pressure_pa: np.ndarray
    diameter_m: np.ndarray
    edges_m: np.ndarray
    number_per_bin_m3: np.ndarray
    sources: tuple[Path, ...]


def _rows(path, window, *, tabular):
    """Read the column header and a contiguous window of flight data rows."""
    with path.open(encoding="ascii") as f:
        header = f.readline().strip().split()
        lines = islice(f, window.start, window.stop)
        first_row = next(lines, None)
        if first_row is None:
            raise ValueError("No flight scans in the requested row window.")
        lines = chain([first_row], lines)
        if tabular:
            # Empty tab-separated cells denote missing observations.
            lines = (
                "\t".join(v or "nan" for v in row.rstrip("\r\n").split("\t"))
                for row in lines
            )
        data = np.loadtxt(lines, ndmin=2)
    return header, data


def _check_model_bins(names, grid, data):
    """Check the 40 ordered APM channels, including known repeated labels."""
    if (
        len(names) != 48
        or len(grid) != 41
        or data.shape[1] != 48
        or names[:7]
        != [
            "month",
            "day",
            "hour",
            "minute",
            "second",
            "latitude",
            "longitude",
        ]
        or names[7] not in ("presure(hPa)", "pressure(hPa)")
        or not all(re.fullmatch(r"bin\d{2}", n) for n in names[8:])
    ):
        raise ValueError(
            "Expected 40 ordered APM size bins and flight coordinates."
        )
    # The archive repeats bin03, 13, 23 and 33 in the following position.
    for index, label in enumerate(names[8:], 1):
        if label != f"bin{index:02}" and not (
            index in (4, 14, 24, 34) and label == f"bin{index - 1:02}"
        ):
            raise ValueError("Unexpected order of APM bin labels.")


def _check_window(rows: slice) -> None:
    """Require nonnegative scan indices and contiguous, forward sampling."""
    if (
        not isinstance(rows, slice)
        or rows.step not in (None, 1)
        or (rows.start or 0) < 0
        or (rows.stop is not None and rows.stop <= (rows.start or 0))
    ):
        raise ValueError("Select a nonempty contiguous row window.")


def read_atom_intercomparison(
    path: str | Path,
    *,
    diameters: str | Path,
    rows: slice,
    flight_parameters: str | Path | None = None,
) -> FlightNumberDistribution:
    """Read observed or collocated CAM5/GEOS APM spectra on native dry bins.

    Args:
        path: Original ATom-1 or ATom-2 observation table or daily model file.
        diameters: ATom diameter table for observations, or the APM diameter
            table for model output.
        rows: Nonnegative contiguous scan indices, with an exclusive stop.
        flight_parameters: Matching deployment's SDparams file for
            observations. Omit for model output.

    Returns:
        Scan-by-bin number concentrations in m⁻³ at 0 °C and 1013 hPa,
        dry diameter centers and edges in metres, UTC, pressure in Pa and
        position in the archive's latitude/longitude convention. Observed
        dN/dlog10(D) is integrated using the published bin widths.

    Raises:
        ValueError: The file, companion grid, scan selection or deployment
            cannot be matched to the expected layout.
    """
    path, diameters = Path(path), Path(diameters)
    _check_window(rows)
    observed = re.fullmatch(r"ATom([12])_final_dndlogd\.txt", path.name)
    model = re.fullmatch(r"ATom[12](CAM5|GEOS)size(\d{8})\.txt", path.name)
    with diameters.open(encoding="ascii") as f:
        labels = f.readline().split()
        grid = np.genfromtxt(f, delimiter="\t", ndmin=2)
    sources: tuple[Path, ...] = (path, diameters)
    if observed:
        if not flight_parameters:
            raise ValueError("Select the matching ATom SDparams file.")
        params = Path(flight_parameters)
        if params.name != f"ATom{observed[1]}_SDparams.txt" or labels != [
            "final_dlogd",
            "final_diam_image_nm",
            "final_diam_nm",
        ]:
            raise ValueError(
                "Observation deployment or diameter grid mismatch."
            )
        header, number = _rows(path, rows, tabular=True)
        names, met = _rows(params, rows, tabular=True)
        if header != ["final_dndlogd"] or number.shape != (
            len(met),
            len(grid) - 1,
        ):
            raise ValueError("Misaligned ATom scan or bin counts.")
        lookup = {k: met[:, i] for i, k in enumerate(names)}
        # The first Igor timestamp (1904 epoch) matches the ATom-1 flight.
        seconds = lookup["Time_UTC"]
        if not np.isfinite(seconds).all():
            raise ValueError("Missing ATom observation times.")
        time = np.datetime64("1904-01-01", "ms") + np.rint(
            seconds * 1000
        ).astype("timedelta64[ms]")
        lat, lon, pressure = lookup["G_LAT"], lookup["g_long_360"], lookup["PW"]
        width, edges, center = grid.T
        if not np.allclose(width[:-1], np.diff(np.log10(edges)), atol=1e-5):
            raise ValueError(
                "ATom diameter edges and reported widths disagree."
            )
        number = number * width[:-1]
        origin, sources = "ATom observations", (*sources, params)
    elif model is not None:
        if (
            labels != ["DryDiam_nm", "DryDiamK_nm"]
            or flight_parameters is not None
        ):
            raise ValueError("Select the APM model diameter grid.")
        names, data = _rows(path, rows, tabular=False)
        _check_model_bins(names, grid, data)
        year = int(model[2][:4])
        day_stamps = np.array(
            [date(year, int(m), int(d)) for m, d in data[:, :2]],
            dtype="datetime64[s]",
        )
        time = day_stamps + (
            data[:, 2] * 3600 + data[:, 3] * 60 + data[:, 4]
        ).astype("timedelta64[s]")
        lat, lon, pressure = data[:, 5:8].T
        center, edges = grid.T
        number, origin = data[:, 8:], model[1] + "-APM"
    else:
        raise ValueError("Unrecognized ATom spectrum.")
    center, edges = center[:-1] * 1e-9, edges * 1e-9
    if not (np.all(edges[:-1] < center) and np.all(center < edges[1:])):
        raise ValueError("Expected increasing native dry diameter bins.")
    result = FlightNumberDistribution(
        origin,
        time,
        lat,
        lon,
        pressure * 100,
        center,
        edges,
        np.where(number >= 0, number * 1e6, np.nan),
        sources,
    )
    mark("instrument.atom.observed" if observed else "instrument.atom.model")
    return result
