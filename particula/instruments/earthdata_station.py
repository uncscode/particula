"""Read SAFARI 2000 AERONET spectral aerosol optical depth by station."""

import csv
import re
from dataclasses import dataclass
from io import TextIOWrapper
from itertools import chain
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from particula.citations._collection import successful


@dataclass(frozen=True)
class StationOpticalDepth:
    """Dimensionless AOD by observation time and wavelength at one site."""

    site: str
    latitude: float
    longitude: float
    time_utc: np.ndarray
    wavelength_nm: np.ndarray
    values: np.ndarray
    source: Path
    member: str
    quality_level: str


@successful("instrument.safari")
def read_safari_aeronet(
    path: str | Path, *, member: str
) -> StationOpticalDepth:
    """Read quality-assured spectral optical depth for one SAFARI 2000 station.

    Args:
        path: Local SAFARI 2000 AERONET ZIP archive.
        member: Exact station CSV member name from ZipFile.namelist().

    Returns:
        Dimensionless Level 2.0 AOD with shape (UTC observation, wavelength)
        and band centers in nm. Missing bands are NaN.

    Raises:
        KeyError: The selected member is absent.
        ValueError: The station header, quality level or spectral channels
            cannot be identified.
    """
    path = Path(path)
    with (
        ZipFile(path) as archive,
        archive.open(member) as station,
        TextIOWrapper(station, encoding="latin1", newline=None) as stream,
    ):
        if stream.readline().strip() != "SAFARI 2000 AERONET data":
            raise ValueError("Expected a SAFARI 2000 AERONET station record.")
        site = None
        quality_level = None
        for line in stream:
            if line.startswith("Site :"):
                site = re.fullmatch(
                    r"Site :\s*(.+),Lat=([-+.\d]+),Long=([-+.\d]+)",
                    line.strip(),
                )
            if line.strip() == "Level 2.0. Quality Assured Data.":
                quality_level = "2.0"
            if line.startswith("Date,Time,"):
                break
        else:
            raise ValueError("Missing AERONET station data header.")
        if site is None or quality_level is None:
            raise ValueError("Missing station position or quality level.")
        reader = csv.DictReader(chain([line], stream))
        bands = [
            name
            for name in reader.fieldnames or ()
            if re.fullmatch(r"AOT_\d+", name)
        ]
        if not bands:
            raise ValueError("Missing spectral AOT channels.")
        times = []
        values = []
        for row in reader:
            times.append(row["Date"] + "T" + row["Time"])
            values.append([float(row[name]) for name in bands])
    depth = np.asarray(values, dtype=float).reshape(-1, len(bands))
    depth[depth == -100] = np.nan
    return StationOpticalDepth(
        site[1],
        float(site[2]),
        float(site[3]),
        np.asarray(times, dtype="datetime64[s]"),
        np.array([int(name[4:]) for name in bands]),
        depth,
        path,
        member,
        quality_level,
    )
