"""Read GFED fire emissions and annual SEDAC surface fine particulate mass."""

import csv
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from particula.instruments.earthdata_optics import _FULL_AXIS, _window


@dataclass(frozen=True)
class SurfacePM:
    """Annual mean mass concentration in kg m⁻³ with geographic coordinates.

    Global grids have shape (latitude, longitude). U.S. component files have
    one longitude, latitude and concentration per sampled grid cell.
    """

    values: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    year: int
    species: str
    resolution: str
    source: Path
    member: str


@dataclass(frozen=True)
class FireEmissions:
    """Monthly emitted species mass per unit area in kg m⁻²."""

    mass_per_area: np.ndarray
    cell_area_m2: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    basis_region: np.ndarray
    species: str
    year: int
    month: int
    source: Path
    factors_source: Path


@contextmanager
def _member(path: Path, suffix: str) -> Iterator[Path]:
    """Yield the local file or extract the matching member temporarily."""
    if path.suffix.lower() != ".zip":
        yield path
        return
    with ZipFile(path) as archive, TemporaryDirectory() as directory:
        names = [n for n in archive.namelist() if n.lower().endswith(suffix)]
        if len(names) != 1:
            raise ValueError(
                f"Expected a single {suffix} file in this archive."
            )
        dest = Path(directory) / Path(names[0]).name
        with dest.open("wb") as out, archive.open(names[0]) as src:
            copyfileobj(src, out)
        yield dest


def read_sedac_pm25(
    path: str | Path, *, rows: slice = _FULL_AXIS, columns: slice = _FULL_AXIS
) -> SurfacePM:
    """Read annual global PM₂.₅ mass concentration from SEDAC V5.GL.04.

    Args:
        path: Original ZIP or extracted NetCDF file. An input ZIP is
            decompressed for each call.
        rows: Contiguous latitude indices. Defaults to all rows.
        columns: Contiguous longitude indices. Defaults to all columns.

    Returns:
        Annual mean PM₂.₅ in kg m⁻³ on a latitude-by-longitude grid,
        with degree coordinates, archive year and NaN for missing cells.
    """
    from netCDF4 import Dataset

    source = Path(path)
    with _member(source, ".nc") as local, Dataset(local) as dataset:
        if "V5GL04." not in getattr(dataset, "Filename", ""):
            raise ValueError("Expected SEDAC global V5.GL.04.")
        variable = dataset["GWRPM25"]
        if (
            variable.dimensions != ("lat", "lon")
            or variable.units != r"[\mug/m^3]"
        ):
            raise ValueError(
                "Expected GWRPM25 on latitude, longitude in µg/m³."
            )
        y = _window(rows, variable.shape[0])
        x = _window(columns, variable.shape[1])
        values = np.ma.asarray(variable[y, x], dtype=float).filled(np.nan)
        return SurfacePM(
            values * 1e-9,
            np.asarray(dataset["lat"][y]),
            np.asarray(dataset["lon"][x]),
            int(str(dataset.Start_Date)[:4]),
            "PM2.5",
            "0.01 degree",
            source,
            local.name,
        )


def read_sedac_component(
    path: str | Path, *, start_row: int = 0, row_count: int | None = None
) -> SurfacePM:
    """Read annual U.S. PM₂.₅ estimates using pyreadr >= 0.5.9 and Polars.

    Args:
        path: SEDAC ZIP or originally named RDS for EC, NH4, NO3, OC or
            SO4. ZIP input requires temporary decompression.
        start_row: Zero-based index into the archive's cell records.
        row_count: Positive maximum number of records. Defaults to all
            remaining records.

    Returns:
        One mass concentration in kg m⁻³ and one latitude/longitude pair
        per sampled cell, with the species, year and native resolution.

    Raises:
        ValueError: The filename, columns or selected rows are invalid.
    """
    import pyreadr

    if start_row < 0 or (row_count is not None and row_count < 1):
        raise ValueError(
            "Expected nonnegative start_row and positive row_count."
        )
    source = Path(path)
    with _member(source, ".rds") as local:
        match = re.fullmatch(
            r"aqdh_pm25component_(ec|nh4|no3|oc|so4)_(\d{4})_(urban|non_urban)\.rds",
            local.name,
            re.I,
        )
        if not match:
            raise ValueError("Expected an original SEDAC component RDS name.")
        species, year, area = match.groups()
        frame = pyreadr.read_r(
            str(local),
            output_format="polars",
            row_offset=start_row,
            row_limit=row_count or 0,
        )[None]
        column = "final.predicted." + species.lower()
        if not {"lon", "lat", column} <= set(frame.columns):
            raise ValueError("Unexpected SEDAC component or coordinate names.")
        if not frame.height:
            raise ValueError("Empty SEDAC row window.")
        return SurfacePM(
            frame[column].to_numpy() * 1e-9,
            frame["lat"].to_numpy(),
            frame["lon"].to_numpy(),
            int(year),
            species.upper(),
            "50 m" if area.lower() == "urban" else "1 km",
            source,
            local.name,
        )


def read_gfed_emissions(
    path: str | Path,
    factors: str | Path,
    *,
    species: str,
    month: int,
    rows: slice = _FULL_AXIS,
    columns: slice = _FULL_AXIS,
) -> FireEmissions:
    """Compute monthly emitted species mass from GFED4.1s dry matter.

    Args:
        path: Originally named GFED4.1s annual HDF5 file.
        factors: GFED4_Emission_Factors_Summary.csv, in g of species per
            kg of dry matter for each of the six fire types.
        species: Case-sensitive species label in the factors table.
        month: Calendar month from 1 through 12.
        rows: Contiguous grid row indices. Defaults to all rows.
        columns: Contiguous grid column indices. Defaults to all columns.

    Returns:
        Month-integrated emissions in kg m⁻², with native cell areas and
        GFED basis-region IDs on the same grid. Multiply by cell area in
        m² before summing emitted kilograms over a region.
    """
    from netCDF4 import Dataset

    path, factors = Path(path), Path(factors)
    match = re.fullmatch(r"GFED4\.1s_(\d{4})\.hdf5", path.name)
    if not match or not 1 <= month <= 12:
        raise ValueError("Expected a GFED4.1s year file and a month in 1..12.")
    biomes = ["SAVA", "BORF", "TEMF", "DEFO", "PEAT", "AGRI"]
    with factors.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if not any(row == ["Species", *biomes] for row in reader):
            raise ValueError(
                "Expected the GFED4 emission factors summary table."
            )
        row = next((r for r in reader if r and r[0].strip() == species), None)
        if row is None or len(row) != 7:
            raise ValueError(f"Missing GFED emission factors for {species!r}.")
        coefficients = [float(value) for value in row[1:]]
    with Dataset(path) as dataset:
        group = dataset[f"emissions/{month:02d}"]
        dm = group["DM"]
        if dm.units != "kg DM / m^2 / month":
            raise ValueError("Unexpected GFED dry matter units.")
        key = (_window(rows, dm.shape[0]), _window(columns, dm.shape[1]))
        weighted = sum(
            c * np.asarray(group["partitioning/DM_" + b][key], dtype=float)
            for c, b in zip(coefficients, biomes, strict=True)
        )
        return FireEmissions(
            np.asarray(dm[key]) * weighted * 1e-3,
            np.asarray(dataset["ancill/grid_cell_area"][key]),
            np.asarray(dataset["lat"][key]),
            np.asarray(dataset["lon"][key]),
            np.asarray(dataset["ancill/basis_regions"][key]),
            species,
            int(match[1]),
            month,
            path,
            factors,
        )
