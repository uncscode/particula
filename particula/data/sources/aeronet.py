"""Retrieve AERONET V3 direct-sun and provisional lunar observations.

The service builds a CSV for each request. Preserve those original bytes
and the adjacent receipt to replay a particular retrieval.
"""

import csv
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlencode

from particula.data.sources import _http

_SERVICE = "https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3"
_POLICY = "https://aeronet.gsfc.nasa.gov/new_web/data_usage.html"


@dataclass(frozen=True)
class AeronetQuery:
    """Select a Version 3 column aerosol product with explicit date bounds.

    Attributes:
        start: First requested calendar date as YYYY-MM-DD.
        end: Last requested calendar date as YYYY-MM-DD.
        site: Exact archive site name. Choose either site or bbox.
        bbox: West, south, east, north bounds in decimal degrees.
        product: AOD for spectral optical depth or SDA for spectral
            deconvolution retrievals.
        level: Archive quality level, either 2.0 or 1.5 as a string.
        averaging: Individual observations ("all") or daily means ("daily").
        illumination: Direct sun ("solar") or provisional lunar AOD ("lunar").
    """

    start: str
    end: str
    site: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    product: str = "AOD"
    level: str = "2.0"
    averaging: str = "all"
    illumination: str = "solar"

    def __post_init__(self) -> None:
        """Validate the date interval, selection and product combination."""
        if date.fromisoformat(self.start) > date.fromisoformat(self.end):
            raise ValueError("AERONET start date must precede or equal end.")
        if (self.site is None) == (self.bbox is None):
            raise ValueError("Choose one site or bounding box.")
        if self.site is not None and not self.site.strip():
            raise ValueError("Supply a nonempty site name.")
        if self.bbox is not None:
            west, south, east, north = self.bbox
            if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
                raise ValueError("Invalid west, south, east, north bounds.")
        if self.product not in ("AOD", "SDA") or self.level not in (
            "1.5",
            "2.0",
        ):
            raise ValueError("Use AOD or SDA at level 1.5 or 2.0.")
        if self.averaging not in ("all", "daily"):
            raise ValueError("Use all or daily averaging.")
        if self.illumination not in ("solar", "lunar"):
            raise ValueError("Use solar or lunar illumination.")
        if self.illumination == "lunar" and self.product != "AOD":
            raise ValueError("Lunar requests support AOD only.")

    @property
    def url(self) -> str:
        """Return the anonymous request URL without contacting the archive."""
        start, end = map(date.fromisoformat, (self.start, self.end))
        params: dict[str, str | int | float] = {}
        if self.bbox is not None:
            west, south, east, north = self.bbox
            params.update(
                lat1=float(south),
                lon1=float(west),
                lat2=float(north),
                lon2=float(east),
            )
        else:
            params["site"] = str(self.site)
        params.update(
            year=start.year,
            month=start.month,
            day=start.day,
            year2=end.year,
            month2=end.month,
            day2=end.day,
        )
        params[self.product + self.level.replace(".", "")] = 1
        params["AVG"] = 10 if self.averaging == "all" else 20
        if self.illumination == "lunar":
            params["lunar_merge"] = 1
        params["if_no_html"] = 1
        return f"{_SERVICE}?{urlencode(params)}"


@dataclass(frozen=True)
class AeronetRow:
    """One observation or daily mean in the archive's native column order.

    Attributes:
        site: AERONET station reporting this row.
        timestamp_utc: Time label supplied by the archive, timezone-aware.
        columns: Original CSV field names including duplicate placeholders.
        values: Unmodified cell strings aligned with columns.
    """

    site: str
    timestamp_utc: datetime
    columns: tuple[str, ...]
    values: tuple[str, ...]

    def numeric(self, name: str) -> float:
        """Read a unique numerical field, mapping AERONET's -999 to NaN.

        Args:
            name: Exact column name, such as AOD_500nm. Exact wavelength
                fields retain the units in their archive headers.

        Raises:
            ValueError: The column is absent, ambiguous or nonnumeric.
        """
        if self.columns.count(name) != 1:
            raise ValueError(
                f"Expected exactly one AERONET column named {name}."
            )
        value = float(self.values[self.columns.index(name)])
        return math.nan if value == -999 else value


@contextmanager
def _table(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        preamble = []
        for line in stream:
            if line.startswith("AERONET_Site,"):
                break
            preamble.append(line.rstrip())
        else:
            raise ValueError("No AERONET observations or CSV header returned.")
        columns = tuple(next(csv.reader([line])))
        reader = csv.reader(stream, strict=True)
        try:
            yield preamble, columns, _rows(columns, reader)
        except csv.Error as exc:
            raise ValueError("Malformed AERONET CSV.") from exc


def _rows(columns: tuple[str, ...], reader) -> Iterator[AeronetRow]:
    if [s.replace("_(", "(") for s in columns[:3]] != [
        "AERONET_Site",
        "Date(dd:mm:yyyy)",
        "Time(hh:mm:ss)",
    ]:
        raise ValueError("Unrecognized AERONET site/date/time columns.")
    found = False
    for row in reader:
        if not row:
            continue
        # SDA daily headers may end with a comma after the last named field.
        if columns[-1] == "" and len(row) + 1 == len(columns):
            row.append("")
        if len(row) != len(columns) or not row[0]:
            raise ValueError("Incomplete AERONET observation row.")
        timestamp = datetime.strptime(f"{row[1]} {row[2]}", "%d:%m:%Y %H:%M:%S")
        yield AeronetRow(
            row[0], timestamp.replace(tzinfo=UTC), columns, tuple(row)
        )
        found = True
    if not found:
        raise ValueError("No AERONET observations returned.")


def read_aeronet(path: str | Path) -> Iterator[AeronetRow]:
    """Yield native CSV records, retaining every original wavelength column.

    Args:
        path: Local unmodified V3 service response with if_no_html=1.

    Yields:
        A station record with the provider's UTC timestamp. Daily products
        can include neighboring dates. Filter dates after reading if needed.

    Raises:
        ValueError: The archive has no observations or malformed rows.
        OSError: The file cannot be opened.
    """
    with _table(Path(path)) as (_, _, rows):
        yield from rows


def _check_header(preamble, columns, query):
    source = "Moon" if query.illumination == "lunar" else "Sun"
    label = "AOD" if query.product == "AOD" else "SDA Retrieval"
    if query.illumination == "lunar":
        label = "Lunar AOD"
    if (
        f"AERONET Data Download (Version 3 Direct {source})" not in preamble
        or f"Version 3: {label} Level {query.level}" not in preamble
    ):
        raise ValueError(
            "AERONET returned a different product or quality level."
        )
    daily = any(name.startswith("N[") for name in columns)
    if daily != (query.averaging == "daily"):
        raise ValueError("AERONET returned a different averaging mode.")
    if query.product == "SDA":
        required = "Total_AOD_500nm[tau_a]" in columns
    else:
        required = any(re.fullmatch(r"AOD_[0-9]+nm", name) for name in columns)
    if not required:
        raise ValueError("Missing AERONET optical-depth columns.")


def _inspect(path: Path, query: AeronetQuery) -> dict:
    with _table(path) as (preamble, columns, rows):
        _check_header(preamble, columns, query)
        quality = columns.index("Data_Quality_Level")
        mode = "Measurement_Type(solar or lunar)"
        mode_index = columns.index(mode) if mode in columns else None
        sites = set()
        n = 0
        for row in rows:
            if row.values[quality] != "lev" + query.level.replace(".", ""):
                raise ValueError("Unexpected AERONET row quality level.")
            if (
                mode_index is not None
                and row.values[mode_index] != query.illumination
            ):
                raise ValueError("Unexpected AERONET row illumination.")
            if query.bbox is not None:
                west, south, east, north = query.bbox
                if not (
                    west <= row.numeric("Site_Longitude(Degrees)") <= east
                    and south <= row.numeric("Site_Latitude(Degrees)") <= north
                ):
                    raise ValueError(
                        "AERONET site falls outside the requested region."
                    )
            sites.add(row.site)
            n += 1
        if query.site is not None and sites != {query.site}:
            raise ValueError("AERONET returned a different site.")
        return {"sites": sorted(sites), "row_count": n, "preamble": preamble}


def download_aeronet(
    query: AeronetQuery,
    target: str | Path,
    *,
    expected_sha256: str | None = None,
) -> Path:
    """Download and validate an original response before replacing the target.

    Args:
        query: Site or regional selection, including product and date bounds.
        target: Local CSV path. Keep the adjacent provenance directory.
        expected_sha256: Optional digest from an earlier verified retrieval.
            Supply it to reject revised bytes for the same service URL.

    Returns:
        The downloaded file path, with a receipt readable by verify_download.

    Raises:
        ValueError: The SHA-256 is malformed, or the response is empty,
            malformed or inconsistent with the selection.
        DownloadError: The transfer fails or the replay digest differs.
        OSError: A local file or receipt cannot be written.
    """
    if expected_sha256 is not None and not re.fullmatch(
        r"[a-fA-F0-9]{64}", expected_sha256
    ):
        raise ValueError("Expected a 64-digit SHA-256 digest.")

    def inspect(path: Path, digest: str) -> dict:
        if expected_sha256 is not None and digest != expected_sha256.lower():
            raise _http.DownloadError("AERONET replay SHA-256 mismatch.")
        return _inspect(path, query)

    return _http.download(
        query.url,
        Path(target),
        source={
            "provider": "aeronet",
            "version": "3",
            "url": query.url,
            "selection": asdict(query),
            "data_usage": _POLICY,
        },
        inspect_file=inspect,
    )
