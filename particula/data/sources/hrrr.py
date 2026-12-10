"""Select instantaneous transport fields from NOAA's hourly HRRR archive."""

import hashlib
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from particula.data.sources import _http

_ARCHIVE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
_CATALOG = "https://registry.opendata.aws/noaa-hrrr-pds/"
# GRIB2 discipline 0, parameter category and number (WMO Code Table 4.2).
_PARAMETERS = {
    "TMP": (0, 0),
    "DPT": (0, 6),
    "SPFH": (1, 0),
    "RH": (1, 1),
    "UGRD": (2, 2),
    "VGRD": (2, 3),
    "PRES": (3, 0),
    "HGT": (3, 5),
}


@dataclass(frozen=True)
class HrrrMessage:
    """Identify one instantaneous GRIB2 field and its immutable selection.

    Attributes:
        cycle: UTC model initialization in ISO format.
        lead: Forecast lead in hours (zero denotes the analysis).
        domain: Archive region, conus or alaska.
        product: Hourly surface (wrfsfc) or pressure-level (wrfprs) product.
        variable: NOAA inventory parameter mnemonic.
        level: Exact inventory level, e.g. "10 m above ground" or "850 mb".
        key: Original archive-relative parent GRIB2 filename and path.
        etag: Quoted entity tag for conditional access to the parent object.
        parent_size: Original parent file length in bytes.
        index_sha256: SHA-256 of the original wgrib2 inventory bytes.
        start: First byte in the parent, zero based and inclusive.
        stop: Exclusive byte offset in the parent.
    """

    cycle: str
    lead: int
    domain: str
    product: str
    variable: str
    level: str
    key: str
    etag: str
    parent_size: int
    index_sha256: str
    start: int
    stop: int

    @property
    def size_bytes(self) -> int:
        """Return the selected message length in bytes."""
        return self.stop - self.start

    @property
    def valid_time(self) -> str:
        """Return the UTC instant represented by this field in ISO format."""
        return (
            datetime.fromisoformat(self.cycle) + timedelta(hours=self.lead)
        ).isoformat()


def _level(level: str) -> tuple[str, int]:
    if level == "surface":
        return "surface", 0
    match = (
        re.fullmatch(r"([0-9]+) (m above ground|mb)", level)
        if isinstance(level, str)
        else None
    )
    if not match:
        raise ValueError("Select surface, N m above ground, or N mb.")
    kind = (
        "heightAboveGround" if match[2] == "m above ground" else "isobaricInhPa"
    )
    return kind, int(match[1])


def _bounds(
    index: bytes, size: int, stamp: str, lead: int, variable: str, level: str
):
    offsets: list[int] = []
    matches = []
    steps = {"anl", "0 hour fcst"} if lead == 0 else {f"{lead} hour fcst"}
    for i, row in enumerate(index.decode("ascii").splitlines()):
        fields = row.split(":")
        if (
            len(fields) < 7
            or fields[0] != str(i + 1)
            or not fields[1].isdigit()
            or fields[2] != f"d={stamp}"
        ):
            raise _http.DownloadError("Invalid or incomplete HRRR inventory.")
        offset = int(fields[1])
        if (
            (i == 0 and offset != 0)
            or (i > 0 and offset <= offsets[-1])
            or offset >= size
        ):
            raise _http.DownloadError("Invalid HRRR inventory offsets.")
        offsets.append(offset)
        if fields[3:5] == [variable, level] and fields[5] in steps:
            matches.append(i)
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one matching instantaneous HRRR field."
        )
    offsets.append(size)
    (i,) = matches
    return offsets[i], offsets[i + 1]


def preview_hrrr(
    cycle: str | datetime,
    lead: int,
    variable: str,
    level: str,
    *,
    domain: str = "conus",
    product: str = "wrfsfc",
) -> HrrrMessage:
    """Locate one field without downloading its parent or payload.

    Args:
        cycle: Timezone-aware initialization time on a whole UTC hour.
        lead: Nonnegative integer forecast lead in hours.
        variable: UGRD, VGRD, TMP, DPT, SPFH, RH, PRES or HGT.
        level: NOAA inventory label for surface, height in m or pressure in mb.
        domain: NOAA archive domain (conus or alaska).
        product: Hourly surface (wrfsfc) or pressure-level (wrfprs) GRIB2.

    Returns:
        Replayable selection with byte bounds and identities of both sources.

    Raises:
        ValueError: Invalid request, absent field or ambiguous selection.
        DownloadError: Archive unavailable or inconsistent.
    """
    instant = datetime.fromisoformat(cycle) if isinstance(cycle, str) else cycle
    if not isinstance(instant, datetime) or instant.utcoffset() is None:
        raise ValueError("Supply a timezone-aware HRRR initialization time.")
    instant = instant.astimezone(UTC)
    if instant.minute or instant.second or instant.microsecond:
        raise ValueError("The HRRR cycle must be a whole UTC hour.")
    if type(lead) is not int or not 0 <= lead <= 99:
        raise ValueError("HRRR lead must be an integer from 0 to 99 hours.")
    if domain not in ("conus", "alaska") or product not in ("wrfsfc", "wrfprs"):
        raise ValueError("Unknown HRRR domain or hourly product.")
    if not isinstance(variable, str) or variable not in _PARAMETERS:
        raise ValueError("Unknown HRRR transport variable.")
    _level(level)
    suffix = ".ak.grib2" if domain == "alaska" else ".grib2"
    key = (
        f"hrrr.{instant:%Y%m%d}/{domain}/"
        f"hrrr.t{instant:%H}z.{product}f{lead:02d}{suffix}"
    )
    url = f"{_ARCHIVE}/{key}"
    with _http.response(url, method="HEAD") as response:
        size = int(response.headers.get("Content-Length", "0"))
        etag = response.headers.get("ETag", "")
    if size <= 0 or not re.fullmatch(r'"[a-f0-9]{32}(?:-[0-9]+)?"', etag):
        raise _http.DownloadError("Missing HRRR parent object identity.")
    with _http.response(url + ".idx") as response:
        index = response.read()
        index_tag = response.headers.get("ETag", "").strip('"')
        if re.fullmatch(r"[a-f0-9]{32}", index_tag) and (
            hashlib.md5(index, usedforsecurity=False).hexdigest() != index_tag
        ):
            raise _http.DownloadError("HRRR inventory checksum mismatch.")
    start, stop = _bounds(
        index, size, f"{instant:%Y%m%d%H}", lead, variable, level
    )
    return HrrrMessage(
        instant.isoformat(),
        lead,
        domain,
        product,
        variable,
        level,
        key,
        etag,
        size,
        hashlib.sha256(index).hexdigest(),
        start,
        stop,
    )


def _inspect(path: Path, message: HrrrMessage) -> dict:
    try:
        import eccodes as ec
    except ImportError:
        raise ValueError(
            "Install the GRIB reader with pip install 'particula[hrrr]'."
        ) from None
    with path.open("rb") as stream:
        header = stream.read(16)
        if len(header) < 16:
            raise _http.DownloadError("Incomplete GRIB2 header.")
        stream.seek(-4, 2)
        if (
            header[:4] != b"GRIB"
            or header[7:8] != b"\x02"
            or int.from_bytes(header[8:16], "big") != message.size_bytes
            or stream.read() != b"7777"
        ):
            raise _http.DownloadError(
                "Range is not one complete GRIB2 message."
            )
        stream.seek(0)
        try:
            handle = ec.codes_grib_new_from_file(stream)
        except ec.CodesInternalError as exc:
            raise _http.DownloadError("Invalid HRRR GRIB2 message.") from exc
        if handle is None:
            raise _http.DownloadError("Could not decode HRRR GRIB2 message.")
        try:

            def get(key):
                return ec.codes_get(handle, key)

            category, number = _PARAMETERS[message.variable]
            level_type, level = _level(message.level)
            cycle = datetime.fromisoformat(message.cycle)
            valid = datetime.fromisoformat(message.valid_time)
            expected = {
                "discipline": 0,
                "parameterCategory": category,
                "parameterNumber": number,
                "typeOfLevel": level_type,
                "level": level,
                "stepType": "instant",
                "dataDate": int(cycle.strftime("%Y%m%d")),
                "dataTime": cycle.hour * 100,
                "validityDate": int(valid.strftime("%Y%m%d")),
                "validityTime": valid.hour * 100,
            }
            if any(get(k) != v for k, v in expected.items()):
                raise _http.DownloadError(
                    "Decoded HRRR field differs from the inventory selection."
                )
            grid_keys = (
                "gridType",
                "gridDefinitionTemplateNumber",
                "md5Section3",
                "Nx",
                "Ny",
                "DxInMetres",
                "DyInMetres",
                "scanningMode",
                "resolutionAndComponentFlags",
                "shapeOfTheEarth",
                "latitudeOfFirstGridPointInDegrees",
                "longitudeOfFirstGridPointInDegrees",
                "LaDInDegrees",
                "LoVInDegrees",
                "orientationOfTheGridInDegrees",
                "Latin1InDegrees",
                "Latin2InDegrees",
                "projectionCentreFlag",
            )
            # Flag table 3.3, bit 5, applies to Lambert and polar grids.
            relative = get("resolutionAndComponentFlags") & 0x08
            return {
                "grid": {
                    k: get(k)
                    for k in grid_keys
                    if ec.codes_is_defined(handle, k)
                },
                "wind_orientation": "grid-relative"
                if relative
                else "earth-relative",
                "units": get("units"),
            }
        except ec.CodesInternalError as exc:
            raise _http.DownloadError("Invalid HRRR field metadata.") from exc
        finally:
            ec.codes_release(handle)


def download_hrrr(
    message: HrrrMessage,
    directory: str | Path,
    *,
    expected_sha256: str | None = None,
) -> Path:
    """Fetch one original GRIB2 message and verify its field and times.

    Args:
        message: Selection from preview_hrrr or its saved dataclass fields.
        directory: Local root for date- and domain-specific files.
        expected_sha256: Optional SHA-256 of the previously selected bytes.

    Returns:
        Local GRIB2 path with an adjacent provenance receipt for offline replay.

    Raises:
        ValueError: Invalid checksum, selection, or missing ecCodes reader.
        DownloadError: Stale inventory, failed transfer, or incorrect field.
    """
    if expected_sha256 is not None and not re.fullmatch(
        r"[a-fA-F0-9]{64}", expected_sha256
    ):
        raise ValueError("Expected a hexadecimal SHA-256 digest.")
    current = preview_hrrr(
        message.cycle,
        message.lead,
        message.variable,
        message.level,
        domain=message.domain,
        product=message.product,
    )
    if current != message:
        raise _http.DownloadError(
            "HRRR inventory or parent changed. Preview the selection again."
        )
    span = f"{current.start}-{current.stop - 1}"
    url = f"{_ARCHIVE}/{current.key}"
    parent = Path(directory) / current.key
    target = parent.with_suffix(f".bytes-{span}.grib2")
    return _http.download(
        url,
        target,
        size=current.size_bytes,
        headers={"Range": f"bytes={span}", "If-Match": current.etag},
        expected_content_range=f"bytes {span}/{current.parent_size}",
        expected_sha256=expected_sha256.lower() if expected_sha256 else None,
        inspect_file=lambda path, _: _inspect(path, current),
        source={
            **asdict(current),
            "provider": "hrrr",
            "url": url,
            "index_url": url + ".idx",
            "valid_time": current.valid_time,
            "citation": f"NOAA High-Resolution Rapid Refresh Model, {_CATALOG}",
            "reuse_terms": "Attribute NOAA and identify modifications.",
        },
    )
