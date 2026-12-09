"""Retrieve NOAA NEXRAD Level II volumes for a station and UTC window."""

import base64
import gzip
import re
import struct
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path

from particula.data.sources import _http, _s3

_BUCKET = "https://unidata-nexrad-level2.s3.amazonaws.com"
_CITATION = (
    "NOAA National Weather Service Radar Operations Center (1991), NOAA Next "
    "Generation Radar (NEXRAD) Level 2 Base Data. NOAA NCEI."
)
_DOI = "https://doi.org/10.7289/V5W9574V"
_KEY = re.compile(
    r"(?P<year>[0-9]{4})/(?P<month>[0-9]{2})/(?P<day>[0-9]{2})/"
    r"(?P<station>[A-Z][A-Z0-9]{3})/(?P=station)(?P=year)(?P=month)(?P=day)"
    r"_(?P<clock>[0-9]{6})(?:_V[0-9]{2})?(?:\.gz)?"
)
_HEADER = struct.Struct(">12sII4s")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _key_time(key: str) -> datetime:
    match = _KEY.fullmatch(key)
    if match is None:
        raise ValueError(
            "Expected a station-specific NEXRAD Level II volume key."
        )
    stamp = "".join(match[name] for name in ("year", "month", "day", "clock"))
    return datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=UTC)


@dataclass(frozen=True)
class NexradVolume:
    """Identify one archived Level II object for replay.

    Attributes:
        key: Original NOAA archive key with UTC date, radar and filename.
        size_bytes: Advertised object length in bytes.
        etag: Unquoted S3 entity tag identifying the selected object.
    """

    key: str
    size_bytes: int
    etag: str

    def __post_init__(self) -> None:
        """Validate catalog records and saved selections before download."""
        _key_time(self.key)
        if type(self.size_bytes) is not int or self.size_bytes < _HEADER.size:
            raise ValueError("Invalid NEXRAD volume size.")
        if not re.fullmatch(r"[0-9a-f]{32}(?:-[1-9][0-9]*)?", self.etag):
            raise ValueError("Invalid NEXRAD object ETag.")

    @property
    def station(self) -> str:
        """Return the four-character archive station ID."""
        return self.key.split("/")[3]

    @property
    def scan_time(self) -> datetime:
        """Return the UTC volume start in the key, at one-second resolution."""
        return _key_time(self.key)

    @property
    def filename(self) -> str:
        """Return the original archive basename, including any gzip suffix."""
        return self.key.rsplit("/", 1)[1]


def _utc(value: str | datetime) -> datetime:
    instant = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(instant, datetime) or instant.utcoffset() is None:
        raise ValueError("Supply a timezone-aware datetime or ISO timestamp.")
    return instant.astimezone(UTC)


def search_nexrad(
    station: str,
    start: str | datetime,
    end: str | datetime,
) -> list[NexradVolume]:
    """List archived volume starts in a half-open UTC interval.

    Args:
        station: Four-character radar identifier, such as KIWA.
        start: Inclusive timezone-aware start, as a datetime or ISO string.
        end: Exclusive timezone-aware end. The interval may cross midnight.

    Returns:
        Volumes sorted by archive start and key. An empty list means the
        archive has no volume starts in the interval. A volume can contain
        rays acquired after the interval ends.

    Raises:
        ValueError: Malformed station, time interval or archive record.
        DownloadError: The archive listing failed or was incomplete.
    """
    station = station.upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9]{3}", station):
        raise ValueError("Expected a four-character radar identifier.")
    first, stop = _utc(start), _utc(end)
    if first >= stop:
        raise ValueError("The end must follow the start.")
    day = first.date()
    last_day = (stop - timedelta(microseconds=1)).date()
    volumes = []
    while day <= last_day:
        prefix = f"{day:%Y/%m/%d}/{station}/"
        for item in _s3.list_objects(_BUCKET, prefix):
            key = item.findtext(_s3.NS + "Key", "")
            if not key.startswith(prefix) or not _KEY.fullmatch(key):
                continue
            if first <= _key_time(key) < stop:
                volumes.append(
                    NexradVolume(
                        key,
                        int(item.findtext(_s3.NS + "Size", "")),
                        item.findtext(_s3.NS + "ETag", "").strip('"'),
                    )
                )
        if day == last_day:
            break
        day += timedelta(days=1)
    return sorted(volumes, key=lambda vol: (vol.scan_time, vol.key))


def _header(path: Path, volume: NexradVolume) -> dict:
    opener = gzip.open if volume.filename.endswith(".gz") else open
    with opener(path, "rb") as stream:
        header = stream.read(_HEADER.size)
    if len(header) != _HEADER.size:
        raise ValueError("Truncated NEXRAD volume header.")
    name, day, ms, radar = _HEADER.unpack(header)
    if not re.fullmatch(rb"(?:AR2V[0-9]{4}|ARCHIVE2)\.[0-9]{3}", name):
        raise ValueError("Invalid Archive II volume header.")
    if (
        not 1 <= day <= (datetime.max.date() - _EPOCH.date()).days + 1
        or ms >= 86_400_000
    ):
        raise ValueError("Invalid NEXRAD header timestamp.")
    instant = _EPOCH + timedelta(days=day - 1, milliseconds=ms)
    station = radar.strip(b"\0 ").decode("ascii") or None
    legacy = name.startswith(b"ARCHIVE2.")
    if station != volume.station and not (legacy and station is None):
        raise ValueError(
            "Volume header station differs from the selected radar."
        )
    matches_time = instant.replace(microsecond=0) == volume.scan_time
    if not legacy and not matches_time:
        raise ValueError("Volume header time differs from the selected scan.")
    return {
        "archive_header": name.decode("ascii"),
        "header_station": station,
        "header_time": instant.isoformat(),
        "header_time_matches_key": matches_time,
    }


@cache
def _crc64_table() -> tuple[int, ...]:
    """Build the reflected CRC-64/NVME byte table used by Amazon S3."""
    table = []
    for index in range(256):
        value = index
        for _ in range(8):
            value = (value >> 1) ^ (0x9A6C9329AC4BC9B5 if value & 1 else 0)
        table.append(value)
    return tuple(table)


def _crc64nvme(path: Path) -> str:
    mask = (1 << 64) - 1
    crc = mask
    table = _crc64_table()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            for byte in block:
                crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return base64.b64encode((crc ^ mask).to_bytes(8, "big")).decode("ascii")


def download_nexrad(
    volume: NexradVolume,
    directory: str | Path,
    *,
    expected_sha256: str | None = None,
) -> Path:
    """Fetch a selected original and verify its checksum and Archive II header.

    Args:
        volume: Entry from discovery or a saved selection.
        directory: Destination for the original archive filename.
        expected_sha256: Optional local SHA-256 recorded on a previous run.

    Returns:
        Original file path. Its receipt includes key and header timestamps,
        station, object identity and SHA-256. Older ARCHIVE2 files may lack
        a header station and use a header time distinct from the key.

    Raises:
        ValueError: The digest or radar header is invalid or inconsistent.
        DownloadError: The object changed, the transfer failed, or the bytes
            did not match the selected size or checksum.
    """
    if expected_sha256 is not None and not re.fullmatch(
        "[a-fA-F0-9]{64}", expected_sha256
    ):
        raise ValueError("Expected a hexadecimal SHA-256 digest.")
    url = f"{_BUCKET}/{volume.key}"
    condition = {"If-Match": f'"{volume.etag}"'}
    with _http.response(
        url,
        method="HEAD",
        headers={**condition, "x-amz-checksum-mode": "ENABLED"},
    ) as response:
        crc = response.headers.get("x-amz-checksum-crc64nvme")

    def inspect(path: Path, _sha256: str) -> dict:
        if crc and _crc64nvme(path) != crc:
            raise _http.DownloadError("NEXRAD provider CRC-64/NVME mismatch.")
        return {"provider_crc64nvme": crc, **_header(path, volume)}

    return _http.download(
        url,
        Path(directory) / volume.filename,
        size=volume.size_bytes,
        headers=condition,
        expected_md5=volume.etag if "-" not in volume.etag else None,
        expected_sha256=expected_sha256.lower() if expected_sha256 else None,
        inspect_file=inspect,
        source={
            "provider": "nexrad",
            "key": volume.key,
            "station": volume.station,
            "scan_time": volume.scan_time.isoformat(),
            "etag": volume.etag,
            "url": url,
            "citation": _CITATION,
            "doi": _DOI,
            "access": "NOAA public archive",
            "reuse_terms": "Cite the dataset, subset used and access date.",
        },
    )
