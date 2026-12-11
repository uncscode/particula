"""Discover and retrieve archived ACTRIS/EBAS mobility-size distributions."""

import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from particula.data.sources import _http
from particula.data.sources._ebas_spectrum import _identity, _reader, _utc

_API = "https://prod-actris-md.nilu.no/api/metadata/search"
_FILES = "https://thredds.nilu.no/thredds/fileServer/ebas_doi"
_PAGE_SIZE = 50
_COMPONENT_KEY = "variables.extra_metadata.insitu.ebas_component_name"


@dataclass(frozen=True)
class EbasRecord:
    """A DOI-addressed original from the ACTRIS metadata catalog.

    Attributes:
        doi: HTTPS DOI of a specific EBAS dataset.
        facility: ACTRIS facility identifier.
        instrument: Selected mobility instrument name.
        start: Catalog coverage start in UTC, in ISO format.
        end: Catalog coverage end in UTC, in ISO format.
        revision: Catalog content revision timestamp.
        size_bytes: Original NetCDF file size when advertised.
        citation: Provider's suggested dataset attribution.
        license: Catalog reuse license.
    """

    doi: str
    facility: str
    instrument: str
    start: str
    end: str
    revision: str
    size_bytes: int | None
    citation: str
    license: str

    def __post_init__(self) -> None:
        """Validate archive identity before using a saved selection."""
        if not re.fullmatch(
            r"https://doi\.org/10\.48597/[A-Z0-9]{4}-[A-Z0-9]{4}", self.doi
        ):
            raise ValueError("Expected an EBAS dataset DOI.")
        if self.size_bytes is not None and (
            type(self.size_bytes) is not int or self.size_bytes <= 0
        ):
            raise ValueError("Invalid EBAS file size.")
        if _utc(self.start) >= _utc(self.end):
            raise ValueError("Invalid EBAS catalog coverage.")

    @property
    def filename(self) -> str:
        """Return the provider's original NetCDF filename."""
        return self.doi.rsplit("/", 1)[1] + ".nc"

    @property
    def url(self) -> str:
        """Return the public NILU THREDDS file URL for this DOI."""
        code = self.filename
        return f"{_FILES}/{code[:2]}/{code[2:4]}/{code[5:7]}/{code}"


def _record(item, facility, instrument, first, stop):
    if item["facility"]["identifier"] != facility:
        return None
    matching = any(
        entry.get("instrument_name") == instrument
        and entry.get("extra_metadata", {})
        .get("insitu", {})
        .get("ebas_instrument_type")
        in ("dmps", "smps")
        and _utc(entry["validtime_start"]) < stop
        and first < _utc(entry["validtime_end"])
        for var in item["variables"]
        if var.get("extra_metadata", {}).get("insitu", {}).get("nc_varname")
        == "v_particle_number_size_distribution_amean"
        for entry in var.get("instrument", [])
    )
    if not matching:
        return None
    times = item["temporal_extent"]
    usage = item["usage_information"]
    for asset in item["distribution_information"]:
        if asset.get("data_format") != "netCDF download" or asset.get(
            "access_restriction", {}
        ).get("restricted", True):
            continue
        transfer = asset.get("transfersize", {})
        size = transfer.get("size") if transfer.get("unit") == "B" else None
        if isinstance(size, float) and size.is_integer():
            size = int(size)
        record = EbasRecord(
            item["identification"]["identifier"]["pid"],
            facility,
            instrument,
            times["time_period_begin"],
            times["time_period_end"],
            item["dataset_metadata"]["time_content_revised"],
            size,
            usage["citation"],
            usage["data_licence"],
        )
        if asset["dataset_url"] == record.url:
            return record
    return None


def search_ebas(
    start: str | datetime,
    end: str | datetime,
    *,
    facility: str = "9cxe",
    instrument: str = "NILU_DMPSmodel2_BIR",
) -> list[EbasRecord]:
    """Discover archived mobility-size files overlapping a half-open interval.

    Args:
        start: Inclusive timezone-aware start instant.
        end: Exclusive timezone-aware end instant.
        facility: ACTRIS facility code. The qualified pilot is Birkenes II.
        instrument: Exact EBAS mobility instrument name at the chosen facility.

    Returns:
        DOI-sorted records with public original assets and overlapping
        instrument coverage. An empty list means no matching catalog records.
        The downloader verifies Level 2 and the instrument against the file.

    Raises:
        ValueError: Invalid interval, facility or instrument.
        DownloadError: Incomplete catalog response or pagination failure.
    """
    first, stop = _utc(start), _utc(end)
    if first >= stop or not facility or not instrument:
        raise ValueError(
            "Supply a facility, instrument and increasing EBAS interval."
        )
    filters = [
        {"match": {"facility.identifier": facility}},
        {"match": {_COMPONENT_KEY: "particle_number_size_distribution"}},
        {"match_phrase": {"variables.instrument.instrument_name": instrument}},
        {
            "range": {
                "temporal_extent.time_period_begin": {"lt": stop.isoformat()}
            }
        },
        {
            "range": {
                "temporal_extent.time_period_end": {"gt": first.isoformat()}
            }
        },
    ]
    query = {
        "size": _PAGE_SIZE,
        "sort": [{"identification.identifier.pid.keyword": "asc"}],
        "query": {"bool": {"filter": filters}},
    }
    records = {}
    cursor = None
    while True:
        result = _http.json_response(_API, payload={"search": query})
        response = result.get("response", {})
        hits = response.get("hits", {}).get("hits")
        if (
            not isinstance(hits, list)
            or response.get("timed_out")
            or response.get("_shards", {}).get("failed")
        ):
            raise _http.DownloadError("Incomplete ACTRIS metadata search.")
        for hit in hits:
            record = _record(hit["_source"], facility, instrument, first, stop)
            if record:
                records[record.doi] = record
        if len(hits) < _PAGE_SIZE:
            return [records[k] for k in sorted(records)]
        token = hits[-1].get("sort")
        if not token or (cursor is not None and token <= cursor):
            raise _http.DownloadError(
                "ACTRIS catalog pagination did not advance."
            )
        cursor = query["search_after"] = token


def download_ebas(
    record: EbasRecord,
    directory: str | Path,
    *,
    expected_sha256: str | None = None,
) -> Path:
    """Download the original NetCDF and check its DOI, Level 2 and instrument.

    Args:
        record: ACTRIS record returned by search_ebas or saved for replay.
        directory: Destination directory for the original EBAS filename.
        expected_sha256: Optional 64-character digest from a prior retrieval.

    Returns:
        Verified local file with an adjacent provenance receipt containing
        its catalog revision, attribution, native file version and SHA-256.

    Raises:
        ValueError: Invalid digest, reader unavailable or wrong science file.
        DownloadError: Transfer or checksum validation failed.
    """
    if expected_sha256 is not None and not re.fullmatch(
        "[a-fA-F0-9]{64}", expected_sha256
    ):
        raise ValueError("Expected a hexadecimal SHA-256 digest.")
    ec = _reader()

    def inspect(path: Path, _sha256: str) -> dict:
        with ec.Dataset(path) as ds:
            metadata = _identity(ds)
            if (
                metadata["doi"] != record.doi
                or metadata["instrument"] != record.instrument
            ):
                raise ValueError(
                    "The EBAS file differs from the selected DOI or instrument."
                )
            # The catalog serializes milliseconds; EBAS can retain microseconds.
            catalog_revision = _utc(record.revision).isoformat(
                timespec="milliseconds"
            )
            file_revision = _utc(metadata["revision"]).isoformat(
                timespec="milliseconds"
            )
            if catalog_revision != file_revision:
                raise ValueError(
                    "The EBAS file revision differs from the catalog."
                )
            return {"file_metadata": metadata}

    return _http.download(
        record.url,
        Path(directory) / record.filename,
        size=record.size_bytes,
        expected_sha256=expected_sha256.lower() if expected_sha256 else None,
        record_etag=True,
        inspect_file=inspect,
        source={**asdict(record), "provider": "ebas", "url": record.url},
    )
