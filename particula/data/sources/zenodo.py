"""Recover original study files from the public Zenodo records API.

Use a concept DOI to discover versions and a numeric version record ID to
replay a study. File sizes and MD5 checksums come from the archive. Particula
computes SHA-256 during transfer for later offline verification.
"""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from unicodedata import normalize
from urllib.parse import quote

from particula.data.sources import _http
from particula.data.sources.provenance import verify_download

_API = "https://zenodo.org/api/records"
_IDENTIFIER = re.compile(
    r"(?:(?:https://doi\.org/|doi:)?10\.5281/zenodo\.)?([1-9][0-9]*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ZenodoFile:
    """Describe an original file available in a published version.

    Attributes:
        filename: Exact archive filename, including its extension and spaces.
        size_bytes: Advertised length in bytes. An empty file has size zero.
        checksum: Provider checksum as `md5:` followed by 32 hex digits.
    """

    filename: str
    size_bytes: int
    checksum: str


@dataclass(frozen=True)
class ZenodoRecord:
    """Identify one published dataset version and its downloadable files.

    Attributes:
        record_id: Numeric ID of this version as a string. Use it for replay.
        doi: DOI assigned to the version, suitable for citing the input.
        concept_doi: DOI shared by the dataset's versions.
        title: Dataset title supplied by the depositor.
        creators: Creator names in the order listed in the record.
        license: Archive license identifier, or None when absent.
        files: Available files in archive order. May be empty.
    """

    record_id: str
    doi: str
    concept_doi: str
    title: str
    creators: tuple[str, ...]
    license: str | None
    files: tuple[ZenodoFile, ...]


def _record_id(identifier: str | int) -> str:
    match = _IDENTIFIER.fullmatch(str(identifier).strip())
    if not match:
        raise ValueError("Supply a Zenodo record ID or 10.5281/zenodo DOI.")
    return match[1]


def _file(entry: dict) -> ZenodoFile:
    name = entry["key"]
    size = entry["size"]
    checksum = entry["checksum"]
    if (
        not isinstance(name, str)
        or not name
        or name in {".", "..", ".particula-provenance"}
        or PureWindowsPath(name).drive
        or any(c in name for c in ("/", "\\", "\x00"))
    ):
        raise ValueError("Invalid Zenodo filename.")
    if type(size) is not int or size < 0:
        raise ValueError("Invalid Zenodo file size.")
    if not re.fullmatch(r"md5:[a-fA-F0-9]{32}", checksum):
        raise ValueError("Expected a Zenodo MD5 checksum.")
    return ZenodoFile(name, size, checksum.lower())


def preview_zenodo(identifier: str | int) -> ZenodoRecord:
    """Resolve a record ID or Zenodo DOI and list files without downloading.

    Args:
        identifier: Positive numeric record ID or Zenodo DOI of the form
            `10.5281/zenodo.N`. A DOI may include a `doi:` prefix or a
            `https://doi.org/` prefix. A concept DOI selects the current
            published version at the time of the request.

    Returns:
        A version-specific record with attribution, license and file metadata.
        Save its record_id and selected filenames for repeatable retrieval.

    Raises:
        ValueError: The identifier is invalid or the provider returned
            inconsistent or incomplete record metadata.
        DownloadError: The archive request failed or yielded invalid JSON.
    """
    requested = _record_id(identifier)
    data = _http.json_response(f"{_API}/{requested}")
    try:
        record_id = _record_id(data["id"])
        concept_id = _record_id(data["conceptrecid"])
        if requested not in (record_id, concept_id):
            raise ValueError("Zenodo returned an unrelated record.")
        metadata = data["metadata"]
        files = tuple(_file(entry) for entry in data.get("files", []))
        if len({file.filename for file in files}) != len(files):
            raise ValueError("Duplicate filenames in Zenodo record.")
        return ZenodoRecord(
            record_id,
            data["doi"],
            data.get("conceptdoi") or f"10.5281/zenodo.{concept_id}",
            metadata["title"],
            tuple(creator["name"] for creator in metadata["creators"]),
            (metadata.get("license") or {}).get("id"),
            files,
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete Zenodo record metadata.") from exc


def _check_destination_names(
    directory: Path, filenames: Sequence[str], record: ZenodoRecord
) -> None:
    """Check exact archive names against the destination's filesystem rules."""
    directory.mkdir(parents=True, exist_ok=True)
    existing = {entry.name for entry in directory.iterdir()}
    # A normalized directory listing can match the requested spelling even if
    # the existing file was retrieved under a different original spelling.
    spellings = Counter(normalize("NFC", f.filename) for f in record.files)
    # Probe on the same filesystem. Case and Unicode equivalence can vary by
    # mounted volume, even on the same operating system.
    with TemporaryDirectory(dir=directory) as scratch:
        probe = Path(scratch)
        (probe / ".particula-provenance").mkdir()
        for name in filenames:
            target = directory / name
            ambiguous = (
                name not in existing or spellings[normalize("NFC", name)] > 1
            )
            if ambiguous and target.exists():
                try:
                    receipt = verify_download(target)
                except (ValueError, OSError) as exc:
                    raise ValueError(
                        f"Filename aliases an existing entry: {name}"
                    ) from exc
                if (receipt.get("provider"), receipt.get("record_id")) != (
                    "zenodo",
                    record.record_id,
                ):
                    raise ValueError(
                        f"Existing file belongs to another record: {name}"
                    )
            try:
                (probe / name).touch(exist_ok=False)
            except FileExistsError as exc:
                raise ValueError(
                    f"Filename collision on the destination filesystem: {name}"
                ) from exc


def download_zenodo_files(
    identifier: str | int, filenames: Sequence[str], directory: str | Path
) -> list[Path]:
    """Retrieve named files from one pinned Zenodo version into directory/ID.

    Args:
        identifier: Numeric version ID or Zenodo version DOI. Use the
            record_id from preview_zenodo after discovering a concept DOI.
        filenames: Nonempty sequence of distinct, exact archive filenames.
        directory: Destination root. Files retain their original names in
            a subdirectory named for the numeric version ID.

    Returns:
        Paths in the requested order. Each file has a SHA-256 receipt in
        the adjacent `.particula-provenance/` directory for verify_download.

    Raises:
        ValueError: The record is invalid, the identifier selects a concept,
            or a filename is missing, repeated, unavailable or aliases
            another filename on the destination filesystem.
        DownloadError: A request failed or the bytes differ from the
            advertised size or MD5. Earlier verified files remain on disk
            if a later transfer fails. Retry using the same version ID.
        OSError: A local file or receipt could not be written.
    """
    record = preview_zenodo(identifier)
    if record.record_id != _record_id(identifier):
        raise ValueError(
            f"Pin the version first: use record {record.record_id}."
        )
    if isinstance(filenames, str) or not filenames:
        raise ValueError("Supply a sequence of one or more filenames.")
    if len(set(filenames)) != len(filenames):
        raise ValueError("Select each filename once.")
    entries = {file.filename: file for file in record.files}
    missing = set(filenames).difference(entries)
    if missing:
        raise ValueError(
            f"Files unavailable in {record.doi}: {sorted(missing)}"
        )
    destination = Path(directory) / record.record_id
    _check_destination_names(destination, filenames, record)
    paths = []
    for name in filenames:
        file = entries[name]
        url = f"{_API}/{record.record_id}/files/{quote(name, safe='')}/content"
        paths.append(
            _http.download(
                url,
                destination / name,
                size=file.size_bytes,
                expected_md5=file.checksum.removeprefix("md5:"),
                source={
                    "provider": "zenodo",
                    "record_id": record.record_id,
                    "doi": record.doi,
                    "concept_doi": record.concept_doi,
                    "title": record.title,
                    "creators": record.creators,
                    "license": record.license,
                    "provider_checksum": file.checksum,
                    "url": url,
                },
            )
        )
    return paths
