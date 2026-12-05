"""Preview and retrieve version-specific files from public Zenodo records."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from urllib.parse import quote

from particula.data.sources import _http

_API = "https://zenodo.org/api/records"
_IDENTIFIER = re.compile(
    r"(?:(?:https://doi\.org/|doi:)?10\.5281/zenodo\.)?([1-9][0-9]*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ZenodoFile:
    """One original file, with its byte count and provider checksum."""

    filename: str
    size_bytes: int
    checksum: str


@dataclass(frozen=True)
class ZenodoRecord:
    """A resolved version and its available original files."""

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

    A concept DOI resolves to the current published version. Save record_id
    or doi from this preview to reproduce the selection later.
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


def download_zenodo_files(
    identifier: str | int, filenames: Sequence[str], directory: str | Path
) -> list[Path]:
    """Retrieve named files from one pinned Zenodo version into directory/ID.

    Use a version DOI or record ID from preview_zenodo. Each original file
    receives an offline-verifiable receipt after its size and MD5 match.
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
    paths = []
    for name in filenames:
        file = entries[name]
        url = f"{_API}/{record.record_id}/files/{quote(name, safe='')}/content"
        paths.append(
            _http.download(
                url,
                Path(directory) / record.record_id / name,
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
