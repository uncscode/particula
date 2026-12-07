"""Retrieve PANGAEA tables and linked originals by explicit dataset DOI."""

import base64
import binascii
import re
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET  # noqa: S405

from particula.data.sources import _http

_DOI = re.compile(
    r"(?:(?:https://(?:doi\.org|doi\.pangaea\.de)/)|doi:)?"
    r"10\.1594/PANGAEA\.([1-9][0-9]*)",
    re.IGNORECASE,
)
_ENDPOINT = "https://doi.pangaea.de/"


@dataclass(frozen=True)
class PangaeaAsset:
    """Identify an original table export or a file linked in a data matrix.

    Attributes:
        filename: Provider filename including all extensions.
        url: HTTPS address of the selected original.
        size_bytes: Exact Content-Length for a named preview, when supplied.
        md5: Hex digest from the provider's Content-MD5 header, if present.
    """

    filename: str
    url: str
    size_bytes: int | None = None
    md5: str | None = None


@dataclass(frozen=True)
class PangaeaRecord:
    """Describe one DOI without transferring its observations.

    Attributes:
        doi: Canonical dataset DOI.
        kind: One of series, table, file-inventory or unsupported.
        citation: Dataset authors, year, title, publisher and persistent DOI.
        license: License URI or provider label, when available.
        access: Archive access condition, or unknown if omitted.
        parent_doi: Publication series DOI when supplied by the child.
        children: Dataset DOIs listed by a series, in archive order.
        assets: Table export and/or hosted originals available for selection.
    """

    doi: str
    kind: str
    citation: str
    license: str | None
    access: str
    parent_doi: str | None
    children: tuple[str, ...]
    assets: tuple[PangaeaAsset, ...]


def _doi(value: str) -> str:
    match = _DOI.fullmatch(value.strip())
    if not match:
        raise ValueError("Supply an explicit 10.1594/PANGAEA dataset DOI.")
    return "10.1594/PANGAEA." + match[1]


def _name(value: str) -> str:
    if (
        value in {"", ".", "..", ".particula-provenance"}
        or PureWindowsPath(value).drive
        or any(c in value for c in ("/", "\\", "\x00"))
    ):
        raise ValueError("Invalid PANGAEA filename.")
    return value


class _MatrixLinks(HTMLParser):
    """Read only download anchors inside the published data matrix."""

    def __init__(self) -> None:
        super().__init__()
        self.in_matrix = False
        self.assets: dict[str, PangaeaAsset] = {}

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if tag == "table":
            self.in_matrix = "dditable" in classes
        if self.in_matrix and tag == "a" and "dl-link" in classes:
            url = attributes.get("href") or ""
            parts = urlsplit(url)
            if parts.hostname in {"download.pangaea.de", "hs.pangaea.de"}:
                _http.https_host(url)
                filename = _name(unquote(parts.path.rsplit("/", 1)[-1]))
                self.assets[url] = PangaeaAsset(filename, url)

    def handle_endtag(self, tag: str) -> None:
        if tag == "table":
            self.in_matrix = False


def _metadata(url: str) -> ET.Element:
    with _http.response(url + "?format=metadata_panmd") as stream:
        try:
            root = ET.parse(stream).getroot()  # noqa: S314
        except ET.ParseError as exc:
            raise _http.DownloadError("Expected PANGAEA XML metadata.") from exc
    namespace = "{http://www.pangaea.de/MetaData}"
    if root.tag != namespace + "MetaData":
        raise ValueError("Unexpected PANGAEA metadata format.")
    for element in root.iter():
        element.tag = element.tag.removeprefix(namespace)
    return root


def _citation(root: ET.Element, doi: str) -> str:
    authors = [
        ", ".join(
            filter(None, (a.findtext("lastName"), a.findtext("firstName")))
        )
        for a in root.findall("citation/author")
    ]
    title = root.findtext("citation/title")
    year = root.findtext("citation/year")
    if not title or not year or not any(authors):
        raise ValueError("Incomplete PANGAEA dataset citation.")
    source = root.findtext("citation/source")
    publisher = f"{source}, PANGAEA" if source else "PANGAEA"
    return f"{'; '.join(authors)} ({year}): {title}. {publisher}, https://doi.org/{doi}"


def _file_matrix(root: ET.Element) -> bool:
    return any(
        col.get("type") == "filename"
        or (
            col.get("type") == "uri"
            and col.findtext("parameter/shortName") == "URL file"
        )
        for col in root.findall("matrixColumn")
    )


def _assets(url: str, record: dict, kind: str) -> tuple[PangaeaAsset, ...]:
    if (
        kind not in {"table", "file-inventory"}
        or record.get("loginOption") != "unrestricted"
    ):
        return ()
    name = record.get("filename")
    if not name:
        raise ValueError("Missing PANGAEA table name.")
    table = PangaeaAsset(_name(name + ".tab"), url + "?format=textfile")
    if kind == "table":
        return (table,)
    parser = _MatrixLinks()
    with _http.response(url + "?format=html") as stream:
        # The provider renders data rows on separate UTF-8 lines.
        for line in stream:
            parser.feed(line.decode("utf-8"))
    parser.close()
    return (table, *parser.assets.values())


def _select(assets: tuple[PangaeaAsset, ...], name: str | None) -> PangaeaAsset:
    matches = [item for item in assets if item.filename == name]
    if len(matches) != 1:
        raise ValueError(
            "Select one exact, unambiguous filename from the preview."
        )
    asset = matches[0]
    with _http.response(asset.url, method="HEAD") as stream:
        length = stream.headers.get("Content-Length")
        checksum = stream.headers.get("Content-MD5")
    if length is not None and not re.fullmatch("[0-9]+", length):
        raise ValueError("Invalid PANGAEA Content-Length.")
    digest = None
    if checksum is not None:
        try:
            digest = base64.b64decode(checksum, validate=True).hex()
        except binascii.Error as exc:
            raise ValueError("Invalid PANGAEA Content-MD5.") from exc
        if len(digest) != 32:
            raise ValueError("Invalid PANGAEA Content-MD5.")
    return replace(
        asset,
        size_bytes=int(length) if length is not None else None,
        md5=digest,
    )


def preview_pangaea(doi: str, *, filename: str | None = None) -> PangaeaRecord:
    """Resolve a dataset DOI and list its children or downloadable originals.

    Args:
        doi: PANGAEA DOI, optionally prefixed by doi: or a DOI resolver URL.
        filename: Optional exact original name. Request its headers to preview
            the advertised byte count and checksum without fetching the body.

    Returns:
        Citation and access conditions plus exact selectable filenames.
        A series lists child DOIs. A file inventory lists the table and
        hosted download links published in its HTML data matrix.

    Raises:
        ValueError: Invalid DOI or inconsistent dataset metadata.
        DownloadError: The archive request failed or returned invalid XML.
    """
    requested = _doi(doi)
    url = _ENDPOINT + requested
    root = _metadata(url)
    if _doi(root.findtext("citation/URI") or "") != requested:
        raise ValueError("PANGAEA returned a different DOI.")
    info = {
        e.attrib["key"]: e.attrib["value"]
        for e in root.findall("technicalInfo/entry")
    }
    children = tuple(
        _doi("10.1594/PANGAEA." + item.removeprefix("D"))
        for item in info.get("collectionChilds", "").split(",")
        if item
    )
    if info.get("hierarchyLevel") == "parent":
        kind = "series"
    elif info.get("mimeType") == "text/tab-separated-values":
        kind = "file-inventory" if _file_matrix(root) else "table"
    else:
        kind = "unsupported"
    parent = root.findtext("citation/parentURI")
    assets = _assets(url, info, kind)
    if filename is not None:
        assets = (_select(assets, filename),)
    return PangaeaRecord(
        doi=requested,
        kind=kind,
        citation=_citation(root, requested),
        license=root.findtext("license/URI") or root.findtext("license/label"),
        access=info.get("loginOption", "unknown"),
        parent_doi=_doi(parent) if parent else None,
        children=children,
        assets=assets,
    )


def download_pangaea(
    doi: str,
    directory: str | Path,
    *,
    filename: str | None = None,
    expected_sha256: str | None = None,
) -> Path:
    """Download one original and record its attribution and byte identity.

    Args:
        doi: Explicit dataset or child DOI. Select a child before downloading
            data from a publication series.
        directory: Destination root. Each dataset uses its numeric ID as a
            subdirectory and retains the original filename.
        filename: Exact name from the preview. Optional for a plain table.
        expected_sha256: Optional SHA-256 from a trusted earlier download.

    Returns:
        Path to the complete original with an adjacent verification receipt.

    Raises:
        ValueError: Invalid or ambiguous selection, DOI, metadata or digest.
        DownloadError: Access denied, transfer failure or digest mismatch.
    """
    if expected_sha256 is not None and not re.fullmatch(
        "[a-fA-F0-9]{64}", expected_sha256
    ):
        raise ValueError("Expected a hexadecimal SHA-256 digest.")
    record = preview_pangaea(doi)
    if record.kind == "series":
        raise ValueError("Select an explicit child DOI from this series.")
    if record.access != "unrestricted":
        raise _http.DownloadError(f"PANGAEA dataset access: {record.access}.")
    if filename is None and record.kind == "table":
        filename = record.assets[0].filename
    asset = _select(record.assets, filename)

    def check_digest(_path: Path, digest: str) -> dict:
        if expected_sha256 and digest != expected_sha256.lower():
            raise _http.DownloadError("PANGAEA original SHA-256 mismatch.")
        return {}

    return _http.download(
        asset.url,
        Path(directory) / record.doi.rsplit(".", 1)[1] / asset.filename,
        source={
            "provider": "pangaea",
            "doi": record.doi,
            "parent_doi": record.parent_doi,
            "citation": record.citation,
            "license": record.license,
            "access": record.access,
            "url": asset.url,
            "provider_size_bytes": asset.size_bytes,
            "provider_md5": asset.md5,
        },
        size=asset.size_bytes,
        expected_md5=asset.md5,
        record_etag=True,
        inspect_file=check_digest if expected_sha256 else None,
    )
