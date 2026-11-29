"""Discover NASA-hosted HTTPS science assets in the public CMR catalog."""

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from urllib.parse import urlencode

from particula.data.sources import _http

_CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"


@dataclass(frozen=True)
class EarthdataFile:
    """A downloadable science asset with its CMR identifiers and UTC bounds."""

    url: str
    granule_id: str
    collection_id: str
    title: str
    start: str | None
    end: str | None
    version: str | None
    citation: str
    query: dict[str, str]


def _assets(entry: dict, params: dict[str, str]) -> Iterator[EarthdataFile]:
    links = entry.get("links", [])
    collection = entry["collection_concept_id"]
    citation = next(
        (
            link["href"].split("?")[0]
            for link in links
            if link.get("href", "").startswith("https://doi.org/")
        ),
        f"https://cmr.earthdata.nasa.gov/search/concepts/{collection}.umm_json",
    )
    for link in links:
        url = link.get("href", "")
        if (
            link.get("inherited")
            or not link.get("rel", "").endswith("/data#")
            or not url.startswith("https://")
            or not (_http.https_host(url).endswith(".nasa.gov"))
        ):
            continue
        yield EarthdataFile(
            url,
            entry["id"],
            collection,
            entry["title"],
            entry.get("time_start"),
            entry.get("time_end"),
            params.get("version"),
            citation,
            dict(params),
        )


def _pages(params: dict, page_size: int) -> Iterator[dict]:
    url = _CMR + "?" + urlencode({**params, "page_size": page_size})
    headers: dict[str, str] = {}
    seen = set()
    while True:
        with _http.response(url, headers=headers) as stream:
            entries = json.load(stream)["feed"]["entry"]
            cursor = stream.headers.get("CMR-Search-After")
        if entries and cursor in seen:
            raise _http.DownloadError(
                "CMR returned a repeated pagination cursor."
            )
        yield from entries
        if len(entries) < page_size or not cursor:
            return
        seen.add(cursor)
        headers["CMR-Search-After"] = cursor


def search_earthdata(
    *,
    collection_id: str | None = None,
    short_name: str | None = None,
    version: str | None = None,
    start: str,
    end: str,
    bounding_box: Sequence[float] | None = None,
    page_size: int = 100,
) -> Iterator[EarthdataFile]:
    """Yield science files for a collection, UTC interval and optional region.

    Supply a version-specific collection concept ID, or a short name and
    version string (preserve leading zeros). Coordinates are west, south,
    east, north in degrees. Pagination continues as results are consumed.
    """
    if collection_id and not (short_name or version):
        params = {"collection_concept_id": collection_id}
    elif short_name and version and not collection_id:
        params = {"short_name": short_name, "version": version}
    else:
        raise ValueError(
            "Specify a collection ID or both short_name and version."
        )
    if not 1 <= page_size <= 2000:
        raise ValueError("CMR page_size must be between 1 and 2000.")
    params["temporal"] = f"{start},{end}"
    if bounding_box is not None:
        west, south, east, north = bounding_box
        if not (
            -180 <= west <= 180
            and -180 <= east <= 180
            and -90 <= south <= north <= 90
        ):
            raise ValueError("Invalid geographic bounding box.")
        params["bounding_box"] = ",".join(map(str, bounding_box))
    for entry in _pages(params, page_size):
        yield from _assets(entry, params)


def granule_file(granule_id: str) -> EarthdataFile:
    """Resolve a single-asset CMR granule for download by ID."""
    files = [
        asset
        for entry in _pages({"concept_id": granule_id}, 10)
        for asset in _assets(entry, {"concept_id": granule_id})
    ]
    if len(files) != 1:
        raise ValueError(
            "Expected one file. Select a science asset with search_earthdata."
        )
    return files[0]
