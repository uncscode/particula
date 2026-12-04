"""Public USGS one-arc-second DEM discovery and original-file acquisition."""

import math
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from particula.data.sources import _http

DATASET = "National Elevation Dataset (NED) 1 arc-second Current"
PRODUCTS = "https://tnmaccess.nationalmap.gov/api/v1/products"
SCIENCEBASE = "https://www.sciencebase.gov/catalog/item/"
TERMS = "USGS 3DEP public domain"
_NAME = re.compile(r"USGS_1_([ns]\d{2}[ew]\d{3})_(\d{8})\.tif", re.IGNORECASE)


def _bounds(box, *, footprint=False):
    if isinstance(box, (str, bytes)):
        raise ValueError("Supply four numeric geographic bounds.")
    try:
        w, s, e, n = map(float, box)
    except (TypeError, ValueError) as exc:
        raise ValueError("Supply west, south, east, north in degrees.") from exc
    if not all(map(math.isfinite, (w, s, e, n))) or not (w < e and s < n):
        raise ValueError(
            "Invalid bounds. Split a dateline-crossing box in two."
        )
    # Published raster footprints may overlap a geographic pole or dateline.
    if not footprint and not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError("Longitude or latitude outside geographic bounds.")
    return (w, s, e, n)


def _source_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{24}", value):
        raise ValueError("Expected an edition-specific ScienceBase source ID.")
    return value


@dataclass(frozen=True)
class TerrainTile:
    """One dated USGS GeoTIFF with bounds in degrees and size in bytes."""

    source_id: str
    download_url: str
    publication_date: str
    modified: str | None
    bounds: tuple[float, float, float, float]
    size_bytes: int | None
    citation: str
    vendor_metadata_url: str | None = None
    mask_url: str | None = None
    checksum: dict | None = None
    resolution_arcsec: int = 1

    def __post_init__(self):
        """Check edition identity before consuming catalog or saved JSON."""
        _source_id(self.source_id)
        match = _NAME.fullmatch(self.filename)
        if match is None:
            raise ValueError("Expected a dated USGS one-arc-second TIFF.")
        tile, edition = match.groups()
        url = (
            "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/"
            f"TIFF/historical/{tile.lower()}/{self.filename}"
        )
        if self.download_url != url or self.resolution_arcsec != 1:
            raise ValueError("Expected an original USGS edition URL.")
        date.fromisoformat(edition)
        date.fromisoformat(self.publication_date)
        object.__setattr__(self, "bounds", _bounds(self.bounds, footprint=True))
        if self.size_bytes is not None and (
            type(self.size_bytes) is not int or self.size_bytes < 0
        ):
            raise ValueError("Expected a nonnegative file size in bytes.")
        if self.mask_url and self.mask_url != self.download_url + ".msk":
            raise ValueError("External mask must belong to the selected TIFF.")

    @property
    def filename(self) -> str:
        """Original provider filename."""
        return urlsplit(self.download_url).path.rsplit("/", 1)[-1]

    @property
    def tile_id(self) -> str:
        """Geographic tile key, shared by editions."""
        return self.filename.split("_")[2].lower()

    @property
    def edition(self) -> str:
        """Provider edition date encoded in the original filename."""
        return self.filename[-12:-4]

    @property
    def metadata_url(self) -> str:
        """Edition-specific XML in USGS's staged-products archive."""
        return self.download_url[:-4] + ".xml"


def _tile(item):
    try:
        box = item["boundingBox"]
        bounds = tuple(box[k] for k in ("minX", "minY", "maxX", "maxY"))
        source_id = item["sourceId"]
        return TerrainTile(
            source_id=source_id,
            download_url=item["downloadURL"],
            publication_date=item["publicationDate"],
            modified=item.get("lastUpdated"),
            bounds=bounds,
            size_bytes=item.get("sizeInBytes"),
            citation=item.get("citation")
            or (
                f"U.S. Geological Survey, {item['title']}. "
                f"{SCIENCEBASE}{source_id}"
            ),
            vendor_metadata_url=item.get("vendorMetaUrl"),
            mask_url=next(
                (
                    v
                    for v in item.get("urls", {}).values()
                    if v.endswith(".msk")
                ),
                None,
            ),
            checksum=item.get("checksum"),
        )
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError(f"Invalid USGS tile metadata: {exc}") from exc


def search_usgs_3dep(*, bbox, resolution_arcsec: int = 1) -> list[TerrainTile]:
    """Preview current tiles for west, south, east, north in decimal degrees.

    No credentials or file transfers are needed. Each record identifies a
    dated edition. Provider-reported sizes may be unknown.
    """
    if resolution_arcsec != 1:
        raise ValueError("Supported resolution is one arc-second.")
    params = {
        "datasets": DATASET,
        "bbox": ",".join(map(str, _bounds(bbox))),
        "prodFormats": "GeoTIFF",
        "outputFormat": "JSON",
        "max": 100,
    }
    by_tile: dict[str, TerrainTile] = {}
    for items, more_pages in _pages(params):
        previous_count = len(by_tile)
        for item in items:
            tile = _tile(item)
            if by_tile.setdefault(tile.tile_id, tile) != tile:
                raise _http.DownloadError(
                    f"Conflicting editions: {tile.tile_id}"
                )
        if more_pages and previous_count and len(by_tile) == previous_count:
            raise _http.DownloadError("TNM pagination stalled.")
    if len({t.source_id for t in by_tile.values()}) != len(by_tile):
        raise _http.DownloadError("Conflicting tile identities in TNM catalog.")
    return sorted(by_tile.values(), key=lambda t: t.tile_id)


def _pages(params):
    offset = 0
    total = None
    while True:
        query = urlencode({**params, "offset": offset})
        page = _http.json_response(f"{PRODUCTS}?{query}")
        count, items = page.get("total"), page.get("items")
        if page.get("errors") or type(count) is not int or count < 0:
            raise _http.DownloadError(
                f"Invalid TNM search: {page.get('errors')}"
            )
        if not isinstance(items, list) or total not in (None, count):
            raise _http.DownloadError("TNM search changed during pagination.")
        total = count
        offset += len(items)
        if len(items) > params["max"] or offset > total:
            raise _http.DownloadError("Invalid TNM page length.")
        yield items, offset < total
        if offset == total:
            break
        if len(items) != params["max"]:
            raise _http.DownloadError("Incomplete TNM search page.")


def _resolve(source_id):
    item = _http.json_response(
        f"{SCIENCEBASE}{_source_id(source_id)}?format=json"
    )
    if item.get("id") != source_id:
        raise _http.DownloadError("ScienceBase returned a different edition.")
    links = item.get("webLinks", [])
    tiffs = [
        a
        for a in links
        if a.get("type") == "download"
        and a.get("uri", "").lower().endswith(".tif")
    ]
    if len(tiffs) != 1:
        raise _http.DownloadError("Expected one dated ScienceBase GeoTIFF.")
    dates = {d.get("type"): d.get("dateString") for d in item.get("dates", [])}
    asset = tiffs[0]
    return _tile(
        {
            "sourceId": source_id,
            "title": item.get("title"),
            "downloadURL": asset["uri"],
            "sizeInBytes": asset.get("length"),
            "boundingBox": item.get("spatial", {}).get("boundingBox", {}),
            "publicationDate": dates.get("Publication"),
            "lastUpdated": dates.get("Info"),
            "citation": item.get("citation"),
            "checksum": asset.get("checksum"),
            "urls": {
                str(i): a["uri"] for i, a in enumerate(links) if a.get("uri")
            },
        }
    )


def download_usgs_3dep(tile: TerrainTile | str, target: str | Path) -> Path:
    """Download a dated tile and companion metadata and return its TIFF path.

    Pass a search result or ScienceBase edition ID and a local TIFF filename.
    Existing originals are verified before reuse. The public USGS archive
    requires no credentials.
    """
    from particula.data.sources._usgs_transfer import acquire_tile

    record = _resolve(tile) if isinstance(tile, str) else tile
    return acquire_tile(record, Path(target), {})
