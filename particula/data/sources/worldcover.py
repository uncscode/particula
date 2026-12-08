"""Discover and replay original ESA WorldCover 2021 v200 Map tiles."""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

from particula.data.sources import _http
from particula.data.sources.usgs_3dep import _bounds
from particula.data.sources.usgs_terrain import _rasterio

_BUCKET = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
_PREFIX = "v200/2021/map/ESA_WorldCover_10m_2021_v200_"
_TILE_ID = re.compile(r"([NS])([0-9]{2})([EW])([0-9]{3})")
_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_CITATION = "Zanaga et al. (2022), ESA WorldCover 10 m 2021 v200"
_DOI = "https://doi.org/10.5281/zenodo.7254221"


def _edition(year: int, version: str) -> None:
    if type(year) is not int or year != 2021 or version != "v200":
        raise ValueError("Supported WorldCover edition is 2021 v200.")


def _tile_bounds(tile_id: str) -> tuple[int, int, int, int]:
    match = _TILE_ID.fullmatch(tile_id)
    if not match:
        raise ValueError("Invalid WorldCover tile ID.")
    ns, lat, ew, lon = match.groups()
    south = int(lat) * (1 if ns == "N" else -1)
    west = int(lon) * (1 if ew == "E" else -1)
    if (
        not (-90 <= south < 90 and -180 <= west < 180)
        or south % 3
        or west % 3
        or (ns == "S" and south == 0)
        or (ew == "W" and west == 0)
    ):
        raise ValueError("Invalid WorldCover grid origin.")
    return west, south, west + 3, south + 3


@dataclass(frozen=True)
class WorldCoverTile:
    """Identify an original Map GeoTIFF for replay.

    Attributes:
        tile_id: Southwest corner identifier, for example N33W114.
        year: Land-cover observation year.
        version: Archive algorithm version.
        size_bytes: Exact size in the ESA public bucket, in bytes.
        etag: Unquoted S3 entity tag identifying the listed object.
    """

    tile_id: str
    year: int
    version: str
    size_bytes: int
    etag: str

    def __post_init__(self) -> None:
        """Check edition and object identity, including saved selections."""
        _edition(self.year, self.version)
        _tile_bounds(self.tile_id)
        if type(self.size_bytes) is not int or self.size_bytes <= 0:
            raise ValueError("Invalid WorldCover file size.")
        if not re.fullmatch(r"[0-9a-f]{32}(?:-[1-9][0-9]*)?", self.etag):
            raise ValueError("Invalid WorldCover S3 ETag.")

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        """Return west, south, east and north tile edges in WGS84 degrees."""
        return _tile_bounds(self.tile_id)

    @property
    def filename(self) -> str:
        """Return the original Map GeoTIFF filename."""
        return (
            f"ESA_WorldCover_10m_{self.year}_{self.version}_"
            f"{self.tile_id}_Map.tif"
        )

    @property
    def url(self) -> str:
        """Return the public HTTPS address for this edition and layer."""
        return f"{_BUCKET}/{self.version}/{self.year}/map/{self.filename}"


def _list_objects(prefix: str):
    params = {"list-type": "2", "prefix": prefix}
    seen = set()
    while True:
        with _http.response(f"{_BUCKET}/?{urlencode(params)}") as response:
            try:
                page = ET.parse(response).getroot()  # noqa: S314
            except ET.ParseError as exc:
                raise _http.DownloadError(
                    "Invalid WorldCover listing."
                ) from exc
        if (
            page.tag != _NS + "ListBucketResult"
            or page.findtext(_NS + "Prefix") != prefix
        ):
            raise _http.DownloadError("Unexpected WorldCover listing.")
        yield from page.findall(_NS + "Contents")
        truncated = page.findtext(_NS + "IsTruncated")
        if truncated == "false":
            return
        token = page.findtext(_NS + "NextContinuationToken")
        if truncated != "true" or not token or token in seen:
            raise _http.DownloadError("Incomplete WorldCover listing.")
        seen.add(token)
        params["continuation-token"] = token


def search_worldcover(
    bounding_box: Sequence[float],
    *,
    year: int = 2021,
    version: str = "v200",
) -> list[WorldCoverTile]:
    """List published Map tiles overlapping a WGS84 rectangle.

    Args:
        bounding_box: West, south, east and north in degrees. Split regions
            crossing the antimeridian into two requests.
        year: Observation year, currently 2021.
        version: Classification algorithm edition, currently v200.

    Returns:
        Tiles sorted by identifier. Edge-only contact is excluded. An area
        without published tiles returns an empty list.

    Raises:
        ValueError: Invalid box, edition or object metadata.
        DownloadError: The public S3 listing is unavailable or incomplete.
    """
    _edition(year, version)
    west, south, east, north = _bounds(bounding_box)
    prefix = _PREFIX
    # A box ending exactly at a strip boundary needs only the southern strip.
    origin = math.floor(south / 3) * 3
    if north <= origin + 3:
        prefix += f"{'N' if origin >= 0 else 'S'}{abs(origin):02d}"
    tiles = []
    for item in _list_objects(prefix):
        key = item.findtext(_NS + "Key", "")
        match = re.fullmatch(
            _PREFIX + r"([NS][0-9]{2}[EW][0-9]{3})_Map\.tif", key
        )
        if not match:
            continue
        tile_id = match[1]
        w, s, e, n = _tile_bounds(tile_id)
        if west < e and w < east and south < n and s < north:
            tiles.append(
                WorldCoverTile(
                    tile_id,
                    year,
                    version,
                    int(item.findtext(_NS + "Size", "")),
                    item.findtext(_NS + "ETag", "").strip('"'),
                )
            )
    return sorted(tiles, key=lambda tile: tile.tile_id)


def _raster_metadata(dataset, tile: WorldCoverTile) -> dict:
    tags = dataset.tags()
    identity = {
        "product_type": "LandCover Map",
        "product_tile": tile.tile_id,
        "algorithm_version": "V2.0.0",
        "product_version": "V2.0.0",
        "time_start": "2021-01-01T00:00:00Z",
        "time_end": "2021-12-31T23:59:59Z",
    }
    if any(tags.get(k) != v for k, v in identity.items()):
        raise ValueError(
            "GeoTIFF does not match the selected WorldCover edition or tile."
        )
    west, _, _, north = tile.bounds
    transform = tuple(dataset.transform)[:6]
    native = (1 / 12000, 0, west, 0, -1 / 12000, north)
    if (
        dataset.driver != "GTiff"
        or dataset.shape != (36000, 36000)
        or dataset.dtypes != ("uint8",)
        or dataset.nodata != 0
        or dataset.crs is None
        or dataset.crs.to_epsg() != 4326
        or not all(
            math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
            for a, b in zip(transform, native, strict=True)
        )
    ):
        raise ValueError("Unexpected native WorldCover classification grid.")
    legend = dict(
        line.split(maxsplit=1)
        for line in tags.get("legend", "").splitlines()
        if line.strip()
    )
    if set(legend) != {
        "10",
        "20",
        "30",
        "40",
        "50",
        "60",
        "70",
        "80",
        "90",
        "95",
        "100",
    }:
        raise ValueError("Incomplete WorldCover class legend.")
    return {
        "crs": "EPSG:4326",
        "transform": transform,
        "shape": dataset.shape,
        "nodata": dataset.nodata,
        "legend": legend,
    }


def download_worldcover(
    tile: WorldCoverTile,
    directory: str | Path,
    *,
    expected_sha256: str | None = None,
) -> Path:
    """Download an original classification GeoTIFF with its provenance receipt.

    Args:
        tile: Entry from a current search or a saved WorldCover selection.
        directory: Destination for the original archive filename.
        expected_sha256: Optional 64-digit hexadecimal SHA-256 from a previous
            receipt. A mismatch is rejected before replacing a local file.

    Returns:
        Path to the original GeoTIFF, with native grid, mask and class codes.

    Raises:
        ImportError: Install the terrain extra for GeoTIFF validation.
        ValueError: Invalid digest, unexpected grid or edition metadata.
        DownloadError: The selected object changed or the transfer failed.
    """
    if expected_sha256 is not None and not re.fullmatch(
        "[0-9a-fA-F]{64}", expected_sha256
    ):
        raise ValueError("Expected a hexadecimal SHA-256 digest.")
    rio = _rasterio()

    def inspect(path: Path, _digest: str) -> dict:
        with rio.open(path) as dataset:
            return _raster_metadata(dataset, tile)

    return _http.download(
        tile.url,
        Path(directory) / tile.filename,
        size=tile.size_bytes,
        headers={"If-Match": f'"{tile.etag}"'},
        expected_md5=tile.etag if "-" not in tile.etag else None,
        expected_sha256=expected_sha256.lower() if expected_sha256 else None,
        source={
            "provider": "worldcover",
            "year": tile.year,
            "version": tile.version,
            "tile_id": tile.tile_id,
            "bounds": tile.bounds,
            "url": tile.url,
            "etag": tile.etag,
            "citation": _CITATION,
            "doi": _DOI,
            "license": "CC BY 4.0",
            "layer": "Map",
        },
        inspect_file=inspect,
    )
