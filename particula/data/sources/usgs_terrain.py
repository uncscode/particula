"""Inspect original 3DEP GeoTIFFs and read elevations in their native frame."""

import math
import re
from pathlib import Path
from xml.etree import ElementTree

from particula.data.sources._http import DownloadError


def _xml_fields(path: Path, tile=None) -> dict:
    if path.stat().st_size > 16 * 1024 * 1024:
        raise DownloadError("Unexpectedly large USGS metadata document.")
    try:
        root = ElementTree.parse(path).getroot()  # noqa: S314
    except ElementTree.ParseError as exc:
        raise DownloadError("Invalid USGS metadata XML.") from exc
    title = root.findtext("./idinfo/citation/citeinfo/title", "")
    if root.tag != "metadata" or (
        tile
        and not re.search(
            rf"\b{tile.tile_id}\b.*\b{tile.edition}\b", title, re.IGNORECASE
        )
    ):
        raise DownloadError(
            "XML metadata does not identify the selected edition."
        )
    return {
        "vertical_datum": root.findtext(".//altdatum"),
        "elevation_units": root.findtext(".//altunits"),
        "horizontal_datum": root.findtext(".//horizdn"),
        "use_constraints": root.findtext(".//useconst"),
        "metadata_title": title,
    }


def _rasterio():
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "Install particula[terrain] to inspect GeoTIFFs."
        ) from exc
    return rasterio


def _unit(value):
    if not value:
        return None
    unit = value.casefold().strip()
    return "m" if unit in {"m", "meter", "meters", "metre", "metres"} else unit


def _known_datum(value):
    if value is None:
        return None
    normalized = re.sub(r"[^a-z0-9]", "", value.casefold())
    if normalized in {
        "",
        "unknown",
        "unspecified",
        "undefined",
        "notavailable",
        "notapplicable",
        "notprovided",
        "notreported",
        "none",
        "na",
    }:
        return None
    return value.strip()


def _vertical(value):
    text = re.sub(r"[^a-z0-9]", "", value.lower())
    if text in {
        "northamericanverticaldatumof1988",
        "northamericanverticaldatum1988",
        "navd88",
        "navd1988",
        "epsg5103",
    }:
        return "navd88"
    return text


def inspect_terrain(path: str | Path) -> dict:
    """Return raster geometry, validity conventions and edition XML references.

    Transform coefficients map column and row to native CRS coordinates.
    Unknown datum or units remain None. Conflicting sources appear in issues.
    """
    path = Path(path)
    metadata = path.with_suffix(".xml")
    fields = _xml_fields(metadata) if metadata.exists() else {}
    issues = []
    with _rasterio().open(path) as src:
        if src.driver != "GTiff" or src.count != 1 or src.crs is None:
            raise DownloadError("Expected a single-band georeferenced GeoTIFF.")
        tags = src.tags()
        vertical: dict = next(
            (
                c
                for c in src.crs.to_dict(projjson=True).get("components", [])
                if c.get("type") == "VerticalCRS"
            ),
            {},
        )
        frame = vertical.get("datum", {})
        axes = vertical.get("coordinate_system", {}).get("axis", [])
        axis_unit = axes[0].get("unit") if axes else None
        if isinstance(axis_unit, dict):
            axis_unit = axis_unit.get("name")
        xml_datum = _known_datum(fields.get("vertical_datum"))
        datums = [
            d
            for d in (
                xml_datum,
                _known_datum(frame.get("name")),
                _known_datum(tags.get("VERTICAL_DATUM")),
            )
            if d
        ]
        units = [
            u
            for u in (fields.get("elevation_units"), src.units[0], axis_unit)
            if u
        ]
        if len({_vertical(d) for d in datums}) > 1:
            issues.append(
                "Conflicting vertical datums in the terrain metadata."
            )
        if len({_unit(u) for u in units}) > 1:
            issues.append(
                "Conflicting elevation units in the terrain metadata."
            )
        return {
            "crs": src.crs.to_string(),
            "shape": [src.height, src.width],
            "transform": list(src.transform)[:6],
            "spacing": list(src.res),
            "spacing_units": "degrees"
            if src.crs.is_geographic
            else src.crs.linear_units,
            "registration": tags.get("AREA_OR_POINT"),
            "nodata": src.nodata,
            "mask_flags": [flag.name for flag in src.mask_flag_enums[0]],
            "vertical_datum": datums[0] if datums else None,
            "datum_source": "edition XML"
            if xml_datum
            else ("GeoTIFF" if datums else None),
            "elevation_units": units[0] if units else None,
            "issues": issues,
        }


def sample_terrain(path: str | Path, x: float, y: float) -> float | None:
    """Return containing-cell elevation in metres or None for masked ground.

    Supply x and y in the TIFF's native horizontal CRS. A known vertical datum
    and metre units are required. Coordinates outside its footprint raise.
    """
    info = inspect_terrain(path)
    if (
        info["issues"]
        or not info["vertical_datum"]
        or _unit(info["elevation_units"]) != "m"
    ):
        raise ValueError(
            "Sampling requires consistent metre units and vertical datum."
        )
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Expected finite coordinates.")
    rio = _rasterio()
    with rio.open(path) as src:
        row, col = src.index(x, y)
        if not (0 <= row < src.height and 0 <= col < src.width):
            raise ValueError("Coordinates outside terrain footprint.")
        data = src.read(
            1, window=rio.windows.Window(col, row, 1, 1), masked=True
        )
        return None if data.mask.any() else float(data[0, 0])
