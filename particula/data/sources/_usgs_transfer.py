"""Immutable deployment of original terrain assets and their receipts."""

import hashlib
import os
import struct
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.data.sources import _http
from particula.data.sources.provenance import (
    _receipt_path,
    _record,
    verify_download,
)
from particula.data.sources.usgs_3dep import TERMS, TerrainTile
from particula.data.sources.usgs_terrain import _xml_fields, inspect_terrain


def _tiff(path: Path, *, geo=True):
    """Check raster storage tags and GeoKeys without loading GDAL."""
    with path.open("rb") as stream:
        endian = {b"II": "<", b"MM": ">"}.get(stream.read(2))
        if not endian:
            raise ValueError("Invalid TIFF byte order.")
        try:
            magic = struct.unpack(endian + "H", stream.read(2))[0]
            if magic == 42:
                fmt, size, entry = "I", "H", 12
            elif magic == 43 and struct.unpack(
                endian + "HH", stream.read(4)
            ) == (8, 0):
                fmt, size, entry = "Q", "Q", 20
            else:
                raise ValueError("Invalid TIFF signature.")
            offset = struct.unpack(
                endian + fmt, stream.read(struct.calcsize(fmt))
            )[0]
            stream.seek(offset)
            count = struct.unpack(
                endian + size, stream.read(struct.calcsize(size))
            )[0]
            if not 0 < count <= 65535:
                raise ValueError("Invalid TIFF directory.")
            tags = set()
            for _ in range(count):
                record = stream.read(entry)
                if len(record) != entry:
                    raise ValueError("Truncated TIFF entry.")
                tags.add(struct.unpack(endian + "H", record[:2])[0])
        except (struct.error, OverflowError) as exc:
            raise ValueError("Truncated TIFF directory.") from exc
        if (
            not {256, 257} <= tags
            or not tags.intersection({273, 324})
            or (geo and 34735 not in tags)
        ):
            raise ValueError("Missing raster or georeference tags in TIFF.")


def _compare(name, algorithm, expected, observed):
    if observed != expected.lower():
        raise ValueError(
            f"{name}: expected {algorithm} {expected}, observed {observed}."
        )


def _verified(path, tile, url, pin):
    try:
        receipt = verify_download(path)
    except ValueError:
        if pin:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            _compare(path.name, "sha256", pin, digest)
        raise
    if receipt.get("source_id") != tile.source_id or receipt.get("url") != url:
        raise ValueError(f"Existing {path.name} belongs to another asset.")
    if pin:
        _compare(path.name, "sha256", pin, receipt["sha256"])
    if url == tile.download_url and tile.size_bytes is not None:
        if receipt["size_bytes"] != tile.size_bytes:
            raise ValueError(
                f"{path.name}: selected {tile.size_bytes} bytes, "
                f"verified {receipt['size_bytes']} bytes."
            )
    if url == tile.download_url and tile.checksum is not None:
        _check_provider_checksum(path, tile.checksum, receipt["sha256"])
    return receipt


def _check_provider_checksum(path, checksum, sha256):
    if not isinstance(checksum, dict) or not all(
        isinstance(checksum.get(k), str) for k in ("type", "value")
    ):
        raise ValueError("Invalid USGS provider checksum.")
    algorithm = checksum["type"].lower().replace("-", "")
    if algorithm not in {"md5", "sha1", "sha256", "sha512"}:
        raise ValueError(f"Unsupported USGS checksum algorithm: {algorithm}")
    actual = sha256
    if algorithm != "sha256":
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, algorithm).hexdigest()
    _compare(path.name, algorithm, checksum["value"], actual)


def _publish(staged: Path, target: Path, receipt):
    """Install a complete receipt before linking bytes, without replacement."""
    digest = receipt["sha256"]
    new = _receipt_path(staged, digest)
    final = _receipt_path(target, digest)
    final.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(new, final)
    except FileExistsError:
        pass
    try:
        os.link(staged, target)
    except FileExistsError:
        pass


def acquire_tile(tile: TerrainTile, target: Path, pins: dict) -> Path:
    if target.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Supply a local TIFF filename.")
    target.parent.mkdir(parents=True, exist_ok=True)
    xml = target.with_suffix(".xml")
    assets = [(xml, tile.metadata_url, "xml")]
    if tile.mask_url:
        assets.append((Path(str(target) + ".msk"), tile.mask_url, "mask"))
    assets.append((target, tile.download_url, "tiff"))
    checksums = dict(pins)
    if target.exists():
        cached = _verified(
            target, tile, tile.download_url, checksums.get("tiff")
        )
        for role, digest in cached.get("companion_sha256", {}).items():
            if role in checksums:
                _compare(target.name, role + " sha256", checksums[role], digest)
            checksums[role] = digest
    with TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp)
        staged = []
        companions: dict[str, str] = {}
        for path, url, role in assets:
            local = folder / path.name
            if path.exists():
                receipt = _verified(path, tile, url, checksums.get(role))
                # GDAL resolves masks and edition XML beside the raster.
                os.link(path, local)
            else:
                receipt = _stage(
                    tile, local, role, url, checksums.get(role), companions
                )
                staged.append((local, path, url, receipt))
            if role != "tiff":
                companions[role] = receipt["sha256"]
        for local, path, url, receipt in staged:
            _publish(local, path, receipt)
            _verified(path, tile, url, receipt["sha256"])
    return target


def _stage(tile, local, role, url, pin, companions):
    source = {
        **asdict(tile),
        "tile_id": tile.tile_id,
        "edition": tile.edition,
        "provider": "usgs-3dep",
        "url": url,
        "reuse_terms": TERMS,
    }
    if role == "tiff":
        source.update(_xml_fields(local.with_suffix(".xml"), tile))
        source["companion_sha256"] = companions.copy()
    _http.download(
        url,
        local,
        source=source,
        record_etag=True,
        size=tile.size_bytes if role == "tiff" else None,
    )
    receipt = _verified(local, tile, url, pin)
    if role == "xml":
        _xml_fields(local, tile)
        return receipt
    _tiff(local, geo=role == "tiff")
    if role == "tiff":
        try:
            receipt["terrain"] = inspect_terrain(local)
        except ImportError:
            receipt["terrain"] = {"inspection": "GeoTIFF directory only"}
        _record(local, local, receipt["sha256"], receipt["size_bytes"], receipt)
    return receipt
