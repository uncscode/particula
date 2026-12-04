"""Immutable deployment of original terrain assets and their receipts."""

import hashlib
import mmap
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


def _integer_values(data, endian, word, record):
    """Iterate unsigned TIFF values stored inline or in an offset table."""
    kind, count = struct.unpack_from(endian + "H" + word, data, record + 2)
    formats = {3: "H", 4: "I", 16: "Q"}
    if kind not in formats or not count:
        raise ValueError("Invalid TIFF storage array.")
    value_format = struct.Struct(endian + formats[kind])
    length = count * value_format.size
    inline_width = struct.calcsize(word)
    start = record + 4 + inline_width
    if length > inline_width:
        start = struct.unpack_from(endian + word, data, start)[0]
    if start + length > len(data):
        raise ValueError("Truncated TIFF storage array.")
    return (
        value_format.unpack_from(data, i)[0]
        for i in range(start, start + length, value_format.size)
    )


def _check_pixels(data, endian, word, tags):
    """Verify every encoded strip or tile lies inside the original file."""
    offsets, sizes = (324, 325) if 324 in tags else (273, 279)
    if offsets not in tags or sizes not in tags:
        raise ValueError("Missing TIFF pixel storage tags.")
    starts = _integer_values(data, endian, word, tags[offsets])
    lengths = _integer_values(data, endian, word, tags[sizes])
    for start, length in zip(starts, lengths, strict=True):
        # GDAL can represent an implicit sparse block with a zero pair.
        if bool(start) != bool(length) or start + length > len(data):
            raise ValueError("TIFF pixel block extends outside the file.")


def _check_directories(data, endian, word, directory_count, offset, geo):
    """Check the raster directory and any chained overview directories."""
    seen = set()
    entry_size = 4 + 2 * struct.calcsize(word)
    while offset:
        if offset in seen:
            raise ValueError("Circular TIFF directory chain.")
        count = struct.unpack_from(endian + directory_count, data, offset)[0]
        start = offset + struct.calcsize(directory_count)
        end = start + count * entry_size
        if (
            count == 0
            or count > 65535
            or end + struct.calcsize(word) > len(data)
        ):
            raise ValueError("Invalid TIFF directory length.")
        tags = {
            struct.unpack_from(endian + "H", data, i)[0]: i
            for i in range(start, end, entry_size)
        }
        if not {256, 257} <= tags.keys() or (
            geo and not seen and 34735 not in tags
        ):
            raise ValueError("Missing raster or georeference tags in TIFF.")
        _check_pixels(data, endian, word, tags)
        seen.add(offset)
        offset = struct.unpack_from(endian + word, data, end)[0]
    if not seen:
        raise ValueError("Missing TIFF directory.")


def _tiff(path: Path, *, geo=True):
    """Check classic TIFF and BigTIFF storage ranges without loading GDAL."""
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size < 8:
            raise ValueError("Truncated TIFF header.")
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            endian = {b"II": "<", b"MM": ">"}.get(data[:2])
            if not endian:
                raise ValueError("Invalid TIFF byte order.")
            try:
                magic = struct.unpack_from(endian + "H", data, 2)[0]
                if magic == 42:
                    word, count, start = "I", "H", 4
                elif magic == 43 and struct.unpack_from(
                    endian + "HH", data, 4
                ) == (8, 0):
                    word, count, start = "Q", "Q", 8
                else:
                    raise ValueError("Invalid TIFF signature.")
                offset = struct.unpack_from(endian + word, data, start)[0]
                _check_directories(data, endian, word, count, offset, geo)
            except (OverflowError, struct.error) as exc:
                raise ValueError("Truncated TIFF directory.") from exc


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
    if url == tile.download_url:
        _check_companions(receipt, tile, path)
    if url == tile.download_url and tile.size_bytes is not None:
        if receipt["size_bytes"] != tile.size_bytes:
            raise ValueError(
                f"{path.name}: selected {tile.size_bytes} bytes, "
                f"verified {receipt['size_bytes']} bytes."
            )
    if url == tile.download_url and tile.checksum is not None:
        _check_provider_checksum(path, tile.checksum, receipt["sha256"])
    return receipt


def _check_companions(receipt, tile, path):
    # Earlier receipts recorded the mask URL without companion digests.
    recorded = {"xml", "mask"} if receipt.get("mask_url") else {"xml"}
    bound = receipt.get("companion_sha256", {})
    selected = {"xml", "mask"} if tile.mask_url else {"xml"}
    if recorded != selected or (
        "companion_sha256" in receipt and set(bound) != selected
    ):
        raise ValueError(
            f"Selected companions differ from the receipt for {path.name}."
        )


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


def _companion_pins(target, tile, pins):
    checksums = dict(pins)
    if target.exists():
        cached = _verified(
            target, tile, tile.download_url, checksums.get("tiff")
        )
        for role, digest in cached.get("companion_sha256", {}).items():
            if role in checksums:
                _compare(target.name, role + " sha256", checksums[role], digest)
            checksums[role] = digest
    return checksums


def acquire_tile(tile: TerrainTile, target: Path, pins: dict) -> Path:
    if target.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Supply a local TIFF filename.")
    target.parent.mkdir(parents=True, exist_ok=True)
    checksums = _companion_pins(target, tile, pins)
    xml = target.with_suffix(".xml")
    mask = Path(str(target) + ".msk")
    assets = [(xml, tile.metadata_url, "xml")]
    if tile.mask_url:
        assets.append((mask, tile.mask_url, "mask"))
    elif os.path.lexists(mask):
        raise ValueError(
            f"Found an unselected mask beside {target.name}: {mask}"
        )
    assets.append((target, tile.download_url, "tiff"))
    with TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp)
        staged = []
        companions: dict[str, str] = {}
        for path, url, role in assets:
            local = folder / path.name
            if path.exists():
                receipt = _verified(path, tile, url, checksums.get(role))
                if role != "xml":
                    _tiff(path, geo=role == "tiff")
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
