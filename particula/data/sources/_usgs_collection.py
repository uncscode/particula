"""Save USGS search selections and replay their original edition assets."""

import hashlib
import json
import os
import re
from dataclasses import asdict, fields
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from particula.data.sources._usgs_transfer import acquire_tile
from particula.data.sources.provenance import verify_download
from particula.data.sources.usgs_3dep import (
    DATASET,
    TERMS,
    TerrainTile,
    _bounds,
)


def _save_new(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(
                (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
            )
            stream.close()
            try:
                os.link(tmp, path)
            except FileExistsError:
                if json.loads(path.read_text()) != value:
                    raise ValueError(
                        f"Existing {path} has different contents."
                    ) from None
        finally:
            tmp.unlink(missing_ok=True)
    return path


def selection_for(bbox, tiles):
    return {
        "schema_version": 1,
        "dataset": DATASET,
        "bbox": list(_bounds(bbox)),
        "selected_utc": datetime.now(UTC).isoformat(),
        "reuse_terms": TERMS,
        "known_bytes": sum(t.size_bytes or 0 for t in tiles),
        "unknown_sizes": sum(t.size_bytes is None for t in tiles),
        "tiles": [
            {
                **asdict(t),
                "tile_id": t.tile_id,
                "edition": t.edition,
                "filename": t.filename,
                "metadata_url": t.metadata_url,
            }
            for t in tiles
        ],
    }


def save_usgs_3dep_selection(
    tiles: list[TerrainTile], target: str | Path, *, bbox
) -> Path:
    """Save a versioned preview and its original west/south/east/north box."""
    selection = selection_for(bbox, tiles)
    _tiles(selection)
    return _save_new(selection, target)


def _tiles(selection):
    if (
        not isinstance(selection, dict)
        or selection.get("schema_version") != 1
        or selection.get("dataset") != DATASET
    ):
        raise ValueError("Unsupported USGS selection.")
    _bounds(selection.get("bbox"))
    records = selection.get("tiles")
    if not isinstance(records, list):
        raise ValueError("Expected an array of USGS tiles.")
    tiles = []
    for raw in records:
        try:
            tile = TerrainTile(
                **{f.name: raw[f.name] for f in fields(TerrainTile)}
            )
            for key in ("filename", "tile_id", "edition", "metadata_url"):
                if raw[key] != getattr(tile, key):
                    raise ValueError(f"Invalid saved USGS {key}.")
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid saved USGS tile.") from exc
        tiles.append(tile)
    if len({t.tile_id for t in tiles}) != len(tiles) or len(
        {t.source_id for t in tiles}
    ) != len(tiles):
        raise ValueError("Duplicate USGS selection member.")
    return tiles


def _read_pins(manifest, selection, tiles):
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or manifest.get("selection") != selection
    ):
        raise ValueError("Acquisition manifest does not match the selection.")
    members = manifest.get("members")
    if not isinstance(members, dict) or members.keys() != {
        t.source_id for t in tiles
    }:
        raise ValueError("Incomplete acquisition manifest.")
    for tile in tiles:
        roles = {"tiff", "xml"} | ({"mask"} if tile.mask_url else set())
        assets = members[tile.source_id]
        if not isinstance(assets, dict) or assets.keys() != roles:
            raise ValueError("Incomplete acquisition member.")
        for asset in assets.values():
            if (
                not isinstance(asset, dict)
                or not isinstance(asset.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", asset["sha256"])
            ):
                raise ValueError("Invalid asset SHA-256.")
    return members


def download_usgs_3dep_selection(
    selection_file: str | Path, directory: str | Path
) -> Path:
    """Resume a selection or reproduce the pinned bytes of a full manifest."""
    directory = Path(directory)
    document = json.loads(Path(selection_file).read_text())
    if not isinstance(document, dict):
        raise ValueError("Expected a USGS selection or acquisition manifest.")
    selection = document.get("selection", document)
    tiles = _tiles(selection)
    fingerprint = hashlib.sha256(
        json.dumps(selection, sort_keys=True).encode()
    ).hexdigest()
    output = directory / f"acquisition-{fingerprint}.json"
    pins = {}
    if "selection" in document:
        pins = _read_pins(document, selection, tiles)
    if output.exists():
        existing = _read_pins(json.loads(output.read_text()), selection, tiles)
        if pins and existing != pins:
            raise ValueError(
                "Saved acquisition conflicts with requested replay."
            )
        pins = existing
    members = {}
    for tile in tiles:
        target = directory / tile.source_id / tile.edition / tile.filename
        expected = {
            role: v["sha256"]
            for role, v in pins.get(tile.source_id, {}).items()
        }
        acquire_tile(tile, target, expected)
        paths = {"tiff": target, "xml": target.with_suffix(".xml")}
        if tile.mask_url:
            paths["mask"] = Path(str(target) + ".msk")
        assets = {}
        for role, member in paths.items():
            receipt = verify_download(member)
            relative = member.relative_to(directory)
            digest = receipt["sha256"]
            assets[role] = {
                "path": relative.as_posix(),
                "size_bytes": receipt["size_bytes"],
                "sha256": digest,
                "receipt": (
                    relative.parent
                    / ".particula-provenance"
                    / member.name
                    / f"{digest}.json"
                ).as_posix(),
            }
        if tile.source_id in pins and assets != pins[tile.source_id]:
            raise ValueError(f"Manifest metadata differs for {tile.filename}.")
        members[tile.source_id] = assets
    return _save_new(
        {"schema_version": 1, "selection": selection, "members": members},
        output,
    )
