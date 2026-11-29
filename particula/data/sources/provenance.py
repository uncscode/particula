"""Offline receipts for original archive files, keyed by their SHA-256."""

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from scipy.io import netcdf_file


def _receipt_path(target: Path, digest: str) -> Path:
    return (
        target.parent
        / ".particula-provenance"
        / target.name
        / (digest + ".json")
    )


def _arm_file_metadata(partial: Path) -> dict:
    with partial.open("rb") as f:
        if f.read(4) not in (b"CDF\x01", b"CDF\x02"):
            return {}
    with netcdf_file(partial, mmap=True) as dataset:
        result = {}
        for attribute in ("process_version", "dod_version"):
            value = getattr(dataset, attribute, b"")
            if isinstance(value, bytes) and re.fullmatch(
                rb"[A-Za-z0-9._+-]{1,80}", value
            ):
                result[attribute] = value.decode("ascii")
        if "process_version" in result:
            result["version"] = result["process_version"]
        return result


def _record(
    target: Path, partial: Path, digest: str, size: int, source: dict
) -> None:
    """Publish the receipt before its matching bytes become visible."""
    path = _receipt_path(target, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        **source,
        **(
            _arm_file_metadata(partial)
            if source.get("provider") == "arm"
            else {}
        ),
        "schema_version": 1,
        "filename": target.name,
        "retrieved_utc": datetime.now(UTC).isoformat(),
        "size_bytes": size,
        "sha256": digest,
    }
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            json.dump(record, f, indent=2, allow_nan=False)
            f.write("\n")
            f.close()
            tmp.replace(path)
        finally:
            f.close()
            tmp.unlink(missing_ok=True)


def verify_download(target: str | Path) -> dict:
    """Hash a local file and return its matching receipt, or raise ValueError.

    Copy the adjacent .particula-provenance directory with the data when
    moving a download. Verification requires neither credentials nor network.
    """
    path = Path(target)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        size = os.fstat(f.fileno()).st_size
    try:
        record = json.loads(
            _receipt_path(path, digest).read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        raise ValueError(
            "No receipt matches this filename and SHA-256."
        ) from None
    if (
        not isinstance(record, dict)
        or record.get("sha256") != digest
        or record.get("size_bytes") != size
        or record.get("filename") != path.name
        or record.get("schema_version") != 1
    ):
        raise ValueError("The download receipt does not match the file.")
    return record
