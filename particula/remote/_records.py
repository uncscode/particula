"""Strict local JSON records, file identities and atomic publication."""

import hashlib
import os
import re
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

from particula.execution.archive import _json_bytes, _json_load

VERSION = "1"
# Private exit code of the receipt writer, never the script's exit status.
FINALIZER_IO_EXIT = 74


class ComputeError(ValueError):
    """Carry a stable protocol code alongside an operator-facing message."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class AdmissionError(ComputeError):
    """Carry a committed reservation even when later publication fails."""

    def __init__(self, code: str, row: dict):
        message = "Reservation committed. Use lookup before any further action."
        if row["sweep_id"]:
            message += " Inspect sweep for all admitted and outstanding cases."
        super().__init__(code, message)
        self.reference = {
            key: row[key]
            for key in (
                "submission_id",
                "run_id",
                "attempt",
                "plan_sha256",
                "request_sha256",
                "sweep_id",
                "case_id",
            )
            if row[key] is not None
        }


def require(condition: bool, message: str, code: str = "invalid") -> None:
    if not condition:
        raise ComputeError(code, message)


def exact(value: dict, *fields: str) -> None:
    require(
        isinstance(value, dict) and value.keys() == set(fields),
        f"Expected exactly {', '.join(fields)}",
    )


def name(value: str) -> str:
    """Restrict local names to a single portable path component."""
    require(
        isinstance(value, str)
        and bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}", value))
        and not value.endswith(".")
        and not re.fullmatch(
            r"(?i)(con|prn|aux|nul|com[0-9]|lpt[0-9])", value.split(".")[0]
        ),
        "Invalid local name",
    )
    return value


def digest(value: object) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def regular(path: Path) -> Path:
    info = _probe(path)
    require(
        info is not None and stat.S_ISREG(info.st_mode), "Expected regular file"
    )
    return path


def directory(path: Path, *, code: str = "invalid") -> Path:
    info = _probe(path)
    require(
        info is not None
        and stat.S_ISDIR(info.st_mode)
        and not path.is_junction(),
        "Expected directory",
        code,
    )
    return path


def _probe(path: Path) -> os.stat_result | None:
    """Keep dangling links visible and propagate access and I/O failures."""
    try:
        return path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None


def present(path: Path) -> bool:
    """Test for a directory entry without following links or hiding errors."""
    return _probe(path) is not None


def has_run_marker(path: Path) -> bool:
    """Include damaged reservations without traversing links or junctions."""
    info = _probe(path)
    if info is None:
        return False
    if stat.S_ISLNK(info.st_mode) or (
        sys.platform == "win32"
        and info.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
    ):
        return True
    return stat.S_ISDIR(info.st_mode) and any(
        present(path / marker) for marker in ("compute-run.json", "attempts")
    )


def run_entries(root: Path) -> Iterator[Path]:
    """Scan a store without glob's suppression of directory read errors."""
    for path in root.iterdir():
        if re.fullmatch("[0-9a-f]{64}", path.name) and has_run_marker(path):
            yield path


def fingerprint(path: Path) -> dict:
    with regular(path).open("rb") as stream:
        return {
            "bytes": os.fstat(stream.fileno()).st_size,
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }


def read(path: Path) -> dict:
    with regular(path).open("rb") as stream:
        data = stream.read(8 * 1024**2 + 1)
    require(len(data) <= 8 * 1024**2, "Oversized JSON record")
    record = _json_load(data)
    _json_bytes(record)  # Reject binary64 overflow as well as NaN literals.
    require(
        isinstance(record, dict) and record.get("schema_version") == VERSION,
        "Expected a version 1 JSON object",
    )
    return record


def write(path: Path, record: dict) -> None:
    """Publish a complete record in the destination filesystem."""
    data = _json_bytes({"schema_version": VERSION, **record})
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
