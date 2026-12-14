"""Strict local JSON records, file identities and atomic publication."""

import hashlib
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from particula.execution.archive import _json_bytes, _json_load

VERSION = "1"


class ComputeError(ValueError):
    """Carry a stable protocol code alongside an operator-facing message."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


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
    require(not path.is_symlink() and path.is_file(), "Expected regular file")
    return path


def directory(path: Path, *, code: str = "invalid") -> Path:
    require(
        not path.is_symlink() and not path.is_junction() and path.is_dir(),
        "Expected directory",
        code,
    )
    return path


def has_run_marker(path: Path) -> bool:
    """Include damaged reservations, even those with dangling links."""
    return (
        path.is_symlink()
        or path.is_junction()
        or (path / "compute-run.json").exists(follow_symlinks=False)
        or (path / "attempts").exists(follow_symlinks=False)
    )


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
