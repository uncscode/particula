"""Stage and verify pinned E3SM atmosphere inputs before a model build."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path

from particula.data.sources import _http


def list_e3sm_inputs() -> dict:
    """Read the packaged CASS and SPA fixture manifest offline.

    Returns:
        Collection metadata and the 16 original files in fixture order.
        Each entry gives the inputdata-relative path, HTTPS source URL, role,
        applicable configurations, byte count and SHA-256. The upstream
        revision identifies the E3SM configuration that uses these inputs.
    """
    manifest = files(__package__).joinpath("e3sm-cass-spa.json")
    return json.loads(manifest.read_text(encoding="utf-8"))


def _check_file(target: Path, entry: dict) -> None:
    with target.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {entry['path']}")


def verify_e3sm_inputs(directory: str | Path) -> list[Path]:
    """Rehash the complete cache against the packaged manifest offline.

    Args:
        directory: E3SM inputdata root containing the original atm/ tree.
            Caches staged by an existing model build can be checked directly.

    Returns:
        Paths of all verified originals in manifest order.

    Raises:
        FileNotFoundError: A required original is missing.
        ValueError: An original differs from the pinned SHA-256.
    """
    paths = []
    for entry in list_e3sm_inputs()["files"]:
        target = Path(directory) / entry["path"]
        _check_file(target, entry)
        paths.append(target)
    return paths


def download_e3sm_inputs(directory: str | Path) -> list[Path]:
    """Retrieve missing originals from the public E3SM input archive.

    Args:
        directory: Destination inputdata root. Existing files must match the
            manifest. A retry reuses previously verified files.

    Returns:
        Paths of all 16 originals in manifest order. Newly downloaded files
        have adjacent Particula provenance receipts.

    Raises:
        ValueError: An existing file differs from the pinned content.
        DownloadError: A transfer failed or did not match its byte or hash pin.
    """
    manifest = list_e3sm_inputs()
    paths = []
    for entry in manifest["files"]:
        target = Path(directory) / entry["path"]
        if target.exists():
            _check_file(target, entry)
        else:
            _http.download(
                entry["url"],
                target,
                # The public archive requires an identifying user agent.
                headers={
                    "User-Agent": "Particula (https://github.com/uncscode/particula)"
                },
                size=entry["size_bytes"],
                expected_sha256=entry["sha256"],
                source={
                    "provider": "e3sm",
                    "collection": manifest["collection"],
                    "upstream_revision": manifest["upstream_revision"],
                    "citation": manifest["citation"],
                    "acknowledgment_url": manifest["acknowledgment_url"],
                    "relative_path": entry["path"],
                    "url": entry["url"],
                    "role": entry["role"],
                    "configurations": entry["configurations"],
                },
            )
        paths.append(target)
    return paths
