"""Selective publication and evidence for private foreground targets."""

import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.remote import _evidence, _plan
from particula.remote._records import (
    VERSION,
    ComputeError,
    digest,
    directory,
    fingerprint,
    name,
    present,
    read,
    regular,
    require,
    write,
)

Receiver = Callable[[str, Path], None]
OPTIONS = {
    "persist": {"only", "expires_unix"},
    "fetch": {"only", "overwrite", "from_store"},
}


def metadata(run: dict, attempt: Path) -> dict:
    """Verify a remote inventory before using any filenames or lengths."""
    try:
        data = read(attempt / "outputs.json")
        entries = []
        for filename, item in zip(
            run["job"]["outputs"], data["files"], strict=True
        ):
            require(
                type(item["bytes"]) is int
                and 0 <= item["bytes"] < 2**63
                and re.fullmatch("[a-f0-9]{64}", item["sha256"]) is not None,
                "Invalid output fingerprint",
            )
            entries.append(
                {
                    **_evidence.descriptor(run, filename),
                    "bytes": item["bytes"],
                    "sha256": item["sha256"],
                }
            )
        expected = {
            "schema_version": VERSION,
            **_evidence.identifiers(run),
            "files": entries,
        }
        require(
            digest(data) == digest(expected)
            and digest(read(attempt / "receipt.json"))
            == digest(_evidence.receipt(run, attempt)),
            "Unexpected inventory or receipt",
        )
        return expected
    except (
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
        FileNotFoundError,
    ) as error:
        raise ComputeError("integrity", "Invalid remote inventory") from error


def _matches(path: Path, item: dict, *, links: int = 1) -> bool:
    info = regular(path).stat()
    if info.st_nlink != links or info.st_size != item["bytes"]:
        return False
    return fingerprint(path) == {
        "bytes": item["bytes"],
        "sha256": item["sha256"],
    }


def _copies(attempt: Path) -> Path:
    return attempt.parents[1] / "copies" / attempt.name


def _local_copy(attempt: Path, item: dict) -> str | None:
    folder = _copies(attempt)
    if present(folder.parent) and present(
        directory(folder.parent) / folder.name
    ):
        path = directory(folder) / item["path"]
        if present(path):
            require(_matches(path, item), "Changed local copy", "integrity")
            return path.relative_to(attempt.parents[1]).as_posix()
    return None


def _record(attempt: Path, item: dict) -> Path:
    return attempt / ("store-" + digest(item) + ".json")


def locations(attempt: Path, manifest: dict, source: str) -> list[dict]:
    """Rehash downloads without probing stored paths or providers."""
    result = []
    for item in manifest["files"]:
        entry = {
            "path": item["path"],
            "sha256": item["sha256"],
            "source": source,
            "downloaded": None,
            "durable": None,
        }
        try:
            entry["downloaded"] = _local_copy(attempt, item)
        except (OSError, ValueError):
            entry["copy_error"] = "unverified"
        try:
            record = _record(attempt, item)
            if present(record):
                saved = read(record)
                require(
                    saved["file"] == item
                    and saved["manifest_sha256"] == digest(manifest),
                    "Invalid copy record",
                )
                entry["durable"] = {
                    "store": saved["store"],
                    "verified_unix": saved["verified_unix"],
                    "expires_unix": saved["expires_unix"],
                    "expired": saved["expires_unix"] is not None
                    and time.time() >= saved["expires_unix"],
                }
        except (OSError, ValueError, KeyError, TypeError):
            entry["copy_error"] = "unverified"
        result.append(entry)
    return result


def _store(path: str | Path, attempt: Path) -> Path:
    store = Path(path)
    root = attempt.parents[2]
    require(
        store.is_absolute()
        and str(_plan.resolve_store(store)) == str(store)
        and not store.is_relative_to(root)
        and not root.is_relative_to(store),
        "Choose a separate canonical storage directory",
    )
    return directory(store)


def _check(attempt: Path, folder: Path) -> None:
    _plan.check_store(attempt.parents[2])
    for part in (
        attempt.parents[1],
        attempt.parent,
        attempt,
        folder.parent,
        folder,
    ):
        directory(part, code="identity")
    _plan.check_store(folder)


def _prefix(dest: Path, item: dict) -> str:
    return "publish-" + digest([str(dest), item]) + "-"


def _pending(
    attempt: Path, dest: Path, item: dict, scratch: Path, path: Path
) -> Path:
    info = regular(path).stat()
    folder = directory(scratch).stat()
    key = digest(
        [scratch.name, folder.st_dev, folder.st_ino, info.st_dev, info.st_ino]
    )
    return attempt / (_prefix(dest, item) + key + ".json")


def _link(dest: Path, item: dict, staged: Path) -> None:
    """Create the destination without replacing a competing publication."""
    try:
        dest.hardlink_to(staged)
    except FileExistsError:
        require(_matches(dest, item), "Conflicting copy", "conflict")


def _publish_link(marker: Path, dest: Path, item: dict, staged: Path) -> None:
    """Keep the journal until the published inode has lost its staging link."""
    write(marker, {"scratch": staged.parent.name})
    try:
        _link(dest, item, staged)
    except (OSError, ComputeError):
        # A refused link or a conflicting winner can be abandoned. A link
        # error with an ambiguous outcome must leave both names for retry.
        if regular(staged).stat().st_nlink == 1 and marker == _pending(
            marker.parent, dest, item, staged.parent, staged
        ):
            marker.unlink()
        raise
    staged.unlink()
    marker.unlink()


def _scratch(pending: Path, dest: Path) -> Path:
    scratch = dest.parent.parent / name(read(pending)["scratch"])
    require(scratch.name.startswith("particula-"), "Invalid staging directory")
    return scratch


def publication_size(attempt: Path, dest: Path, item: dict) -> int | None:
    """Find a local length for a digest-only receipt, even before linking.

    The size selects the journal for _publish. Only _resume_link may
    act on it after checking the staging identities, links and content.
    """
    if present(dest):
        return regular(dest).stat().st_size
    for pending in attempt.iterdir():
        if not re.fullmatch(
            r"publish-[0-9a-f]{64}-[0-9a-f]{64}\.json", pending.name
        ):
            continue
        try:
            staged = directory(_scratch(pending, dest)) / dest.name
            size = regular(staged).stat().st_size
        except (ValueError, TypeError, KeyError, OSError, RecursionError):
            # Other publications can use different destination filesystems.
            continue
        if pending.name.startswith(_prefix(dest, {**item, "bytes": size})):
            return size
    return None


def _resume_link(pending: Path, dest: Path, item: dict) -> None:
    """Check the destination independently once the staged link is gone."""
    scratch = _scratch(pending, dest)
    staged = scratch / dest.name
    if not present(scratch) or not present(directory(scratch) / dest.name):
        # TemporaryDirectory may already have cleaned up. An equal winner
        # of a no-clobber race can also have a different inode from ours.
        require(
            present(dest) and _matches(dest, item),
            "Conflicting copy",
            "conflict",
        )
        pending.unlink()
        if present(scratch) and pending == _pending(
            pending.parent, dest, item, scratch, dest
        ):
            scratch.rmdir()
        return

    require(
        pending == _pending(pending.parent, dest, item, scratch, staged),
        "Unrelated publication",
        "conflict",
    )
    if present(dest) and regular(dest).samefile(staged):
        require(_matches(dest, item, links=2), "Conflicting copy", "conflict")
    else:
        require(_matches(staged, item), "Changed staging file", "integrity")
        _link(dest, item, staged)
    staged.unlink()
    require(_matches(dest, item), "Conflicting copy", "conflict")
    pending.unlink()
    scratch.rmdir()


def _publish(
    attempt: Path,
    folder: Path,
    item: dict,
    receive: Receiver,
    overwrite: bool,
    archive: Path | None = None,
) -> None:
    """An interrupted or corrupt transfer cannot replace existing bytes."""
    _check(attempt, folder)
    filename = name(item["path"])
    dest = folder / filename
    prefix = _prefix(dest, item)
    journals = [
        p
        for p in attempt.iterdir()
        if p.name.startswith(prefix)
        and re.fullmatch(r"[0-9a-f]{64}\.json", p.name[len(prefix) :])
    ]
    if archive is not None:
        # Reuse bypasses receive(), so verify the explicitly selected source
        # before publishing any staged bytes or accepting an existing file.
        if journals or present(dest):
            require(_matches(archive, item), "Changed stored copy", "integrity")
        receive = local_source(archive.parent)
    for pending in journals:
        _resume_link(pending, dest, item)
    if present(dest):
        if _matches(dest, item):
            return
        require(
            overwrite and dest.stat().st_nlink == 1,
            "Conflicting copy",
            "conflict",
        )
    require(
        shutil.disk_usage(folder).free >= item["bytes"],
        "Insufficient disk space",
        "capacity",
    )
    # Keep transient entries outside the exact, manifest-only copy directory.
    require(
        folder.parent.stat().st_dev == folder.stat().st_dev,
        "Separate copy mount",
        "identity",
    )
    temporary = TemporaryDirectory(
        dir=folder.parent,
        prefix="particula-",
        ignore_cleanup_errors=True,
        delete=False,
    )
    marker = None
    try:
        staged = Path(temporary.name) / filename
        receive(filename, staged)
        _check(attempt, folder)
        require(_matches(staged, item), "Wrong size or SHA-256", "integrity")
        staged.chmod(0o600)
        if overwrite:
            staged.replace(dest)
        else:
            marker = _pending(attempt, dest, item, staged.parent, staged)
            _publish_link(marker, dest, item, staged)
    finally:
        # Recursive cleanup must never consume a journaled staging file.
        if marker is None or not present(marker):
            temporary.cleanup()
    _check(attempt, folder)
    require(_matches(dest, item), "Published copy changed", "integrity")


def _folder(root: Path, run_id: str, attempt: str, *, create: bool) -> Path:
    for key in (run_id, attempt):
        root = directory(root) / name(key)
        if create:
            root.mkdir(mode=0o700, exist_ok=True)
    return directory(root)


def _from_store(store: Path, attempt: Path, item: dict, manifest: dict) -> Path:
    saved = read(_record(attempt, item))
    require(
        digest(saved["file"]) == digest(item)
        and saved["manifest_sha256"] == digest(manifest)
        and saved["store"] == str(store),
        "No verified copy here",
        "unavailable",
    )
    expires = saved["expires_unix"]
    require(
        expires is None or type(expires) is int and time.time() < expires,
        "Storage location expired",
        "expired",
    )
    source = _folder(store, manifest["run_id"], attempt.name, create=False)
    filename = name(item["path"])
    archived = regular(source / filename)
    require(archived.stat().st_nlink == 1, "Linked stored copy", "integrity")
    return archived


def local_source(folder: Path) -> Receiver:
    """Copy a declared regular file from a verified directory."""

    def receive(filename: str, dest: Path) -> None:
        shutil.copyfile(regular(directory(folder) / name(filename)), dest)

    return receive


def transfer(
    attempt: Path, manifest: dict, source: str, receive: Receiver, args: dict
) -> dict:
    """Keep prior successes visible even when a later file fails."""
    names = {item["path"] for item in manifest["files"]}
    only = args.get("only", sorted(names))
    require(
        isinstance(only, list)
        and 0 < len(only) == len(set(only))
        and set(only) <= names,
        "Select declared output names once each",
    )
    overwrite = args.get("overwrite", False)
    require(type(overwrite) is bool, "Invalid overwrite choice")
    expires = args.get("expires_unix")
    require(
        expires is None or type(expires) is int and time.time() < expires,
        "Invalid storage expiry",
    )
    result = {**_evidence.identifiers(manifest), "verified": []}
    try:
        store = _store(args["to"], attempt) if "to" in args else None
        if not store and source in ("local_verified", "local_unverified"):
            write(attempt / "selective.json", _evidence.identifiers(manifest))
        folder = _folder(
            store or attempt.parents[1],
            manifest["run_id"] if store else "copies",
            attempt.name,
            create=True,
        )
        for item in manifest["files"]:
            if item["path"] not in only:
                continue
            archive = None
            if "from_store" in args:
                archive = _from_store(
                    _store(args["from_store"], attempt), attempt, item, manifest
                )
            _publish(attempt, folder, item, receive, overwrite, archive)
            if store:
                write(
                    _record(attempt, item),
                    {
                        "store": str(store),
                        "manifest_sha256": digest(manifest),
                        "file": item,
                        "verified_unix": time.time(),
                        "expires_unix": expires,
                    },
                )
            result["verified"].append(item["path"])
    except ComputeError as error:
        result["transfer_error"] = error.code
    except OSError:
        result["transfer_error"] = "local_io"
    except (ValueError, KeyError, TypeError, RecursionError):
        result["transfer_error"] = "integrity"
    result["locations"] = locations(attempt, manifest, source)
    return result
