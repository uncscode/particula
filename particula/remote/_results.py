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
    return regular(path).stat().st_nlink == links and fingerprint(path) == {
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
    staged.unlink()


def _resume_link(attempt: Path, dest: Path, item: dict) -> None:
    """Resume a verified no-clobber publication on either side of link()."""
    prefix = _prefix(dest, item)
    for pending in attempt.iterdir():
        if not pending.name.startswith(prefix) or pending.suffix != ".json":
            continue
        scratch = dest.parent.parent / name(read(pending)["scratch"])
        require(
            scratch.name.startswith("particula-"), "Invalid staging directory"
        )
        staged = directory(scratch) / dest.name
        exists = present(staged)
        require(
            pending
            == _pending(
                attempt, dest, item, scratch, staged if exists else dest
            ),
            "Unrelated publication",
            "conflict",
        )
        if exists:
            if present(dest):
                require(
                    regular(dest).samefile(staged)
                    and _matches(dest, item, links=2),
                    "Conflicting copy",
                    "conflict",
                )
                staged.unlink()
            else:
                require(
                    _matches(staged, item), "Changed staging file", "integrity"
                )
                _link(dest, item, staged)
        require(_matches(dest, item), "Conflicting copy", "conflict")
        # An interruption after removing the marker can leave only an
        # empty sibling. Never scan or remove unrecorded directories.
        pending.unlink()
        scratch.rmdir()


def _publish(
    attempt: Path, folder: Path, item: dict, receive: Receiver, overwrite: bool
) -> None:
    """An interrupted or corrupt transfer cannot replace existing bytes."""
    _check(attempt, folder)
    filename = name(item["path"])
    dest = folder / filename
    _resume_link(attempt, dest, item)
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
    with TemporaryDirectory(
        dir=folder.parent, prefix="particula-", ignore_cleanup_errors=True
    ) as scratch:
        staged = Path(scratch) / filename
        receive(filename, staged)
        _check(attempt, folder)
        require(_matches(staged, item), "Wrong size or SHA-256", "integrity")
        staged.chmod(0o600)
        if overwrite:
            staged.replace(dest)
        else:
            pending = _pending(attempt, dest, item, staged.parent, staged)
            write(pending, {"scratch": staged.parent.name})
            try:
                _link(dest, item, staged)
            finally:
                pending.unlink(missing_ok=True)
    _check(attempt, folder)
    require(_matches(dest, item), "Published copy changed", "integrity")


def _folder(root: Path, run_id: str, attempt: str, *, create: bool) -> Path:
    for key in (run_id, attempt):
        root = directory(root) / name(key)
        if create:
            root.mkdir(mode=0o700, exist_ok=True)
    return directory(root)


def _from_store(
    store: Path, attempt: Path, item: dict, manifest: dict
) -> Receiver:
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
    # New transfers verify the actual staged bytes after the capacity check.
    # A matching download skips transfer, so check its explicit source here.
    if present(_copies(attempt) / filename):
        require(_matches(archived, item), "Changed stored copy", "integrity")
    return local_source(source)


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
            sender = receive
            if "from_store" in args:
                sender = _from_store(
                    _store(args["from_store"], attempt), attempt, item, manifest
                )
            _publish(attempt, folder, item, sender, overwrite)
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
