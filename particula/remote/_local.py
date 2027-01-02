"""Durable local admission, foreground supervision and verified retrieval."""

import ctypes
import errno
import os
import re
import shutil
import stat
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from tempfile import mkdtemp
from uuid import UUID, uuid4

from particula.remote import _analysis, _results
from particula.remote._evidence import (
    identifiers,
    manifest,
    record_copies,
    verify,
)
from particula.remote._plan import (
    PACKAGE,
    _windows_drive_parts,
    bundle,
    check_store,
    check_workspace,
    identity,
)
from particula.remote._plan import (
    local_plan as plan,
)
from particula.remote._records import (
    FINALIZER_IO_EXIT,
    VERSION,
    ComputeError,
    digest,
    directory,
    name,
    present,
    read,
    regular,
    require,
    write,
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def run_id(submission_id: str) -> str:
    # One private store per endpoint and account. Check the stored identity
    # independently so a moved store never silently creates another attempt.
    return digest(name(submission_id))


def _windows_short_path(root: str) -> str | None:
    """Ask Windows for the DOS spelling of the bound store only."""
    if not hasattr(ctypes, "WinDLL"):
        return None
    short_path = ctypes.WinDLL("kernel32.dll").GetShortPathNameW
    short_path.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_ulong]
    short_path.restype = ctypes.c_ulong
    buffer = ctypes.create_unicode_buffer(32768)
    length = short_path(root, buffer, len(buffer))
    return buffer.value if 0 < length < len(buffer) else None


def _windows_name_equal(left: str, right: str) -> bool:
    """Filter candidate names using Windows ordinal case equivalence."""
    if left == right:
        return True
    if left.isascii() and right.isascii():
        return left.lower() == right.lower()
    if not hasattr(ctypes, "WinDLL"):
        return False
    compare = ctypes.WinDLL("kernel32.dll").CompareStringOrdinal
    compare.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_int,
        ctypes.c_wchar_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    compare.restype = ctypes.c_int
    # Only CSTR_EQUAL qualifies. The caller still checks both directory IDs.
    return compare(left, -1, right, -1, 1) == 2


def _windows_store_spelling(
    root: str, names: tuple[str, ...], prior: tuple[str, ...]
) -> bool:
    """Match long and DOS components positionally, before probing any name."""
    if (
        not names
        or len(names) != len(prior)
        or names[0].lower() != prior[0].lower()
    ):
        return False
    if all(
        _windows_name_equal(a, b) for a, b in zip(names, prior, strict=True)
    ):
        return True
    aliases = _windows_drive_parts(_windows_short_path(root) or "")
    return (
        len(aliases) == len(names)
        and aliases[0].lower() == names[0].lower()
        and all(
            _windows_name_equal(name, actual)
            or _windows_name_equal(name, alias)
            for name, actual, alias in zip(prior, names, aliases, strict=True)
        )
    )


def _same_directory(left: PureWindowsPath, right: PureWindowsPath) -> bool:
    bound = os.lstat(left)
    candidate = os.lstat(right)
    for info in (bound, candidate):
        attributes = getattr(info, "st_file_attributes", None)
        if (
            not stat.S_ISDIR(info.st_mode)
            or attributes is None
            or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not info.st_ino
        ):
            return False
    return os.path.samestat(bound, candidate)


def configured_alias(configured: str | Path, root: Path) -> str | None:
    """Keep only an explicitly selected absolute Windows drive alias."""
    if os.name == "nt":
        alias = str(configured)
        if re.match(r"^[A-Za-z]:[\\/]", alias):
            # Keep the drive root and leave components for strict validation.
            alias = alias.replace("/", "\\")
            alias = alias[:3] + alias[3:].rstrip("\\")
        parts = _windows_drive_parts(alias)
        if (
            parts
            and parts[0].lower() != root.anchor.removeprefix("\\\\?\\").lower()
        ):
            return alias
    return None


def _dos_device(drive: str) -> str | None:
    """Read only the current target of a caller or bound drive letter."""
    if not hasattr(ctypes, "WinDLL"):
        return None
    query = ctypes.WinDLL("kernel32.dll").QueryDosDeviceW
    query.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_ulong]
    query.restype = ctypes.c_ulong
    buffer = ctypes.create_unicode_buffer(32768)
    return buffer.value if query(drive, buffer, len(buffer)) else None


def _subst_store(alias: str, root: str) -> bool:
    """Verify one direct SUBST to a plain directory on a local disk."""
    source = _windows_drive_parts(alias)
    bound = _windows_drive_parts(root)
    if not source or not bound or source[0].lower() == bound[0].lower():
        return False
    target = _dos_device(source[0][:2])
    if not target or not re.match(r"^\\\?\?\\[A-Za-z]:\\", target):
        return False
    base = _windows_drive_parts(target[4:])
    mapped = base + source[1:]
    if (
        not base
        or not re.fullmatch(
            r"\\Device\\HarddiskVolume[0-9]+", _dos_device(bound[0][:2]) or ""
        )
        or not _windows_store_spelling(root, bound, mapped)
    ):
        return False
    # Never descend through an unchecked junction, even if it would point
    # back at the store. Both paths come from the caller and the OS.
    actual = PureWindowsPath(PureWindowsPath(root).anchor)
    expanded = PureWindowsPath(mapped[0])
    for component, other in zip(bound[1:], mapped[1:], strict=True):
        actual /= component
        expanded /= other
        if not _same_directory(actual, expanded):
            return False
    return _same_directory(actual, PureWindowsPath(alias))


def _legacy_windows_store(
    recorded: dict, current: dict, alias: str | None = None
) -> bool:
    """Recognize legacy spellings of the bound Windows drive during recovery."""
    if os.name != "nt" or not isinstance(recorded, dict):
        return False
    old = recorded.get("endpoint")
    root = current["endpoint"]
    if not isinstance(old, str) or recorded != {**current, "endpoint": old}:
        return False

    # Only strip the prefix for comparison. Keep the bound path for every
    # Windows query, even when the recorded spelling uses another prefix.
    names = _windows_drive_parts(root)
    prior_names = _windows_drive_parts(old)
    try:
        if alias is not None and old == alias:
            return _subst_store(alias, root)
        if not _windows_store_spelling(root, names, prior_names):
            return False
        # A Windows directory can be case sensitive. Check each differing
        # name beneath its canonical parent without following reparse points.
        parent = PureWindowsPath(PureWindowsPath(root).anchor)
        for actual, prior in zip(names[1:], prior_names[1:], strict=True):
            if actual != prior and not _same_directory(
                parent / actual, parent / prior
            ):
                return False
            parent /= actual
    except OSError:
        return False
    return True


def lookup(root: Path, key: str, alias: str | None = None) -> dict:
    """Read an immutable reservation without creating a directory or index."""
    check_store(root)
    path = root / name(key)
    require(
        present(path),
        "No retained submission",
        "not_found",
    )
    try:
        run = read(directory(path) / "compute-run.json")
        attempt = run["attempt"]
        # Reservation fields are outside the plan digest. Validate them
        # independently before exposing a reference to a retained attempt.
        reserved = {"run_id", "attempt", "parent_attempt", "plan_sha256"}
        terms = {k: v for k, v in run.items() if k not in reserved}
        require(
            isinstance(attempt, str)
            and UUID(attempt, version=4).hex == attempt
            and run["parent_attempt"] == run.get("parent", {}).get("attempt")
            and run_id(run["job"]["submission_id"]) == key == run["run_id"]
            and run["request_sha256"]
            == _analysis.request_hash(run["job"], run.get("parent"))
            and run["plan_sha256"] == digest(terms),
            "Damaged reservation",
        )
        directory(directory(path / "attempts") / attempt)
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        raise ComputeError("integrity", "Damaged reservation") from error
    current = identity(root)
    stored = run["identity"]
    if stored != current and not _legacy_windows_store(stored, current, alias):
        # Older POSIX resolvers could retain a second leading slash. Match
        # only that literal spelling, never resolve a path from the record.
        require(
            os.name == "posix"
            and stored == {**current, "endpoint": "/" + str(root)},
            "Local store identity changed",
            "identity",
        )
    return run


def reference(run: dict) -> dict:
    return {
        **identifiers(run),
        "submission_id": run["job"]["submission_id"],
        "scientific_sha256": run["scientific_sha256"],
        "provider_handles": [],
        **({"parent": run["parent"]} if "parent" in run else {}),
    }


def _initial(run: dict, started: str) -> dict:
    return {
        "schema_version": VERSION,
        **identifiers(run),
        "identity": run["identity"],
        "state": "unknown",
        "resource": "local",
        "provider_handle": None,
        "environment": run["environment"],
        "backend": run["backend"],
        "device": "cpu" if run["backend"] == "cpu_native" else None,
        "started_at": started,
        "finished_at": None,
        "exit_status": None,
        "elapsed_s": None,
        "cleanup": "manual",
    }


def _timestamp(value: str) -> datetime:
    instant = datetime.fromisoformat(value)
    require(
        instant.tzinfo == UTC and instant.isoformat() == value,
        "Expected a UTC timestamp",
    )
    return instant


def _valid_failure(error: str, code: int | None, child: bool) -> bool:
    if child and error == "integrity" and (code is None or type(code) is int):
        return True
    if code is None:
        return error in ("timeout", "local_io")
    if type(code) is not int:
        return False
    if code == 0:
        # Verification or copy recording failed after a successful exit.
        return error in ("integrity", "local_io")
    return error == "runner_failed"


def _status(run: dict, attempt: Path) -> dict:
    """Accept only states the supervisor can publish for this reservation."""
    try:
        status = read(attempt / "status.json")
        started = _timestamp(status["started_at"])
        expected = _initial(run, status["started_at"])
        if status["state"] in ("succeeded", "failed"):
            elapsed = status["elapsed_s"]
            require(
                _timestamp(status["finished_at"]) >= started
                and type(elapsed) in (float, int)
                and elapsed >= 0,
                "Invalid timing",
            )
            expected.update(
                state=status["state"],
                finished_at=status["finished_at"],
                elapsed_s=elapsed,
                exit_status=0,
            )
            if status["state"] == "failed":
                error = status["error"]
                code = status["exit_status"]
                require(
                    _valid_failure(error, code, "parent" in run),
                    "Invalid failure",
                )
                expected.update(error=error, exit_status=code)
        require(digest(status) == digest(expected), "Unexpected status")
        return status
    except (
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
    ) as exc:
        raise ComputeError("integrity", "Invalid attempt status") from exc


def _reserve(root: Path, run: dict, files: Path) -> bool:
    """Publish a nonempty run directory once, even with concurrent clients."""
    check_store(root, files)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    check_store(root)
    path = root / run["run_id"]
    pending = Path(mkdtemp(dir=root))
    published = False
    attempt = None
    try:
        _check_store_paths(pending)
        work = pending / "attempts" / run["attempt"] / "work"
        work.mkdir(parents=True)
        attempt = work.parent
        _check_store_paths(pending, attempt)
        job = run["job"]
        primary = job["recipe" if job["kind"] == "recipe" else "entry_point"]
        for spec in (primary, *job["inputs"].values()):
            src = regular(files / spec["file"])
            shutil.copyfile(src, work / src.name)
        require(
            _analysis.bind(plan(job, work, root), run.get("parent"))[
                "plan_sha256"
            ]
            == run["plan_sha256"],
            "Staged plan changed",
            "stale_plan",
        )
        _check_store_paths(pending, attempt)
        write(pending / "compute-run.json", run)
        _check_store_paths(pending, attempt)
        write(attempt / "status.json", _initial(run, _now()))
        _check_store_paths(pending, attempt)
        try:
            pending.rename(path)
            published = True
        except OSError:
            if present(path):
                return False
            raise
    finally:
        if not published:
            # Never remove another store's staging files after redirection.
            _check_store_paths(pending, attempt)
            shutil.rmtree(pending)
    return True


# Import this specific checkout or wheel, without putting its parent (which
# could be a user site or PYTHONPATH directory) on the isolated search path.
_BOOTSTRAP = """
import importlib.util, sys
import numpy, scipy, typing_extensions, yaml
spec = importlib.util.spec_from_file_location("particula", sys.argv[1])
package = importlib.util.module_from_spec(spec)
sys.modules["particula"] = package
spec.loader.exec_module(package)
from particula.remote._runner import finalize_script, main
"""


def _isolated(run: dict, action: str, *args: str, **options) -> int:
    keys = ["SYSTEMROOT", "WINDIR"]
    if os.name == "nt":
        # platform.machine() falls back to these when WMI is unavailable.
        keys.extend(("PROCESSOR_ARCHITEW6432", "PROCESSOR_ARCHITECTURE"))
    env = {key: os.environ[key] for key in keys if key in os.environ}
    return subprocess.run(  # noqa: S603 - fixed bootstrap, no shell
        [
            run["environment"]["executable"],
            "-I",
            "-B",
            "-c",
            _BOOTSTRAP + action,
            str(PACKAGE / "__init__.py"),
            *args,
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        check=False,
        **options,
    ).returncode


def _preflight(run: dict) -> None:
    """Verify the isolated base runtime without importing submitted code."""
    check = (
        "from particula.remote import _plan\n"
        "from particula.remote._records import digest\n"
        "root = _plan.resolve_store(sys.argv[3])\n"
        "if digest(_plan.identity(root)) != sys.argv[4]:\n"
        "    sys.exit(2)\n"
        "sys.exit(digest(_plan.environment()) != sys.argv[2])"
    )
    try:
        code = _isolated(
            run,
            check,
            digest(run["environment"]),
            run["identity"]["endpoint"],
            digest(run["identity"]),
            stdout=subprocess.DEVNULL,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ComputeError(
            "environment", "Cannot start isolated Python"
        ) from error
    require(code != 2, "Isolated local identity changed", "identity")
    require(
        code == 0,
        "Isolated Python could not load the base dependencies or match "
        "the runtime fingerprint. Check the selected environment, package "
        "versions and installation metadata.",
        "environment",
    )


def _launch(run: dict, attempt: Path, trusted: bool) -> int:
    check_workspace(run, attempt / "work")
    with (attempt / "log.txt").open("xb") as stream:
        return _isolated(
            run,
            "main(sys.argv[2], sys.argv[3] == 'yes')",
            run["plan_sha256"],
            "yes" if trusted else "no",
            cwd=attempt / "work",
            stdout=stream,
            timeout=run["job"]["resources"]["walltime_s"],
        )


def _finalize_script(run: dict, attempt: Path) -> None:
    """Run the installed receipt writer after the timed script has exited."""
    check_workspace(run, attempt / "work")
    with (attempt / "log.txt").open("ab") as stream:
        code = _isolated(
            run,
            "finalize_script(sys.argv[2])",
            digest(run),
            cwd=attempt / "work",
            stdout=stream,
        )
    require(
        code != FINALIZER_IO_EXIT, "Script evidence unavailable", "local_io"
    )
    require(code == 0, "Invalid script outputs", "integrity")


def _supervise(run: dict, path: Path, trusted: bool) -> dict:
    attempt = path / "attempts" / run["attempt"]
    check_workspace(run, attempt / "work")
    status = _status(run, attempt)
    require(
        status["state"] == "unknown", "Unexpected initial state", "integrity"
    )
    start = time.monotonic()
    status["state"] = "failed"
    try:
        parent_sha256 = _analysis.check_parent(run, attempt, stage=True)
        try:
            status["exit_status"] = _launch(run, attempt, trusted)
        finally:
            _analysis.check_parent(run, attempt, expected=parent_sha256)
        require(status["exit_status"] == 0, "Runner failed", "runner_failed")
        check_workspace(run, attempt / "work")
        if run["job"]["kind"] == "script":
            _finalize_script(run, attempt)
        outputs = verify(run, attempt)
        check_workspace(run, attempt / "work")
        record_copies(run, path, outputs, fetched=False)
        status["state"] = "succeeded"
    except subprocess.TimeoutExpired:
        status["error"] = "timeout"
    except ComputeError as error:
        if error.code == "identity":
            raise
        status["error"] = error.code
    except OSError:
        status["error"] = "local_io"
    # Wall time can move backwards. Only the monotonic clock measures work.
    finished = max(_timestamp(status["started_at"]), _timestamp(_now()))
    status.update(
        finished_at=finished.isoformat(), elapsed_s=time.monotonic() - start
    )
    # Failure paths, including timeouts, also need a bound endpoint.
    check_workspace(run, attempt / "work")
    write(attempt / "status.json", status)
    return status


def submit(
    root: Path,
    job_path: Path,
    approved: str,
    trusted: bool,
    alias: str | None = None,
    parent: dict | None = None,
) -> dict:
    """Atomically reserve before launch and never retry uncertain work."""
    job = read(job_path)
    files = job_path.parent / "files"
    key = run_id(job["submission_id"])
    path = root / key
    require(
        job["kind"] != "script" or trusted is True,
        "Review this private script and explicitly trust it",
        "trust_required",
    )
    retained = lookup(root, key, alias) if present(path) else None
    if retained is not None:
        require(retained.get("parent") == parent, "Changed parent", "conflict")
    if (
        retained is not None
        and retained["request_sha256"] == _analysis.request_hash(job, parent)
        and retained["plan_sha256"] == approved
    ):
        # The original approval permits reading this reservation only.
        # Verify bytes even if the old runtime can no longer be recreated.
        bundle(job, files, root)
        return _existing(root, retained, job, parent)

    proposed = _analysis.bind(plan(job, files, root), parent)
    require(proposed["plan_sha256"] == approved, "Plan changed", "stale_plan")
    if retained is not None:
        return _existing(root, retained, job, parent)

    run = {
        **proposed,
        "run_id": key,
        "attempt": uuid4().hex,
        "parent_attempt": parent["attempt"] if parent else None,
    }
    _preflight(run)
    if not _reserve(root, run, files):
        return _existing(root, lookup(root, key, alias), job, parent)
    # The reservation is durable. Preserve its reference even if we cannot
    # read the initial status or safely publish the terminal status.
    try:
        status = _supervise(run, path, trusted)
    except ComputeError as error:
        status = {"state": "unknown", "error": error.code}
    except OSError:
        status = {"state": "unknown", "error": "local_io"}
    return _submission(run, status)


def _existing(
    root: Path, run: dict, job: dict, parent: dict | None = None
) -> dict:
    require(
        run["request_sha256"] == _analysis.request_hash(job, parent),
        "Submission ID already bound to another request",
        "conflict",
    )
    try:
        status = inspect_attempt(root, run, run["attempt"], "status")
    except OSError:
        status = {"state": "unknown", "error": "local_io"}
    except ComputeError as error:
        if error.code != "integrity":
            raise
        # The reservation and approval are valid even if the outcome
        # cannot be verified. Never replace evidence or launch again.
        status = {"state": "unknown", "error": error.code}
    return _submission(run, status)


def _submission(run: dict, status: dict) -> dict:
    return {
        **reference(run),
        "state": status["state"],
        "error": status.get(
            "error", "unknown" if status["state"] == "unknown" else None
        ),
    }


def _verify_copy(run: dict, folder: Path, expected: dict) -> None:
    """Verify staged and published copies, preserving unrelated I/O errors."""
    try:
        actual = manifest(run, folder)
        count = len(list(folder.iterdir()))
    except (
        ComputeError,
        UnicodeDecodeError,
        FileNotFoundError,
        NotADirectoryError,
    ) as error:
        raise ComputeError("integrity", "Corrupt copy") from error
    require(
        actual == expected and count == len(expected["files"]),
        "Corrupt copy",
        "integrity",
    )


def _check_store_paths(
    path: Path, attempt: Path | None = None, folder: Path | None = None
) -> None:
    """Check the bound store and ordinary directories before local writes."""
    check_store(path.parent)
    directory(path, code="identity")
    if attempt is not None:
        for part in (attempt.parent, attempt, attempt / "work"):
            directory(part, code="identity")
    if folder is not None:
        directory(folder.parent, code="integrity")
        directory(folder, code="integrity")


def _fetch(run: dict, path: Path, attempt: Path, expected: dict) -> dict:
    _check_store_paths(path, attempt)
    copies = path / "copies"
    if not present(copies):
        copies.mkdir(exist_ok=True)
    destination = directory(copies, code="integrity") / attempt.name
    if not present(destination):
        staged = Path(mkdtemp(dir=copies))
        published = False
        try:
            for entry in expected["files"]:
                src = regular(attempt / "work" / name(entry["path"]))
                shutil.copyfile(src, staged / src.name)
            _verify_copy(run, staged, expected)
            _check_store_paths(path, attempt, staged)
            try:
                staged.rename(destination)
                published = True
            except OSError as error:
                # A competing fetch may have published first. Validate that
                # destination below exactly as for any pre-existing copy.
                if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    raise
        finally:
            if not published:
                # Automatic cleanup could delete a different store's files.
                _check_store_paths(path, attempt, staged)
                shutil.rmtree(staged)
    _check_store_paths(path, attempt, destination)
    if present(attempt / "selective.json"):
        result = _results.transfer(
            attempt,
            expected,
            "local_verified",
            _results.local_source(attempt / "work"),
            {},
        )
        require(
            "transfer_error" not in result,
            "Incomplete local copy",
            result.get("transfer_error", "integrity"),
        )
    _verify_copy(run, destination, expected)
    _check_store_paths(path, attempt, destination)
    return record_copies(run, path, expected, fetched=True)


def inspect_attempt(
    root: Path, run: dict, attempt_id: str, operation: str, limit: int = 4096
) -> dict:
    """Never act on an implicit latest attempt or an unchecked manifest."""
    require(name(attempt_id) == run["attempt"], "Unknown attempt", "not_found")
    path = root / run["run_id"]
    attempt = directory(directory(path / "attempts") / attempt_id)
    if operation == "logs":
        require(
            type(limit) is int and 1 <= limit <= 65536, "Invalid byte limit"
        )
        with regular(attempt / "log.txt").open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(size - limit, 0))
            return {
                **identifiers(run),
                "tail": stream.read(limit).decode("utf-8", "replace"),
                "truncated": size > limit,
            }
    status = _status(run, attempt)
    if status["state"] != "succeeded":
        require(operation == "status", "No successful attempt", "unavailable")
        return status
    # The old POSIX double-root spelling can recover a reservation, but the
    # runner could not confirm that spelling in its canonical workspace.
    require(
        os.name != "posix" or run["identity"]["endpoint"] == str(root),
        "Cannot verify success for a legacy double-root store",
        "integrity",
    )
    if operation == "stored_outputs":
        # Explicit archive reads still need the original successful status,
        # identity, inventory and receipt. They do not certify work bytes.
        return _results.metadata(run, attempt)
    expected = verify(run, attempt)
    if operation == "fetch":
        return _fetch(run, path, attempt, expected)
    return expected if operation == "outputs" else status
