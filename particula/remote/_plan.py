"""Resolve a closed, local-only v1 job before copying or launching it."""

import ctypes
import errno
import json
import ntpath
import os
import platform
import re
import stat
import sys
from dataclasses import asdict
from importlib import metadata
from pathlib import Path, PureWindowsPath

import numpy
import scipy

import particula
from particula._json import _document
from particula._version import runtime_key
from particula.recipes import resolve_simulation
from particula.remote._records import (
    VERSION,
    ComputeError,
    digest,
    directory,
    exact,
    fingerprint,
    name,
    regular,
    require,
    run_entries,
)

_ALLOW_MISSING = getattr(os.path, "ALLOW_MISSING", None)
PACKAGE = Path(particula.__file__).resolve().parent
RECIPE_OPERATION = "coagulation.brownian"
BACKENDS = {"numpy": "cpu_native", "cpu_native": "cpu_native"}
_SUFFIXES = {
    "simulation": (".json",),
    "aerosol": (".aerosol",),
    "python": (".py",),
    "text": (".txt", ".csv", ".json"),
    "binary": (".npz", ".png"),
}
_SECRET = re.compile(
    r"(?i)private key-----|password|secret|api[_-]?key|token|credential|"
    r"bearer |://|gh[pousr]_|AKIA[A-Z0-9]{16}"
)


def _windows_drive_parts(path: str) -> tuple[str, ...]:
    """Compare one optional extended prefix only on ordinary drive paths."""
    drive = path.removeprefix("\\\\?\\")
    if not re.match(r"^[A-Za-z]:\\", drive):
        return ()
    parsed = PureWindowsPath(drive)
    # Reject separators or dot components that pathlib would silently drop.
    if str(parsed) != drive or ".." in parsed.parts:
        return ()
    if hasattr(ntpath, "isreserved"):
        if ntpath.isreserved(drive):
            return ()
    elif any(
        part.endswith((" ", "."))
        or re.search(r'[\x00-\x1f:*?"<>|]', part)
        or PureWindowsPath(part).is_reserved()
        for part in parsed.parts[1:]
    ):
        return ()
    return parsed.parts


def _ordinary_drive(path: Path) -> Path:
    """Drop an extended prefix only for an unambiguous local drive."""
    if path.drive.startswith("\\\\?\\"):
        parts = _windows_drive_parts(str(path))
        if parts:
            return Path(*parts)
    return path


class AmbiguousStoreError(OSError):
    """An older Windows resolver selected a different store with run data."""


def _canonical(path: str | Path) -> Path:
    if _ALLOW_MISSING is not None:
        return Path(os.path.realpath(path, strict=_ALLOW_MISSING))
    return Path(os.path.realpath(path))


def _check_previous_store(previous: Path, current: Path) -> None:
    """Never bypass retained runs at a formerly selected lexical path."""
    if str(previous) == str(current):
        return
    try:
        retained = any(run_entries(previous))
    except (FileNotFoundError, NotADirectoryError):
        return
    if retained:
        try:
            if previous.samefile(current):
                return
        except FileNotFoundError:
            pass
        raise AmbiguousStoreError(
            "Ambiguous Windows run store. Use an explicit canonical path "
            "without links or '..' to select the intended store."
        )


def resolve_store(root: str | Path) -> Path:
    """Allow a new store without suppressing symlink loops or access errors."""
    windows_parent = os.name == "nt" and ".." in Path(root).parts
    if _ALLOW_MISSING is not None and not windows_parent:
        return _canonical(root)

    path = Path(root).absolute()
    resolved = _expand_store(path)
    # Windows realpath folds ".." before following junctions. Canonicalize
    # the expanded path, keeping caller prefixes but not readlink's prefix.
    if os.name == "nt":
        if not path.drive.startswith("\\\\?\\"):
            resolved = _ordinary_drive(resolved)
        elif re.fullmatch(r"[A-Za-z]:", resolved.drive):
            resolved = Path("\\\\?\\" + str(resolved))
    current = _canonical(resolved)
    if windows_parent:
        _check_previous_store(_canonical(root), current)
    return current


def _expand_store(path: Path) -> Path:
    """Expand links before processing '..' so a loop cannot disappear."""
    resolved = Path(path.anchor)
    pending = list(reversed(path.parts[1:]))
    links_left = 40
    while pending:
        part = pending.pop()
        if part == "..":
            resolved = resolved.parent
            continue
        candidate = resolved / part
        try:
            mode = candidate.lstat().st_mode
        except FileNotFoundError:
            resolved = candidate
            continue
        if not stat.S_ISLNK(mode) and not candidate.is_junction():
            resolved = candidate
            continue
        if not links_left:
            raise OSError(errno.ELOOP, "Too many symbolic links", candidate)
        links_left -= 1
        target = candidate.readlink()
        if target.anchor:
            resolved = resolved / target.anchor
            pending.extend(reversed(target.parts[1:]))
        else:
            pending.extend(reversed(target.parts))
    return resolved


def _bundle_path(path: Path) -> Path | PureWindowsPath:
    """Compare drive anchors for containment, independent of the suffix."""
    if re.fullmatch(r"\\\\\?\\[A-Za-z]:", path.drive):
        return PureWindowsPath(str(path)[4:])
    return path


def check_store(root: Path, files: Path | None = None) -> None:
    """Recheck the bound endpoint before accessing a local reservation."""
    current = resolve_store(root)
    if files is not None:
        require(
            not _bundle_path(current).is_relative_to(
                _bundle_path(files.resolve())
            ),
            "Run store must be outside the source files directory",
        )
    # WindowsPath folds case even when two spellings name distinct stores.
    require(
        str(current) == str(root), "Local store identity changed", "identity"
    )


def _owner() -> str:
    """Read the effective account without trusting environment variables."""
    if hasattr(os, "geteuid"):
        return str(os.geteuid())

    # Windows NameSamCompatible includes the machine/domain as well as the
    # account name. The isolated interpreter has no user environment or pwd.
    if not hasattr(ctypes, "WinDLL"):
        raise ComputeError("identity", "Cannot identify this local account")
    security = ctypes.WinDLL("secur32.dll", use_last_error=True)
    account = security.GetUserNameExW
    account.restype = ctypes.c_ubyte
    account.argtypes = [
        ctypes.c_int,
        ctypes.c_wchar_p,
        ctypes.POINTER(ctypes.c_ulong),
    ]
    buffer = ctypes.create_unicode_buffer(512)
    size = ctypes.c_ulong(len(buffer))
    require(
        bool(account(2, buffer, ctypes.byref(size))) and bool(buffer.value),
        "Cannot identify the Windows account",
        "identity",
    )
    return buffer.value


def identity(root: Path) -> dict:
    """Scope recovery to the same machine, OS user and resolved store."""
    return {
        "target": "local",
        "endpoint": str(root),
        "host": platform.node(),
        "owner": _owner(),
    }


def check_workspace(run: dict, work: Path) -> None:
    """Check the actual launch or publication path against the reservation."""
    attempt = work.parent
    attempts = attempt.parent
    path = attempts.parent
    require(
        identity(resolve_store(path.parent)) == run["identity"]
        and path.name == run["run_id"]
        and attempts.name == "attempts"
        and attempt.name == run["attempt"]
        and work.name == "work",
        "Local workspace identity changed",
        "identity",
    )
    for part in (path, attempts, attempt, work):
        directory(part, code="identity")


def pins() -> dict:
    return {
        "python": platform.python_version(),
        "particula": particula.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
    }


def check_profile_versions(versions: dict, *, stored: bool = False) -> None:
    """Validate all pins and require the live build outside offline reads."""
    exact(versions, "python", "particula", "numpy", "scipy")
    try:
        runtime_key(versions["particula"])
    except ValueError as error:
        raise ComputeError(
            "environment", "Invalid Particula version"
        ) from error
    require(
        (stored or versions["particula"] == pins()["particula"])
        and all(
            isinstance(versions[name], str)
            and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", versions[name])
            for name in ("python", "numpy", "scipy")
        ),
        "Incompatible versions",
        "environment",
    )


def _wheel_hash() -> str | None:
    # Only a direct wheel installation may supply an original archive hash.
    try:
        dist = metadata.distribution("particula")
    except metadata.PackageNotFoundError:
        return None
    if Path(str(dist.locate_file("particula"))).resolve() == PACKAGE:
        source = json.loads(dist.read_text("direct_url.json") or "{}")
        if source.get("url", "").endswith(".whl"):
            return (
                source.get("archive_info", {}).get("hashes", {}).get("sha256")
            )
    return None


def environment() -> dict:
    # Also bind editable installs, where package metadata can be stale.
    code = {
        path.relative_to(PACKAGE).as_posix(): fingerprint(path)["sha256"]
        for path in PACKAGE.rglob("*.py")
        if "tests" not in path.relative_to(PACKAGE).parts
        and "docs" not in path.relative_to(PACKAGE).parts
    }
    return {
        "versions": pins(),
        # Collapse parent components without following a venv's python symlink.
        "executable": os.path.abspath(sys.executable),
        "architecture": platform.machine(),
        "system": platform.system(),
        "code_sha256": digest(code),
        "wheel_sha256": _wheel_hash(),
    }


def _public(text: str) -> None:
    require(
        isinstance(text, str)
        and "\x00" not in text
        and not _SECRET.search(text),
        "Only public, credential-free text is supported",
    )


def _file(files: Path, spec: dict, role: str) -> Path:
    exact(spec, "file", "type", "bytes", "sha256")
    filename = name(spec["file"])
    _public(filename)
    require(
        spec["type"] == role and filename.endswith(_SUFFIXES[role]),
        "Incompatible file type",
    )
    path = regular(files / filename)
    size = spec["bytes"]
    require(
        type(size) is int
        and 0 <= size <= 1024**2
        and size == path.stat().st_size
        and spec["sha256"] == fingerprint(path)["sha256"],
        "Input size or digest mismatch",
        "input_changed",
    )
    if role != "aerosol":
        _public(path.read_text(encoding="utf-8"))
    return path


def _recipe_error(error: ValueError) -> ComputeError:
    """Translate known resolver fields without echoing submitted content."""
    message = str(error)
    if message in {
        "execution_mode must be cpu_native",
        "unsupported processes[0].operation or version",
        "unsupported processes[0].algorithm_mode",
        "parameters.distribution_type must be discrete",
        "schema_version must be 1",
    }:
        return ComputeError("unsupported", message)
    # P01 can include arbitrary JSON keys in errors. Emit only names from
    # this closed vocabulary, never the rest of the exception text.
    field = message.split(" ", 1)[0].rstrip(":")
    if field in {
        "kind",
        "initial_state",
        "simulation",
        "processes",
        "processes[0]",
        "processes[0].parameters",
        "processes[0].sub_steps",
        "integration",
        "integration.root_seed",
        "integration.steps",
        "integration.time_step_s",
        "observations",
        "observations.fields",
        "observations.every_steps",
        "aerosol.slot",
        "aerosol.gas_names",
        "aerosol.masses",
        "aerosol.population",
        "aerosol.pressure",
        "aerosol.temperature",
        "aerosol.volume",
        "aerosol.density",
        "aerosol.charge",
        "aerosol.molar_mass",
        "aerosol.partitioning",
        "aerosol.concentration",
        "aerosol.saturation_ratio",
    }:
        return ComputeError("invalid", f"Invalid recipe field: {field}")
    if "Brownian transport" in message:
        return ComputeError(
            "invalid", "Check aerosol.temperature, pressure and particle grid"
        )
    return ComputeError("invalid", "Invalid simulation JSON or aerosol archive")


def _recipe(
    job: dict,
    files: Path,
    *,
    operation: str | None = RECIPE_OPERATION,
    allow_ordered: bool = False,
) -> dict:
    require(
        job["outputs"]
        in (["history.analysis"], ["history.analysis", "summary.json"]),
        "Expected history.analysis and optionally summary.json",
    )
    source = files / job["recipe"]["file"]
    aerosol = files / job["inputs"]["aerosol"]["file"]
    try:
        data = source.read_bytes()
        # Only the foreground local target opts in. Keep the v1 operation
        # restriction (including rejection before opening the aerosol).
        header = _document(data, "simulation") if allow_ordered else None
        ordered = (
            isinstance(header, dict) and header.get("schema_version") == "2"
        )
        resolved = asdict(
            resolve_simulation(
                data,
                aerosol=aerosol,
                required_operation=None if ordered else operation,
                allow_ordered=ordered,
            )
        )
    except ValueError as error:
        raise _recipe_error(error) from error
    # Preserve the v1 Compute estimates and plan digest.
    if not ordered:
        resolved.pop("wall_slot_steps")
    config = json.loads(resolved.pop("canonical_json"))
    require(
        BACKENDS.get(job["resources"]["backend"]) == config["execution_mode"],
        "Backend incompatible with recipe execution mode",
        "unsupported",
    )
    return {
        "resolved": config,
        "scientific_sha256": resolved.pop("sha256"),
        "estimates": resolved,
        "backend": config["execution_mode"],
    }


def _script(job: dict, versions: dict | None = None) -> dict:
    require(
        job["resources"]["backend"] == "python",
        "Expected python",
        "unsupported",
    )
    require(
        job["environment"] == (versions or pins()),
        "Environment mismatch",
        "environment",
    )
    require(isinstance(job["arguments"], list), "Expected argument array")
    for argument in job["arguments"]:
        _public(argument)
    for key in job["inputs"]:
        _public(name(key))
    for output in job["outputs"]:
        _public(output)
        require(
            output.endswith(_SUFFIXES["text"] + _SUFFIXES["binary"]),
            "Unsupported output",
        )
    workload = {
        key: job[key]
        for key in ("entry_point", "arguments", "inputs", "environment")
    }
    return {
        "resolved": workload,
        "scientific_sha256": digest(workload),
        "estimates": None,
        "backend": "python",
    }


def _validate(job: dict) -> None:
    kind = job.get("kind")
    require(kind in ("recipe", "script"), "Unknown job kind", "unsupported")
    extra = (
        ("recipe",)
        if kind == "recipe"
        else ("entry_point", "arguments", "environment")
    )
    exact(
        job,
        "schema_version",
        "submission_id",
        "kind",
        "inputs",
        "outputs",
        "resources",
        *extra,
    )
    _public(name(job["submission_id"]))
    require(len(json.dumps(job)) <= 65536, "Oversized job")
    resources = job["resources"]
    exact(resources, "backend", "cpus", "memory_mib", "walltime_s")
    require(isinstance(resources["backend"], str), "Expected backend name")
    for key in ("cpus", "memory_mib", "walltime_s"):
        value = resources[key]
        require(type(value) is int and 0 < value <= 2**31 - 1, f"Invalid {key}")
    require(
        isinstance(job["inputs"], dict) and len(job["inputs"]) <= 16,
        "Invalid inputs",
    )
    require(
        isinstance(job["outputs"], list) and 1 <= len(job["outputs"]) <= 16,
        "Invalid outputs",
    )


def bundle(job: dict, files: Path, root: Path) -> list[dict]:
    """Check declared bytes independently of the current runtime."""
    _validate(job)
    directory(files)
    check_store(root, files)
    recipe = job["kind"] == "recipe"
    if recipe:
        exact(job["inputs"], "aerosol")
        _file(files, job["recipe"], "simulation")
    else:
        _file(files, job["entry_point"], "python")
    for spec in job["inputs"].values():
        _file(files, spec, "aerosol" if recipe else "text")
    specs = [
        job["recipe" if recipe else "entry_point"],
        *job["inputs"].values(),
    ]
    paths = [spec["file"] for spec in specs]
    require(
        set(paths) == {p.name for p in files.iterdir()}, "Unlisted bundle file"
    )
    names = paths + [name(item) for item in job["outputs"]]
    require(
        len(set(s.casefold() for s in names)) == len(names), "Duplicate file"
    )
    return specs


def local_plan(job: dict, files: Path, root: Path) -> dict:
    """Enable ordered recipes only for the local foreground supervisor."""
    return plan(job, files, root, allow_ordered=True)


def plan(
    job: dict,
    files: Path,
    root: Path,
    *,
    operation: str | None = RECIPE_OPERATION,
    allow_ordered: bool = False,
) -> dict:
    """Resolve only explicitly bound files. Never invoke the submitted code."""
    specs = bundle(job, files, root)
    workload = (
        _recipe(job, files, operation=operation, allow_ordered=allow_ordered)
        if job["kind"] == "recipe"
        else _script(job)
    )
    terms = {
        "schema_version": VERSION,
        "identity": identity(root),
        "request_sha256": digest(job),
        "job": job,
        "environment": environment(),
        "staged_bytes": sum(spec["bytes"] for spec in specs),
        "transfer_bytes": 0,
        "rate_per_hour": 0,
        "retention": "until removed",
        "cleanup": "manual",
        "export": "<run_id>/copies/<attempt>",
        **workload,
    }
    return {**terms, "plan_sha256": digest(terms)}
