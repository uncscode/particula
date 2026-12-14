"""Fixed stdin/stdout entry point installed on a private Linux host."""

import os
import platform
import re
import signal
import sys
import time
from pathlib import Path, PurePosixPath

from particula.execution.archive import _json_bytes, _json_load
from particula.remote import (
    _colab_bootstrap,
    _colab_transfer,
    _colab_worker,
    _plan,
)
from particula.remote._records import (
    VERSION,
    ComputeError,
    digest,
    directory,
    exact,
    name,
    present,
    read,
    require,
    write,
)


def profile_terms(profile: dict) -> dict:
    """Accept an operator-configured alias and simple absolute POSIX path."""
    exact(
        profile,
        "schema_version",
        "alias",
        "host",
        "uid",
        "directory",
        "device",
        "versions",
    )
    for key in ("alias", "host"):
        _plan._public(name(profile[key]))
    require(
        type(profile["uid"]) is int and profile["uid"] >= 0,
        "Expected numeric UID",
    )
    base = PurePosixPath(profile["directory"])
    require(
        base.anchor == "/"
        and len(base.parts) > 1
        and str(base) == profile["directory"],
        "Invalid SSH directory",
    )
    for part in base.parts[1:]:
        require(
            part != ".." and bool(re.fullmatch(r"[a-zA-Z0-9_.-]+", part)),
            "Invalid SSH path",
        )
    require(
        profile["device"] in ("CPU", "L4"), "Expected CPU or L4", "unsupported"
    )
    exact(profile["versions"], "python", "particula", "numpy", "scipy")
    require(
        all(
            re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", v)
            for v in profile["versions"].values()
        )
        and profile["versions"]["particula"] == _plan.pins()["particula"],
        "Incompatible versions",
        "environment",
    )
    return profile


def _probe(profile: dict, base: Path, message: dict) -> dict:
    runtime = _plan.environment()
    require(
        runtime["system"] == "Linux"
        and runtime["versions"] == profile["versions"]
        and runtime["code_sha256"] == message["code_sha256"],
        "Remote installation differs",
        "environment",
    )
    observed = _colab_bootstrap.probe(profile["device"], base / "probe")
    require(
        observed["gpu"] == ("NVIDIA L4" if profile["device"] == "L4" else None),
        "Unexpected accelerator",
        "device",
    )
    limits = message["resources"]
    require(
        observed["cpus"] >= limits["cpus"]
        and observed["memory_mib"] >= limits["memory_mib"]
        and observed["free_mib"] * 1024**2 >= message["required_bytes"],
        "Insufficient capacity",
        "capacity",
    )
    return {"environment": runtime, "observed": observed}


def rejection(request: dict, code: str) -> dict:
    """Bind a pre-start check failure to this exact reservation."""
    require(
        code
        in ("environment", "device", "capacity", "input_changed", "invalid"),
        "Unexpected admission failure",
        "unknown",
    )
    return {
        "schema_version": VERSION,
        "reservation_sha256": digest(request),
        "error": code,
    }


def _unstarted(attempt: Path) -> None:
    require(
        not any(
            present(attempt / key)
            for key in ("started", "start.json", "completion.json")
        ),
        "Possible prior launch",
        "unknown",
    )


def _launch(attempt: Path, base: Path, message: dict) -> None:
    """Claim admission once, separating refusal from ambiguous execution."""
    _unstarted(attempt)
    require(
        not present(attempt / "rejected.json"), "Already refused", "unknown"
    )
    try:
        (attempt / "launch.claim").touch(exist_ok=False)
    except FileExistsError as error:
        raise ComputeError("unknown", "Launch already claimed") from error
    request = message["request"]
    expected = digest(request)
    try:
        _probe(message["profile"], base, message)
        run = _colab_worker._resolve(attempt, expected)
    except ComputeError as error:
        _unstarted(attempt)
        write(attempt / "rejected.json", rejection(request, error.code))
        return
    deadline = time.time() + message["resources"]["walltime_s"] + 60
    _colab_worker._run_resolved(attempt, expected, deadline, run)


def _evidence(attempt: Path, *, include_logs: bool = True) -> dict:
    """Return mandatory outcome records even when logs are unavailable."""
    if present(attempt / "rejected.json"):
        _unstarted(attempt)
        return {"rejected.json": read(attempt / "rejected.json")}
    require(
        present(attempt / "completion.json"), "No completion yet", "unknown"
    )
    result = read(attempt / "completion.json")
    records = {
        "start.json": read(attempt / "start.json"),
        "completion.json": result,
    }
    if result["exit_status"] == 0:
        for key in ("outputs.json", "receipt.json"):
            records[key] = read(attempt / key)
    if include_logs and result["diagnostics_sha256"]:
        try:
            logs = _colab_transfer.checked_diagnostics(
                attempt / "diagnostics.json",
                result,
                result["diagnostics_sha256"],
            )
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            ArithmeticError,
            RecursionError,
        ):
            return records
        if logs is not None:
            records["diagnostics.json"] = logs
    return records


def dispatch(message: dict) -> dict:
    """Prepare once, run once, or read receipts without re-launching."""
    profile = profile_terms(message["profile"])
    base = directory(Path(profile["directory"]))
    _plan.check_store(base)
    require(
        platform.node() == profile["host"] and os.geteuid() == profile["uid"],
        "Wrong host or account",
        "identity",
    )
    action = message["action"]
    if action == "validate":
        return _probe(profile, base, message)
    request = message["request"]
    require(
        bool(re.fullmatch("[a-f0-9]{64}", request["run_id"]))
        and bool(re.fullmatch("[a-f0-9]{32}", request["attempt"])),
        "Invalid identity",
    )
    path = base / request["run_id"]
    attempt = path / "attempts" / request["attempt"]
    if action == "prepare":
        probe = _probe(profile, base, message)
        require(
            not present(path), "Remote reservation already exists", "conflict"
        )
        path.mkdir(mode=0o700)
        (attempt / "work").mkdir(parents=True)
        write(attempt / "request.json", request)
        return probe
    for folder in (path, attempt.parent, attempt, attempt / "work"):
        directory(folder)
    require(
        digest(read(attempt / "request.json")) == digest(request),
        "Unexpected SSH reservation",
        "identity",
    )
    if action == "launch":
        _launch(attempt, base, message)
    else:
        require(action in ("inspect", "fetch"), "Unknown action")
    return _evidence(attempt, include_logs=action != "fetch")


def main() -> None:
    """Emit one bounded protocol reply without forwarding study streams."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        message = _json_load(sys.stdin.buffer.read(1024**2))
        reply = {"result": dispatch(message), "request_sha256": digest(message)}
    except ComputeError as error:
        reply = {"error": error.code}
    except (ValueError, KeyError, TypeError, OSError, RecursionError):
        reply = {"error": "provider"}
    sys.stdout.buffer.write(_json_bytes(reply))


if __name__ == "__main__":
    main()
