"""Durable local admission, foreground supervision and verified retrieval."""

import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from particula.remote._evidence import (
    identifiers,
    manifest,
    record_copies,
    verify,
)
from particula.remote._plan import PACKAGE, identity, plan
from particula.remote._records import (
    VERSION,
    ComputeError,
    digest,
    directory,
    name,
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


def lookup(root: Path, key: str) -> dict:
    """Read an immutable reservation without creating a directory or index."""
    path = root / name(key)
    require(path.exists(), "No retained submission", "not_found")
    run = read(directory(path) / "compute-run.json")
    require(
        run["identity"] == identity(root), "Local identity changed", "identity"
    )
    require(
        run_id(run["job"]["submission_id"]) == key == run["run_id"]
        and run["request_sha256"] == digest(run["job"])
        and run["plan_sha256"]
        == digest(
            {
                k: v
                for k, v in run.items()
                if k
                not in ("run_id", "attempt", "parent_attempt", "plan_sha256")
            }
        ),
        "Damaged reservation",
        "integrity",
    )
    return run


def reference(run: dict) -> dict:
    return {
        **identifiers(run),
        "submission_id": run["job"]["submission_id"],
        "scientific_sha256": run["scientific_sha256"],
        "provider_handles": [],
    }


def _initial(run: dict) -> dict:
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
        "started_at": _now(),
        "finished_at": None,
        "exit_status": None,
        "elapsed_s": None,
        "cleanup": "manual",
    }


def _reserve(root: Path, run: dict, files: Path) -> bool:
    """Publish a nonempty run directory once, even with concurrent clients."""
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / run["run_id"]
    with TemporaryDirectory(dir=root) as temp:
        pending = Path(temp)
        attempt = pending / "attempts" / run["attempt"]
        work = attempt / "work"
        work.mkdir(parents=True)
        job = run["job"]
        primary = job["recipe" if job["kind"] == "recipe" else "entry_point"]
        for spec in (primary, *job["inputs"].values()):
            src = regular(files / spec["file"])
            shutil.copyfile(src, work / src.name)
        require(
            plan(job, work, root)["plan_sha256"] == run["plan_sha256"],
            "Staged plan changed",
            "stale_plan",
        )
        write(pending / "compute-run.json", run)
        write(attempt / "status.json", _initial(run))
        try:
            pending.rename(path)
        except OSError:
            if path.exists():
                return False
            raise
    return True


def _launch(run: dict, attempt: Path, trusted: bool) -> int:
    # -I ignores PYTHONPATH, user site and the job directory. Pin the package
    # parent explicitly so a checkout and a wheel use their own runner.
    bootstrap = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from particula.remote._runner import main; "
        "main(sys.argv[2], sys.argv[3] == 'yes')"
    )
    cmd = [
        sys.executable,
        "-I",
        "-B",
        "-c",
        bootstrap,
        str(PACKAGE.parent),
        run["plan_sha256"],
        "yes" if trusted else "no",
    ]
    env = {
        key: os.environ[key]
        for key in ("SYSTEMROOT", "WINDIR")
        if key in os.environ
    }
    with (attempt / "log.txt").open("xb") as stream:
        return subprocess.run(  # noqa: S603 - fixed interpreter, no shell
            cmd,
            cwd=attempt / "work",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=run["job"]["resources"]["walltime_s"],
        ).returncode


def _supervise(run: dict, path: Path, trusted: bool) -> dict:
    attempt = path / "attempts" / run["attempt"]
    status = read(attempt / "status.json")
    start = time.monotonic()
    status["state"] = "failed"
    try:
        status["exit_status"] = _launch(run, attempt, trusted)
        require(status["exit_status"] == 0, "Runner failed", "runner_failed")
        outputs = verify(run, attempt)
        record_copies(run, path, outputs, fetched=False)
        status["state"] = "succeeded"
    except subprocess.TimeoutExpired:
        status["error"] = "timeout"
    except ComputeError as error:
        status["error"] = error.code
    except OSError:
        status["error"] = "local_io"
    status.update(finished_at=_now(), elapsed_s=time.monotonic() - start)
    write(attempt / "status.json", status)
    return status


def submit(root: Path, job_path: Path, approved: str, trusted: bool) -> dict:
    """Atomically reserve before launch and never retry uncertain work."""
    job = read(job_path)
    files = job_path.parent / "files"
    proposed = plan(job, files, root)
    require(proposed["plan_sha256"] == approved, "Plan changed", "stale_plan")
    require(
        job["kind"] == "recipe" or trusted is True,
        "Review this private script and explicitly trust it",
        "trust_required",
    )
    key = run_id(job["submission_id"])
    path = root / key
    run = {
        **proposed,
        "run_id": key,
        "attempt": uuid4().hex,
        "parent_attempt": None,
    }
    if not path.exists() and _reserve(root, run, files):
        status = _supervise(run, path, trusted)
    else:
        run = lookup(root, key)
        require(
            run["plan_sha256"] == approved,
            "Submission ID already bound to another plan",
            "conflict",
        )
        status = inspect_attempt(root, run, run["attempt"], "status")
    return {
        **reference(run),
        "state": status["state"],
        "error": status.get("error"),
    }


def _fetch(run: dict, path: Path, attempt: Path, expected: dict) -> dict:
    copies = path / "copies"
    copies.mkdir(exist_ok=True)
    destination = directory(copies) / attempt.name
    if not destination.exists():
        with TemporaryDirectory(dir=copies) as temp:
            for entry in expected["files"]:
                src = regular(attempt / "work" / name(entry["path"]))
                shutil.copyfile(src, Path(temp) / src.name)
            require(
                manifest(run, Path(temp)) == expected,
                "Corrupt copy",
                "integrity",
            )
            Path(temp).rename(destination)
    require(
        manifest(run, destination) == expected
        and len(list(destination.iterdir())) == len(expected["files"]),
        "Corrupt copy",
        "integrity",
    )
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
    status = read(attempt / "status.json")
    require(
        identifiers(status) == identifiers(run), "Invalid status", "integrity"
    )
    if status["state"] != "succeeded":
        require(operation == "status", "No successful attempt", "unavailable")
        return status
    require(
        type(status["exit_status"]) is int and status["exit_status"] == 0,
        "Invalid exit status",
        "integrity",
    )
    expected = verify(run, attempt)
    if operation == "fetch":
        return _fetch(run, path, attempt, expected)
    return expected if operation == "outputs" else status
