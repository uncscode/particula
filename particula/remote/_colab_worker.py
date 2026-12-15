"""One installed foreground supervisor on a private Linux Colab runtime."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO

from particula.remote import _analysis, _plan, _runner
from particula.remote._evidence import identifiers, verify
from particula.remote._records import digest, fingerprint, read, require, write


def _resolve(attempt: Path, expected: str) -> dict:
    """Reconstruct the job from the transferred bytes and installed pins."""
    request = read(attempt / "request.json")
    require(
        fingerprint(attempt / "request.json")["sha256"] == expected,
        "Unexpected request",
    )
    root = attempt.parents[2]
    operation = None if "slurm_site" in request else _plan.RECIPE_OPERATION
    run = _analysis.bind(
        _plan.plan(request["job"], attempt / "work", root, operation=operation),
        request.get("parent"),
    )
    require(
        run["environment"]["versions"] == request["versions"]
        and run["request_sha256"] == request["request_sha256"]
        and run["scientific_sha256"] == request["scientific_sha256"]
        and attempt.name == request["attempt"]
        and attempt.parents[1].name == request["run_id"],
        "Staged plan changed",
    )
    if "slurm_site" in request:
        run["slurm_site"] = request["slurm_site"]
    return {**run, **identifiers(request)}


def _tail(stream: BinaryIO) -> str:
    stream.seek(max(0, stream.seek(0, os.SEEK_END) - 8192))
    text = stream.read(8192).decode("utf-8", errors="replace")
    return "\n".join(
        "[redacted]" if _plan._SECRET.search(line) else line
        for line in text.splitlines()
    )


def _supervise(attempt: Path, expected: str, deadline: float) -> int:
    run = _resolve(attempt, expected)
    return _run_resolved(attempt, expected, deadline, run)


def _run_resolved(
    attempt: Path, expected: str, deadline: float, run: dict
) -> int:
    """Start a verified attempt once and publish its completion."""
    _plan.check_workspace(run, attempt / "work")
    # The workstation approval replaces the worker's local plan digest.
    # Pin the complete worker reservation before any study code can run.
    reservation_sha256 = digest(run)
    write(attempt.parents[1] / "compute-run.json", run)
    start = time.time()
    limit = min(run["job"]["resources"]["walltime_s"], deadline - start)
    require(limit > 0, "Expired attempt")
    # The one-shot marker survives SSH loss and excludes a second launch.
    (attempt / "started").touch(exist_ok=False)
    write(attempt / "start.json", {**identifiers(run), "started_at": start})
    timed_out = False
    diagnostics = None
    try:
        parent_sha256 = _analysis.check_parent(run, attempt, stage=True)
    except (OSError, ValueError):
        code = 74
    else:
        code, timed_out, diagnostics = _execute(
            attempt, expected, min(limit, deadline - time.time())
        )
        try:
            _analysis.check_parent(run, attempt, expected=parent_sha256)
        except (OSError, ValueError):
            code = 74
    write(
        attempt / "completion.json",
        {
            **identifiers(run),
            "reservation_sha256": reservation_sha256,
            "started_at": start,
            "finished_at": time.time(),
            "exit_status": code,
            "timeout": timed_out,
            "diagnostics_sha256": diagnostics,
        },
    )
    return code


def _execute(
    attempt: Path, expected: str, limit: float
) -> tuple[int, bool, str | None]:
    run = read(attempt.parents[1] / "compute-run.json")
    if limit <= 0:
        return 124, True, None
    timed_out = False
    diagnostics = None
    with TemporaryFile() as stdout, TemporaryFile() as stderr:
        process = subprocess.Popen(  # noqa: S603
            [sys.executable, "-I", "-B", "-m", WORKER, "child", expected],
            cwd=attempt / "work",
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            timed_out = True
            code = 124
        try:
            logs = attempt / "diagnostics.json"
            write(
                logs,
                {
                    **identifiers(run),
                    "stdout": _tail(stdout),
                    "stderr": _tail(stderr),
                },
            )
            diagnostics = fingerprint(logs)["sha256"]
        except OSError:
            pass
    if code == 0:
        try:
            if run["job"]["kind"] == "script":
                os.chdir(attempt / "work")
                _runner.finalize_script(digest(run))
            verify(run, attempt)
        except (OSError, ValueError, SystemExit):
            code = 74
    return code, timed_out, diagnostics


WORKER = "particula.remote._colab_worker"

if __name__ == "__main__":
    if sys.argv[1] == "child":
        work = Path.cwd()
        staged = _resolve(work.parent, sys.argv[2])
        require(
            digest(staged)
            == digest(read(work.parents[2] / "compute-run.json")),
            "Staging changed",
        )
        _analysis.check_parent(staged, work.parent)
        _runner.execute(staged, work, True)
    else:
        # Keep the foreground deadline active if the SSH channel hangs up.
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        folder = Path(sys.argv[1])
        sys.exit(_supervise(folder, sys.argv[2], float(sys.argv[3])))
