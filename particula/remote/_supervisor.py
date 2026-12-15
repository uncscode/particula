"""Linux attempt supervisor and isolated workload entry point."""

import ctypes
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import UUID

from particula.recipes import run_analysis, run_simulation
from particula.remote import _evidence, _local, _plan, _queue, _runner
from particula.remote import _worker_plan as plans
from particula.remote._records import (
    ComputeError,
    digest,
    fingerprint,
    name,
    present,
    read,
    require,
    write,
)

# Exceptions during preparation, execution monitoring or verification carry
# neither a child status nor a device in the terminal record.
WORKER_ERRORS = frozenset(
    {
        "capacity",
        "conflict",
        "environment",
        "identity",
        "input_changed",
        "integrity",
        "invalid",
        "never_started",
        "not_found",
        "stale_plan",
        "unavailable",
        "unsupported",
        "worker_io",
    }
)


def process(pid: int) -> tuple[str, int, int] | None:
    """Read state, session and kernel start ticks, even for unusual names."""
    try:
        data = (
            Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1].split()
        )
        return data[0].decode(), int(data[3]), int(data[19])
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(row: dict) -> bool:
    """Match the session leader, boot, generation and launch token."""
    pid = row["pid"]
    info = process(pid)
    if not info or info[0] == "Z" or info[1:] != (pid, row["generation"]):
        return False
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        return False
    return (
        row["boot"] == _queue.boot()
        and len(args) > 1
        and args[-2] == row["supervisor"].encode()
    )


def empty(session: int, *, exclude: int | None = None) -> bool:
    """Check visible session members, supplementing the kernel group check."""
    for path in Path("/proc").iterdir():
        if path.name.isdecimal() and int(path.name) != exclude:
            pid = int(path.name)
            try:
                info = process(pid)
            except PermissionError:
                # A restricted foreign stat is irrelevant only if the
                # kernel independently confirms a different session.
                try:
                    if os.getsid(pid) == session:
                        return False
                except ProcessLookupError:
                    pass
                except PermissionError:
                    return False
                continue
            if info and info[1] == session and info[0] != "Z":
                return False
    return True


def command(action: str, *args: str) -> list[str]:
    return [
        sys.executable,
        "-I",
        "-Bu",
        "-c",
        (
            "import os; os.setsid()\n"
            if action == "supervise"
            else "import os\nif os.read(0, 1) != b'G': os._exit(1)\n"
        )
        + _local._BOOTSTRAP
        + "from particula.remote import _supervisor\n"
        + f"_supervisor.{action}(*sys.argv[2:])",
        str(_plan.PACKAGE / "__init__.py"),
        *args,
    ]


def environment(row: dict) -> dict:
    return {
        "CUDA_VISIBLE_DEVICES": row["gpu"] or "",
        "OPENBLAS_NUM_THREADS": str(row["cpus"]),
        "MKL_NUM_THREADS": str(row["cpus"]),
        "OMP_NUM_THREADS": str(row["cpus"]),
        "PYTHONUNBUFFERED": "1",
    }


def _cuda_uuid(driver) -> str:
    count = ctypes.c_int()
    ordinal = ctypes.c_int()
    data = ctypes.create_string_buffer(16)
    require(
        driver.cuInit(0) == 0
        and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
        and count.value == 1
        and driver.cuDeviceGet(ctypes.byref(ordinal), 0) == 0
        and driver.cuDeviceGetUuid(data, ordinal) == 0,
        "CUDA device unavailable",
    )
    return "GPU-" + str(UUID(bytes=data.raw))


def _device(gpu: str) -> str:
    if not gpu:
        return "cpu"
    require(
        os.environ["CUDA_VISIBLE_DEVICES"] == gpu
        and _cuda_uuid(ctypes.CDLL("libcuda.so.1")) == gpu,
        "CUDA ordinal does not match the reservation",
    )
    return "cuda:0"


def execute(sha: str, gpu: str) -> None:
    """Run only the pre-approved case inside a fresh process group."""
    work = Path.cwd()
    attempt = work.parent
    run = read(attempt / "launch.json")
    require(digest(run) == sha, "Launch record changed")
    # Recheck the final snapshot in the interpreter that will consume it.
    for spec in plans.specs(run["job"]):
        require(
            fingerprint(work / name(spec["file"]))
            == {"bytes": spec["bytes"], "sha256": spec["sha256"]},
            "Worker input changed",
        )
    device = _device(gpu)
    write(
        attempt / "device.json",
        {**_evidence.identifiers(run), "device": device, "gpu": gpu},
    )
    job = run["job"]
    if job["kind"] == "script":
        _runner._run_script(
            work / name(job["entry_point"]["file"]), job["arguments"]
        )
    elif job["kind"] == "analysis":
        result = run_analysis(
            json.dumps(job["analysis"]), parent=attempt / "parent.analysis"
        )
        require(result.sha256 == run["scientific_sha256"], "Analysis changed")
        write(work / "histogram.json", asdict(result))
    else:
        run_simulation(
            (work / job["recipe"]["file"]).read_bytes(),
            aerosol=work / job["inputs"]["aerosol"]["file"],
            output=work / "history.analysis",
        )
        if "summary.json" in job["outputs"]:
            write(work / "summary.json", _evidence.summary(run, work))


def prepare_success(run: dict, path: Path) -> tuple[dict, dict]:
    """Validate closed outputs and compute both canonical records in memory."""
    work = path / "work"
    names = {spec["file"] for spec in plans.specs(run["job"])}
    require(
        {p.name for p in work.iterdir()} == names.union(run["job"]["outputs"]),
        "Unexpected worker outputs",
    )
    manifest = _evidence.manifest(run, work)
    _evidence.verify_science(run, path)
    return manifest, _evidence.receipt_for_manifest(run, digest(manifest))


def _bind_success(db, row, device, receipt_sha256, *, recovery=False):
    """Pin zero exit and the expected receipt while retaining all resources."""
    with _launch_write(db) as acquired:
        require(acquired, "Cannot record successful exit", "busy")
        changed = db.execute(
            """UPDATE jobs SET exit_status=0, device=?, receipt_sha256=?
            WHERE attempt=? AND supervisor=? AND pid=? AND generation=?
            AND boot=? AND state=? AND pgid IS NOT NULL
            AND exit_status IS NULL AND receipt_sha256 IS NULL""",
            (
                device,
                receipt_sha256,
                row["attempt"],
                row["supervisor"],
                row["pid"] if recovery else os.getpid(),
                row["generation"],
                row["boot"],
                "unknown" if recovery else "running",
            ),
        )
        require(changed.rowcount == 1, "Lost supervisor reservation")


def exit_record(row, code, reason, device, receipt_sha256):
    """Bind a terminal record to one registered supervisor generation."""
    return {
        "schema_version": "1",
        **{
            k: row[k]
            for k in ("supervisor", "boot", "pid", "generation", "attempt")
        },
        "exit_status": code,
        "receipt_sha256": receipt_sha256,
        "failure": reason,
        "device": device,
    }


def success_intent(row, device, receipt_sha256):
    """Bind verified completion to this registration before waiting on WAL."""
    return {
        **exit_record(row, 0, None, device, receipt_sha256),
        **_evidence.identifiers(row),
        "kind": "worker-success",
    }


def _publish_success(db, row, run, path, manifest, receipt):
    """Make the verified exit recoverable before publishing any receipt."""
    sha = digest(receipt)
    device = run["device"]
    try:
        # Leave an independent proof even if the WAL writer stays busy
        # or the commit result is lost.
        plans.immutable(path / "success.json", success_intent(row, device, sha))
        plans.sync_attempt(path)
    finally:
        # Even a failed intent write gets one chance to record the WAL pin.
        # Publication stops on either error. Never replay the transaction.
        _bind_success(db, row, device, sha)
    plans.sync_work(path, run)
    write(path / "outputs.json", manifest)
    plans.sync_attempt(path)
    write(path / "receipt.json", receipt)
    plans._sync(path)
    return sha


def _pulse(db, row: dict, device: str | None) -> bool:
    current = _queue.get(db, row["run_id"], row["attempt"])
    require(
        current["supervisor"] == row["supervisor"]
        and current["pid"] == os.getpid()
        and alive(current),
        "Supervisor identity changed",
    )
    if current["cancel_requested"] is not None:
        return True
    now = time.time()
    if current["device"] != device or now - current["heartbeat"] >= 1:
        try:
            with _queue.transaction(db):
                db.execute(
                    "UPDATE jobs SET heartbeat=?, device=? WHERE attempt=?",
                    (now, device, row["attempt"]),
                )
        except sqlite3.OperationalError as error:
            # Cancellation reads remain independent of heartbeat contention.
            if getattr(error, "sqlite_errorcode", 0) & 255 not in (5, 6):
                raise
    return False


def _observed(path: Path, row: dict) -> str | None:
    if not present(path / "device.json"):
        return None
    record = read(path / "device.json")
    expected = "cuda:0" if row["gpu"] else "cpu"
    require(
        record
        == {
            "schema_version": "1",
            **_evidence.identifiers(row),
            "gpu": row["gpu"] or "",
            "device": expected,
        },
        "Wrong device",
    )
    return expected


def _monitor(db, row, path, pid):
    deadline = time.monotonic() + row["walltime_s"]
    while True:
        # Hold the leader unreaped so its process-group ID cannot be reused.
        done = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        # A late poll can observe a child that already finished.
        if done:
            return None
        if time.monotonic() >= deadline:
            return "timeout"
        if _pulse(db, row, _observed(path, row)):
            return "cancelled"
        time.sleep(0.1)


@contextmanager
def _launch_write(db):
    """Bound writer acquisition without replaying a mutation or a grant."""
    deadline = time.monotonic() + 2
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(_queue.transaction(db))
                break
            except sqlite3.OperationalError as error:
                code = getattr(error, "sqlite_errorcode", 0) & 255
                if db.in_transaction or code not in (
                    sqlite3.SQLITE_BUSY,
                    sqlite3.SQLITE_LOCKED,
                ):
                    raise
                if time.monotonic() >= deadline:
                    yield False
                    return
                time.sleep(0.05)
        # An error during the update or commit is never an invitation to
        # repeat it. Let the launch lease and durable ledger fence recovery.
        yield True


def _release_child(db, row, child):
    """Commit the new process group before permitting any workload code."""
    with _launch_write(db) as acquired:
        if not acquired:
            # No transaction began and the pipe is still closed to work.
            # _work kills and reaps this bootstrap before publication.
            raise ComputeError("never_started", "Launch writer unavailable")
        changed = db.execute(
            """UPDATE jobs SET pgid=? WHERE attempt=? AND supervisor=?
            AND pid=? AND state='running' AND pgid IS NULL
            AND cancel_requested IS NULL""",
            (child.pid, row["attempt"], row["supervisor"], os.getpid()),
        )
    if not changed.rowcount:
        return False
    # Only this supervisor owns the write end. Death before the grant
    # leaves the blocked bootstrap with EOF and no authority to execute.
    child.stdin.write(b"G")
    child.stdin.close()
    return True


def _work(db, row: dict, run: dict, work: Path) -> tuple[int, str | None]:
    path = work.parent
    write(path / "launch.json", run)
    args = command("execute", digest(run), row["gpu"] or "")
    with (
        (path / "log.txt").open("ab") as log,
        subprocess.Popen(  # noqa: S603
            args,
            cwd=work,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            process_group=0,
            env=environment(row),
        ) as child,
    ):
        try:
            reason = (
                _monitor(db, row, path, child.pid)
                if _release_child(db, row, child)
                else "cancelled"
            )
        finally:
            # This supervisor created the group and exclusively owns wait().
            # Kill any remaining descendants even after a clean leader exit.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            code = child.wait()
    while not empty(os.getpid(), exclude=os.getpid()):
        time.sleep(0.05)
    return code, reason


def _parent(db, root, run):
    parent = run["parent"]
    actual = plans.parent_binding(db, root, parent["run_id"], parent["attempt"])
    require(actual == parent, "Parent changed", "integrity")
    return plans.folder(root, parent) / "work" / "history.analysis"


def _attempt(db, root, row, run, profile):
    # Authenticate the exact parent before prepare reads histogram inputs.
    parent = _parent(db, root, run) if "parent" in run else None
    work = plans.prepare(root, row, run, profile)
    path = work.parent
    if parent is not None:
        shutil.copyfile(parent, path / "parent.analysis")
    if _pulse(db, row, None):
        return None, "cancelled", None
    code, reason = _work(db, row, run, work)
    device = _observed(path, row)
    if not reason and code == 0:
        require(device is not None, "Missing device evidence")
        if "parent" in run:
            _parent(db, root, run)
    return code, reason or ("execution" if code else None), device


def supervise(base: str, run_id: str, attempt: str, token: str) -> None:
    """Register under the inherited launch lock before spawning any work."""
    root = Path(base)
    path = plans.folder(root, {"run_id": run_id, "attempt": attempt})
    require(
        os.path.samestat(os.fstat(3), (root / (name(token) + ".lock")).stat()),
        "Wrong launch lease",
    )
    profile = _queue.policy(root, path / "profile.json")
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    pid = os.getpid()
    info = process(pid)
    if info is None or info[1] != pid:
        raise ComputeError("identity", "Missing supervisor session")
    with _queue.connect(root, profile) as db:
        with _launch_write(db) as acquired:
            if not acquired:
                # The dispatcher can retire the unregistered claim once
                # the inherited lease is free. No bootstrap exists yet.
                return
            changed = db.execute(
                """UPDATE jobs SET state='running',pid=?,
                generation=?,heartbeat=? WHERE attempt=? AND run_id=?
                AND supervisor=? AND boot=? AND state='claimed'""",
                (
                    pid,
                    info[2],
                    time.time(),
                    attempt,
                    run_id,
                    token,
                    _queue.boot(),
                ),
            )
            require(changed.rowcount == 1, "Retired launch")
            row = _queue.get(db, run_id, attempt)
        try:
            run = plans.stored(root, row)
            code, reason, device = _attempt(db, root, row, run, profile)
            if reason is None:
                run = {**run, "device": device}
                manifest, receipt = prepare_success(run, path)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            ArithmeticError,
        ) as error:
            code, device = None, None
            reason = (
                error.code
                if isinstance(error, ComputeError)
                and error.code in WORKER_ERRORS
                else "worker_io"
            )
        require(empty(pid, exclude=pid), "Session still active")
        receipt_sha256 = None
        if reason is None:
            receipt_sha256 = _publish_success(
                db, row, run, path, manifest, receipt
            )
        write(
            path / "exit.json",
            exit_record(row, code, reason, device, receipt_sha256),
        )
        plans.sync_attempt(path)
