"""One local CPU enclosure for the installed recipe runner, never a shell."""

import os
import platform
import selectors
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from particula.execution.archive import _json_bytes
from particula.remote._admission.contract import MIB, identifier
from particula.remote._plan import environment
from particula.remote._records import ComputeError, require

SCRATCH = 32 * MIB
TASKS = 16
ENV = {
    "LC_ALL": "C.UTF-8",
    "PWD": "/work",
    "HOME": "/work",
    "TMPDIR": "/work",
    "XDG_CACHE_HOME": "/work/cache",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
_BOOT = (
    "import sys; sys.path.insert(0,'/packages'); "
    "from particula.remote._admission.enclosed import main; main()"
)


def policy():
    """Pin the installed implementation and host family in every approval."""
    base = Path(sys.base_prefix)
    require(
        sys.platform == "linux"
        and os.geteuid() != 0
        and platform.machine() == "x86_64"
        and sys.version_info[:2] == (3, 12)
        and sys.prefix != sys.base_prefix
        and (base / "bin/python3.12").resolve()
        == Path(sys.executable).resolve()
        and base.name.startswith("cpython-3.12.")
        and Path(__file__).resolve().parents[3] == _packages()
        and (_packages() / "particula").is_dir(),
        "Requires the installed Linux CPU runner in a dedicated environment",
        "unsupported",
    )
    return {
        "scheduler": "worker",
        "isolation": "bubblewrap-systemd-v2",
        "device": "cpu",
        "tasks": TASKS,
        "scratch_bytes": SCRATCH,
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "code_sha256": environment()["code_sha256"],
    }


def _packages():
    return Path(sysconfig.get_path("purelib")).resolve()


def _group(token):
    identifier(token)
    uid = os.geteuid()
    return Path(
        f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service"
        f"/app.slice/particula-{token}.scope"
    )


def vacant(token):
    """Require evidence of an empty or removed task-specific scope."""
    path = _group(token)
    for attempt in range(5):
        if attempt:
            time.sleep(0.02)
        try:
            events = (path / "cgroup.events").read_text().splitlines()
        except OSError:
            # Removal can race even an open cgroup.events descriptor.
            # Only a visible parent can confirm the scope disappeared.
            try:
                if path.name not in os.listdir(path.parent):
                    return True
            except OSError:
                pass
        else:
            if "populated 1" in events:
                return False
            if "populated 0" in events:
                return True
    return False


def _command(token, source, memory, seconds, mode):
    group = _group(token)
    argv = [
        "/usr/bin/systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--unit=" + group.name,
        "-p",
        "CPUQuota=100%",
        "-p",
        f"MemoryMax={memory}M",
        "-p",
        "MemorySwapMax=0",
        "-p",
        f"TasksMax={TASKS}",
        "-p",
        f"RuntimeMaxSec={seconds}s",
        "-p",
        "TimeoutStopSec=1s",
        "/usr/bin/bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--disable-userns",
        "--unshare-pid",
        "--unshare-net",
        "--unshare-uts",
        "--unshare-ipc",
        "--unshare-cgroup",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--ro-bind",
        "/usr/lib",
        "/usr/lib",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib",
        "/lib64",
        "--ro-bind",
        sys.base_prefix,
        "/python",
        "--ro-bind",
        str(source),
        "/input",
        "--dev-bind",
        "/dev/null",
        "/dev/null",
        "--dev-bind",
        "/dev/urandom",
        "/dev/urandom",
        "--proc",
        "/proc",
        "--remount-ro",
        "/proc",
        "--size",
        str(SCRATCH),
        "--tmpfs",
        "/work",
        "--chdir",
        "/work",
    ]
    for package in (
        "particula",
        "numpy",
        "numpy.libs",
        "scipy",
        "scipy.libs",
        "typing_extensions.py",
        "yaml",
    ):
        argv.extend(
            ["--ro-bind", str(_packages() / package), "/packages/" + package]
        )
    for key in ("cpu.max", "memory.max", "memory.swap.max", "pids.max"):
        argv.extend(["--ro-bind", str(group / key), "/limits/" + key])
    for key, value in ENV.items():
        argv.extend(["--setenv", key, value])
    return [
        *argv,
        "--remount-ro",
        "/",
        "/python/bin/python3.12",
        "-I",
        "-S",
        "-B",
        "-c",
        _BOOT,
        mode,
        str(memory),
    ]


class RunnerError(ComputeError):
    """Expose only a fixed category and the observed launcher return code."""

    def __init__(self, code, exit_status):
        super().__init__(code, "Isolated process did not complete")
        self.exit_status = exit_status


def _check_grant(child, deadline):
    # A buffered readiness byte can outlive the launcher. Never classify
    # a known setup exit as a timeout or cancellation.
    status = child.poll()
    if status is not None:
        raise RunnerError("unavailable", status)
    require(time.monotonic() < deadline, "Wall time exceeded", "timeout")


def _grant(child, deadline, release):
    _check_grant(child, deadline)
    if release is not None:
        try:
            release()
        except ComputeError as exc:
            if exc.code == "cancelled":
                status = child.poll()
                if status is not None:
                    raise RunnerError("unavailable", status) from exc
            raise
        # Committing the durable transition can itself consume the budget.
        _check_grant(child, deadline)
    child.stdin.write(b"G")
    child.stdin.flush()


def _collect(child, deadline, cancel, release):
    # Do not release the runner until it has entered the scope. If a
    # dispatcher disappears before launch, EOF cannot authorize execution.
    ready = False
    output = bytearray()
    with selectors.DefaultSelector() as poll:
        poll.register(child.stdout, selectors.EVENT_READ)
        while True:
            # An exit already visible to the supervisor wins over a late
            # stop request. Drain any remaining buffered reply in that case.
            if cancel() and child.poll() is None:
                raise ComputeError("cancelled", "Cancellation requested")
            remaining = deadline - time.monotonic()
            if remaining <= 0 and (child.poll() is None or not poll.select(0)):
                raise ComputeError("timeout", "Wall time exceeded")
            if poll.select(max(0, min(remaining, 0.05))):
                block = os.read(child.stdout.fileno(), 65536)
                if not block:
                    break
                if not ready:
                    require(block == b"R", "Runner not ready", "unavailable")
                    _grant(child, deadline, release)
                    ready = True
                    continue
                output.extend(block)
                require(len(output) <= SCRATCH, "Output limit", "quota")
    try:
        status = child.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired as exc:
        raise ComputeError("timeout", "Wall time exceeded") from exc
    if status or not ready:
        raise RunnerError("runner_exit" if ready else "unavailable", status)
    return bytes(output)


def invoke(
    token, mode, inputs, memory, seconds, cancel=lambda: False, *, release=None
):
    """Run a fixed entry point with a bounded reply and no writable bind."""
    require(
        mode == "probe" or (mode == "execute" and release is not None),
        "Missing launch authorization",
    )
    with TemporaryDirectory() as temp:
        source = Path(temp)
        for key, data in inputs.items():
            require(
                key in {"control", "recipe", "aerosol", "parent"},
                "Invalid role",
            )
            (source / key).write_bytes(data)
        deadline = time.monotonic() + seconds
        try:
            child = subprocess.Popen(  # noqa: S603
                _command(token, source, memory, seconds, mode),
                cwd=source,
                env={"XDG_RUNTIME_DIR": f"/run/user/{os.geteuid()}"},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            # No launcher was created, so there is no scope to reconcile.
            raise ComputeError("unavailable", "Isolation unavailable") from exc

        def authorize():
            release(lambda: _check_grant(child, deadline))

        try:
            with child:
                try:
                    return _collect(
                        child,
                        deadline,
                        cancel,
                        authorize if release is not None else None,
                    )
                finally:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=2)
        except (ComputeError, OSError, subprocess.SubprocessError) as exc:
            code = exc.code if isinstance(exc, ComputeError) else "unavailable"
            raise RunnerError(code, child.returncode) from exc
        finally:
            until = time.monotonic() + 2
            while not vacant(token):
                require(time.monotonic() < until, "Stop unconfirmed", "unknown")
                time.sleep(0.02)


def qualify():
    """Exercise the real enclosure before admission, independently of SQLite."""
    profile = policy()
    challenge = uuid4().hex
    report = invoke(
        uuid4().hex, "probe", {"control": challenge.encode()}, 512, 15
    )
    require(
        report == _json_bytes([challenge, profile["code_sha256"]]),
        "Isolation qualification failed",
        "unavailable",
    )
    return profile
