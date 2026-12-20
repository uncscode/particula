"""Local, opt-in citation evidence for an accepted recipe execution."""

import errno
import hashlib
import os
import socket
import sys
import unicodedata
from contextlib import contextmanager
from io import FileIO
from pathlib import Path
from shutil import copy2
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock

from particula import __version__
from particula.citations import _runs
from particula.citations._catalog import load_catalog
from particula.execution._cpu_citations import AcceptedEvidence
from particula.execution.analysis_io import load_analysis

# Opening or closing a handle and registering it must be atomic with fork.
# Otherwise even an as-yet unbound socket can be inherited and later keep
# its parent's reservation alive. Do not hold the mutex during publication.
_fork_lock = Lock()
_claim_handles: set[socket.socket | FileIO] = set()


def _after_fork_child():
    try:
        for handle in _claim_handles:
            # Close only this process's copy. Explicitly unlocking a flock
            # would also release the parent's shared open-file description.
            handle.close()
        _claim_handles.clear()
    finally:
        _fork_lock.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_fork_lock.acquire,
        after_in_parent=_fork_lock.release,
        after_in_child=_after_fork_child,
    )


@contextmanager
def _claim_handle(opener, *args, **kwargs):
    with _fork_lock:
        handle = opener(*args, **kwargs)
        _claim_handles.add(handle)
    try:
        yield handle
    finally:
        with _fork_lock:
            _claim_handles.discard(handle)
            handle.close()


@contextmanager
def reserve_outputs(output, companion):
    """Claim both names through analysis save, verification and rollback."""
    if companion is None:
        yield
    else:
        with _reserve(Path(output)), _reserve(Path(companion)):
            yield


@contextmanager
def _reserve(destination: Path):
    # Replacement acts on a directory entry, including when the leaf is a
    # symlink. Use the physical parent and a conservative spelling of the
    # leaf so aliased parents and case-insensitive volumes share a claim.
    parent = destination.parent.stat()
    leaf = unicodedata.normalize("NFD", destination.name.casefold())
    key = hashlib.sha256(
        os.fsencode(f"{parent.st_dev}:{parent.st_ino}:{leaf}")
    ).hexdigest()
    if sys.platform == "linux":
        # Linux abstract socket names have no filesystem entry. The kernel
        # releases the claim when the last socket closes, even on process exit.
        with _claim_handle(
            socket.socket, socket.AF_UNIX, socket.SOCK_DGRAM
        ) as claim:
            try:
                claim.bind(b"\0particula-citations-" + key.encode("ascii"))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                raise BlockingIOError(
                    f"Citation output is busy: {destination}"
                ) from exc
            yield
        return

    # A stable guard file in a per-user directory can be locked on other
    # platforms. Never unlink it: an opener may already hold its inode.
    cache = Path.home() / ".cache" / "particula" / "citation-locks"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _claim_handle((cache / key).open, "a+b", buffering=0) as guard:
        guard.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            raise BlockingIOError(
                f"Citation output is busy: {destination}"
            ) from exc
        yield


class RecipeEvidence:
    """Stage uses locally until all steps, checks and writes succeed."""

    def __init__(self, operation: str):
        self.uses: set[str] = set()
        self.gaps = {f"Incomplete method coverage for {operation}"}

    def wrap(self, runnable):
        """Apply the native CPU owner's dispatch checks at actual execution."""

        def advance(state, **kwargs):
            execute = runnable.execute
            scope = AcceptedEvidence.record_process(
                runnable, execute, self.uses, self.gaps
            )
            if scope is None:
                result = execute(state, **kwargs)
            else:
                with scope:
                    result = execute(state, **kwargs)
                self.uses.update(scope.uses)
                self.gaps.update(scope.gaps)
            self.uses.add("particula")
            return result

        return advance


def publish(evidence, path: Path, output: Path, source):
    """Bind to one opened result, then atomically replace only the companion."""
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        result = load_analysis(stream)
        configuration = result.metadata["configuration"]
        if _runs._recipe_source(result.metadata) != source:
            raise ValueError(
                "Reopened analysis identity differs from this execution"
            )

    steps = configuration["integration"]["steps"]
    time = float(result.arrays["time"][-1])
    snapshot = _runs.capture(
        load_catalog(),
        execution=source["execution_id"],
        boundary=f"step {steps}, time {time!r} s",
        backend="native CPU",
        observed=evidence.uses,
        coverage="partial",
        gaps=evidence.gaps,
        version=__version__,
        recipe=source["simulation_sha256"],
        artifact_digest=digest,
        artifact_kind="simulation-recipe-v1",
    )
    report = _runs.combine([snapshot])
    with TemporaryDirectory(dir=path.parent) as directory:
        previous = Path(directory) / "previous"
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            staged = Path(stream.name)
            stream.write((report.payload + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
            published = os.fstat(stream.fileno())
        # Keep the old detached record available until the final check. A
        # hard link preserves even an old symlink and avoids copying its data.
        if os.path.lexists(path):
            try:
                os.link(path, previous, follow_symlinks=False)
            except OSError:
                copy2(path, previous, follow_symlinks=False)
        _check_saved_bytes(output, digest)
        os.replace(staged, path)
        try:
            _check_saved_bytes(output, digest)
        except (OSError, ValueError):
            if path.exists() and os.path.samestat(published, path.lstat()):
                if os.path.lexists(previous):
                    os.replace(previous, path)
                else:
                    path.unlink()
            raise
    return result, report


def _check_saved_bytes(output: Path, expected_digest: str) -> None:
    # Replacement changes the inode, but in-place ZIP edits can preserve both
    # the inode and the file length. Verify the currently named file itself.
    with output.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
        same_file = os.path.samestat(os.fstat(stream.fileno()), output.stat())
        if actual != expected_digest or not same_file:
            raise ValueError("Analysis changed during citation publication")
