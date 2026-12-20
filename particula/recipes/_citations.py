"""Local, opt-in citation evidence for an accepted recipe execution."""

import errno
import hashlib
import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from shutil import copy2
from tempfile import NamedTemporaryFile, TemporaryDirectory

from particula import __version__
from particula.citations import _runs
from particula.citations._catalog import load_catalog
from particula.execution._cpu_citations import AcceptedEvidence
from particula.execution.analysis_io import load_analysis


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
    # Claim the directory entry replaced by rename. The leaf can itself be a
    # symlink which ceases to exist as soon as the first writer replaces it.
    root = destination.parent / ".particula-citation-locks"
    # Let the filesystem determine whether two leaf names are equivalent.
    # Keeping the leaf separate also supports maximum-length output names.
    try:
        with ExitStack() as stack:
            while True:
                root.mkdir(mode=0o700, exist_ok=True)
                if root.is_symlink():
                    raise ValueError("Citation lock directory is a symlink")
                try:
                    stack.enter_context(_lock(root / destination.name))
                except FileNotFoundError:
                    # Another owner removed the empty directory during entry.
                    continue
                break
            yield
    finally:
        try:
            if not root.is_symlink():
                root.rmdir()
        except OSError as error:
            if error.errno not in {errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST}:
                raise


@contextmanager
def _lock(guard: Path):
    if sys.platform == "win32":
        # Windows releases the name on final handle close, including on exit
        # after process termination. Exclusive creation leaves collisions alone.
        try:
            fd = os.open(
                guard,
                os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY,
                0o600,
            )
        except FileExistsError as exc:
            raise BlockingIOError(
                f"Citation output is busy: {guard.name}"
            ) from exc
        try:
            yield
        finally:
            os.close(fd)
        return

    import fcntl

    # flock is released by the kernel if a publisher dies. The next writer
    # can reclaim the empty directory it left. Different names use different
    # locks, even when all sweep cases share one output directory.
    while True:
        guard.mkdir(mode=0o700, exist_ok=True)
        try:
            fd = os.open(guard, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except FileNotFoundError:
            continue
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BlockingIOError(
                    f"Citation output is busy: {guard.name}"
                ) from exc
            # A previous holder may have unlinked this inode between open
            # and flock. Only the lock at the *current* name grants ownership.
            try:
                current = guard.lstat()
            except FileNotFoundError:
                continue
            if not os.path.samestat(os.fstat(fd), current):
                continue
            try:
                yield
            finally:
                guard.rmdir()
            return
        finally:
            os.close(fd)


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
