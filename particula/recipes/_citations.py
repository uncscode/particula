"""Local, opt-in citation evidence for an accepted recipe execution."""

import hashlib
import os
from pathlib import Path
from shutil import copy2
from tempfile import NamedTemporaryFile, TemporaryDirectory

from particula import __version__
from particula.citations import _runs
from particula.citations._catalog import load_catalog
from particula.execution._cpu_citations import AcceptedEvidence
from particula.execution.analysis_io import load_analysis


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
