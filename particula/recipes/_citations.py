"""Local, opt-in citation evidence for an accepted recipe execution."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from particula import __version__
from particula.citations import _runs
from particula.citations._catalog import load_catalog
from particula.execution._cpu_citations import AcceptedEvidence
from particula.execution.analysis_io import load_analysis
from particula.execution.archive import _json_bytes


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
        result = load_analysis(stream)
        configuration = result.metadata["configuration"]
        if (
            result.metadata["source_identity"] != source
            or hashlib.sha256(_json_bytes(configuration)).hexdigest()
            != source["simulation_sha256"]
        ):
            raise ValueError(
                "Reopened analysis identity differs from this execution"
            )
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        saved = os.fstat(stream.fileno())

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
    )
    report = _runs.combine([snapshot])
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(tmp.name)
    try:
        with tmp:
            tmp.write((report.payload + "\n").encode("utf-8"))
            tmp.flush()
            os.fsync(tmp.fileno())
        if not os.path.samestat(saved, output.stat()):
            raise ValueError(
                "Analysis replaced while staging citation companion"
            )
        os.replace(staged, path)
        if not os.path.samestat(saved, output.stat()):
            raise ValueError("Analysis replaced during citation publication")
    finally:
        staged.unlink(missing_ok=True)
    return result, report
