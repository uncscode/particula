"""Bind a reviewed experiment to recoverable Local Compute submissions."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from particula import Aerosol
from particula.execution.analysis_io import AnalysisResult, load_analysis
from particula.execution.archive import _json_bytes
from particula.experiments.model import Experiment
from particula.recipes import save_aerosol
from particula.remote import ComputeClient

if TYPE_CHECKING:
    from particula.experiments.paired import PairedResults

_LIMITS = {"slot_pair_steps": 2_250_000, "output_bytes": 26_752}
_RESOURCES = {
    "backend": "numpy",
    "cpus": 1,
    "memory_mib": 1024,
    "walltime_s": 60,
}


class ExperimentError(ValueError):
    """Expose the error code, known IDs and any case budget details."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        state: str | None = None,
        operation: str | None = None,
        details: dict | None = None,
        **ids: str,
    ):
        """Bind a failed operation to the available identifiers."""
        super().__init__(message)
        self.code = code
        self.ids = ids
        self.state = state
        self.operation = operation
        self.details = details


def _request(client: ComputeClient, action: str, **options) -> dict:
    response = client.request(action, **options)
    if not response["ok"]:
        reference = {**options, **response.get("result", {})}
        ids = {k: reference[k] for k in ("run_id", "attempt") if k in reference}
        raise ExperimentError(
            **response["error"],
            state=reference.get("state"),
            operation=action,
            **ids,
        )
    return response["result"]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ordinary(path: Path) -> Path:
    if path.is_symlink() or path.is_junction():
        raise ValueError("linked experiment paths are unsupported")
    return path


def _workspace() -> Path:
    return _ordinary(_ordinary(Path.cwd() / ".artifacts") / "experiments")


def _declare(path: Path, kind: str) -> dict:
    data = _ordinary(path).read_bytes()
    return {
        "file": path.name,
        "type": kind,
        "bytes": len(data),
        "sha256": _sha(data),
    }


def _allowed(estimates: dict) -> bool:
    return all(estimates[key] <= bound for key, bound in _LIMITS.items())


def _stage(
    client: ComputeClient, case: Path, submission_id: str, resources: dict
) -> dict:
    """Declare exactly two inputs and resolve the local Compute job."""
    files = case / "files"
    job = {
        "schema_version": "1",
        "kind": "recipe",
        "submission_id": submission_id,
        "recipe": _declare(files / "simulation.json", "simulation"),
        "inputs": {"aerosol": _declare(files / "initial.aerosol", "aerosol")},
        "resources": resources,
        "outputs": ["history.analysis"],
    }
    source = case / "job.json"
    source.write_bytes(_json_bytes(job))
    return _request(client, "plan", job=source)


def prepare(
    experiment: Experiment, state: Aerosol, recipe: dict, assumptions: dict
) -> "ExperimentPlan":
    """Stage the original executable v1 inputs separately from the review."""
    handle = uuid4().hex
    case = _workspace() / handle
    files = case / "files"
    case.mkdir(parents=True, mode=0o700)
    files.mkdir()
    request = experiment.to_json().encode()
    (case / "experiment.json").write_bytes(request)
    (files / "simulation.json").write_bytes(_json_bytes(recipe))
    save_aerosol(state, files / "initial.aerosol")
    client = ComputeClient(_ordinary(case / "runs"))
    plan = _stage(client, case, handle, _RESOURCES)
    job = plan["job"]
    estimates = plan["estimates"]
    warnings = [
        "The runnable flag checks resource limits only. Dense populations "
        "can lose accuracy or fail at 0.1 s. Test a smaller step with an "
        "advanced recipe and check convergence.",
        "CPU and memory are advisory. Numeric bytes exclude overhead.",
    ]
    if not _allowed(estimates):
        warnings.append(
            "Planning only. Interactive work or history limit exceeded."
        )
    review = _json_bytes(
        {
            "handle": handle,
            "compute_plan_sha256": plan["plan_sha256"],
            "scientific_sha256": plan["scientific_sha256"],
            "aerosol_sha256": plan["resolved"]["inputs"]["aerosol"]["sha256"],
            "experiment_sha256": _sha(request),
            "assumptions": assumptions,
            "job": job,
            "estimates": estimates,
            "records": len(plan["resolved"]["observations"]["times_s"]),
            "limits": _LIMITS,
            "runnable": _allowed(estimates),
            "warnings": warnings,
        }
    )
    (case / "review.json").write_bytes(review)
    return ExperimentPlan(handle, _sha(review))


@dataclass(frozen=True)
class ExperimentPlan:
    """Reopen with the handle and plan_sha256 in the same working directory."""

    handle: str
    plan_sha256: str

    @property
    def directory(self) -> Path:
        """Return the private case directory within the fixed workspace."""
        if not re.fullmatch("[0-9a-f]{32}", self.handle):
            raise ValueError("invalid experiment handle")
        return _ordinary(_workspace() / self.handle)

    def _review(self) -> tuple[bytes, dict]:
        """Keep the verified source bytes separate from the public summary."""
        source = _ordinary(self.directory / "experiment_plan.json")
        if not source.exists():
            source = _ordinary(self.directory / "review.json")
        data = source.read_bytes()
        if _sha(data) != self.plan_sha256:
            raise ExperimentError("stale_plan", "Experiment plan changed")
        review = json.loads(data)
        if review["handle"] != self.handle:
            raise ExperimentError("stale_plan", "Wrong experiment handle")
        return data, review

    @property
    def summary(self) -> dict:
        """Return the verified review plus its SHA-256 digest."""
        _, review = self._review()
        return {**review, "plan_sha256": self.plan_sha256}

    def _inputs(self, review: dict) -> dict[str, bytes]:
        case = self.directory
        files = _ordinary(case / "files")
        declarations = {
            "experiment.json": (case, review["experiment_sha256"]),
            "simulation.json": (files, review["job"]["recipe"]["sha256"]),
            "initial.aerosol": (
                files,
                review["job"]["inputs"]["aerosol"]["sha256"],
            ),
        }
        inputs = {}
        for name, (parent, digest) in declarations.items():
            data = _ordinary(parent / name).read_bytes()
            if _sha(data) != digest:
                raise ExperimentError("stale_plan", f"{name} changed")
            inputs[name] = data
        return inputs

    def run(self) -> "ExperimentResults | PairedResults":
        """Submit once and reopen the verified local histories.

        The first call checks the inputs and budget, then writes a claim in
        the case directory before submission. Even after interruption, later
        calls only inspect that submission. ExperimentError carries the
        failure code and any known run and attempt IDs. For a paired mass
        budget failure, its details include the case, signed relative
        residuals, record times in seconds and exclusive limit.
        """
        review = self.summary
        if "cases" in review:
            from particula.experiments.paired import submit_pair

            return submit_pair(self, review)
        case = self.directory
        marker = case / "submitted"
        if marker.exists():
            return self.inspect()
        if not review["runnable"] or not _allowed(review["estimates"]):
            raise ExperimentError(
                "limit", "Interactive experiment limit exceeded"
            )
        self._inputs(review)
        job = _ordinary(case / "job.json")
        if job.read_bytes() != _json_bytes(review["job"]):
            raise ExperimentError("stale_plan", "Job changed")
        client = ComputeClient(_ordinary(case / "runs"))
        # Claim even an interrupted submit. Never infer safety to resubmit
        # from a missing response or an unavailable Compute store.
        try:
            marker.touch(exist_ok=False)
        except FileExistsError:
            return self.inspect()
        ref = _request(
            client, "submit", job=job, plan_sha256=review["compute_plan_sha256"]
        )
        return self._read_result(client, ref, review)

    def inspect(self) -> "ExperimentResults | PairedResults":
        """Look up the submission and fetch a verified copy into the case.

        Single-case failures raise ExperimentError. Paired inspection
        reports each outcome, including failed, unknown and unstarted cases.
        Changed reviews raise ExperimentError for both profiles.
        """
        review = self.summary
        if "cases" in review:
            from particula.experiments.paired import inspect_pair

            return inspect_pair(self, review)
        client = ComputeClient(_ordinary(self.directory / "runs"))
        try:
            ref = _request(client, "lookup", submission_id=self.handle)
        except ExperimentError as error:
            if (
                error.code == "not_found"
                and (self.directory / "submitted").exists()
            ):
                raise ExperimentError(
                    error.code,
                    "Submission outcome is unknown. Inspect this plan later "
                    "and do not resubmit.",
                    operation=error.operation,
                    state=error.state,
                    details=error.details,
                    **error.ids,
                ) from error
            raise
        return self._read_result(client, ref, review)

    def _read_result(
        self, client: ComputeClient, ref: dict, review: dict
    ) -> "ExperimentResults":
        ids = {k: ref[k] for k in ("run_id", "attempt")}
        if (
            ref.get("submission_id") != review["job"]["submission_id"]
            or ref.get("plan_sha256") != review["compute_plan_sha256"]
            or ref.get("scientific_sha256") != review["scientific_sha256"]
        ):
            raise ExperimentError(
                "integrity", "Attempt differs from reviewed Compute plan", **ids
            )
        status = _request(client, "status", **ids)
        if status["state"] != "succeeded":
            raise ExperimentError(
                status.get("error") or status["state"],
                "No verified successful attempt",
                state=status["state"],
                **ids,
            )
        _request(client, "fetch", **ids)
        path = (
            client.root
            / ids["run_id"]
            / "copies"
            / ids["attempt"]
            / "history.analysis"
        )
        try:
            history = load_analysis(path)
        except (OSError, ValueError) as error:
            raise ExperimentError(
                "integrity", "Cannot reopen verified history", **ids
            ) from error
        identity = history.metadata["source_identity"]
        if (
            identity["simulation_sha256"] != review["scientific_sha256"]
            or identity["aerosol_sha256"] != review["aerosol_sha256"]
        ):
            raise ExperimentError(
                "integrity", "History identity mismatch", **ids
            )
        return ExperimentResults(self, ids, history, path)


@dataclass(frozen=True)
class ExperimentResults:
    """Expose the reopened AnalysisResult and concise one-box diagnostics."""

    plan: ExperimentPlan
    ids: dict
    history: AnalysisResult
    _path: Path

    def summary(self) -> dict:
        """Report initial and final time (s) and densities (m⁻³ and kg/m³).

        Maximum relative mass drift is the largest absolute fractional
        change from the initial particle mass density across saved times.
        """
        data = self.history.arrays
        mass = data["particle_mass_density"][:, 0, 0]
        number = data["number_density"][:, 0]
        review = self.plan.summary
        return {
            **self.ids,
            "handle": self.plan.handle,
            "scientific_sha256": review["scientific_sha256"],
            "aerosol_sha256": review["aerosol_sha256"],
            "records": len(mass),
            "time_s": data["time"][[0, -1]].tolist(),
            "number_density_m3": number[[0, -1]].tolist(),
            "particle_mass_density_kg_m3": mass[[0, -1]].tolist(),
            "max_relative_mass_drift": float(
                np.max(np.abs(mass / mass[0] - 1))
            ),
            "warnings": review["warnings"],
        }

    def save(self, directory: str | Path) -> Path:
        """Export the reviewed inputs, history and a standalone replay script.

        Returns the new bundle path. An existing directory raises
        FileExistsError. Changed inputs raise ExperimentError before writing.
        An I/O failure can leave a partial directory. The final replay.py
        appears only after all bundle files have been written and closed.
        """
        review_bytes, review = self.plan._review()
        inputs = self.plan._inputs(review)
        verified = self.plan.inspect()
        if not isinstance(verified, ExperimentResults):
            raise ExperimentError("integrity", "Expected one case")
        script = Path(__file__).with_name("examples") / "replay.py"
        files = {
            **inputs,
            "review.json": review_bytes,
            "history.analysis": verified._path.read_bytes(),
            ".replay.tmp": script.read_bytes(),
        }
        bundle = Path(directory)
        bundle.mkdir(mode=0o700)
        for name, data in files.items():
            with (bundle / name).open("xb") as stream:
                stream.write(data)
        (bundle / ".replay.tmp").rename(bundle / "replay.py")
        return bundle
