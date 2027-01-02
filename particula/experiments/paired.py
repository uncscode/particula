"""Review, admit and recover two dry chamber cases in one local store."""

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from particula import Aerosol
from particula.execution.analysis_io import AnalysisResult
from particula.execution.archive import _json_bytes
from particula.experiments.local import (
    _RESOURCES,
    ExperimentError,
    ExperimentPlan,
    ExperimentResults,
    _ordinary,
    _request,
    _sha,
    _stage,
    _workspace,
)
from particula.experiments.model import CHAMBER, Experiment
from particula.recipes import save_aerosol
from particula.remote import ComputeClient

# Bound a single 150-bin job at 2400 steps and the pair at 2160 steps
# each. Allow two wall configurations and 361 full records in either case.
_CASE = {
    "slot_pair_steps": 54_000_000,
    "wall_slot_steps": 360_000,
    "total_substeps": 4800,
    "output_bytes": 1_000_000,
    "walltime_s": 120,
}
_TOTAL = {
    "slot_pair_steps": 97_200_000,
    "wall_slot_steps": 648_000,
    "total_substeps": 8640,
    "output_bytes": 1_800_000,
    "walltime_s": 240,
}
_MASS_LIMIT = 1.3e-4
_WARNINGS = [
    "Illustrative dry spheres. Check grid, tails, step and process order "
    "for convergence before scientific use.",
    "Admission checks resources only. Dense populations can fail or lose "
    "accuracy. CPU and memory are advisory. "
    "Numeric bytes exclude overhead.",
    f"The exclusive {_MASS_LIMIT:.3%} mass residual limit is calibrated on "
    "the six-hour example. Other inputs can fail even when runnable. "
    "Check grid and time-step refinement before interpreting results.",
    "The airborne gap includes altered coagulation. Use cumulative deposition "
    "for wall removal per air volume.",
]


def _budget(cases: dict) -> tuple[dict, bool]:
    """Count work even on sparse schedules and sum foreground deadlines."""
    totals = dict.fromkeys(_TOTAL, 0)
    allowed = True
    for case in cases.values():
        work = {
            "wall_slot_steps": 0,
            **case["estimates"],
            "walltime_s": case["job"]["resources"]["walltime_s"],
        }
        for key, limit in _CASE.items():
            totals[key] += work[key]
            if work[key] > limit or totals[key] > _TOTAL[key]:
                allowed = False
    return totals, allowed


def _case_dir(root: Path, name: str) -> Path:
    return _ordinary(_ordinary(root / "cases") / name)


def prepare_pair(
    experiment: Experiment, state: Aerosol, recipes: dict, assumptions: dict
) -> ExperimentPlan:
    """Pin both local approvals before admitting either job."""
    handle = uuid4().hex
    root = _workspace() / handle
    request = experiment.to_json().encode()
    root.mkdir(parents=True, mode=0o700)
    (root / "experiment.json").write_bytes(request)
    save_aerosol(state, root / "initial.aerosol")
    aerosol = (root / "initial.aerosol").read_bytes()
    client = ComputeClient(root / "runs")
    cases = {}
    for name, recipe in recipes.items():
        case = _case_dir(root, name)
        files = case / "files"
        files.mkdir(parents=True)
        (files / "initial.aerosol").write_bytes(aerosol)
        (files / "simulation.json").write_bytes(_json_bytes(recipe))
        plan = _stage(
            client, case, uuid4().hex, {**_RESOURCES, "walltime_s": 120}
        )
        config = plan["resolved"]
        obs = config["observations"]
        cases[name] = {
            "job": plan["job"],
            "compute_plan_sha256": plan["plan_sha256"],
            "scientific_sha256": plan["scientific_sha256"],
            "aerosol_sha256": config["inputs"]["aerosol"]["sha256"],
            "estimates": plan["estimates"],
            "processes": config["processes"],
            "integration": config["integration"],
            "execution_mode": config["execution_mode"],
            "simulation_version": config["schema_version"],
            "fields": obs["fields"],
            "every_steps": obs["every_steps"],
            "records": len(obs["times_s"]),
            "time_s": [obs["times_s"][0], obs["times_s"][-1]],
            "warnings": list(_WARNINGS[:-1]),
        }
        if config["schema_version"] == "2":
            cases[name]["wall_integration"] = "forward_euler"
    identities = {case["aerosol_sha256"] for case in cases.values()}
    if len(identities) != 1:
        raise ExperimentError("integrity", "Expected one shared aerosol")
    shared = identities.pop()
    totals, allowed = _budget(cases)
    science = {
        "profile": CHAMBER,
        "defaults": assumptions[CHAMBER],
        "user_si": assumptions["user_si"],
        "cases": sorted(case["scientific_sha256"] for case in cases.values()),
    }
    warnings = list(_WARNINGS)
    if not allowed:
        warnings.append("Planning only. Local case or combined limit exceeded.")
    review = _json_bytes(
        {
            "handle": handle,
            "experiment_sha256": _sha(request),
            "scientific_sha256": _sha(_json_bytes(science)),
            "aerosol_sha256": shared,
            "assumptions": assumptions,
            "cases": cases,
            "estimates": totals,
            "limits": {"case": _CASE, "combined": _TOTAL},
            "max_relative_mass_residual_exclusive": _MASS_LIMIT,
            "runnable": allowed,
            "warnings": warnings,
        }
    )
    (root / "experiment_plan.json").write_bytes(review)
    return ExperimentPlan(handle, _sha(review))


def _checked(path: Path, expected: str) -> bytes:
    data = _ordinary(path).read_bytes()
    if _sha(data) != expected:
        raise ExperimentError("stale_plan", f"{path.name} changed")
    return data


def _inputs(root: Path, review: dict) -> dict[str, bytes]:
    files = {
        "experiment.json": _checked(
            root / "experiment.json", review["experiment_sha256"]
        ),
    }
    for name, case in review["cases"].items():
        job = case["job"]
        digest = job["inputs"]["aerosol"]["sha256"]
        files["initial.aerosol"] = _checked(root / "initial.aerosol", digest)
        source = _ordinary(_case_dir(root, name) / "files")
        files[f"cases/{name}/simulation.json"] = _checked(
            source / "simulation.json", job["recipe"]["sha256"]
        )
    return files


def submit_pair(plan: ExperimentPlan, review: dict) -> "PairedResults":
    """Claim once, then stop on the first uncertain or unverified outcome."""
    root = plan.directory
    marker = root / "submitted"
    if marker.exists():
        return inspect_pair(plan, review)
    cases = review["cases"]
    totals, allowed = _budget(cases)
    if not allowed or not review["runnable"] or totals != review["estimates"]:
        raise ExperimentError("limit", "Local experiment limit exceeded")
    _inputs(root, review)
    client = ComputeClient(_ordinary(root / "runs"))
    for name, case in cases.items():
        directory = _case_dir(root, name)
        job = _ordinary(directory / "job.json")
        if job.read_bytes() != _json_bytes(case["job"]):
            raise ExperimentError("stale_plan", "Job changed")
        proposed = _request(client, "plan", job=job)
        if (
            proposed["plan_sha256"] != case["compute_plan_sha256"]
            or proposed["estimates"] != case["estimates"]
            or proposed["scientific_sha256"] != case["scientific_sha256"]
            or case["aerosol_sha256"] != review["aerosol_sha256"]
        ):
            raise ExperimentError("stale_plan", "Compute plan changed")
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        return inspect_pair(plan, review)
    for name, case in cases.items():
        directory = _case_dir(root, name)
        (directory / "submitted").touch(exist_ok=False)
        ref = _request(
            client,
            "submit",
            job=directory / "job.json",
            plan_sha256=case["compute_plan_sha256"],
        )
        result = plan._read_result(client, ref, case)
        _metrics(result, case, name)
    return inspect_pair(plan, review)


def _metrics(result: ExperimentResults, case: dict, name: str) -> dict:
    """Check both bin sums and the signed residual at every saved time."""
    data = result.history.arrays
    number = data["number_density"][:, 0]
    mass = data["particle_mass_density"][:, 0, 0]
    volume = data["volume"][:, 0]
    counts = data["particle_population"][:, 0]
    masses = data["particle_masses"][:, 0, :, 0]
    ordered = case["simulation_version"] == "2"
    deposited = (
        data["deposited_mass_density"][:, 0, 0]
        if ordered
        else np.zeros_like(mass)
    )
    removed = (
        data["deposited_number_density"][:, 0]
        if ordered
        else np.zeros_like(number)
    )
    residual = mass + deposited - mass[0]
    if (
        not np.allclose(counts.sum(axis=1) / volume, number, rtol=1e-12, atol=0)
        or not np.allclose(
            (counts * masses).sum(axis=1) / volume, mass, rtol=1e-12, atol=0
        )
        or not np.all(masses == masses[0])
        or np.any(counts < 0)
        or number[0] <= 0
        or mass[0] <= 0
        or np.any(number + removed > number[0] * (1 + 1e-12))
        or not np.all(np.isfinite(residual))
    ):
        raise ExperimentError(
            "budget",
            f"{name} has inconsistent bin or population totals",
            state="failed",
            details={"case": name, "check": "bookkeeping"},
            **result.ids,
        )
    violations = np.flatnonzero(~(abs(residual) < _MASS_LIMIT * mass[0]))
    if violations.size:
        first = violations[0]
        peak = np.argmax(abs(residual))
        time = float(data["time"][first])
        relative = float(residual[first] / mass[0])
        raise ExperimentError(
            "budget",
            f"{name} has signed relative mass residual {relative:+.10g} "
            f"at {time:g} s. Its magnitude must be below {_MASS_LIMIT:g} "
            f"({_MASS_LIMIT:.3%}). Check grid and time-step refinement.",
            state="failed",
            details={
                "case": name,
                "check": "mass_residual",
                "relative_mass_residual": relative,
                "time_s": time,
                "max_relative_mass_residual_exclusive": _MASS_LIMIT,
                "peak_relative_mass_residual": float(residual[peak] / mass[0]),
                "peak_time_s": float(data["time"][peak]),
            },
            **result.ids,
        )
    return {
        **result.ids,
        "state": "succeeded",
        "records": len(mass),
        "time_s": data["time"][[0, -1]].tolist(),
        "number_density_m3": number[[0, -1]].tolist(),
        "particle_mass_density_kg_m3": mass[[0, -1]].tolist(),
        "number_loss_fraction": float(1 - number[-1] / number[0]),
        "deposited_number_density_m3": float(removed[-1]),
        "deposited_mass_density_kg_m3": float(deposited[-1]),
        "deposited_number_fraction": float(removed[-1] / number[0]),
        "deposited_mass_fraction": float(deposited[-1] / mass[0]),
        "mass_closure_residual_kg_m3": float(residual[-1]),
        "relative_mass_residual": float(residual[-1] / mass[0]),
        "max_relative_mass_residual": float(np.max(abs(residual)) / mass[0]),
    }


def inspect_pair(plan: ExperimentPlan, review: dict) -> "PairedResults":
    """Look up both IDs even if the first case failed or has no reservation."""
    root = plan.directory
    client = ComputeClient(_ordinary(root / "runs"))
    reports = {}
    verified = {}
    for name, case in review["cases"].items():
        reports[name] = {
            "scientific_sha256": case["scientific_sha256"],
            "compute_plan_sha256": case["compute_plan_sha256"],
            "warnings": case["warnings"],
        }
        try:
            ref = _request(
                client, "lookup", submission_id=case["job"]["submission_id"]
            )
            result = plan._read_result(client, ref, case)
            reports[name].update(_metrics(result, case, name))
            verified[name] = result
        except ExperimentError as error:
            state = error.state or "unknown"
            if (
                error.operation == "lookup"
                and error.code == "not_found"
                and not (_case_dir(root, name) / "submitted").exists()
            ):
                state = "unstarted"
            # A damaged reservation or status cannot prove terminal failure.
            elif (
                error.state is None
                and error.operation not in ("lookup", "status")
                and error.code in ("integrity", "budget")
            ):
                state = "failed"
            reports[name].update(state=state, code=error.code, **error.ids)
            if error.details is not None:
                reports[name].update(message=str(error), details=error.details)
    summary = {
        "handle": plan.handle,
        "aerosol_sha256": review["aerosol_sha256"],
        "scientific_sha256": review["scientific_sha256"],
        "warnings": review["warnings"],
        "cases": reports,
    }
    if len(verified) == 2:
        first, second = sorted(
            verified, key=lambda n: review["cases"][n]["simulation_version"]
        )
        a, b = (verified[name].history.arrays for name in (first, second))
        if not np.array_equal(a["time"], b["time"]) or any(
            not np.array_equal(a[key][0], b[key][0])
            for key in (
                "volume",
                "particle_population",
                "particle_masses",
                "number_density",
                "particle_mass_density",
            )
        ):
            raise ExperimentError(
                "integrity", "Cases differ in schedule or initial state"
            )
        summary["comparison"] = {
            "first": first,
            "second": second,
            "airborne_number_gap_fraction_of_initial": float(
                (a["number_density"][-1, 0] - b["number_density"][-1, 0])
                / a["number_density"][0, 0]
            ),
            "airborne_mass_gap_fraction_of_initial": float(
                (
                    a["particle_mass_density"][-1, 0, 0]
                    - b["particle_mass_density"][-1, 0, 0]
                )
                / a["particle_mass_density"][0, 0, 0]
            ),
        }
    return PairedResults(plan, verified, summary)


@dataclass(frozen=True)
class PairedResults:
    """Access verified histories by name, including after partial execution."""

    plan: ExperimentPlan
    _verified: dict[str, ExperimentResults]
    _summary: dict

    @property
    def histories(self) -> dict[str, AnalysisResult]:
        """Return the complete arrays and metadata for each verified case."""
        return {key: result.history for key, result in self._verified.items()}

    def summary(self) -> dict:
        """Report both outcomes and compare only complete verified histories."""
        return self._summary

    def save(self, directory: str | Path) -> Path:
        """Reverify both cases and publish the replay script last."""
        review = self.plan.summary
        current = inspect_pair(self.plan, review)
        if "comparison" not in current.summary():
            raise ExperimentError(
                "incomplete", "Both verified cases are required"
            )
        files = _inputs(self.plan.directory, review)
        for name, result in current._verified.items():
            prefix = f"cases/{name}/"
            receipt = current.summary()["cases"][name]
            files[prefix + "receipt.json"] = _json_bytes(receipt)
            files[prefix + "scientific_sha256.txt"] = (
                receipt["scientific_sha256"] + "\n"
            ).encode()
            files[prefix + "history.analysis"] = result._path.read_bytes()
        files[".replay.tmp"] = (
            Path(__file__).with_name("examples") / "replay.py"
        ).read_bytes()
        bundle = Path(directory)
        bundle.mkdir(mode=0o700)
        for key, data in files.items():
            path = bundle / key
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
        (bundle / ".replay.tmp").rename(bundle / "replay.py")
        return bundle
