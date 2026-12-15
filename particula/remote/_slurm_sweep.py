"""Map a reviewed pilot and the remaining uniform recipe cases to Slurm."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.remote import _ensemble, _local, _plan, _slurm
from particula.remote._colab import _exclusive
from particula.remote._records import (
    digest,
    directory,
    name,
    present,
    read,
    regular,
    require,
    write,
)


def _preview(root, profile, job, files, staging):
    matrix, aerosol = _ensemble._sources(job, files, root)
    require(
        profile["device"] == "CPU"
        and job["resources"]["backend"] in _plan.BACKENDS,
        "Expected CPU recipe cases",
        "unsupported",
    )
    retries = job["limits"]["max_retries"]
    require(type(retries) is int and retries >= 0, "Invalid retry budget")
    require(retries == 0, "Slurm does not retry tasks", "unsupported")
    sweep, totals = _ensemble._expand(job, matrix, aerosol, profile)
    require(
        len(sweep.cases) - 1 <= profile["max_tasks"],
        "Too many array tasks",
        "capacity",
    )
    code = _plan.environment()["code_sha256"]
    plans = []
    sources = []
    cases = []
    for i, case in enumerate(sweep.cases):
        source = staging / str(i)
        source.mkdir()
        sources.append(source)
        shutil.copyfile(regular(aerosol), source / aerosol.name)
        child, fields = _ensemble._case_job(job, case, source)
        plan = _slurm._plan_job(
            root,
            profile,
            child,
            source,
            code,
            matrix_sha256=job["matrix"]["sha256"],
            **fields,
        )
        require(
            plan["scientific_sha256"] == case.simulation_sha256,
            "Changed expansion",
            "integrity",
        )
        plans.append(plan)
        cases.append(
            {
                "case_id": case.case_id,
                "seed": case.seed,
                "submission_id": child["submission_id"],
                "plan_sha256": plan["plan_sha256"],
                "scientific_sha256": case.simulation_sha256,
                "task_id": i - 1 if i else None,
            }
        )
    # Include startup and finalization in every case, including the pilot.
    totals["allocation_minutes_per_case"] = plans[0]["allocation_minutes"]
    totals["startup_finalization_s_per_case"] = plans[0][
        "startup_finalization_s"
    ]
    seconds = plans[0]["allocation_minutes"] * 60 * job["resources"]["cpus"]
    totals["allocation_cpu_seconds"] = seconds * len(cases)
    require(
        totals["allocation_cpu_seconds"] <= job["limits"]["max_cpu_seconds"],
        "Rounded allocations exceed budget",
        "budget",
    )
    terms = {
        "schema_version": "1",
        "target": "slurm",
        "identity": _plan.identity(root),
        "job": job,
        "profile": profile,
        "code_sha256": code,
        "cases": cases,
        "totals": totals,
        "transfer_bytes": sum(p["staged_bytes"] for p in plans),
        "possible_charges": True,
        "cleanup": "operator",
        "retention": "external",
        "retry_supported": False,
    }
    return {**terms, "plan_sha256": digest(terms)}, plans, sources


def _saved(root, profile, key):
    folder = directory(root / "sweeps" / name(key))
    saved = read(folder / "cases.json")
    sha = saved.pop("plan_sha256")
    require(
        digest(saved) == sha
        and saved["profile"] == profile
        and saved["identity"] == _plan.identity(root)
        and saved["job"]["sweep_id"] == key,
        "Changed sweep",
        "identity",
    )
    return {**saved, "plan_sha256": sha}, folder / "files"


def _report(root, plan):
    cases = []
    for row in plan["cases"]:
        key = _local.run_id(row["submission_id"])
        case = {**row, "state": "outstanding"}
        if present(root / key):
            run, status, _ = _slurm._load(root, plan["profile"], key)
            require(
                run["plan_sha256"] == row["plan_sha256"]
                and status["task_id"] == row["task_id"],
                "Changed case binding",
                "identity",
            )
            case.update(status)
        cases.append(case)
    return {
        "sweep_id": plan["job"]["sweep_id"],
        "plan_sha256": plan["plan_sha256"],
        "cases": cases,
    }


def _save(root, profile, plan, files):
    sweeps = root / "sweeps"
    sweeps.mkdir(exist_ok=True)
    key = plan["job"]["sweep_id"]
    if present(sweeps / key):
        require(
            _saved(root, profile, key)[0] == plan, "Changed sweep", "conflict"
        )
        return
    with TemporaryDirectory(dir=sweeps) as temp:
        folder = Path(temp) / "pending"
        (folder / "files").mkdir(parents=True)
        for field in ("matrix", "aerosol"):
            filename = plan["job"][field]["file"]
            shutil.copyfile(
                regular(files / filename), folder / "files" / filename
            )
        _ensemble._sources(plan["job"], folder / "files", root)
        write(folder / "cases.json", plan)
        folder.rename(sweeps / key)


def dispatch(root: Path, profile: dict, op: str, args: dict) -> dict:
    """Review the full matrix and verify its pilot before extending."""
    saved = None
    if op in ("sweep", "extend"):
        saved, files = _saved(root, profile, args["sweep_id"])
        if op == "sweep":
            return _report(root, saved)
        job = saved["job"]
    else:
        path = Path(args["job"])
        job = read(path)
        files = path.parent / "files"
    with TemporaryDirectory() as temp:
        plan, plans, sources = _preview(root, profile, job, files, Path(temp))
        if op == "plan-sweep":
            return plan
        require(
            plan["plan_sha256"] == args["plan_sha256"]
            and saved in (None, plan),
            "Changed sweep approval",
            "stale_plan",
        )

        def recheck():
            require(
                read(Path(args["profile"])) == profile
                and _plan.environment()["code_sha256"] == plan["code_sha256"]
                and (op != "pilot" or read(Path(args["job"])) == job),
                "Changed sweep approval",
                "stale_plan",
            )
            _ensemble._sources(job, files, root)

        with _exclusive(root):
            if op == "pilot":
                if not present(root / "sweeps" / job["sweep_id"]):
                    recheck()
                _save(root, profile, plan, files)
                start, end, approval = 0, 1, None
            else:
                pilot = _report(root, plan)["cases"][0]
                require(
                    pilot["state"] == "succeeded"
                    and pilot["attempt"] == args["attempt"],
                    "Review the successful pilot first",
                    "unavailable",
                )
                start, end = 1, len(plans)
                approval = {
                    "plan_sha256": plan["plan_sha256"],
                    "pilot": pilot["attempt"],
                }
            return _submit_cases(
                root, plan, plans, sources, recheck, start, end, approval
            )


def _submit_cases(root, plan, plans, sources, recheck, start, end, approval):
    """Report every admitted attempt even if later publication failed."""
    if start == end:
        return _report(root, plan)
    try:
        submitted = _slurm._submit(
            root,
            plans[start:end],
            sources[start:end],
            recheck,
            approval=approval,
        )
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        RecursionError,
    ) as error:
        report = _report(root, plan)
        if not any("attempt" in c for c in report["cases"][start:end]):
            raise
        return {
            **report,
            "submission_error": _slurm._submission_code(error),
        }
    report = _report(root, plan)
    for case, status in zip(report["cases"][start:end], submitted, strict=True):
        if "status_error" in status:
            # Disk may only have the reservation. Preserve the in-memory
            # acknowledgement for this exact task in the failed reply.
            require(
                case["attempt"] == status["attempt"]
                and case["run_id"] == status["run_id"],
                "Changed case reservation",
                "identity",
            )
            case.update(status)
            report["submission_error"] = status["status_error"]
    return report
