"""Bound a scientific matrix before submitting any of its stable case IDs."""

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.recipes import expand_sweep
from particula.remote import _plan, _queue
from particula.remote import _worker_plan as plans
from particula.remote._records import (
    digest,
    directory,
    exact,
    fingerprint,
    name,
    read,
    regular,
    require,
)


def _sources(job, files, root):
    exact(
        job,
        "schema_version",
        "sweep_id",
        "matrix",
        "aerosol",
        "resources",
        "limits",
    )
    _plan._public(name(job["sweep_id"]))
    _plan.check_store(root, files)
    directory(files)
    matrix = _plan._file(files, job["matrix"], "simulation")
    aerosol = _plan._file(files, job["aerosol"], "aerosol")
    require(set(files.iterdir()) == {matrix, aerosol}, "Unlisted sweep inputs")
    return matrix, aerosol


def _expand(job, matrix, aerosol, profile):
    limits = job["limits"]
    exact(
        limits,
        "max_cases",
        "max_output_bytes",
        "max_cpu_seconds",
        "max_retries",
    )
    resources = job["resources"]
    plans.capacity(resources, profile)
    require(
        all(type(v) is int and 0 <= v < 2**63 for v in limits.values())
        and limits["max_retries"] <= limits["max_cases"],
        "Invalid sweep budget",
    )
    data = regular(matrix).read_bytes()
    require(
        hashlib.sha256(data).hexdigest() == job["matrix"]["sha256"]
        and fingerprint(aerosol)["sha256"] == job["aerosol"]["sha256"],
        "Sweep sources changed",
        "input_changed",
    )
    sweep = expand_sweep(
        data,
        aerosol=aerosol,
        max_cases=limits["max_cases"],
        max_output_bytes=limits["max_output_bytes"],
    )
    retries = limits["max_retries"]
    seconds = (len(sweep.cases) + retries) * resources["walltime_s"]
    output = sweep.output_bytes + retries * max(
        c.output_bytes for c in sweep.cases
    )
    cpu = resources["cpus"] * seconds
    require(
        cpu <= limits["max_cpu_seconds"]
        and output <= limits["max_output_bytes"],
        "Sweep including retries exceeds budget",
        "budget",
    )
    return sweep, {
        "cpu_seconds": cpu,
        "walltime_s": seconds,
        "output_bytes": output,
    }


def _case_job(job, case, files):
    source = files / "simulation.json"
    source.write_bytes(case.recipe_json.encode())
    child = {
        "schema_version": "1",
        "kind": "recipe",
        "submission_id": "case-" + digest([job["sweep_id"], case.case_id]),
        "recipe": {
            "file": source.name,
            "type": "simulation",
            **fingerprint(source),
        },
        "inputs": {"aerosol": job["aerosol"]},
        "resources": job["resources"],
        "outputs": ["history.analysis", "summary.json"],
    }
    fields = {
        "case_id": case.case_id,
        "seed": case.seed,
        "sweep_id": job["sweep_id"],
        "retry_limit": job["limits"]["max_retries"],
    }
    return child, fields


def _child(job, case, root, profile, env, files):
    child, fields = _case_job(job, case, files)
    plan = plans.resolve(
        child, files, root, profile, case=fields, environment=env
    )
    require(
        plan["scientific_sha256"] == case.simulation_sha256,
        "Expansion changed",
        "integrity",
    )
    return plan


def _preview(job, root, profile, env, sweep, totals, files):
    cases = []
    staged = job["aerosol"]["bytes"] + job["matrix"]["bytes"]
    for case in sweep.cases:
        plan = _child(job, case, root, profile, env, files)
        staged += plan["job"]["recipe"]["bytes"]
        cases.append(
            {
                **{
                    key: plan[key]
                    for key in (
                        "case_id",
                        "seed",
                        "plan_sha256",
                        "scientific_sha256",
                        "request_sha256",
                    )
                },
                "submission_id": plan["job"]["submission_id"],
            }
        )
    terms = {
        "schema_version": "1",
        "job": job,
        "profile": profile,
        "environment": env,
        "cases": cases,
        "totals": totals,
        "staged_bytes": staged,
        "transfer_bytes": 0,
        "cleanup": "manual",
        "retention": "until removed",
        "rate_per_hour": None,
        "export": "<run_id>/copies/<attempt>",
    }
    return {**terms, "plan_sha256": digest(terms)}


def _mapping(root, sweep_id):
    return root / "sweeps" / name(sweep_id) / "cases.json"


def _load(root, profile, sweep_id):
    plan = read(_mapping(root, sweep_id))
    sha = plan.pop("plan_sha256")
    require(
        sha == digest(plan)
        and plan["profile"] == profile
        and plan["job"]["sweep_id"] == sweep_id,
        "Changed sweep",
        "integrity",
    )
    return {**plan, "plan_sha256": sha}


def _resolved(db, plan):
    # Keep the immutable assignment independent of recoverable ledger IDs.
    rows = db.execute(
        "SELECT * FROM jobs WHERE sweep_id=? ORDER BY seq",
        (plan["job"]["sweep_id"],),
    ).fetchall()
    results = {
        item["case_id"]: {**item, "state": "outstanding", "attempts": []}
        for item in plan["cases"]
    }
    for row in rows:
        current = results[row["case_id"]]
        require(
            row["plan_sha256"] == current["plan_sha256"],
            "Wrong sweep reservation",
            "integrity",
        )
        current.update(
            state=row["state"], run_id=row["run_id"], attempt=row["attempt"]
        )
        current["attempts"].append(
            {
                "attempt": row["attempt"],
                "state": row["state"],
                "supervisor": row["supervisor"],
                "submission_id": row["submission_id"],
            }
        )
    return {
        "sweep_id": plan["job"]["sweep_id"],
        "plan_sha256": plan["plan_sha256"],
        "cases": list(results.values()),
    }


def _submit(db, root, profile, plan, sweep, files, op, args, reserve):
    job = plan["job"]
    current = _resolved(db, plan)["cases"]
    if op == "extend":
        pilot = current[0]
        require(
            pilot["state"] == "succeeded"
            and pilot["attempt"] == args["attempt"],
            "Review a successful pilot first",
            "unavailable",
        )
        plans.verify(root, _queue.get(db, pilot["run_id"], pilot["attempt"]))
    for i, case in enumerate(sweep.cases):
        if i and op == "pilot":
            break
        if current[i]["state"] != "outstanding":
            continue
        child = _child(job, case, root, profile, plan["environment"], files)
        require(
            child["plan_sha256"] == current[i]["plan_sha256"],
            "Case changed",
            "integrity",
        )
        plans.stage(root, files, child)
        row = reserve(db, child)
        plans.publish_run(root, child, row)
    return _resolved(db, plan)


def dispatch(root: Path, profile: dict, op: str, args: dict) -> dict:
    """Preview offline, submit the pilot or admit only outstanding cases."""
    if op in ("sweep", "extend"):
        saved = _load(root, profile, args["sweep_id"])
        if op == "sweep":
            with _queue.connect(root, profile) as db:
                return _resolved(db, saved)
        job = saved["job"]
        matrix = root / "inputs" / name(job["matrix"]["sha256"])
        aerosol = root / "inputs" / name(job["aerosol"]["sha256"])
    else:
        path = Path(args["job"])
        job = read(path)
        matrix, aerosol = _sources(job, path.parent / "files", root)
    sweep, totals = _expand(job, matrix, aerosol, profile)
    with _queue.admissions() as reserve, TemporaryDirectory() as temp:
        files = Path(temp)
        shutil.copyfile(aerosol, files / name(job["aerosol"]["file"]))
        plan = _preview(
            job, root, profile, _plan.environment(), sweep, totals, files
        )
        if op == "plan-sweep":
            return plan
        require(
            plan["plan_sha256"] == args["plan_sha256"],
            "Stale sweep approval",
            "stale_plan",
        )
        with _queue.connect(root, profile, create=op == "pilot") as db:
            if op == "pilot":
                plans.stage_file(root, matrix, job["matrix"])
                plans.stage_file(root, aerosol, job["aerosol"])
            plans.immutable(_mapping(root, job["sweep_id"]), plan)
            return _submit(
                db, root, profile, plan, sweep, files, op, args, reserve
            )
