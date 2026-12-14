"""Private child process for one explicitly authorized local attempt."""

import runpy
import sys
from pathlib import Path

from particula.recipes import run_simulation
from particula.remote._evidence import manifest, receipt, summary
from particula.remote._plan import plan
from particula.remote._records import digest, read, require, write


def main(approved: str, trusted: bool) -> None:
    """Recompute from staged bytes before invoking any workload."""
    work = Path.cwd()
    attempt = work.parent
    path = attempt.parents[1]
    run = read(path / "compute-run.json")
    staged = plan(run["job"], work, path.parent)
    require(
        staged["plan_sha256"] == approved == run["plan_sha256"]
        and attempt.name == run["attempt"]
        and path.name == run["run_id"],
        "Stale local plan",
    )
    job = run["job"]
    if job["kind"] == "script":
        require(trusted, "Script execution requires explicit trust")
        sys.argv = [str(work / job["entry_point"]["file"]), *job["arguments"]]
        # Let Python handle SystemExit, non-daemon threads and exit handlers.
        # The supervisor starts the finalizer only after a zero process exit.
        runpy.run_path(sys.argv[0], run_name="__main__")
        return

    run_simulation(
        (work / job["recipe"]["file"]).read_bytes(),
        aerosol=work / job["inputs"]["aerosol"]["file"],
        output=work / "history.analysis",
    )
    result = summary(run, work)
    if "summary.json" in job["outputs"]:
        write(work / "summary.json", result)
    _publish(run, work)


def finalize_script(reservation_sha256: str) -> None:
    """Publish final script outputs without importing or running it again."""
    work = Path.cwd()
    run = read(work.parents[2] / "compute-run.json")
    require(
        digest(run) == reservation_sha256
        and run["job"]["kind"] == "script"
        and work.parent.name == run["attempt"]
        and work.parents[2].name == run["run_id"],
        "Unexpected script reservation",
    )
    _publish(run, work)


def _publish(run: dict, work: Path) -> None:
    job = run["job"]
    primary = job["recipe" if job["kind"] == "recipe" else "entry_point"]
    names = {spec["file"] for spec in (primary, *job["inputs"].values())}
    require(
        {p.name for p in work.iterdir()} == names.union(job["outputs"]),
        "Unexpected workspace files",
    )
    attempt = work.parent
    write(attempt / "outputs.json", manifest(run, work))
    write(attempt / "receipt.json", receipt(run, attempt))
