"""Private child process for one explicitly authorized local attempt."""

import runpy
import sys
from pathlib import Path

from particula.recipes import run_simulation
from particula.remote._evidence import manifest, receipt, summary
from particula.remote._plan import plan
from particula.remote._records import read, require, write


def _execute(run: dict, work: Path, trusted: bool) -> None:
    job = run["job"]
    if job["kind"] == "recipe":
        run_simulation(
            (work / job["recipe"]["file"]).read_bytes(),
            aerosol=work / job["inputs"]["aerosol"]["file"],
            output=work / "history.analysis",
        )
        result = summary(run, work)
        if "summary.json" in job["outputs"]:
            write(work / "summary.json", result)
    else:
        require(trusted, "Script execution requires explicit trust")
        sys.argv = [str(work / job["entry_point"]["file"]), *job["arguments"]]
        try:
            runpy.run_path(sys.argv[0], run_name="__main__")
        except SystemExit as error:
            # CPython treats non-integers (even 0.0) as error messages.
            code = error.code
            if code is not None and not (
                isinstance(code, int) and int.__eq__(code, 0)
            ):
                raise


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
    names = {item.name for item in work.iterdir()}
    _execute(run, work, trusted)
    require(
        {p.name for p in work.iterdir()} == names.union(run["job"]["outputs"]),
        "Unexpected workspace files",
    )
    write(attempt / "outputs.json", manifest(run, work))
    write(attempt / "receipt.json", receipt(run, attempt))
