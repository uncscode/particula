"""Private child process for one explicitly authorized local attempt."""

import builtins
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType

from particula.recipes import run_simulation
from particula.remote import _analysis
from particula.remote._evidence import manifest, receipt, summary
from particula.remote._plan import check_workspace, local_plan
from particula.remote._records import (
    FINALIZER_IO_EXIT,
    digest,
    read,
    require,
    write,
)


def _run_script(entry: Path, arguments: list[str]) -> None:
    """Keep the script's main module installed through interpreter shutdown."""
    filename = str(entry)
    module = ModuleType("__main__")
    module.__dict__.update(
        __file__=filename,
        __cached__=None,
        __loader__=SourceFileLoader("__main__", filename),
        __builtins__=builtins,
    )
    # Late writers can import __main__ or look up classes by module name.
    # This process owns one script, so never restore the bootstrap module.
    sys.modules["__main__"] = module
    sys.argv = [filename, *arguments]
    code = compile(entry.read_bytes(), filename, "exec", dont_inherit=True)
    exec(code, module.__dict__)  # noqa: S102 - explicitly trusted script


def main(approved: str, trusted: bool) -> None:
    """Recompute from staged bytes before invoking any workload."""
    work = Path.cwd()
    attempt = work.parent
    path = attempt.parents[1]
    run = read(path / "compute-run.json")
    check_workspace(run, work)
    staged = _analysis.bind(
        local_plan(run["job"], work, path.parent),
        run.get("parent"),
    )
    _analysis.check_parent(run, attempt)
    require(
        staged["plan_sha256"] == approved == run["plan_sha256"],
        "Stale local plan",
    )
    execute(run, work, trusted)


def execute(run: dict, work: Path, trusted: bool) -> None:
    """Execute a verified reservation in the fresh child process."""
    job = run["job"]
    if job["kind"] == "script":
        require(trusted, "Script execution requires explicit trust")
        _run_script(work / job["entry_point"]["file"], job["arguments"])
        return

    run_simulation(
        (work / job["recipe"]["file"]).read_bytes(),
        aerosol=work / job["inputs"]["aerosol"]["file"],
        output=work / "history.analysis",
    )
    result = summary(run, work)
    if "summary.json" in job["outputs"]:
        check_workspace(run, work)
        write(work / "summary.json", result)
    _publish(run, work)


def finalize_script(reservation_sha256: str) -> None:
    """Publish final script outputs without importing or running it again."""
    try:
        work = Path.cwd()
        run = read(work.parents[2] / "compute-run.json")
        require(
            digest(run) == reservation_sha256
            and run["job"]["kind"] == "script",
            "Unexpected script reservation",
        )
        check_workspace(run, work)
        _publish(run, work)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        raise
    except OSError as error:
        print("Cannot read or publish script evidence.", file=sys.stderr)
        raise SystemExit(FINALIZER_IO_EXIT) from error


def _publish(run: dict, work: Path) -> None:
    job = run["job"]
    primary = job["recipe" if job["kind"] == "recipe" else "entry_point"]
    names = {spec["file"] for spec in (primary, *job["inputs"].values())}
    require(
        {p.name for p in work.iterdir()} == names.union(job["outputs"]),
        "Unexpected workspace files",
    )
    attempt = work.parent
    outputs = manifest(run, work)
    check_workspace(run, work)
    write(attempt / "outputs.json", outputs)
    evidence = receipt(run, attempt)
    check_workspace(run, work)
    write(attempt / "receipt.json", evidence)
