"""Private Colab lifecycle with workstation-owned reservations and cleanup."""

import os
import re
import shlex
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from particula.remote import _colab_transfer, _evidence, _local, _plan
from particula.remote._colab_cli import Colab
from particula.remote._colab_plan import CLI_VERSION, plan, profile_terms
from particula.remote._records import (
    ComputeError,
    digest,
    directory,
    name,
    present,
    read,
    require,
    run_entries,
    write,
)

ATTEMPT = ("run_id", "attempt")
SUPPORTED = {
    "capabilities": (),
    "operations": (),
    "sessions": ("profile",),
    "plan": ("job", "profile"),
    "estimate": ("job", "profile"),
    "validate": ("job", "profile"),
    "submit": ("job", "profile", "plan_sha256"),
    "lookup": ("submission_id",),
    "runs": (),
    "status": ATTEMPT,
    "outputs": ATTEMPT,
    "reconcile": ATTEMPT,
    "release": ATTEMPT,
}


@contextmanager
def _exclusive(root: Path) -> Iterator[None]:
    """Serialize mutations, releasing the lock automatically on client death."""
    require(os.name == "posix", "Use a POSIX workstation", "unsupported")
    import fcntl

    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    _plan.check_store(root)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ComputeError(
                "busy", "Another Colab action is active"
            ) from error
        yield


def _remote(run: dict) -> str:
    return f"/content/particula/{run['run_id']}/attempts/{run['attempt']}"


def _load(root: Path, key: str) -> tuple[dict, dict, Path]:
    require(
        bool(re.fullmatch("[a-f0-9]{64}", key)) and present(root / key),
        "Unknown Colab run",
        "not_found",
    )
    path = directory(root / key)
    run = read(path / "compute-run.json")
    terms = {
        k: v
        for k, v in run.items()
        if k not in ("run_id", "attempt", "plan_sha256")
    }
    require(
        digest(terms) == run["plan_sha256"]
        and run["identity"] == _plan.identity(root)
        and run["run_id"] == key == _local.run_id(run["job"]["submission_id"])
        and bool(re.fullmatch("[0-9a-f]{32}", run["attempt"])),
        "Changed Colab reservation",
        "identity",
    )
    attempt = directory(directory(path / "attempts") / run["attempt"])
    status = read(attempt / "status.json")
    require(
        _evidence.identifiers(status) == _evidence.identifiers(run)
        and status["remote"] == _remote(run)
        and status["name"]
        == (
            run["profile"]["attach"] or {"name": "particula-" + run["attempt"]}
        )["name"],
        "Changed Colab attempt",
        "identity",
    )
    require(
        status["owned"] is (run["profile"]["attach"] is None)
        and status["owner_sha256"] == run["profile"]["owner_sha256"]
        and status["submission_id"] == run["job"]["submission_id"]
        and status["deadline"] <= run["profile"]["deadline_unix"],
        "Changed runtime terms",
        "identity",
    )
    if status["endpoint"] is not None:
        name(status["endpoint"])
        require(
            read(attempt / "binding.json")
            == {
                "schema_version": "1",
                **_evidence.identifiers(run),
                "name": status["name"],
                "endpoint": status["endpoint"],
            },
            "Provider binding changed",
            "identity",
        )
    return run, status, attempt


def _report(root: Path, status: dict) -> dict:
    args = shlex.join(
        [
            "--target",
            "colab",
            "--root",
            str(root.parent),
            "--run-id",
            status["run_id"],
            "--attempt",
            status["attempt"],
        ]
    )
    return {
        **status,
        "possible_charges": status["cleanup"] != "released",
        "expired": time.time() >= status["deadline"],
        "recovery": f"particula-compute reconcile {args}",
        "release": f"particula-compute release {args}"
        if status["owned"]
        else None,
    }


def _bind(attempt: Path, status: dict, endpoint: str) -> None:
    write(
        attempt / "binding.json",
        {
            **_evidence.identifiers(status),
            "name": status["name"],
            "endpoint": name(endpoint),
        },
    )
    status["endpoint"] = endpoint
    write(attempt / "status.json", status)


def _reserve(
    root: Path, proposal: dict, usage: dict
) -> tuple[dict, dict, Path]:
    profile = proposal["profile"]
    key = _local.run_id(proposal["job"]["submission_id"])
    run = {**proposal, "run_id": key, "attempt": uuid4().hex}
    path = root / key
    attached = profile["attach"]
    status = {
        **_evidence.identifiers(run),
        "submission_id": run["job"]["submission_id"],
        "owner_sha256": profile["owner_sha256"],
        "state": "unknown",
        "phase": "reserved",
        "retention": "unverified",
        "cleanup": "external" if attached else "pending",
        "error": "unknown",
        "owned": attached is None,
        "remote": _remote(run),
        "name": attached["name"] if attached else "particula-" + run["attempt"],
        "endpoint": None,
        "before": usage,
        "deadline": min(
            profile["deadline_unix"], time.time() + profile["duration_s"]
        ),
    }
    attempt = path / "attempts" / run["attempt"]
    path.mkdir(mode=0o700)
    (attempt / "work").mkdir(parents=True)
    write(path / "compute-run.json", run)
    write(attempt / "status.json", status)
    if attached:
        _bind(attempt, status, attached["endpoint"])
    return run, status, attempt


def _allocate(cli: Colab, status: dict, attempt: Path) -> None:
    opts = ["--gpu", "L4"] if cli.profile["device"] == "L4" else []
    status["phase"] = "allocating"
    write(attempt / "status.json", status)
    cli.inspect(None)
    reply = cli.checked("new", "-s", status["name"], *opts, timeout=120)
    require(
        reply.endswith("[colab] Session READY."),
        "Allocation uncertain",
        "unknown",
    )
    rows = cli.assignments()
    require(
        len(rows) == 1 and rows[0]["name"] == status["name"],
        "Cannot identify new assignment",
        "identity",
    )
    _bind(attempt, status, rows[0]["endpoint"])


def _gone(status: dict, usage: dict) -> None:
    status.update(
        cleanup="released",
        after=usage,
        account_usage_delta=status["before"]["balance"] - usage["balance"],
    )
    if status.get("error") == "cleanup":
        status["error"] = None if status["state"] == "succeeded" else "unknown"


def _release(cli: Colab, status: dict) -> None:
    """Never use a friendly name as the stop selector."""
    if status["cleanup"] == "released":
        return
    require(
        status["owned"] and cli.profile["attach"] is None,
        "Attached sessions belong to their operator",
        "external",
    )
    cli.until = None
    rows = cli.assignments()
    endpoint = status["endpoint"]
    require(
        endpoint is not None,
        "Inspect assignments manually. No bound endpoint.",
        "identity",
    )
    if any(row["endpoint"] == endpoint for row in rows):
        require(
            any(
                row["name"] == status["name"] and row["endpoint"] == endpoint
                for row in rows
            )
            and not any(row["name"] == endpoint for row in rows),
            "Original runtime cannot be selected safely",
            "identity",
        )
        cli.stop(endpoint)
    rows, usage = cli.discover()
    require(
        all(row["endpoint"] != endpoint for row in rows),
        "Original endpoint still active",
        "cleanup",
    )
    _gone(status, usage)


def _recover(
    cli: Colab, run: dict, status: dict, attempt: Path, confirm_gone: bool
) -> None:
    if status["cleanup"] == "released":
        return
    rows, usage = cli.discover()
    if not status["endpoint"]:
        require(
            not rows and confirm_gone is True,
            "Inspect Colab assignments manually. Never adopt by name.",
            "identity",
        )
        _gone(status, usage)
        return
    if all(row["endpoint"] != status["endpoint"] for row in rows):
        _gone(status, usage)
        return
    if (
        status["owned"]
        and time.time() >= status["deadline"] - cli.profile["cleanup_s"]
    ):
        _release(cli, status)
        return
    if status["phase"] == "running":
        cli.until = status["deadline"] - cli.profile["cleanup_s"]
        _colab_transfer.export(cli, run, status, attempt)
        _finish(cli, run, status, attempt)


def _finish(cli: Colab, run: dict, status: dict, attempt: Path) -> None:
    """A failed export never cancels the obligation to release compute."""
    if status["owned"]:
        if (
            run["keep_session"]
            and status["state"] == "succeeded"
            and time.time() < status["deadline"] - cli.profile["cleanup_s"]
        ):
            status["cleanup"] = "kept"
        elif status["endpoint"]:
            try:
                _release(cli, status)
            except (OSError, ValueError):
                status["error"] = status["error"] or "cleanup"
    write(attempt / "status.json", status)


def _operate(
    cli: Colab, run: dict, status: dict, attempt: Path, paths: tuple[Path, Path]
) -> None:
    profile = cli.profile
    job_path, profile_path = paths
    cli.until = status["deadline"] - profile["cleanup_s"] - profile["export_s"]
    try:
        if status["owned"]:
            _allocate(cli, status, attempt)
        status["phase"] = "staging"
        status["active_usage"] = cli.inspect(status)
        write(attempt / "status.json", status)

        def check() -> None:
            current = plan(
                attempt.parents[2], job_path, profile_path, run["keep_session"]
            )
            require(
                current["plan_sha256"] == run["plan_sha256"],
                "Changed plan",
                "stale_plan",
            )

        check()
        expected = _colab_transfer.stage(
            cli,
            run,
            status,
            attempt,
            job_path.parent / "files",
            profile_path.parent / "wheels",
        )
        check()
        try:
            _colab_transfer.launch(cli, run, status, attempt, expected)
        except ComputeError:
            if status["phase"] != "running":
                raise
        cli.until = status["deadline"] - profile["cleanup_s"]
        _colab_transfer.export(cli, run, status, attempt)
    except (ValueError, OSError, KeyError, TypeError, RecursionError) as error:
        status["error"] = (
            error.code if isinstance(error, ComputeError) else "integrity"
        )
        if status["phase"] == "staging":
            status["state"] = "failed"
    finally:
        _finish(cli, run, status, attempt)


def _admit(root: Path, operation: str, args: dict) -> dict:
    paths = Path(args["job"]), Path(args["profile"])
    proposal = plan(root, *paths, args.get("keep_session", False))
    if operation in ("plan", "estimate"):
        return proposal
    profile = proposal["profile"]
    cli = Colab(profile)
    if operation == "validate":
        require(
            time.time() + profile["duration_s"] <= profile["deadline_unix"],
            "Approval window too short",
            "deadline",
        )
        return {
            "usage": cli.inspect(profile["attach"]),
            "plan_sha256": proposal["plan_sha256"],
        }
    require(
        proposal["plan_sha256"] == args["plan_sha256"],
        "Plan changed",
        "stale_plan",
    )
    job = proposal["job"]
    require(
        job["kind"] == "recipe" or args.get("trust_script") is True,
        "Review and explicitly trust the private script",
        "trust_required",
    )
    with _exclusive(root):
        key = _local.run_id(job["submission_id"])
        if present(root / key):
            run, status, _ = _load(root, key)
            require(
                run["plan_sha256"] == proposal["plan_sha256"],
                "Submission ID already reserved",
                "conflict",
            )
            return _report(root, status)
        for path in run_entries(root):
            _, prior, _ = _load(root, path.name)
            require(
                prior["cleanup"] in ("released", "external"),
                "Reconcile pending cleanup with runs and release",
                "cleanup",
            )
        usage = cli.inspect(profile["attach"])
        require(
            time.time() + profile["duration_s"] <= profile["deadline_unix"],
            "Approval window too short",
            "deadline",
        )
        run, status, attempt = _reserve(root, proposal, usage)
        _operate(cli, run, status, attempt, paths)
        return _report(root, status)


def dispatch(
    root: Path, operation: str, args: dict, operations: list[str]
) -> dict:
    """Serve offline operations and explicit provider actions separately."""
    require(operation in SUPPORTED, "Unavailable on Colab", "unsupported")
    required = set(SUPPORTED[operation])
    optional = {"keep_session"} if "job" in required else set()
    if operation == "submit":
        optional.add("trust_script")
    if operation == "reconcile":
        optional.add("confirm_gone")
    require(
        required <= args.keys() <= required | optional,
        "Invalid Colab arguments",
    )
    if operation == "capabilities":
        return {
            "target": "colab",
            "cli_version": CLI_VERSION,
            "qualified": False,
            "supported": list(SUPPORTED),
            "unsupported": [op for op in operations if op not in SUPPORTED],
            "recipe_backends": _plan.BACKENDS.copy(),
            "script_backend": "python",
            "devices": ["CPU", "L4"],
            "explicit_trust_required": True,
            "storage": "immediate_local",
            "detached": False,
            "isolation": False,
            "network_transfer": True,
            "enforced_limits": ["foreground_walltime_s"],
            "advisory": ["cpus", "memory_mib", "budget_units", "deadline_unix"],
        }
    if operation == "sessions":
        rows, usage = Colab(profile_terms(Path(args["profile"]))).discover()
        return {"sessions": rows, "usage": usage}
    root = root / "colab"
    _plan.check_store(root)
    if "job" in required:
        return _admit(root, operation, args)
    if operation == "runs":
        return {
            "runs": [
                _report(root, _load(root, p.name)[1])
                for p in sorted(run_entries(root))
            ]
            if present(root)
            else []
        }
    key = (
        _local.run_id(args["submission_id"])
        if operation == "lookup"
        else args["run_id"]
    )
    run, status, attempt = _load(root, key)
    require(
        operation == "lookup" or args["attempt"] == run["attempt"],
        "Unknown attempt",
        "not_found",
    )
    if operation == "outputs":
        require(
            status["retention"] == "verified_local",
            "No verified export",
            "integrity",
        )
        return _evidence.verify(run, attempt)
    if operation in ("reconcile", "release"):
        with _exclusive(root):
            run, status, attempt = _load(root, key)
            cli = Colab(run["profile"])
            if operation == "release":
                require(
                    status["phase"] != "running"
                    or status["state"] != "unknown"
                    or status["cleanup"] == "released"
                    or time.time()
                    >= status["deadline"] - cli.profile["cleanup_s"],
                    "Reconcile uncertain work before release",
                    "busy",
                )
                _release(cli, status)
            else:
                _recover(
                    cli, run, status, attempt, args.get("confirm_gone", False)
                )
            write(attempt / "status.json", status)
    return _report(root, status)
