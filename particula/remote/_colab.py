"""Private Colab lifecycle with workstation-owned reservations and cleanup."""

import os
import re
import shlex
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from particula.remote import (
    _analysis,
    _colab_transfer,
    _evidence,
    _local,
    _plan,
    _results,
)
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
    "analyze": ("job", "profile", "plan_sha256", *ATTEMPT),
    "fetch": ATTEMPT,
    "persist": (*ATTEMPT, "to"),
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
                "busy", "Another action is active in this store"
            ) from error
        yield


def _remote(run: dict) -> str:
    return f"/content/particula/{run['run_id']}/attempts/{run['attempt']}"


def _read_release_marker(path: Path, binding: dict, status: dict) -> None:
    """Keep marker faults separate from the validated runtime binding."""
    try:
        if not present(path):
            return
        require(read(path) == binding, "Changed release binding", "identity")
    except OSError:
        status["release_marker_error"] = "local_io"
    except (ValueError, TypeError, ArithmeticError, RecursionError):
        status["release_marker_error"] = "identity"
    else:
        status["release_requested"] = True
    status["cleanup"] = "pending"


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
    binding_path = attempt / "binding.json"
    if present(binding_path):
        binding = read(binding_path)
        endpoint = name(binding["endpoint"])
        attached = run["profile"]["attach"]
        require(
            binding == {"schema_version": "1", **_binding(status, endpoint)}
            and status["endpoint"] in (None, endpoint)
            and (not attached or attached["endpoint"] == endpoint),
            "Provider binding changed",
            "identity",
        )
        # The immutable binding precedes the mutable status update. Recover
        # in memory even when the workstation died between those writes.
        status["endpoint"] = endpoint
        if status["owned"] and status["cleanup"] != "released":
            _read_release_marker(attempt / "release.json", binding, status)
    else:
        require(
            status["endpoint"] is None, "Missing runtime binding", "identity"
        )
    if run.get("selective"):
        _colab_transfer.resume_selective(run, status, attempt)
    else:
        _colab_transfer.resume_journal(run, status, attempt)
    return run, status, attempt


def _report(
    root: Path,
    run: dict,
    status: dict,
    attempt: Path,
    *,
    outputs: bool = False,
    persist_recovery: bool = False,
    cli: Colab | None = None,
) -> dict:
    if status.get("release_marker_error"):
        return _status_failure(root, status)
    publishing = status["phase"] == "publishing"
    evidence_error = status.get("evidence_error")
    if publishing or status["retention"] in ("verified_local", "remote"):
        try:
            manifest = _colab_transfer.verify_local(
                run, status, attempt, recover=persist_recovery
            )
        except ComputeError as error:
            evidence_error = error.code
        else:
            if outputs:
                source = _source(root, run, status)
                return {
                    **manifest,
                    "locations": _results.locations(attempt, manifest, source),
                }
            if publishing:
                status = {
                    **status,
                    "phase": "complete",
                    "state": "succeeded",
                    "retention": "verified_local",
                    "error": None,
                }
                if persist_recovery:
                    write(attempt / "status.json", status)
    elif outputs:
        evidence_error = evidence_error or "integrity"

    _check_keep(cli, status, attempt, evidence_error)
    if evidence_error:
        status = {
            **status,
            "retention": "unverified",
            "evidence_error": evidence_error,
        }

    return _reference(root, _retention(root, run, status))


def _retention(root: Path, run: dict, status: dict) -> dict:
    if run.get("selective") and status["retention"] == "remote":
        if _source(root, run, status) == "released":
            status = {**status, "retention": "released", "cleanup": "released"}
    return status


def _check_keep(
    cli: Colab | None, status: dict, attempt: Path, evidence_error: str | None
) -> None:
    # The last local readback may itself consume the remaining keep window.
    # Only a mutating action may act on that observation.
    if (
        cli is not None
        and status["owned"]
        and status["cleanup"] == "kept"
        and (
            evidence_error
            or time.time() >= status["deadline"] - cli.profile["cleanup_s"]
        )
    ):
        _attempt_release(cli, status)
        write(attempt / "status.json", status)


def _status_failure(root: Path, status: dict) -> dict:
    """Keep recovery instructions for an unconfirmed local update."""
    code = status.get("release_marker_error", "local_io")
    return _reference(
        root,
        {
            **_evidence.identifiers(status),
            "submission_id": status["submission_id"],
            "owned": status["owned"],
            "deadline": status["deadline"],
            "cleanup": status["cleanup"],
            "cleanup_error": status.get("cleanup_error"),
            "state": "unknown",
            "retention": "unverified",
            "status_error": code,
            "release_intent_unconfirmed": bool(
                status.get("release_marker_error")
                or status.get("release_intent_unconfirmed")
            ),
            "error": code,
        },
    )


def _reference(root: Path, status: dict) -> dict:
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
        **(
            {"usage_window": _usage_window(status["before"], status["after"])}
            if "after" in status
            else {}
        ),
        "expired": time.time() >= status["deadline"],
        "recovery": f"particula-compute reconcile {args}",
        "release": f"particula-compute release {args}"
        if status["owned"]
        else None,
    }


def _binding(status: dict, endpoint: str) -> dict:
    return {
        **_evidence.identifiers(status),
        "name": status["name"],
        "endpoint": name(endpoint),
    }


def _bind(attempt: Path, status: dict, endpoint: str) -> None:
    write(attempt / "binding.json", _binding(status, endpoint))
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
        "diagnostics": "unavailable",
        "cleanup": "external" if attached else "pending",
        "error": "unknown",
        "owned": attached is None,
        "remote": _remote(run),
        "name": attached["name"] if attached else "particula-" + run["attempt"],
        "endpoint": None,
        "before": usage,
        **({"parent": run["parent"]} if "parent" in run else {}),
        "deadline": min(
            profile["deadline_unix"], time.time() + profile["duration_s"]
        ),
    }
    pending = Path(mkdtemp(dir=root))
    relative = Path("attempts") / run["attempt"]
    try:
        attempt = pending / relative
        (attempt / "work").mkdir(parents=True)
        write(pending / "compute-run.json", run)
        write(attempt / "status.json", status)
        if attached:
            _bind(attempt, status, attached["endpoint"])
        pending.rename(path)
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    attempt = path / relative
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
    endpoint = name(rows[0]["endpoint"])
    try:
        _bind(attempt, status, endpoint)
    except OSError:
        if not status["endpoint"]:
            # A failed binding write must not strand a known owned VM.
            # Do not persist a selector without its immutable binding.
            status["endpoint"] = endpoint
            try:
                _attempt_release(cli, status)
            finally:
                status["endpoint"] = None
        raise


def _usage_window(before: dict, reading: dict) -> dict:
    """Describe a change in rounded account readings, never a job bill."""
    return {
        "scope": "account",
        "unit": "compute_units",
        "start_unix": before.get("measured_at"),
        "end_unix": reading.get("measured_at"),
        "balance_decrease": round(before["balance"] - reading["balance"], 2),
        "settlement": "unknown",
    }


def _gone(status: dict, usage: dict) -> None:
    status.pop("cleanup_error", None)
    status.update(
        cleanup="released",
        after=usage,
        account_usage_delta=_usage_window(status["before"], usage)[
            "balance_decrease"
        ],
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
    # Reserve separate slices for identity, stop and absence verification.
    # Late recovery gets one bounded cleanup attempt, never more study time.
    now = time.time()
    window = min(cli.profile["cleanup_s"], status["deadline"] - now)
    if window <= 0:
        window = min(60, cli.profile["cleanup_s"])
    cli.until = now + window / 3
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
        cli.until = now + 2 * window / 3
        try:
            cli.stop(endpoint)
        except ComputeError:
            # Lost stop replies are settled only by independent discovery.
            pass
    cli.until = now + window
    rows, usage = cli.discover()
    require(
        all(row["endpoint"] != endpoint for row in rows),
        "Original endpoint still active",
        "cleanup",
    )
    _gone(status, usage)


def _attempt_release(cli: Colab, status: dict) -> None:
    """Record teardown errors separately from the study outcome."""
    try:
        _release(cli, status)
    except (OSError, ValueError) as error:
        if not status["owned"] or not status["endpoint"]:
            raise
        status.update(
            cleanup="pending",
            cleanup_error=error.code
            if isinstance(error, ComputeError)
            else "cleanup",
        )


def _settle_owned(cli: Colab, run: dict, status: dict, attempt: Path) -> None:
    """Finish an interrupted export or check proof for a requested keep."""
    cutoff = status["deadline"] - cli.profile["cleanup_s"]
    if (
        status["phase"] == "exporting"
        and not status.get("cleanup_error")
        and time.time() < cutoff
    ):
        # Inspect the assignment for the first missing product inside the
        # export cleanup guard. The worker has already finished.
        cli.until = cutoff
        _resume_export(cli, run, status, attempt)
        return
    if (
        run["keep_session"]
        and not status.get("cleanup_error")
        and (status["phase"] == "publishing" or status["state"] == "succeeded")
        and time.time() < cutoff
    ):
        try:
            _colab_transfer.verify_local(run, status, attempt, recover=True)
        except ComputeError:
            _attempt_release(cli, status)
            return
        status.update(
            phase="complete",
            state="succeeded",
            retention="remote" if run.get("selective") else "verified_local",
            error=None,
        )
    # Check the clock again after potentially expensive local verification.
    _finish(cli, run, status, attempt)


def _recover(
    cli: Colab, run: dict, status: dict, attempt: Path, confirm_gone: bool
) -> None:
    if status["cleanup"] == "released":
        return
    # A durable launch intent precedes SSH. Earlier phases cannot have
    # dispatched a worker. A completed export needs only its cleanup.
    prelaunch = status["phase"] in ("reserved", "allocating", "staging")
    if prelaunch and status["endpoint"] and status["state"] == "unknown":
        status.update(state="failed", error="interrupted")
        if not status["owned"]:
            write(attempt / "status.json", status)
    if (
        status["owned"]
        and status["endpoint"]
        and status["cleanup"] in ("pending", "kept")
        and (
            prelaunch
            or status["phase"]
            in (
                "complete",
                "exporting",
                "export_blocked",
                "publishing",
                "journaled",
                "unpublished",
            )
        )
    ):
        _settle_owned(cli, run, status, attempt)
        return
    cutoff = status["deadline"] - cli.profile["cleanup_s"]
    now = time.time()
    if status["owned"] and status["endpoint"] and now >= cutoff:
        _attempt_release(cli, status)
        return
    discovery_only = not status["owned"] and now >= cutoff
    if status["endpoint"]:
        # An operator-owned assignment can disappear long after approval.
        # A fresh discovery budget must never reach the export path.
        cli.until = now + 30 if discovery_only else cutoff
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
    if not discovery_only and status["phase"] in ("running", "exporting"):
        _resume_export(cli, run, status, attempt)


def _resume_export(cli: Colab, run: dict, status: dict, attempt: Path) -> None:
    failure = None
    try:
        _colab_transfer.export(cli, run, status, attempt)
    except OSError:
        status["error"] = "local_io"
        raise
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        status["error"] = (
            error.code if isinstance(error, ComputeError) else "integrity"
        )
        if status["phase"] == "exporting":
            # Report the completed attempt and its cleanup even if a later
            # download failed. Completion alone cannot certify retention.
            status["evidence_error"] = status["error"]
        else:
            failure = ComputeError(
                status["error"], "Could not verify export. Inspect status."
            )
    finally:
        _finish(cli, run, status, attempt)
    if failure and not status.get("cleanup_error"):
        raise failure


def _uncertain(status: dict) -> bool:
    """Do not infer death from a lost SSH command or a missing receipt."""
    return (
        status["phase"] in ("running", "export_blocked", "journaled")
        and status["state"] == "unknown"
        and status.get("transport_status") != 0
    )


def _finish(cli: Colab, run: dict, status: dict, attempt: Path) -> None:
    """Publish execution and export state before relinquishing the runtime."""
    try:
        write(attempt / "status.json", status)
    finally:
        _cleanup(cli, run, status)
        write(attempt / "status.json", status)


def _cleanup(cli: Colab, run: dict, status: dict) -> None:
    """Grant every keep against fresh terms after export or recovery."""
    if not status["owned"]:
        return
    cutoff = status["deadline"] - cli.profile["cleanup_s"]
    if _uncertain(status) and time.time() < cutoff:
        status.update(cleanup="pending", error="unknown")
        return
    # After a successful SSH exit, only an approved keep permits waiting
    # for local access to recover before the receipt is saved.
    blocked = (
        status["phase"] == "export_blocked"
        and status.get("transport_status") == 0
        and status.get("evidence_error") == "local_io"
    )
    verified = status["state"] == "succeeded" and status["retention"] in (
        "verified_local",
        "remote",
    )
    if (
        run["keep_session"]
        and not status.get("cleanup_error")
        and not status.get("release_requested")
        and (verified or blocked)
        and time.time() < cutoff
    ):
        cli.until = cutoff
        try:
            cli.inspect(status)
        except ComputeError:
            pass  # Teardown independently checks the owner and endpoint.
        else:
            if time.time() < cutoff:
                status["cleanup"] = "pending" if blocked else "kept"
                return
    if status["endpoint"]:
        _attempt_release(cli, status)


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
            current = _proposal(
                attempt.parents[2],
                paths,
                {
                    "keep_session": run["keep_session"],
                    "selective": run.get("selective", False),
                    **(
                        {k: run["parent"][k] for k in ATTEMPT}
                        if "parent" in run
                        else {}
                    ),
                },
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
    except OSError:
        status["error"] = "local_io"
        raise
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        status["error"] = (
            error.code if isinstance(error, ComputeError) else "integrity"
        )
        if status["phase"] == "staging":
            status["state"] = "failed"
    finally:
        _finish(cli, run, status, attempt)


def _check_deadline(profile: dict) -> None:
    require(
        time.time() + profile["duration_s"] <= profile["deadline_unix"],
        "Approval window too short",
        "deadline",
    )


def _session(root: Path, run: dict, status: dict) -> dict:
    """Children borrow the original binding, never its release authority."""
    if "parent" not in run:
        return status
    parent, owner, _ = _load(root, run["parent"]["run_id"])
    require(
        _evidence.identifiers(parent) == _evidence.identifiers(run["parent"])
        and owner["endpoint"] == status["endpoint"]
        and owner["name"] == status["name"],
        "Parent session changed",
        "identity",
    )
    return owner


def _source(root: Path, run: dict, status: dict) -> str:
    if not run.get("selective"):
        return "local_export_verified"
    session = _session(root, run, status)
    if "released" in (status["cleanup"], session["cleanup"]):
        return "released"
    if (
        session["cleanup"] not in ("kept", "external")
        or time.time() >= session["deadline"]
    ):
        return "unknown"
    return "colab_at_completion"


def _transfer(root: Path, key: str, args: dict) -> dict:
    with _exclusive(root):
        run, status, attempt = _load(root, key)
        require(
            status["state"] == "succeeded"
            and status["attempt"] == args["attempt"],
            "No successful attempt",
            "unavailable",
        )
        stored = "from_store" in args
        manifest = _colab_transfer.verify_local(
            run, status, attempt, from_store=stored
        )
        source = (
            "local_export_unverified"
            if stored and not run.get("selective")
            else _source(root, run, status)
        )

        def download(filename: str, destination: Path) -> None:
            require(
                source == "colab_at_completion",
                "No retained session",
                "unavailable",
            )
            cli = Colab(
                run["profile"], status["deadline"] - run["profile"]["cleanup_s"]
            )
            cli.inspect(status, spending=False)
            cli.checked(
                "download",
                "-s",
                status["name"],
                status["remote"] + "/work/" + name(filename),
                str(destination),
                timeout=120,
            )

        receive = (
            download
            if run.get("selective")
            else _results.local_source(attempt / "work")
        )
        return _results.transfer(attempt, manifest, source, receive, args)


def _proposal(root: Path, paths: tuple[Path, Path], args: dict) -> dict:
    proposal = plan(root, *paths, args.get("keep_session", False))
    child = "run_id" in args or "attempt" in args
    selective = args.get("selective", child)
    require(type(selective) is bool, "Invalid transfer choice")
    if not selective and not child:
        return proposal
    proposal.pop("plan_sha256")
    parent = None
    if child:
        original, status, attempt = _load(root, args["run_id"])
        require(
            status["attempt"] == args["attempt"]
            and status["state"] == "succeeded"
            and status["cleanup"] in ("kept", "external")
            and status["endpoint"]
            and not status.get("release_requested")
            and not status.get("release_marker_error")
            and proposal["profile"] == original["profile"]
            and not proposal["keep_session"],
            "Analysis requires the original retained runtime and profile",
            "identity",
        )
        parent = _analysis.remote_binding(
            original,
            _colab_transfer.verify_local(original, status, attempt),
            status,
            attempt,
        )
        proposal["profile"] = {
            **original["profile"],
            "attach": {key: status[key] for key in ("name", "endpoint")},
            "deadline_unix": status["deadline"],
        }
        proposal["cleanup"] = "parent"
        # Older attempts did not capture an installation digest. Preserve
        # their separate setup path and include its cost in the plan.
        if original["environment"] == proposal["environment"]:
            pin = status.get("installed_environment_sha256")
            require(
                isinstance(pin, str)
                and bool(re.fullmatch("[a-f0-9]{64}", pin)),
                "Missing retained environment digest",
                "integrity",
            )
            proposal["reuse_environment_sha256"] = pin
            proposal["staged_bytes"] -= sum(
                item["bytes"] for item in original["profile"]["wheels"].values()
            )
    require(
        not selective
        or proposal["keep_session"]
        or proposal["profile"]["attach"],
        "Selective export requires a retained or attached runtime",
    )
    if selective:
        proposal.update(
            selective=True,
            retention="temporary VM",
            export="selected files on request",
        )
    return _analysis.bind({**proposal, "plan_sha256": digest(proposal)}, parent)


def _window(proposal: dict) -> None:
    profile = proposal["profile"]
    if "parent" not in proposal:
        _check_deadline(profile)
        return
    require(
        time.time()
        + profile["export_s"]
        + profile["cleanup_s"]
        + proposal["job"]["resources"]["walltime_s"]
        < profile["deadline_unix"],
        "Insufficient time on parent session",
        "deadline",
    )


def _check_active(root: Path, key: str, *, owner: dict | None = None) -> bool:
    """Block unknown work. Only cleanup may independently confirm absence."""
    confirm_absence = False
    for path in run_entries(root):
        run, status, _ = _load(root, path.name)
        parent = run.get("parent", {})
        if parent.get("run_id") == key and status["state"] == "unknown":
            require(
                owner is not None
                and status["cleanup"] == "released"
                and _evidence.identifiers(parent)
                == _evidence.identifiers(owner)
                and all(
                    status[field] == owner[field]
                    for field in ("endpoint", "name", "owner_sha256")
                ),
                "Reconcile pending child before release or analysis",
                "busy",
            )
            confirm_absence = True
    return confirm_absence


def _confirm_absence(cli: Colab, status: dict) -> None:
    """Settle cleanup by discovery alone, never by attempting a stop."""
    cli.until = min(status["deadline"], time.time() + 30)
    rows, usage = cli.discover()
    require(
        status["endpoint"] is not None
        and all(row["endpoint"] != status["endpoint"] for row in rows),
        "Original runtime still active with uncertain child",
        "busy",
    )
    _gone(status, usage)


def _admit(root: Path, operation: str, args: dict) -> dict:
    paths = Path(args["job"]), Path(args["profile"])
    proposal = _proposal(root, paths, args)
    if operation in ("plan", "estimate"):
        return proposal
    profile = proposal["profile"]
    cli = Colab(profile)
    if operation == "validate":
        _window(proposal)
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
            run, status, attempt = _load(root, key)
            require(
                run["plan_sha256"] == proposal["plan_sha256"],
                "Submission ID already reserved",
                "conflict",
            )
            return _report(root, run, status, attempt)
        if "parent" in proposal:
            require(
                _proposal(root, paths, args) == proposal,
                "Parent changed",
                "identity",
            )
            _check_active(root, proposal["parent"]["run_id"])
        for path in run_entries(root):
            if path.name == proposal.get("parent", {}).get("run_id"):
                continue
            _, prior, _ = _load(root, path.name)
            require(
                prior["cleanup"] in ("released", "external"),
                "Reconcile pending cleanup with runs and release",
                "cleanup",
            )
        _window(proposal)
        usage = cli.inspect(profile["attach"])
        _window(proposal)
        run, status, attempt = _reserve(root, proposal, usage)
        try:
            _operate(cli, run, status, attempt, paths)
            return _report(root, run, status, attempt, cli=cli)
        except OSError:
            return _status_failure(root, status)


def _arguments(operation: str, args: dict) -> set[str]:
    require(operation in SUPPORTED, "Unavailable on Colab", "unsupported")
    required = set(SUPPORTED[operation])
    optional = (
        {"keep_session", "selective"}
        if "job" in required
        else set(_results.OPTIONS.get(operation, set()))
    )
    if operation in ("plan", "estimate", "validate", "sessions"):
        optional.update(ATTEMPT)
    if operation == "sessions":
        require(
            ("run_id" in args) == ("attempt" in args),
            "Provide both Colab attempt identifiers",
        )
    if operation in ("submit", "analyze"):
        optional.add("trust_script")
    if operation == "reconcile":
        optional.add("confirm_gone")
    require(
        required <= args.keys() <= required | optional,
        "Invalid Colab arguments",
    )
    return required


def dispatch(
    root: Path, operation: str, args: dict, operations: list[str]
) -> dict:
    """Serve offline operations and explicit provider actions separately."""
    required = _arguments(operation, args)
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
            "selective": True,
            "drive": False,
            "detached": False,
            "isolation": False,
            "network_transfer": True,
            "enforced_limits": ["foreground_walltime_s"],
            "advisory": ["cpus", "memory_mib", "budget_units", "deadline_unix"],
        }
    if operation == "sessions":
        profile = profile_terms(Path(args["profile"]))
        if "run_id" in args:
            _plan.check_store(root / "colab")
            run, status, _ = _load(root / "colab", args["run_id"])
            require(
                status["attempt"] == args["attempt"]
                and run["profile"] == profile,
                "Verify the original Colab profile and attempt",
                "identity",
            )
            require(
                status["cleanup"] == "released" and "after" in status,
                "Resolve Colab cleanup before comparing usage",
                "cleanup",
            )
            rows, usage = Colab(profile).discover()
            return {
                "sessions": rows,
                "usage": usage,
                "usage_window": _usage_window(status["before"], usage),
            }
        rows, usage = Colab(profile).discover()
        return {"sessions": rows, "usage": usage}
    root = root / "colab"
    _plan.check_store(root)
    if "job" in required:
        return _admit(root, operation, args)
    if operation == "runs":
        return {
            "runs": [
                _report(root, *_load(root, p.name))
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
    if operation in ("fetch", "persist"):
        return _transfer(root, key, args)
    if operation == "outputs":
        return _report(root, run, status, attempt, outputs=True)
    if operation in ("reconcile", "release"):
        return _control(root, key, operation, args)
    return _report(root, run, status, attempt)


def _request_release(cli: Colab, status: dict, attempt: Path) -> bool:
    """Attempt teardown and report whether the intent was saved first."""
    recorded = True
    require(
        not _uncertain(status)
        or status["cleanup"] == "released"
        or time.time() >= status["deadline"] - cli.profile["cleanup_s"],
        "Reconcile uncertain work before release",
        "busy",
    )
    if (
        status["owned"]
        and status["endpoint"]
        and status["cleanup"] != "released"
    ):
        status.update(release_requested=True, cleanup="pending")
        try:
            write(
                attempt / "release.json", _binding(status, status["endpoint"])
            )
        except OSError:
            # A separate status write may still be possible. Even a full
            # or read-only store must not suppress a bounded stop attempt.
            try:
                write(attempt / "status.json", status)
            except OSError:
                recorded = False
    _attempt_release(cli, status)
    return recorded


def _control(root: Path, key: str, operation: str, args: dict) -> dict:
    """Retain the reserved reference if a recovery update fails."""
    with _exclusive(root):
        run, status, attempt = _load(root, key)
        recorded = True
        try:
            cli = Colab(run["profile"])
            confirm_absence = (
                status["owned"]
                and status["cleanup"] == "kept"
                and time.time() < status["deadline"] - cli.profile["cleanup_s"]
                and _check_active(root, key, owner=status)
            )
            # A broken marker authorizes neither a keep nor an early stop.
            # Explicit release and the approved cleanup cutoff stand alone.
            if (
                status.get("release_marker_error")
                and operation != "release"
                and time.time() < status["deadline"] - cli.profile["cleanup_s"]
            ):
                return _status_failure(root, status)
            status.pop("release_marker_error", None)
            if confirm_absence:
                _confirm_absence(cli, status)
            elif operation == "release":
                recorded = _request_release(cli, status, attempt)
            elif (
                status["owned"]
                and status["endpoint"]
                and status.get("release_requested")
            ):
                _attempt_release(cli, status)
            else:
                _recover(
                    cli,
                    run,
                    status,
                    attempt,
                    args.get("confirm_gone", False),
                )
            write(attempt / "status.json", status)
            recorded = True
            return _report(
                root, run, status, attempt, persist_recovery=True, cli=cli
            )
        except OSError:
            status["release_intent_unconfirmed"] = not recorded
            return _status_failure(root, status)
