"""Direct, foreground SSH with an externally managed host and rsync."""

import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from particula.execution.archive import _json_bytes, _json_load
from particula.remote import (
    _analysis,
    _colab_transfer,
    _evidence,
    _local,
    _plan,
    _results,
)
from particula.remote._colab import _exclusive
from particula.remote._records import (
    VERSION,
    ComputeError,
    digest,
    directory,
    name,
    present,
    read,
    regular,
    require,
    run_entries,
    write,
)
from particula.remote._ssh_worker import profile_terms, rejection

_IDS = ("run_id", "attempt")
_OFFLINE_READS = {"runs", "lookup", "status", "outputs", "logs"}
_LAUNCH_PHASES = ("running", "complete")
_AFTER_PREPARE = {
    "environment",
    "observed",
    "detail",
    "started",
    "started_at",
    "finished_at",
    "exit_status",
    "completion_sha256",
    "manifest_sha256",
}
_COMPLETION_FILES = (
    "start.json",
    "completion.json",
    "outputs.json",
    "receipt.json",
)
_JOB = ("job", "profile")
_SUPPORTED = {
    "capabilities": (),
    "operations": (),
    "plan": _JOB,
    "estimate": _JOB,
    "validate": _JOB,
    "submit": (*_JOB, "plan_sha256"),
    "analyze": (*_JOB, "plan_sha256", *_IDS),
    "lookup": ("submission_id",),
    "runs": (),
    "status": _IDS,
    "logs": _IDS,
    "outputs": _IDS,
    "reconcile": _IDS,
    "fetch": _IDS,
    "persist": (*_IDS, "to"),
}
_SSH = ["ssh", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes"]
_COMMAND = "python3 -I -B -m particula.remote._ssh_worker"


def _call(argv: list[str], data: bytes = b"", timeout: int = 120) -> bytes:
    try:
        reply = subprocess.run(  # noqa: S603
            argv, input=data, capture_output=True, timeout=timeout, check=False
        )
    except FileNotFoundError as exc:
        raise ComputeError("missing_cli", "Install ssh and rsync") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ComputeError("transport", "No SSH reply") from exc
    require(reply.returncode == 0, "SSH or rsync failed", "transport")
    return reply.stdout


def _request(run: dict) -> dict:
    return {
        "schema_version": VERSION,
        **_evidence.identifiers(run),
        "job": run["job"],
        "versions": run["profile"]["versions"],
        **(
            {"slurm_site": digest(run["profile"])}
            if run.get("target") == "slurm"
            else {}
        ),
        "scientific_sha256": run["scientific_sha256"],
        **({"parent": run["parent"]} if "parent" in run else {}),
    }


def _control(run: dict, action: str) -> dict:
    profile = profile_terms(run["profile"])
    resources = run["job"]["resources"]
    message = {
        "profile": profile,
        "action": action,
        "code_sha256": run["code_sha256"],
        # Only the isolated parent snapshot remains to allocate at launch.
        "required_bytes": run.get("parent_bytes", 0)
        + (run["staged_bytes"] if action in ("validate", "prepare") else 0),
        "resources": resources,
    }
    if action != "validate":
        message["request"] = _request(run)
    timeout = 120 + (resources["walltime_s"] if action == "launch" else 0)
    return _exchange(profile["alias"], _COMMAND, message, timeout)


def _exchange(
    alias: str, command: str, message: dict, timeout: int = 120
) -> dict:
    """Bind the installed SSH endpoint's reply to the exact request."""
    raw = _call([*_SSH, "--", alias, command], _json_bytes(message), timeout)
    try:
        require(len(raw) <= 1024**2, "Oversized SSH reply")
        reply = _json_load(raw)
        require(isinstance(reply, dict), "Invalid SSH reply")
        if "error" in reply:
            code = reply["error"]
            require(
                code
                in (
                    "identity",
                    "environment",
                    "device",
                    "capacity",
                    "unknown",
                    "conflict",
                    "provider",
                    "missing_cli",
                    "busy",
                    "input_changed",
                    "invalid",
                ),
                "Invalid error",
            )
            raise ComputeError(code, "SSH runner rejected request")
        require(
            reply["request_sha256"] == digest(message)
            and isinstance(reply["result"], dict),
            "Unexpected SSH reply",
        )
        return reply["result"]
    except ComputeError:
        raise
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise ComputeError("transport", "Malformed SSH response") from exc


def _remote(run: dict) -> str:
    base = run["profile"]["directory"]
    return f"{base}/{run['run_id']}/attempts/{run['attempt']}"


def _rsync(run: dict, filename: str, local: Path, *, upload: bool) -> None:
    remote = f"{run['profile']['alias']}:{_remote(run)}/work/{name(filename)}"
    paths = (str(local), remote) if upload else (remote, str(local))
    _call(["rsync", "-e", " ".join(_SSH), "--", *paths], timeout=600)


def _check_stored_pins(run: dict, status: dict, attempt: Path) -> None:
    """Bind saved versions and code to the original reservation."""
    versions = run["profile"]["versions"]
    require(
        digest(status.get("profile")) == digest(run["profile"])
        and (
            run["job"]["kind"] != "script"
            or run["job"]["environment"]
            == run["resolved"]["environment"]
            == versions
        ),
        "Changed remote profile",
        "identity",
    )
    if run["target"] != "ssh":
        return
    # An interrupted save can leave local evidence without any status hashes.
    if (
        (status["state"], status["phase"])
        in (("unknown", "reserved"), ("failed", "complete"))
        and _AFTER_PREPARE.isdisjoint(status)
        and status.get("error") not in ("runner_failed", "timeout")
        and not any(
            present(attempt / filename)
            for filename in (*_COMPLETION_FILES, "diagnostics.json")
        )
    ):
        return
    environment = status.get("environment")
    require(
        isinstance(environment, dict)
        and environment.get("versions") == versions
        and environment.get("code_sha256") == run["code_sha256"],
        "Changed SSH environment",
        "identity",
    )


def _load(
    root: Path, key: str, *, target: str = "ssh", stored: bool = False
) -> tuple[dict, dict, Path]:
    require(present(root / name(key)), "Unknown SSH run", "not_found")
    path = directory(root / key)
    run = read(path / "compute-run.json")
    terms = {
        k: v
        for k, v in run.items()
        if k not in ("run_id", "attempt", "plan_sha256")
    }
    require(
        run["identity"] == _plan.identity(root)
        and run["target"] == target
        and key == run["run_id"] == _local.run_id(run["job"]["submission_id"])
        and digest(terms) == run["plan_sha256"],
        "Changed SSH reservation",
        "identity",
    )
    if target == "ssh":
        profile_terms(run["profile"], stored=stored)
    attempt = directory(directory(path / "attempts") / name(run["attempt"]))
    status = read(attempt / "status.json")
    _check_stored_pins(run, status, attempt)
    require(
        _evidence.identifiers(status) == _evidence.identifiers(run)
        and status["remote"] == _remote(run),
        "Changed SSH status",
        "identity",
    )
    if (
        target == "ssh"
        and status["state"] == "unknown"
        and status["phase"] in _LAUNCH_PHASES
    ):
        try:
            if present(attempt / "completion.json"):
                status = _terminal(run, status, attempt)
        except (
            ValueError,
            TypeError,
            KeyError,
            ArithmeticError,
            RecursionError,
        ):
            status["detail"] = "integrity"
        except OSError:
            status["detail"] = "local_io"
    return run, status, attempt


def _terminal(run: dict, status: dict, folder: Path) -> dict:
    """Validate a live or cached worker reply without changing the store."""
    checked = status.copy()
    _colab_transfer._completion(run, checked, folder)
    if checked["state"] == "failed":
        require(
            "manifest_sha256" not in status
            and not present(folder / "outputs.json")
            and not present(folder / "receipt.json"),
            "Contradictory failure",
            "integrity",
        )
    else:
        checked.update(
            state="succeeded",
            error=None,
            manifest_sha256=_colab_transfer._verified_inventory(
                run, checked, folder
            ),
        )
    checked.pop("detail", None)
    checked["phase"] = "complete"
    return checked


def _inventory(run: dict, status: dict, attempt: Path) -> dict:
    require(
        status["state"] == "succeeded", "No successful attempt", "unavailable"
    )
    _colab_transfer._verify_completion(run, status, attempt)
    manifest = _results.metadata(run, attempt)
    require(
        digest(manifest) == status["manifest_sha256"],
        "Changed inventory",
        "integrity",
    )
    return manifest


def _proposal(root: Path, args: dict) -> dict:
    path = Path(args["job"])
    job = read(path)
    files = path.parent / "files"
    profile = profile_terms(read(Path(args["profile"])))
    specs = _plan.bundle(job, files, root)
    if job["kind"] == "recipe":
        require(profile["device"] == "CPU", "CPU recipe only", "unsupported")
        workload = _plan._recipe(job, files)
    else:
        workload = _plan._script(job, profile["versions"])
    terms = {
        "schema_version": VERSION,
        "identity": _plan.identity(root),
        "target": "ssh",
        "job": job,
        "profile": profile,
        "request_sha256": digest(job),
        "code_sha256": _plan.environment()["code_sha256"],
        "staged_bytes": sum(item["bytes"] for item in specs),
        "retention": "external",
        "cleanup": "operator",
        "possible_charges": True,
        **workload,
    }
    parent = None
    if "run_id" in args or "attempt" in args:
        original, status, attempt = _load(root, args["run_id"])
        require(
            original["profile"] == profile
            and original["attempt"] == args["attempt"],
            "Different host or parent attempt",
            "identity",
        )
        parent = _analysis.remote_binding(
            original, _inventory(original, status, attempt), status, attempt
        )
    return _analysis.bind({**terms, "plan_sha256": digest(terms)}, parent)


def _complete(run: dict, status: dict, attempt: Path, records: dict) -> None:
    """Commit only checked evidence, retaining the original completion."""
    if "rejected.json" in records:
        record = records["rejected.json"]
        require(isinstance(record, dict), "Invalid refusal", "unknown")
        code = record.get("error")
        require(
            "completion_sha256" not in status
            and not present(attempt / "start.json")
            and not present(attempt / "completion.json")
            and records == {"rejected.json": rejection(_request(run), code)},
            "Ambiguous SSH refusal",
            "unknown",
        )
        status.update(
            phase="complete", state="failed", error=code, started=False
        )
        status.pop("detail", None)
        write(attempt / "status.json", status)
        return
    with TemporaryDirectory(dir=attempt) as scratch:
        folder = Path(scratch)
        for key in _COMPLETION_FILES:
            if key in records:
                write(folder / key, records[key])
        checked = _terminal(run, status, folder)
        # Pin the verified reply before publishing its records one by one.
        # Older interrupted attempts may have only the records themselves.
        status["completion_sha256"] = checked["completion_sha256"]
        if "manifest_sha256" in checked:
            status["manifest_sha256"] = checked["manifest_sha256"]
        write(attempt / "status.json", status)
        for path in folder.iterdir():
            _colab_transfer._save_product(path, attempt / path.name)
        if "diagnostics.json" in records:
            _save_diagnostics(run, checked, attempt, records)
        write(attempt / "status.json", checked)
        status.update(checked)
        status.pop("detail", None)


def _submit(root: Path, args: dict, proposal: dict) -> dict:
    require(
        proposal["plan_sha256"] == args["plan_sha256"],
        "Plan changed",
        "stale_plan",
    )
    job = proposal["job"]
    require(
        job["kind"] == "recipe" or args.get("trust_script") is True,
        "Review the script",
        "trust_required",
    )
    key = _local.run_id(job["submission_id"])
    if present(root / key):
        prior, status, attempt = _load(root, key)
        require(
            prior["plan_sha256"] == proposal["plan_sha256"],
            "Changed submission",
            "conflict",
        )
        if status["state"] == "succeeded":
            _inventory(prior, status, attempt)
        return status
    run = {**proposal, "attempt": uuid4().hex, "run_id": key}
    status = {
        "schema_version": VERSION,
        **_local.reference(run),
        "state": "unknown",
        "error": "unknown",
        "phase": "reserved",
        "owned": False,
        "possible_charges": True,
        "remote": _remote(run),
        "cleanup": "external",
        "profile": run["profile"],
        "device": run["profile"]["device"],
    }
    files = Path(args["job"]).parent / "files"
    with TemporaryDirectory(dir=root) as scratch:
        pending = Path(scratch) / key
        work = pending / "attempts" / run["attempt"] / "work"
        work.mkdir(parents=True)
        for item in _plan.bundle(job, files, root):
            shutil.copyfile(regular(files / item["file"]), work / item["file"])
        _plan.bundle(job, work, root)
        write(pending / "compute-run.json", run)
        write(work.parent / "status.json", status)
        pending.rename(root / key)
    attempt = root / key / "attempts" / run["attempt"]
    try:
        probe = _control(run, "prepare")
        status.update(
            environment=probe["environment"], observed=probe["observed"]
        )
        write(attempt / "status.json", status)
        for item in _plan.bundle(job, attempt / "work", root):
            _rsync(
                run, item["file"], attempt / "work" / item["file"], upload=True
            )
        require(_proposal(root, args) == proposal, "Plan changed", "stale_plan")
        status.update(phase="running")
        write(attempt / "status.json", status)
        _complete(run, status, attempt, _control(run, "launch"))
    except (ValueError, OSError, TypeError, KeyError, RecursionError) as error:
        code = (
            error.code
            if isinstance(error, ComputeError)
            else "local_io"
            if isinstance(error, OSError)
            else "integrity"
        )
        if status["phase"] == "reserved":
            status.update(state="failed", error=code, phase="complete")
        else:
            status.update(state="unknown", error="unknown", detail=code)
        try:
            write(attempt / "status.json", status)
        except OSError:
            return {**status, "state": "unknown", "error": "local_io"}
    return status


def _settle_cached(run: dict, status: dict, attempt: Path) -> None:
    """Save the verified outcome before trying to recover missing logs."""
    if read(attempt / "status.json")["state"] == "unknown":
        write(attempt / "status.json", status)
    _save_diagnostics(run, status, attempt)


def _save_diagnostics(
    run: dict, status: dict, attempt: Path, records: dict | None = None
) -> None:
    """Save optional logs from a reply or retry on explicit reconciliation."""
    logs = attempt / "diagnostics.json"
    try:
        if "completion_sha256" not in status:
            return
        completion = read(attempt / "completion.json")
        expected = completion["diagnostics_sha256"]
        if (
            not isinstance(expected, str)
            or not re.fullmatch("[0-9a-f]{64}", expected)
            or digest(completion) != status["completion_sha256"]
            or _evidence.identifiers(completion) != _evidence.identifiers(run)
        ):
            return
        item = {
            "path": logs.name,
            "sha256": expected,
            "completion_sha256": status["completion_sha256"],
        }
        size = _results.publication_size(attempt, logs, item)
        record = None
        if size is None:
            if records is None:
                records = _control(run, "inspect")
            if logs.name not in records or (
                digest(records["completion.json"])
                != status["completion_sha256"]
            ):
                return
            record = records[logs.name]
            size = len(_json_bytes(record))
        if size > _colab_transfer.MAX_DIAGNOSTICS_BYTES:
            return

        def receive(_: str, staged: Path) -> None:
            if not isinstance(record, dict):
                raise ComputeError("integrity", "Invalid log record")
            write(staged, record)
            require(
                _colab_transfer._valid_diagnostics(staged, run, expected),
                "Invalid logs",
                "integrity",
            )

        _results._publish(
            attempt, attempt, {**item, "bytes": size}, receive, overwrite=False
        )
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        ArithmeticError,
        RecursionError,
    ):
        # A failed inspection or conflicting file cannot undo completion.
        # The logs operation independently validates the local copy.
        return


def _logs(run: dict, status: dict, attempt: Path) -> dict:
    """Read verified local logs without inspecting the original host."""
    path = attempt / "diagnostics.json"
    require(present(path), "No local diagnostics", "unavailable")
    record = read(attempt / "completion.json")
    require(
        digest(record) == status["completion_sha256"],
        "Changed completion record",
        "integrity",
    )
    logs = _colab_transfer.checked_diagnostics(
        path, run, record["diagnostics_sha256"]
    )
    if logs is None:
        raise ComputeError("integrity", "Changed logs")
    return logs


def _listed_status(root: Path, key: str) -> dict:
    run, status, attempt = _load(root, key, stored=True)
    if status["state"] == "succeeded":
        _inventory(run, status, attempt)
    return status


def _inspect(root: Path, operation: str, args: dict) -> dict:
    key = (
        _local.run_id(args["submission_id"])
        if operation == "lookup"
        else args["run_id"]
    )
    run, status, attempt = _load(root, key, stored=operation in _OFFLINE_READS)
    require(
        operation == "lookup" or args["attempt"] == run["attempt"],
        "Unknown attempt",
        "not_found",
    )
    inspect_outcome = operation == "reconcile" and status["state"] == "unknown"
    if inspect_outcome:
        # A reservation can predate the probe or the recorded launch. Only
        # recover outcomes from phases whose probe was verified by _load.
        if status["phase"] not in _LAUNCH_PHASES:
            return status
        try:
            _complete(run, status, attempt, _control(run, "inspect"))
        except ComputeError as error:
            if error.code not in ("unknown", "transport"):
                raise
            return {**status, "detail": error.code}
    if operation in ("lookup", "status", "reconcile"):
        if status["state"] == "succeeded":
            _inventory(run, status, attempt)
        if operation == "reconcile" and not inspect_outcome:
            _settle_cached(run, status, attempt)
        return status
    return _products(run, status, attempt, operation, args, _control)


def _products(run, status, attempt, operation, args, control):
    """Retrieve only approved products after rechecking source evidence."""
    if operation == "logs":
        return _logs(run, status, attempt)
    manifest = _inventory(run, status, attempt)
    source = run["target"] + "_at_completion"
    if operation == "outputs":
        return {
            **manifest,
            "locations": _results.locations(attempt, manifest, source),
        }

    def receive(filename: str, dest: Path) -> None:
        evidence = control(run, "fetch")
        require(
            digest(evidence.get("completion.json"))
            == status["completion_sha256"]
            and digest(evidence.get("start.json"))
            == digest(read(attempt / "start.json"))
            and digest(evidence.get("outputs.json")) == digest(manifest)
            and digest(evidence.get("receipt.json"))
            == digest(_evidence.receipt(run, attempt)),
            "Changed remote evidence",
            "integrity",
        )
        _rsync(run, filename, dest, upload=False)

    return _results.transfer(attempt, manifest, source, receive, args)


def dispatch(
    root: Path, operation: str, args: dict, operations: list[str]
) -> dict:
    """Select the private target without provisioning or stopping any VM."""
    require(operation in _SUPPORTED, "Unavailable on SSH", "unsupported")
    required = set(_SUPPORTED[operation])
    optional = _results.OPTIONS.get(operation, set())
    if operation in ("submit", "analyze"):
        optional = {"trust_script"}
    if operation in ("plan", "estimate", "validate"):
        optional = set(_IDS)
    require(
        required <= args.keys() <= required | optional, "Invalid SSH arguments"
    )
    if operation == "capabilities":
        return {
            "target": "ssh",
            "supported": list(_SUPPORTED),
            "unsupported": [op for op in operations if op not in _SUPPORTED],
            "recipe_backends": _plan.BACKENDS.copy(),
            "script_backend": "python",
            "devices": ["CPU", "L4"],
            "explicit_trust_required": True,
            "qualified": False,
            "detached": False,
            "isolation": False,
            "network_transfer": True,
            "storage": "external",
            "ownership": "external",
            "possible_charges": True,
            "enforced_limits": ["foreground_walltime_s"],
            "advisory": ["cpus", "memory_mib"],
        }
    root = root / "ssh"
    _plan.check_store(root)
    if "job" in required:
        proposal = _proposal(root, args)
        if operation in ("plan", "estimate"):
            return proposal
        if operation == "validate":
            return _control(proposal, "validate")
        with _exclusive(root):
            return _submit(root, args, proposal)
    if operation == "runs":
        return {
            "runs": [
                _listed_status(root, path.name)
                for path in sorted(run_entries(root))
            ]
            if present(root)
            else []
        }
    if operation in ("reconcile", "fetch", "persist"):
        with _exclusive(root):
            return _inspect(root, operation, args)
    return _inspect(root, operation, args)
