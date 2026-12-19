"""Stage an approved private workload and verify immediate Colab copies."""

import json
import re
import shutil
import stat
import time
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.remote import _evidence, _plan, _results
from particula.remote._colab_bootstrap import WHEEL_CHUNK_BYTES
from particula.remote._colab_cli import Colab
from particula.remote._colab_plan import BOOTSTRAP
from particula.remote._records import (
    ComputeError,
    digest,
    directory,
    exact,
    fingerprint,
    name,
    present,
    read,
    regular,
    require,
    write,
)

MAX_DIAGNOSTICS_BYTES = 131072


def _probe(run: dict, reply: str) -> dict:
    observed = json.loads(reply)
    exact(
        observed,
        "python",
        "abi",
        "gpu",
        "system",
        "architecture",
        "cpus",
        "memory_mib",
        "free_mib",
    )
    profile = run["profile"]
    limits = run["job"]["resources"]
    python = profile["versions"]["python"]
    require(
        observed["python"] == python
        and observed["system"] == "Linux"
        and observed["architecture"] == "x86_64"
        and observed["abi"] == "cpython-" + "".join(python.split(".")[:2]),
        "Wrong Python or ABI",
        "environment",
    )
    require(
        observed["gpu"] == ("NVIDIA L4" if profile["device"] == "L4" else None),
        "Unexpected GPU",
        "device",
    )
    for key in ("cpus", "memory_mib", "free_mib"):
        require(
            type(observed[key]) is int
            and observed[key]
            >= (limits[key] if key != "free_mib" else profile[key]),
            "Insufficient runtime capacity",
            "capacity",
        )
    require(
        observed["free_mib"] * 1024**2
        >= run["staged_bytes"] + run.get("parent_bytes", 0),
        "Insufficient disk",
        "capacity",
    )
    return observed


def _bootstrap(
    cli: Colab,
    status: dict,
    run: dict,
    action: str,
    *args: str,
) -> str:
    cli.inspect(status)
    require(
        fingerprint(BOOTSTRAP)["sha256"]
        == run["environment"]["bootstrap_sha256"],
        "Bootstrap changed",
        "stale_plan",
    )
    command = (
        "ssh",
        "-s",
        status["name"],
        "--",
        "python3",
        "-I",
        "-c",
        BOOTSTRAP.read_text(encoding="utf-8"),
        action,
        status["remote"],
        *args,
    )
    reply = cli.call(*command, timeout=300)
    if reply.returncode == 255:
        raise ComputeError("transport", "Colab SSH reply unavailable")
    if action == "probe":
        require(reply.returncode == 0, "Colab probe failed", "provider")
        try:
            return reply.stdout.decode("utf-8")
        except UnicodeDecodeError:
            raise ComputeError(
                "provider", "Invalid Colab probe reply"
            ) from None
    label = "setup" if action == "install" else action
    failures = {
        "create": ("create", "venv", "pip"),
        "reuse": ("create", "environment"),
        "install": (
            "request",
            "chunks",
            "wheels",
            "install",
            "pip_check",
            "extras",
            "environment",
        ),
    }[action]
    prefix = f"particula-{label}-v1 {args[0]} ".encode()
    if action == "install" and _retain_environment(run):
        match = re.fullmatch(
            re.escape(prefix) + rb"ready ([a-f0-9]{64})\n", reply.stdout
        )
        if reply.returncode == 0 and match:
            status["installed_environment_sha256"] = match[1].decode("ascii")
            return ""
    if reply.returncode == 1:
        for step in failures:
            if reply.stdout == prefix + step.encode() + b"\n":
                status["setup_failure"] = step
                break
    require(
        reply.returncode == 0
        and reply.stdout == prefix + b"ready\n"
        and not (action == "install" and _retain_environment(run)),
        f"Colab {label} was not confirmed",
        "provider",
    )
    return ""


def _retain_environment(run: dict) -> bool:
    """Only a retained or externally managed simulation can host follow-ups."""
    return "parent" not in run and bool(
        run.get("keep_session") or run.get("profile", {}).get("attach")
    )


def _environment_folder(run: dict, status: dict) -> str:
    if "reuse_environment_sha256" not in run:
        return status["remote"]
    parent = run["parent"]
    return f"/content/particula/{parent['run_id']}/attempts/{parent['attempt']}"


def _upload_wheels(
    attempt: Path,
    wheels: Path,
    lock: dict,
    progress: Callable[..., None],
    upload: Callable[[Path, str], None],
) -> None:
    """Send verified wheel snapshots only for a fresh installation."""
    with TemporaryDirectory(dir=attempt) as folder:
        scratch = Path(folder)
        for index, (filename, expected) in enumerate(lock.items(), start=1):
            progress("snapshot_wheel", index=index, bytes=expected["bytes"])
            copy = scratch / filename
            shutil.copyfile(regular(wheels / filename), copy)
            require(
                fingerprint(copy) == expected, "Wheel changed", "input_changed"
            )
            size = expected["bytes"]
            if size <= WHEEL_CHUNK_BYTES:
                progress("upload_wheel", index=index, bytes=size)
                upload(copy, filename)
                continue
            with copy.open("rb") as stream:
                for offset in range(0, size, WHEEL_CHUNK_BYTES):
                    progress(
                        "upload_chunk", index=index, bytes=size, offset=offset
                    )
                    chunk = scratch / f"{filename}.part{offset}"
                    chunk.write_bytes(stream.read(WHEEL_CHUNK_BYTES))
                    upload(chunk, chunk.name)
                    chunk.unlink()


def stage(
    cli: Colab,
    run: dict,
    status: dict,
    attempt: Path,
    files: Path,
    wheels: Path,
) -> str:
    """Probe first, then send only verified snapshots of declared bytes."""

    def progress(step: str, **details: int) -> None:
        # Only locally selected labels and counts. Never save CLI streams,
        # paths or filenames, even on interruption.
        status["staging"] = {"step": step, **details}
        write(attempt / "status.json", status)

    profile = run["profile"]
    progress("probe")
    status["observed"] = _probe(
        run, _bootstrap(cli, status, run, "probe", profile["device"])
    )
    reuse = run.get("reuse_environment_sha256")
    if reuse:
        progress("reuse")
        _bootstrap(
            cli,
            status,
            run,
            "reuse",
            run["request_sha256"],
            _environment_folder(run, status),
            reuse,
        )
    else:
        progress("create")
        _bootstrap(
            cli, status, run, "create", run["request_sha256"], str(cli.until)
        )
    progress("snapshot")
    job = run["job"]
    work = directory(attempt / "work")
    specs = _plan.bundle(job, files, attempt.parents[2])
    for spec in specs:
        shutil.copyfile(regular(files / spec["file"]), work / spec["file"])
    _plan.bundle(job, work, attempt.parents[2])
    request = {
        **_evidence.identifiers(run),
        "job": job,
        "scientific_sha256": run["scientific_sha256"],
        "versions": profile["versions"],
        "wheels": profile["wheels"],
        "device": profile["device"],
        **({"parent": run["parent"]} if "parent" in run else {}),
    }
    if _retain_environment(run):
        request["retain_environment"] = True
    write(attempt / "request.json", request)
    request_hash = fingerprint(attempt / "request.json")["sha256"]

    def upload(path: Path, relative: str) -> None:
        cli.inspect(status)
        cli.checked(
            "upload",
            "-s",
            status["name"],
            str(regular(path)),
            f"{status['remote']}/{relative}",
            timeout=300,
        )

    progress("upload_request")
    upload(attempt / "request.json", "request.json")
    if not reuse:
        _upload_wheels(attempt, wheels, profile["wheels"], progress, upload)
    for index, spec in enumerate(specs, start=1):
        progress("upload_input", index=index, bytes=spec["bytes"])
        upload(work / spec["file"], "work/" + spec["file"])
    if not reuse:
        progress("setup")
        _bootstrap(cli, status, run, "install", request_hash, str(cli.until))
    status.pop("staging")
    return request_hash


def launch(
    cli: Colab, run: dict, status: dict, attempt: Path, request_hash: str
) -> None:
    """Mark an uncertain send durably before invoking command-mode SSH."""
    status["active_usage"] = cli.inspect(status)
    folder = status["remote"]
    require(
        cli.until is not None
        and time.time() + run["job"]["resources"]["walltime_s"] <= cli.until,
        "Too little time to launch",
        "deadline",
    )
    intent = {**status, "phase": "running", "state": "unknown"}
    write(attempt / "status.json", intent)
    status.update(intent)
    reply = cli.call(
        "ssh",
        "-s",
        status["name"],
        "--",
        _environment_folder(run, status) + "/env/bin/python",
        "-I",
        "-B",
        "-m",
        "particula.remote._colab_worker",
        folder,
        request_hash,
        str(cli.until),
        timeout=run["job"]["resources"]["walltime_s"] + 60,
    )
    status["transport_status"] = reply.returncode
    write(attempt / "status.json", status)


def _completion(run: dict, status: dict, folder: Path) -> None:
    start = read(folder / "start.json")
    result = read(folder / "completion.json")
    exact(start, "schema_version", *_evidence.identifiers(run), "started_at")
    # Earlier v1 workers did not record the resolved reservation. Their
    # completion and export evidence remains valid for recovery.
    pinned = "reservation_sha256" in result
    exact(
        result,
        *start,
        *(("reservation_sha256",) if pinned else ()),
        "finished_at",
        "exit_status",
        "timeout",
        "diagnostics_sha256",
    )
    require(
        _evidence.identifiers(start) == _evidence.identifiers(run)
        and (
            not pinned
            or isinstance(result["reservation_sha256"], str)
            and re.fullmatch("[0-9a-f]{64}", result["reservation_sha256"])
            is not None
        )
        and all(result[k] == v for k, v in start.items())
        and type(result["started_at"]) in (int, float)
        and type(result["finished_at"]) in (int, float)
        and result["started_at"] <= result["finished_at"]
        and type(result["timeout"]) is bool
        and type(result["exit_status"]) is int,
        "Invalid completion",
        "integrity",
    )
    code = result["exit_status"]
    completion_hash = digest(result)
    require(
        status.get("completion_sha256", completion_hash) == completion_hash,
        "Changed completion record",
        "integrity",
    )
    status.update(
        phase="exporting",
        completion_sha256=completion_hash,
        exit_status=code,
        started_at=start["started_at"],
        finished_at=result["finished_at"],
    )
    if code or result["timeout"]:
        status.update(
            state="failed",
            phase="complete",
            error="timeout" if result["timeout"] else "runner_failed",
        )
        return
    require(
        status.get("transport_status") in (0, 255, None),
        "Inconsistent transport status",
        "integrity",
    )


def _verify_completion(run: dict, status: dict, attempt: Path) -> None:
    checked = status.copy()
    _completion(run, checked, attempt)
    require(
        checked["exit_status"] == 0
        and checked["phase"] == "exporting"
        and (
            status["state"] == "succeeded"
            or (
                status["phase"] == "publishing" and status["state"] == "unknown"
            )
        )
        and all(
            status[key] == checked[key]
            for key in (
                "completion_sha256",
                "started_at",
                "finished_at",
                "exit_status",
            )
        ),
        "Changed completion record",
        "integrity",
    )


def _journal(run: dict, status: dict, manifest: dict) -> dict:
    """Commit the bound completion and the verified copies in one record."""
    return {
        **_evidence.copy_record(run, manifest, fetched=False),
        "completion_sha256": status["completion_sha256"],
        "manifest_sha256": digest(manifest),
    }


def _before_receipt(receipt: Path, staged: Path) -> bool:
    """Allow later transfer only if both publication markers are absent."""
    try:
        return not present(receipt) and not present(staged)
    except OSError:
        return False


def resume_journal(run: dict, status: dict, attempt: Path) -> None:
    """Recover terminal execution independently of publication."""
    phase = status["phase"]
    partial = phase in ("running", "exporting", "export_blocked")
    if not partial and phase not in ("journaled", "unpublished"):
        return
    staged = attempt / "copies.pending.json"
    receipt = attempt / "receipt.json"
    fallback = "journaled"
    try:
        if (
            phase == "running"
            and not present(attempt / "completion.json")
            and not present(receipt)
            and not present(staged)
        ):
            return
        checked = status.copy()
        _completion(run, checked, attempt)
        # A bound terminal reply settles a lost SSH command independently
        # of publication. Recheck it on every load before allowing teardown.
        status.update(checked)
        fallback = "unpublished"
        # The receipt is moved last, just before the journal. Only an
        # earlier interruption permits downloading the missing products.
        if partial and not present(receipt) and not present(staged):
            if phase == "export_blocked":
                status.pop("evidence_error", None)
            return
        journal = read(staged)
        require(
            checked["phase"] == "exporting"
            and _evidence.identifiers(journal) == _evidence.identifiers(run)
            and journal["completion_sha256"] == checked["completion_sha256"],
            "Invalid publication journal",
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        RecursionError,
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
    ):
        status.update(phase=fallback, evidence_error="integrity")
    except OSError:
        # A transient failure checking the worker's records does not mean
        # publication started. Retry those checks before any later transfer.
        if (
            partial
            and fallback == "journaled"
            and _before_receipt(receipt, staged)
        ):
            fallback = "export_blocked"
        status.update(phase=fallback, evidence_error="local_io")
    else:
        # No success or retention claim until verify_local rechecks every
        # output, the receipt, and the exact journal against the manifest.
        status.update(
            phase="publishing",
            copies_sha256=digest(journal),
            journal=True,
        )
        status.pop("evidence_error", None)


def _publish_copies(attempt: Path, expected: str) -> None:
    """Publish only the exact staged record, without replacing any entry."""
    staged = regular(attempt / "copies.pending.json")
    require(
        staged.stat().st_nlink == 1
        and fingerprint(staged)["sha256"] == expected,
        "Changed staged copy record",
        "integrity",
    )
    # Link creation fails atomically if the destination already exists.
    try:
        (attempt.parents[1] / "copies.json").hardlink_to(staged)
    except FileExistsError as error:
        raise ComputeError("integrity", "Conflicting copy record") from error
    staged.unlink()


def verify_local(
    run: dict,
    status: dict,
    attempt: Path,
    *,
    recover: bool = False,
    from_store: bool = False,
) -> dict:
    """Verify completion and publication, using metadata for archive reads."""
    try:
        _verify_completion(run, status, attempt)
        if run.get("selective"):
            manifest = _results.metadata(run, attempt)
            require(
                status["manifest_sha256"] == digest(manifest),
                "Changed remote inventory",
            )
            return manifest
        manifest = (
            _results.metadata(run, attempt)
            if from_store
            else _evidence.verify(run, attempt)
        )
        expected = digest(
            _journal(run, status, manifest)
            if status.get("journal")
            else _evidence.copy_record(run, manifest, fetched=False)
        )
        publishing = status["phase"] == "publishing"
        if publishing or "copies_sha256" in status:
            require(status["copies_sha256"] == expected, "Wrong copy digest")
        final = attempt.parents[1] / "copies.json"
        if recover and publishing and not present(final):
            # A second interruption after unlink must still find the digest.
            write(attempt / "status.json", status)
            _publish_copies(attempt, expected)
        require(digest(read(final)) == expected, "Invalid local copy record")
        return manifest
    except (
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        RecursionError,
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
    ) as error:
        raise ComputeError("integrity", "Invalid local export") from error
    except OSError as error:
        raise ComputeError("local_io", "Cannot read local export") from error


def _evidence_size(path: Path) -> int:
    """Reject non-files and linked evidence without following the entry."""
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
        "Expected a regular file with a single link",
        "integrity",
    )
    return info.st_size


def _valid_tail(value: object) -> bool:
    """Check the minimum raw bytes that could produce a worker tail."""
    if not isinstance(value, str):
        return False
    # A replacement character can come from a single split UTF-8 byte.
    # Only whole lines are redacted, and the shortest match is "://".
    size = len(value.replace("\ufffd", "?").encode("utf-8"))
    # splitlines() consumes one final separator before the worker joins lines.
    if value.endswith("\n"):
        size += 1
    redactions = value.split("\n").count("[redacted]")
    return size - redactions * (len("[redacted]") - len("://")) <= 8192


def checked_diagnostics(path: Path, run: dict, expected: str) -> dict | None:
    """Return only private stream tails bound to the exact worker record."""
    if (
        _evidence_size(path) > MAX_DIAGNOSTICS_BYTES
        or fingerprint(path)["sha256"] != expected
    ):
        return None
    data = read(path)
    exact(
        data, "schema_version", *_evidence.identifiers(run), "stdout", "stderr"
    )
    if _evidence.identifiers(data) == _evidence.identifiers(run) and all(
        _valid_tail(data[k]) for k in ("stdout", "stderr")
    ):
        return data
    return None


def _valid_diagnostics(path: Path, run: dict, expected: str) -> bool:
    """Apply the same private stream limits to existing and new records."""
    return checked_diagnostics(path, run, expected) is not None


def _diagnostics(
    cli: Colab, run: dict, status: dict, attempt: Path, folder: Path
) -> None:
    """Check an existing private record before considering a new download."""
    status["diagnostics"] = "unavailable"
    try:
        completion = read(attempt / "completion.json")
        expected = completion["diagnostics_sha256"]
        if not expected or digest(completion) != status["completion_sha256"]:
            return
        target = attempt / "diagnostics.json"
        path = target
        if not present(target):
            if cli.until and cli.until - time.time() < 5:
                return
            cli.inspect(status, spending=False)
            path = folder / target.name
            cli.checked(
                "download",
                "-s",
                status["name"],
                status["remote"] + "/diagnostics.json",
                str(path),
                timeout=10,
            )
        if not _valid_diagnostics(path, run, expected):
            return
        if path != target:
            # Publish the exact validated bytes without replacing a file
            # that appeared while the download was in progress.
            path.chmod(0o600)
            target.hardlink_to(path)
        status["diagnostics"] = "saved"
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        ArithmeticError,
        RecursionError,
    ):
        pass


def _save_product(source: Path, destination: Path) -> None:
    """Preserve any partial export and reject conflicting bytes."""
    if present(destination):
        require(
            fingerprint(destination) == fingerprint(source),
            "Changed partial export",
            "integrity",
        )
    else:
        source.replace(destination)


def _publish_export(
    run: dict, status: dict, attempt: Path, expected: dict
) -> None:
    """Bind completion and copies before publishing the final record."""
    copies = _journal(run, status, expected)
    staged = attempt / "copies.pending.json"
    if not present(staged):
        write(staged, copies)
    status.update(
        phase="publishing", copies_sha256=digest(copies), journal=True
    )
    status.pop("evidence_error", None)
    write(attempt / "status.json", status)
    _publish_copies(attempt, status["copies_sha256"])
    status.update(
        state="succeeded",
        retention="verified_local",
        error=None,
        phase="complete",
    )


def export(cli: Colab, run: dict, status: dict, attempt: Path) -> None:
    """Validate completion independently and publish only complete results."""
    with TemporaryDirectory(dir=attempt) as scratch:
        folder = Path(scratch)
        work = folder / "work"
        work.mkdir()

        def download(relative: str) -> None:
            # Reuse partial files only through the same completion, manifest
            # and receipt checks as a fresh transfer.
            local = attempt / relative
            if present(local):
                _evidence_size(local)
                shutil.copyfile(local, folder / relative)
                return
            cli.inspect(status, spending=False)
            cli.checked(
                "download",
                "-s",
                status["name"],
                f"{status['remote']}/{relative}",
                str(folder / relative),
                timeout=120,
            )
            regular(folder / relative)

        download("start.json")
        download("completion.json")
        _completion(run, status, folder)
        for filename in ("start.json", "completion.json"):
            _save_product(folder / filename, attempt / filename)
        try:
            if status["state"] == "failed":
                return
            local_work = directory(attempt / "work", code="integrity")
            for filename in ("outputs.json", "receipt.json"):
                download(filename)
            if run.get("selective"):
                _inventory(run, status, attempt, folder)
                return
            for output in run["job"]["outputs"]:
                download("work/" + name(output))
            _save_export(run, status, attempt, folder, local_work)
        finally:
            _diagnostics(cli, run, status, attempt, folder)


def _verified_inventory(run: dict, status: dict, folder: Path) -> str:
    checksum = digest(_results.metadata(run, folder))
    require(
        status.get("manifest_sha256", checksum) == checksum,
        "Changed remote inventory",
        "integrity",
    )
    return checksum


def _remote_success(status: dict, checksum: str) -> None:
    status.pop("evidence_error", None)
    status.update(
        state="succeeded",
        retention="remote",
        phase="complete",
        manifest_sha256=checksum,
        error=None,
    )


def _inventory(run: dict, status: dict, attempt: Path, folder: Path) -> None:
    checksum = _verified_inventory(run, status, folder)
    # Pin both hashes before moving the last two records. A later recovery
    # may have only these records, with no way to contact the original VM.
    status["manifest_sha256"] = checksum
    write(attempt / "status.json", status)
    for filename in ("outputs.json", "receipt.json"):
        _save_product(folder / filename, attempt / filename)
    _remote_success(status, checksum)


def resume_selective(run: dict, status: dict, attempt: Path) -> None:
    """Settle cached selective evidence without claiming a local export."""
    if (
        not status["endpoint"]
        or status["state"] != "unknown"
        or status["phase"] not in ("running", "exporting")
    ):
        return
    try:
        if not present(attempt / "completion.json"):
            return
        checked = status.copy()
        for filename in ("start.json", "completion.json"):
            _evidence_size(attempt / filename)
        _completion(run, checked, attempt)
        products = (attempt / "outputs.json", attempt / "receipt.json")
        if checked["state"] == "failed":
            require(
                "manifest_sha256" not in status
                and not any(map(present, products)),
                "Contradictory failure",
            )
        else:
            if not all(map(present, products)):
                return
            for path in products:
                _evidence_size(path)
            _remote_success(checked, _verified_inventory(run, checked, attempt))
    except (
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        RecursionError,
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
    ):
        status["evidence_error"] = "integrity"
    except OSError:
        status["evidence_error"] = "local_io"
    else:
        status.update(checked)
        status.pop("evidence_error", None)


def _save_export(
    run: dict, status: dict, attempt: Path, folder: Path, local_work: Path
) -> None:
    work = folder / "work"
    if run["job"]["kind"] == "recipe":
        aerosol = name(run["job"]["inputs"]["aerosol"]["file"])
        shutil.copyfile(
            regular(local_work / aerosol),
            work / aerosol,
        )
    expected = _evidence.verify(run, folder)
    for output in run["job"]["outputs"]:
        _save_product(work / output, local_work / output)
    for filename in ("outputs.json", "receipt.json"):
        _save_product(folder / filename, attempt / filename)
    require(
        digest(_evidence.verify(run, attempt)) == digest(expected),
        "Changed result",
        "integrity",
    )
    _publish_export(run, status, attempt, expected)
