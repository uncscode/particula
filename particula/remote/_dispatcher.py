"""Lease one dispatcher, fence launches and reconcile confirmed exits."""

import json
import os
import signal
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from particula.remote import _evidence, _queue, _supervisor
from particula.remote import _worker_plan as plans
from particula.remote._records import (
    digest,
    directory,
    exact,
    fingerprint,
    name,
    present,
    read,
    require,
)


@contextmanager
def _lock(path: Path):
    # Never unlink a lease. The supervisor inherits the same open description,
    # so loss of the dispatcher between spawn and registration is harmless.
    import fcntl

    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield fd
    finally:
        os.close(fd)


def _launch(root, profile, row, fd):
    path = plans.folder(root, row)
    path.mkdir(exist_ok=True, parents=True)
    plans.immutable(path / "profile.json", profile)
    args = _supervisor.command(
        "supervise", str(root), row["run_id"], row["attempt"], row["supervisor"]
    )
    # Install a known, inheritable fd before exec, including when fd == 3.
    with open(os.devnull, "rb") as null, (path / "log.txt").open("ab") as log:
        return os.posix_spawn(
            args[0],
            args,
            _supervisor.environment(row),
            file_actions=[
                (os.POSIX_SPAWN_DUP2, null.fileno(), 0),
                (os.POSIX_SPAWN_DUP2, log.fileno(), 1),
                (os.POSIX_SPAWN_DUP2, log.fileno(), 2),
                (os.POSIX_SPAWN_DUP2, fd, 3),
            ],
        )


def _unknown(db, row):
    db.execute(
        "UPDATE jobs SET state='unknown' WHERE attempt=? "
        "AND state IN ('running','claimed')",
        (row["attempt"],),
    )


def _finish(
    db, row, *, failure=None, code=None, device=None, receipt=None, audit=None
):
    with _queue.transaction(db):
        current = _queue.get(db, row["run_id"], row["attempt"])
        require(
            current["supervisor"] == row["supervisor"]
            and current["state"] in _queue.ACTIVE,
            "Attempt already retired",
            "conflict",
        )
        require(
            current["receipt_sha256"] == receipt,
            "Cannot replace committed receipt binding",
            "integrity",
        )
        state = "failed" if failure else "succeeded"
        # A late request is audit evidence. Only an observed cancellation
        # or a retired launch intent qualifies as cancelled.
        if failure == "cancelled" or (
            failure == "never_started"
            and current["cancel_requested"] is not None
        ):
            state = "cancelled"
        db.execute(
            """UPDATE jobs SET state=?,finished=?,failure=?,exit_status=?,
            device=?,receipt_sha256=?,resolution=? WHERE attempt=?""",
            (
                state,
                time.time(),
                failure,
                code,
                device,
                receipt,
                audit,
                row["attempt"],
            ),
        )


def _grant_consistent(row, path):
    """Only a child released after group registration can observe a device."""
    return row["pgid"] is not None or (
        row["device"] is None and not present(path / "device.json")
    )


def _valid_failure(row, reason, code, device):
    """Match the combinations the supervisor can actually publish."""
    launched = row["pgid"] is not None
    if reason == "never_started":
        return not launched and code is None and device is None
    if reason == "execution":
        return launched and code is not None and code != 0
    if reason == "timeout":
        # The leader may finish naturally between the poll and killpg.
        return launched and code is not None
    if reason == "cancelled":
        # Cancellation can also win before spawn or while the child waits
        # for its grant. Only the killed bootstrap can report a status
        # without a registered group.
        return row["cancel_requested"] is not None and (
            (launched and code is not None)
            or (
                not launched
                and device is None
                and code in (None, -signal.SIGKILL)
            )
        )
    return (
        reason in _supervisor.WORKER_ERRORS and code is None and device is None
    )


def _check_intent(path, row, device, receipt_sha256):
    expected = _supervisor.success_intent(row, device, receipt_sha256)
    require(
        receipt_sha256 is not None
        and fingerprint(path / "success.json")["sha256"] == digest(expected),
        "Contradictory successful exit",
        "integrity",
    )
    plans._sync_file(path / "success.json")


def _proof(root, row, *, recover_success=False):
    path = directory(plans.folder(root, row))
    require(row["pid"] is not None, "Unregistered supervisor", "integrity")
    require(_grant_consistent(row, path), "Device before grant", "integrity")
    # Older supervisors committed the WAL binding without a separate file.
    # If both exist they must agree, including for an alleged failure.
    if present(path / "success.json"):
        _check_intent(path, row, row["device"], row["receipt_sha256"])
    if recover_success:
        record = _interrupted_success(root, row, path)
    else:
        record = read(path / "exit.json")
    keys = ("supervisor", "attempt", "pid", "generation", "boot")
    exact(
        record,
        "schema_version",
        *keys,
        "failure",
        "exit_status",
        "device",
        "receipt_sha256",
    )
    require(
        all(
            type(record[k]) is type(row[k]) and record[k] == row[k]
            for k in keys
        ),
        "Unmatched supervisor exit",
        "integrity",
    )
    failure = record["failure"]
    code = record["exit_status"]
    device = record["device"]
    expected = "cuda:0" if row["gpu"] else "cpu"
    require(
        (code is None or type(code) is int and -signal.NSIG < code <= 255)
        and device in (None, expected),
        "Invalid worker exit",
        "integrity",
    )
    if code is not None:
        require(
            device == _supervisor._observed(path, row),
            "Contradictory device evidence",
            "integrity",
        )
    receipt = None
    if failure is not None:
        require(
            isinstance(failure, str)
            and row["receipt_sha256"] is None
            and row["exit_status"] is None
            and record["receipt_sha256"] is None
            and not present(path / "receipt.json")
            and not present(path / "outputs.json")
            and _valid_failure(row, failure, code, device),
            "Contradictory worker failure",
            "integrity",
        )
    else:
        require(
            row["pgid"] is not None
            and row["exit_status"] == code == 0
            and row["device"] == device == expected,
            "Unexpected worker result",
            "integrity",
        )
        run = plans.stored(root, row)
        _evidence.verify({**run, "device": device}, path)
        receipt = fingerprint(path / "receipt.json")["sha256"]
        require(
            receipt == record["receipt_sha256"] == row["receipt_sha256"],
            "Changed worker receipt",
            "integrity",
        )
        # The supervisor may have died between rename and directory sync.
        # Flush the verified bytes ourselves before committing to the WAL.
        plans.sync_work(path, run)
        for filename in (
            "launch.json",
            "device.json",
            "outputs.json",
            "receipt.json",
        ):
            plans._sync_file(path / filename)
    if not recover_success:
        plans._sync_file(path / "exit.json")
    plans.sync_attempt(path)
    return dict(
        failure=record["failure"],
        code=record["exit_status"],
        device=record["device"],
        receipt=receipt,
    )


def _vacant(row):
    if row["boot"] != _queue.boot():
        return True
    if row["pid"] is not None and not _supervisor.empty(row["pid"]):
        return False
    # The caller holds the launch lease, so no new group can be granted.
    # A /proc listing alone can miss a fork followed by the parent's exit.
    # Signal zero only probes existence. Even a reused PGID blocks release.
    if row["pgid"] is not None:
        require(type(row["pgid"]) is int and row["pgid"] > 1, "Invalid group")
        try:
            os.killpg(row["pgid"], 0)
        except ProcessLookupError:
            pass
        except PermissionError:
            return False
        else:
            return False
    return True


def _clean_claim(row, path):
    """Registration must precede preparation, launch and every outcome."""
    return all(
        row[key] is None
        for key in (
            "pid",
            "generation",
            "pgid",
            "device",
            "exit_status",
            "receipt_sha256",
        )
    ) and not any(
        present(path / entry)
        for entry in (
            "work",
            "parent.analysis",
            "launch.json",
            "device.json",
            "success.json",
            "outputs.json",
            "receipt.json",
            "exit.json",
        )
    )


def _resume_claim(db, root, profile, row, fd, start, retire):
    """Retire or reuse an unregistered claim under its exclusive lease."""
    if not _clean_claim(row, plans.folder(root, row)):
        _unknown(db, row)
    elif retire or row["cancel_requested"] or row["boot"] != _queue.boot():
        _finish(db, row, failure="never_started")
    elif start:
        return _launch(root, profile, row, fd)
    return None


def reconcile(
    db, root, profile, row, *, start=False, retire=False, reason=None
):
    """Only an exclusive launch owner can retire a claim or confirm exit."""
    token = name(row["supervisor"])
    with _lock(root / (token + ".lock")) as fd:
        row = _queue.get(db, row["run_id"], row["attempt"])
        if row["state"] not in _queue.ACTIVE:
            return None
        if fd is None:
            require(reason is None, "Supervisor still active", "busy")
            if (
                row["pid"]
                and not _supervisor.alive(row)
                and not (plans.folder(root, row) / "exit.json").exists()
            ):
                _unknown(db, row)
            return None
        if reason is not None:
            _resolve(db, root, profile, row, reason)
        elif row["state"] == "claimed":
            return _resume_claim(db, root, profile, row, fd, start, retire)
        elif not _vacant(row):
            if not (plans.folder(root, row) / "exit.json").exists():
                _unknown(db, row)
        else:
            _recover(db, root, row)
    return None


def _interrupted_success(root, row, path):
    """Resume publication only from an independent, matching WAL binding."""
    device = row["device"]
    require(
        row["exit_status"] == 0
        and row["pgid"] is not None
        and row["receipt_sha256"] is not None
        and device == _supervisor._observed(path, row)
        and device == ("cuda:0" if row["gpu"] else "cpu"),
        "No bound successful exit",
        "integrity",
    )
    run = {**plans.stored(root, row), "device": device}
    manifest, receipt = _supervisor.prepare_success(run, path)
    require(
        digest(receipt) == row["receipt_sha256"], "Changed result", "integrity"
    )
    # A visible receipt must already have its original manifest. Never
    # overwrite damaged records or make a new binding from observed bytes.
    if not present(path / "receipt.json"):
        plans.sync_work(path, run)
        plans.immutable(path / "outputs.json", manifest)
        require(
            fingerprint(path / "outputs.json")["sha256"] == digest(manifest),
            "Changed manifest",
            "integrity",
        )
        plans.sync_attempt(path)
        plans.immutable(path / "receipt.json", receipt)
    # Keep the missing supervisor file observable. The audited transaction
    # retires the attempt using the exit already committed by the supervisor.
    return _supervisor.exit_record(row, 0, None, device, row["receipt_sha256"])


def _resolve(db, root, profile, row, reason):
    require(
        row["state"] == "unknown" and _vacant(row),
        "No proof that work has stopped",
        "busy",
    )
    path = directory(plans.folder(root, row))
    if row["pid"] is None and not _clean_claim(row, path):
        return
    if not _grant_consistent(row, path):
        return
    if present(path / "exit.json"):
        _recover(db, root, row)
        return
    audit = json.dumps(
        {
            "operator": profile["identity"]["owner"],
            "boot": _queue.boot(),
            "reason": name(reason),
            "time": time.time(),
        }
    )
    if (
        row["receipt_sha256"] is not None
        or row["exit_status"] is not None
        or present(path / "success.json")
        or present(path / "receipt.json")
        or present(path / "outputs.json")
    ):
        _recover(db, root, row, audit=audit)
        return
    _finish(db, row, failure="operator_resolved", audit=audit)


def _restore_binding(db, root, row):
    """Restore a missing WAL pin from the supervisor's pre-commit proof."""
    path = directory(plans.folder(root, row))
    device = _supervisor._observed(path, row)
    require(
        row["pid"] is not None
        and row["pgid"] is not None
        and row["exit_status"] is None
        and device is not None
        and row["device"] in (None, device)
        and present(path / "success.json")
        and not present(path / "outputs.json")
        and not present(path / "receipt.json"),
        "Unexpected publication before successful exit binding",
        "integrity",
    )
    run = {**plans.stored(root, row), "device": device}
    _, receipt = _supervisor.prepare_success(run, path)
    sha = digest(receipt)
    _check_intent(path, row, device, sha)
    plans.sync_attempt(path)
    # The launch lease and proven vacancy fence this repair. The guarded
    # update only fills an empty binding on the same unknown generation.
    _supervisor._bind_success(db, row, device, sha, recovery=True)
    return _queue.get(db, row["run_id"], row["attempt"])


def _recover(db, root, row, *, audit=None):
    try:
        if audit is not None and row["receipt_sha256"] is None:
            row = _restore_binding(db, root, row)
        proof = _proof(root, row, recover_success=audit is not None)
    except (ValueError, OSError, KeyError, TypeError):
        _unknown(db, row)
        return
    _finish(db, row, **proof, audit=audit)


def _active(db):
    return db.execute(
        "SELECT * FROM jobs WHERE state IN (?,?,?)", _queue.ACTIVE
    ).fetchall()


def _reap(children):
    for pid in children.copy():
        try:
            if os.waitpid(pid, os.WNOHANG)[0]:
                children.remove(pid)
        except ChildProcessError:
            children.remove(pid)


def _blocked(root, row):
    if row["state"] != "unknown":
        return False
    with _lock(root / (row["supervisor"] + ".lock")) as fd:
        if fd is None:
            return False
    # During process teardown /proc may briefly outlive the lease. Recheck
    # published exits on the next pass before reporting a quarantine.
    if (plans.folder(root, row) / "exit.json").is_file() and row["pid"]:
        info = _supervisor.process(row["pid"])
        if (
            info
            and info[0] != "Z"
            and info[1:] == (row["pid"], row["generation"])
        ):
            return False
    return True


def _step(db, root, profile, children, launched):
    """Reconcile current leases, then claim as much eligible work as fits."""
    _reap(children)
    for row in _active(db):
        pid = reconcile(
            db,
            root,
            profile,
            dict(row),
            start=True,
            retire=row["attempt"] in launched,
        )
        if pid:
            children.add(pid)
            launched.add(row["attempt"])
    while row := _queue.claim(db, profile):
        pid = reconcile(db, root, profile, row, start=True)
        if pid:
            children.add(pid)
            launched.add(row["attempt"])
    current = _active(db)
    launched.intersection_update(r["attempt"] for r in current)
    return current


def dispatch(db, root, profile, *, serve=False):
    """Dispatch in the foreground until interrupted or blocked."""
    with _lock(root / "dispatch.lock") as lease:
        require(lease is not None, "Dispatcher already running", "busy")
        children: set[int] = set()
        launched: set[str] = set()
        last_progress = time.monotonic()
        while True:
            try:
                current = _step(db, root, profile, children, launched)
            except sqlite3.OperationalError as error:
                if getattr(error, "sqlite_errorcode", 0) & 255 not in (5, 6):
                    raise
                # Another writer may briefly own the WAL. Resume from
                # durable state, never blindly repeat a launch.
                if not serve and time.monotonic() - last_progress >= 2:
                    raise
                time.sleep(0.1)
                continue
            last_progress = time.monotonic()
            if (
                not serve
                and not children
                and all(_blocked(root, r) for r in current)
            ):
                return {
                    "quarantined": len(current),
                    "queued": db.execute(
                        "SELECT count(*) FROM jobs WHERE state='queued'"
                    ).fetchone()[0],
                }
            time.sleep(0.1)
