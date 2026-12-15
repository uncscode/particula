"""Lease one dispatcher, fence launches and reconcile confirmed exits."""

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from particula.remote import _evidence, _queue, _supervisor
from particula.remote import _worker_plan as plans
from particula.remote._records import (
    directory,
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
        state = "failed" if failure else "succeeded"
        # A request may arrive after success was durably published but
        # before the dispatcher consumed it. Keep the timestamp for audit.
        if failure and current["cancel_requested"]:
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


def _proof(root, row):
    path = plans.folder(root, row)
    record = read(path / "exit.json")
    require(
        all(
            record[k] == row[k]
            for k in ("supervisor", "attempt", "pid", "generation", "boot")
        ),
        "Unmatched supervisor exit",
        "integrity",
    )
    failure = record["failure"]
    code = record["exit_status"]
    require(
        (failure is None or isinstance(failure, str) and bool(failure))
        and (code is None or type(code) is int),
        "Invalid worker exit",
        "integrity",
    )
    receipt = None
    if failure is None:
        device = "cuda:0" if row["gpu"] else "cpu"
        require(
            record["exit_status"] == 0 and record["device"] == device,
            "Unexpected worker result",
            "integrity",
        )
        run = plans.stored(root, row)
        _evidence.verify({**run, "device": device}, path)
        receipt = fingerprint(path / "receipt.json")["sha256"]
        require(
            receipt == record["receipt_sha256"],
            "Changed worker receipt",
            "integrity",
        )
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


def reconcile(db, root, profile, row, *, start=False, reason=None):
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
            # No registered supervisor and no inherited lease means no
            # workload could have started. Retire or reuse this exact claim.
            if row["cancel_requested"] or row["boot"] != _queue.boot():
                _finish(db, row, failure="never_started")
            elif start:
                return _launch(root, profile, row, fd)
        elif not _vacant(row):
            if not (plans.folder(root, row) / "exit.json").exists():
                _unknown(db, row)
        else:
            _recover(db, root, row)
    return None


def _resolve(db, root, profile, row, reason):
    require(
        row["state"] == "unknown" and _vacant(row),
        "No proof that work has stopped",
        "busy",
    )
    # Only an absent exit record permits an audited failure. An existing
    # record may prove success once access to any of its evidence returns.
    if present(directory(plans.folder(root, row)) / "exit.json"):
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
    _finish(db, row, failure="operator_resolved", audit=audit)


def _recover(db, root, row):
    try:
        proof = _proof(root, row)
    except (ValueError, OSError, KeyError, TypeError):
        _unknown(db, row)
        return
    _finish(db, row, **proof)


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
        if row["state"] == "claimed" and row["attempt"] in launched:
            with _lock(root / (row["supervisor"] + ".lock")) as fd:
                if fd is not None:
                    current = _queue.get(db, row["run_id"], row["attempt"])
                    if current["state"] == "claimed":
                        _finish(db, current, failure="never_started")
            continue
        pid = reconcile(db, root, profile, dict(row), start=True)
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
