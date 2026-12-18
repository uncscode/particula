"""Single-host campaign clock. Run through dev-run heavy, from repo root."""

import fcntl
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(".artifacts/sd-g2")
HERE = Path(__file__).resolve().parent
DEVELOPMENT = 300
TOTAL = 3600
RESERVATION = 45


def record(path, **data):
    """Durably publish one exclusive accounting event."""
    with path.open("x") as stream:
        print(json.dumps(data, sort_keys=True), file=stream, flush=True)
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def charged():
    """Retain the full reservation for an interrupted or failed attempt."""
    seconds = 0
    for start in ROOT.glob("*.start"):
        reserved = json.loads(start.read_text())["reserved"]
        end = start.with_suffix(".end")
        if end.exists():
            entry = json.loads(end.read_text())
            if entry["status"] == 0:
                reserved = entry["charge"]
        seconds += reserved
    return seconds


def completed(stage, hashes):
    """Verify inputs and completion receipt before permitting a successor."""
    start = ROOT / f"{stage}.start"
    entry = json.loads(start.read_text())
    end = json.loads(start.with_suffix(".end").read_text())
    data = start.with_suffix(".log").read_bytes()
    if (
        entry["sources"] != hashes
        or end["status"] != 0
        or end["digest"] != hashlib.sha256(data).hexdigest()
    ):
        raise SystemExit("previous stage invalid")
    records = [
        json.loads(x[3:]) for x in data.splitlines() if x.startswith(b"G2 ")
    ]
    if not records[-1].get("complete"):
        raise SystemExit("missing end marker")
    return records


def admit(stage, spent, hashes):
    """No retries on pilot or scoring. Both require the same dry-run code."""
    if stage in ("development", "dry"):
        reserve = 30 if stage == "dry" else RESERVATION
        if spent + reserve > DEVELOPMENT:
            raise SystemExit("development budget")
        return reserve, 0, 0, 4 * 2**20
    if not (ROOT / "review.start").exists() or spent < 228:
        raise SystemExit("missing cumulative accounting")
    if stage == "pilot":
        rows = completed("dry", hashes)
        if not any(
            x.get("shifts_rejected") and x.get("null_passed") for x in rows
        ):
            raise SystemExit("missing dry checks")
        return 240, 32, 32, 4 * 2**20
    if stage != "score":
        raise SystemExit("unknown phase")
    rows = completed("pilot", hashes)
    (decision,) = [x for x in rows if x.get("pilot_complete")]
    r, n, quote = (decision[k] for k in ("reference", "candidate", "quote"))
    if (
        r not in (1024, 2048, 4096)
        or n not in (256, 512, 1024)
        or not 120 <= quote <= 0.4 * (TOTAL - spent)
    ):
        raise SystemExit("precision or cost stop")
    return quote, r, n, (r + 9 * n) * 16384 + 16 * 2**20


def execute(args, seconds, lock, stream, allowance):
    """Separate compiler scratch from bounded, line-flushed evidence."""
    env = dict(
        os.environ, PYTHONPATH=f"{Path.cwd()}:{Path.cwd()}/studies/sd-g1"
    )
    for name in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS"):
        env[name + "_NUM_THREADS"] = "1"
    env["WARP_CACHE_PATH"] = str(Path(env["TMPDIR"]) / "warp")
    env.pop("PYTHONOPTIMIZE", None)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    cmd = [
        "/usr/bin/timeout",
        "--kill-after=2",
        str(seconds - 6),
        sys.executable,
        "-B",
        "-u",
        "-Werror",
        *args,
    ]
    with subprocess.Popen(  # noqa: S603 - fixed worker commands only
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        pass_fds=(lock.fileno(),),
    ) as proc:
        for chunk in iter(lambda: proc.stdout.readline(65536), b""):
            stream.write(chunk[:allowance])
            stream.flush()
            allowance = max(0, allowance - len(chunk))
        status = proc.wait() or (1 if not allowance else 0)
    os.fsync(stream.fileno())
    return status


def main():
    """Reserve against a single cumulative ledger under an exclusive lock."""
    began = time.monotonic()
    if Path.cwd() / "studies/sd-g2" != HERE:
        raise SystemExit("run from repository root")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if len(sys.argv) > 2:
            raise SystemExit("only one stage per job")
        stage = sys.argv[1] if len(sys.argv) == 2 else "development"
        sources = [*sorted(HERE.glob("*.py")), HERE / "protocol.md"]
        hashes = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        }
        spent = charged()
        reserve, r, n, allowance = admit(stage, spent, hashes)
        usage = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        if spent + reserve > TOTAL or usage + allowance + 2**20 > 256 * 2**20:
            raise SystemExit("insufficient budget")
        stem = ROOT / (str(time.time_ns()) if stage == "development" else stage)
        args = (
            [str(HERE / "development.py")]
            if stage == "development"
            else [str(HERE / "ensemble.py"), stage, str(r), str(n)]
        )
        record(
            stem.with_suffix(".start"),
            reserved=reserve,
            prior=spent,
            sources=hashes,
            stage=stage,
            r=r,
            n=n,
        )
        path = stem.with_suffix(".log")
        with path.open("xb") as stream:
            status = execute(args, reserve, lock, stream, allowance)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        elapsed = time.monotonic() - began
        charge = max(reserve if status else 0, int(elapsed) + 2)
        record(
            stem.with_suffix(".end"),
            status=status,
            elapsed=elapsed,
            charge=charge,
            cumulative=spent + charge,
            digest=digest,
        )
        print(path, status, elapsed, charge, spent + charge)
        raise SystemExit(status)


if __name__ == "__main__":
    main()
