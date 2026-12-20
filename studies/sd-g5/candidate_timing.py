"""Verify the closed timing refusal. The benchmark ran at 136357c6095."""

import hashlib
import json
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from io import BytesIO
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median, stdev
from time import perf_counter

import candidate_cuda as c
import numpy as np
import warp as wp
from pilot import END, GAS
from timing_cuda import _guard
from validate_cuda import _log

FIT = 0x47354143
CHECK = 0x47354154
WARM = 0x47354157
LEDGER_SHA256 = (
    "13e03c4493068045c5bee298380912881e8c545500548f9f0d8e705ae081a94b"
)
CELLS = tuple(product(c.ORDERS, c.LEVELS, c.VARIANTS))


@dataclass(frozen=True)
class Call:
    """IDs are consecutive within each dispatch and paired across variants."""

    group: str
    rep: int
    first: int
    size: int
    prefix: int
    cell: tuple

    @property
    def ids(self):
        """Give the exact path range before any random draws."""
        return range(self.first, self.first + self.size)


def matrix():
    """Run all fits before any excluded predictions."""
    yield Call("warm", 0, 111000000, 8, WARM, ("GCG", 256, "cycle"))
    start = 112000000
    for group, size, offset, prefix in (
        ("fit", 128, 0, FIT),
        ("full", 128, 384, CHECK),
        ("tail", 13, 512, CHECK),
    ):
        for rep in range(3):
            for i, (order, level) in enumerate(product(c.ORDERS, c.LEVELS)):
                first = (
                    start
                    + i * 10000
                    + offset
                    + rep * (128 if group == "fit" else 141)
                )
                for variant in c.VARIANTS:
                    yield Call(
                        group, rep, first, size, prefix, (order, level, variant)
                    )


def _control():
    draws = np.array([[[0, 2, 1, 3, 0, 0.99]]])
    batch = c.Batch(draws)
    batch.collision(END / 128, 0, 0)
    batch.growth(END / 128, 1, zero=True)
    result = batch.finish(5)
    result["metrics"] = c.audit(**result)
    if (
        result["gross"].any()
        or not (result["gas"] == GAS).all()
        or result["weight"].sum() != 3
    ):
        raise ArithmeticError("Zero flux control")
    return result


def _archive(path, data):
    with path.open("xb") as file:
        np.savez(file, **data)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as check:
        if check.files != list(data) or any(
            not np.array_equal(check[key], value)
            or check[key].dtype != value.dtype
            for key, value in data.items()
        ):
            raise ArithmeticError("Archive changed")
    return digest


def _dispatch(stream, start, index, call):
    info = (
        asdict(call)
        if call
        else {"group": "control", "first": 110100000, "size": 1}
    )
    if call:
        cycles, calls = c.schedule(*call.cell)
        passes = cycles * sum(op == "C" for op, _ in calls)
        info.update(cycles=cycles, calls=calls, passes=passes)
    wp.synchronize_device(c.DEVICE)
    begin = perf_counter()
    _log(stream, attempt=index, **info)
    if call:
        draws = c.tickets(call.prefix, call.ids, passes)
        result = c.run(draws, cycles, calls)
        if result["time_s"] != END or not (result["gross"][:, 0] > 0).all():
            raise ArithmeticError("Inactive or incomplete growth")
        result["ids"] = np.array(call.ids)
    else:
        result = _control()
        result["ids"] = np.array([info["first"]])
    wp.synchronize_device(c.DEVICE)
    device_end = perf_counter()
    file = Path(stream.name).with_name(f"{index:03}.npz")
    digest = _archive(file, result)
    count = result["weight"].sum(axis=1).astype(int)
    survivors = np.bincount(count, minlength=5)[1:].tolist()
    _log(
        stream,
        returned=index,
        sha256=digest,
        survivors=survivors,
        bytes=file.stat().st_size,
        max_p=float(result["record"].max()),
        stages=int(result["stages"]),
        through_download=device_end - begin,
    )
    del result
    wp.synchronize_device(c.DEVICE)
    seconds = perf_counter() - begin
    _log(stream, closed=index, seconds=seconds)
    _log(stream, memory=_guard(start))
    return seconds, survivors


def _stats(times):
    if len(times) != 3 or not all(isfinite(t) and t > 0 for t in times):
        raise ValueError("Incomplete timings")
    return dict(median=median(times), slow=max(times), sd=stdev(times))


def prediction(fits, full=(), tail=()):
    """Refuse the first miss without using excluded observations to fit."""
    bound = 2 * _stats(fits)["slow"] + 0.010
    for name, series, limit in (
        ("full", full, bound),
        ("tail", tail, bound),
        ("pair", [a + b for a, b in zip(full, tail, strict=False)], 2 * bound),
    ):
        for rep, seconds in enumerate(series):
            if not 0 < seconds <= limit:
                raise ArithmeticError(f"{name} miss {rep=} {seconds=} {limit=}")
    return bound


def measure(stream):
    """Check resources between synchronized calls and preserve failures."""
    start = perf_counter()
    _log(
        stream,
        python=platform.python_version(),
        numpy=np.__version__,
        warp=wp.__version__,
        memory=_guard(start),
        options=wp.get_module_options(module=c),
    )
    if (
        os.getenv("G5_REQUIRE_CUDA") != "1"
        or min(
            shutil.disk_usage(x).free
            for x in (os.environ["TMPDIR"], Path(stream.name).parent)
        )
        < 10 * 2**30
    ):
        raise RuntimeError("Missing CUDA requirement or scratch")
    _dispatch(stream, start, 0, None)
    times = {cell: dict(fit=[], full=[], tail=[]) for cell in CELLS}
    mix = {cell: np.zeros(4, dtype=int) for cell in CELLS}
    for index, call in enumerate(matrix(), 1):
        seconds, survivors = _dispatch(stream, start, index, call)
        if call.group == "warm":
            continue
        series = times[call.cell]
        series[call.group].append(seconds)
        if call.group == "fit":
            mix[call.cell] += survivors
            if call.rep == 2:
                if not mix[call.cell][:2].all():
                    raise ArithmeticError(f"Missing survivor mix {call.cell}")
                _log(stream, cell=call.cell, bound=prediction(series["fit"]))
        else:
            prediction(series["fit"], series["full"], series["tail"])
    _log(stream, complete=True, memory=_guard(start))


def _verify_archive(folder, receipt):
    """Read and replay the same bytes named by the pinned ledger."""
    index = receipt["returned"]
    path = folder / f"{index:03}.npz"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt["sha256"]:
        raise ValueError(f"Changed archive {index}")
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        c._replay_collisions(
            archive["mass"],
            archive["weight"],
            archive["draws"],
            archive["record"],
        )
        if not (archive["done"] == receipt["stages"]).all():
            raise ValueError(f"Missing stage in archive {index}")


def verify_refusal(folder):
    """Verify only the published failure. Never price a replacement ledger."""
    raw = (folder / "ledger.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != LEDGER_SHA256:
        raise ValueError("Expected the published refusal ledger")
    rows = [json.loads(line) for line in raw.splitlines()]
    receipts = [r for r in rows if "returned" in r]
    if [r["returned"] for r in receipts] != list(range(75)) or {
        path.name for path in folder.glob("*.npz")
    } != {f"{i:03}.npz" for i in range(75)}:
        raise ValueError("Unexpected archive membership")
    for receipt in receipts:
        _verify_archive(folder, receipt)

    times = {r["closed"]: r["seconds"] for r in rows if "closed" in r}
    check = next(r for r in rows if r.get("group") == "full")
    cell = check["cell"]
    fits = [
        times[r["attempt"]]
        for r in rows
        if r.get("group") == "fit" and r["cell"] == cell
    ]
    limit = prediction(fits)
    saved = next(r["bound"] for r in rows if "bound" in r and r["cell"] == cell)
    seconds = times[check["attempt"]]
    if (
        limit != saved
        or not seconds > limit
        or "full miss" not in rows[-1]["failure"]
    ):
        raise ValueError("Timing refusal did not reproduce")
    return dict(
        decision="unpriced",
        archives=len(receipts),
        cell=cell,
        seconds=seconds,
        limit=limit,
        excess=seconds - limit,
    )


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--verify-refusal":
        raise SystemExit("Allocation closed. Use --verify-refusal DIRECTORY")
    print(json.dumps(verify_refusal(Path(sys.argv[2])), indent=2))
