"""One short development timing matrix. See candidate_timing.md before use."""

import hashlib
import json
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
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
S2_LEFT = 36000 - 179.72825965762604 - 7016.643489819369 - 20379.516310277162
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


def report(folder, elapsed, admission):
    """Verify the closed ledger and archive hashes without GPU dispatch."""
    rows = [
        json.loads(line)
        for line in (folder / "ledger.jsonl").read_text().splitlines()
    ]
    if rows[-1].get("complete") is not True:
        raise ValueError("Incomplete ledger")
    times = {cell: dict(fit=[], full=[], tail=[]) for cell in CELLS}
    measured = 0.0
    fixed_calls = []
    ledger = [r for r in rows if {"attempt", "returned", "closed"} & r.keys()]
    for i, call in enumerate([None, *matrix()]):
        attempt, returned, closed = ledger[i * 3 : i * 3 + 3]
        file = folder / f"{i:03}.npz"
        if (
            attempt["attempt"] != i
            or returned["returned"] != i
            or closed["closed"] != i
            or (
                call
                and any(
                    attempt[key] != value
                    for key, value in json.loads(
                        json.dumps(asdict(call))
                    ).items()
                )
            )
            or hashlib.sha256(file.read_bytes()).hexdigest()
            != returned["sha256"]
        ):
            raise ValueError(f"Invalid archive or attempt {i}")
        if not call or call.group == "warm":
            fixed_calls.append(closed["seconds"])
        else:
            times[call.cell][call.group].append(closed["seconds"])
            measured += closed["seconds"]
    residual = elapsed - admission - measured - sum(fixed_calls)
    if (
        len(ledger) != 3 * (2 + 9 * len(CELLS))
        or not 0 <= admission <= 30
        or not 0 <= residual <= elapsed <= 300
    ):
        raise ValueError("Invalid elapsed or ledger")
    fixed = 1.5 * (sum(fixed_calls) + residual)
    result = {}
    for cell, series in times.items():
        fit, full, tail = series.values()
        bound = prediction(fit, full, tail)
        pair = [a + b for a, b in zip(full, tail, strict=True)]
        result["-".join(map(str, cell))] = dict(
            fit=_stats(fit),
            full=_stats(full),
            tail=_stats(tail),
            pair=_stats(pair),
            bound=bound,
        )
    work = sum(row["bound"] for row in result.values())
    return dict(
        controls=fixed_calls[0],
        warm=fixed_calls[1],
        residual=residual,
        fixed=fixed,
        work=work,
        remaining=S2_LEFT - fixed - work,
        cells=result,
    )


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if len(sys.argv) == 2:
        directory.mkdir()
        with (directory / "ledger.jsonl").open("x") as stream:
            try:
                measure(stream)
            except Exception as exc:
                _log(stream, failure=repr(exc))
                raise
    else:
        print(
            json.dumps(report(directory, *map(float, sys.argv[2:])), indent=2)
        )
