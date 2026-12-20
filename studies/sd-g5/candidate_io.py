"""One fresh instrumented timing matrix. See candidate_io.md before use."""

import gc
import os
import platform
import shutil
import subprocess  # noqa: S404
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter, process_time_ns

import candidate_cuda as c
import candidate_timing as original
import numpy as np
import warp as wp
from candidate_archive import archive, clock
from pilot import END
from timing_cuda import _guard
from validate_cuda import _log

CONTROL = 130_100_000
FIT = 0x47354A43
CHECK = 0x47354A54
WARM = 0x47354A57


def matrix():
    """Translate the entire frozen layout, including the common pass prefix."""
    prefixes = dict(warm=WARM, fit=FIT, full=CHECK, tail=CHECK)
    for call in original.matrix():
        yield replace(
            call, first=call.first + 20_000_000, prefix=prefixes[call.group]
        )


def check_stages(result, size, expected):
    """Require a receipt for every scheduled substep on every input path."""
    done = result["done"]
    if (
        result["stages"].shape != ()
        or result["stages"] != expected
        or done.shape != (size,)
        or not (done == expected).all()
    ):
        raise ArithmeticError("Wrong stage count or batch length")


def _dispatch(stream, index, call):
    info = (
        asdict(call) if call else dict(group="control", first=CONTROL, size=1)
    )
    stages = 5
    if call:
        cycles, calls = c.schedule(*call.cell)
        passes = cycles * sum(op == "C" for op, _ in calls)
        stages = passes + 4 * cycles * sum(op == "G" for op, _ in calls)
        info.update(cycles=cycles, calls=calls, passes=passes)

    wp.synchronize_device(c.DEVICE)
    cpu = process_time_ns()
    start = clock()
    _log(stream, attempt=index, expected=stages, **info)
    logged = clock()
    if call:
        draws = c.tickets(call.prefix, call.ids, passes)
        result = c.run(draws, cycles, calls)
        if result["time_s"] != END or not (result["gross"][:, 0] > 0).all():
            raise ArithmeticError("Inactive or incomplete growth")
        result["ids"] = np.array(call.ids)
    else:
        result = original._control()
        result["ids"] = np.array([CONTROL])
    check_stages(result, info["size"], stages)
    wp.synchronize_device(c.DEVICE)
    synced = clock()

    path = Path(stream.name).with_name(f"{index:03}.npz")
    archive_start = clock()
    digest, ns = archive(path, result)
    archive_end = clock()
    counts = result["weight"].sum(axis=1).astype(int)
    survivors = np.bincount(counts, minlength=5)[1:].tolist()
    receipt = dict(
        returned=index,
        sha256=digest,
        bytes=path.stat().st_size,
        survivors=survivors,
        max_p=float(result["record"].max()),
        stages=int(result["stages"]),
    )
    before_log = clock()
    _log(stream, **receipt)
    cleanup = clock()
    del result, counts
    if call:
        del draws
    wp.synchronize_device(c.DEVICE)
    end = clock()
    cpu = process_time_ns() - cpu

    ns.update(
        endpoint=synced - logged,
        logging=logged - start + cleanup - before_log,
        cleanup=end - cleanup,
    )
    wall = end - start
    ns["other"] = wall - sum(ns.values())
    if min(ns.values()) < 0 or wall <= 0:
        raise ArithmeticError("Inconsistent timer")
    _log(
        stream,
        closed=index,
        start=start,
        archive_window=(archive_start, archive_end),
        wall=wall,
        cpu=cpu,
        ns=ns,
    )
    return wall, survivors


def _resources(start, directory):
    memory = _guard(start)
    status = subprocess.check_output(  # noqa: S603
        [str(Path.home() / ".local/bin/dev-run"), "status"], text=True
    )
    if "heavy: 1/4 busy" not in status:
        raise RuntimeError(f"Heavy slot contention {status}")
    for path in (os.environ["TMPDIR"], directory):
        if shutil.disk_usage(path).free < 10 * 2**30:
            raise RuntimeError("Insufficient scratch or output disk")
    return dict(**memory, heavy=1)


def _measure(stream):
    start = perf_counter()
    directory = Path(stream.name).parent
    if os.getenv("G5_REQUIRE_CUDA") != "1" or not gc.isenabled():
        raise RuntimeError("Require CUDA and enabled cyclic GC")
    _log(
        stream,
        python=platform.python_version(),
        warp=wp.__version__,
        numpy=np.__version__,
        options=wp.get_module_options(module=c),
        memory=_resources(start, directory),
    )
    _dispatch(stream, 0, None)
    _log(stream, memory=_resources(start, directory))
    fits = {cell: [] for cell in original.CELLS}
    mix = {cell: np.zeros(4, dtype=int) for cell in original.CELLS}
    limits = {}
    full = {}
    misses = 0
    for index, call in enumerate(matrix(), 1):
        wall, survivors = _dispatch(stream, index, call)
        _log(stream, memory=_resources(start, directory))
        cell = call.cell
        if call.group == "warm":
            continue
        if call.group == "fit":
            fits[cell].append(wall)
            mix[cell] += survivors
            if call.rep == 2:
                if len(fits[cell]) != 3 or not mix[cell][:2].all():
                    raise ArithmeticError(f"Incomplete fits or mix {cell}")
                limits[cell] = 2 * max(fits[cell]) + 10_000_000
                _log(stream, cell=cell, limit=limits[cell])
            continue
        key = (cell, call.rep)
        tests = [(call.group, wall, limits[cell])]
        if call.group == "full":
            full[key] = wall
        else:
            tests.append(("pair", full.pop(key) + wall, 2 * limits[cell]))
        for group, actual, limit in tests:
            misses += actual > limit
            _log(
                stream,
                check=index,
                group=group,
                actual=actual,
                limit=limit,
                miss=actual > limit,
            )
    if full or len(limits) != 24 or index != 217:
        raise ArithmeticError("Incomplete matrix")
    _log(
        stream,
        complete=True,
        misses=misses,
        extrapolation_rejected=bool(misses),
    )


def measure(directory):
    """Keep faults terminal and GC observation outside the timing partition."""
    directory.mkdir()
    events = []

    def observe(phase, info):
        events.append((clock(), phase, info["generation"]))

    with (directory / "ledger.jsonl").open("x") as stream:
        gc.callbacks.append(observe)
        try:
            _measure(stream)
        except BaseException as error:
            _log(stream, failure=repr(error))
            raise
        finally:
            gc.callbacks.remove(observe)
            _log(stream, collections=events)


if __name__ == "__main__":
    measure(Path(sys.argv[1]))
