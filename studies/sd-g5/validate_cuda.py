"""Run the fixed four-member CUDA development screen once. See precision.md."""

import hashlib
import json
import os
import platform
import subprocess  # noqa: S404
import sys
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from time import perf_counter

import coupled
import cuda_path
import numpy as np
import precision
import precision_gpu as gpu
import scipy
import warp as wp
from feasibility import effects
from pilot import FILM, GAS, LEVELS, TAGS, UNIT, VOLUME

IDS = tuple(range(52_400_000, 52_400_032))
PATH_SEED = 0x47353444
BOOT_SEED = 0x47353442
CONTROL = [(1.0, 0.0)] * 3


def _log(stream, **data):
    print(
        json.dumps(data, default=np.ndarray.tolist, allow_nan=False),
        file=stream,
        flush=True,
    )


def _guard(start):
    device = wp.get_device(gpu.DEVICE)
    free = device.free_memory
    processes = subprocess.check_output(  # noqa: S603
        [
            "/usr/bin/nvidia-smi",
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    )
    if (
        not device.is_cuda
        or device.name != "NVIDIA GeForce RTX 5060"
        or free < 2**30
        or set(processes.split()) - {str(os.getpid())}
    ):
        raise RuntimeError(
            f"CUDA unavailable or busy: {device.name}, {free}, {processes}"
        )
    if perf_counter() - start >= 220:
        raise TimeoutError("Screen exceeded internal deadline")
    return dict(
        free_bytes=free,
        peak_pool_bytes=wp.get_mempool_used_mem_high(gpu.DEVICE),
    )


def _tickets(path_id):
    rng = np.random.Generator(np.random.PCG64([PATH_SEED, path_id]))
    return [(rng.exponential(), rng.random()) for _ in range(3)]


def _dispatch(
    stream, level, ids, tickets, control, start, *, algorithm_mode="reference"
):
    gr, cr, times = LEVELS[level]
    key = level + ("_control" if control else "_wet")
    data = Path(stream.name).with_name(key + ".npz")
    _log(
        stream,
        attempt=key,
        algorithm_mode=algorithm_mode,
        ids=ids,
        tickets=tickets,
        memory=_guard(start),
        elapsed=perf_counter() - start,
    )
    wp.synchronize_device(gpu.DEVICE)
    before = perf_counter()
    try:
        paths = cuda_path.paths(
            ids,
            times,
            tickets,
            device=gpu.DEVICE,
            algorithm_mode=algorithm_mode,
            growth_rtol=gr,
            clock_rtol=cr,
            kernel="zero" if control else "brownian",
        )
        wp.synchronize_device(gpu.DEVICE)
    except Exception as error:
        _log(stream, refused=key, seconds=perf_counter() - before)
        if hasattr(error, "records"):
            np.savez(data, refused=error.records)
        raise
    seconds = perf_counter() - before
    np.savez(data, **{str(p.path_id): p.flights for p in paths})
    payload = data.read_bytes()
    _log(
        stream,
        returned=key,
        seconds=seconds,
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    if tuple(p.path_id for p in paths) != ids or not seconds > 0:
        raise ArithmeticError("Incomplete or reordered path batch")
    reopened = _reopen(payload, level, ids, tickets, control, paths)
    rows = []
    for path in reopened:
        try:
            row = precision.record(path, level, control)
        except (ArithmeticError, ValueError) as error:
            raise ArithmeticError(
                f"{key} path {path.path_id}: {error}"
            ) from error
        _log(stream, accepted=key, **row)
        rows.append(row)
    return reopened, rows


def _reopen(payload, level, ids, tickets, control, paths):
    """Bind both scoring and oracle comparisons to the hashed archive."""
    gr, cr, times = LEVELS[level]
    initial = cuda_path._initial(ids, False, None, None)
    reopened = []
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        # Compare lists so duplicate ZIP entries cannot hide behind a set.
        if sorted(archive.zip.namelist()) != sorted(f"{i}.npy" for i in ids):
            raise ArithmeticError("Flight archive membership mismatch")
        for box, path, draws in zip(initial, paths, tickets, strict=True):
            raw = archive[str(path.path_id)]
            # Compare named fields, never uninitialized struct padding.
            if (
                raw.dtype != path.flights.dtype
                or raw.shape != path.flights.shape
                or not np.array_equal(raw, path.flights)
            ):
                raise ArithmeticError(f"Changed flight journal {path.path_id}")
            replay = cuda_path._audit(
                box,
                raw,
                times,
                draws,
                (16384, 65536, 96),
                "wet",
                "zero" if control else "brownian",
                gr,
                cr,
            )
            reopened.append(replay)
    return tuple(reopened)


def _oracle(stream, level, path, draws, control):
    _log(stream, oracle_attempt=level, path_id=path.path_id)
    frames = coupled.simulate(
        TAGS,
        UNIT,
        FILM,
        GAS,
        volume_m3=VOLUME,
        vapor_lane=1,
        times=LEVELS[level][2],
        draws=draws,
        kernel=(lambda *_: 0) if control else coupled.brownian,
        growth_rtol=1e-11,
        clock_rtol=1e-13,
    )
    _log(
        stream,
        oracle=level,
        path_id=path.path_id,
        frames=[asdict(f) for f in frames],
    )
    _log(stream, errors=precision.match_oracle(path.frames, frames))
    return frames


def _check_level(stream, level, base, rows, quarter):
    for original, other in zip(base, rows, strict=True):
        if original["path_id"] != other["path_id"]:
            raise ArithmeticError("Broken pairing")
        change = precision.compare(original, other)
        _log(stream, comparison=level, **change)
        precision.check_comparison(change)
    names = tuple(base[0]["metrics"])

    def matrix(records):
        return np.array(
            [[row["metrics"][k] for k in names] for row in records[1:]]
        )

    sample = effects(rows)
    data = matrix(rows)
    mean, sd, _ = gpu.stats(data)
    if quarter is None:
        quarter = precision.quarters(names, mean)
    bias, spread, peak = gpu.stats(data - matrix(base))
    shift, shift_sd, margin = gpu.stats(sample - effects(base))
    _log(
        stream,
        summary=level,
        names=names,
        mean=mean,
        sd=sd,
        quarter=quarter,
        bias=bias,
        shift_sd=spread,
        peak=peak,
        ratio=abs(bias) / quarter,
        effects=sample,
        effect_shift=shift,
        effect_shift_sd=shift_sd,
        margin=margin,
    )
    if not np.all(abs(bias) <= quarter):
        raise ArithmeticError("Mean shift exceeds quarter allowance")
    return quarter, margin


def _screen(stream, start, control_rows, draws, words):
    base = quarter = None
    margin = np.zeros(2)
    for level in LEVELS:
        paths, rows = _dispatch(stream, level, IDS, draws, False, start)
        if level in ("base", "grid"):
            for i in range(2 if level == "base" else 1):
                _oracle(stream, level, paths[i], draws[i], False)
        rows.insert(0, control_rows[level])
        if base is None:
            base = rows
        quarter, shift = _check_level(stream, level, base, rows, quarter)
        margin = np.maximum(margin, shift)

    sample = effects(base)
    _log(
        stream,
        bootstrap_attempt=len(words),
        memory=_guard(start),
        word_sha256=hashlib.sha256(words.tobytes()).hexdigest(),
    )
    wp.synchronize_device(gpu.DEVICE)
    before = perf_counter()
    mean, sd, _ = gpu.stats(sample)
    ordered = gpu.bootstrap(sample, words)
    intervals = gpu.envelope(mean, sd, margin, ordered)
    _log(
        stream,
        bootstrap_s=perf_counter() - before,
        mean=mean,
        sd=sd,
        **intervals,
    )
    precision.check_effects(intervals["low"], intervals["high"])


def run(stream, start):
    """Check deterministic controls before allocating any scientific ticket."""
    _log(
        stream,
        levels=LEVELS,
        ids=IDS,
        path_seed=PATH_SEED,
        bootstrap_seed=[BOOT_SEED, 0],
        device=gpu.DEVICE,
        runtime=[
            platform.python_version(),
            np.__version__,
            scipy.__version__,
            wp.__version__,
        ],
        memory=_guard(start),
        setup_s=perf_counter() - start,
    )
    controls = {}
    for level in LEVELS:
        (path,), (controls[level],) = _dispatch(
            stream, level, (0,), [CONTROL], True, start
        )
        if level in ("base", "grid"):
            oracle = _oracle(stream, level, path, CONTROL, True)
        else:
            _log(
                stream,
                control=level,
                errors=precision.match_oracle(path.frames, oracle),
            )
    _log(
        stream,
        draw_attempt=IDS,
        memory=_guard(start),
        elapsed=perf_counter() - start,
    )
    draws = [_tickets(i) for i in IDS]
    words = np.random.PCG64([BOOT_SEED, 0]).random_raw((20_000, 4))
    _screen(stream, start, controls, draws, words)
    wp.synchronize_device(gpu.DEVICE)
    _log(stream, memory=_guard(start), completed_s=perf_counter() - start)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    directory.mkdir()
    start = perf_counter()
    with (directory / "run.jsonl").open("x", encoding="utf-8") as stream:
        try:
            run(stream, start)
        except Exception as error:
            _log(stream, failure=repr(error), elapsed=perf_counter() - start)
            raise
