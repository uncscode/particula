"""Paired synthetic CUDA timing and offline replay. See timing_s4.md."""

import argparse
import hashlib
import json
import os
import subprocess  # noqa: S404
from itertools import pairwise
from math import ceil
from pathlib import Path
from time import perf_counter, perf_counter_ns
from unittest.mock import patch

import numpy as np
import scoring_gpu as gpu
import timing_cuda as timing
import warp as wp
from timing_budget import (
    CHECK,
    DRAWS,
    FILL,
    FIT,
    MARGIN,
    PATHS,
    ROWS,
    SUSTAINED,
)

COUNTS = (220_575, *([128] * 6))
TABLES = ("sparse", "dense")
MODES = ("optimized", "packed")
ZERO = [14, 26, 27, 29, 30]
SHIFT = [1, 2, 4, 5, 6, 7, 11, 18]


def _plan():
    for r, draws in enumerate(
        [257, FIT, FIT, FIT, CHECK, CHECK, CHECK, SUSTAINED]
    ):
        for t, table in enumerate(TABLES):
            k = 2 * r + t
            order = MODES if (r + t) % 2 == 0 else MODES[::-1]
            yield dict(
                k=k,
                table=table,
                draws=draws,
                first=k * SUSTAINED,
                start=170_000_000 + k * sum(COUNTS),
                prefix=0x53340000 + k,
                order=["reference", *order] if not r else list(order),
            )


def _samples(table, start, prefix, counts=COUNTS):
    rng = np.random.Generator(np.random.PCG64([prefix, start]))
    samples = []
    for g, n in enumerate(counts):
        ids = np.arange(start, start + n, dtype=np.int64)
        start += n
        x = np.empty((n, 4, 32))
        x[:, 0] = rng.uniform(0.26, 0.74, (n, 32))
        x[:, 1:] = x[:, :1] + rng.uniform(-0.24, 0.25, (n, 3, 32))
        x[:, :, :3] *= np.array([1.0, 11.5, 1.3e-31]) * (1 + 0.13 * g)
        x[:, :, 4:6] -= 0.5
        x[:, :, 4:8] *= 1e-22
        if table == "sparse":
            x[:, :, ZERO] = 0
            copy = np.ones(32, dtype=bool)
            copy[SHIFT] = False
            x[:, 1:, copy] = x[:, :1, copy]
        samples.append(
            gpu.Sample(
                gpu.GROUPS[g],
                gpu.CELL if g else gpu.REFERENCE,
                ids,
                np.tile(ids, (4, 1)),
                np.ones((4, n), bool),
                x,
            )
        )
    return samples


def _tiles(case, mode, receipts, total):
    """Verify synchronized grid counts and recover retain intervals in ns."""
    packed = mode == "packed"
    grids = (24 if case["table"] == "sparse" else 33) if packed else 60
    expected = [[0, 0, 0, 7, 7, 1, 0, 0, 0]]
    if mode != "reference":
        expected.append(([33, 33] if packed else [0, 7]) + [0] * 7)
    n = ceil(case["draws"] / ROWS)
    expected.extend([[grids] * 3 + [0, 0, 1, 1, 0, 0]] * n)
    expected.append([0, 0, 0, 0, 0, 0, 0, 1, 0])
    previous = 0
    times = []
    for (counts, end), target in zip(receipts, expected, strict=True):
        if (
            counts != target
            or any(type(v) is not int for v in counts)
            or type(total) is not int
            or type(end) is not int
            or not previous < end < total
        ):
            raise ValueError("Invalid stage receipt")
        times.append(end)
        previous = end
    # End of setup, then one synchronized retain per tile.
    return [b - a for a, b in pairwise(times[-n - 2 : -1])]


def _predict(rows):
    """Use separate fit maxima. A missed check vetoes extrapolation."""
    if [r["draws"] for r in rows] != [FIT] * 3 + [CHECK] * 3 + [SUSTAINED]:
        raise ValueError("Incomplete series")
    fits = rows[:3]
    fixed = max(r["total"] - sum(r["tiles"]) for r in fits)
    fill = max(sum(r["tiles"][:FILL]) for r in fits)
    later = max(max(r["tiles"][FILL:]) for r in fits)

    def limit(draws):
        return MARGIN * (fixed + fill + (ceil(draws / ROWS) - FILL) * later)

    misses = [r["k"] for r in rows[3:] if r["total"] > limit(r["draws"])]
    return dict(
        fixed=fixed,
        fill=fill,
        later=later,
        check=limit(CHECK),
        sustained=limit(SUSTAINED),
        misses=misses,
        scenario=None if misses else limit(DRAWS),
    )


def _guard(start):
    state = timing._guard(start)
    status = subprocess.check_output(  # noqa: S603
        [str(Path.home() / ".local/bin/dev-run"), "status"], text=True
    )
    telemetry = subprocess.check_output(  # noqa: S603
        [
            "/usr/bin/nvidia-smi",
            "--query-gpu=temperature.gpu,utilization.gpu,clocks.gr,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    print(perf_counter() - start, state, status, telemetry, flush=True)
    if float(telemetry.split(",")[0]) >= 85:
        raise RuntimeError("Device temperature")
    if "heavy: 1/4 busy" not in status:
        raise RuntimeError("Concurrent heavy job")


def _call(case, mode, samples):
    receipts, preheap = [], []
    check, launch = gpu._check, gpu._launch

    def stamp(stages, expected):
        check(stages, expected)
        receipts.append([expected, perf_counter_ns() - begin])

    def capture(kernel, dim, *args):
        if kernel is gpu._retain:
            wp.synchronize_device(gpu.DEVICE)
            preheap.append(args[0].numpy()[: args[1]].copy())
        launch(kernel, dim, *args)

    warm = case["draws"] == 257
    with (
        patch.object(gpu, "_check", stamp),
        patch.object(gpu, "_launch", capture if warm else launch),
    ):
        wp.synchronize_device(gpu.DEVICE)
        begin = perf_counter_ns()
        result = gpu.workload(
            samples,
            case["draws"],
            prefix=case["prefix"],
            first=case["first"],
            rows=ROWS,
            paths=PATHS,
            algorithm_mode=mode,
        )
        wp.synchronize_device(gpu.DEVICE)
        total = perf_counter_ns() - begin
    if warm:
        result["preheap"] = np.concatenate(preheap)
    arrays = {k: v for k, v in result.items() if isinstance(v, np.ndarray)}
    metadata = {k: v for k, v in result.items() if k not in arrays}
    return arrays, dict(
        total=total,
        receipts=receipts,
        metadata=metadata,
        after=timing._input_digest(samples),
    )


def _verify(case, arrays, metadata):
    draws = case["draws"]
    expected = dict(
        draws=draws,
        first=case["first"],
        prefix=case["prefix"],
        rows=ROWS,
        paths=PATHS,
        chunks=60 * ceil(draws / ROWS),
        indices=sum(COUNTS) * draws,
        workspace_bytes=260_771_328,
        inference=False,
        rank_bound=None,
        rank_bracket=None,
        rank_sensitive=None,
    )
    if metadata != expected or any(
        type(metadata[k]) is not type(v) for k, v in expected.items()
    ):
        raise ValueError("Scoring metadata mismatch")
    shape = (7, 4, 32)
    shapes = dict(
        summary=(7, 7, 32, 5),
        signed=shape,
        percentile=(*shape, 2),
        distances=(*shape, 2),
        limits=shape,
        outside=shape,
        collapsed=shape,
        constant=(7, 7, 32),
        sparse=(7, 7, 32),
        small=(7,),
    )
    if draws == 257:
        shapes["preheap"] = (257, 896)
    if arrays.keys() != shapes.keys():
        raise ValueError("Missing or extra arrays")
    for name, x in arrays.items():
        dtype = (
            bool
            if name in ("outside", "collapsed", "constant", "sparse", "small")
            else np.float64
        )
        if (
            x.dtype != dtype
            or x.shape != shapes[name]
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid {name}")
    inactive = np.zeros(shape, bool)
    if case["table"] == "sparse":
        inactive[:, 0, ZERO] = True
        inactive[:, 1:] = True
        inactive[:, 1:, SHIFT] = False
    summary = arrays["summary"][:, [0, 4, 5, 6]]
    if (
        not np.array_equal((summary[..., 1:3] == 0).all(-1), inactive)
        or arrays["small"].any()
        or arrays["signed"][0, 0].any()
        or not np.array_equal(inactive, arrays["collapsed"])
        or arrays["percentile"][inactive].any()
        or arrays["signed"][inactive].any()
    ):
        raise ValueError("Unexpected support or point")
    return {
        name: hashlib.sha256(x.tobytes()).hexdigest()
        for name, x in arrays.items()
    }


def _record(path, case, mode, inputs, samples, start):
    _guard(start)
    path.with_suffix(".attempt").write_text(json.dumps([case, mode, inputs]))
    arrays, record = _call(case, mode, samples)
    np.savez(path.with_suffix(".npz"), **arrays)
    path.with_suffix(".json").write_text(json.dumps(record, allow_nan=False))
    _guard(start)


def _series(folder, start=None):
    """Reopen and verify each completed call before permitting the next."""
    series = {f"{t}-{m}": [] for t in TABLES for m in MODES}
    files = set()
    for case in _plan():
        samples = _samples(case["table"], case["start"], case["prefix"])
        inputs = timing._input_digest(samples)
        paired = None
        for mode in case["order"]:
            path = folder / f"{case['k']}-{mode}"
            files.update(
                path.with_suffix(s) for s in (".attempt", ".json", ".npz")
            )
            if start is not None:
                print(case, mode, flush=True)
                _record(path, case, mode, inputs, samples, start)
            attempt = json.loads(path.with_suffix(".attempt").read_text())
            record = json.loads(path.with_suffix(".json").read_text())
            with np.load(path.with_suffix(".npz")) as data:
                output = _verify(case, dict(data), record["metadata"])
            if (
                attempt != [case, mode, inputs]
                or record["after"] != inputs
                or (paired is not None and output != paired)
            ):
                raise ValueError("Replay mismatch")
            paired = output
            total = record["total"]
            tiles = _tiles(case, mode, record["receipts"], total)
            if case["draws"] != 257:
                series[f"{case['table']}-{mode}"].append(
                    dict(
                        k=case["k"],
                        draws=case["draws"],
                        total=total,
                        tiles=tiles,
                    )
                )
        del samples
    if start is None:
        files.add(folder / "complete")
    if set(folder.iterdir()) != files:
        raise ValueError("Incomplete or unexpected ledger")
    return series


def _measure(folder):
    start = perf_counter()
    if os.environ.get("G5_REQUIRE_CUDA") != "1":
        raise RuntimeError("Require CUDA")
    folder.mkdir()
    wp.init()
    wp.set_device(gpu.DEVICE)
    _guard(start)
    _series(folder, start)
    _guard(start)
    (folder / "complete").touch(exist_ok=False)


def _replay(folder):
    if not (folder / "complete").is_file():
        raise ValueError("Unfinished run")
    return {
        key: dict(rows=rows, **_predict(rows))
        for key, rows in _series(folder).items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.measure:
        _measure(args.folder)
    else:
        print(json.dumps(_replay(args.folder), allow_nan=False, indent=2))
