"""One bounded CUDA timing evaluation. See timing.md before use."""

import json
import platform
import resource
import sys
from math import ceil
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import metrics_gpu as metrics
import numpy as np
import precision
import precision_gpu
import scipy
import scoring_gpu as gpu
import timing_budget as plan
import validate_cuda as validation
import warp as wp
from pilot import LEVELS
from validate_cuda import _log

DEVICE = metrics.DEVICE


def _guard(start):
    data = validation._guard(start)
    ram = Path("/proc/meminfo").read_text().split("MemAvailable:")[1]
    if int(ram.split()[0]) < 12 * 2**20 or data["free_bytes"] < 2**31:
        raise MemoryError("Resource pressure")
    return dict(**data, peak_host_kib=resource.getrusage(0).ru_maxrss)


def _tickets(i):
    rng = np.random.Generator(np.random.PCG64([plan.WET, i]))
    return [(rng.exponential(), rng.random()) for _ in range(3)]


def _observe(paths, rows):
    slots = np.zeros((len(paths), 4, 4))
    gases, gross = np.empty((len(paths), 2)), np.empty((len(paths), 2))
    for i, path in enumerate(paths):
        frame = path.frames[-1]
        for j, (tags, film) in enumerate(
            zip(frame.tags, frame.film_kg, strict=True)
        ):
            slots[i, j] = (1, *tags, film)
        gases[i] = frame.gas_kg_m3
        gross[i] = frame.uptake_kg, frame.release_kg
    values = metrics.observe(slots, gases, gross)
    for path, row, actual in zip(paths, rows, values, strict=True):
        for name, value in zip(metrics.METRICS, actual, strict=True):
            expected = row["metrics"][name]
            limit = 5e-14 * abs(expected)
            if name == "gain":
                limit = 2e-36
            elif name in ("number", "mixed") or name.startswith(
                ("count_", "joint_")
            ):
                limit = 0
            if not abs(value - expected) <= limit:
                raise ArithmeticError(
                    f"Observer mismatch {path.path_id} {name}"
                )
    return values


def _means(values):
    # Reuse the device reduction for variable-length batches, including
    # the single control. Duplicate that row only for the unused SD.
    x = values if len(values) > 1 else np.repeat(values, 2, axis=0)
    data = wp.array(x, dtype=wp.float64, device=DEVICE)
    out = wp.full((3, 32), value=np.nan, dtype=wp.float64, device=DEVICE)
    wp.launch(precision_gpu._reduce, 32, [data, out], device=DEVICE)
    wp.synchronize_device(DEVICE)
    result = out.numpy()
    if not np.isfinite(result).all():
        raise ArithmeticError("Missing batch reduction")
    return result[0]


def _reference(stream, start, size, rep, offset, ids):
    folder = Path(stream.name).parent / str(ids[0])
    folder.mkdir()
    control = size == 1
    for level in LEVELS:
        wp.synchronize_device(DEVICE)
        before = perf_counter()
        key = [size, rep, offset, level, ids[0], len(ids)]
        _log(stream, wet_attempt=key, memory=_guard(start))
        if level == "base":
            tickets = (
                [validation.CONTROL] if control else [_tickets(i) for i in ids]
            )
        journal = folder / (level + ".jsonl")
        with journal.open("x") as log:
            paths, rows = validation._dispatch(
                log, level, ids, tickets, control, start
            )
            observe_start = perf_counter()
            values = _observe(paths, rows)
            wp.synchronize_device(DEVICE)
            observed = perf_counter() - observe_start
            _log(log, observed=values, observe_s=observed)
            if level == "base":
                base, original = rows, values
                quarter = precision.quarters(metrics.METRICS, _means(values))
            for left, right in zip(base, rows, strict=True):
                if left["path_id"] != right["path_id"]:
                    raise ArithmeticError("Broken path pairing")
                check = precision.compare(left, right)
                _log(log, comparison=check)
                precision.check_comparison(check)
            ratios = abs(_means(values - original)) / quarter
            _log(log, ratios=ratios)
            if not np.all(ratios <= 1):
                raise ArithmeticError("Quarter allowance exceeded")
            if control and (
                values[0, 0] != 4 or not (values[0, 6:8] > 0).all()
            ):
                raise ArithmeticError("Invalid growth control")
        wp.synchronize_device(DEVICE)
        _log(stream, wet=dict(key=key, total=perf_counter() - before))

    return original[:, 0].tolist()


def _samples(n, first):
    """Build deterministic dyadic timing data, never physical paths."""
    samples = []
    for group, label in enumerate(gpu.GROUPS):
        count = n if group == 0 else 128
        ids = np.arange(first, first + count, dtype=np.int64)
        first += count
        x = np.empty((count, 4, 32))
        # Vary row, variant and metric. Exact binary fractions let a
        # short period independently predict all device point summaries.
        for variant in range(4):
            for j in range(32):
                x[:, variant, j] = (
                    (ids * (2 * j + 1 + 64 * variant) + 17 * variant + j) % 256
                    + 1
                ) / 512
        samples.append(
            gpu.Sample(
                label,
                gpu.CELL if group else gpu.REFERENCE,
                ids,
                np.tile(ids, (4, 1)),
                np.ones((4, count), dtype=bool),
                x,
            )
        )
    return samples


def _verify(samples, result, draws, first, tiles):
    counts = [len(s.manifest) for s in samples]
    expected = dict(
        draws=draws,
        first=first,
        prefix=plan.RESAMPLE,
        paths=plan.PATHS,
        rows=plan.ROWS,
        indices=sum(counts) * draws,
        chunks=ceil(draws / plan.ROWS)
        * sum(ceil(n / plan.PATHS) for n in counts),
        workspace_bytes=gpu.workspace_bytes(
            counts, plan.ROWS, plan.PATHS, 1201
        ),
        inference=False,
        rank_bound=None,
        rank_bracket=None,
        rank_sensitive=None,
    )
    if (
        any(result[k] != v for k, v in expected.items())
        or len(tiles) != ceil(draws / plan.ROWS)
        or result["signed"].shape != (7, 4, 32)
        or result["percentile"].shape != (7, 4, 32, 2)
        or result["small"].any()
        or result["collapsed"].any()
        or (result["signed"][0, 0] != 0).any()
        or any(
            not np.isfinite(x).all()
            for x in result.values()
            if isinstance(x, np.ndarray)
        )
    ):
        raise ArithmeticError("Incomplete scoring workload")
    for i, sample in enumerate(samples):
        period = sample.values[:256]
        x = np.concatenate((period, period[:, 1:] - period[:, :1]), axis=1)
        full, tail = divmod(counts[i], 256)
        total = x.sum(0) * full + x[:tail].sum(0)
        summary = result["summary"][i]
        if not (
            np.array_equal(summary[..., 0], total / counts[i])
            and np.array_equal(summary[..., 1], x.min(0))
            and np.array_equal(summary[..., 2], x.max(0))
        ):
            raise ArithmeticError("Wrong synthetic summary")


def _score(stream, start, n, draws, rep, path, first):
    key = [n, draws, rep, path, first]
    _log(stream, score_attempt=key, memory=_guard(start))
    samples = _samples(n, path)
    times = []
    check = gpu._check

    def stamp(stages, expected):
        check(stages, expected)
        # Existing synchronized checks after points and every retain.
        if expected[3] or expected[6]:
            times.append(perf_counter())

    _guard(start)
    wp.synchronize_device(DEVICE)
    before = perf_counter()
    with patch.object(gpu, "_check", stamp):
        result = gpu.workload(
            samples,
            draws,
            prefix=plan.RESAMPLE,
            first=first,
            rows=plan.ROWS,
            paths=plan.PATHS,
        )
    wp.synchronize_device(DEVICE)
    finish = perf_counter()
    tiles = np.diff(times).tolist()
    _log(stream, returned=key, result=result, tile_s=tiles)
    _verify(samples, result, draws, first, tiles)
    del samples, result
    wp.synchronize_device(DEVICE)
    _log(
        stream,
        score=dict(
            key=key,
            total=perf_counter() - before,
            tiles=tiles,
            setup=times[0] - before,
            finish=finish - times[-1],
            workload=finish - before,
        ),
    )


def run(stream, start):
    """Reject any partial matrix, with no substitutions or retries."""
    _log(
        stream,
        memory=_guard(start),
        device=DEVICE,
        name=wp.get_device(DEVICE).name,
        pool=wp.is_mempool_enabled(DEVICE),
        versions=[
            platform.python_version(),
            np.__version__,
            scipy.__version__,
            wp.__version__,
        ],
        levels=LEVELS,
        wet_prefix=plan.WET,
        fixture=plan.FIXTURE,
        resample=plan.RESAMPLE,
        reference=list(plan.reference()),
        scoring=list(plan.scoring()),
    )
    mix = set()
    for item in plan.reference():
        counts = _reference(stream, start, *item)
        if item[0] == 32:
            mix.update(counts)
    if not {1, 2} <= mix:
        raise ArithmeticError("Missing one- or two-survivor workload")
    for item in plan.scoring():
        _score(stream, start, *item)
    _log(stream, memory=_guard(start), completed=perf_counter() - start)


def _seconds(value):
    """Exclude JSON booleans even where True would equal one second."""
    return type(value) in (int, float) and 0 < value < float("inf")


def _check_metadata(result, n):
    """Verify the recorded short-run layout and diagnostic flags."""
    workspace = gpu.workspace_bytes(
        [n] + [128] * 6, plan.ROWS, plan.PATHS, 1201
    )
    if (
        result.get("rows") != plan.ROWS
        or result.get("paths") != plan.PATHS
        or result.get("workspace_bytes") != workspace
        or result.get("inference") is not False
        or any(
            result.get(k, False) is not None
            for k in ("rank_bound", "rank_bracket", "rank_sensitive")
        )
    ):
        raise ValueError("Inconsistent scoring metadata")
    for name, shape in (("small", (7,)), ("collapsed", (7, 4, 32))):
        flags = np.asarray(result.get(name))
        if flags.shape != shape or flags.dtype != bool or flags.any():
            raise ValueError(f"Invalid scoring flags: {name}")


def _check_time(row, result, key):
    """Cross-check independent counters and synchronized subdivisions."""
    n, draws, _, _, first = key
    _check_metadata(result, n)
    if not all(
        _seconds(t)
        for t in (row["setup"], row["finish"], row["workload"], *row["tiles"])
    ):
        raise ValueError("Invalid scoring time")
    chunks = (ceil(n / plan.PATHS) + 6) * ceil(draws / plan.ROWS)
    accounted = row["setup"] + sum(row["tiles"]) + row["finish"]
    if (
        result.get("chunks") != chunks
        or result.get("indices") != draws * (n + 6 * 128)
        or result.get("prefix") != plan.RESAMPLE
        or result.get("draws") != draws
        or result.get("first") != first
        or not _seconds(row["total"])
        or not 0 < row["workload"] <= row["total"]
        or not 0 < row["setup"] < row["workload"]
        or not 0 < row["finish"] < row["workload"]
        or not abs(accounted - row["workload"]) <= 1e-8
    ):
        raise ValueError("Inconsistent scoring counters or times")


def report(path, elapsed, admission):
    """Summarize only a completed, ordered evaluation."""
    with path.open() as stream:
        records = [json.loads(line) for line in stream]
    if (
        len(records) < 2
        or not _seconds(records[-1].get("completed"))
        or any("failure" in r for r in records)
        or not _seconds(elapsed)
        or not _seconds(admission)
        or not 0 < elapsed - admission < elapsed < 300
        or not 0 < records[-1]["completed"] <= elapsed - admission
    ):
        raise ValueError("Incomplete evaluation")
    header, *body = records[:-1]
    expected = dict(
        device=DEVICE,
        name="NVIDIA GeForce RTX 5060",
        wet_prefix=plan.WET,
        fixture=plan.FIXTURE,
        resample=plan.RESAMPLE,
        reference=list(plan.reference()),
        scoring=list(plan.scoring()),
        levels=LEVELS,
    )
    if any(
        header.get(k) != v for k, v in json.loads(json.dumps(expected)).items()
    ):
        raise ValueError("Missing or inconsistent timing manifest")
    lines = iter(body)
    wet, score = [], []
    for _ in plan.reference():
        for _level in LEVELS:
            attempt, result = next(lines, {}), next(lines, {})
            if (
                "wet" not in result
                or not _seconds(result["wet"].get("total"))
                or attempt.get("wet_attempt") != result["wet"]["key"]
            ):
                raise ValueError("Unmatched wet attempt")
            wet.append(result["wet"])
    for key in plan.scoring():
        attempt, returned, result = (
            next(lines, {}),
            next(lines, {}),
            next(lines, {}),
        )
        if (
            attempt.get("score_attempt") != list(key)
            or returned.get("returned") != list(key)
            or "score" not in result
            or returned.get("tile_s") != result["score"]["tiles"]
            or not all(map(_seconds, returned["tile_s"]))
        ):
            raise ValueError("Unmatched scoring attempt")
        _check_time(result["score"], returned.get("result", {}), key)
        score.append(result["score"])
    if next(lines, None) is not None:
        raise ValueError("Extra timing records")
    # The process timer encloses all calls. Their inner stages overlap
    # those totals, and admission precedes the process timer.
    if sum(r["total"] for r in wet + score) > records[-1]["completed"]:
        raise ValueError("Timed calls exceed completed duration")
    return plan.budget(wet, score, elapsed, admission)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 4):
        raise SystemExit("Expected DIRECTORY [ELAPSED ADMISSION]")
    directory = Path(sys.argv[1])
    if len(sys.argv) == 4:
        print(
            json.dumps(
                report(
                    directory / "run.jsonl",
                    float(sys.argv[2]),
                    float(sys.argv[3]),
                ),
                indent=2,
            )
        )
    else:
        directory.mkdir()
        started = perf_counter()
        with (directory / "run.jsonl").open("x") as output:
            try:
                run(output, started)
            except Exception as error:
                _log(
                    output,
                    failure=repr(error),
                    elapsed=perf_counter() - started,
                )
                raise
