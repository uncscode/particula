"""Single-use pilot and scoring worker. Invoke through bounded.py only."""

import json
import math
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time

import controls
import numpy as np
import particula
import warp as wp
from inference import CANDIDATES, REF, fields, score, sizes, stats
from paths import cuda, finite


def emit(**value):
    """Write a bounded journal record to the supervising process."""
    line = json.dumps(value, allow_nan=False, default=lambda x: x.item())
    if len(line) > 16 * 1024 and "trajectory" in value:
        raise ArithmeticError("trajectory too large")
    print("G2", line, flush=True)


def quote(maxima, r, n):
    """Hard wall request for the complete ordered campaign and analysis."""
    return math.ceil(
        120 + 1.5 * (r * maxima[REF] + n * sum(maxima[k] for k in CANDIDATES))
    )


def run(stage, r, n):
    """Log IDs before work, without disclosing any pilot endpoint means."""
    if stage not in ("pilot", "score"):
        raise ValueError("unknown stage")
    pilot = stage == "pilot"
    rows, maxima = {}, {}
    for key in (REF, *CANDIDATES):
        paths = []
        longest = 0.0
        for idx in range(r if key == REF else n):
            start = perf_counter()
            cpu = process_time()
            emit(begin=idx, arm=key)
            rng = np.random.default_rng(
                [0x47324201, 1 if pilot else 2, *key, idx]
            )
            args = (8192, 8, 1e13, 40.0, rng)
            try:
                x, work = finite(*args) if key == REF else cuda(*args, *key)
                fields(x[None], check_spread=False)
                paths.append(x)
                if pilot:
                    emit(activity=True, arm=key, completed=idx)
                else:
                    emit(
                        trajectory=idx,
                        arm=key,
                        x=x.tolist(),
                        work=work,
                        cpu=process_time() - cpu,
                        wall=perf_counter() - start,
                    )
            except BaseException as exc:
                emit(failed=idx, arm=key, reason=type(exc).__name__)
                raise
            longest = max(longest, perf_counter() - start)
        rows[key] = np.array(paths)
        spread = stats(fields(rows[key]))[1]
        maxima[key] = longest
        emit(arm=key, paths=len(paths), longest=longest, sd=spread.tolist())
    if pilot:
        r, n = sizes(rows)
        emit(
            pilot_complete=True,
            reference=r,
            candidate=n,
            quote=quote(maxima, r, n) if r and n else None,
        )
    else:
        emit(score_complete=True, analysis=score(rows))


def manufacture():
    """Exercise the full bootstrap without using any candidate paths."""
    from inference import BASE, LIVE, resample

    rng = np.random.default_rng(0x47324106)
    center = BASE.copy()
    center[:3] *= [0.7, 0.9, 1.4]
    center[3:] = 0.25
    center[~LIVE[: len(BASE)]] = 0
    # Synthetic estimator coordinates, not physically correlated trajectories.
    rows = {
        k: center
        * (
            1
            + rng.uniform(
                -0.001, 0.001, (1024 if k == REF else 256, 2, len(BASE))
            )
        )
        for k in (REF, *CANDIDATES)
    }
    trial = {k: v[:32] for k, v in rows.items()}
    if sizes(trial) != (1024, 256):
        raise AssertionError("pilot rule")
    for column in (0, 19):
        wrong = {k: v.copy() for k, v in trial.items()}
        wrong[REF][:, :, column] = 1.0
        try:
            sizes(wrong)
        except ArithmeticError:
            continue
        raise AssertionError("flat or structural error admitted")
    x = np.arange(12 * 2 * 3, dtype=float).reshape(12, 2, 3)
    expected = x[np.random.default_rng(24).integers(0, 12, (64, 12))].mean(
        axis=1
    )
    np.testing.assert_allclose(resample(x, np.random.default_rng(24)), expected)
    clean = score(rows, root=0x47324107)
    if not clean["inside"]:
        raise AssertionError("synthetic null")
    rows[4, 64][:, :, 0] *= 1.04
    rows[1, 32][:, :, 3] *= 0.5
    bad = score(rows, root=0x47324107)
    if (
        bad["inside"]
        or min(bad["worst"]["(4, 64)"], bad["worst"]["(1, 32)"]) <= 1
    ):
        raise AssertionError("synthetic shifts missed")
    emit(
        dry=True,
        null_passed=True,
        shifts_rejected=True,
        critical=clean["critical"],
    )


def main():
    """Use actual hardware for the warm-up, outside pilot price samples."""
    stage = sys.argv[1]
    if (
        not __debug__
        or Path(particula.__file__).resolve().parent != Path.cwd() / "particula"
    ):
        raise RuntimeError("wrong interpreter or package")
    wp.init()
    gpu = wp.get_device("cuda:0")
    if not gpu.is_cuda:
        raise RuntimeError("CUDA required")
    wp.set_mempool_enabled(gpu, False)
    controls.resources(8192)
    emit(gpu=gpu.name, warp=wp.__version__, numpy=np.__version__, stage=stage)
    start = perf_counter()
    cuda(6144, 3, 8e12, 2.0, np.random.default_rng(0x47324102), 3, 8)
    emit(warmup=perf_counter() - start)
    if stage == "dry":
        manufacture()
    else:
        run(stage, int(sys.argv[2]), int(sys.argv[3]))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 4 * 2**20:
        raise MemoryError("host memory")
    emit(complete=True, peak_KiB=peak, cpu=process_time())


if __name__ == "__main__":
    main()
