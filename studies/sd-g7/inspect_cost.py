"""Locate expensive calls in the private Brownian window on a pinned host."""

import cProfile
import pstats
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import particula
import replay
import warp as wp
from replay import cuda, window

ARMS = [(w, p) for w in (1, 2, 4) for p in (32, 64)]


def setup():
    """Require the checkout and the measured CUDA device."""
    if (
        Path(particula.__file__).resolve()
        != Path.cwd() / "particula/__init__.py"
    ):
        raise RuntimeError("wrong package")
    wp.init()
    gpu = cuda._device()
    wp.set_mempool_enabled(gpu, False)
    print(gpu, gpu.name, "free bytes", gpu.free_memory)
    if 514 * 2**20 >= min(4 * 2**30, gpu.free_memory // 2):
        raise MemoryError("insufficient device reserve")


def path(backend, weight, passes, index):
    """Initialize, advance one box and detach both inspection snapshots."""
    current = replay.initial(backend, weight, passes, index)
    for _ in range(passes):
        current = window._advance((current,))[0].window
        if current.time in (20, 40):
            current.snapshot()
    if current.time != 40:
        raise RuntimeError("incomplete window")


def measured(fn, totals, name):
    """Count elapsed time including callees."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        start = perf_counter()
        result = fn(*args, **kwargs)
        totals[name] += perf_counter() - start
        return result

    return wrapper


def profile(backend):
    """Aggregate inclusive calls, retaining nested costs for diagnosis."""
    for w, p in ARMS:
        path(backend, w, p, 1024)
    totals = Counter()
    calls = [
        (window.sd, "_preflight"),
        (window, "_get_brownian_transport"),
        (window.brown, "_bounds"),
        (window.sd, "_admit"),
        (window._Window, "_digest"),
        (window, "_numpy_pass"),
        (cuda, "_cuda_pass"),
        (cuda, "_readback"),
        (wp, "launch"),
        (wp, "synchronize_device"),
    ]
    with ExitStack() as stack:
        for module, name in calls:
            original = getattr(module, name)
            stack.enter_context(
                patch.object(module, name, measured(original, totals, name))
            )
        start = perf_counter()
        for w, p in ARMS:
            path(backend, w, p, 1025)
        totals["all"] = perf_counter() - start
    print(backend, "seconds (nested)", dict(totals), flush=True)
    profiler = cProfile.Profile()
    profiler.runcall(path, backend, 1, 64, 1025)
    stats = pstats.Stats(profiler).strip_dirs()
    stats.sort_stats("cumulative").print_stats(24)
    stats.sort_stats("tottime").print_stats(15)


if __name__ == "__main__":
    setup()
    for device in ("cuda:0", "numpy"):
        profile(device)
