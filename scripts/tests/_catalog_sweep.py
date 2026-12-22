"""Run independent CPU chemistry cases with bounded process parallelism."""

import multiprocessing
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial


def _run(case, *, check, catalog, directory):
    # A worker handles one case at a time. Never share a writable lock file.
    path = directory / f"{os.getpid()}.lock"
    try:
        check(catalog, path, case)
    except Exception as exc:
        exc.add_note(f"Catalog case {case!r}")
        raise


def _serial_coverage():
    """Keep the work visible to local tracers without child coverage."""
    if "coverage" not in sys.modules:
        return False
    from coverage import Coverage

    active = Coverage.current()
    return active is not None and "multiprocessing" not in active.get_option(
        "run:concurrency"
    )


def run_sweep(check, catalog, directory, cases):
    """Join every case and propagate worker assertions to the parent test."""
    run = partial(_run, check=check, catalog=catalog, directory=directory)
    # Under -O only pytest's rewritten assertions in the parent are reliable.
    if not __debug__ or _serial_coverage():
        for case in cases:
            run(case)
        return
    # Spawn clean interpreters even if the parent already loaded Warp.
    with ProcessPoolExecutor(
        max_workers=4,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=warnings.simplefilter,
        initargs=("error",),
    ) as pool:
        list(pool.map(run, cases, chunksize=4))
