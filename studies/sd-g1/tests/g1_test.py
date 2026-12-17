"""Explicit opt-in only, with no CPU fallback."""

import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import particula
import pytest


@pytest.mark.slow
@pytest.mark.performance
@pytest.mark.cuda
@pytest.mark.skipif(
    os.environ.get("G1_RUN") != "yes", reason="explicit study only"
)
def test_g1():
    """Run host controls, device controls and the bounded comparison."""
    import warp as wp
    from comparison import compare
    from controls import BACKENDS, controls, emit, matching_checks, resources

    assert Path(particula.__file__).resolve().parent == Path.cwd() / "particula"
    start = perf_counter()
    wp.init()
    gpu = wp.get_device("cuda:0")
    assert gpu.is_cuda
    wp.set_mempool_enabled(gpu, False)
    emit(
        init=perf_counter() - start,
        host=platform.platform(),
        python=sys.version,
        numpy=np.__version__,
        warp=wp.__version__,
        package=Path(particula.__file__).relative_to(Path.cwd()).as_posix(),
        cpu=platform.processor() or platform.machine(),
        gpu=gpu.name,
    )
    resources(10)
    matching_checks()
    for device in BACKENDS:
        controls(device)
    resources(10)
    if os.environ.get("G1_CONTROLS_ONLY") == "no":
        compare(start)
