"""Explicit opt-in only, with no CPU fallback."""

import os
import platform
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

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
    _native_transaction()
    for device in BACKENDS:
        controls(device)
    resources(10)
    if os.environ.get("G1_CONTROLS_ONLY") == "no":
        compare(start)


def _native_transaction():
    """Reject an unsafe bound without losing the second material or a draw."""
    from controls import emit, same
    from individuals import Observed, native
    from matched import MASS, box, sd

    source = box([1, 1], 2e-13)
    original = source.copy()
    rng = Observed(np.random.PCG64(12))
    checkpoint = rng.bit_generator.state
    with pytest.raises(ValueError, match="unsafe native trial bound"):
        native(source, 1e6, rng)
    same(source, original)
    assert rng.bit_generator.state == checkpoint

    # Force a late rejection after a real draw and merge.
    with (
        patch.object(
            sd, "_check_conservation", side_effect=ArithmeticError("planted")
        ),
        pytest.raises(ArithmeticError, match="planted"),
    ):
        native(source, 97.0, rng)
    same(source, original)
    assert rng.bit_generator.state == checkpoint

    # One trial at K h / V near 0.997. The fixed seed accepts.
    info = native(source, 97.0, rng)
    assert info["trials"] == info["accepted"] == 1
    assert rng.bit_generator.state != checkpoint
    active = source.population[0] == 1
    np.testing.assert_array_equal(source.masses[0, active], [[MASS, MASS]])
    np.testing.assert_array_equal(source.masses[0, ~active], [[0.0, 0.0]])
    emit(native_rollback=True, additive_tags=True)
