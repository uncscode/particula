"""Short correctness gates for the opt-in grouped benchmark."""

import numpy as np
import pytest
from scripts.coagulation_validation import grouped_benchmark as bench


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("name", ["Brownian", "hard_sphere"])
def test_grouped_replay(name, dense):
    """Freeze the event law, terminal wait and empty-box stream in CI."""
    data = bench.fixture(7, dense)
    route = next(r for r in bench.routes() if r.name == name)
    reference, _, meta = bench.trial(
        data, route, "reference", "numpy", probe=True
    )
    assert reference["events"] == (3 if dense else 0)
    assert reference["loss"] == (24 if dense else 0)
    assert reference["counters"] == ([7, 0] if dense else [1, 0])
    assert reference["tail_number"] > 0
    for mode in bench.MODES:
        output, _, measured = bench.trial(
            data, route, mode, "numpy", probe=True
        )
        bench.compare(reference, output)
        np.testing.assert_allclose(
            measured["rate_s_inv"], meta["rate_s_inv"], rtol=bench.RTOL, atol=0
        )
        profile = bench._profile_numpy(data, route, mode, reference)
        assert profile["pairs_per_race"][0] == 28
    assert all(box.rng[1] == 0 for box in data.boxes)


@pytest.mark.parametrize(
    "field", ["events", "counters", "number", "tail_number", "tail_kg"]
)
def test_drift_blocks_comparison(field):
    """Reject altered work and small absolute errors in the dry mass tail."""
    reference = dict(
        events=3,
        counters=[7, 0],
        number=[1.0, 2.0],
        tail_number=8.0,
        tail_kg=1e-18,
    )
    altered = reference.copy()
    altered[field] = np.asarray(reference[field]) * 1.001
    with pytest.raises(AssertionError):
        bench.compare(reference, altered)


def test_failed_conservation():
    """Catch inventory changes even when the same stream is replayed."""
    data = bench.fixture(7, True)
    route = next(r for r in bench.routes() if r.name == "Brownian")
    _, advance, read, _ = bench._numpy(data, route, "reference")
    advance()
    result = read()
    result.boxes[0].weight[0] *= 1.01
    with pytest.raises(AssertionError):
        bench.observe(data, result, 3)


@pytest.mark.warp
@pytest.mark.parametrize("backend", ["cpu", "cuda:0"])
def test_device_replay(backend):
    """Check downloaded wide charged results against the NumPy reference."""
    wp = pytest.importorskip("warp")
    if backend == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    data = bench.fixture(257, True)
    route = next(r for r in bench.routes() if r.name == "hard_sphere")
    reference, _, meta = bench.trial(
        data, route, "reference", "numpy", probe=True
    )
    assert reference["events"] == 3
    for mode in bench.MODES:
        output, _, measured = bench.trial(
            data, route, mode, backend, probe=True
        )
        bench.compare(reference, output)
        np.testing.assert_allclose(
            measured["rate_s_inv"], meta["rate_s_inv"], rtol=bench.RTOL, atol=0
        )
        assert measured["planned_workspace_bytes"] > 0
        assert measured["ledger_bytes_each_way"] > 0
