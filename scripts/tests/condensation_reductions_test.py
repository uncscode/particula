"""Check the benchmark's production preparation and terminal parity."""

import pytest

wp = pytest.importorskip("warp")


@pytest.mark.parametrize(
    "boxes,slots,expected",
    [
        (1, 511, "serial"),
        (1, 512, "chunked"),
        (8, 639, "serial"),
        (8, 640, "chunked"),
    ],
)
def test_auto_prepares_expected_reduction(boxes, slots, expected):
    """Run the ordinary public entry point and inspect the frozen work choice."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    from scripts.gpu_studies.condensation_reductions import initial_state

    aerosol, process = initial_state(slots, boxes)
    with process.prepare(
        aerosol, time_step=0.2 / 32, device="cuda:0"
    ) as simulation:
        simulation.capture()
        simulation.run(1)
        checkpoint = simulation.checkpoint()
        assert checkpoint.processes[0].values["reduction"] == expected
        work = simulation._bindings["condensation"].prepared.parallel_reductions
        assert (work is not None) == (expected == "chunked")
