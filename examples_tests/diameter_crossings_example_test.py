"""Verify the two synthetic crossing pathways and the reported SI rates."""

import runpy
from pathlib import Path

import numpy as np

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "docs/studies/examples/particle-processes/coagulation/diameter_crossings.py"
)


def test_single_product_in_each_pathway():
    """Tie each process count to its physical size history and air exposure."""
    report = runpy.run_path(str(SOURCE))["run_example"]()
    for name, channel in (("growth", 0), ("merger", 1)):
        result = report[name]
        times = np.asarray(result["time_s"])
        sizes = np.asarray(result["largest_nm"])
        crossed = (sizes[:-1] < 5.0) & (sizes[1:] >= 5.0)
        expected = np.zeros((len(crossed), 2), dtype=int)
        expected[:, channel] = crossed
        expected_step = 2 if name == "growth" else 0
        np.testing.assert_array_equal(np.flatnonzero(crossed), [expected_step])
        np.testing.assert_array_equal(result["counts"], expected)
        np.testing.assert_allclose(
            result["rates"], expected / (1e-15 * np.diff(times)[:, None])
        )

    np.testing.assert_allclose(
        report["merger"]["largest_nm"][-1], 4 * np.cbrt(2)
    )
    assert np.all(np.diff(report["growth"]["largest_nm"]) > 0)


def test_one_cubic_metre_merger_controls():
    """Condition on an applied pair to verify both 1 m³, 1 s merger controls."""
    from particula.dynamics import BrownianCoagulationStrategy, Coagulation
    from particula.execution.crossings import DiameterCrossings

    make_box = runpy.run_path(str(SOURCE))["make_box"]
    merger = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    for first_nm, expected in ((4.0, 1), (6.0, 0)):
        box = make_box([first_nm, 4.0], 0.0)
        box.particles.volume[:] = 1.0
        # This seed selects the rare pair in the first second of a 1 m³ box.
        # It conditions on a collision for the counting test.
        with (merger | DiameterCrossings(5e-9)).prepare(
            box, device="cpu", time_step=1.0, root_seed=12694068
        ) as sim:
            start = sim.crossing_observation()
            sim.step()
            assert np.count_nonzero(sim.snapshot().particles.population) == 1
            interval = sim.crossing_observation().interval_since(start)
            np.testing.assert_array_equal(interval.counts, [[0, expected]])
            np.testing.assert_array_equal(interval.rates, [[0.0, expected]])
