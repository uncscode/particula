"""Particle settling, deposition and dispersion controls for the cloud eddy."""

import numpy as np
from scripts.docs_examples import import_study


def test_settling_and_dispersion():
    """Compare terminal speeds, resolved deposition, and free-space variance."""
    example = import_study("cloud-particle-settling")
    report = example.simulate("cpu", n=64)
    np.testing.assert_allclose(
        report["control_variance_m2"],
        report["expected_variance_m2"],
        rtol=5 * np.sqrt(2 / 2047),
    )
    marker, small, large = report["velocity_m_s"]
    assert marker == 0 < small < large
    still, mixed = report["runs"]
    assert still["deposited_fraction"][-1] == [0, 0, 1]
    final = mixed["deposited_fraction"][-1]
    assert 0 < final[0] < final[2] <= 1
    for case in (still, mixed):
        assert np.all(np.diff(case["deposited_fraction"], axis=0) >= 0)
