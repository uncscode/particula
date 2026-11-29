"""Compare the squall-line branches to the pinned GATE case."""

from pathlib import Path

import numpy as np
from particula.flow.kinematic.kid_squall import KidSquallLine


def test_compiled_squall_and_branch_velocity():
    """Verify the complete section and the sense of all three circulations."""
    field = KidSquallLine()
    data = Path(__file__).parent / "data" / "squall_corners.csv"
    _, x, z, expected = np.loadtxt(data, delimiter=",", skiprows=1).T
    np.testing.assert_allclose(
        field.streamfunction(x, z, 0), expected, atol=5e-10, rtol=3e-14
    )
    xyz = np.array(
        [[40000.0, 0, 5500], [120000.0, 0, 2500], [120000.0, 0, 6500]]
    )
    wind = field.velocity(xyz, 0)
    # Center a finite difference of the original primitive, whose horizontal
    # factor is a sine with the source half-width of 10 or 40 km.
    shifted = xyz[:, 0] + 375.0
    left = field.streamfunction(shifted - 750, xyz[:, 2], 0)
    right = field.streamfunction(shifted, xyz[:, 2], 0)
    widths = np.array([10000.0, 40000.0, 40000.0])
    source_w = (
        (right - left)
        / (750 * np.sinc(375 / (2 * widths)))
        / field.profile.density(xyz[:, 2])
    )
    np.testing.assert_allclose(wind[:, 2], source_w)
    np.testing.assert_allclose(
        wind[:, 2], [9.05804798, -1.26891812, 1.45821596], rtol=1e-8
    )
    np.testing.assert_array_equal(wind, field.velocity(xyz, field.duration))


def test_direct_squall_wind_cpu():
    """Direct Warp samples include the density gradient and the GATE offset."""
    _check_device("warp:cpu")


def test_direct_squall_wind_cuda():
    """Run the same numerical reference on an actual NVIDIA device."""
    import pytest
    import warp as wp

    if not wp.is_cuda_available():
        pytest.skip("NVIDIA CUDA unavailable")
    _check_device("cuda:0")


def _check_device(device):
    field = KidSquallLine()
    xyz = np.random.default_rng(34).uniform(size=(80, 3)) * [
        field.width,
        1,
        field.depth,
    ]
    xyz[:3] = [[40000, 0, 5000], [120000, 0, 2500], [120000, 0, 6500]]
    np.testing.assert_allclose(
        field.velocity(xyz, 1, device=device),
        field.velocity(xyz, 1),
        atol=2e-13,
    )
