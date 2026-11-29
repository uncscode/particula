"""Reference checks against compiled routines in the pinned KiD-A release."""

from pathlib import Path

import numpy as np
import pytest
from particula.flow.kinematic.kid import (
    HawaiianCumulus,
    KidColumn,
    KidStratocumulus,
)


@pytest.mark.parametrize("field", [HawaiianCumulus(), KidStratocumulus()])
def test_compiled_reference_sections(field):
    """Check mass streamfunction at source vertices across the domain."""
    data = Path(__file__).parent / "data" / f"{field.name}_corners.csv"
    values = np.loadtxt(data, delimiter=",", skiprows=1)
    for time in np.unique(values[:, 0]):
        _, x, z, expected = values[values[:, 0] == time].T
        np.testing.assert_allclose(
            field.streamfunction(x, z, time), expected, rtol=2e-14, atol=2e-11
        )


def test_hawaiian_stages_and_interpolation():
    """The center-level vertical mass flux follows the source 1, 8, 2 stages."""
    field = HawaiianCumulus()
    positions = np.array([[4500, 0, 1700], [5400, 0, 1700], [4500, 0, 2750]])
    for t, peak in [(0, 1), (900, 1), (1500, 8), (2400, 2), (3600, 2)]:
        speed = field.velocity(positions, t)
        np.testing.assert_allclose(
            speed[:, 2] * field.profile.density(positions[:, 2]),
            [peak, 0, 0],
            atol=1e-10,
        )
    np.testing.assert_allclose(
        field.velocity(positions, 1350),
        (field.velocity(positions, 1300) + field.velocity(positions, 1400)) / 2,
    )
    assert field.velocity(np.empty((0, 3)), 0).shape == (0, 3)
    with pytest.raises(ValueError, match="time"):
        field.velocity(positions, 3601)


def test_workshop_column_and_eddy_startup():
    """Compare the column displacement to the integral of its nominal pulse."""
    for peak in [2, 3]:
        column = KidColumn(peak)
        history = column.history()
        np.testing.assert_allclose(
            history.velocity([0, 300, 600, 1800]), [0, peak, 0, 0]
        )
        np.testing.assert_allclose(
            history.displacement(3600), 1200 * peak / np.pi, rtol=3e-6
        )
        assert column.profile.column_mass(0, 3000) == pytest.approx(3000)
    xyz = np.array([[375, 0, 750], [1875, 0, 750]])
    field = KidStratocumulus(1)
    for t, expected in [(0, 0), (600, 0), (900, 0.5), (1200, 1), (10800, 1)]:
        np.testing.assert_allclose(
            field.velocity(xyz, t)[:, 2] * field.profile.density(750), expected
        )
    with pytest.raises(ValueError, match="peak speed"):
        KidColumn(-1)


def test_initialized_profile_and_integrated_density():
    """The initialized atmospheric columns and their dry-air integrals agree."""
    profile = HawaiianCumulus().profile
    z, t, p, vapor, rho = profile.table.T
    np.testing.assert_allclose(profile.sample(z), [t, p, vapor])
    np.testing.assert_allclose(profile.density(z), rho)
    assert profile.column_mass(z[3], z[17]) == pytest.approx(
        np.trapezoid(rho[3:18], z[3:18])
    )
    with pytest.raises(ValueError, match="inverted"):
        profile.column_mass(1000, 500)


@pytest.mark.parametrize("device", ["warp:cpu", "cuda:0"])
@pytest.mark.parametrize("field", [HawaiianCumulus(), KidStratocumulus()])
def test_direct_kid_device(field, device):
    """Check direct Warp wind evaluation at source levels and arbitrary heights."""
    import warp as wp

    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("NVIDIA CUDA unavailable")
    xyz = np.random.default_rng(10).uniform(size=(60, 3)) * [
        field.width,
        1,
        field.depth,
    ]
    xyz[:2] = [[0, 0, 0], [field.width, 0, field.depth]]
    np.testing.assert_allclose(
        field.velocity(xyz, 1340, device=device),
        field.velocity(xyz, 1340),
        atol=1e-12,
    )
