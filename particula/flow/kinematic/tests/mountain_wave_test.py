"""Sinusoidal mountain-wave boundary, propagation and attenuation controls."""

import numpy as np
import pytest
from particula.flow.kinematic.mountain_wave import MountainWave


@pytest.mark.parametrize("wavelength", [3000.0, 12000.0])
def test_lower_boundary_and_period(wavelength):
    """The lower boundary moves tangent to the linearized sinusoidal ridge."""
    wave = MountainWave(10, 0.01, wavelength, 20)
    x = np.linspace(-wavelength, wavelength, 13)
    xyz = np.column_stack((x, x * 0, x * 0))
    sampled = wave.velocity(xyz)
    slope = -20 * 2 * np.pi / wavelength * np.sin(2 * np.pi * x / wavelength)
    np.testing.assert_allclose(sampled[:, 2], 10 * slope, atol=1e-15)
    np.testing.assert_array_equal(sampled[:, 1], 0)
    xyz[:, 0] += wavelength
    np.testing.assert_allclose(wave.velocity(xyz), sampled, atol=2e-15)
    np.testing.assert_array_equal(
        MountainWave(10, 0.01, wavelength, 0).velocity(xyz),
        np.tile([10.0, 0.0, 0.0], (len(x), 1)),
    )


def test_propagating_and_evanescent_limits():
    """A propagating wave repeats after 2π/m and an evanescent mode falls by e."""
    for wavelength in [3000.0, 12000.0]:
        wave = MountainWave(10.0, 0.01, wavelength, 30.0)
        m = np.sqrt(abs((0.01 / 10.0) ** 2 - (2 * np.pi / wavelength) ** 2))
        decay = wave.vertical_wavenumber_squared < 0
        heights = np.array([0, 1 / m if decay else 2 * np.pi / m])
        wind = wave.velocity(
            np.column_stack((np.full(2, wavelength / 4), [0, 0], heights))
        )
        np.testing.assert_allclose(
            wind[1, 2] / wind[0, 2], np.exp(-1) if decay else 1.0, rtol=3e-15
        )
    critical = MountainWave(10.0, 0.01, 2 * np.pi * 10 / 0.01, 15)
    np.testing.assert_allclose(
        critical.velocity([[700, 0, 0], [700, 0, 400]])[1],
        critical.velocity([[700, 0, 0]])[0],
        atol=2e-8,
    )


@pytest.mark.parametrize("device", ["warp:cpu", "cuda:0"])
def test_direct_device_velocity(device):
    """Both vertical regimes and empty batches agree with the NumPy path."""
    import warp as wp

    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    for wavelength in [3000, 12000]:
        wave = MountainWave(10, 0.01, wavelength, 20)
        xyz = np.array([[-200, 10, 112], [123, 2, 0], [8900, 0, 1500]])
        wind = wave.velocity(xyz, device=device)
        np.testing.assert_allclose(
            wind, wave.velocity(xyz), atol=2e-15, rtol=1e-14
        )
        assert wave.velocity(np.empty((0, 3)), device=device).shape == (0, 3)
