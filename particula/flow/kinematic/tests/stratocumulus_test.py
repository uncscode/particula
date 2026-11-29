"""Independent hydrostatic, streamfunction, and direct device checks."""

import numpy as np
import pytest
import warp as wp
from particula.flow.kinematic.stratocumulus import StratocumulusEddy
from particula.flow.profiles import VocalsProfile
from scipy.integrate import quad, solve_ivp


def test_profile_against_hydrostatic_ode():
    """Integrate dp/dz independently using the paper-era SI constants."""
    z = np.array([0, 175, 750, 1211, 1500.0])
    rd, rv, theta, vapor = 8.3144621 / 0.02897, 8.3144621 / 0.018, 289.0, 0.0075

    def tendency(_, pressure):
        temperature = theta * (pressure / 1e5) ** (rd / 1005)
        density = pressure / (temperature * (rd + rv * vapor))
        return -9.81 * density * (1 + vapor)

    solution = solve_ivp(
        tendency,
        (0, 1500),
        [101500.0],
        t_eval=z,
        dense_output=True,
        rtol=2e-13,
        atol=1e-10,
    )
    profile = VocalsProfile()
    temperature, pressure, water = profile.sample(z)
    np.testing.assert_allclose(pressure, solution.y[0], rtol=4e-12)
    np.testing.assert_allclose(
        temperature, theta * (solution.y[0] / 1e5) ** (rd / 1005)
    )
    np.testing.assert_array_equal(water, vapor)
    expected = quad(
        lambda h: -tendency(h, solution.sol(h)[0]) / (9.81 * (1 + vapor)),
        175.0,
        1211.0,
    )[0]
    np.testing.assert_allclose(
        profile.column_mass(175, 1211), expected, rtol=4e-12
    )
    assert profile.column_mass(123.0, 123.0) == 0
    dh = 1e-8
    np.testing.assert_allclose(
        profile.column_mass(0, dh) / dh, profile.density(0), rtol=1e-12
    )


@pytest.mark.parametrize("device", ["cpu", "warp:cpu", "cuda:0"])
def test_point_wind_and_discrete_face_difference(device):
    """Compare analytical wind and staggered momentum to independent oracles."""
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("requires an NVIDIA CUDA device")
    eddy = StratocumulusEddy()
    x = np.array([0.0, 375.0, 1500.0, -1125.0, 251.0, 48.0])
    z = np.array([0.0, 750.0, 1500.0, 750.0, 880.0, 1500.0])
    points = np.column_stack((x, np.ones_like(x), z))
    actual = eddy.velocity(points, -7.0, device=device)
    # Numerical density anchors above use an independent hydrostatic IVP.
    np.testing.assert_allclose(
        actual[0], [0.6 / 1.20399613, 0.0, 0.0], atol=3e-9
    )
    np.testing.assert_allclose(
        actual[1], [0.0, 0.0, 1.2 / 1.12978227], atol=3e-9
    )
    np.testing.assert_allclose(actual[3], actual[1], atol=2e-15)
    np.testing.assert_array_equal(actual[[0, 2, 5], 2], 0.0)
    np.testing.assert_array_equal(actual[:, 1], 0.0)

    # Finite differences across staggered neighboring corners give the
    # face-averaged m/s multiplied by dry-air density. Dividing by the sinc
    # factors recovers the analytical point derivative for this sine wave.
    h = 2.5
    psi = eddy.streamfunction
    idx = 4
    east = -(psi(x[idx], z[idx] + h) - psi(x[idx], z[idx] - h)) / (2 * h)
    up = (psi(x[idx] + h, z[idx]) - psi(x[idx] - h, z[idx])) / (2 * h)
    expected = np.array([east / np.sinc(h / 1500), up / np.sinc(2 * h / 1500)])
    np.testing.assert_allclose(
        actual[idx, [0, 2]] * eddy.profile.density(z[idx]),
        expected,
        rtol=2e-13,
    )
    assert eddy.velocity(np.empty((0, 3)), 0, device=device).shape == (0, 3)


def test_eddy_streamfunction_controls_and_rejections():
    """Test steady mass conservation, circulation reversal and invalid inputs."""
    eddy = StratocumulusEddy()
    x = np.array([[-45.0, 0.0, 367.0, 1500.0]])
    z = np.array([[0.0], [500.0], [1500.0]])
    psi = eddy.streamfunction(x, z)
    np.testing.assert_array_equal(psi[[0, -1]], 0.0)
    np.testing.assert_allclose(eddy.streamfunction(x + 1500, z), psi)
    points = np.array([[301.0, 102.0, 545.0]])
    np.testing.assert_array_equal(
        StratocumulusEddy(nominal_speed=0.0).velocity(points, 1.0),
        np.zeros_like(points),
    )
    np.testing.assert_array_equal(
        StratocumulusEddy(nominal_speed=-0.6).velocity(points, 91.0),
        -eddy.velocity(points, 0),
    )
    for bad in ([1, 2, 3], [[0, 0, 1501]], [[0, float("nan"), 0]]):
        with pytest.raises(ValueError):
            eddy.velocity(bad, 0)
    with pytest.raises(ValueError):
        eddy.velocity(points, float("inf"))
    with pytest.raises(ValueError):
        StratocumulusEddy(depth=0)
    with pytest.raises(ValueError):
        VocalsProfile(surface_pressure=-1)
    with pytest.raises(ValueError):
        eddy.profile.column_mass(5, 1)
