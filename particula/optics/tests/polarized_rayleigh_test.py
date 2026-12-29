"""Independent radiance and flux checks for overhead Rayleigh transport."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula import optics


@pytest.mark.parametrize(
    ("iprt_zenith", "intensity", "q"),
    [
        (180, 0.0600442, 0.0),
        (150, 0.0597138, -0.00736404),
        (135, 0.0607100, -0.0170911),
        (100, 0.0865316, -0.0651778),
    ],
)
def test_iprt_a1(iprt_zenith, intensity, q):
    """Match IPOL at the top for depol=0, SZA=0, SAA=VAA=65 degrees."""
    # https://www.libradtran.org/iprt/lib/exe/fetch.php?media=intercomparisons%3Aphase_a%3Aa1%3Aiprt_case_a1_ipol.dat
    # IPRT looks into the scene. Reverse the sightline for propagation.
    # Q uses the same meridian plane. The opposite U convention maps 0 to 0.
    result = optics.solve_polarized_rayleigh(0.5, 180 - iprt_zenith)
    assert isinstance(result, optics.PolarizedRayleighResult)
    assert_allclose(result.stokes[:2], [intensity, q], rtol=0, atol=1e-7)
    assert_allclose(result.stokes[2:], 0, rtol=0, atol=0)
    if iprt_zenith == 180:
        assert result.stokes[1] == 0


def test_angular_convergence():
    """Resolve both coupled components under quadrature refinement."""
    values = np.array(
        [
            optics.solve_polarized_rayleigh(0.5, 45, streams=n).stokes[:2]
            for n in (4, 8, 16, 32)
        ]
    )
    changes = abs(np.diff(values, axis=0))
    assert np.all(changes[1:] < changes[:-1])
    assert np.all(changes[-1] < 1e-8)
    assert_allclose(values[-1], [0.0607100, -0.0170911], rtol=0, atol=1e-5)


@pytest.mark.parametrize("angle", [0.0, 45.0, 75.0])
def test_thin_limit(angle):
    """Recover dipole scattering per unit slant optical depth."""
    depth = 1e-9
    mu = np.cos(np.deg2rad(angle))
    result = optics.solve_polarized_rayleigh(depth, angle)
    # Parallel and perpendicular analyzer intensities scale as cos² and 1.
    expected = 3 / (16 * np.pi) * np.array([1 + mu**2, mu**2 - 1])
    assert_allclose(result.stokes[:2] * mu / depth, expected, rtol=1e-8, atol=0)
    assert_allclose(result.reflectance / depth, 0.5, rtol=1e-8, atol=0)
    assert_allclose(result.transmittance, 1 - depth / 2, rtol=0, atol=1e-15)


def test_black_ground_in_vacuum():
    """Only the unscattered beam reaches the lower boundary."""
    result = optics.solve_polarized_rayleigh(0, 30)
    assert not result.stokes.any()
    assert result.reflectance == 0
    assert result.transmittance == 1


@pytest.mark.parametrize(
    ("depth", "angle", "streams"),
    [(0.5, 45, 2), (0.5, 0, 16), (2, 80, 32), (100, 89.99, 32)],
)
def test_conservative_layer(depth, angle, streams):
    """Check flux closure and nonnegative orthogonal analyzer intensities."""
    result = optics.solve_polarized_rayleigh(depth, angle, streams=streams)
    assert result.stokes[0] >= abs(result.stokes[1])
    assert 0 < result.reflectance < 1
    assert np.exp(-depth) < result.transmittance < 1
    assert_allclose(
        result.reflectance + result.transmittance, 1, rtol=0, atol=1e-9
    )


def test_integrated_radiance():
    """Integrate requested top rays with a finer, independent angular grid."""
    x, w = np.polynomial.legendre.leggauss(32)
    mu = (1 + x) / 2
    intensity = [
        optics.solve_polarized_rayleigh(0.5, angle).stokes[0]
        for angle in np.rad2deg(np.arccos(mu))
    ]
    reflected = 2 * np.pi * np.dot(w / 2 * mu, intensity)
    result = optics.solve_polarized_rayleigh(0.5, 45)
    assert_allclose(reflected, result.reflectance, rtol=0, atol=2e-8)
    assert_allclose(reflected + result.transmittance, 1, rtol=0, atol=2e-8)


@pytest.mark.parametrize(
    "invalid",
    [-1, np.nan, np.inf, 101, 10**400, True, 1j, [1], np.timedelta64(5, "s")],
)
def test_invalid_geometry(invalid):
    """Reject nonphysical optical depths and outgoing angles."""
    with pytest.raises(ValueError, match="optical_depth"):
        optics.solve_polarized_rayleigh(invalid, 45)
    with pytest.raises(ValueError, match="view_zenith_deg"):
        optics.solve_polarized_rayleigh(0.5, invalid)


@pytest.mark.parametrize("angle", [90, np.float16(90), 89.999])
def test_grazing_ray(angle):
    """Exclude the horizon and paths outside the numerical domain."""
    with pytest.raises(ValueError, match="view_zenith_deg"):
        optics.solve_polarized_rayleigh(0.5, angle)


@pytest.mark.parametrize("streams", [1, 33, 4.0, True, np.timedelta64(4, "s")])
def test_invalid_streams(streams):
    """Require a supported integer quadrature order."""
    with pytest.raises(ValueError, match="streams"):
        optics.solve_polarized_rayleigh(0.5, 45, streams=streams)
