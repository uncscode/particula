"""Analytic controls for a unit beam and prescribed diffuse skies."""

from math import exp, pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose
from studies.sunlight.high_altitude.sky import (
    integrate_sky,
    rotate_stokes,
    sky_grid,
)


def test_angular_moments():
    """Integrate a quadratic with two non-axisymmetric harmonics."""
    mu, phi, omega = sky_grid(2, 8)
    assert_allclose(phi[0], np.arange(8) * pi / 4)
    assert_allclose(mu[:, 0], [0.5 - sqrt(3) / 6, 0.5 + sqrt(3) / 6])
    assert_allclose(omega, pi / 8)
    sky = 1 + mu**2 + 0.4 * np.cos(phi) + 0.2 * np.sin(2 * phi)
    result = integrate_sky(sky, zenith_deg=93, albedo=0.3)
    assert result.direct_normal == result.direct_horizontal == 0
    assert_allclose(result.diffuse_scalar, 8 * pi / 3, rtol=1e-14)
    assert_allclose(result.diffuse_horizontal, 1.5 * pi, rtol=1e-14)
    assert_allclose(result.upward_scalar, 0.9 * pi, rtol=1e-14)


def test_isotropic_and_direct():
    """Check both hemispheres and a separate vertical pencil beam."""
    result = integrate_sky(np.ones((7, 13)), zenith_deg=0, albedo=1)
    beam = exp(-0.1)
    assert_allclose(result.direct_normal, beam, rtol=1e-14)
    assert_allclose(result.direct_horizontal, beam, rtol=1e-14)
    assert_allclose(result.full_scalar, 4 * pi + 3 * beam, rtol=1e-14)


def test_oblique_beam():
    """Project only the horizontal term before Lambertian reflection."""
    path = sqrt(6491**2 - 0.75 * 6371**2) - 6371 / 2
    beam = exp(-0.1 * path / 120)
    result = integrate_sky(np.zeros((1, 4)), zenith_deg=60, albedo=0.3)
    assert_allclose(result.direct_horizontal, beam / 2, rtol=1e-14)
    assert_allclose(result.full_scalar, 1.3 * beam, rtol=1e-14)


def test_horizon_and_dark():
    """Distinguish tangent transmission, occultation and source off."""
    sky = np.ones((3, 8))
    before, tangent, after = [
        integrate_sky(sky, zenith_deg=z, albedo=0)
        for z in (89.999999, 90, 90.000001)
    ]
    expected = exp(-0.1 * sqrt(6491**2 - 6371**2) / 120)
    assert_allclose(tangent.direct_normal, expected, rtol=1e-14)
    assert expected < before.direct_normal < expected + 1e-7
    assert before.direct_horizontal > tangent.direct_horizontal == 0
    assert after.direct_normal == after.upward_scalar == 0
    assert_allclose(after.full_scalar, 2 * pi, rtol=1e-14)
    dark = integrate_sky(0 * sky, zenith_deg=87, albedo=0.3, lit=False)
    assert dark.full_scalar == dark.direct_horizontal == 0
    with pytest.raises(ValueError):
        integrate_sky(sky, zenith_deg=99, albedo=0, lit=False)


def test_basis_rotation():
    """Two different local bases describe the same linear polarization."""
    local = np.array([[5, 3, 0, -4], [5, 0, 3, -4]])
    original = local.copy()
    angles = np.array([0, pi / 4])
    aligned = rotate_stokes(local, angles)
    assert_allclose(aligned, [local[0], local[0]], atol=1e-15)
    assert_allclose(rotate_stokes(aligned, -angles), local, atol=1e-15)
    assert_allclose(rotate_stokes(local[0], pi / 4), [5, 0, -3, -4], atol=1e-15)
    assert_allclose(rotate_stokes(local[0], pi / 2), [5, -3, 0, -4], atol=1e-15)
    np.testing.assert_array_equal(local, original)


def test_polarized_sky():
    """Verify angular rotation against electric field projections."""
    mu, phi, _ = sky_grid(6, 16)
    x, y = np.cos(phi), np.sin(phi)
    local = np.stack((x * x + y * y, x * x - y * y, 2 * x * y, 0 * mu), axis=-1)
    aligned = rotate_stokes(local, phi)
    assert_allclose(aligned[..., 1], 1, atol=1e-15)
    assert_allclose(aligned[..., 2:], 0, atol=1e-15)
    for field in (local, aligned):
        result = integrate_sky(field[..., 0], zenith_deg=99, albedo=0)
        assert_allclose(result.full_scalar, 2 * pi, rtol=1e-14)


@pytest.mark.parametrize(
    "field",
    [
        [1, 0.6, 0.8, 0.1],
        [-1, 0, 0, 0],
        [0, 1e-300, 0, 0],
        [1e-200, 0, 0, -2e-200],
        [1, 0, np.nan, 0],
        [1, 0, 0],
    ],
)
def test_invalid_stokes(field):
    """Enforce the polarization bound per ray, including V."""
    with pytest.raises(ValueError):
        rotate_stokes(field, 0)


@pytest.mark.parametrize("angle", [np.inf, [0], [0, 0, 0]])
def test_invalid_angles(angle):
    """Reject ambiguous or nonfinite rotation angles."""
    with pytest.raises(ValueError):
        rotate_stokes(np.zeros((2, 4)), angle)


@pytest.mark.parametrize(
    ("sky", "zenith", "albedo"),
    [
        (np.ones(4), 90, 0),
        ([[1, 2]], 90, 0),
        ([[1, -1, 1]], 90, 0),
        ([[1, np.nan, 2]], 90, 0),
        ([[1, 2, 3]], -1, 0),
        ([[1, 2, 3]], 90, 1.1),
        ([[1, 2, 3]], np.nan, 0),
        ([[1, 2, 3]], 181, 0),
        ([[1, 2, 3]], 90, -0.1),
    ],
)
def test_invalid_sky(sky, zenith, albedo):
    """Fail closed for malformed grids, missing values and invalid geometry."""
    with pytest.raises(ValueError):
        integrate_sky(sky, zenith_deg=zenith, albedo=albedo)


def test_unusable_samples():
    """Masked or complex rays must not silently become real observations."""
    for sky in (np.ma.masked_all((2, 3)), np.ones((2, 3), dtype=complex)):
        with pytest.raises(TypeError):
            integrate_sky(sky, zenith_deg=0, albedo=0)


def test_single_bad_ray():
    """A bright neighbor cannot hide polarization in a dark ray."""
    with pytest.raises(ValueError):
        rotate_stokes([[1, 0, 0, 0], [0, 0, 1e-30, 0]], 0)


def test_nested_masks():
    """Sequence conversion must not silently expose missing samples."""
    row = np.ma.array([1, 2, 33], mask=[0, 0, 1])
    with pytest.raises(TypeError):
        integrate_sky([row], zenith_deg=99, albedo=0)
    with pytest.raises(TypeError):
        rotate_stokes(([1, 0, 0, np.ma.masked],), 0)
