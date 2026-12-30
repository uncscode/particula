"""Weak electric drift in synthetic, perfectly absorbing chamber films."""

import numpy as np
from numpy.testing import assert_allclose
from particula.dynamics.properties.wall_loss_coefficient import (
    _absorbing_face_velocities,
    _curved_film_speed,
)
from particula.dynamics.wall_loss import (
    CoupledCylindricalWallLossStrategy,
    CoupledRectangularWallLossStrategy,
    CoupledSphericalWallLossStrategy,
)

# Prescribe the velocities at the film boundary to separate geometry from
# particle transport. Eddy rate (s⁻¹) and D (m²/s) give u=2 sqrt(k_e D)/pi.
_EDDY = np.pi**2 / 4
_U = 2.0**-16  # m/s


def test_signed_weak_drift_splits_the_faces():
    """Resolve the signed split and shared enhancement of opposite faces.

    Particula contributors (2026), Electric drift through a vertical wall pair
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/guide/processes/wall-loss.md#electric-drift-through-a-vertical-wall-pair

    Subtract the two constant-flux solutions for synthetic drifts ±v.
    The high minus low speed equals v and their ratio is exp(v/u).
    Subtracting two O(u) speeds costs up to 2e4 in relative precision
    here. The ratio and sum need only a few binary64 rounding units.
    For p=v/u the mean divided by u is (p/2)coth(p/2). At |p| ≤ 2e-4
    the first omitted term, -p⁴/720, has magnitude below 2.3e-18.
    """
    speed = _U * np.array([1, 3, 2, 4])
    pe = np.array([-9e-5, 5e-5, 1.1e-4, -2e-4])
    drift = speed * pe
    low, high = _absorbing_face_velocities(speed, drift)
    assert_allclose(high - low, drift, rtol=1e-11)
    assert_allclose(high / low, np.exp(pe), rtol=2e-15)
    assert_allclose(low + high, 2 * speed * (1 + pe**2 / 12), rtol=2e-15)


def test_angular_fourth_moment_of_weak_drift():
    """Isolate curvature beyond the quadratic increase in mean speed.

    Particula contributors (2026), Electric drift on curved walls
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/guide/processes/wall-loss.md#electric-drift-on-curved-walls

    For synthetic p=v/u, expand (p/2)coth(p/2) and average each power
    of the normal projection. The 2j-th moments are 1/(2j+1) on a sphere
    and binomial(2j,j)/4**j on a circular side. H(2p)-4H(p)+3 for
    H=mean speed/u cancels the constant and quadratic terms. At 2p=1/4
    the omitted p¹² term is below 4e-17. Allow 3e-15 absolute rounding
    after subtraction, well below the roughly 1e-6 fourth-order signal.
    """
    p = 1 / 8
    powers = np.arange(4, 12, 2)
    coefficients = 1 / np.array([-720, 30240, -1209600, 47900160])
    for cylinder, second, moments in (
        (False, 1 / 3, [1 / 5, 1 / 7, 1 / 9, 1 / 11]),
        (True, 1 / 2, [3 / 8, 5 / 16, 35 / 128, 63 / 256]),
    ):
        speed = np.array([_U, 3 * _U])
        mean = (
            _curved_film_speed(speed, speed * [p, -2 * p], cylinder=cylinder)
            / speed
        )
        terms = coefficients * moments
        expected = 1 + second * p**2 / 12 + terms @ (p**powers)
        assert_allclose(mean[0], expected, rtol=2e-15)
        fourth = terms @ ((2 * p) ** powers - 4 * p**powers)
        assert_allclose(mean[1] - 4 * mean[0] + 3, fourth, rtol=0, atol=3e-15)


def test_rectangular_field_excess_uses_only_the_normal_spacing():
    """Vary the transverse dimensions while measuring the field increment.

    Particula contributors (2026), Electric drift through a vertical wall pair
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/guide/processes/wall-loss.md#electric-drift-through-a-vertical-wall-pair

    With synthetic p=v/u, the two absorbing faces add an excess speed
    2u(p²/12-p⁴/720+p⁶/30240) above neutral. Only the normal spacing
    converts this to s⁻¹. At |p|=1/16 the omitted term is below 4e-16
    in units of u. Subtracting total rates amplifies roundoff by up to
    3e4, so allow 3e-11 relative error in the excess.
    """
    p = 1 / 16
    speed = np.full(2, _U)
    for axis, dimensions in (("x", (2, 3, 1)), ("y", (4, 5, 2))):
        model = CoupledRectangularWallLossStrategy(
            _EDDY, dimensions, field_axis=axis, wall_electric_field=1
        )
        rate = model._integrate_films(
            speed**2, speed * np.log(3), speed, speed * [0, -p]
        )
        spacing = 2 if axis == "x" else 5
        excess = 2 * _U * (p**2 / 12 - p**4 / 720 + p**6 / 30240) / spacing
        # At settling/u = ln(3), opposite cap speeds sum to 2u ln(3).
        length, width, height = dimensions
        neutral = 2 * _U * (1 / length + 1 / width + np.log(3) / height)
        assert_allclose(rate[0], neutral, rtol=2e-15)
        assert_allclose(rate[1] - rate[0], excess, rtol=3e-11)


def test_spherical_settling_and_field_have_a_mixed_term():
    """Separate the nonlinear interaction of two perpendicular velocities.

    Particula contributors (2026), Electric drift on curved walls
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/guide/processes/wall-loss.md#electric-drift-on-curved-walls

    Give each synthetic velocity magnitude pu. In units of u the spherical
    mean of (x/2)coth(x/2) at normal speed xu has series coefficients
    divided by n+1 at order n, from integrating cosⁿ over a hemisphere.
    Both velocities together multiply each term by 2**(n/2). Subtract
    both single effects and restore neutral once. The p² term cancels.
    The p¹⁰ term is below 6e-17. Allow 3e-15 for cancellation of four
    order-one means while resolving the negative p⁴ interaction.
    """
    model = CoupledSphericalWallLossStrategy(
        _EDDY, 0.75, field_axis="x", wall_electric_field=1
    )
    p = 1 / 8
    speed = np.full(4, _U)
    settling = _U * np.array([0, p, 0, p])
    drift = _U * np.array([0, 0, -p, -p])
    rate = model._integrate_films(speed**2, settling, speed, drift)
    mean = rate * 0.75 / (3 * _U)
    single = 1 + p**2 / 36 - p**4 / 3600 + p**6 / 211680 - p**8 / 10886400
    assert_allclose(mean[:3], [1, single, single], rtol=2e-15)
    mixed = mean[3] - mean[2] - mean[1] + mean[0]
    expected = -2 * p**4 / 3600 + 6 * p**6 / 211680 - 14 * p**8 / 10886400
    assert_allclose(mixed, expected, rtol=0, atol=3e-15)


def test_cylindrical_field_excess_is_independent_of_cap_loss():
    """Change settling and height without changing the electric side flux.

    Particula contributors (2026), Electric drift on curved walls
    https://github.com/uncscode/particula/blob/56bc9b858b56065d76dd801661acaa744dc6c691/docs/guide/processes/wall-loss.md#electric-drift-on-curved-walls

    On a synthetic upright cylinder, averaging the p², p⁴ and p⁶ terms
    of (p/2)coth(p/2) around the side multiplies them by 1/2, 3/8 and
    5/16. Multiply by 2u/R for the rate increment. At |p|=1/16 the
    remainder is below 6e-17 in units of 2u/R. Allow 5e-11 relative
    error after subtracting rates up to 3e4 times larger.
    """
    p = 1 / 16
    speed = np.full(2, _U)
    for height, settling in ((0.5, np.log(3)), (3.0, 0.0)):
        model = CoupledCylindricalWallLossStrategy(
            _EDDY, 1.5, height, field_axis="y", wall_electric_field=1
        )
        rate = model._integrate_films(
            speed**2, speed * settling, speed, speed * [0, p]
        )
        caps = 2 * _U * (np.log(3) if settling else 1) / height
        assert_allclose(rate[0], 2 * _U / 1.5 + caps, rtol=2e-15)
        excess = 2 * _U / 1.5 * (p**2 / 24 - p**4 / 1920 + p**6 / 96768)
        assert_allclose(rate[1] - rate[0], excess, rtol=5e-11)
