"""Independent birth rates in additive volume coordinates."""

import math

import numpy as np
import pytest
from particula.dynamics.coagulation import coagulation_rate
from scipy.special import betainc


def test_constant_radius_density_birth_rate():
    """Resolve the constant-kernel convolution without radius quadrature.

    Shima et al. (2009), Appendix B, Eq. (26), https://doi.org/10.1002/qj.441.
    With v = r³, synthetic uniform dN/dr = A gives dN/dv = A v^(-2/3)/3.
    Convolving two such densities, multiplying by K/2 for unordered pairs
    and converting back gives K A² r Beta(1/3, 1/3)/6 in m⁻⁴ s⁻¹ before
    truncation. Exclude both tails where a parent has v < r_min³.
    """
    radius = np.linspace(1e-9, 200e-9, 65)
    density = 2e15  # m⁻⁴
    kernel = 3e-15  # m³/s
    gain = coagulation_rate.get_coagulation_gain_rate_continuous(
        radius, np.full_like(radius, density), np.full((65, 65), kernel)
    )

    beta = math.gamma(1 / 3) ** 2 / math.gamma(2 / 3)
    cutoff = np.minimum((radius[0] / radius) ** 3, 0.5)
    fraction = np.where(cutoff < 0.5, 1 - 2 * betainc(1 / 3, 1 / 3, cutoff), 0)
    expected = kernel * density**2 * radius * beta / 6 * fraction
    # In t = 2^(1/3) r_small/r, f=(1-t³/2)^(-2/3) >= 1.
    # Truncation shortens the interval while preserving this bound.
    # max f'' = f''(1) < 23, so relative trapezoid error <= 23/(12 n²).
    np.testing.assert_allclose(gain, expected, rtol=23 / (12 * 64**2), atol=0)


def test_uniform_volume_density_yields_bin_integrated_births():
    """Recover the constant volume-density convolution on unequal bins.

    Shima et al. (2009), Appendix B, Eq. (26), https://doi.org/10.1002/qj.441.
    With dN/d(r³) = B, both parent volumes must be at least the minimum,
    leaving a convolution of B² (r³ − 2 r_min³) above threshold.
    Multiply by K/2 and 3 r² dr for births per bin [m⁻³ s⁻¹].
    """
    radius = 1e-9 * np.array([1, 30, 50, 90, 120, 205, 260, 300])
    # Midpoint cells end at the first and last represented radii.
    width = 1e-9 * np.array([14.5, 24.5, 30, 35, 57.5, 70, 47.5, 20])
    density = 1e28  # m⁻³ of air per m³ of cubed radius
    kernel = 4e-16  # m³/s
    counts = 3 * density * radius**2 * width
    gain = coagulation_rate.get_coagulation_gain_rate_discrete(
        radius, counts, np.full((8, 8), kernel)
    )

    available = np.maximum(radius**3 - 2 * radius[0] ** 3, 0)
    # Integrating 9 K B² r² x² in smaller radius x adds the exact
    # trapezoid excess 9 K B² r² (interval length)³ / (6 n²).
    length = np.maximum(radius / 2 ** (1 / 3) - radius[0], 0)
    expected = (
        1.5
        * kernel
        * density**2
        * radius**2
        * width
        * (available + length**3 / (radius.size - 1) ** 2)
    )
    np.testing.assert_allclose(gain, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
def test_equal_minimum_parents_define_birth_threshold(kind):
    """Only products strictly above the equal-parent limit have support."""
    minimum = 23e-9
    threshold = minimum * 2 ** (1 / 3)
    radius = np.array(
        [minimum, 25e-9, threshold, np.nextafter(threshold, np.inf)]
    )
    kernel = np.ones((4, 4))
    if kind == "discrete":
        # Unit density even in the one-ulp final interval.
        widths = (radius[[1, 2, 3, 3]] - radius[[0, 0, 1, 2]]) / 2
        gain = coagulation_rate.get_coagulation_gain_rate_discrete(
            radius, widths, kernel
        )
    else:
        gain = coagulation_rate.get_coagulation_gain_rate_continuous(
            radius, np.ones(4), kernel
        )
    np.testing.assert_array_equal(gain[:3], 0)
    assert gain[3] > 0


def test_gain_weights_across_separate_fine_intervals():
    """Integrate x² with known trapezoid errors across two tight clusters."""
    product = 57 * 2 ** (1 / 3)
    radius = np.array([1, 14, 16, 19, 30, 32, 35, product])
    # With n(r) = r² and K = 1 the Jacobian cancels the partner density.
    # The uniform samples at 17 and 33 each fall inside a cluster. Replace
    # them by the original nodes, retaining the full outer interval [1, 57].
    mesh = np.array([1, 9, 14, 16, 19, 25, 30, 32, 35, 41, 49, 57])
    integral = (57**3 - 1) / 3 + np.sum(np.diff(mesh) ** 3) / 6
    gain = coagulation_rate.get_coagulation_gain_rate_continuous(
        radius, radius**2, np.ones((8, 8))
    )
    np.testing.assert_allclose(
        gain[-1], product**2 * integral, rtol=1e-13, atol=0
    )


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
@pytest.mark.parametrize("scale", [4, 0.25], ids=["mixed", "all-outside"])
def test_cross_mode_upper_flux(kind, scale):
    """Integrate two parent densities directly over x³ + y³ ≤ 1.

    Measure radii in units of the upper cutoff. The smaller parent has
    x = a(1+t), the larger y = 1-depth + depth*s. On the unit square
    the unordered cross-event density is 16(1-t)³ s³. These truncated
    cubics are represented exactly by the spline with knots at the two
    inner edges. The populations have unit integral and only unlike
    parents collide, at unit kernel. The total event rate is one.
    """
    # Integrate first over the admissible fraction of the large mode.
    # This reference needs neither a spline nor a product-radius Jacobian.
    points, weights = np.polynomial.legendre.leggauss(16)
    t = (points[:, None] + 1) / 2
    a = 1 / 128  # Binary fractions keep even the finest nodes distinct.
    x = a * (1 + t)
    depth = scale * a**3
    lower = 1 - depth
    limit = np.maximum((np.cbrt(1 - x**3) - lower) / depth, 0)
    s = limit * (points + 1) / 2
    y = lower + depth * s
    jacobian = limit / 4
    events = np.outer(weights, weights) * jacobian * 16 * (1 - t) ** 3 * s**3
    expected = np.array([events.sum(), (events * (x**3 + y**3)).sum()])
    if scale == 4:
        assert 0.53 < expected[0] < 0.54
    else:
        np.testing.assert_array_equal(expected, 0)

    for panels in (32, 64, 128):
        # Resolve both supports, with graded spacing across the empty gap.
        radius = np.r_[
            np.linspace(a, 2 * a, panels + 1),
            1 - np.geomspace(1 - 2 * a, depth, 60)[1:-1],
            np.linspace(lower, 1, panels + 1),
        ]
        small = 4 * np.maximum(2 - radius / a, 0) ** 3 / a
        large = 4 * np.maximum((radius - lower) / depth, 0) ** 3 / depth
        cross = np.outer(small > 0, large > 0)
        kernel = (cross | cross.T).astype(float)
        pdf = small + large
        if kind == "discrete":
            # Difference before halving to avoid cancellation between
            # rounded midpoints in the narrow upper mode.
            width = (np.r_[radius[1:], 1] - np.r_[radius[0], radius[:-1]]) / 2
            number = pdf * width
            births = coagulation_rate.get_coagulation_gain_rate_discrete(
                radius, number, kernel
            )
            loss = coagulation_rate.get_coagulation_loss_rate_discrete(
                number, kernel
            ).sum()
            observed = [births.sum(), births @ radius**3]
        else:
            gain = coagulation_rate.get_coagulation_gain_rate_continuous(
                radius, pdf, kernel
            )
            loss = np.trapezoid(
                coagulation_rate.get_coagulation_loss_rate_continuous(
                    radius, pdf, kernel
                ),
                radius,
            )
            observed = [
                np.trapezoid(gain, radius),
                np.trapezoid(gain * radius**3, radius),
            ]
        # Trapezoids integrate each cubic to 1 + 1/panels². Loss includes
        # both parents of every collision even if no products fit.
        np.testing.assert_allclose(
            loss, 2 * (1 + 1 / panels**2) ** 2, rtol=1e-12, atol=0
        )
        # Both integrated moments converge quadratically. Dropping the
        # final sample costs first-order error in the mixed case.
        tolerance = 2 / panels**2 if expected[0] else 1e-14
        np.testing.assert_allclose(observed, expected, rtol=0, atol=tolerance)


@pytest.mark.parametrize("large", [-2, -1])
def test_small_parent_limit_at_upper_nodes(large):
    """The endpoint sample is a weighted density, even for discrete gain."""
    radius = np.geomspace(0.5e-9, 8e-6, 100)
    width = np.diff(
        np.r_[radius[0], (radius[:-1] + radius[1:]) / 2, radius[-1]]
    )
    small = np.exp(-0.5 * (np.log(radius / 5e-9) / np.log(1.4)) ** 2) / radius
    small[(radius < 1e-9) | (radius > 20e-9)] = 0
    cross = np.outer(small > 0, radius == radius[large])
    kernel = (cross | cross.T).astype(float)
    pdf = small / (small @ width)
    pdf[large] = 1 / width[large]

    # As point masses the pairs all fit at the penultimate node and none
    # fit at the last. In the spline integral, for either product r the
    # partner y is less than 1e-7 of a grid spacing below r. Then r²/y²
    # approaches one and the weighted sample approaches K N_small N_large.
    x = radius[small > 0]
    r = radius[large]
    assert np.all((x**3 + r**3 > radius[-1] ** 3) == (large == -1))
    assert np.max(r - np.cbrt(r**3 - x**3)) < 1e-7 * (r - radius[large - 1])
    discrete = coagulation_rate.get_coagulation_gain_rate_discrete(
        radius, pdf * width, kernel
    )
    continuous = coagulation_rate.get_coagulation_gain_rate_continuous(
        radius, pdf, kernel
    )
    np.testing.assert_allclose(
        [discrete[large], continuous[large] * width[large]],
        1,
        rtol=1e-7,
        atol=0,
    )
