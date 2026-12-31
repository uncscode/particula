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
