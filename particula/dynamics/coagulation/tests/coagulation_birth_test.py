"""Independent birth rates in additive volume coordinates."""

import math

import numpy as np
from particula.dynamics.coagulation import coagulation_rate


def test_constant_radius_density_birth_rate():
    """Resolve the constant-kernel convolution without radius quadrature.

    Shima et al. (2009), Appendix B, Eq. (26), https://doi.org/10.1002/qj.441.
    With v = r³, synthetic uniform dN/dr = A gives dN/dv = A v^(-2/3)/3.
    Convolving two such densities, multiplying by K/2 for unordered pairs
    and converting back gives K A² r Beta(1/3, 1/3)/6 in m⁻⁴ s⁻¹.
    The constant spectrum extends down to zero radius.
    """
    radius = np.linspace(1e-9, 200e-9, 65)
    density = 2e15  # m⁻⁴
    kernel = 3e-15  # m³/s
    gain = coagulation_rate.get_coagulation_gain_rate_continuous(
        radius, np.full_like(radius, density), np.full((65, 65), kernel)
    )

    beta = math.gamma(1 / 3) ** 2 / math.gamma(2 / 3)
    expected = kernel * density**2 * radius * beta / 6
    # In t = 2^(1/3) r_small/r, f=(1-t³/2)^(-2/3) >= 1.
    # max f'' = f''(1) < 23, so relative trapezoid error <= 23/(12 n²).
    np.testing.assert_allclose(gain, expected, rtol=23 / (12 * 64**2), atol=0)


def test_uniform_volume_density_yields_bin_integrated_births():
    """Recover the constant volume-density convolution on unequal bins.

    Shima et al. (2009), Appendix B, Eq. (26), https://doi.org/10.1002/qj.441.
    Synthetic dN/d(r³) = B gives B² r³ possible parent combinations per
    unit r³. Multiply by K/2 and 3 r² dr for births per bin [m⁻³ s⁻¹].
    The radius integrand is quadratic in the smaller parent's radius,
    so n trapezoids overestimate by exactly 1/(2 n²) in relative terms.
    """
    radius = 1e-9 * np.array([1, 30, 50, 90, 120, 205, 260, 300])
    width = 1e-9 * np.array([29, 20, 40, 30, 85, 55, 40, 40])
    density = 1e28  # m⁻³ of air per m³ of cubed radius
    kernel = 4e-16  # m³/s
    counts = 3 * density * radius**2 * width
    gain = coagulation_rate.get_coagulation_gain_rate_discrete(
        radius, counts, np.full((8, 8), kernel)
    )

    # Above 90 nm all positive quadrature nodes are inside the table.
    # At zero the spline extends the first tabulated density. The first
    # half-weight adds (3/2n) * (r_min / r_small,max)² relative to the integral.
    r = radius[3:]
    n = radius.size - 1
    endpoint = 3 / (2 * n) * (radius[0] * 2 ** (1 / 3) / r) ** 2
    exact = 1.5 * kernel * density**2 * r**5 * width[3:]
    np.testing.assert_allclose(
        gain[3:], exact * (1 + 0.5 / n**2 + endpoint), rtol=1e-12, atol=0
    )
