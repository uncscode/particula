"""Independent CPU checks for radial fields and synthetic scattering modes.

Arguments, relative indices, amplitudes and efficiencies are dimensionless.
For well-conditioned sums allow tens of float64 ulps, increasing to a few
parts in 10¹² for special functions and interface solves. Use absolute
tolerances only for cancellation at the scale of unit fields.
"""

import numpy as np
from numpy.testing import assert_allclose
from particula.optics import core_shell, mie
from particula.optics.angular import get_scattering_amplitudes
from particula.optics.state import OpticalConfig
from particula.particles.particle_data_initialization import (
    create_resolved_particle_data,
)
from scipy.special import jv, jvp, spherical_jn, spherical_yn


def test_radial_field_wronskian():
    """Preserve the unit determinant of the two radial solutions.

    NIST (2026), https://dlmf.nist.gov/10.50.E1 gives W(j,y)=1/z².
    Multiplying both by z gives W=1 even for synthetic absorbing media.
    Differentiating the dipole and quadrupole in
    https://dlmf.nist.gov/10.49.E3 at π fixes both absolute slopes.
    """
    n = np.array([1, 2, 3, 7])
    z = np.array([np.pi, np.pi, 2 + 0.3j, 6 + 0.8j])
    p, dp = core_shell._riccati(spherical_jn, n, z)
    q, dq = core_shell._riccati(spherical_yn, n, z)
    assert_allclose(p * dq - dp * q, 1, rtol=2e-13, atol=0)
    assert_allclose(dp[:2], [-1 / np.pi, 1 - 6 / np.pi**2], rtol=2e-13, atol=0)


def test_irregular_dipole_at_small_cores():
    """Recover the irregular solution and its slope without a power series.

    NIST (2026), https://dlmf.nist.gov/10.49.E5 gives
    z y₁ = -cos(z)/z - sin(z). Multiply this and its derivative by
    -z² for the scaled order -2 basis at synthetic |z| < 0.1.
    """
    z = np.array([2e-5, 0.08 + 0.05j])
    field, slope = core_shell._small_basis(np.array([-2, -2]), z)
    leading = np.cos(z) + z * np.sin(z)
    assert_allclose(field, z * leading, rtol=5e-15, atol=0)
    assert_allclose(slope, z**2 * np.cos(z) - leading, rtol=5e-15, atol=0)


def test_coating_retains_relative_field_across_basis_change():
    """Keep the relative amplitude and phase on both sides of |z|=0.1.

    NIST (2026), https://dlmf.nist.gov/10.47.E3 and
    https://dlmf.nist.gov/10.47.E4 define j_n and y_n. The common
    coating scale cancels in their ratio. For each solution f, the
    slope ratio (zf)′/(zf) also cancels the scale applied to field
    and derivative together, on either side of the core boundary.
    Synthetic complex arguments probe weak high orders.
    """
    z = np.array([[0.09 + 0.03j], [0.1 + 0.03j]])
    n = np.array([[1, 2, 5], [1, 2, 5]])
    p, dp, q, dq = core_shell._inner_basis(n, z, coating=True)
    j, y = spherical_jn(n, z), spherical_yn(n, z)
    assert_allclose(p / q, j / y, rtol=2e-13, atol=0)
    regular = 1 / z + spherical_jn(n, z, derivative=True) / j
    irregular = 1 / z + spherical_yn(n, z, derivative=True) / y
    assert_allclose(dp / p, regular, rtol=2e-13, atol=0)
    assert_allclose(dq / q, irregular, rtol=2e-13, atol=0)
    seed, slope = core_shell._inner_basis(n, z, coating=False)
    assert_allclose(slope / seed, regular, rtol=2e-13, atol=0)


def test_internal_log_derivative_in_absorbing_material():
    """Resolve the complex logarithmic slope directly from cylindrical J.

    NIST (2026), https://dlmf.nist.gov/10.47.E3 gives z j_n proportional
    to sqrt(z) J_(n+1/2). Differentiate the product at synthetic m*x,
    where both phase and attenuation affect the slope.
    """
    z = 8 + 6j
    expected = 0.5 / z + jvp(12.5, z) / jv(12.5, z)
    assert_allclose(mie._log_derivative(z, 12), expected, rtol=2e-13, atol=0)


def test_small_external_multipoles():
    """Retain the weak regular modes below unit external size.

    NIST (2026), https://dlmf.nist.gov/10.47.E3 gives
    x j_n(x) = sqrt(π x/2) J_(n+1/2)(x). Synthetic sizes exercise
    both a deeply subwavelength sphere and the series' upper end.
    """
    for x, order in [(1e-5, 3), (0.99, 7)]:
        expected = np.sqrt(np.pi * x / 2) * jv(order + 0.5, x)
        assert_allclose(
            mie._regular_small(x, order), expected, rtol=1e-13, atol=0
        )


def test_magnetic_dipole_null_at_integer_internal_wavelength():
    """Separate electric and magnetic dipoles for synthetic m=2, x=π.

    Bohren and Huffman (1983), https://doi.org/10.1002/9783527618156
    Eq. (4.88), with NIST (2026), https://dlmf.nist.gov/10.49
    Eqs. (10.49.3) and (10.49.5). At 2π the internal slope ratio
    is -1/(2π). The magnetic prefactor vanishes with sin(x), whereas
    the electric prefactor is 3/(4π). The outgoing dipole is 1+i/π.
    """
    a, b = mie._coefficients(2 + 0j, np.pi, 12)
    assert_allclose(b[0], 0, rtol=0, atol=2e-14)
    expected = 3 / (3 + 1j * (3 / np.pi - 4 * np.pi))
    assert_allclose(a[0], expected, rtol=5e-14, atol=0)


def test_destructive_backscatter_interference():
    """Cancel radar return while retaining finite forward momentum.

    Bohren and Huffman (1983), https://doi.org/10.1002/9783527618156
    ch. 4, cross sections and asymmetry. Synthetic magnetic b₁=a₁/2
    and electric a₂=3a₁/10 give -3(a₁-b₁)+5a₂=0. Factoring out
    |a₁|², the first moment gives g = 3(0.3+0.5)/(3×1.25+5×0.09)
    = 4/7. At x=2, Qext=3/2 and Qsca=21/32, so their difference
    gives Qabs=27/32 and Qpr=Qext-g Qsca=9/8.
    """
    a = np.array([0.5 + 0.25j, 0.15 + 0.075j])
    b = np.array([0.25 + 0.125j, 0j])
    modes = mie.MieCoefficients(a, b, np.array(2))
    result = mie._get_efficiencies(modes, np.array(2.0), False)
    assert_allclose(result.backscatter, 0, rtol=0, atol=1e-29)
    assert_allclose(result.absorption, 27 / 32, rtol=5e-15, atol=0)
    assert_allclose(result.asymmetry, 4 / 7, rtol=5e-15, atol=0)
    assert_allclose(result.radiation_pressure, 9 / 8, rtol=5e-15, atol=0)


def test_electric_quadrupole_angular_nodes():
    """Locate distinct polarization zeros of a synthetic electric quadrupole.

    Bohren and Huffman (1983), https://doi.org/10.1002/9783527618156
    Eqs. (4.25) and (4.74). Differentiating P₂ gives π₂=3 cos(θ)
    and τ₂=3 cos(2θ). With weight 5/6 the signed amplitudes vanish
    at π/2 and π/4 radians respectively.
    """
    a = np.array([0j, 0.4 + 0.2j])
    modes = mie.MieCoefficients(a, np.zeros_like(a), np.array(2))
    s1, s2 = get_scattering_amplitudes(modes, np.arange(5) * np.pi / 4)
    c = 1 + 0.5j
    h = c / np.sqrt(2)
    assert_allclose(s1, [c, h, 0, -h, -c], rtol=0, atol=2e-15)
    assert_allclose(s2, [c, 0, -c, 0, c], rtol=0, atol=2e-15)


def _interface_solution(inner, outer, core, shell, power):
    """Solve for core, two shell fields and outgoing wave simultaneously."""
    n = np.arange(1, 17)

    def column(index, size, basis):
        z = index * size
        value = basis(n, z)
        slope = value + z * basis(n, z, derivative=True)
        return np.stack([z * value, index**power * slope], axis=-1)

    seed = column(core, inner, spherical_jn)
    incident = column(1, outer, spherical_jn)
    outgoing = incident + 1j * column(1, outer, spherical_yn)
    zero = np.zeros_like(seed)
    borders = np.stack(
        [
            np.hstack([-seed, zero]),
            *[
                np.hstack([column(shell, inner, f), column(shell, outer, f)])
                for f in (spherical_jn, spherical_yn)
            ],
            np.hstack([zero, outgoing]),
        ],
        axis=-1,
    )
    rhs = np.hstack([zero, incident])
    return np.linalg.solve(borders, rhs[..., None])[:, -1, 0]


def test_absorbing_interfaces_at_finite_size():
    """Match both fields directly for a synthetic nonmagnetic coated sphere.

    Bohren and Huffman (1983), https://doi.org/10.1002/9783527618156
    §8.1 and ch. 4. Match the Riccati field and its argument derivative
    weighted by 1/m (electric) or m (magnetic) at each surface. Sum
    through n=16, beyond the solver cutoff at x=3. Compare scattering
    power and coherent radar return separately from extinction.
    """
    args = (1.2, 3.0, 1.85 + 0.4j, 1.42 + 0.07j)
    a, b = (_interface_solution(*args, power) for power in (-1, 1))
    n = np.arange(1, 17)
    weights = 2 * n + 1
    ext = 2 / 9 * (weights @ (a + b).real)
    sca = 2 / 9 * (weights @ (abs(a) ** 2 + abs(b) ** 2))
    back = abs(((-1) ** n * weights) @ (a - b)) ** 2 / 9
    inner, outer, core, shell = args
    result = core_shell._coated_modes(
        np.array([outer]),
        np.array([inner]),
        np.array([core]),
        np.array([shell]),
    )
    assert_allclose(result.scattering, sca, rtol=3e-12, atol=0)
    assert_allclose(result.absorption, ext - sca, rtol=3e-12, atol=0)
    # Define A_radar = sum((-1)^n (2n+1) (a_n-b_n)) / x.
    # Orders 12–16 sum to <7.2e-13 in absolute term magnitudes.
    # At |A_radar| ≈ 0.214 this bounds the fractional power change
    # by 6.8e-12, plus roundoff in the direct solve.
    assert_allclose(result.backscatter, back, rtol=1e-11, atol=0)


def test_coated_efficiencies_in_a_dielectric_host():
    """Preserve all efficiencies under an optical similarity transformation.

    Bohren and Huffman (1983), https://doi.org/10.1002/9783527618156
    §8.1. Scaling both absolute indices, the real host index and vacuum
    wavelength (m) by k leaves relative indices and both size parameters
    fixed. The synthetic end members reduce to homogeneous spheres.
    At 1/8 core volume, half the outer radius sets the inner boundary
    for an independent field solve at the first wavelength.
    """
    radius = np.array([90, 140, 170, 210]) * 1e-9
    fraction = np.array([0, 0.125, 1, 0.7])
    wave = np.array([[420e-9], [620e-9]])
    core, shell, k = 1.6 + 0.3j, 1.2 + 0.04j, 1.33
    reference = core_shell._get_coated_efficiencies(
        radius, fraction, wave, np.array(core), np.array(shell), 1.0
    )
    actual = core_shell._get_coated_efficiencies(
        radius, fraction, k * wave, np.array(k * core), np.array(k * shell), k
    )
    assert actual.extinction.shape == (2, 4)
    pure = mie.get_mie_efficiencies(radius[[0, 2]], wave, [shell, core])
    for observed, expected, limit in zip(actual, reference, pure, strict=True):
        assert_allclose(observed, expected, rtol=3e-12, atol=0)
        assert_allclose(observed[:, [0, 2]], limit, rtol=3e-12, atol=0)

    x = 2 * np.pi * radius[1] / wave[0, 0]
    a, b = (_interface_solution(x / 2, x, core, shell, p) for p in (-1, 1))
    extinction = 2 / x**2 * (np.arange(3, 35, 2) @ (a + b).real)
    assert_allclose(actual.extinction[0, 1], extinction, rtol=3e-12, atol=0)


def test_mixed_shell_matches_host_by_volume():
    """Measure only the absorbing core in a synthetic index-matched mixture.

    Zhang et al. (2020), https://doi.org/10.5194/acp-20-12795-2020
    Eqs. (6)–(8). Lossless shell constituents have Lorentz–Lorenz
    factors 0.1 and 0.4 in volume ratio 1:2, hence 0.3 for the shell.
    Its index equals the host, so the outer interface disappears
    (Bohren and Huffman 1983, https://doi.org/10.1002/9783527618156
    §8.1). The bare-core cross section (m²) times count per m³
    gives the population coefficient in m⁻¹.
    """
    radius = 80e-9
    volume = 4 * np.pi * radius**3 / 3
    density = np.array([1000.0, 1800.0, 1500.0])
    particles = create_resolved_particle_data(
        masses=volume * np.array([[1, 1, 2]]) * density,
        density=density,
        population=[7],
        volume=0.25,
    )
    medium, core = np.sqrt(16 / 7), 1.9 + 0.3j
    config = OpticalConfig(
        [550e-9],
        species_index=[[np.sqrt(4 / 3), core, np.sqrt(3)]],
        medium_index=medium,
    )
    actual = core_shell._get_core_shell_optics(
        particles, config, core_material=1
    )
    bare = mie.get_mie_efficiencies(radius, 550e-9, core, medium)
    for field in ("scattering", "absorption", "backscatter"):
        expected = 28 * np.pi * radius**2 * getattr(bare, field)
        assert_allclose(getattr(actual, field), expected, rtol=3e-12, atol=0)
