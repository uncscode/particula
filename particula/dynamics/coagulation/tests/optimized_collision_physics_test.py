"""Synthetic SI checks for the optimized NumPy pair kernels.

The charged fits use the equation numbering in the accepted manuscript.
Tolerances describe numerical agreement with the specified fits.
"""

import numpy as np
from numpy.testing import assert_allclose
from particula.dynamics.coagulation import _optimized_cpu as cpu
from particula.util.constants import (
    BOLTZMANN_CONSTANT,
    ELECTRIC_PERMITTIVITY,
    ELEMENTARY_CHARGE_VALUE,
    GAS_CONSTANT,
    MOLECULAR_WEIGHT_AIR,
    REF_TEMPERATURE_STP,
    REF_VISCOSITY_AIR_STP,
)

# A few dozen binary64 operations, including powers and exponentials.
_RTOL = 2e-14
_T = 300.0  # K
# Separation (m) at which two unit charges have contact energy kT ln(4/3).
_WEAK = np.log(4 / 3)
_CONTACT = ELEMENTARY_CHARGE_VALUE**2 / (
    4 * np.pi * ELECTRIC_PERMITTIVITY * BOLTZMANN_CONSTANT * _T * _WEAK
)
# H/Kn at Kn = 1/2, 1, 2 from 50-digit evaluation of Eq. (5).
_HALF, _ONE, _TWO = 3.319432875699775, 4.126940751532694, 4.568705306149465


def test_hard_sphere_transition_between_flux_limits() -> None:
    """Check H/Kn on both sides of the synthetic transition at Kn = 1.

    Gopalakrishnan and Hogan (2012), Eqs. (4)–(5),
    https://doi.org/10.1103/PhysRevE.85.026410
    give H/Kn ~ 4π Kn in diffusion and √(8π) for ballistic capture.
    Eq. (5)'s leading relative corrections are below 2 Kn and 1/Kn
    respectively at the outer points. Check the fit separately in between.
    """
    result = cpu._hard_sphere_over_kn(np.array([1e-10, 0.5, 1, 2, 1e10]))
    assert result is not None
    assert_allclose(result[1:4], [_HALF, _ONE, _TWO], rtol=_RTOL, atol=0)
    assert_allclose(
        result[[0, 4]], [4e-10 * np.pi, np.sqrt(8 * np.pi)], rtol=2e-10, atol=0
    )


def test_capture_radius_collapses_different_attractive_pairs() -> None:
    """Hold the smaller Knudsen number fixed while swapping which one wins.

    Gopalakrishnan and Hogan (2012), Eqs. (17)–(18),
    https://doi.org/10.1103/PhysRevE.85.026410
    give KnΨ = 3 Kn/(2 Ψ). Synthetic minima are 1, 1, 1/2, 1/2.
    The continuum fractions are 1/2.598 and 1/(1 + 1.598/2^1.1709).
    These four Ψ exceed 0.5 and both minima are below 2.5. The last
    two cases check Particula's Eq. (5) fallback at weak attraction
    (Ψ = 0.25) or outside the fitted range (minimum = 3).
    """
    kn = np.array([1.0, 4.0, 0.5, 2.0, 1.0, 4.0])
    result = cpu._gopalakrishnan_attractive_over_kn(
        kn, np.array([1.0, 6.0, 1.0, 6.0, 0.25, 2.0])
    )
    assert result is not None
    expected = np.repeat([1 / 2.598, 0.5848834291038876], 2)
    assert_allclose(
        result[:4] / (4 * np.pi * kn[:4]), expected, rtol=_RTOL, atol=0
    )
    # Eq. (5) at Kn = 1 and 4, evaluated at 50-digit precision.
    assert_allclose(result[4:], [_ONE, 4.789162141201573], rtol=_RTOL, atol=0)


def test_attraction_at_matched_capture_radius() -> None:
    """Recover absolute attractive rates (m³/s) at min(Kn, KnΨ) = 1.

    Gopalakrishnan and Hogan (2012), Eqs. (6), (8), (17)–(18),
    https://doi.org/10.1103/PhysRevE.85.026410
    give K = R² v (1 + Ψ) H/Kn with v² = kT/m_reduced. Choose neutral
    Kn so the corrected Kn are 1 and 2 at Ψ = 1 and 3. Both minima
    are one, so the same fraction 1/2.598 of continuum flux applies.
    """
    kn0 = np.array([2 * (1 - np.exp(-1)), 8 * (1 - np.exp(-3)) / 3])
    rate = cpu._eval_attractive_entries(
        cpu.MODEL_GOPALAKRISHNAN_2012,
        np.array([2e-8, 5e-8]),
        np.array([3.0, 2.0]),
        kn0,
        np.array([1.0, 3.0]),
    )
    assert rate is not None
    expected = (4 * np.pi / 2.598) * np.array([2e-8**2 * 6, 5e-8**2 * 16])
    assert_allclose(rate, expected, rtol=_RTOL, atol=0)


def test_repulsive_barriers_at_fixed_diffusive_knudsen() -> None:
    """Resolve a synthetic 2⁻¹⁰⁰ tail alongside much larger rates (m³/s).

    Gopalakrishnan and Hogan (2012), Eqs. (5), (6), (8),
    https://doi.org/10.1103/PhysRevE.85.026410
    give kinetic transmission 2⁻ⁿ for a barrier n ln(2) in thermal units.
    The continuum to kinetic ratio is n ln(2)/(1 − 2⁻ⁿ). Its reciprocal
    as neutral Kn fixes Kn at one, isolating the Boltzmann factor.
    Insert a barrier of 200 kT to exercise Particula's numerical
    cutoff (transmission below 1e−80) between surviving pairs.
    See Particula developers (2026), _eval_repulsive_entries,
    https://github.com/uncscode/particula/blob/ee9a62152a2f917b10318db8122871991890859e/particula/dynamics/coagulation/_optimized_cpu.py#L503-L568
    """
    barrier = np.log(2) * np.array([1.0, 2.0, 100.0])
    transmission = np.array([0.5, 0.25, 2.0**-100])
    distances = np.array([50e-9, 20e-9, 75e-9])
    speeds = np.array([2.0, 3.0, 1.0])
    kn0 = (1 - transmission) / barrier
    expected = distances**2 * speeds * _ONE * transmission
    rate = cpu._eval_repulsive_entries(
        cpu.MODEL_HARD_SPHERE, distances, speeds, kn0, -barrier
    )
    assert rate is not None
    assert_allclose(rate, expected, rtol=_RTOL, atol=0)
    mixed = cpu._eval_repulsive_entries(
        cpu.MODEL_HARD_SPHERE,
        np.insert(distances, 1, 30e-9),
        np.insert(speeds, 1, 4.0),
        np.insert(kn0, 1, 1 / 200),
        np.insert(-barrier, 1, -200.0),
    )
    assert mixed is not None
    assert_allclose(mixed, np.insert(expected, 1, 0.0), rtol=_RTOL, atol=0)


def test_mixed_sign_ballistic_cross_sections() -> None:
    """Combine focusing and rejection in one synthetic ballistic block.

    Gopalakrishnan and Hogan (2012), Eqs. (4)–(6),
    https://doi.org/10.1103/PhysRevE.85.026410
    give πR² times mean relative speed, multiplied by 1 + ln(4/3)
    or 3/4. Doubling both charge product magnitude and separation
    preserves |Ψ|. Corrected Kn exceeds 8e8, so the finite-Kn correction
    from Eq. (5) is below 1e-9. Rates are in m³/s.
    """
    radius_sum = _CONTACT * np.array([1.0, 2.0])
    rate = cpu._eval_charged_entries(
        cpu.MODEL_HARD_SPHERE,
        radius_sum,
        np.array([3.0, 5.0]),
        np.full(2, 1e9),
        np.array([-1.0, 2.0]),
        _T,
    )
    assert rate is not None
    speed = np.sqrt(8 / np.pi) * np.array([3.0, 5.0])
    expected = np.pi * radius_sum**2 * speed * [1 + _WEAK, 0.75]
    assert_allclose(rate, expected, rtol=1e-9, atol=0)


def _slip_anchor() -> tuple[float, float]:
    """Return synthetic radius (m) and diffusion (m²/s) at gas Kn = 6.

    Jacobson et al. (1994), Eqs. (18)–(20),
    https://doi.org/10.1016/1352-2310(94)90280-1
    give λ = 2μ/(ρ v_mean). Use ideal dry air at STP and the Davies
    coefficients in Mailler et al. (2023), Eqs. (19), (22),
    https://doi.org/10.5194/gmd-16-1119-2023
    so the slip multiplier is 1 + 6(1.257 + 0.4 exp(−1.1/6)).
    """
    gas_energy = GAS_CONSTANT * REF_TEMPERATURE_STP / MOLECULAR_WEIGHT_AIR
    density = 101325 / gas_energy
    speed = np.sqrt(8 * gas_energy / np.pi)
    radius = 2 * REF_VISCOSITY_AIR_STP / (density * speed) / 6
    friction = 6 * np.pi * REF_VISCOSITY_AIR_STP * radius
    diffusion = BOLTZMANN_CONSTANT * REF_TEMPERATURE_STP / friction
    return radius, 10.539977470267846 * diffusion


def test_transport_recovers_no_slip_intercept_and_equipartition() -> None:
    """Extrapolate synthetic diffusivities (m²/s) to zero mean free path.

    Jacobson et al. (1994), Eqs. (18)–(20),
    https://doi.org/10.1016/1352-2310(94)90280-1
    give a slip increment linear in 1/pressure apart from an exponential
    negligible here (λ/r < 0.014). Thus 2D(2p) − D(p) is Stokes–Einstein
    independent of the linear slip coefficient. Each velocity component
    carries kT/2, so mass times the stored variance (m²/s²) is kT.
    Check absolute diffusion at λ/r = 6 using Mailler et al. (2023),
    Eq. (22), https://doi.org/10.5194/gmd-16-1119-2023.
    """
    small, expected = _slip_anchor()
    finite_slip = cpu._prepare_charged_transport(
        small, 5e-21, 0.0, REF_TEMPERATURE_STP, 101325.0
    )
    assert finite_slip is not None
    assert_allclose(finite_slip[1], [expected], rtol=_RTOL, atol=0)

    radius = np.array([5e-6, 12e-6])
    mass = np.array([5e-13, 8e-12])
    charge = np.array([-1.0, 3.0])
    energy = BOLTZMANN_CONSTANT * REF_TEMPERATURE_STP
    diffusion = []
    for pressure in (101325.0, 202650.0):
        transport = cpu._prepare_charged_transport(
            radius, mass, charge, REF_TEMPERATURE_STP, pressure
        )
        assert transport is not None
        _, diffusivity, variance, _, _ = transport
        assert_allclose(mass * variance, energy, rtol=_RTOL, atol=0)
        diffusion.append(diffusivity)
    assert np.all(diffusion[0] > diffusion[1])
    no_slip = energy / (6 * np.pi * REF_VISCOSITY_AIR_STP * radius)
    assert_allclose(
        2 * diffusion[1] - diffusion[0], no_slip, rtol=_RTOL, atol=0
    )


def test_tiled_matrix_preserves_charged_similarity() -> None:
    """Rescale and reorder a synthetic aerosol across unequal tiles.

    Jacobson et al. (1994), Eqs. (18)–(20),
    https://doi.org/10.1016/1352-2310(94)90280-1
    and Gopalakrishnan and Hogan (2012), Eqs. (6), (8),
    https://doi.org/10.1103/PhysRevE.85.026410
    imply that at fixed T, scaling r, p, m, q by 4, 1/4, 256, 2 keeps
    λ/r and Ψ fixed. D falls fourfold and thermal speed sixteenfold.
    Thus D/(Rv) and R²v stay fixed, preserving each K (m³/s).

    For two identical neutrals, choose m so v = √(2kT/m) = D/r.
    Their self and cross coefficients must agree even across tiles.
    Then Kn = 2D/(2rv) = 1 and K = 4rD H(1) by Eqs. (3), (5).
    For their oppositely charged twins, Ψ ≈ 3.09 and corrected
    Kn ≈ 0.79. Check the absolute attraction rate via the continuum
    fraction in Eqs. (17)–(18). The hard-sphere fit here is only a
    model comparison outside its weak-attraction regime.
    D includes Davies slip from Mailler et al. (2023), Eq. (22),
    https://doi.org/10.5194/gmd-16-1119-2023.
    """
    small, diffusion = _slip_anchor()
    radius = np.array(
        [90e-9, 70e-9, 70e-9, 70e-9, 180e-9, small, small, small, small]
    )
    mass = 4 * np.pi / 3 * 1000 * radius**3
    mass[-4:] = (
        2 * BOLTZMANN_CONSTANT * REF_TEMPERATURE_STP * (small / diffusion) ** 2
    )
    charge = np.array([1.0, -1.0, 0.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0])
    order = [7, 5, 3, 0, 2, 4, 1, 6, 8]
    base = cpu.charged_kernel_matrix_optimized(
        cpu.MODEL_HARD_SPHERE,
        radius,
        mass,
        charge,
        REF_TEMPERATURE_STP,
        101325.0,
    )
    scaled = cpu.charged_kernel_matrix_optimized(
        cpu.MODEL_HARD_SPHERE,
        4 * radius[order],
        256 * mass[order],
        2 * charge[order],
        REF_TEMPERATURE_STP,
        101325.0 / 4,
        block_size=2,
    )
    assert base is not None and scaled is not None
    assert np.all(np.isfinite(base) & (base > 0))
    assert_allclose(
        base[-2:, -2:], 4 * small * diffusion * _ONE, rtol=_RTOL, atol=0
    )
    assert base[0, 1] > base[0, 2] > base[0, 3]
    assert_allclose(scaled, base[np.ix_(order, order)], rtol=_RTOL, atol=0)

    attraction = cpu.charged_kernel_matrix_optimized(
        cpu.MODEL_GOPALAKRISHNAN_2012,
        radius,
        mass,
        charge,
        REF_TEMPERATURE_STP,
        101325.0,
        block_size=2,
    )
    assert attraction is not None
    psi = _CONTACT * _WEAK * _T / (2 * small * REF_TEMPERATURE_STP)
    enhancement = psi / (1 - np.exp(-psi))
    capture_kn = 1.5 * enhancement / (psi * (1 + psi))
    continuum = 16 * np.pi * small * diffusion * enhancement
    expected = continuum / (1 + 1.598 * capture_kn**1.1709)
    assert_allclose(attraction[[5, 6], [6, 5]], expected, rtol=_RTOL, atol=0)
    assert base[5, 6] < attraction[5, 6]


def test_indexed_pairs_recover_diffusion_flux_in_request_order() -> None:
    """Select repeated, reversed, self and neutral pairs in the slow-D limit.

    Gopalakrishnan and Hogan (2012), Eqs. (5)–(6), (8),
    https://doi.org/10.1103/PhysRevE.85.026410
    give 4πR(Di + Dj) times Ψ/(1 − exp(−Ψ)) in m³/s. At synthetic
    Ψ = ±ln(4/3) the factors are 4 ln(4/3) and 3 ln(4/3).
    Corrected Kn < 3e-10 gives less than 6e-10 relative fit correction.
    Separately, 3 and 4 m/s velocity deviations give v = 5 m/s.
    Choose D sums of Rv (neutral) and Rv × 0.75/(3 ln(4/3)) (like
    charges) to set Kn = 1. Eqs. (3), (8) give R² v Γk H(1).
    """
    length = 4 * _CONTACT
    rate = cpu.charged_kernel_pairs_from_transport(
        cpu.MODEL_HARD_SPHERE,
        length * np.array([1.0, 2.0, 3.0]),
        1e-16 * np.array([1.0, 2.0, 4.0]),
        np.array([1.0, 4.0, 9.0]),
        np.array([0.0, 4.0, -5.0]),
        _T,
        np.array([2, 0, 1, 1, 2]),
        np.array([1, 2, 1, 2, 1]),
    )
    assert rate is not None
    expected = (
        4
        * np.pi
        * length
        * 1e-16
        * np.array([120 * _WEAK, 20, 48 * _WEAK, 120 * _WEAK, 120 * _WEAK])
    )
    assert_allclose(rate, expected, rtol=6e-10, atol=0)
    for charge, ratio, transmission in (
        (0.0, 1.0, 1.0),
        (1.0, 0.75 / (3 * _WEAK), 0.75),
    ):
        transition = cpu.charged_kernel_pairs_from_transport(
            cpu.MODEL_HARD_SPHERE,
            _CONTACT * np.array([0.4, 0.6]),
            _CONTACT * ratio * np.array([2.0, 3.0]),
            np.array([9.0, 16.0]),
            np.full(2, charge),
            _T,
            np.array([0, 1]),
            np.array([1, 0]),
        )
        assert transition is not None
        target = 5 * _CONTACT**2 * transmission * _ONE
        assert_allclose(transition, [target, target], rtol=_RTOL, atol=0)


def test_charged_row_combines_independent_velocity_variances() -> None:
    """Construct one row at three known transition points in SI units.

    Gopalakrishnan and Hogan (2012), Eqs. (5)–(6), (8),
    https://doi.org/10.1103/PhysRevE.85.026410
    imply K = R² v Γk H/Kn. Synthetic velocity standard deviations
    combine to 13, 15 and 20 m/s. Choose D sums for corrected Kn =
    1/2, 1 and 2 by multiplying R v Kn by Γk/Γc. The middle particle
    is neutral. Doubling both the separation and charge product
    magnitude preserves Ψ = ±ln(4/3) for the other two pairs.
    """
    separation = 2 * _CONTACT
    diffusion = separation * np.array(
        [6.5 * (1 + _WEAK) / (4 * _WEAK), 15, 40 * 0.75 / (3 * _WEAK)]
    )
    rate = cpu.charged_kernel_row_from_transport(
        cpu.MODEL_HARD_SPHERE,
        0.25 * separation,
        1e-7,
        12.0**2,
        -2.0,
        np.full(3, 0.75 * separation),
        diffusion - 1e-7,
        np.array([5.0, 9.0, 16.0]) ** 2,
        np.array([1.0, 0.0, -1.0]),
        _T,
    )
    assert rate is not None
    expected = separation**2 * np.array(
        [13 * (1 + _WEAK) * _HALF, 15 * _ONE, 20 * 0.75 * _TWO]
    )
    assert_allclose(rate, expected, rtol=_RTOL, atol=0)


def test_tiled_brownian_matching_at_half_efficiency() -> None:
    """Balance two synthetic serial resistances across a tile boundary.

    Jacobson et al. (1994), Eq. (17), unit efficiency,
    https://doi.org/10.1016/1352-2310(94)90280-1
    adds inverse diffusion and ballistic rates. Particula applies the
    sticking probability to the ballistic rate alone, so B = πR²v/2
    for this fixture. Here R and the combined overshoot both equal
    50 nm, v = 5 m/s. Choosing D sums of (1, 3, 2) times Rv/16 makes
    diffusion rates B, 3B and 2B, giving B/2, 3B/4 and 2B/3 in m³/s.
    Doubling only the last contact efficiency gives B for that pair.
    """
    inputs = (
        np.array([20e-9, 30e-9, 30e-9, 30e-9]),
        np.array([5e-9, 10.625e-9, 41.875e-9, 26.25e-9]),
        np.array([30e-9, 40e-9, 40e-9, 40e-9]),
        np.array([3.0, 4.0, 4.0, 4.0]),
    )
    tiled = cpu.brownian_kernel_optimized(*inputs, 0.5, block_size=2)
    dense = cpu.brownian_kernel_optimized(*inputs, np.full((4, 4), 0.5))
    assert tiled is not None and dense is not None
    ballistic = np.pi * 50e-9**2 * 5 / 2
    expected = ballistic * np.array([0.5, 0.75, 2 / 3])
    assert_allclose(tiled[0, 1:], expected, rtol=_RTOL, atol=0)
    assert_allclose(tiled, tiled.T, rtol=_RTOL, atol=0)
    assert_allclose(dense, tiled, rtol=_RTOL, atol=0)
    efficiency = np.full((4, 4), 0.5)
    efficiency[0, 3] = efficiency[3, 0] = 1.0
    selective = cpu.brownian_kernel_optimized(*inputs, efficiency)
    assert selective is not None
    expected_dense = tiled.copy()
    expected_dense[0, 3] = expected_dense[3, 0] = ballistic
    assert_allclose(selective, expected_dense, rtol=_RTOL, atol=0)


def test_brownian_row_separates_matching_and_contact_radii() -> None:
    """Check both resistances for supplied squared lengths and speeds.

    Jacobson et al. (1994), Eq. (17),
    https://doi.org/10.1016/1352-2310(94)90280-1
    uses a larger radius for diffusive capture than for contact.
    Synthetic 5–12–13 and 9–12–15 triples give 13 and 15 nm overshoot
    but 15 and 13 m/s relative speed. At unit sticking, the inverse
    rates in s/m³ add with no other factors.
    """
    rate = cpu.brownian_kernel_row_from_transport(
        20e-9,
        4e-9,
        12e-9**2,
        12.0**2,
        np.array([30e-9, 40e-9]),
        np.array([6e-9, 16e-9]),
        np.array([5e-9, 9e-9]) ** 2,
        np.array([9.0, 5.0]) ** 2,
    )
    diffusion = 4 * np.pi * np.array([63e-9 * 10e-9, 75e-9 * 20e-9])
    ballistic = np.pi * np.array([50e-9**2 * 15, 60e-9**2 * 13])
    assert_allclose(1 / rate, 1 / diffusion + 1 / ballistic, rtol=_RTOL, atol=0)
