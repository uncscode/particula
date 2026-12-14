"""Independent limits for nonretarded dispersion and aerosol capture."""

import numpy as np
import pytest
from particula.dynamics import VanDerWaalsCoagulationStrategy
from particula.dynamics.coagulation._pair_potential import (
    _multipole_orders,
    dielectric_response,
    hamaker_energy,
)
from particula.dynamics.coagulation.van_der_waals_kernel import (
    _ballistic_enhancement,
    dielectric_row,
    get_van_der_waals_kernel_via_system_state,
    pair_enhancements,
)
from particula.particles import ParticleData
from scipy.integrate import quad

_KB = 1.380649e-23


def test_hamaker_small_gap_energy_scales_with_reduced_radius():
    """Recover the attractive inverse-gap asymptote for unequal spheres.

    Hamaker (1937), Eq. 13b, gives U/A = -ab/[6(a+b)h] as the gap h
    tends to zero. Synthetic gap-to-contact ratios of 1e-7 and 1e-6
    leave fractional logarithmic corrections of order h log(h)/(a+b).
    https://doi.org/10.1016/S0031-8914(37)80203-7
    """
    gap = np.array([1e-7, 1e-6])
    fraction = 0.2
    actual = hamaker_energy(1 / (1 + gap), fraction)
    np.testing.assert_allclose(actual * gap, -0.2 * 0.8 / 6, rtol=2e-4, atol=0)


def test_multipole_orders_translate_axial_dipole_and_quadrupole():
    """Recover translated moments from the axial field's Taylor series.

    Bichoutskaia et al. (2010) couple the axial multipoles on each
    dielectric sphere. In dimensionless local distance t, a unit dipole
    has potential (1-t)^-2, with successive nonconstant coefficients
    2, 3, 4. A quadrupole gives (1-t)^-3, with coefficients 3, 6, 10.
    https://doi.org/10.1063/1.3457157
    """
    orders, translation = _multipole_orders(3)
    np.testing.assert_array_equal(orders, [1, 2, 3])
    np.testing.assert_array_equal(translation[:, :2], [[2, 3], [3, 6], [4, 10]])


def test_coupled_dipoles_screen_like_charge_and_strengthen_opposite_charge():
    """Equal-sphere dipole modes have distinct induced energies by polarity.

    For the synthetic first-degree truncation of Bichoutskaia et al.
    (2010), the axial field of an induced dipole feeds back with coefficient
    2p, where p = [(eps-1)/(eps+2)] (a/s)^3. The symmetric and antisymmetric
    modes therefore divide the isolated induced energy by 1+2p and 1-2p.
    The reported energies exclude the bare Coulomb term.
    https://doi.org/10.1063/1.3457157
    """
    x = 0.62
    epsilon = 5.0
    polarizability = (4 / 7) * (x / 2) ** 3
    induced = dielectric_response(x, 0.5, epsilon, order=1)
    actual = np.array([induced @ [1, 1, 1], induced @ [1, -1, 1]])
    expected = (
        -x * polarizability / (1 + 2 * polarizability * np.array([1, -1]))
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)


def test_dielectric_table_row_preserves_size_ratio_and_charge_order():
    """Read the far-field dipole coefficients at a known table coordinate.

    Bichoutskaia et al. (2010) describe induced multipoles on polarized
    spheres. At the first positive radial node only the leading dipole
    matters, giving -alpha (a/R)^3 x^4/2 for the energy of a charge on
    the other sphere. Half the log-radius grid spans a synthetic ratio
    sqrt(32). The higher multipoles change this node by order x squared.
    https://doi.org/10.1063/1.3457157
    """
    x = np.sin(np.pi / 256) ** 2
    ratio = np.sqrt(32)
    fractions = np.array([ratio, 1]) / (1 + ratio)
    expected = -0.5 * (2 / 5) * fractions**3 * x**4
    np.testing.assert_allclose(
        dielectric_row(3.0, 64)[1, [0, 2]], expected, rtol=2e-7, atol=0
    )


def test_ballistic_capture_uses_both_sides_of_orbital_switch():
    """Integrate two active angular-momentum constraints in thermal units.

    The orbit-limit construction follows Ouyang, Gopalakrishnan and
    Hogan (2012). Synthetic samples make the allowed flux envelope
    min(4t+0.5, t+2) at incident energy t=E/(kT), with a switch at
    t=0.5 and no radial barrier. Integrating against exp(-t) yields
    4.5 - 3 exp(-0.5).
    https://doi.org/10.1063/1.4742064
    """
    potential = np.array([0.0, -0.125, -2.0])
    location = np.array([0.0, 0.5, 1.0])
    result = _ballistic_enhancement(potential, 0.0, location)
    assert result == pytest.approx(4.5 - 3 * np.exp(-0.5), rel=2e-15)


def test_pair_continuum_enhancement_matches_diffusive_resistance():
    """Match dispersion-enhanced continuum capture to independent quadrature.

    Ouyang, Gopalakrishnan and Hogan (2012) review continuum capture
    from the inverse Boltzmann-weighted diffusive resistance. Substitute
    x=(a+b)/s to make a unit-interval integral. The synthetic neutral
    spheres of radii 10 and 30 nm have A=6 kT. At each x, evaluate the
    original surface-gap form in Hamaker (1937), Eq. 13.
    https://doi.org/10.1063/1.4742064
    https://doi.org/10.1016/S0031-8914(37)80203-7
    """

    def resistance_density(x):
        gap_in_diameters = 2 * (1 - x) / x
        gap_term = gap_in_diameters * (gap_in_diameters + 4)
        potential = -0.5 * (
            3 / gap_term
            + 3 / (gap_term + 3)
            + 2 * np.log(gap_term / (gap_term + 3))
        )
        return np.exp(potential)

    resistance, _ = quad(resistance_density, 0, 1, epsabs=1e-11)
    actual, _ = pair_enhancements(10e-9, 30e-9, 0, 0, 300, 6 * _KB * 300, 1)
    # The production resistance uses 128 trapezoids on a nonuniform grid.
    assert actual == pytest.approx(1 / resistance, rel=2e-4, abs=0)


def test_public_kernel_matches_ballistic_repulsive_cross_section():
    """Recover the free-molecular encounter rate for unequal charged spheres.

    Gopalakrishnan and Hogan (2012) give the ballistic Coulomb limit.
    The synthetic pair at 0.01 Pa has large diffusive Knudsen number.
    Multiplying the hard-sphere cross section by the mean relative
    Maxwell speed and exp(-contact energy/kT) gives the repulsive rate.
    https://doi.org/10.1103/PhysRevE.85.026410
    """
    radius = np.array([10e-9, 20e-9])
    mass = np.array([9e-21, 7.2e-20])
    thermal_energy = _KB * 300
    contact = radius.sum()
    relative_speed = np.sqrt(8 * thermal_energy / np.pi * np.sum(1 / mass))
    coulomb_energy = 1.602176634e-19**2 / (
        4 * np.pi * 8.8541878128e-12 * contact
    )
    expected = (
        np.pi
        * contact**2
        * relative_speed
        * np.exp(-coulomb_energy / thermal_energy)
    )
    result = get_van_der_waals_kernel_via_system_state(
        radius, mass, [1, 1], 300, 0.01, 0, 1
    )
    assert result[0, 1] == pytest.approx(expected, rel=2e-4, abs=0)


def test_dispersion_strategy_uses_species_volume_for_ballistic_contact():
    """Convert unequal-density species masses to sphere volumes before capture.

    Thajudeen et al. (2012) give the projected area governing the
    ballistic limit. In a synthetic force-free mixture at 0.01 Pa,
    the material volumes add within each resolved particle. These set
    the hard-sphere cross section, while mass sets the mean relative speed.
    https://doi.org/10.1080/02786826.2012.701353
    """
    volumes = 1e-23 * np.array([[0.2, 0.3], [2.0, 1.0]])
    density = np.array([1000.0, 2400.0])
    mass = volumes * density
    particle = ParticleData(
        masses=mass[None],
        population=np.array([[2.0, 7.0]]),
        charge=np.zeros((1, 2)),
        density=density,
        volume=np.array([0.4]),
        distribution_type="particle_resolved",
    )
    radii = np.cbrt(volumes.sum(axis=1) / (4 * np.pi / 3))
    speed = np.sqrt(8 * _KB * 300 / np.pi * np.sum(1 / mass.sum(axis=1)))
    expected = np.pi * radii.sum() ** 2 * speed
    strategy = VanDerWaalsCoagulationStrategy("particle_resolved", 0, 1)
    kernel = strategy.kernel(particle, 300, 0.01)
    assert kernel[0, 1] == pytest.approx(expected, rel=2e-4, abs=0)
