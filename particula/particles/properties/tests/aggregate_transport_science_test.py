"""Independent scientific checks of particle transport properties."""

import numpy as np
from particula.particles.properties.aerodynamic_mobility_module import (
    get_aerodynamic_mobility,
)
from particula.particles.properties.inertia_time import (
    get_particle_inertia_time,
)
from particula.particles.properties.mean_thermal_speed_module import (
    get_mean_thermal_speed,
)
from particula.particles.properties.reynolds_number import (
    get_particle_reynolds_number,
)
from scipy.integrate import quad


def test_aerodynamic_mobility_recovers_applied_force():
    """Recover a prescribed force from the steady slip-corrected speed.

    Kim et al. (2005), Eqs. 1–2, give Stokes drag on a sphere at low
    Reynolds number and divide it by the slip factor for rarefied gas
    flow. The two viscosities are in Pa s and the speeds in m/s. The
    radii, viscosities, and supplied slip factors are synthetic.
    https://doi.org/10.6028/jres.110.005
    """
    radius = np.array([25e-9, 60e-9])
    slip = np.array([5.0, 2.4])
    viscosity = np.array([1.5e-5, 2.3e-5])
    force = np.array([2e-16, 7e-16])
    mobility = get_aerodynamic_mobility(radius, slip, viscosity)
    speed = force * mobility
    back_calculated_force = 3 * np.pi * (2 * radius) * viscosity * speed / slip
    np.testing.assert_allclose(back_calculated_force, force, rtol=3e-15, atol=0)


def test_inertia_time_at_fixed_dynamic_viscosity():
    """The Stokes e-folding time depends on dynamic viscosity.

    OpenStax (2012), College Physics §12.6, gives Stokes drag on a
    continuum sphere. Solving Newton's law with linear drag gives an
    e-folding time of mass over drag coefficient. Synthetic gas density
    and kinematic viscosity vary reciprocally at fixed dynamic viscosity.
    https://openstax.org/books/college-physics/pages/12-6-motion-of-an-object-in-a-viscous-fluid
    """
    radius = 8e-6
    particle_density = 1500.0
    gas_density = np.array([0.9, 1.2, 1.8])
    dynamic_viscosity = 1.8e-5
    viscosity = dynamic_viscosity / gas_density
    mass = (4 * np.pi * radius**3 / 3) * particle_density
    drag_per_speed = 6 * np.pi * dynamic_viscosity * radius
    actual = get_particle_inertia_time(
        radius, particle_density, gas_density, viscosity
    )
    np.testing.assert_allclose(
        actual, mass / drag_per_speed, rtol=3e-15, atol=0
    )


def test_mean_thermal_speed_is_first_maxwell_speed_moment():
    """Integrate the Maxwell–Boltzmann speed distribution for the mean.

    OpenStax (2016), University Physics Vol. 2 §2.4, gives the normalized
    speed distribution. With x = v/sqrt(kT/m), the mean of x is the
    ratio of the third and second moments of exp(-x²/2) on [0, inf).
    Synthetic nanoparticle masses and temperatures set the m/s scaling.
    The Boltzmann constant is exact in NIST's 2022 CODATA adjustment.
    https://openstax.org/books/university-physics-volume-2/pages/2-4-distribution-of-molecular-speeds
    https://physics.nist.gov/cgi-bin/cuu/Value?k
    """
    mass = np.array([2e-20, 8e-20])
    temperature = np.array([[260.0], [320.0]])
    numerator, _ = quad(
        lambda x: x**3 * np.exp(-(x**2) / 2),
        0,
        np.inf,
        epsabs=2e-13,
        epsrel=2e-13,
    )
    normalizer, _ = quad(
        lambda x: x**2 * np.exp(-(x**2) / 2),
        0,
        np.inf,
        epsabs=2e-13,
        epsrel=2e-13,
    )
    expected = (
        numerator / normalizer * np.sqrt(1.380649e-23 * temperature / mass)
    )
    np.testing.assert_allclose(
        get_mean_thermal_speed(mass, temperature), expected, rtol=3e-13, atol=0
    )


def test_reynolds_similarity_with_distinct_local_kinematic_viscosities():
    """Match three sphere Reynolds numbers through dynamic similarity.

    OpenStax (2012), College Physics §12.6, defines sphere Reynolds
    number using diameter and speed relative to the fluid. Choose
    synthetic radii and speeds so diameter times speed is one tenth
    of the independently prescribed kinematic viscosity in each gas.
    https://openstax.org/books/college-physics/pages/12-6-motion-of-an-object-in-a-viscous-fluid
    """
    radii = np.array([25e-6, 100e-6, 200e-6])
    speeds = np.array([0.03, 0.01, 0.006])
    viscosity = np.array([1.5e-5, 2.0e-5, 2.4e-5])
    result = get_particle_reynolds_number(radii, speeds, viscosity)
    np.testing.assert_allclose(result, 0.1, rtol=3e-15, atol=0)
