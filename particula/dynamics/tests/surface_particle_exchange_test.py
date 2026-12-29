"""Independent air and surface balances for discrete particle exchange."""

import numpy as np
import pytest
from particula.dynamics import SurfaceParticleExchange
from particula.dynamics.tests.multibox_runnable_test import batch
from particula.dynamics.tests.native_runnable_test import state
from particula.particles import (
    ParticleData,
    get_particle_settling_velocity_via_system_state,
)
from scipy.linalg import expm


def exchange(**options):
    """Build two contrasting bins with explicit example coefficients."""
    inputs = dict(
        surface_area=2.5,
        initial_stock=[0.0, 6.0],
        deposition_rate=[0.5, 1.0],
        return_rate=[0.25, 0.125],
    )
    return SurfaceParticleExchange(**(inputs | options))


def test_closed_exchange_conserves_each_bin_and_material():
    """Two volumes have distinct tendencies but the same count balance."""
    aerosol = batch(state(0.25, "discrete"))
    particles = aerosol.particles
    air = particles.population
    air[1, 1] = 0
    stock = np.array([[0.0, 6.0], [8.0, 2.0]])
    lift = np.array([0.25, 0.125])
    process = exchange(initial_stock=stock, return_rate=lift)
    total = air + 2.5 * stock
    masses = particles.masses.copy()
    charge = particles.charge.copy()
    gas = aerosol.gas.concentration.copy()
    expected_rate = (2.5 * stock * lift - air * [0.5, 1]) / np.array(
        [[0.25], [4]]
    )
    stock[:] = -1
    lift[:] = 0
    process.surface_stock[:] = 0
    np.testing.assert_array_equal(process.rate(aerosol), expected_rate)
    initial = air.copy()
    for dt in (0.0, 0.4, 4.0, 1e5):
        assert process.execute(aerosol, dt, sub_steps=3) is aerosol
        landed = 2.5 * process.surface_stock
        assert particles.population is air
        assert np.all(air >= 0) and np.all(landed >= 0)
        np.testing.assert_allclose(air + landed, total, rtol=3e-15, atol=0)
        np.testing.assert_allclose(
            particles.species_mass_inventory
            + (landed[..., None] * masses).sum(axis=1),
            (total[..., None] * masses).sum(axis=1),
            rtol=3e-15,
            atol=0,
        )
        np.testing.assert_array_equal(particles.masses, masses)
        np.testing.assert_array_equal(particles.charge, charge)
        np.testing.assert_array_equal(aerosol.gas.concentration, gas)
        if dt == 0:
            np.testing.assert_array_equal(air, initial)
        else:
            assert air[1, 1] > 0 and landed[0, 0] > 0
    np.testing.assert_allclose(air, total / [3, 9], rtol=4e-15, atol=0)


@pytest.mark.parametrize(
    "down,back,ventilation,dt",
    [
        (0.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.3, 1.0),
        (0.7, 0.0, 0.0, 60.0),
        (0.0, 0.9, 0.0, 60.0),
        (0.0, 0.1, 0.1, 10.0),  # repeated eigenvalue
        (1e-16, 0.1, 0.1, 10.0),
        (0.5, 0.2, 0.0, 1e-16),
        (0.5, 0.2, 0.0, 1.0),
        (0.1, 0.9, 0.2, 3.0),
        (1.0, 0.15, 0.4, 7.0),
    ],
)
def test_two_independent_columns_of_matrix_exponential(
    down, back, ventilation, dt
):
    """Start one bin entirely aloft and the other entirely on the surface."""
    aerosol = state(4.0, "discrete")
    aerosol.particles.population[:] = [2.0, 0.0]
    process = exchange(
        deposition_rate=[down] * 2,
        return_rate=[back] * 2,
        ventilation_rate=ventilation,
    )
    expected = expm(np.array([[-down - ventilation, back], [down, -back]]) * dt)
    process.execute(aerosol, dt)
    result = np.vstack(
        (aerosol.particles.population, 2.5 * process.surface_stock)
    )
    np.testing.assert_allclose(result, expected * [2, 15], rtol=3e-13, atol=0)


def test_ventilation_leaves_isolated_surface_untouched():
    """Clean exhaust removes only airborne particles and leaves gas alone."""
    aerosol = state(0.25, "discrete")
    process = exchange(
        surface_area=0.1,
        initial_stock=[3.0, 6.0],
        deposition_rate=[0, 0],
        return_rate=[0, 0],
        ventilation_rate=0.5,
    )
    stock = process.surface_stock
    gas = aerosol.gas.concentration.copy()
    np.testing.assert_array_equal(process.rate(aerosol), [[-4.0, -4.0]])
    process.execute(aerosol, 2.0)
    np.testing.assert_array_equal(process.surface_stock, stock)
    np.testing.assert_array_equal(aerosol.gas.concentration, gas)
    np.testing.assert_allclose(
        aerosol.particles.population, 2 * np.exp(-1), rtol=1e-15, atol=0
    )


def test_ventilated_room_and_post_burst_level():
    """Reproduce Theory §5.4.3 in seconds, including the 1000 h check."""
    diameter = np.array([1e-6, 5e-6, 20e-6])
    mass = 2000 * np.pi / 6 * diameter**3
    volume, area = 50.0, 20.0
    speed = get_particle_settling_velocity_via_system_state(
        diameter / 2, np.full(3, 2000.0), 298.15, 101325
    )
    down = speed * area / volume
    back = np.array([2e-5, 8e-5, 4e-4]) / 3600
    vent = 1 / 3600
    aerosol = state(volume, "discrete")
    aerosol.particles = ParticleData(
        masses=mass[None, :, None],
        density=np.array([2000.0]),
        population=np.zeros((1, 3)),
        charge=np.zeros((1, 3)),
        volume=np.array([volume]),
        distribution_type="discrete",
    )
    inputs = dict(
        surface_area=area,
        deposition_rate=down,
        return_rate=back,
        ventilation_rate=vent,
    )
    process = SurfaceParticleExchange(initial_stock=np.ones(3) / area, **inputs)
    elapsed = 1000 * 3600
    process.execute(aerosol, elapsed)
    air = aerosol.particles.population[0]
    floor = process.surface_stock[0] * area
    for i in range(3):
        matrix = np.array([[-down[i] - vent, back[i]], [down[i], -back[i]]])
        np.testing.assert_allclose(
            [air[i], floor[i]],
            expm(matrix * elapsed) @ [0, 1],
            rtol=1e-11,
            atol=0,
        )
    # The published "lost" rates include the grains still in air.
    np.testing.assert_allclose(
        -np.log(air + floor) / 1000,
        [1.82e-5, 2.49e-5, 1.13e-5],
        rtol=0.005,
        atol=0,
    )

    # Start just after the six-minute burst. Allow the returned deposit
    # to evolve and evaluate Eq. 5.4.3.2 with the actual remaining stock.
    stock = 1e-4 * np.array([0.05, 0.25, 0.70]) / mass
    peak = (
        np.array([8e5, 8e4, 800])
        * -np.expm1(-(down + vent) * 360)
        / (down + vent)
    )
    air[:] = peak * volume
    process = SurfaceParticleExchange(initial_stock=stock, **inputs)
    process.execute(aerosol, 24 * 3600, sub_steps=24)
    fed = back * process.surface_stock * area / volume / (down + vent)
    np.testing.assert_allclose(
        aerosol.particles.slot_concentration_density, fed, rtol=2e-5, atol=0
    )


@pytest.mark.parametrize(
    "options",
    [
        dict(surface_area=0),
        dict(surface_area=[1.0]),
        dict(ventilation_rate=[1.0]),
        dict(ventilation_rate=-1),
        dict(initial_stock=[]),
        dict(initial_stock=[-1, 0]),
        dict(initial_stock=np.ones((1, 2, 1))),
        dict(return_rate=[np.inf, 0]),
        dict(return_rate=[False, True]),
        dict(deposition_rate=[np.nan, 1]),
        dict(deposition_rate=[1]),
        dict(return_rate=np.ma.array([1, 2], mask=[False, True])),
    ],
)
def test_reject_invalid_inputs(options):
    """Invalid coefficients or geometry cannot define an exchange."""
    with pytest.raises(ValueError):
        exchange(**options)


@pytest.mark.parametrize("kind", ["continuous_pdf", "particle_resolved"])
def test_discrete_only(kind):
    """Neither a radius density nor a resolved slot is a count bin."""
    with pytest.raises(ValueError, match="discrete"):
        exchange().execute(state(1.0, kind), 1.0)


@pytest.mark.parametrize("field", ["masses", "charge", "density"])
def test_reject_reinterpreting_a_deposit(field):
    """A later process cannot silently change the grains on the floor."""
    aerosol = state(0.25, "discrete")
    process = exchange()
    process.execute(aerosol, 1.0)
    air = aerosol.particles.population.copy()
    stock = process.surface_stock
    getattr(aerosol.particles, field).flat[0] *= 2
    with pytest.raises(ValueError, match="fixed bin"):
        process.rate(aerosol)
    with pytest.raises(ValueError, match="fixed bin"):
        process.execute(aerosol, 1.0)
    np.testing.assert_array_equal(aerosol.particles.population, air)
    np.testing.assert_array_equal(process.surface_stock, stock)


def test_rejections_preserve_both_stocks():
    """A failure in the second box cannot publish changes to the first."""
    aerosol = batch(state(0.25, "discrete"))
    air = aerosol.particles.population.copy()
    with pytest.raises(ValueError, match="boxes and bins"):
        exchange().execute(aerosol, 1)
    process = exchange(initial_stock=[[1, 1], [1, 1e308]])
    stock = process.surface_stock
    with pytest.raises(FloatingPointError):
        process.execute(aerosol, 1)
    aerosol.particles.masses[1, 0] = 0
    with pytest.raises(ValueError, match="positive grain mass"):
        process.execute(aerosol, 1)
    np.testing.assert_array_equal(aerosol.particles.population, air)
    np.testing.assert_array_equal(process.surface_stock, stock)
