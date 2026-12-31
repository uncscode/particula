"""Discrete Brownian coagulation after growth toward an empty bin."""

import numpy as np
import pytest
from particula import Aerosol, citations
from particula.dynamics import (
    BrownianCoagulationStrategy,
    Coagulation,
    CondensationIsothermal,
    MassCondensation,
    get_coagulation_gain_rate_continuous,
    get_coagulation_gain_rate_discrete,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.gas import (
    ConstantVaporPressureStrategy,
    EnvironmentData,
    GasData,
)
from particula.particles import (
    ActivityIdealMass,
    ParticleData,
    SurfaceStrategyVolume,
)


def _box(size, fraction, volume, kind="discrete", floor=0.0):
    """Choose the duration to close a fraction of the first gap interval."""
    grid = np.geomspace(10e-9, 500e-9, size)
    widths = np.diff(np.r_[grid[0], (grid[:-1] + grid[1:]) / 2, grid[-1]])
    pdf = sum(
        number
        * np.exp(-0.5 * (np.log(grid / mode) / sigma) ** 2)
        / (grid * sigma * np.sqrt(2 * np.pi))
        for number, mode, sigma in [(1e12, 42e-9, 0.25), (1e9, 220e-9, 0.2)]
    )
    gap = (grid > 50e-9) & (grid < 150e-9)
    pdf[gap] = floor
    scale = 4 * np.pi / 3 * 1000
    particles = ParticleData(
        masses=(scale * grid**3)[None, :, None],
        population=volume * (pdf * widths if kind == "discrete" else pdf)[None],
        charge=np.zeros((1, size)),
        density=np.array([1000.0]),
        volume=np.array([volume]),
        distribution_type=kind,
        radius_grid=grid if kind == "continuous_pdf" else None,
    )
    gas = GasData(
        ["org"], np.array([0.1]), np.array([[2e-5]]), np.array([True])
    )
    growth = CondensationIsothermal(
        molar_mass=0.1,
        diffusion_coefficient=1e-5,
        accommodation_coefficient=1.0,
        activity_strategy=ActivityIdealMass(),
        surface_strategy=SurfaceStrategyVolume(
            surface_tension=0.03, density=1000
        ),
        vapor_pressure_strategy=ConstantVaporPressureStrategy(1e-7),
        species_map=CondensationSpeciesMap(("org",), ((0, 0),)),
    )
    edge = np.flatnonzero(gap)[0] - 1
    rate = growth.mass_transfer_rate(particles, gas, 298.15, 101325.0)[edge, 0]
    target = grid[edge] + fraction * (grid[edge + 1] - grid[edge])
    duration = (scale * target**3 - particles.masses[0, edge, 0]) / rate
    box = Aerosol(
        particles=particles,
        gas=gas,
        environment=EnvironmentData([298.15], [101325.0], [[1.0]]),
    )
    return box, MassCondensation(growth), float(duration)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "size,fraction,volume",
    [(64, 0.95, 4.0), (64, 0.995, 0.25), (256, 0.995, 0.25)],
)
def test_reject_number_source_before_updating_population(
    mode, size, fraction, volume
):
    """Two parents are removed per pair, even at a compressed gap."""
    box, growth, dt = _box(size, fraction, volume)
    particle = box.particles
    population = particle.population.copy()
    empty = population[0] == 0
    empty_masses = particle.masses[0, empty].copy()
    initial = particle.species_mass_inventory.copy()
    gas = box.gas.concentration.copy()
    growth.execute(box, time_step=dt)
    np.testing.assert_array_equal(particle.population, population)
    np.testing.assert_array_equal(particle.masses[0, empty], empty_masses)
    np.testing.assert_allclose(
        particle.species_mass_inventory - initial,
        (gas - box.gas.concentration) * volume,
        rtol=1e-12,
        atol=0,
    )
    radii = particle.radii[0]
    assert np.all(np.diff(radii) > 0)
    masses = particle.masses.copy()
    strategy = BrownianCoagulationStrategy("discrete")
    kernel = strategy.kernel(particle, 298.15, 101325.0, algorithm_mode=mode)
    number = population[0] / volume
    events = kernel * np.outer(number, number) / 2
    loss = strategy.loss_rate(particle, kernel, algorithm_mode=mode)
    np.testing.assert_allclose(loss.sum(), 2 * events.sum(), rtol=1e-14, atol=0)
    mass = masses[0, :, 0]
    assert (
        events[np.add.outer(mass, mass) > mass[-1]].sum() < 1e-6 * events.sum()
    )

    with citations.collect() as run, pytest.raises(ValueError, match="number"):
        get_coagulation_gain_rate_discrete(radii, number, kernel)
    assert not run.cite().snapshots()
    with citations.collect() as run, pytest.raises(ValueError, match="number"):
        Coagulation(strategy, algorithm_mode=mode).execute(box, time_step=dt)
    assert not run.cite().snapshots()
    np.testing.assert_array_equal(particle.population, population)
    np.testing.assert_array_equal(particle.masses, masses)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "kind,floor", [("discrete", 1e-20), ("continuous_pdf", 0.0)]
)
def test_four_split_controls_lose_number(mode, kind, floor):
    """The tiny floor is a diagnostic control for moving all discrete bins."""
    volume = 0.25
    box, growth, dt = _box(64, 0.995, volume, kind, floor)
    particle = box.particles
    initial = particle.species_mass_inventory.copy()
    gas = box.gas.concentration.copy()
    number = particle.number_density[0]
    collisions = Coagulation(
        BrownianCoagulationStrategy(kind), algorithm_mode=mode
    )
    (growth | collisions).execute(box, time_step=4 * dt, sub_steps=4)
    assert 0 < particle.number_density[0] < number
    # Bound the residual relative to transferred material in this fixture.
    np.testing.assert_allclose(
        particle.species_mass_inventory - initial,
        (gas - box.gas.concentration) * volume,
        rtol=1e-6,
        atol=0,
    )


@pytest.mark.parametrize(
    "fraction,sizes",
    [
        (0.5, (64, 128, 256)),
        (0.93, (64, 128, 256, 512)),
        (0.95, (128, 256, 512)),
    ],
)
def test_number_and_mass_errors_under_refinement(fraction, sizes):
    """Measure both errors even when global particle number decreases."""
    strategy = BrownianCoagulationStrategy("discrete")
    errors = []
    for size in sizes:
        box, growth, dt = _box(size, fraction, 0.25)
        growth.execute(box, time_step=dt)
        particle = box.particles
        number = particle.population[0] / 0.25
        kernel = strategy.kernel(particle, 298.15, 101325.0)
        events = kernel * np.outer(number, number) / 2
        mass = particle.masses[0, :, 0]
        products = np.add.outer(mass, mass)
        escaped = products > mass[-1]
        expected_loss = events.sum() + events[escaped].sum()
        transfer = events * products
        rate = strategy.net_rate(particle, 298.15, 101325.0)
        assert rate.sum() < 0
        errors.append(
            [
                abs(-rate.sum() / expected_loss - 1),
                abs(rate @ mass + transfer[escaped].sum()) / transfer.sum(),
            ]
        )
    assert np.all(np.diff(errors, axis=0) < 0)
    if fraction == 0.5:
        assert np.all(np.array(errors[-1]) < 0.02)
    else:
        # At stronger compression the first accepted grid can create as
        # much mass as the parents transfer. Check improvement separately
        # from the sign test, without treating that coarse error as valid.
        assert np.all(np.array(errors[-1]) < np.array(errors[0]) / 4)


def test_empty_partner_cannot_hide_a_number_source():
    """The only populated pair removes four parents per unit time."""
    radius = np.array([1.0, 1.00001, 2.0, 3.0])
    number = np.array([2.0, 0.0, 0.0, 0.0])
    kernel = np.ones((4, 4))
    kernel[0, 1] = kernel[1, 0] = 1e308
    assert (np.outer(number, number) * kernel).sum() == 4.0
    with pytest.raises(ValueError, match="increase particle number"):
        get_coagulation_gain_rate_discrete(radius, number, kernel)


@pytest.mark.parametrize("fraction", [0.5, 0.995])
def test_reference_step_ignores_large_kernel_at_empty_partner(fraction):
    """A finite kernel change with zero pair weight must have no effect."""
    box, growth, dt = _box(64, fraction, 0.25)
    growth.execute(box, time_step=dt)
    particle = box.particles
    before = particle.population.copy()
    number = before[0] / 0.25
    reference = BrownianCoagulationStrategy("discrete")
    kernel = reference.kernel(
        particle, 298.15, 101325.0, algorithm_mode="reference"
    )
    assert number[23] > 0 and number[26] == 0

    kernel[23, 26] = kernel[26, 23] = 1e308

    class FixedKernel(BrownianCoagulationStrategy):
        def kernel(self, *args, **kwargs):
            return kernel.copy()

    step = Coagulation(FixedKernel("discrete"), algorithm_mode="reference")
    if fraction == 0.5:
        rate = reference.net_rate(
            particle, 298.15, 101325.0, algorithm_mode="reference"
        )
        assert rate.sum() < 0
        step.execute(box, time_step=dt)
        np.testing.assert_allclose(
            particle.population, before + rate * dt * 0.25, rtol=1e-14, atol=0
        )
    else:
        with pytest.raises(ValueError, match="increase particle number"):
            step.execute(box, time_step=dt)
        np.testing.assert_array_equal(particle.population, before)


def test_gain_helper_keeps_broadcast_inputs():
    """Standalone gain accepts row counts and constant kernel weights."""
    radius = np.arange(1.0, 6.0)
    number = radius.copy()
    kernel = np.ones((5, 5))
    expected = get_coagulation_gain_rate_discrete(radius, number, kernel)
    for counts in (number, number.tolist(), tuple(number), number[None]):
        for weights in (kernel, np.array(1.0), np.ones((1, 1))):
            np.testing.assert_array_equal(
                get_coagulation_gain_rate_discrete(radius, counts, weights),
                expected,
            )


def test_nonfinite_parent_loss_cannot_admit_a_finite_gain():
    """The density spline is finite but the integrated pair sum overflows."""
    radius = np.linspace(100.0, 120.0, 4)
    with citations.collect() as run, pytest.raises(ValueError, match="finite"):
        get_coagulation_gain_rate_discrete(
            radius, np.ones(4), np.full((4, 4), 2e307)
        )
    assert not run.cite().snapshots()


@pytest.mark.parametrize("loss_scale", [1.5, 1.9])
def test_finite_bins_with_overflowing_totals(loss_scale):
    """Reject overflow in births alone or in both sides of the balance."""
    box, growth, dt = _box(64, 0.95, 0.25)
    growth.execute(box, time_step=dt)
    particle = box.particles
    number = particle.population[0] / 0.25
    kernel = BrownianCoagulationStrategy("discrete").kernel(
        particle, 298.15, 101325.0
    )
    # Stretch the radius coordinate so the spline inputs remain finite.
    radius = particle.radii[0] * 1e10
    kernel *= (loss_scale / (number @ kernel @ number)) * 1e308
    loss = (kernel * np.outer(number, number)).sum(axis=0)
    widths = np.diff(
        np.r_[radius[0], (radius[:-1] + radius[1:]) / 2, radius[-1]]
    )
    births = (
        get_coagulation_gain_rate_continuous(radius, number / widths, kernel)
        * widths
    )
    assert np.all(np.isfinite(loss)) and np.all(np.isfinite(births))
    limit = np.finfo(float).max / 1e308
    np.testing.assert_allclose((loss / 1e308).sum(), loss_scale, rtol=1e-14)
    assert (births / 1e308).sum() > max(limit, loss_scale)
    with pytest.raises(ValueError, match="finite"):
        get_coagulation_gain_rate_discrete(radius, number, kernel)
