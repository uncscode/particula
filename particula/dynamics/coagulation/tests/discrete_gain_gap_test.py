"""Discrete Brownian coagulation after growth toward an empty bin."""

from fractions import Fraction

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
    get_coagulation_loss_rate_discrete,
)
from particula.dynamics.coagulation.coagulation_rate import _gain_per_radius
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


def _scaled_gap(fraction, loss_scale):
    """Keep the density spline finite near the integrated rate limit."""
    box, growth, dt = _box(64, fraction, 0.25)
    growth.execute(box, time_step=dt)
    particle = box.particles
    number = particle.population[0] / 0.25
    kernel = BrownianCoagulationStrategy("discrete").kernel(
        particle, 298.15, 101325.0
    )
    # Stretch the radius coordinate so the spline inputs remain finite.
    radius = particle.radii[0] * 1e10
    kernel *= (loss_scale / (number @ kernel @ number)) * 1e308
    widths = np.diff(
        np.r_[radius[0], (radius[:-1] + radius[1:]) / 2, radius[-1]]
    )
    return radius, number, kernel, widths


def test_overflow_restoring_discrete_bin_width():
    """Reject overflow of an individual birth before marking gain."""
    radius, number, kernel, widths = _scaled_gap(0.995, 0.1)
    # Inspect the unweighted spline before either public balance check.
    density = _gain_per_radius(radius, number / widths, kernel)
    assert np.all(np.isfinite(density))
    assert (density / 1e308 * widths).max() > np.finfo(float).max / 1e308
    with pytest.raises(ValueError, match="finite"):
        get_coagulation_gain_rate_continuous(radius, number / widths, kernel)
    with citations.collect() as run, pytest.raises(ValueError, match="finite"):
        get_coagulation_gain_rate_discrete(radius, number, kernel)
    assert not run.cite().snapshots()


@pytest.mark.parametrize("loss_scale", [1.5, 1.9])
def test_finite_bins_with_overflowing_totals(loss_scale):
    """Reject overflow in births alone or in both sides of the balance."""
    radius, number, kernel, widths = _scaled_gap(0.95, loss_scale)
    loss = (kernel * np.outer(number, number)).sum(axis=0)
    births = _gain_per_radius(radius, number / widths, kernel) * widths
    assert np.all(np.isfinite(loss)) and np.all(np.isfinite(births))
    limit = np.finfo(float).max / 1e308
    np.testing.assert_allclose((loss / 1e308).sum(), loss_scale, rtol=1e-14)
    assert (births / 1e308).sum() > max(limit, loss_scale)
    with pytest.raises(ValueError, match="finite"):
        get_coagulation_gain_rate_continuous(radius, number / widths, kernel)
    with pytest.raises(ValueError, match="finite"):
        get_coagulation_gain_rate_discrete(radius, number, kernel)


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize(
    "radius,density,weight,dt",
    [
        (np.geomspace(1e-9, 1e-7, 32), 1e-162, 1e300, 1e-141),
        (np.arange(1.0, 5.0) * 100, 1e155, 1e-10, 1e-148),
    ],
)
def test_extreme_pair_product_preserves_finite_weighted_rate(
    mode, radius, density, weight, dt
):
    """Equal weighted pair rates must give equal births and parent losses."""
    number = np.full_like(radius, density)
    kernel = np.full((radius.size, radius.size), weight)
    # Multiply the kernel by one density first to form an independent
    # oracle. Squaring density alone would underflow or overflow.
    pair_rate = (weight * density) * density
    expected_gain = get_coagulation_gain_rate_discrete(
        radius, np.ones_like(radius), np.full_like(kernel, pair_rate)
    )
    gain = get_coagulation_gain_rate_discrete(radius, number, kernel)
    np.testing.assert_allclose(gain, expected_gain, rtol=1e-13, atol=0)

    class FixedKernel(BrownianCoagulationStrategy):
        def kernel(self, *args, **kwargs):
            return kernel.copy()

    particle = ParticleData(
        masses=(4 * np.pi / 3 * 1000 * radius**3)[None, :, None],
        population=number[None].copy(),
        charge=np.zeros((1, radius.size)),
        density=np.array([1000.0]),
        volume=np.ones(1),
        distribution_type="discrete",
    )
    strategy = FixedKernel("discrete")
    loss = strategy.loss_rate(particle, kernel, algorithm_mode=mode)
    expected_loss = radius.size * pair_rate
    np.testing.assert_allclose(loss, expected_loss, rtol=1e-14, atol=0)
    strategy.step(particle, 298.15, 101325.0, dt, algorithm_mode=mode)
    assert 0 < particle.number_density[0] < number.sum()
    np.testing.assert_allclose(
        particle.population[0],
        number + dt * (expected_gain - expected_loss),
        rtol=1e-13,
        atol=0,
    )


def test_reference_loss_scales_pairs_individually_across_batches():
    """Tiny, huge and empty bins can coexist in one outer product."""
    number = np.zeros(35)
    number[[0, 32]] = [1e-162, 1e155]
    kernel = np.zeros((35, 35))
    kernel[0, 0] = 1e300
    kernel[32, 32] = 1e-10
    kernel[0, 32] = kernel[32, 0] = 1e-17
    kernel[32, 34] = kernel[34, 32] = 1e308
    expected = np.zeros_like(number)
    expected[[0, 32]] = [2e-24, 1e300]
    with citations.collect() as run:
        loss = get_coagulation_loss_rate_discrete(
            number, kernel, algorithm_mode="reference"
        )
    np.testing.assert_allclose(loss, expected, rtol=1e-14, atol=0)
    assert run.cite().snapshots()[0].data()["observed"] == [
        "coagulation.discrete.loss.outer"
    ]


@pytest.mark.parametrize(
    "density,weight,expected", [(1e-162, 1e300, 1e-24), (1e155, 1e-10, 1e300)]
)
def test_extreme_pair_preserves_rounding_of_unrelated_loss(
    density, weight, expected
):
    """An extreme self-pair must not change other pairs' last bit."""
    tiny = np.finfo(np.float64).smallest_subnormal
    number = np.array([1.0, np.nextafter(1 / 6, np.inf), density])
    kernel = np.zeros((3, 3))
    kernel[0, 1] = kernel[1, 0] = 3 * tiny
    kernel[2, 2] = weight
    # Three times the second count is just above one half. The weighted
    # pair rounds up to one subnormal unit when rounded only once.
    for mode in ("reference", "optimized"):
        loss = get_coagulation_loss_rate_discrete(
            number, kernel, algorithm_mode=mode
        )
        np.testing.assert_array_equal(loss[:2], [tiny, tiny])
        np.testing.assert_allclose(loss[2], expected, rtol=1e-14, atol=0)


def test_subnormal_pair_with_an_inactive_neighbor():
    """An unrelated underflow must preserve the same two removals and birth."""
    t = np.ldexp(1.0, -537)
    radius = np.geomspace(1e-10, 1e-8, 4)
    kernel = np.zeros((4, 4))
    kernel[0, 1] = kernel[1, 0] = np.nextafter(1 / 6, np.inf)
    # The exact pair is three subnormal units times a weight just above
    # 1/6. Rounding once gives one unit, not the tie at half a unit.
    unit = np.finfo(float).smallest_subnormal
    for neighbor in (0.0, 1e-162):
        number = np.array([t, 3 * t, neighbor, 0.0])
        gain = get_coagulation_gain_rate_discrete(radius, number, kernel)
        loss = get_coagulation_loss_rate_discrete(
            number, kernel, algorithm_mode="reference"
        )
        np.testing.assert_array_equal(gain, [0.0, unit, 0.0, 0.0])
        np.testing.assert_array_equal(loss, [unit, unit, 0.0, 0.0])


@pytest.mark.parametrize(
    "density,weight,finite",
    [
        ("0x1.c621fbcd16d92p+520", "0x1.4565c434d7383p-18", True),
        ("0x1.0520a8b493c04p+520", "0x1.ec1701926560ep-17", False),
    ],
)
def test_pair_rounding_at_overflow_boundary(density, weight, finite):
    """The exact product determines which side of overflow the pair is on."""
    radius = np.linspace(1e50, 1.2e50, 4)
    number = np.array([float.fromhex(density), 0.0, 0.0, 0.0])
    kernel = np.zeros((4, 4))
    kernel[0, 0] = float.fromhex(weight)
    exact = Fraction(number[0]) ** 2 * Fraction(kernel[0, 0])
    if finite:
        assert float(exact) == np.finfo(float).max
        gain = get_coagulation_gain_rate_discrete(radius, number, kernel)
        np.testing.assert_array_equal(gain, np.zeros(4))
        loss = get_coagulation_loss_rate_discrete(
            number, kernel, algorithm_mode="reference"
        )
        np.testing.assert_array_equal(loss, [float(exact), 0.0, 0.0, 0.0])
    else:
        with pytest.raises(OverflowError):
            float(exact)
        with pytest.raises(ValueError, match="finite"):
            get_coagulation_gain_rate_discrete(radius, number, kernel)
        with np.errstate(over="raise"), pytest.raises(FloatingPointError):
            get_coagulation_loss_rate_discrete(
                number, kernel, algorithm_mode="reference"
            )
