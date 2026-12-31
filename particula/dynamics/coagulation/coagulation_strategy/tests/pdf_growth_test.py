"""Continuous coagulation after growth changes the physical size grid."""

import numpy as np
import numpy.testing as npt
import pytest
from particula.dynamics import (
    BrownianCoagulationStrategy,
    CondensationIsothermal,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.gas import ConstantVaporPressureStrategy, GasData
from particula.particles import (
    ActivityIdealMass,
    ParticleData,
    SurfaceStrategyVolume,
)


def _after_growth(nodes, volume):
    """Grow a 30 nm mode for four seconds in a closed box."""
    grid = np.geomspace(2e-9, 1e-6, nodes)
    pdf = 1e12 * np.exp(-0.5 * (np.log(grid / 30e-9) / 0.35) ** 2)
    pdf /= grid * 0.35 * np.sqrt(2 * np.pi)
    particles = ParticleData(
        masses=(4 * np.pi / 3 * 1000 * grid**3)[None, :, None],
        population=(volume * pdf)[None],
        charge=np.zeros((1, nodes)),
        density=np.array([1000.0]),
        volume=np.array([volume]),
        distribution_type="continuous_pdf",
        radius_grid=grid,
    )
    gas = GasData(["org"], [0.1], [[2e-7]], [True])
    growth = CondensationIsothermal(
        molar_mass=0.1,
        diffusion_coefficient=1e-5,
        accommodation_coefficient=1.0,
        activity_strategy=ActivityIdealMass(),
        surface_strategy=SurfaceStrategyVolume(
            surface_tension=0.03, density=1000.0
        ),
        vapor_pressure_strategy=ConstantVaporPressureStrategy(1e-7),
        species_map=CondensationSpeciesMap(("org",), ((0, 0),)),
    )
    initial = np.trapezoid(particles.masses[0, :, 0] * pdf, grid) + 2e-7
    for _ in range(20):
        growth.step(particles, gas, 298.15, 101325.0, 0.2)
    assert np.ptp(particles.radii[0] / grid) > 1
    npt.assert_array_equal(particles.population[0], volume * pdf)
    return particles, gas, initial * volume


def _coagulate(nodes, dt):
    """Compare first-step escape and the final closed-box budget."""
    volume = 0.25
    particles, gas, initial = _after_growth(nodes, volume)
    grid = particles.radius_grid.copy()
    mass = particles.masses[0, :, 0].copy()
    vapor = gas.concentration.item() * volume
    before = np.trapezoid(particles.population[0] * mass, grid)
    npt.assert_allclose(before + vapor, initial, rtol=1e-13, atol=0)
    strategy = BrownianCoagulationStrategy("continuous_pdf")
    kernel = strategy.kernel(particles, 298.15, 101325.0)
    edges = np.r_[grid[0], (grid[:-1] + grid[1:]) / 2, grid[-1]]
    counts = particles.population[0] * np.diff(edges)
    pairs = 0.5 * dt / volume * np.outer(counts, counts) * kernel
    products = np.add.outer(mass, mass)
    escaped = products > mass[-1]
    overflow = (pairs[escaped] * products[escaped]).sum()
    assert overflow < 1e-15 * before
    strategy.step(particles, 298.15, 101325.0, dt)
    number = np.trapezoid(particles.population[0], grid)
    npt.assert_allclose(
        counts.sum() - number,
        pairs.sum() + pairs[escaped].sum(),
        rtol=1e-11,
        atol=0,
    )
    change = before - np.trapezoid(particles.population[0] * mass, grid)
    assert abs(change - overflow) < 1e-12 * (pairs * products).sum()
    for _ in range(round(120 / dt) - 1):
        strategy.step(particles, 298.15, 101325.0, dt)
    npt.assert_array_equal(particles.radius_grid, grid)
    npt.assert_array_equal(particles.masses[0, :, 0], mass)
    assert gas.concentration.item() * volume == vapor
    after = np.trapezoid(particles.population[0] * mass, grid)
    npt.assert_allclose(after, before, rtol=1e-13, atol=0)
    npt.assert_allclose(after + vapor, initial, rtol=1e-13, atol=0)
    # Normalize out the initial log-grid quadrature error.
    return np.trapezoid(particles.population[0], grid) / counts.sum()


def test_sequential_pdf_budget_and_refinement():
    """Retained number converges under grid and Euler step refinement."""
    coarse = _coagulate(128, 5.0)
    middle = _coagulate(256, 5.0)
    fine = _coagulate(512, 5.0)
    half = _coagulate(256, 2.5)
    quarter = _coagulate(256, 1.25)
    assert 0 < fine < 1
    assert abs(fine - middle) < 0.4 * abs(middle - coarse)
    assert abs(quarter - half) < 0.6 * abs(half - middle)


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_distorted_pdf_assigns_pair_volumes_and_omits_overflow(mode):
    """Check exact, split and escaped births for a uniform mixture."""
    grid = np.array([1, 2, 4, 8]) * 1e-8
    widths = np.array([0.5, 1.5, 3, 2]) * 1e-8
    # Binary scaling keeps the two exact hits at 5 and 8 unambiguous.
    volume = np.array([2, 3, 5, 8]) * 2.0**-70
    density = np.array([1024.0, 2048.0])
    mass = volume[:, None] * density / 2
    particles = ParticleData(
        masses=mass[None],
        population=(4.0 * 1e10 / widths)[None],
        charge=np.zeros((1, 4)),
        density=density,
        volume=np.array([4.0]),
        distribution_type="continuous_pdf",
        radius_grid=grid,
    )
    strategy = BrownianCoagulationStrategy("continuous_pdf")
    kernel = np.full((4, 4), 1e-15)
    # Each unlike pair contributes one unit, each self-pair half a unit.
    # 2+2 splits evenly, 2+3 hits 5, 2+5 and 3+3 split between 5 and 8,
    # 3+5 hits 8. All remaining collisions escape.
    expected = np.array(
        [0, 1 / 4, 1 / 4 + 1 + 1 / 3 + 1 / 3, 2 / 3 + 1 / 6 + 1]
    )
    gain = strategy.gain_rate(particles, kernel)
    loss = strategy.loss_rate(particles, kernel, algorithm_mode=mode)
    npt.assert_allclose(gain * widths, expected * 1e5, rtol=1e-14, atol=0)
    # Escaping pairs are (2,8), (3,8), (5,5), (5,8), (8,8).
    escaped = 10 + 11 + 10 / 2 + 13 + 16 / 2
    npt.assert_allclose(
        ((loss - gain) * widths) @ mass,
        escaped * 1e5 * 2.0**-70 * density / 2,
        rtol=1e-14,
        atol=0,
    )


@pytest.mark.parametrize("fault", ["zero", "repeated", "reversed"])
def test_invalid_material_volume_rejects_before_step(fault):
    """Every destination needs a positive, ordered material volume."""
    particles, _, _ = _after_growth(16, 0.25)
    if fault == "zero":
        particles.population[0, 0] = 0
        particles.masses[0, 0] = 0
    elif fault == "repeated":
        particles.masses[0, 2] = particles.masses[0, 1]
    else:
        particles.masses[0, [1, 2]] = particles.masses[0, [2, 1]]
    fields = (
        "population",
        "masses",
        "radius_grid",
        "density",
        "charge",
        "volume",
    )
    before = {name: getattr(particles, name).copy() for name in fields}
    strategy = BrownianCoagulationStrategy("continuous_pdf")
    with pytest.raises(
        ValueError, match="strictly increasing material volumes"
    ):
        strategy.step(particles, 298.15, 101325.0, 5.0)
    for name in fields:
        npt.assert_array_equal(getattr(particles, name), before[name])
