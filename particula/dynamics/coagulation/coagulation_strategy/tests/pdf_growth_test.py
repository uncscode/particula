"""Continuous coagulation after growth changes the physical size grid."""

import numpy as np
import numpy.testing as npt
import pytest
from particula import Aerosol, citations
from particula.dynamics import (
    BrownianCoagulationStrategy,
    CondensationIsothermal,
    CondensationIsothermalStaggered,
    CondensationLatentHeat,
    MassCondensation,
)
from particula.dynamics.condensation._native_step import move_empty_pdf_pivots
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


def _growth_case(grid, pdf, volume, strategy=CondensationIsothermal):
    """Set up the closed, single-material box."""
    nodes = grid.size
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
    growth = strategy(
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
    return particles, gas, growth


def _after_growth(nodes, volume):
    """Grow a 30 nm mode for four seconds in a closed box."""
    grid = np.geomspace(2e-9, 1e-6, nodes)
    pdf = 1e12 * np.exp(-0.5 * (np.log(grid / 30e-9) / 0.35) ** 2)
    pdf /= grid * 0.35 * np.sqrt(2 * np.pi)
    particles, gas, growth = _growth_case(grid, pdf, volume)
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


def _bimodal_case(nodes, volume):
    """Leave the interval from 60 to 200 nm exactly empty."""
    grid = np.geomspace(2e-9, 1e-6, nodes)

    def mode(radius, sigma, number):
        return (
            number
            * np.exp(-0.5 * (np.log(grid / radius) / sigma) ** 2)
            / (grid * sigma * np.sqrt(2 * np.pi))
        )

    pdf = mode(20e-9, 0.3, 1e12) + mode(400e-9, 0.2, 1e9)
    pdf[(grid > 60e-9) & (grid < 200e-9)] = 0
    return _growth_case(grid, pdf, volume)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("nodes,volume", [(64, 1.0), (128, 0.25), (256, 4.0)])
@pytest.mark.parametrize("dt", [0.2, 0.05])
def test_bimodal_growth_then_coagulation(mode, nodes, volume, dt):
    """Keep the gap empty until collisions populate it, accounting for escape."""
    p, gas, growth = _bimodal_case(nodes, volume)
    grid = p.radius_grid.copy()
    initial = p.population[0].copy()
    empty = initial == 0
    original_mass = p.masses[0, :, 0].copy()
    env = EnvironmentData([298.15], [101325.0], [[1.0]])
    state = Aerosol(particles=p, gas=gas, environment=env)
    process = MassCondensation(growth, algorithm_mode=mode)
    # A discrete population with identical quadrature counts needs no
    # interpolation. It isolates any change in real particles or vapor.
    widths = np.gradient(grid)
    widths[[0, -1]] *= 0.5
    counts = initial * widths
    control = ParticleData(
        masses=p.masses.copy(),
        population=counts[None],
        charge=p.charge.copy(),
        density=p.density.copy(),
        volume=p.volume.copy(),
        distribution_type="discrete",
    )
    other = Aerosol(particles=control, gas=gas.copy(), environment=env)
    for aerosol in (state, other):
        process.execute(aerosol, 4.0, sub_steps=round(4 / dt))
    mass = p.masses[0, :, 0].copy()
    vapor = gas.concentration.item()
    npt.assert_array_equal(p.population[0], initial)
    npt.assert_array_equal(p.radius_grid, grid)
    npt.assert_array_equal(mass[~empty], control.masses[0, ~empty, 0])
    npt.assert_array_equal(gas.concentration, other.gas.concentration)
    npt.assert_array_equal(control.masses[0, empty, 0], original_mass[empty])
    uptake = np.trapezoid(initial * (mass - original_mass), grid)
    assert 0 < vapor < 2e-7
    npt.assert_allclose(uptake, (2e-7 - vapor) * volume, rtol=1e-13, atol=0)
    assert np.all(np.diff(mass[~empty]) > 0)
    assert np.all(np.diff(mass) > 0)
    # All gap nodes retain their initial fractional material volume.
    left, right = np.flatnonzero(empty)[[0, -1]] + [-1, 1]
    npt.assert_allclose(
        (mass[empty] - mass[left]) / (mass[right] - mass[left]),
        (original_mass[empty] - original_mass[left])
        / (original_mass[right] - original_mass[left]),
        rtol=1e-12,
        atol=0,
    )
    law = BrownianCoagulationStrategy("continuous_pdf")
    kernel = law.kernel(p, 298.15, 101325.0, algorithm_mode=mode)
    # Half of the full ordered pair matrix counts each collision once.
    pairs = 0.5 * np.outer(counts, counts) * kernel / volume
    products = np.add.outer(mass, mass)
    escaped = products > mass[-1]
    lost_births = pairs[escaped].sum()
    lost_mass = pairs[escaped] @ products[escaped]
    assert 0 < lost_births < pairs.sum()
    assert lost_mass > 0
    law.step(p, 298.15, 101325.0, 1.0, algorithm_mode=mode)
    assert np.any(p.population[0, empty] > 0)
    change = p.population[0] - initial
    npt.assert_allclose(
        -np.trapezoid(change, grid),
        pairs.sum() + lost_births,
        rtol=1e-12,
        atol=0,
    )
    npt.assert_allclose(
        -np.trapezoid(change * mass, grid),
        lost_mass,
        rtol=1e-8,
        atol=0,
    )
    npt.assert_array_equal(p.radius_grid, grid)
    npt.assert_array_equal(p.masses[0, :, 0], mass)
    assert gas.concentration.item() == vapor


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "strategy", [CondensationIsothermalStaggered, CondensationLatentHeat]
)
@pytest.mark.parametrize("cross_lower_tail", [False, True])
def test_empty_destinations_follow_only_bracketed_evaporation(
    mode, strategy, cross_lower_tail
):
    """Move interior pivots during shrinkage without extrapolating either tail."""
    grid = np.geomspace(40e-9, 160e-9, 8)
    if cross_lower_tail:
        grid[0] = grid[1] * (1 - 1e-7)
    pdf = np.array([0, 2, 0, 0, 1, 0, 1, 0]) * 1e16
    p, gas, growth = _growth_case(grid, pdf, 1.0, strategy)
    gas.concentration[:] = 0
    state = Aerosol(
        particles=p,
        gas=gas,
        environment=EnvironmentData([298.15], [101325.0], [[0.0]]),
    )
    process = MassCondensation(growth, algorithm_mode=mode)
    before = p.masses[0, :, 0].copy()
    with citations.collect() as query:
        rates = process.rate(state)
    npt.assert_array_equal(rates[0, pdf == 0], 0)
    with citations.collect() as update:
        process.execute(state, 0.1)
    assert (
        "condensation.pdf_pivots"
        not in query.cite().snapshots()[0].data()["observed"]
    )
    assert (
        "condensation.pdf_pivots"
        in update.cite().snapshots()[0].data()["observed"]
    )
    after = p.masses[0, :, 0]
    assert (after[0] > after[1]) == cross_lower_tail
    assert np.all(after[1:-1] < before[1:-1])
    npt.assert_array_equal(after[[0, -1]], before[[0, -1]])
    npt.assert_allclose(
        after[1:-1],
        np.interp(before[1:-1], before[pdf > 0], after[pdf > 0]),
        rtol=1e-14,
        atol=0,
    )
    npt.assert_array_equal(p.population[0], pdf)


def test_growth_does_not_reconstruct_invalid_empty_destinations():
    """A pre-existing reversal still blocks gain even after real uptake."""
    p, gas, growth = _bimodal_case(64, 1.0)
    p.masses[0, [35, 36]] = p.masses[0, [36, 35]]
    before = p.masses.copy()
    with citations.collect() as run:
        growth.step(p, gas, 298.15, 101325.0, 0.2)
    assert (
        "condensation.pdf_pivots"
        not in run.cite().snapshots()[0].data()["observed"]
    )
    assert p.masses[0, 34, 0] > before[0, 34, 0]
    npt.assert_array_equal(p.masses[0, 35:37], before[0, 35:37])
    with pytest.raises(
        ValueError, match="strictly increasing material volumes"
    ):
        BrownianCoagulationStrategy("continuous_pdf").step(
            p, 298.15, 101325.0, 1.0
        )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("last_nm", [150.01, 300.0])
def test_interior_growth_independent_of_upper_tail(mode, last_nm):
    """Keep interpolating after the last occupied node passes an empty tail."""
    grid = np.array([50.0, 50.01, 150.0, last_nm]) * 1e-9
    pdf = np.array([2, 0, 1, 0]) * 1e13
    p, gas, growth = _growth_case(grid, pdf, 1.0)
    state = Aerosol(
        particles=p,
        gas=gas,
        environment=EnvironmentData([298.15], [101325.0], [[1.0]]),
    )
    process = MassCondensation(growth, algorithm_mode=mode)
    before = p.masses[0, :, 0].copy()
    crossed = last_nm == 150.01
    # The first substep crosses the short tail. The next 19 start with
    # that reversal already present and must still move the interior node.
    for steps in (1, 19):
        with citations.collect() as run:
            process.execute(state, steps / 5, sub_steps=steps)
        mass = p.masses[0, :, 0].copy()
        npt.assert_allclose(
            mass[1],
            np.interp(before[1], before[::2], mass[::2]),
            rtol=1e-14,
            atol=0,
        )
        assert mass[3] == before[3]
        assert (mass[2] > mass[3]) == crossed
        npt.assert_array_equal(p.population[0], pdf)
        assert (
            "condensation.pdf_pivots"
            in run.cite().snapshots()[0].data()["observed"]
        )

    law = BrownianCoagulationStrategy("continuous_pdf")
    if crossed:
        with pytest.raises(
            ValueError, match="strictly increasing material volumes"
        ):
            law.step(p, 298.15, 101325.0, 1.0, algorithm_mode=mode)
        npt.assert_array_equal(p.population[0], pdf)
        npt.assert_array_equal(p.masses[0, :, 0], mass)
    else:
        law.step(p, 298.15, 101325.0, 1.0, algorithm_mode=mode)
        assert p.population[0, 1] > 0


def test_unrepresentable_interior_gap_keeps_original_destination():
    """Adjacent float64 anchors leave no representable interior mass."""
    grid = np.array([50.0, 60.0, 150.0, 300.0]) * 1e-9
    p, _, _ = _growth_case(grid, np.array([2, 0, 1, 0]) * 1e13, 1.0)
    staged = p.masses[0].copy()
    staged[0, 0] = np.nextafter(staged[2, 0], 0.0)
    before = staged.copy()
    move_empty_pdf_pivots(p, staged)
    npt.assert_array_equal(staged, before)
