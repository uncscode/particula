"""Number and material balances at a gap in a radius PDF."""

import numpy as np
import pytest
from particula import Aerosol, citations
from particula.dynamics import (
    BrownianCoagulationStrategy,
    Coagulation,
    get_coagulation_gain_rate_continuous,
    get_coagulation_gain_rate_discrete,
)
from particula.dynamics.coagulation.coagulation_rate import _gain_per_radius
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData


def _modes(radius):
    """Two radius densities in m⁻⁴."""
    return sum(
        number
        * np.exp(-0.5 * (np.log(radius / center) / np.log(spread)) ** 2)
        / (radius * np.log(spread) * np.sqrt(2 * np.pi))
        for number, center, spread in [(1e12, 42e-9, 1.28), (1e9, 220e-9, 1.22)]
    )


def _grid(size, compression):
    radius = np.geomspace(10e-9, 500e-9, size)
    pdf = _modes(radius)
    if compression is not None:
        gap = (radius > 50e-9) & (radius < 150e-9)
        pdf[gap] = 0
        edge = np.flatnonzero(gap)[0] - 1
        radius[edge] += compression * (radius[edge + 1] - radius[edge])
    assert np.all(np.diff(radius) > 0)
    return radius, pdf


def _box(radius, *densities):
    """One or two boxes on the same grid with different sample volumes."""
    count = len(densities)
    volumes = np.array([0.25, 4.0])[:count]
    mass = 4 * np.pi / 3 * 1000 * radius**3
    return Aerosol(
        particles=ParticleData(
            masses=np.tile(mass[None, :, None], (count, 1, 1)),
            population=volumes[:, None] * np.stack(densities),
            charge=np.zeros((count, radius.size)),
            density=np.array([1000.0]),
            volume=volumes,
            distribution_type="continuous_pdf",
            radius_grid=radius,
        ),
        gas=GasData(
            ["air"],
            np.array([0.029]),
            np.full((count, 1), 1.2),
            np.array([False]),
        ),
        environment=EnvironmentData(
            [298.15] * count, [101325.0] * count, np.zeros((count, 1))
        ),
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "size,compression", [(64, 0.98), (64, 0.9), (64, 0.0), (256, None)]
)
def test_pdf_pair_balance(mode, size, compression):
    """Weight both parents and each birth once, including half endpoints."""
    radius, pdf = _grid(size, compression)
    box = _box(radius, pdf)
    particle = box.particles
    strategy = BrownianCoagulationStrategy("continuous_pdf")
    kernel = strategy.kernel(particle, 298.15, 101325.0, algorithm_mode=mode)
    edges = np.r_[radius[0], (radius[1:] + radius[:-1]) / 2, radius[-1]]
    counts = pdf * np.diff(edges)
    ordered = kernel * np.outer(counts, counts)
    loss = strategy.loss_rate(particle, kernel, algorithm_mode=mode)
    np.testing.assert_allclose(
        np.trapezoid(loss, radius), ordered.sum(), rtol=1e-14, atol=0
    )
    if compression:
        raw = _gain_per_radius(radius, pdf, kernel)
        assert np.trapezoid(raw, radius) > ordered.sum()
        if compression == 0.9:
            # Summing per-metre rates without widths misses this source.
            assert raw.sum() < loss.sum()
        with pytest.raises(ValueError, match="increase particle number"):
            get_coagulation_gain_rate_discrete(radius, counts, kernel)
        with pytest.raises(ValueError, match="increase particle number"):
            get_coagulation_gain_rate_continuous(radius, pdf, kernel)
        return

    gain = get_coagulation_gain_rate_continuous(radius, pdf, kernel)
    discrete = get_coagulation_gain_rate_discrete(radius, counts, kernel)
    births = np.trapezoid(gain, radius)
    np.testing.assert_allclose(births, discrete.sum(), rtol=1e-14, atol=0)
    assert 0 < births < ordered.sum()
    before = particle.species_mass_inventory[0, 0]
    Coagulation(strategy, algorithm_mode=mode).execute(box, 0.1)
    change = particle.number_density[0] - counts.sum()
    np.testing.assert_allclose(
        change, 0.1 * (births - ordered.sum()), rtol=1e-10, atol=0
    )
    mass = 4 * np.pi / 3 * 1000 * radius**3
    inventory = particle.species_mass_inventory[0, 0]
    expected = 0.25 * np.trapezoid((pdf + 0.1 * (gain - loss)) * mass, radius)
    np.testing.assert_allclose(inventory, expected, rtol=1e-14, atol=0)
    if compression is None:
        # For these resolved modes almost all products fit on the grid.
        np.testing.assert_allclose(births, ordered.sum() / 2, rtol=4e-5, atol=0)
        processed = 0.25 * 0.1 * (ordered.sum(axis=1) @ mass)
        assert abs(inventory - before) < 6e-5 * processed


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_reject_later_pdf_before_publishing_either_box(mode):
    """An admissible first box cannot mask excess births in the second."""
    radius, pdf = _grid(64, 0.98)
    smooth = _modes(radius)
    process = Coagulation(
        BrownianCoagulationStrategy("continuous_pdf"), algorithm_mode=mode
    )
    first = _box(radius, smooth)
    initial = first.particles.number_density[0]
    process.execute(first, 0.1)
    assert first.particles.number_density[0] < initial

    box = _box(radius, smooth, pdf)
    particle = box.particles
    population = particle.population.copy()
    masses = particle.masses.copy()
    inventory = particle.species_mass_inventory.copy()
    with (
        citations.collect() as run,
        pytest.raises(ValueError, match="increase particle number"),
    ):
        process.execute(box, 0.1)
    assert not run.cite().snapshots()
    np.testing.assert_array_equal(particle.population, population)
    np.testing.assert_array_equal(particle.masses, masses)
    np.testing.assert_array_equal(particle.species_mass_inventory, inventory)
