"""Pair budgets for Brownian gain across separated radius scales."""

import numpy as np
import pytest
from particula.dynamics import BrownianCoagulationStrategy
from particula.particles import ParticleData


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
@pytest.mark.parametrize("nodes", [100, 200, 400, 600])
def test_separated_brownian_modes(kind, nodes):
    """Check initial rates and one second of closed evolution in issue 2701."""
    radius = np.geomspace(0.5e-9, 8e-6, nodes)
    midpoints = (radius[1:] + radius[:-1]) / 2
    width = np.diff(np.r_[radius[0], midpoints, radius[-1]])

    def mode(center, gsd):
        pdf = np.exp(-0.5 * (np.log(radius / center) / np.log(gsd)) ** 2)
        pdf /= radius
        pdf[(radius < 1e-9) | (radius > 5e-6)] = 0
        return pdf / (pdf @ width)

    pdf = 1e11 * mode(5e-9, 1.4) + 1e8 * mode(1.5e-6, 1.25)
    number = pdf * width
    mass = 1000 * (4 * np.pi / 3) * radius**3
    assert 2 * mass[number > 0].max() < mass[-1]
    discrete = kind == "discrete"
    particle = ParticleData(
        masses=mass[None, :, None],
        population=(number if discrete else pdf)[None].copy(),
        charge=np.zeros((1, nodes)),
        density=np.array([1000.0]),
        volume=np.ones(1),
        distribution_type=kind,
        radius_grid=None if discrete else radius,
    )
    strategy = BrownianCoagulationStrategy(kind)
    kernel = strategy.kernel(particle, 298.15, 101325.0)
    expected_loss = number * (kernel @ number)
    expected_events = expected_loss.sum() / 2
    weight = 1.0 if discrete else width
    loss = strategy.loss_rate(particle, kernel) * weight
    gain = strategy.gain_rate(particle, kernel) * weight
    np.testing.assert_allclose(loss, expected_loss, rtol=1e-12, atol=0)
    # Scale defects to gross transfer. These bounds are for this smooth
    # distribution, whose first products all remain on the grid.
    tolerance = 1e-3 * (100 / nodes) ** 2
    np.testing.assert_allclose(
        (loss - gain).sum(), expected_events, rtol=tolerance, atol=0
    )
    np.testing.assert_allclose(
        gain @ mass, expected_loss @ mass, rtol=2e-9, atol=0
    )
    before = particle.species_mass_inventory.copy()
    strategy.step(particle, 298.15, 101325.0, 1.0)
    np.testing.assert_allclose(
        number.sum() - particle.number_density[0],
        expected_events,
        rtol=tolerance,
        atol=0,
    )
    np.testing.assert_allclose(
        particle.species_mass_inventory, before, rtol=3e-10, atol=0
    )


@pytest.mark.parametrize(
    "kind, volume", [("discrete", 0.25), ("continuous_pdf", 4.0)]
)
@pytest.mark.parametrize("nodes, overflow", [(100, False), (400, True)])
def test_small_large_pair_on_irregular_grid(kind, volume, nodes, overflow):
    """Count off-diagonal events once, excluding oversized self-products."""
    radius = np.geomspace(0.5e-9, 8e-6, nodes)
    # Perturb log spacing so local widths both increase and decrease.
    radius *= np.exp(4 / nodes * np.sin(0.8 * np.arange(nodes)))
    small = np.argmin(abs(radius - 5e-9))
    large = np.argmin(abs(radius - 1.5e-6))
    width = (np.r_[radius[1:], radius[-1]] - np.r_[radius[0], radius[:-1]]) / 2
    number = np.zeros(nodes)
    number[[small, large]] = [1e11, 1e8]
    if overflow:
        number[-1] = 1e9
    material = (4 * np.pi / 3) * radius**3
    density = np.array([1000.0, 1800.0])
    masses = material[:, None] * np.array([0.7, 0.3]) * density
    discrete = kind == "discrete"
    weight = 1.0 if discrete else width
    particle = ParticleData(
        masses=masses[None],
        population=(number * volume / weight)[None],
        charge=np.zeros((1, nodes)),
        density=density,
        volume=np.array([volume]),
        distribution_type=kind,
        radius_grid=None if discrete else radius,
    )
    strategy = BrownianCoagulationStrategy(kind)
    kernel = np.zeros((nodes, nodes))
    kernel[small, large] = kernel[large, small] = 1e-12
    events = number[small] * number[large] * kernel[small, large]
    if overflow:
        # Top-bin self-collisions occur at 10% of the cross-mode rate.
        # Their products lie far beyond the cutoff. Check below that any
        # interpolation leakage is negligible on this grid.
        kernel[-1, -1] = 2e-12
        loss = strategy.loss_rate(particle, kernel) * weight
        np.testing.assert_allclose(loss[-1], 0.2 * events, rtol=1e-13, atol=0)
    gain = strategy.gain_rate(particle, kernel) * weight
    assert np.argmax(gain) == large
    np.testing.assert_allclose(gain.sum(), events, rtol=1e-6, atol=0)
    np.testing.assert_allclose(
        gain @ masses,
        events * (masses[small] + masses[large]),
        rtol=1e-6,
        atol=0,
    )


def check_step_and_get_overdraw_time(strategy, particle, temperature, pressure):
    """Check the old one-second case and find a true negative proposal.

    Uniform sampling missed most births in the sparse upper tail of these
    lognormal fixtures. With those parents resolved, one second no longer
    overdraws any node. Check the pair budget before testing rejection at
    the first depletion boundary of the explicit Euler update.
    """
    kernel = strategy.kernel(particle, temperature, pressure)
    rate = strategy.net_rate(particle, temperature, pressure)
    density = particle.slot_concentration_density[0]
    width = 1.0
    if particle.distribution_type == "continuous_pdf":
        grid = particle.radius_grid
        width = np.diff(np.r_[grid[0], (grid[:-1] + grid[1:]) / 2, grid[-1]])
    number = density * width
    expected_loss = number * (kernel @ number)
    # Upper escape is negligible for these fixtures. Measure error against
    # gross transfer so that a tiny time step cannot hide a missed mode.
    np.testing.assert_allclose(
        -(rate * width).sum(), expected_loss.sum() / 2, rtol=1e-3, atol=0
    )
    mass = particle.masses[0]
    assert np.all(abs((rate * width) @ mass) < 1e-3 * (expected_loss @ mass))
    stepped = particle.copy()
    strategy.step(stepped, temperature, pressure, 1.0)
    np.testing.assert_array_equal(
        stepped.slot_concentration_density[0], density + rate
    )

    decreasing = rate < 0
    limit = np.min(-density[decreasing] / rate[decreasing])
    assert limit > 1
    overdraw = limit * (1 + 1e-8)
    assert np.any(density + rate * overdraw < 0)
    return overdraw
