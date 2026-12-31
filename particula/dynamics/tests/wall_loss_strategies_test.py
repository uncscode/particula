"""Tests for wall loss strategy classes.

Covers the abstract :class:`WallLossStrategy` interface and the
concrete :class:`SphericalWallLossStrategy` implementation.

This test module is located under ``particula/dynamics/tests`` to avoid
package import edge cases when running the full test suite
(``pytest particula``).
"""

import unittest

import numpy as np
import pytest
from particula.dynamics import (
    RectangularWallLossStrategy as ExportedRectangularWallLossStrategy,
)
from particula.dynamics import (
    get_rectangle_wall_loss_rate,
)
from particula.dynamics.properties.wall_loss_coefficient import (
    get_spherical_wall_loss_coefficient_via_system_state,
)
from particula.dynamics.tests.wall_loss_native_helpers import (
    _concentration,
    _particle,
    _total,
)
from particula.dynamics.wall_loss.wall_loss_strategies import (
    RectangularWallLossStrategy,
    SphericalWallLossStrategy,
    WallLossStrategy,
)
from particula.particles import create_particle_data_from_radii


class TestWallLossStrategies(unittest.TestCase):
    """Test suite for wall loss strategies."""

    def test_abc_cannot_be_instantiated(self):
        """WallLossStrategy ABC cannot be instantiated directly."""
        with self.assertRaises(TypeError):
            WallLossStrategy(wall_eddy_diffusivity=1e-3)  # type: ignore

    def test_invalid_distribution_type_raises(self):
        """Invalid distribution type raises a ValueError."""
        with self.assertRaises(ValueError):
            SphericalWallLossStrategy(
                wall_eddy_diffusivity=1e-3,
                chamber_radius=0.5,
                distribution_type="invalid",
            )

    def test_initialization_stores_parameters(self):
        """Initialization stores wall eddy diffusivity and chamber radius."""
        strategy = SphericalWallLossStrategy(
            wall_eddy_diffusivity=2e-3,
            chamber_radius=1.0,
            distribution_type="discrete",
        )
        self.assertEqual(strategy.wall_eddy_diffusivity, 2e-3)
        self.assertEqual(strategy.chamber_radius, 1.0)
        self.assertEqual(strategy.distribution_type, "discrete")


@pytest.mark.parametrize(
    "kind,volume,seconds",
    [
        ("discrete", 1.0, 1.0),
        ("continuous_pdf", 1.0, 1.0),
        ("particle_resolved", 1e-6, 100.0),
    ],
)
def test_spherical_wall_loss(kind, volume, seconds):
    """Check rates per volume and the update in each population measure."""
    particle = _particle(kind, volume)
    strategy = SphericalWallLossStrategy(
        wall_eddy_diffusivity=1e-3,
        chamber_radius=0.5,
        distribution_type=kind,
    )
    initial = particle.population.copy()
    initial_total = _total(particle)
    coefficient = np.asarray(
        strategy.loss_coefficient(particle, 298.15, 101325.0)
    )
    # Reconstruct the fixture radii from single-species mass and density.
    # Check the strategy's wiring separately from the rate and update below.
    radius = np.cbrt(3 * particle.masses[0, :, 0] / (4 * np.pi * 1000))
    expected = get_spherical_wall_loss_coefficient_via_system_state(
        wall_eddy_diffusivity=1e-3,
        particle_radius=radius,
        particle_density=1000.0,
        temperature=298.15,
        pressure=101325.0,
        chamber_radius=0.5,
    )
    np.testing.assert_allclose(coefficient, expected, rtol=1e-12, atol=0)
    rate = strategy.rate(particle, 298.15, 101325.0)
    assert np.all(np.isfinite(coefficient) & (coefficient > 0))
    assert np.all(np.isfinite(rate) & (rate <= 0))
    np.testing.assert_allclose(
        rate, -coefficient * initial[0] / volume, rtol=2e-15, atol=0
    )

    strategy.step(particle, 298.15, 101325.0, time_step=seconds)
    assert _total(particle) <= initial_total
    if kind == "particle_resolved":
        assert np.all(
            (particle.population == initial) | (particle.population == 0)
        )
    else:
        np.testing.assert_allclose(
            particle.population,
            initial * (1 - coefficient * seconds),
            rtol=2e-15,
            atol=0,
        )


def test_integrated_pdf_wall_loss_matches_discrete_number_rate():
    """Compare the same cohorts on a nonuniform grid at different volumes."""
    radii = np.array([40.0, 100.0, 220.0]) * 1e-9
    pdf = np.array([1.0, 3.0, 1.0]) * 1e15
    # Each node receives half of each adjacent interval in metres.
    widths = np.array([30.0, 90.0, 60.0]) * 1e-9

    def rates(kind, concentration, volume):
        particle = create_particle_data_from_radii(
            radii=radii,
            concentration=concentration,
            volume=volume,
            distribution_type=kind,
        )
        strategy = SphericalWallLossStrategy(
            wall_eddy_diffusivity=0.05,
            chamber_radius=1.0,
            distribution_type=kind,
        )
        result = strategy.rate(particle, 298.15, 101325.0)
        np.testing.assert_array_equal(
            result, strategy.loss_rate(particle, 298.15, 101325.0)
        )
        return result

    pdf_rates = rates("continuous_pdf", pdf, 0.25)
    bin_rates = rates("discrete", pdf * widths, 2.0)
    assert np.all(bin_rates < 0)
    np.testing.assert_allclose(pdf_rates * widths, bin_rates, rtol=1e-14)
    np.testing.assert_allclose(
        np.trapezoid(pdf_rates, radii), bin_rates.sum(), rtol=1e-14
    )


def test_spherical_zero_concentration():
    """A zero population has no loss and remains exactly zero."""
    particle = _particle()
    particle.population[...] = 0.0
    strategy = SphericalWallLossStrategy(
        wall_eddy_diffusivity=1e-3,
        chamber_radius=0.5,
        distribution_type="discrete",
    )
    np.testing.assert_array_equal(
        strategy.rate(particle, 298.15, 101325.0), 0.0
    )
    strategy.step(particle, 298.15, 101325.0, time_step=1.0)
    np.testing.assert_array_equal(particle.population, 0.0)


class TestRectangularWallLossStrategies(unittest.TestCase):
    """Mirrored rectangular wall loss tests via dynamics imports."""

    def setUp(self):
        """Set up rectangular strategy fixtures."""
        self.temperature = 298.15
        self.pressure = 101325.0
        self.time_step = 1.0
        self.chamber_dimensions = (1.0, 0.6, 0.3)

        self.particle = _particle()
        self.particle_resolved = _particle("particle_resolved", 1e-6)

        self.strategy_discrete = RectangularWallLossStrategy(
            wall_eddy_diffusivity=1e-3,
            chamber_dimensions=self.chamber_dimensions,
            distribution_type="discrete",
        )
        self.strategy_particle_resolved = RectangularWallLossStrategy(
            wall_eddy_diffusivity=1e-3,
            chamber_dimensions=self.chamber_dimensions,
            distribution_type="particle_resolved",
        )

    def test_export_available_via_dynamics(self):
        """Rectangular strategy should be importable from particula.dynamics."""
        exported = ExportedRectangularWallLossStrategy(
            wall_eddy_diffusivity=1e-3,
            chamber_dimensions=self.chamber_dimensions,
            distribution_type="discrete",
        )
        self.assertIsInstance(exported, ExportedRectangularWallLossStrategy)
        self.assertEqual(
            exported.__class__.__name__, "RectangularWallLossStrategy"
        )

    def test_invalid_distribution_type_raises(self):
        """Invalid distribution type should raise ValueError."""
        with self.assertRaises(ValueError):
            RectangularWallLossStrategy(
                wall_eddy_diffusivity=1e-3,
                chamber_dimensions=self.chamber_dimensions,
                distribution_type="invalid",
            )

    def test_non_positive_wall_eddy_diffusivity_raises(self):
        """Non-positive wall eddy diffusivity should raise ValueError."""
        with self.assertRaises(ValueError):
            RectangularWallLossStrategy(
                wall_eddy_diffusivity=-1.0,
                chamber_dimensions=self.chamber_dimensions,
            )

    def test_loss_rate_is_negative_and_finite(self):
        """Loss rate should be finite and non-positive for valid inputs."""
        rate = self.strategy_discrete.rate(
            particle=self.particle,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        self.assertTrue(np.all(np.isfinite(rate)))
        self.assertTrue(np.all(rate <= 0.0))

    def test_zero_concentration_smoke(self):
        """Zero concentration remains zero via dynamics import path."""
        zero_particle = _particle()
        zero_particle.population[...] = 0.0
        rate = self.strategy_discrete.rate(
            particle=zero_particle,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        self.assertTrue(np.all(np.isfinite(rate)))
        self.assertTrue(np.allclose(rate, 0.0))
        initial_total = _total(zero_particle)
        self.strategy_discrete.step(
            particle=zero_particle,
            temperature=self.temperature,
            pressure=self.pressure,
            time_step=self.time_step,
        )
        final_total = _total(zero_particle)
        self.assertEqual(final_total, initial_total)

    def test_parity_with_rectangle_wall_loss_rate(self):
        """Strategy rate matches standalone rectangle wall loss rate."""
        strategy_rate = self.strategy_discrete.rate(
            particle=self.particle,
            temperature=self.temperature,
            pressure=self.pressure,
        )

        standalone_rate = get_rectangle_wall_loss_rate(
            wall_eddy_diffusivity=self.strategy_discrete.wall_eddy_diffusivity,
            particle_radius=self.particle.radii[0],
            particle_density=self.particle.effective_density[0],
            particle_concentration=_concentration(self.particle),
            temperature=self.temperature,
            pressure=self.pressure,
            chamber_dimensions=self.chamber_dimensions,
        )
        np.testing.assert_allclose(strategy_rate, standalone_rate, rtol=1e-10)

    def test_particle_resolved_shape(self):
        """Particle-resolved path returns matching shape and finiteness."""
        rate = self.strategy_particle_resolved.rate(
            particle=self.particle_resolved,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        self.assertEqual(
            rate.shape, _concentration(self.particle_resolved).shape
        )
        self.assertTrue(np.all(np.isfinite(rate)))
