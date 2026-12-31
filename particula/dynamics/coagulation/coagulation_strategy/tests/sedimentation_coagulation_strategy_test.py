"""Unit tests for the SedimentationCoagulationStrategy class.

This module contains tests for the SedimentationCoagulationStrategy class,
which implements the sedimentation coagulation strategy. The tests cover
both discrete and continuous_pdf distribution types.
"""

# pylint: disable=duplicate-code

import unittest

import numpy as np
from particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy import (  # noqa: E501
    SedimentationCoagulationStrategy,
)
from particula.dynamics.coagulation.coagulation_strategy.tests.separated_modes_test import (
    check_step_and_get_overdraw_time,
)
from particula.particles import (
    create_lognormal_binned_particle_data,
    create_lognormal_resolved_particle_data,
)
from particula.particles.particle_data import ParticleData
from particula.util.constants import GAS_CONSTANT, MOLECULAR_WEIGHT_AIR


class TestSedimentationCoagulationStrategy(unittest.TestCase):
    """Test suite for the SedimentationCoagulationStrategy class."""

    def setUp(self):
        """Set up the test environment.

        Initializes native particle data and creates instances of
        SedimentationCoagulationStrategy for discrete, continuous_pdf, and
        particle_resolved distribution types.
        """
        self.particle = create_lognormal_binned_particle_data(
            distribution_type="discrete"
        )
        self.particle_pdf = create_lognormal_binned_particle_data(
            distribution_type="continuous_pdf"
        )
        self.temperature = 298.15  # Kelvin
        self.pressure = 101325  # Pascal

        # Create strategies for all distribution types
        self.strategy_discrete = SedimentationCoagulationStrategy(
            distribution_type="discrete"
        )
        self.strategy_continuous_pdf = SedimentationCoagulationStrategy(
            distribution_type="continuous_pdf"
        )

        self.particle_resolved = create_lognormal_resolved_particle_data(
            volume=1e-6
        )
        self.strategy_particle_resolved = SedimentationCoagulationStrategy(
            distribution_type="particle_resolved"
        )
        self.particle_data = ParticleData(
            masses=np.array(
                [
                    [
                        [1e-18, 1e-18],
                        [2e-18, 2e-18],
                        [3e-18, 3e-18],
                    ]
                ]
            ),
            population=np.array([[1e6, 2e6, 1.5e6]]),
            charge=np.array([[0.0, 1.0, -1.0]]),
            density=np.array([1000.0, 1200.0]),
            volume=np.array([1.0]),
            distribution_type="discrete",
        )

    def test_kernel_discrete(self):
        """Test the kernel calculation for discrete distribution.

        Verifies that the kernel method returns an ndarray for the discrete
        distribution type.
        """
        kernel = self.strategy_discrete.kernel(
            particle=self.particle,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        self.assertIsInstance(kernel, np.ndarray)

    def test_step_discrete(self):
        """Test the step method for discrete distribution.

        Ensures that the step method updates the particle concentration for
        the discrete distribution type.
        """
        initial_concentration = self.particle.population[0].copy()
        self.strategy_discrete.step(
            particle=self.particle,
            temperature=self.temperature,
            pressure=self.pressure,
            time_step=1.0e-3,
        )
        updated_concentration = self.particle.population[0]
        self.assertFalse(
            np.array_equal(initial_concentration, updated_concentration)
        )

    def test_kernel_continuous_pdf(self):
        """Test the kernel calculation for continuous_pdf distribution.

        Verifies that the kernel method returns an ndarray for the
        continuous_pdf distribution type.
        """
        kernel = self.strategy_continuous_pdf.kernel(
            particle=self.particle_pdf,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        self.assertIsInstance(kernel, np.ndarray)

    def test_kernel_with_particle_data(self):
        """Test kernel calculation with ParticleData inputs."""
        kernel = self.strategy_discrete.kernel(
            particle=self.particle_data,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        kernel = np.asarray(kernel)
        particle_count = self.particle_data.radii[0].size
        self.assertEqual(kernel.shape, (particle_count, particle_count))

    def test_step_continuous_pdf(self):
        """Test the step method for continuous_pdf distribution.

        Ensures that the step method updates the particle concentration for
        the continuous_pdf distribution type.
        """
        initial_concentration = self.particle_pdf.concentration[0].copy()
        self.strategy_continuous_pdf.step(
            particle=self.particle_pdf,
            temperature=self.temperature,
            pressure=self.pressure,
            time_step=1.0e-3,
        )
        updated_concentration = self.particle_pdf.concentration[0]
        self.assertFalse(
            np.array_equal(initial_concentration, updated_concentration)
        )

    def test_step_particle_resolved(self):
        """Test the step calculation for particle_resolved distribution."""
        old_concentration = (
            self.particle_resolved.concentration.sum()
            / self.particle_resolved.volume[0]
        )
        self.strategy_particle_resolved.step(
            particle=self.particle_resolved,
            temperature=self.temperature,
            pressure=self.pressure,
            time_step=1000,
        )
        new_concentration = (
            self.particle_resolved.concentration.sum()
            / self.particle_resolved.volume[0]
        )
        self.assertNotEqual(old_concentration, new_concentration)

    def test_native_oversized_steps_reject_without_mutation(self):
        """Reject a step just past depletion without changing any field."""
        for particle, strategy in [
            (self.particle, self.strategy_discrete),
            (self.particle_pdf, self.strategy_continuous_pdf),
        ]:
            with self.subTest(kind=particle.distribution_type):
                time_step = check_step_and_get_overdraw_time(
                    strategy, particle, self.temperature, self.pressure
                )
                before = particle.copy()
                with self.assertRaisesRegex(
                    ValueError, "smaller finite time_step"
                ):
                    strategy.step(
                        particle, self.temperature, self.pressure, time_step
                    )
                for field in (
                    "masses",
                    "concentration",
                    "charge",
                    "density",
                    "volume",
                ):
                    np.testing.assert_array_equal(
                        getattr(particle, field), getattr(before, field)
                    )


def test_drag_uses_mean_material_density_and_restores_free_slots():
    """Different composition and counts still give one mean density, 1000."""
    from particula.dynamics import CombineCoagulationStrategy

    radius = np.array([50e-6, 500e-6])
    density = np.array([800.0, 1200.0])
    masses = np.zeros((1, 3, 2))
    masses[0, :2] = np.diag(4 * np.pi / 3 * radius**3 * density)
    particle = ParticleData(
        masses=masses,
        density=density,
        population=np.array([[2.0, 1.0, 0.0]]),
        volume=np.ones(1),
        charge=np.zeros((1, 3)),
        distribution_type="particle_resolved",
    )
    default = SedimentationCoagulationStrategy("particle_resolved")
    drag = SedimentationCoagulationStrategy(
        "particle_resolved", settling_model="drag"
    )
    reduced = SedimentationCoagulationStrategy(
        "particle_resolved",
        settling_model="drag",
        collision_efficiency=lambda small, large: small / large,
    )
    combined = CombineCoagulationStrategy([drag, default])
    for strategy, value in (
        (default, 2.98772724e-5),
        (drag, 4.14752647e-6),
        (combined, 2.98772724e-5 + 4.14752647e-6),
        (reduced, 4.14752647e-7),
        (
            CombineCoagulationStrategy([default, reduced]),
            2.98772724e-5 + 4.14752647e-7,
        ),
    ):
        expected = np.zeros((3, 3))
        expected[0, 1] = expected[1, 0] = value
        np.testing.assert_allclose(
            strategy.kernel(particle, 273.15, 60000.0),
            expected,
            rtol=1e-6,
            atol=0,
        )


def test_invalid_settling_choice_rejected_even_on_empty_material():
    """A mutated selector must not silently become the default on a no-op."""
    with np.testing.assert_raises_regex(ValueError, "settling_model"):
        SedimentationCoagulationStrategy("discrete", settling_model="unknown")
    strategy = SedimentationCoagulationStrategy("particle_resolved")
    particle = ParticleData(
        masses=np.zeros((1, 1, 1)),
        density=np.array([1000.0]),
        population=np.zeros((1, 1)),
        volume=np.ones(1),
        charge=np.zeros((1, 1)),
        distribution_type="particle_resolved",
    )
    strategy.settling_model = "unknown"
    with np.testing.assert_raises_regex(ValueError, "settling_model"):
        strategy.kernel(particle, 273.15, 60000.0)


def test_binned_drag_rates_include_buoyancy_in_both_algorithm_modes():
    """At low Re the same density contrast scales every pair and net rate."""
    for kind in ("discrete", "continuous_pdf"):
        particle = create_lognormal_binned_particle_data(
            distribution_type=kind,
            radius_bins=np.geomspace(1e-7, 1e-6, 32),
            mode=[4e-7],
            geometric_standard_deviation=[1.5],
            number_concentration=[1e8],
        )
        stokes = SedimentationCoagulationStrategy(kind)
        drag = SedimentationCoagulationStrategy(kind, settling_model="drag")
        air = 60000 * MOLECULAR_WEIGHT_AIR / (GAS_CONSTANT * 273.15)
        ratio = 1 - air / particle.effective_density[0].mean()
        for mode in ("reference", "optimized"):
            baseline = stokes.net_rate(
                particle, 273.15, 60000, algorithm_mode=mode
            )
            actual = drag.net_rate(particle, 273.15, 60000, algorithm_mode=mode)
            assert np.any(baseline != 0)
            np.testing.assert_allclose(
                actual, baseline * ratio, rtol=1e-11, atol=0
            )


def test_efficiency_scales_binned_rates_for_both_settling_laws():
    """Constant and pair efficiencies propagate through both CPU rate paths."""
    for kind in ("discrete", "continuous_pdf"):
        particle = create_lognormal_binned_particle_data(
            distribution_type=kind,
            radius_bins=np.geomspace(1e-7, 1e-6, 16),
            mode=[4e-7],
            geometric_standard_deviation=[1.5],
            number_concentration=[1e8],
        )
        for law in ("stokes", "drag"):
            strategy = SedimentationCoagulationStrategy(
                kind, settling_model=law
            )
            for mode in ("reference", "optimized"):
                strategy.collision_efficiency = None
                baseline = strategy.net_rate(
                    particle, 273.15, 60000, algorithm_mode=mode
                )
                assert np.any(baseline)
                for efficiency in (0.5, lambda small, large: 0.5):
                    strategy.collision_efficiency = efficiency
                    actual = strategy.net_rate(
                        particle, 273.15, 60000, algorithm_mode=mode
                    )
                    np.testing.assert_allclose(
                        actual, baseline * 0.5, rtol=1e-12, atol=0
                    )


def test_efficiency_scales_wet_encounters_and_conserves_material():
    """One full-pair event merges two distinct members without losing mass."""
    from particula.dynamics import Coagulation
    from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
        _inventory,
        _two_modes,
    )

    aerosol = _two_modes([1, 1], buffer_capacity=1)
    aerosol.particles.volume[0] = 1e-16
    initial = _inventory(aerosol.particles)
    strategy = SedimentationCoagulationStrategy("particle_resolved")
    process = Coagulation(strategy)
    geometric = process.rate(aerosol)
    assert geometric[0] < 0
    before = aerosol.particles.boxes[0]
    strategy.collision_efficiency = lambda small, large: np.nan
    with np.testing.assert_raises_regex(ValueError, "collision_efficiency"):
        process.execute(aerosol, 1e4)
    assert aerosol.particles.boxes[0] is before
    np.testing.assert_array_equal(_inventory(aerosol.particles), initial)
    strategy.collision_efficiency = 0
    np.testing.assert_array_equal(process.rate(aerosol), 0)
    strategy.collision_efficiency = lambda small, large: 0.5
    np.testing.assert_array_equal(process.rate(aerosol), geometric * 0.5)
    process.execute(aerosol, 1e4)
    assert aerosol.particles.population.sum() == 1
    np.testing.assert_allclose(
        _inventory(aerosol.particles), initial, rtol=3e-15, atol=0
    )


def test_resolved_interpolation_respects_efficiency_and_conserves_mass():
    """Zero blocks all mergers, while a size-ratio law allows collisions."""
    radius = np.array([1.0, 3.0, 6.0, 10.0, 20.0, 30.0]) * 1e-6
    particle = ParticleData(
        masses=(4 * np.pi / 3 * radius**3 * 1000)[None, :, None],
        population=np.ones((1, 6)),
        density=np.array([1000.0]),
        charge=np.zeros((1, 6)),
        volume=np.array([1e-10]),
        distribution_type="particle_resolved",
    )
    initial = particle.copy()
    strategy = SedimentationCoagulationStrategy(
        "particle_resolved", collision_efficiency=0
    )
    strategy.random_generator = np.random.default_rng(123)
    strategy.step(particle, 298.15, 101325, 1.0)
    np.testing.assert_array_equal(particle.population, initial.population)
    np.testing.assert_array_equal(particle.masses, initial.masses)

    strategy.collision_efficiency = lambda small, large: small / large
    strategy.random_generator = np.random.default_rng(123)
    strategy.step(particle, 298.15, 101325, 1.0)
    assert 0 < particle.population.sum() < initial.population.sum()
    np.testing.assert_allclose(
        particle.species_mass_inventory,
        initial.species_mass_inventory,
        rtol=1e-14,
        atol=0,
    )
