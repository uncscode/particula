"""Unit tests for the TurbulentDNSCoagulationStrategy class.

This module contains tests for the TurbulentDNSCoagulationStrategy class,
which implements the turbulent DNS coagulation strategy. The tests cover
both discrete and continuous_pdf distribution types.
"""

# pylint: disable=duplicate-code

import unittest

import numpy as np
from particula.dynamics.coagulation.coagulation_strategy.tests.separated_modes_test import (
    check_step_and_get_overdraw_time,
)
from particula.dynamics.coagulation.coagulation_strategy.turbulent_dns_coagulation_strategy import (  # noqa: E501
    TurbulentDNSCoagulationStrategy,
)

# pylint: disable=line-too-long
from particula.particles import (
    create_lognormal_binned_particle_data,
    create_lognormal_resolved_particle_data,
)
from particula.particles.particle_data import ParticleData


# pylint: disable=too-many-instance-attributes
class TestTurbulentDNSCoagulationStrategy(unittest.TestCase):
    """Test suite for the TurbulentDNSCoagulationStrategy class."""

    def setUp(self):
        """Set up the test environment.

        Initializes native particle data and creates instances of
        TurbulentDNSCoagulationStrategy for discrete, continuous_pdf, and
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
        self.turbulent_dissipation = 0.01  # m^2/s^2
        self.fluid_density = 1.225  # kg/m^3
        self.reynolds_lambda = 23  # dimensionless
        self.relative_velocity = 0.1  # m/s

        # Create strategies for both distribution types
        self.strategy_discrete = TurbulentDNSCoagulationStrategy(
            distribution_type="discrete",
            turbulent_dissipation=self.turbulent_dissipation,
            fluid_density=self.fluid_density,
            reynolds_lambda=self.reynolds_lambda,
            relative_velocity=self.relative_velocity,
        )
        self.strategy_continuous_pdf = TurbulentDNSCoagulationStrategy(
            distribution_type="continuous_pdf",
            turbulent_dissipation=self.turbulent_dissipation,
            fluid_density=self.fluid_density,
            reynolds_lambda=self.reynolds_lambda,
            relative_velocity=self.relative_velocity,
        )

        self.particle_resolved = create_lognormal_resolved_particle_data(
            volume=1e-6
        )
        self.strategy_particle_resolved = TurbulentDNSCoagulationStrategy(
            distribution_type="particle_resolved",
            turbulent_dissipation=self.turbulent_dissipation,
            fluid_density=self.fluid_density,
            reynolds_lambda=self.reynolds_lambda,
            relative_velocity=self.relative_velocity,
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
        """Test the step method for particle_resolved distribution."""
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
