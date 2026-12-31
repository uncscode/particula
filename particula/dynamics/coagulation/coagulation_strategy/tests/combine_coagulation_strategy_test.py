"""Unit tests for the CombineCoagulationStrategy class.

This module contains tests for the CombineCoagulationStrategy class,
which combines multiple coagulation strategies into one. The tests cover
both discrete and continuous_pdf distribution types.
"""

# pylint: disable=duplicate-code

import unittest

import numpy as np
from particula.dynamics.coagulation.coagulation_strategy.brownian_coagulation_strategy import (  # noqa: E501
    BrownianCoagulationStrategy,
)
from particula.dynamics.coagulation.coagulation_strategy.combine_coagulation_strategy import (  # noqa: E501
    CombineCoagulationStrategy,
)
from particula.dynamics.coagulation.coagulation_strategy.tests.separated_modes_test import (
    check_step_and_get_overdraw_time,
)
from particula.dynamics.coagulation.coagulation_strategy.turbulent_shear_coagulation_strategy import (  # noqa: E501
    TurbulentShearCoagulationStrategy,
)

# pylint: disable=line-too-long
from particula.particles import (
    create_lognormal_binned_particle_data,
)
from particula.particles.particle_data import ParticleData


# pylint: disable=too-many-instance-attributes
class TestCombineCoagulationStrategy(unittest.TestCase):
    """Test suite for the CombineCoagulationStrategy class."""

    def setUp(self):
        """Set up the test environment.

        Initializes native particle data and creates instances of
        CombineCoagulationStrategy for both discrete and continuous_pdf
        distribution types.
        """
        self.particle = create_lognormal_binned_particle_data(
            distribution_type="discrete"
        )
        self.particle_pdf = create_lognormal_binned_particle_data(
            distribution_type="continuous_pdf"
        )
        self.temperature = 298.15  # Kelvin
        self.pressure = 101325  # Pascal
        self.turbulent_dissipation = 0.1  # m^2/s^2
        self.fluid_density = 1.225  # kg/m^3

        # Create individual strategies
        self.turbulent_shear_strategy = TurbulentShearCoagulationStrategy(
            distribution_type="discrete",
            turbulent_dissipation=self.turbulent_dissipation,
            fluid_density=self.fluid_density,
        )
        self.brownian_strategy = BrownianCoagulationStrategy(
            distribution_type="discrete"
        )

        # Combine strategies
        self.combined_strategy = CombineCoagulationStrategy(
            strategies=[self.turbulent_shear_strategy, self.brownian_strategy]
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

    def test_kernel_combination(self):
        """Test the kernel combination.

        Verifies that the combined kernel is the sum of the individual kernels.
        """
        kernel_combined = self.combined_strategy.kernel(
            particle=self.particle,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        kernel_turbulent_shear = self.turbulent_shear_strategy.kernel(
            particle=self.particle,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        kernel_brownian = self.brownian_strategy.kernel(
            particle=self.particle,
            temperature=self.temperature,
            pressure=self.pressure,
        )

        np.testing.assert_array_almost_equal(
            kernel_combined, kernel_turbulent_shear + kernel_brownian
        )

    def test_step_combination(self):
        """Test the step method for combined strategy.

        Ensures that the step method updates the particle concentration.
        """
        initial_concentration = self.particle.population[0].copy()
        self.combined_strategy.step(
            particle=self.particle,
            temperature=self.temperature,
            pressure=self.pressure,
            time_step=1.0e-3,
        )
        updated_concentration = self.particle.population[0]
        self.assertFalse(
            np.array_equal(initial_concentration, updated_concentration)
        )

    def test_kernel_combination_with_particle_data(self):
        """Test combined kernel calculation with ParticleData inputs."""
        kernel_combined = self.combined_strategy.kernel(
            particle=self.particle_data,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        kernel_turbulent_shear = self.turbulent_shear_strategy.kernel(
            particle=self.particle_data,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        kernel_brownian = self.brownian_strategy.kernel(
            particle=self.particle_data,
            temperature=self.temperature,
            pressure=self.pressure,
        )
        np.testing.assert_array_almost_equal(
            kernel_combined, kernel_turbulent_shear + kernel_brownian
        )

    def test_native_oversized_steps_reject_without_mutation(self):
        """Reject a step just past depletion without changing any field."""
        for particle, strategy in [(self.particle, self.combined_strategy)]:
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
