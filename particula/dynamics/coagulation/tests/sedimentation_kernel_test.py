"""Test the sedimentation kernel functions."""

# pylint: disable=duplicate-code

from textwrap import dedent

import numpy as np
import pytest
from particula.dynamics.coagulation.sedimentation_kernel import (
    get_sedimentation_kernel_sp2016,
    get_sedimentation_kernel_sp2016_via_system_state,
)
from particula.util.constants import (
    REF_TEMPERATURE_STP,
    REF_VISCOSITY_AIR_STP,
    STANDARD_GRAVITY,
)


@pytest.mark.parametrize(
    ("function", "speed_difference"),
    [
        (get_sedimentation_kernel_sp2016, 5e-3),
        # Slip-corrected Stokes speeds at 298 K and 101325 Pa [m/s].
        (
            get_sedimentation_kernel_sp2016_via_system_state,
            8.10207567e-6 - 2.23791014e-6,
        ),
    ],
)
def test_sedimentation_kernel_example(function, speed_difference):
    """Run each standalone example and check its geometric kernel [m³/s]."""
    block = function.__doc__.split("```")[1]
    code = dedent(block.split("\n", 1)[1])
    namespace = {}
    exec(code, namespace)  # noqa: S102 - trusted package docstring

    swept_volume = np.pi * (1e-7 + 2e-7) ** 2 * speed_difference
    expected = np.array([[0.0, swept_volume], [swept_volume, 0.0]])
    np.testing.assert_allclose(namespace["kernel"], expected, rtol=1e-8, atol=0)


def test_sedimentation_kernel_matches_pair_swept_volume():
    """Equal speeds give zero collisions even when the particles differ in size."""
    kernel = get_sedimentation_kernel_sp2016(
        particle_radius=np.array([1e-6, 2e-6, 4e-6]),  # m
        settling_velocities=np.array([4e-3, 1e-3, 4e-3]),  # m/s
        calculate_collision_efficiency=False,
    )

    # The second moving pair has twice the contact radius and four times the
    # swept volume per second. The equal-speed pair has zero swept volume.
    swept_volume = np.pi * (3e-6) ** 2 * 3e-3  # m³/s
    expected = swept_volume * np.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 4.0], [0.0, 4.0, 0.0]]
    )
    np.testing.assert_allclose(kernel, expected, rtol=1e-12, atol=0.0)


def test_sedimentation_system_state_resolves_equal_size_density_contrast():
    """Different weights drive collisions between equal-sized Stokes spheres."""
    radius = 9e-6  # m
    density = np.array([500.0, 1000.0])  # kg/m³
    kernel = get_sedimentation_kernel_sp2016_via_system_state(
        particle_radius=np.full(2, radius),
        particle_density=density,
        temperature=REF_TEMPERATURE_STP,
        pressure=101325.0,  # Pa
        calculate_collision_efficiency=False,
    )

    # Buoyancy is equal for both spheres and cancels from the speed difference.
    # Divide the weight difference by the continuum drag per unit speed.
    volume = (4 / 3) * np.pi * radius**3
    weight_difference = volume * (density[1] - density[0]) * STANDARD_GRAVITY
    drag_per_speed = 6 * np.pi * REF_VISCOSITY_AIR_STP * radius
    swept_volume = (
        np.pi * (2 * radius) ** 2 * weight_difference / drag_per_speed
    )
    # Re < 0.02 and Kn < 0.007. Allow the sub-percent slip correction.
    expected = swept_volume * np.array([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(kernel, expected, rtol=0.012, atol=0.0)
