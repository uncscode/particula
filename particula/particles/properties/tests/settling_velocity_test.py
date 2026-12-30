"""Tests for the settling velocity property calculation."""

import numpy as np
import pytest
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity,
    get_particle_settling_velocity_via_inertia,
    get_particle_settling_velocity_with_drag,
)
from scipy.optimize import brentq


def test_calculate_settling_velocity_with_floats():
    """Test the settling velocity calculation for a single float value."""
    radius = 0.001
    density = 1000.0
    slip_correction_factor = 0.9
    dynamic_viscosity = 0.001
    gravitational_acceleration = 9.80665

    expected_settling_velocity = (
        (2 * radius) ** 2
        * density
        * slip_correction_factor
        * gravitational_acceleration
        / (18 * dynamic_viscosity)
    )

    assert get_particle_settling_velocity(
        radius,
        density,
        slip_correction_factor,
        dynamic_viscosity,
        gravitational_acceleration,
    ) == pytest.approx(expected_settling_velocity)


def test_calculate_settling_velocity_with_np_array():
    """Test the settling velocity calculation for a numpy array."""
    radii_array = np.array([1e-9, 1e-6, 1e-3])
    density_array = np.array([1000.0, 2000.0, 3000.0])
    slip_correction_factor = np.array([0.9, 0.8, 0.7])
    dynamic_viscosity = 0.001
    gravitational_acceleration = 9.80665

    expected_settling_velocity = (
        (2 * radii_array) ** 2
        * density_array
        * slip_correction_factor
        * gravitational_acceleration
        / (18 * dynamic_viscosity)
    )

    assert np.allclose(
        get_particle_settling_velocity(
            radii_array,
            density_array,
            slip_correction_factor,
            dynamic_viscosity,
            gravitational_acceleration,
        ),
        expected_settling_velocity,
    )


def test_stokes_settling_balances_weight_drag_and_buoyancy():
    """Check terminal force balance for sinking, neutral and rising spheres."""
    radius = 25e-6  # m
    particle_density = np.array([1050.0, 1000.0, 950.0])  # kg/m³
    fluid_density = 1000.0  # kg/m³
    viscosity = 1e-3  # Pa·s
    gravity = 10.0  # m/s²

    # No-slip continuum flow with diameter-based Reynolds number below 0.004.
    velocity = get_particle_settling_velocity(
        particle_radius=radius,
        particle_density=particle_density,
        slip_correction_factor=1.0,
        dynamic_viscosity=viscosity,
        gravitational_acceleration=gravity,
        fluid_density=fluid_density,
    )

    # Downward is positive. Stokes drag (1851, §§42–43) opposes motion.
    volume = (4 / 3) * np.pi * radius**3
    weight = volume * particle_density * gravity
    buoyancy = volume * fluid_density * gravity
    drag = -6 * np.pi * viscosity * radius * velocity

    # Allow roundoff in the force difference and require exact neutrality.
    np.testing.assert_allclose(drag, buoyancy - weight, rtol=1e-12, atol=0.0)


def test_water_drop_stokes_range_and_drag_example():
    """Check the rounded diameters and speeds in the Stokes docstring."""
    air_density = 1.2  # kg/m³
    viscosity = 1.8e-5  # Pa·s
    # Bracket each quoted diameter to the nearest micrometre.
    diameters = np.array([36.5, 37.5, 78.5, 79.5, 200.0]) * 1e-6
    stokes = get_particle_settling_velocity(
        particle_radius=diameters / 2,
        particle_density=1000.0,
        fluid_density=air_density,
        dynamic_viscosity=viscosity,
        slip_correction_factor=1.0,
    )
    re_stokes = air_density * diameters * stokes / viscosity
    assert re_stokes[0] < 0.1 < re_stokes[1]
    assert re_stokes[2] < 1.0 < re_stokes[3]

    drag = get_particle_settling_velocity_with_drag(
        particle_radius=diameters[-1] / 2,
        particle_density=1000.0,
        fluid_density=air_density,
        dynamic_viscosity=viscosity,
        slip_correction_factor=1.0,
    )
    # At 200 µm, compare both speeds to the nearest 0.01 m/s.
    np.testing.assert_allclose(
        [stokes[-1], drag], [1.21, 0.71], rtol=0, atol=0.005
    )


def test_calculate_settling_velocity_with_invalid_inputs():
    """Test the settling velocity calculation with invalid inputs."""
    radius_invalid = "invalid"
    particle_density = 1000.0
    slip_correction_factor = 0.9
    dynamic_viscosity = 0.001
    gravitational_acceleration = 9.80665

    with pytest.raises(TypeError):
        get_particle_settling_velocity(
            radius_invalid,
            particle_density,
            slip_correction_factor,
            dynamic_viscosity,
            gravitational_acceleration,
        )


def test_get_particle_settling_velocity_via_inertia_scalar():
    """Test get_particle_settling_velocity_via_inertia with scalar inputs."""
    particle_inertia_time = 0.02  # s
    particle_radius = 0.001  # m
    relative_velocity = 0.05  # m/s
    gravitational_acceleration = 9.81  # m/s²
    slip_correction_factor = 1.0  # Default (no slip correction)
    kinematic_viscosity = 1e-6  # m²/s

    # Calculate drag correction:
    re_p = (2 * particle_radius * relative_velocity) / kinematic_viscosity
    drag_correction = 1 + 0.15 * (re_p**0.687)
    expected = (
        gravitational_acceleration
        * particle_inertia_time
        * slip_correction_factor
        / drag_correction
    )
    result = get_particle_settling_velocity_via_inertia(
        particle_inertia_time,
        particle_radius,
        relative_velocity,
        slip_correction_factor,
        gravitational_acceleration,
        kinematic_viscosity,
    )

    assert np.isclose(result, expected, atol=1e-10)


def test_get_particle_settling_velocity_via_inertia_array():
    """Test get_particle_settling_velocity_via_inertia with NumPy arrays."""
    particle_inertia_time = np.array([0.02, 0.03])
    particle_radius = np.array([0.001, 0.002])
    relative_velocity = np.array([0.05, 0.06])
    gravitational_acceleration = 9.81  # m/s²
    slip_correction_factor = np.array([1.0, 1.1])
    kinematic_viscosity = 1e-6  # m²/s

    re_p = (2 * particle_radius * relative_velocity) / kinematic_viscosity
    drag_correction = 1 + 0.15 * (re_p**0.687)
    expected = (
        gravitational_acceleration
        * particle_inertia_time
        * slip_correction_factor
        / drag_correction
    )
    result = get_particle_settling_velocity_via_inertia(
        particle_inertia_time,
        particle_radius,
        relative_velocity,
        slip_correction_factor,
        gravitational_acceleration,
        kinematic_viscosity,
    )

    assert np.allclose(result, expected, atol=1e-10)


def test_get_particle_settling_velocity_via_inertia_invalid():
    """Test that get_particle_settling_velocity_via_inertia raises errors for
    invalid inputs.
    """
    kinematic_viscosity = 1e-6  # m²/s
    # Test passing an invalid type for particle_inertia_time.
    with pytest.raises(TypeError):
        get_particle_settling_velocity_via_inertia(
            "invalid", 0.001, 0.05, 1.0, 9.81, kinematic_viscosity
        )

    # Test negative particle_inertia_time.
    with pytest.raises(ValueError):
        get_particle_settling_velocity_via_inertia(
            -0.02, 0.001, 0.05, 1.0, 9.81, kinematic_viscosity
        )

    with pytest.raises(ValueError):
        get_particle_settling_velocity_via_inertia(
            0.02, 0.001, 0.05, -1.0, 9.81, kinematic_viscosity
        )

    with pytest.raises(ValueError):
        get_particle_settling_velocity_via_inertia(
            0.02, 0.001, 0.05, 1.0, -9.81, kinematic_viscosity
        )


def test_get_particle_settling_velocity_with_drag_scalar_stokes():
    """Test with scalar inputs within the Stokes regime."""
    particle_radius = 1e-6  # m
    particle_density = 1000.0  # kg/m³
    fluid_density = 1.225  # kg/m³ (air at sea level)
    dynamic_viscosity = 1.81e-5  # Pa·s (air at 15°C)
    slip_correction_factor = 1.0  # Dimensionless
    gravitational_acceleration = 9.80665  # m/s²

    # Expected settling velocity using the Stokes formula
    expected_velocity = get_particle_settling_velocity(
        particle_radius,
        particle_density,
        slip_correction_factor,
        dynamic_viscosity,
        gravitational_acceleration,
    )

    # Obtained settling velocity using the function under test
    calculated_velocity = get_particle_settling_velocity_with_drag(
        particle_radius,
        particle_density,
        fluid_density,
        dynamic_viscosity,
        slip_correction_factor,
        gravitational_acceleration,
    )

    # Assert that the calculated velocity matches the expected velocity
    assert np.isclose(calculated_velocity, expected_velocity, atol=1e-4)


def test_get_particle_settling_velocity_with_drag_array_stokes():
    """Test with array inputs within the Stokes regime."""
    particle_radius = np.array([1e-7, 5e-7, 1e-6])  # m
    particle_density = np.array([1000.0, 1100.0, 1200.0])  # kg/m³
    fluid_density = 1.225  # kg/m³ (air at sea level)
    dynamic_viscosity = 1.81e-5  # Pa·s
    slip_correction_factor = np.array([1.0, 1.0, 1.0])  # Dimensionless
    gravitational_acceleration = 9.80665  # m/s²

    # Expected settling velocities using the Stokes formula
    expected_velocity = get_particle_settling_velocity(
        particle_radius,
        particle_density,
        slip_correction_factor,
        dynamic_viscosity,
        gravitational_acceleration,
    )

    # Calculated settling velocities using the function under test
    calculated_velocity = get_particle_settling_velocity_with_drag(
        particle_radius,
        particle_density,
        fluid_density,
        dynamic_viscosity,
        slip_correction_factor,
        gravitational_acceleration,
    )

    # Assert that the calculated velocities match the expected velocities
    assert np.allclose(calculated_velocity, expected_velocity, atol=1e-4)


def test_get_particle_settling_velocity_with_drag_scalar_non_stokes():
    """Test with scalar inputs in the non-Stokes regime."""
    particle_radius = 1e-3  # m (larger particle)
    particle_density = 2500.0  # kg/m³
    fluid_density = 1000.0  # kg/m³ (e.g., water)
    dynamic_viscosity = 1e-3  # Pa·s (water at 20°C)
    slip_correction_factor = 1.0  # Dimensionless
    gravitational_acceleration = 9.80665  # m/s²

    # Stokes formula not valid here, use empirical or known value
    # For demonstration, assume expected velocity (empirical data)
    # For simplicity, ensure function returns positive value

    calculated_velocity = get_particle_settling_velocity_with_drag(
        particle_radius,
        particle_density,
        fluid_density,
        dynamic_viscosity,
        slip_correction_factor,
        gravitational_acceleration,
    )

    # Assert that the calculated velocity is reasonable (greater than zero)
    assert calculated_velocity > 0.0

    # Optionally, compare with an expected value if available
    # expected_velocity = ...  # Define expected value based on empirical data
    # assert np.isclose(calculated_velocity, expected_velocity, rtol=0.1)


def test_get_particle_settling_velocity_with_drag_array_non_stokes():
    """Test with array inputs in the non-Stokes regime."""
    particle_radius = np.array([5e-4, 1e-3, 2e-3])  # m
    particle_density = np.array([2600.0, 2700.0, 2800.0])  # kg/m³
    fluid_density = 1000.0  # kg/m³
    dynamic_viscosity = 1e-3  # Pa·s
    slip_correction_factor = np.array([1.0, 1.0, 1.0])  # Dimensionless
    gravitational_acceleration = 9.80665  # m/s²

    calculated_velocity = get_particle_settling_velocity_with_drag(
        particle_radius,
        particle_density,
        fluid_density,
        dynamic_viscosity,
        slip_correction_factor,
        gravitational_acceleration,
    )

    # Assert that all calculated velocities are greater than zero
    assert np.all(calculated_velocity > 0.0)


@pytest.mark.parametrize("slip", [1.0, 1.01])
def test_get_particle_settling_velocity_with_drag_transition(slip):
    """Check both sides of the default switch with and without slip."""
    particle_density = 1001.0  # kg/m³
    fluid_density = 1.0  # kg/m³
    viscosity = 2e-5  # Pa·s
    gravity = 10.0  # m/s²
    net_weight_per_volume = (particle_density - fluid_density) * gravity

    # Solve Re = 0.1 for diameter using the slip-corrected Stokes speed.
    cutoff_diameter = (
        0.1 * 18 * viscosity**2 / (fluid_density * net_weight_per_volume * slip)
    ) ** (1 / 3)
    diameters = cutoff_diameter * np.array([0.999, 1.001])
    no_slip = net_weight_per_volume * diameters**2 / (18 * viscosity)
    corrected = slip * no_slip
    re_stokes = fluid_density * diameters * corrected / viscosity
    assert re_stokes[0] < 0.1 < re_stokes[1] < 1.0

    velocities = get_particle_settling_velocity_with_drag(
        particle_radius=diameters / 2,
        particle_density=particle_density,
        fluid_density=fluid_density,
        dynamic_viscosity=viscosity,
        slip_correction_factor=slip,
        gravitational_acceleration=gravity,
        tol=1e-12,
    )

    # Above the switch, drag with C_D = 24/Re gives the no-slip speed.
    np.testing.assert_allclose(
        velocities, [corrected[0], no_slip[1]], rtol=1e-7, atol=0
    )


@pytest.mark.parametrize("tol", [1e-6, 1e-12])
def test_sphere_speed_increases_through_reynolds_one(tol):
    """The three scalar speeds used to decrease along the Re = 1 jump."""
    diameters = np.array([58.4e-6, 60e-6, 61e-6])
    speeds = [
        get_particle_settling_velocity_with_drag(
            float(d / 2), 2500.0, 1.2, 1.8e-5, 1.0, tol=tol
        )
        for d in diameters
    ]
    assert all(isinstance(speed, float) for speed in speeds)
    assert speeds[0] < speeds[1] < speeds[2]
    _check_sphere_balance(diameters, speeds, rtol=3e-6 if tol == 1e-6 else 5e-8)


def test_sphere_drag_balance_across_both_ends_of_transition():
    """Bracket both joins and include Stokes and finite-Re controls."""
    # Re * (drag / Stokes drag) equals the no-slip Stokes Reynolds number.
    joins = np.cbrt(
        np.array([0.2, 1.15])
        * 18
        * (1.8e-5) ** 2
        / (1.2 * (2500 - 1.2) * 9.80665)
    )
    diameters = np.sort(
        np.concatenate(
            (
                np.linspace(20e-6, 90e-6, 141),
                joins,
                joins * 0.99999,
                joins * 1.00001,
            )
        )
    )
    speeds = get_particle_settling_velocity_with_drag(
        diameters / 2, 2500.0, 1.2, 1.8e-5, 1.0, tol=1e-12
    )
    assert speeds.shape == diameters.shape
    assert np.all(np.diff(speeds) > 0)
    _check_sphere_balance(diameters, speeds, rtol=5e-8)


def _check_sphere_balance(diameters, speeds, rtol):
    """Solve dimensional drag minus net weight independently in SI units."""
    viscosity = 1.8e-5
    fluid_density = 1.2
    log_re = np.log([0.2, 1.0])
    log_factor = np.log([1.0, 1.15])

    def residual(speed, diameter):
        re = fluid_density * diameter * speed / viscosity
        if re <= 0.2:
            factor = 1.0
        elif re < 1:
            factor = np.exp(np.interp(np.log(re), log_re, log_factor))
        else:
            factor = 1 + 0.15 * re**0.687
        drag = 3 * np.pi * viscosity * diameter * speed * factor
        weight = np.pi * diameter**3 / 6 * (2500 - fluid_density) * 9.80665
        return drag / weight - 1

    for diameter, speed in zip(diameters, speeds, strict=True):
        root = brentq(residual, 0, 1, args=(diameter,), xtol=1e-14)
        assert speed == pytest.approx(root, rel=rtol, abs=0)
        assert abs(residual(speed, diameter)) < rtol


def test_get_particle_settling_velocity_with_drag_invalid_inputs():
    """Test handling of invalid inputs."""
    # Negative particle radius
    with pytest.raises(ValueError):
        get_particle_settling_velocity_with_drag(
            -1e-6,  # Invalid radius
            1000.0,
            1.225,
            1.81e-5,
            1.0,
        )

    # Zero fluid viscosity
    with pytest.raises(ZeroDivisionError):
        get_particle_settling_velocity_with_drag(
            1e-6,
            1000.0,
            1.225,
            0.0,  # Invalid dynamic viscosity
            1.0,
        )

    # Negative dynamic viscosity
    with pytest.raises(ValueError):
        get_particle_settling_velocity_with_drag(
            1e-6,
            1000.0,
            1.225,
            -1.0e-5,  # Invalid dynamic viscosity
            1.0,
        )


def test_get_particle_settling_velocity_with_drag_extreme_values():
    """Test the function with extreme input values."""
    # Extremely small particle radius
    particle_radius = 1e-9  # m
    particle_density = 1000.0  # kg/m³
    fluid_density = 1.225  # kg/m³
    dynamic_viscosity = 1.81e-5  # Pa·s
    slip_correction_factor = 1.0

    calculated_velocity = get_particle_settling_velocity_with_drag(
        particle_radius,
        particle_density,
        fluid_density,
        dynamic_viscosity,
        slip_correction_factor,
    )

    # Assert that the calculated velocity is reasonable
    assert calculated_velocity >= 0.0

    # Extremely large particle radius
    particle_radius = 0.1  # m (10 cm)
    calculated_velocity = get_particle_settling_velocity_with_drag(
        particle_radius,
        particle_density,
        fluid_density,
        dynamic_viscosity,
        slip_correction_factor,
    )

    assert calculated_velocity >= 0.0


@pytest.mark.parametrize(
    "factor", [1.0, np.ones(3), 1.4, np.array([1, 1.4, 2])]
)
def test_shape_scales_stokes_and_prescribed_inertia(factor):
    """All four routes retain unity and scale a prescribed drag exactly."""
    from particula.particles import (
        get_particle_settling_velocity_via_system_state,
    )

    radius = np.array([1, 2, 3]) * 1e-6
    for function, args in (
        (get_particle_settling_velocity, (radius, 2650, 1.1, 1.8e-5)),
        (
            get_particle_settling_velocity_via_inertia,
            (0.002, radius, 0.1, 1.05, 9.81, 1.5e-5),
        ),
        (
            get_particle_settling_velocity_via_system_state,
            (radius, 2650, 298.15, 101325),
        ),
        (
            get_particle_settling_velocity_with_drag,
            (radius, 2650, 1.2, 1.8e-5, 1.1),
        ),
    ):
        sphere = function(*args)
        np.testing.assert_array_equal(
            function(*args, shape_factor=factor), sphere / factor
        )


@pytest.mark.parametrize(
    "factor",
    [
        0.999,
        True,
        -np.inf,
        np.inf,
        np.nan,
        1j,
        "1.5",
        np.array([1, 0.9]),
        np.ones((2, 1)),
        np.ones(3),
        np.ma.array([1, 2], mask=[False, True]),
    ],
)
def test_shape_rejects_invalid_drag_ratios(factor):
    """Invalid factors never add a broadcast axis or reduce resistance."""
    with pytest.raises(ValueError, match="shape_factor"):
        get_particle_settling_velocity_with_drag(
            np.array([1e-6, 2e-6]), 2650, 1.2, 1.8e-5, 1, shape_factor=factor
        )


def test_dense_dust_balance_and_rounded_table():
    """Reconstruct #2275 with negligible buoyancy, g=9.81 and λ=66 nm."""
    diameter = np.array([2, 10, 20, 40]) * 1e-6
    kn = 2 * 66e-9 / diameter
    slip = 1 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn))
    args = (diameter / 2, 2650, 1.2, 1.8e-5, slip, 9.81)
    model = "schiller_naumann_dense"
    sphere = get_particle_settling_velocity_with_drag(*args, drag_model=model)
    dust = get_particle_settling_velocity_with_drag(
        *args, drag_model=model, shape_factor=1.4
    )
    for chi, speed in ((1.0, sphere), (1.4, dust)):
        # Check forces in N independently of the dimensionless speed solver.
        weight = np.pi * diameter**3 / 6 * 2650 * 9.81
        re = 1.2 * speed * diameter / 1.8e-5
        drag = (
            3
            * np.pi
            * 1.8e-5
            * diameter
            * speed
            * chi
            / slip
            * (1 + 0.15 * re**0.687)
        )
        np.testing.assert_allclose(drag, weight, rtol=1e-12, atol=0)
    rounded = np.column_stack((sphere, dust, sphere / 1.4)) * 100
    expected = [
        [0.0348, 0.0248, 0.0248],
        [0.812, 0.581, 0.580],
        [3.18, 2.28, 2.27],
        [12.06, 8.73, 8.62],
    ]
    for row, target, decimals in zip(
        rounded, expected, (4, 3, 2, 2), strict=True
    ):
        np.testing.assert_array_equal(row.round(decimals), target)
    assert dust[-1] > 1.01 * sphere[-1] / 1.4


def test_standard_drag_shape_in_force_balance():
    """Check the no-slip interpolation, finite-Re and constant-Cd branches."""
    diameter = np.array([40e-6, 200e-6, 5e-3])
    args = (diameter / 2, 2650, 1.2, 1.8e-5, 1.04)
    chi = np.array([1.2, 1.4, 1.6])
    solve = get_particle_settling_velocity_with_drag
    np.testing.assert_array_equal(solve(*args), solve(*args, shape_factor=1))
    speed = solve(*args, shape_factor=chi, tol=1e-12)
    re = 1.2 * diameter * speed / 1.8e-5
    assert 0.2 < re[0] < 1 < re[1] < 1000 < re[2]
    cd = np.array(
        [
            24 / re[0] * 1.15 ** (np.log(re[0] / 0.2) / np.log(5)),
            24 / re[1] * (1 + 0.15 * re[1] ** 0.687),
            0.44,
        ]
    )
    drag = 0.5 * 1.2 * speed**2 * chi * cd * np.pi * diameter**2 / 4
    weight = np.pi * diameter**3 / 6 * (2650 - 1.2) * 9.80665
    np.testing.assert_allclose(drag, weight, rtol=5e-8, atol=0)
    with pytest.raises(ValueError, match="Re <= 1000"):
        solve(*args, drag_model="schiller_naumann_dense")
    with pytest.raises(ValueError, match="denser than the fluid"):
        solve(1e-6, 1.2, 1.2, 1.8e-5, 1, drag_model="schiller_naumann_dense")
    with pytest.raises(ValueError, match="drag_model"):
        solve(*args, drag_model="unknown")
