"""Independent limits and transport checks for chamber wall loss."""

import numpy as np
from numpy.testing import assert_allclose
from particula.dynamics.properties.wall_loss_coefficient import (
    get_rectangle_wall_loss_coefficient,
    get_rectangle_wall_loss_coefficient_via_system_state,
    get_spherical_wall_loss_coefficient,
    get_spherical_wall_loss_coefficient_via_system_state,
)
from particula.dynamics.wall_loss import (
    ChargedWallLossStrategy,
    get_charged_wall_loss_rate,
    get_rectangle_wall_loss_rate,
    get_spherical_wall_loss_rate,
)
from scipy.constants import R, elementary_charge, g, k

_TEMPERATURE = 273.15  # K, the reference temperature for air viscosity.
_VISCOSITY = 1.716e-5  # Pa s, the reference viscosity of air at 273.15 K.
_PRESSURE = 101325.0  # Pa
_ROUNDOFF = 2e-14  # Float64 rounding across a few arithmetic operations.


def _slip_correction(radius, pressure):
    """Evaluate the air mean free path and Cunningham fit in SI units."""
    mean_free_path = (_VISCOSITY / pressure) * np.sqrt(
        np.pi * R * _TEMPERATURE / (2 * 0.0289644)
    )
    knudsen = mean_free_path / radius
    return 1 + knudsen * (1.257 + 0.4 * np.exp(-1.1 / knudsen))


def _diffusion_only_coefficient(eddy_rate, diffusion, area, volume):
    """Integrate 1/(D + k_e y^2) across the absorbing wall layer."""
    deposition_speed = 2 * np.sqrt(eddy_rate * diffusion) / np.pi
    return deposition_speed * area / volume


def test_spherical_coefficient_diffusion_and_settling_limits():
    """A sphere collects diffusion on its walls and settling on its footprint."""
    radius = 0.7
    eddy_rate = 0.25
    diffusion = 3e-9
    settling = 1e-4
    area = 4 * np.pi * radius**2
    volume = area * radius / 3
    expected = [
        _diffusion_only_coefficient(eddy_rate, diffusion, area, volume),
        settling * np.pi * radius**2 / volume,
        0.0,
    ]
    result = get_spherical_wall_loss_coefficient(
        np.array([eddy_rate, 0.0, 0.0]),
        diffusion,
        np.array([0.0, settling, 0.0]),
        radius,
    )
    assert_allclose(result, expected, rtol=_ROUNDOFF, atol=0.0)


def test_rectangular_coefficient_diffusion_and_settling_limits():
    """All six faces collect diffusion, while only the floor collects settling."""
    length, width, height = (1.2, 0.5, 0.8)
    eddy_rate = 0.25
    diffusion = 3e-9
    settling = 1e-4
    area = 2 * (length * width + length * height + width * height)
    volume = length * width * height
    expected = [
        _diffusion_only_coefficient(eddy_rate, diffusion, area, volume),
        settling * length * width / volume,
        0.0,
    ]
    result = get_rectangle_wall_loss_coefficient(
        eddy_rate,
        np.array([diffusion, 0.0, 0.0]),
        np.array([0.0, settling, 0.0]),
        (length, width, height),
    )
    assert_allclose(result, expected, rtol=_ROUNDOFF, atol=0.0)


def test_spherical_system_state_coefficient_tracks_pressure_through_slip():
    """Ultrafine particles follow the square-root dependence on mobility."""
    radius = 5e-9
    pressure = 0.55 * _PRESSURE
    low_pressure, standard_pressure = [
        get_spherical_wall_loss_coefficient_via_system_state(
            wall_eddy_diffusivity=0.2,
            particle_radius=radius,
            particle_density=1000.0,
            temperature=_TEMPERATURE,
            pressure=state_pressure,
            chamber_radius=0.6,
        )
        for state_pressure in (pressure, _PRESSURE)
    ]
    expected_ratio = np.sqrt(
        _slip_correction(radius, pressure) / _slip_correction(radius, _PRESSURE)
    )
    # At 5 nm, v_s / sqrt(k_e D) is below 3e-5 at both pressures.
    assert_allclose(
        low_pressure / standard_pressure, expected_ratio, rtol=3e-5, atol=0.0
    )


def test_rectangular_system_state_coefficient_uses_bin_density():
    """Different material densities give different floor fluxes at one radius."""
    radius = 2e-6
    density = np.array([850.0, 1800.0])
    eddy_rate = 1e-6
    length, width, height = (0.9, 0.5, 0.7)
    slip = _slip_correction(radius, _PRESSURE)
    mobility = slip / (6 * np.pi * _VISCOSITY * radius)
    diffusion = k * _TEMPERATURE * mobility
    weight = (4 * np.pi / 3) * radius**3 * density * g
    side_coefficient = _diffusion_only_coefficient(
        eddy_rate,
        diffusion,
        2 * height * (length + width),
        length * width * height,
    )
    # Even the lighter particles have pi*v_s/(4*sqrt(k_e*D)) above 1000,
    # so the opposing ceiling flux is negligible in float64.
    expected = side_coefficient + weight * mobility / height
    result = get_rectangle_wall_loss_coefficient_via_system_state(
        eddy_rate,
        radius,
        density,
        _TEMPERATURE,
        _PRESSURE,
        (length, width, height),
    )
    assert_allclose(result, expected, rtol=_ROUNDOFF, atol=0.0)


def test_spherical_rate_preserves_independent_bin_populations():
    """Doubling chamber radius and changing counts scale each sink separately."""
    radius = np.array([20e-9, 120e-9, 1e-6])
    concentration = np.array([20.0, 3e7, 4e5])
    abundance_factors = np.array([0.1, 2.0, 0.0])
    reference = get_spherical_wall_loss_rate(
        0.08, radius, 1000.0, concentration, _TEMPERATURE, _PRESSURE, 0.4
    )
    result = get_spherical_wall_loss_rate(
        0.08,
        radius,
        1000.0,
        abundance_factors * concentration,
        _TEMPERATURE,
        _PRESSURE,
        0.8,
    )
    assert np.all(reference < 0)
    assert_allclose(
        result, abundance_factors * reference / 2, rtol=_ROUNDOFF, atol=0.0
    )


def test_rectangular_rate_changes_when_rotating_the_floor():
    """Rotating the chamber changes the number flux per unit air volume."""
    radius = 2e-6
    density = 1200.0
    concentration = np.array([1e3, 3e7, 0.0])
    eddy_rate = 1e-6
    length, width, height = (1.2, 0.8, 0.4)
    mobility = _slip_correction(radius, _PRESSURE) / (
        6 * np.pi * _VISCOSITY * radius
    )
    settling = (4 * np.pi / 3) * radius**3 * density * g * mobility
    diffusion_speed = (
        2 * np.sqrt(eddy_rate * k * _TEMPERATURE * mobility) / np.pi
    )
    # When width becomes the height, the exposed side area also changes.
    # In the settling-dominated limit, the vertical flux is v_s times floor area.
    expected = (
        -concentration
        * (settling - 2 * diffusion_speed)
        * (1 / height - 1 / width)
    )
    shallow = get_rectangle_wall_loss_rate(
        eddy_rate,
        radius,
        density,
        concentration,
        _TEMPERATURE,
        _PRESSURE,
        (length, width, height),
    )
    tall = get_rectangle_wall_loss_rate(
        eddy_rate,
        radius,
        density,
        concentration,
        _TEMPERATURE,
        _PRESSURE,
        (length, height, width),
    )
    assert_allclose(shallow - tall, expected, rtol=_ROUNDOFF, atol=0.0)


def test_charged_rate_contains_signed_stokes_drift():
    """The odd-in-charge rate isolates the continuum electrical mobility."""
    radius = 1e-6
    chamber_radius = 0.7
    electric_field = 300.0
    charge = 4
    concentration = np.array([2e5, 6e7])
    rate = get_charged_wall_loss_rate(
        wall_eddy_diffusivity=0.12,
        particle_radius=np.full(2, radius),
        particle_density=1050.0,
        particle_concentration=concentration,
        particle_charge=np.array([-charge, charge], dtype=float),
        temperature=_TEMPERATURE,
        pressure=_PRESSURE,
        chamber_geometry="spherical",
        chamber_radius=chamber_radius,
        wall_electric_field=electric_field,
    )
    assert np.all(rate < 0)  # Both lanes are away from the zero-loss clamp.
    loss_coefficient = -rate / concentration
    force = charge * elementary_charge * electric_field
    drift_speed = force / (6 * np.pi * _VISCOSITY * radius)
    assert_allclose(
        loss_coefficient[1] - loss_coefficient[0],
        2 * drift_speed / chamber_radius,
        rtol=1e-12,  # Subtracting two much larger neutral coefficients.
        atol=0.0,
    )


def test_charged_coefficient_image_enhancement_scales_as_charge_squared_over_radius():
    """Image enhancement is even in charge and weaker at larger radius."""
    strategy = ChargedWallLossStrategy(
        wall_eddy_diffusivity=0.12,
        chamber_geometry="spherical",
        chamber_radius=0.7,
    )
    result = strategy.compute_coefficient_from_arrays(
        particle_radius=np.array([40, 40, 40, 40, 100, 100]) * 1e-9,
        particle_density=np.full(6, 1050.0),
        particle_charge=np.array([0.0, 2.0, -2.0, 4.0, 0.0, 2.0]),
        temperature=_TEMPERATURE,
        pressure=_PRESSURE,
    )
    neutral_per_radius = result[[0, 0, 0, 0, 4, 4]]
    log_enhancement = np.log(result / neutral_per_radius)
    assert log_enhancement[1] > 0
    assert_allclose(
        log_enhancement / log_enhancement[1],
        [0.0, 1.0, 1.0, 4.0, 0.0, 0.4],
        rtol=2e-13,
        atol=0.0,
    )
