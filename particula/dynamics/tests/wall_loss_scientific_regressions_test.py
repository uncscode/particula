"""Independent limits and transport checks for chamber wall loss."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula.dynamics.properties.wall_loss_coefficient import (
    _absorbing_face_velocities,
    get_rectangle_wall_loss_coefficient,
    get_rectangle_wall_loss_coefficient_via_system_state,
    get_spherical_wall_loss_coefficient,
    get_spherical_wall_loss_coefficient_via_system_state,
)
from particula.dynamics.wall_loss import (
    ChargedWallLossStrategy,
    CoupledRectangularWallLossStrategy,
    RectangularWallLossStrategy,
    WallLossFactory,
    get_charged_wall_loss_rate,
    get_rectangle_wall_loss_rate,
    get_spherical_wall_loss_rate,
)
from particula.particles import ParticleData
from scipy.constants import R, elementary_charge, epsilon_0, g, k
from scipy.integrate import quad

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


def test_constructed_product_exceeds_image_transport_scales():
    """A constructed +2 state tests deposition, not collision frequency."""
    temperature = 298.15
    radius = 2e-9 * np.cbrt(2.0)
    mass = 4 * np.pi / 3 * radius**3 * 1000
    particle = ParticleData(
        masses=np.array([[[mass]]]),
        density=np.array([1000.0]),
        population=np.array([[1e6]]),
        charge=np.array([[2.0]]),
        volume=np.array([1.0]),
        distribution_type="discrete",
    )
    wall = ChargedWallLossStrategy(1e-3, "spherical", chamber_radius=0.5)
    neutral = wall.loss_coefficient_for_particles(
        np.array([radius]), np.array([1000.0]), temperature, _PRESSURE
    )
    with pytest.warns(RuntimeWarning, match="image.*thermal flux"):
        coefficient = wall.loss_coefficient(particle, temperature, _PRESSURE)
    # The warning preserves the legacy rate for reproducibility.
    exponent = (2 * elementary_charge) ** 2 / (
        8 * np.pi * epsilon_0 * 1.000530569 * radius * k * temperature
    )
    assert_allclose(coefficient, neutral * np.exp(exponent), rtol=2e-13, atol=0)
    speed = coefficient[0] * 0.5 / 3
    assert speed > 1e13 * np.sqrt(k * temperature / (2 * np.pi * mass))

    # Independent comparison only. For a conducting plane, the image drift
    # is D*b/x². Beyond X the integrated drift divided by total diffusivity
    # is at most b/X. Discard the inner layer to bound the steady flux.
    kn = 68e-9 / radius
    slip = 1 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn))
    diffusion = k * temperature * slip / (6 * np.pi * 1.84e-5 * radius)
    b = (2 * elementary_charge) ** 2 / (
        16 * np.pi * epsilon_0 * k * temperature
    )
    cutoff = 50e-6
    resistance = np.pi / (2 * np.sqrt(1e-3 * diffusion))
    upper_speed = np.exp(b / cutoff) / (resistance - cutoff / diffusion)
    assert 0 < upper_speed < 1e-5
    assert speed > 1e19 * upper_speed

    with (
        pytest.warns(RuntimeWarning, match="image.*thermal flux"),
        pytest.raises(ValueError, match="smaller finite"),
    ):
        wall.step(particle, temperature, _PRESSURE, 1.0)
    np.testing.assert_array_equal(particle.population, [[1e6]])


@pytest.mark.parametrize("charge", [-1.0, 1.0])
def test_image_warning_tracks_diffusive_flux_at_fixed_charge(charge):
    """Vary mixing across the kinetic benchmark with fixed contact energy."""
    radius = 2e-9
    mass = 4 * np.pi / 3 * radius**3 * 1000
    thermal = np.sqrt(k * _TEMPERATURE / (2 * np.pi * mass))
    diffusion = (
        k
        * _TEMPERATURE
        * _slip_correction(radius, _PRESSURE)
        / (6 * np.pi * _VISCOSITY * radius)
    )
    exponent = elementary_charge**2 / (
        8 * np.pi * epsilon_0 * 1.000530569 * radius * k * _TEMPERATURE
    )
    crossover = (np.pi * thermal / (2 * np.exp(exponent))) ** 2 / diffusion

    def rate(mixing):
        return get_charged_wall_loss_rate(
            mixing,
            radius,
            1000.0,
            1e6,
            charge,
            _TEMPERATURE,
            _PRESSURE,
            "rectangular",
            chamber_dimensions=(0.5, 0.8, 1.0),
        )

    quiet = rate(0.99 * crossover)
    with pytest.warns(RuntimeWarning, match="image.*thermal flux"):
        flagged = rate(1.01 * crossover)
    assert flagged < quiet < 0


def test_charged_coefficient_image_enhancement_scales_as_charge_squared_over_radius():
    """Image enhancement is even in charge and weaker at larger radius."""
    strategy = ChargedWallLossStrategy(
        wall_eddy_diffusivity=0.12,
        chamber_geometry="spherical",
        chamber_radius=0.7,
    )
    # The +4 lane tests the implemented scaling outside the thermal benchmark.
    with pytest.warns(RuntimeWarning, match="image.*thermal flux"):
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


def _film_flux(outward_velocity, u):
    """Integrate the steady 1-D transport equation from core to wall.

    In fractional film resistance s, J = v*C - u*dC/ds. Integrate with
    factor exp(-v*s/u) and impose C(0)=1 and C(1)=0. Numerical quadrature
    avoids the closed-form pair law and evaluates each face independently.
    """
    integral, _ = quad(lambda s: np.exp(-outward_velocity * s / u), 0, 1)
    return u / integral


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("field", [-260.0, 260.0])
def test_coupled_rectangle_matches_six_independent_films(axis, field):
    """Use unequal lengths and settling to detect double counting."""
    dimensions = (1.5, 0.4, 0.7)
    eddy = 0.12
    radii = np.array([30, 85, 200]) * 1e-9
    densities = np.array([1200.0, 1600.0, 980.0])
    charges = np.array([-1.0, 0.0, 2.0])
    mobility = _slip_correction(radii, _PRESSURE) / (
        6 * np.pi * _VISCOSITY * radii
    )
    drift = field * elementary_charge * charges * mobility
    settling = 4 * np.pi / 3 * radii**3 * densities * g * mobility
    u = 2 * np.sqrt(eddy * k * _TEMPERATURE * mobility) / np.pi
    low, high = _absorbing_face_velocities(u, drift)
    expected = []
    spacing, other = dimensions[:2] if axis == "x" else dimensions[1::-1]
    for i, speed in enumerate(u):
        faces = [_film_flux(sign * drift[i], speed) for sign in (-1, 1)]
        assert_allclose([low[i], high[i]], faces, rtol=2e-14)
        horizontal = sum(
            _film_flux(sign * settling[i], speed) for sign in (-1, 1)
        )
        expected.append(
            sum(faces) / spacing
            + 2 * speed / other
            + horizontal / dimensions[2]
        )
    strategy = CoupledRectangularWallLossStrategy(
        eddy, dimensions, field_axis=axis, wall_electric_field=field
    )
    for sign in (-1, 1):
        actual = strategy.compute_coefficient_from_arrays(
            radii, densities, charges * sign, _TEMPERATURE, _PRESSURE
        )
        assert_allclose(actual, expected, rtol=3e-14)


def test_coupled_zero_and_extreme_drift_limits():
    """Test neutral recovery and the weak and strong drift limits."""
    dimensions = (0.4, 0.7, 1.5)
    args = (np.array([30e-9, 200e-9]), np.array([1300.0, 900.0]))
    neutral = RectangularWallLossStrategy(0.1, dimensions)
    expected = neutral.loss_coefficient_for_particles(
        *args, _TEMPERATURE, _PRESSURE
    )
    strategy = CoupledRectangularWallLossStrategy(
        0.1, dimensions, field_axis="y", wall_electric_field=0.0
    )
    for field, charge in [(0.0, 2.0), (1500.0, 0.0), (1e-13, -1.0)]:
        strategy.wall_electric_field = field
        actual = strategy.compute_coefficient_from_arrays(
            *args, np.full(2, charge), _TEMPERATURE, _PRESSURE
        )
        assert_allclose(actual, expected, rtol=3e-16)
    u = np.full(3, 1e-5)
    drift = np.array([2e-10, -1.0, 1.0])
    low, high = _absorbing_face_velocities(u, drift)
    assert_allclose(low[0] + high[0], 2e-5 * (1 + 1e-10 / 3), rtol=4e-16)
    assert_allclose(
        (low[1:] + high[1:]) / dimensions[1],
        np.abs(drift[1:]) / dimensions[1],
        rtol=1e-15,
    )
    np.testing.assert_array_equal(low[1:], [1.0, 0.0])
    np.testing.assert_array_equal(high[1:], [0.0, 1.0])


@pytest.mark.parametrize("convert_units", [False, True], ids=["si", "pint"])
def test_coupled_factory_units_and_backend_boundaries(convert_units):
    """Check factory units, restart identity and prepared field settings."""
    from particula.dynamics import WallLoss
    from particula.execution.cpu_configuration import cpu_process_identity
    from particula.execution.prepared_processes import _wall_loss_plan

    if convert_units:
        pytest.importorskip("pint")
        inputs = {
            "wall_eddy_diffusivity": 6.0,
            "wall_eddy_diffusivity_units": "1/min",
            "chamber_dimensions": (60.0, 80.0, 100.0),
            "chamber_dimensions_units": "cm",
            "wall_electric_field": -0.25,
            "wall_electric_field_units": "kV/m",
        }
    else:
        inputs = {
            "wall_eddy_diffusivity": 0.1,
            "chamber_dimensions": (0.6, 0.8, 1.0),
            "wall_electric_field": -250.0,
        }
    strategy = WallLossFactory().get_strategy(
        "coupled_rectangular",
        {
            **inputs,
            "field_axis": "y",
            "distribution_type": "particle_resolved",
        },
    )
    assert isinstance(strategy, CoupledRectangularWallLossStrategy)
    assert strategy.wall_electric_field == -250.0
    assert strategy.wall_eddy_diffusivity == pytest.approx(0.1)
    assert strategy.chamber_dimensions == pytest.approx((0.6, 0.8, 1.0))
    assert strategy.field_axis == "y"
    process = WallLoss(strategy)
    identity = cpu_process_identity(process)
    strategy.field_axis = "x"
    assert cpu_process_identity(process) != identity
    values = _wall_loss_plan(strategy).values
    assert values["mode"] == "coupled"
    assert values["field_axis"] == "x"
    assert values["wall_electric_field"] == -250.0


@pytest.mark.parametrize(
    "axis, field", [("z", 1), ("y", (1, 0, 0)), ("x", np.inf)]
)
def test_coupled_rejects_invalid_controls(axis, field):
    """No vertical field, vector norm, or nonfinite drift is admitted."""
    with pytest.raises(ValueError, match="field_axis|wall_electric_field"):
        CoupledRectangularWallLossStrategy(
            0.1, (1, 1, 1), field_axis=axis, wall_electric_field=field
        )


@pytest.mark.parametrize("geometry", ["spherical", "cylindrical"])
@pytest.mark.parametrize("field", [0.0, -175.0, 430.0])
def test_curved_films_against_independent_surface_flux(geometry, field):
    """Integrate flux over all normals, including the cylinder caps."""
    radius = 120e-9
    density = 1600.0
    eddy = 0.025
    chamber_radius = 0.35
    height = 0.77
    mobility = _slip_correction(radius, _PRESSURE) / (
        6 * np.pi * _VISCOSITY * radius
    )
    settling = 4 * np.pi / 3 * radius**3 * density * g * mobility
    u = 2 * np.sqrt(eddy * k * _TEMPERATURE * mobility) / np.pi
    parameters = dict(
        wall_eddy_diffusivity=eddy,
        chamber_radius=chamber_radius,
        field_axis="y",
        wall_electric_field=field,
    )
    if geometry == "cylindrical":
        parameters["chamber_height"] = height
    model = WallLossFactory().get_strategy("coupled_" + geometry, parameters)
    charges = np.array([0.0, 1.0, -1.0])
    args = (np.full(3, radius), np.full(3, density))
    actual = model.compute_coefficient_from_arrays(
        *args, charges, _TEMPERATURE, _PRESSURE
    )
    expected = []
    for charge in charges:
        drift = field * elementary_charge * charge * mobility
        if geometry == "spherical":
            # Integrate outward drift in the original gravity frame, without
            # replacing the two velocities by the magnitude of their sum.
            def ring(mu, drift=drift):
                horizontal = drift * np.sqrt(1 - mu**2)
                return quad(
                    lambda phi: _film_flux(
                        horizontal * np.sin(phi) - settling * mu, u
                    ),
                    0,
                    2 * np.pi,
                    epsabs=1e-17,
                )[0]

            integral = quad(ring, -1, 1, epsabs=1e-17)[0]
            expected.append(3 * integral / (4 * np.pi * chamber_radius))
        else:
            side = quad(
                lambda phi, drift=drift: _film_flux(drift * np.sin(phi), u),
                0,
                2 * np.pi,
                epsabs=1e-17,
            )[0]
            caps = _film_flux(settling, u) + _film_flux(-settling, u)
            expected.append(side / (np.pi * chamber_radius) + caps / height)
    assert_allclose(actual, expected, rtol=5e-13, atol=0)
    neutral = model.loss_coefficient_for_particles(
        *args, _TEMPERATURE, _PRESSURE
    )
    assert_allclose(actual[0], neutral[0], rtol=1e-14)
    model.field_axis = "x"
    model.wall_electric_field = -field
    reverse = model.compute_coefficient_from_arrays(
        *args, charges, _TEMPERATURE, _PRESSURE
    )
    np.testing.assert_array_equal(actual, reverse)


def test_curved_film_grazing_arc_and_projected_area_limits():
    """Check grazing incidence and the projected-area limit."""
    from particula.dynamics.properties.wall_loss_coefficient import (
        _curved_film_speed,
    )

    x = np.array([1e-9, 1.0, 19.99, 20.01, 1e3, 1e12])
    u = np.ones_like(x)
    for cylinder in (True, False):
        limit = np.pi / 2 if cylinder else 1.0

        def average(value, cylinder=cylinder, limit=limit):
            def flux(t):
                local = value * (np.sin(t) if cylinder else t)
                return local / np.tanh(local) if local else 1.0

            # Split the interval near zero for the narrow grazing region.
            split = min(50 / value, limit)
            return (
                quad(
                    flux, 0, limit, points=[split], epsrel=1e-13, epsabs=1e-13
                )[0]
                / limit
            )

        actual = _curved_film_speed(u, 2 * x, cylinder=cylinder)
        assert_allclose(actual, [average(value) for value in x], rtol=5e-13)
        assert_allclose(
            actual[-1], x[-1] * (2 / np.pi if cylinder else 0.5), rtol=2e-15
        )
