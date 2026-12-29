"""Test the sedimentation kernel functions."""

# pylint: disable=duplicate-code

from fractions import Fraction
from textwrap import dedent

import numpy as np
import pytest
from particula.dynamics.coagulation.sedimentation_kernel import (
    _drag_speeds,
    get_sedimentation_kernel_sp2016,
    get_sedimentation_kernel_sp2016_via_system_state,
)
from particula.util.constants import (
    GAS_CONSTANT,
    MOLECULAR_WEIGHT_AIR,
    REF_TEMPERATURE_STP,
    REF_VISCOSITY_AIR_STP,
    STANDARD_GRAVITY,
)
from scipy.optimize import brentq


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


def _sphere_speed(diameter, density, air, viscosity):
    """Solve submerged weight = drag at terminal Re between 0.2 and 1000."""
    weight = np.pi / 6 * diameter**3 * (density - air) * STANDARD_GRAVITY

    def balance(speed):
        reynolds = air * diameter * speed / viscosity
        # Join the Stokes and Schiller–Naumann endpoints on log-log axes.
        if reynolds < 1:
            factor = max(1.0, (5 * reynolds) ** (np.log(1.15) / np.log(5)))
        else:
            factor = 1 + 0.15 * reynolds**0.687
        return 3 * np.pi * viscosity * diameter * speed * factor - weight

    return brentq(balance, 0, 20)


def test_settling_choice_through_reynolds_one_and_millimetre_drops():
    """Compare swept volumes at 600 hPa across the continuous drag join."""
    diameter = np.array([90, 93, 94, 100, 1000]) * 1e-6
    radius = diameter / 2
    density = np.full_like(radius, 1000.0)
    air = 60000 / (287.057996 * 273.15)
    mu = REF_VISCOSITY_AIR_STP
    speed = np.array([_sphere_speed(d, 1000, air, mu) for d in diameter])
    reynolds = air * diameter * speed / mu
    assert 0.2 < reynolds[0] < reynolds[1] < 1 < reynolds[2]
    args = radius, density, 273.15, 60000.0, False
    drag = get_sedimentation_kernel_sp2016_via_system_state(
        *args, settling_model="drag"
    )
    expected = get_sedimentation_kernel_sp2016(radius, speed, False)
    # Two terminal speeds, each solved to 1e-6 m/s absolute tolerance.
    area = np.pi * (radius[:, None] + radius[None, :]) ** 2
    np.testing.assert_allclose(drag / area, expected / area, rtol=0, atol=2e-6)
    np.testing.assert_array_equal(drag, drag.T)
    np.testing.assert_array_equal(np.diag(drag), 0)
    default = get_sedimentation_kernel_sp2016_via_system_state(*args)
    explicit = get_sedimentation_kernel_sp2016_via_system_state(
        *args, settling_model="stokes"
    )
    np.testing.assert_array_equal(default, explicit)
    assert default[-2, -1] == pytest.approx(2.98772724e-5, rel=1e-8, abs=0)
    assert drag[-2, -1] == pytest.approx(4.14752647e-6, rel=1e-6, abs=0)


@pytest.mark.parametrize("pressure", [60000.0, 101325.0])
def test_small_spheres_retain_slip_and_include_buoyancy_only_with_drag(
    pressure,
):
    """Resolve small pressure and material effects in the Stokes regime."""
    radius = np.array([0.2, 1.0, 1.0]) * 1e-6
    density = np.array([1000.0, 1000.0, 1250.0])
    mu = REF_VISCOSITY_AIR_STP
    thermal = GAS_CONSTANT * 273.15 / MOLECULAR_WEIGHT_AIR
    path = mu / pressure * np.sqrt(np.pi * thermal / 2)
    slip = 1 + path / radius * (1.257 + 0.4 * np.exp(-1.1 * radius / path))
    for model, air in (("stokes", 0.0), ("drag", pressure / thermal)):
        speed = (
            2 * radius**2 * (density - air) * STANDARD_GRAVITY * slip / (9 * mu)
        )
        expected = get_sedimentation_kernel_sp2016(radius, speed, False)
        actual = get_sedimentation_kernel_sp2016_via_system_state(
            radius, density, 273.15, pressure, False, settling_model=model
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)


def test_drag_singleton_and_invalid_inputs():
    """Keep one-lane shape and reject unsupported physics explicitly."""
    radius = np.array([50e-6])
    args = radius, np.array([1000.0]), 273.15, 60000.0
    kernel = get_sedimentation_kernel_sp2016_via_system_state
    np.testing.assert_array_equal(
        kernel(*args, False, settling_model="drag"), [[0]]
    )
    with pytest.raises(NotImplementedError, match="efficiency"):
        kernel(*args, settling_model="drag")
    with pytest.raises(ValueError, match="denser"):
        kernel(
            radius,
            np.array([0.7]),
            273.15,
            60000.0,
            False,
            settling_model="drag",
        )
    for invalid in ("automatic", None, np.array(["stokes"])):
        with pytest.raises(ValueError, match="settling_model"):
            kernel(*args, False, settling_model=invalid)


def test_drag_kernel_across_existing_slip_cutoff():
    """Characterize the slip switch separately from the continuous Re=1 join."""
    diameter = np.array([41.26325, 41.26328]) * 1e-6
    radius = diameter / 2
    mu = REF_VISCOSITY_AIR_STP
    thermal = GAS_CONSTANT * 273.15 / MOLECULAR_WEIGHT_AIR
    air = 60000 / thermal
    path = mu / 60000 * np.sqrt(np.pi * thermal / 2)
    slip = 1 + path / radius * (1.257 + 0.4 * np.exp(-1.1 * radius / path))
    no_slip = diameter**2 * (1000 - air) * STANDARD_GRAVITY / (18 * mu)
    reynolds = air * diameter * no_slip * slip / mu
    assert reynolds[0] < 0.1 < reynolds[1]
    # Only the smaller sphere retains slip. The larger one falls slower.
    difference = no_slip[0] * slip[0] - no_slip[1]
    assert difference > 3e-4
    speeds = _drag_speeds(radius, 1000.0, 273.15, 60000.0)
    assert speeds[0] - speeds[1] == pytest.approx(difference, abs=1e-6)
    kernel = get_sedimentation_kernel_sp2016_via_system_state(
        radius,
        1000.0,
        273.15,
        60000.0,
        False,
        settling_model="drag",
    )
    assert kernel[0, 1] / (np.pi * radius.sum() ** 2) == pytest.approx(
        difference, abs=1e-6
    )


def test_drag_vector_shape_and_domain():
    """Avoid implicit outer products and division by zero before slip."""
    kernel = get_sedimentation_kernel_sp2016_via_system_state
    args = 273.15, 60000.0, False
    radius = np.array([1e-6, 2e-6])
    density = np.full(2, 1000.0)
    with pytest.raises(TypeError, match="particle_radius"):
        kernel(radius.tolist(), density, *args, settling_model="drag")
    with pytest.raises(TypeError, match="particle_density"):
        kernel(radius, density.tolist(), *args, settling_model="drag")
    with pytest.raises(ValueError, match="positive particle radii"):
        kernel(radius * 0, density, *args, settling_model="drag")
    with pytest.raises(ValueError, match="matching"):
        kernel(radius, density[:, None], *args, settling_model="drag")
    with pytest.raises(ValueError, match="scalar"):
        kernel(
            radius,
            density,
            np.array([273.15]),
            60000,
            False,
            settling_model="drag",
        )


@pytest.mark.parametrize("model", ["stokes", "drag"])
def test_empty_sedimentation_efficiency_request(model):
    """Empty vectors preserve shape and the documented efficiency error."""
    kernel = get_sedimentation_kernel_sp2016_via_system_state
    args = np.empty(0), np.empty(0), 273.15, 60000.0
    assert kernel(*args, False, settling_model=model).shape == (0, 0)
    with pytest.raises(NotImplementedError, match="efficiency"):
        kernel(*args, settling_model=model)


@pytest.mark.parametrize(
    "density", [np.nan, np.inf, np.array([np.nan]), np.array([1000 + 1j])]
)
@pytest.mark.parametrize("size", [0, 2])
def test_drag_rejects_invalid_common_density_before_empty_return(density, size):
    """A common material density must be real and finite for any grid."""
    with pytest.raises(ValueError, match="finite real particle_density"):
        get_sedimentation_kernel_sp2016_via_system_state(
            np.full(size, 1e-6),
            density,
            273.15,
            60000.0,
            False,
            settling_model="drag",
        )


@pytest.mark.parametrize("factor", [0, 0.5, 1.0, 1.01, 1.04])
def test_prescribed_efficiency_scales_fixed_speed_kernel(factor):
    """Scalar and pair function scale the entire geometric matrix."""
    radius = np.array([3e-6, 1e-6, 3e-6])
    velocity = np.array([0.02, 0.0, 0.01])
    geometric = get_sedimentation_kernel_sp2016(radius, velocity, False)
    assert geometric[0, 2] > 0
    for efficiency in (factor, lambda small, large: factor):
        actual = get_sedimentation_kernel_sp2016(
            radius, velocity, collision_efficiency=efficiency
        )
        np.testing.assert_array_equal(actual, factor * geometric)


def test_pair_efficiency_uses_ordered_radii_and_permuted_speeds():
    """Size-dependent factors use metres and commute with reordering."""
    radius = np.array([4e-6, 1e-6, 2e-6])
    velocity = np.array([0.03, 0.01, 0.0])
    geometric = get_sedimentation_kernel_sp2016(radius, velocity, False)
    factors = np.array([[1, 0.25, 0.5], [0.25, 1, 0.5], [0.5, 0.5, 1]])

    def ratio(small, large):
        assert 1e-6 <= small <= large <= 4e-6
        return small / large

    for order in ([0, 1, 2], [2, 0, 1]):
        actual = get_sedimentation_kernel_sp2016(
            radius[order], velocity[order], True, collision_efficiency=ratio
        )
        np.testing.assert_array_equal(actual, actual.T)
        np.testing.assert_array_equal(
            actual, (factors * geometric)[np.ix_(order, order)]
        )


@pytest.mark.parametrize(
    "invalid",
    [
        -0.01,
        Fraction(-1, 10**400),
        10**500,
        np.inf,
        np.nan,
        True,
        1j,
        "0.5",
        np.array([0.5]),
    ],
)
def test_invalid_efficiency_or_pair_result(invalid):
    """Reject invalid factors even if the geometric rate vanishes."""
    values = np.ones(2)
    for efficiency in (invalid, lambda a, b: invalid):
        with pytest.raises(ValueError, match="collision_efficiency"):
            get_sedimentation_kernel_sp2016(
                values, values, collision_efficiency=efficiency
            )


@pytest.mark.parametrize("model", ["stokes", "drag"])
def test_efficiency_controls_on_empty_system(model):
    """An empty population still validates the choice without calling a fit."""
    kernel = get_sedimentation_kernel_sp2016_via_system_state
    args = (np.empty(0), 1000.0, 298.15, 101325)
    with pytest.raises(ValueError, match="calculate_collision_efficiency"):
        kernel(*args, False, settling_model=model, collision_efficiency=1.0)
    with pytest.raises(ValueError, match="collision_efficiency"):
        kernel(*args, settling_model=model, collision_efficiency=-1)
    assert kernel(
        *args, settling_model=model, collision_efficiency=lambda a, b: 1 / 0
    ).shape == (0, 0)


@pytest.mark.parametrize(
    ("radius", "velocity"),
    [
        ([-1.0], [1.0]),
        ([np.nan], [1.0]),
        ([1.0], [np.inf]),
        ([1.0], [1j]),
        ([1.0, 2.0], [1.0]),
        ([[1.0]], [1.0]),
    ],
)
def test_efficiency_requires_valid_pair_vectors(radius, velocity):
    """Bad inputs must not broadcast or pass through a zero factor."""
    with pytest.raises(ValueError):
        get_sedimentation_kernel_sp2016(
            np.array(radius), np.array(velocity), collision_efficiency=0
        )


def test_masked_entries_cannot_become_geometric_pairs():
    """Masked payloads must never be passed to a user law or used as speeds."""
    radius = np.array([1e-6, 9e-6])
    speed = np.array([0.0, 0.1])
    for radii, speeds in (
        (np.ma.array(radius, mask=[False, True]), speed),
        (radius, np.ma.array([0.0, np.nan], mask=[False, True])),
    ):
        with pytest.raises(ValueError, match="unmasked"):
            get_sedimentation_kernel_sp2016(
                radii, speeds, collision_efficiency=0.5
            )


@pytest.mark.parametrize("model", ["stokes", "drag"])
@pytest.mark.parametrize(
    "density", [np.ma.array([1000.0, 2000.0], mask=[False, True]), 1000.0 + 10j]
)
def test_system_state_rejects_hidden_or_complex_density(model, density):
    """Never discard a mask or imaginary part when computing fall speeds."""
    with pytest.raises(ValueError, match="particle_density"):
        get_sedimentation_kernel_sp2016_via_system_state(
            np.array([1e-6, 9e-6]),
            density,
            298.15,
            101325.0,
            settling_model=model,
            collision_efficiency=0.5,
        )


@pytest.mark.parametrize("efficiency", [1e308, lambda small, large: 1e308])
def test_efficiency_cannot_overflow_the_kernel(efficiency):
    """A finite factor can still make the scaled rate unrepresentable."""
    with pytest.raises(ValueError, match="kernel must be finite"):
        get_sedimentation_kernel_sp2016(
            np.array([1.0, 2.0]),
            np.array([0.0, 1.0]),
            collision_efficiency=efficiency,
        )


def test_fixed_speed_efficiency_requires_a_boolean_choice():
    """Omission requests a model, while numeric flag values are ambiguous."""
    args = np.array([1e-6, 2e-6]), np.array([0.0, 0.01])
    with pytest.raises(NotImplementedError, match="collision efficiency"):
        get_sedimentation_kernel_sp2016(*args)
    for flag in (0, 1, None):
        with pytest.raises(ValueError, match="boolean"):
            get_sedimentation_kernel_sp2016(*args, flag)


@pytest.mark.parametrize("model", ["stokes", "drag"])
def test_pair_law_preserves_density_contrast(model):
    """Equal radii with distinct densities still admit a nonzero pair rate."""
    args = np.full(2, 9e-6), np.array([500.0, 1000.0]), 298.15, 101325
    kernel = get_sedimentation_kernel_sp2016_via_system_state
    geometric = kernel(*args, False, settling_model=model)
    assert geometric[0, 1] > 0
    reduced = kernel(
        *args,
        collision_efficiency=lambda small, large: 0.5,
        settling_model=model,
    )
    np.testing.assert_array_equal(reduced, geometric * 0.5)


def test_pair_vector_must_remain_finite_in_float64():
    """A wider finite input must not send infinity to a user function."""
    largest = np.finfo(np.longdouble).max
    if largest <= np.finfo(np.float64).max:
        pytest.skip("longdouble has no wider range than float64")
    with pytest.raises(ValueError, match="finite in float64"):
        get_sedimentation_kernel_sp2016(
            np.array([largest], dtype=np.longdouble),
            np.zeros(1),
            collision_efficiency=lambda small, large: pytest.fail("called"),
        )


def test_efficiency_validates_the_converted_factor():
    """A real scalar with a custom conversion cannot produce negative rates."""

    class NegativeConversion(float):
        def __float__(self):
            return -0.5

    for efficiency in (
        NegativeConversion(0.5),
        lambda a, b: NegativeConversion(0.5),
    ):
        with pytest.raises(ValueError, match="collision_efficiency"):
            get_sedimentation_kernel_sp2016(
                np.array([1e-6, 2e-6]),
                np.array([0.0, 1.0]),
                collision_efficiency=efficiency,
            )


def test_signaling_nan_rejected_before_float64_cast():
    """Invalid float32 values must fail without a conversion warning."""
    invalid = np.array([0, 0x7F800001], dtype=np.uint32).view(np.float32)
    valid = np.ones(2)
    for radius, speed in ((invalid, valid), (valid, invalid)):
        with pytest.raises(ValueError, match="finite"):
            get_sedimentation_kernel_sp2016(
                radius, speed, collision_efficiency=0.5
            )
