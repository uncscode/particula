"""Analytical checks for the native isothermal condensation device kernels."""

import numpy as np
import pytest
import warp as wp

from particula.execution import _condensation_device_control as controller
from particula.execution import _condensation_ode_kernels as coordinates
from particula.execution._adaptive_condensation_physics import material_rates
from particula.gpu.tests.cuda_availability import cuda_available
from particula.util.constants import GAS_CONSTANT

# A few float64 rounding units for scaled state and analytic stage arithmetic.
ROUNDOFF = 2e-15


@pytest.fixture(params=["cpu", "cuda:0"], name="device")
def condensation_device(request):
    """Run kernel algebra on Warp CPU and optional native CUDA."""
    if request.param == "cuda:0" and not cuda_available(wp):
        pytest.skip("native CUDA unavailable")
    return request.param


def _float_arrays(device, *values):
    return [
        wp.array(value, dtype=wp.float64, device=device) for value in values
    ]


def test_material_rates_use_phase_surface_tension_and_mapped_gas(device):
    """Continuum diffusion changes sign about the curved equilibrium."""
    # Material 2 contributes volume and moles but belongs to another phase.
    particle_mass = [2e-18, 6e-18, 4e-18]
    radius = (3 * 8e-21 / (4 * np.pi)) ** (1 / 3)
    temperature = 300.0
    molar_mass = 0.04
    diffusivity = 2e-5
    saturation_pressure = 0.05
    # The ideal mole fraction is 5/14. Surface mole weights 1:2 give 0.05 N/m.
    kelvin = np.exp(
        2 * 0.05 * molar_mass / (1100 * GAS_CONSTANT * temperature * radius)
    )
    equilibrium = (
        (5 / 14)
        * saturation_pressure
        * kelvin
        * molar_mass
        / (GAS_CONSTANT * temperature)
    )

    masses, counts, density, gas, vapor = _float_arrays(
        device,
        [[particle_mass], [particle_mass]],
        [[3.0], [7.0]],
        [1000.0, 1500.0, 2000.0],
        [[7e-8, 0.9 * equilibrium], [8e-8, 1.1 * equilibrium]],
        [[1.0, saturation_pressure], [1.0, saturation_pressure]],
    )
    molar, tension, surface_density, surface_reference = _float_arrays(
        device,
        [0.018, molar_mass],
        [0.03, 0.06, 0.20],
        [1100.0, 1500.0, 2000.0],
        [0.04, 0.06, 0.10],
    )
    references, unused, accommodation, diffusion, path, temperatures = (
        _float_arrays(
            device,
            [0.04, 0.12, 0.10],
            [0.0],
            [1.0, 1.0],
            [1e-5, diffusivity],
            [0.0, 0.0],  # Zero Knudsen number gives unit transition correction.
            [temperature, temperature],
        )
    )
    phases = wp.array([0, 0, 1], dtype=wp.int32, device=device)
    forward = wp.array([1, -1, -1], dtype=wp.int32, device=device)
    rates = wp.empty((2, 1, 3), dtype=wp.float64, device=device)

    wp.launch(
        material_rates,
        (2, 1, 3),
        [
            masses,
            counts,
            density,
            gas,
            vapor,
            molar,
            tension,
            surface_density,
            surface_reference,
            phases,
            references,
            density,
            unused,
            unused,
            0,
            -1,
            accommodation,
            diffusion,
            path,
            temperatures,
            forward,
            rates,
        ],
        device=device,
    )

    # 4πrD Δc in kg/s. Subtracting pressures only 10% apart amplifies roundoff.
    flux = 4 * np.pi * radius * diffusivity * equilibrium * 0.1
    actual = rates.numpy()
    np.testing.assert_allclose(
        actual[:, 0, 0], [-flux, flux], rtol=2e-13, atol=0
    )
    np.testing.assert_array_equal(actual[:, :, 1:], np.zeros((2, 1, 2)))


def test_unpack_preserves_unchanged_physical_lanes_bit_for_bit(device):
    """Unchanged scaled values keep their original kg or kg/m³ anchor."""
    scale = np.array([1, 2, 4, 8]) * 1e-15
    scale = np.concatenate((scale, np.array([1, 2, 4, 8, 16, 32]) * 1e-8))
    state = [1, 0.5, 1, 0.25, 0.5, 0.25, 0.125, 0.5, 0.25, 0.125]
    initial_scaled = [1, 0.75, 0.875, 0.5, 0.875, 0.375, 0.25, 0.75, 0.5, 0.125]
    initial = initial_scaled * scale
    anchors = [0, 9]
    initial[anchors] = np.nextafter(initial[anchors], np.inf)
    trial, scales, initial_state, initial_inventory = _float_arrays(
        device, state, scale, initial_scaled, initial
    )
    masses = wp.empty((2, 1, 2), dtype=wp.float64, device=device)
    gas = wp.empty((2, 3), dtype=wp.float64, device=device)
    invalid = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        coordinates.unpack,
        len(state),
        [trial, scales, initial_state, initial_inventory, masses, gas, invalid],
        device=device,
    )

    result = np.concatenate((masses.numpy().ravel(), gas.numpy().ravel()))
    np.testing.assert_array_equal(result[anchors], initial[anchors])
    np.testing.assert_array_equal(result[1:4], [1e-15, 4e-15, 2e-15])
    np.testing.assert_array_equal(result[4:9], [5e-9] * 3 + [4e-8] * 2)
    assert invalid.numpy()[0] == 0


@pytest.mark.parametrize(
    ("resolved", "active_mass", "invalid_flag"),
    [
        pytest.param(0, 4e-15, 0, id="empty-bin-keeps-defining-mass"),
        pytest.param(1, 4e-15, 1, id="resolved-free-slot-must-be-empty"),
        pytest.param(0, 0.0, 1, id="active-particle-cannot-evaporate-entirely"),
    ],
)
def test_slot_domain_distinguishes_empty_bins_and_free_slots(
    device, resolved, active_mass, invalid_flag
):
    """An unpopulated bin retains size, and a free slot carries zero mass."""
    masses, counts = _float_arrays(
        device, [[[active_mass, 0.0], [0.0, 8e-15]]], [[3.0, 0.0]]
    )
    invalid = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        coordinates.check_slots,
        (1, 2),
        [masses, counts, invalid, resolved],
        device=device,
    )
    assert invalid.numpy()[0] == invalid_flag


@pytest.mark.parametrize(
    ("resolved", "gas_rates"),
    [(0, [[-2, 0, -18], [-22, 0, 7]]), (1, [[-4, 0, -36], [-11, 0, 3.5]])],
    ids=["density-bins", "represented-counts"],
)
def test_pack_rate_conserves_each_mapped_species_in_each_box(
    device, resolved, gas_rates
):
    """Gas kg/m³/s balances signed single-particle kg/s using local density."""
    particle_rates = np.array([[[2, -1], [5, 3]], [[1, 4], [-2, 2]]]) * 1e-18
    scales = [1e-15] * 8 + [2e-9, 1e-9, 8e-9] * 2
    rates, population, volume, scale = _float_arrays(
        device, particle_rates, [[4, 2], [3, 5]], [0.5, 2.0], scales
    )
    inverse_map = wp.array([1, -1, 0], dtype=wp.int32, device=device)
    derivative = wp.empty(len(scales), dtype=wp.float64, device=device)
    invalid = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        coordinates.pack_rate,
        len(scales),
        [
            rates,
            population,
            volume,
            inverse_map,
            scale,
            derivative,
            invalid,
            resolved,
        ],
        device=device,
    )

    physical = derivative.numpy() * scales
    np.testing.assert_allclose(
        physical[:8], particle_rates.ravel(), rtol=ROUNDOFF, atol=0
    )
    np.testing.assert_allclose(
        physical[8:].reshape((2, 3)),
        np.array(gas_rates) * 1e-18,
        rtol=ROUNDOFF,
        atol=0,
    )
    assert invalid.numpy()[0] == 0


@pytest.mark.parametrize(
    ("second", "third", "fourth", "step", "expected"),
    [
        pytest.param(
            [0, 0, 0],
            [0, 0, 0],
            [8, 24, 4],
            0.5,
            1.0,
            id="worst-shrinking-lane",
        ),
        pytest.param(
            [0.25] * 3, [0.375] * 3, [0.5] * 3, 0.25, 0.0, id="linear-transfer"
        ),
    ],
)
def test_error_norm_uses_both_endpoint_magnitudes_and_worst_lane(
    device, second, third, fourth, step, expected
):
    """Normalize the largest defect and cancel the linear-rate stage errors."""
    old, candidate, middle, late, last, atol, rtol = _float_arrays(
        device,
        [0.25, 8, 0.5],
        [4, 1, 8],
        second,
        third,
        fourth,
        [0.125, 0.5, 0.25],
        [0.125] * 3,
    )
    zero = wp.zeros(3, dtype=wp.float64, device=device)
    norm = wp.zeros(1, dtype=wp.float64, device=device)
    wp.launch(
        coordinates.error_norm,
        3,
        [old, candidate, zero, middle, late, last, atol, rtol, step, norm],
        device=device,
    )

    # Scaled defects are 0.8, 1 and 0.2 in the shrinking-lane case.
    # Both weights integrate 2t exactly in the linear-transfer case.
    assert norm.numpy()[0] == pytest.approx(expected, rel=0, abs=ROUNDOFF)


@pytest.mark.parametrize(("bound", "step"), [(12.03125, 0.03125), (14.0, 0.25)])
def test_begin_trial_honors_bound_and_maximum_step(device, bound, step):
    """Clip the forecast step at the observation time or the 1/4 s cap."""
    control, norm = _float_arrays(
        device, [0, 12, 0.5, bound, 0.0625, 0.25, 0.5], [3.0]
    )
    invalid = wp.array([1], dtype=wp.int32, device=device)
    accepted = wp.array([1], dtype=wp.int32, device=device)
    wp.launch(
        controller.begin_trial,
        1,
        [control, invalid, norm, accepted],
        device=device,
    )

    np.testing.assert_array_equal(control.numpy()[:3], [step, 12, 0.5])
    assert invalid.numpy()[0] == norm.numpy()[0] == accepted.numpy()[0] == 0


@pytest.mark.parametrize(
    ("error", "invalid_flag", "expected"),
    [
        pytest.param(0.125, 0, (1, 4.125, 0.225, [1, 0, 0, 0, 0]), id="accept"),
        pytest.param(27.0, 0, (0, 4.0, 0.0375, [0, 1, 0, 0, 1]), id="error"),
        pytest.param(
            1000.0, 0, (0, 4.0, 0.0125, [0, 1, 0, 0, 1]), id="step-shrink-limit"
        ),
        pytest.param(0.125, 1, (0, 4.0, 0.0625, [0, 1, 1, 0, 1]), id="domain"),
    ],
)
def test_decide_uses_cubic_defect_scaling_and_keeps_rejected_time(
    device, error, invalid_flag, expected
):
    """A cubic local defect gives 0.9 × error^(-1/3) times the last step."""
    control, norm = _float_arrays(
        device, [0.125, 4.0, 0.5, 4.125, 0.03125, 1.0, 0.0], [error]
    )
    invalid = wp.array([invalid_flag], dtype=wp.int32, device=device)
    accepted = wp.zeros(1, dtype=wp.int32, device=device)
    condition = wp.zeros(1, dtype=wp.int32, device=device)
    counters = wp.zeros(5, dtype=wp.int32, device=device)
    wp.launch(
        controller.decide,
        1,
        [control, norm, invalid, accepted, condition, counters, 4],
        device=device,
    )

    admitted, time, next_step, counts = expected
    assert accepted.numpy()[0] == admitted
    assert condition.numpy()[0] == 1 - admitted
    assert control.numpy()[1] == time
    assert control.numpy()[2] == pytest.approx(next_step, rel=ROUNDOFF, abs=0)
    np.testing.assert_array_equal(counters.numpy(), counts)


def test_import_physical_uses_total_slot_mass_and_local_gas_scale(device):
    """Scaling a split boundary preserves every particle and gas coordinate."""
    masses = [[[1e-15, 3e-15], [0, 0]], [[2e-15, 6e-15], [4e-15, 0]]]
    gas = [[0, 4e-10], [2e-12, 0]]
    physical_atol = np.array([2e-27] * 8 + [4e-16] * 4)
    device_masses, device_gas, tolerances = _float_arrays(
        device, masses, gas, physical_atol
    )
    state, scale, initial, inventory, atol = [
        wp.empty(12, dtype=wp.float64, device=device) for _ in range(5)
    ]
    wp.launch(
        controller.import_physical,
        12,
        [
            device_masses,
            device_gas,
            tolerances,
            state,
            scale,
            initial,
            inventory,
            atol,
        ],
        device=device,
    )

    expected_scale = [
        4e-15,
        4e-15,
        1e-30,
        1e-30,
        8e-15,
        8e-15,
        4e-15,
        4e-15,
        1e-12,
        4e-10,
        2e-12,
        1e-12,
    ]
    np.testing.assert_allclose(
        scale.numpy(), expected_scale, rtol=ROUNDOFF, atol=0
    )
    np.testing.assert_allclose(
        state.numpy(),
        [0.25, 0.75, 0, 0, 0.25, 0.75, 1, 0, 0, 1, 1, 0],
        rtol=ROUNDOFF,
        atol=0,
    )
    np.testing.assert_allclose(
        atol.numpy(), physical_atol / expected_scale, rtol=ROUNDOFF, atol=0
    )
    np.testing.assert_array_equal(initial.numpy(), state.numpy())
    np.testing.assert_array_equal(
        inventory.numpy(), np.concatenate((np.ravel(masses), np.ravel(gas)))
    )


def test_rk_stage_integrates_linear_transfer_over_the_clipped_step(device):
    """The third-order update integrates transfer 2t in a box of volume 1/2."""
    # Manufactured scaled coordinates share one mass unit and its per-m³ unit.
    state, first, second, third, control = _float_arrays(
        device,
        [0.25, 1.5],
        [0, 0],
        [0.25, -0.5],
        [0.375, -0.75],
        [0.25, 0, 0.75, 0.25, 0.0625, 1, 0],
    )
    result = wp.empty(2, dtype=wp.float64, device=device)
    wp.launch(
        controller.rk_stage,
        2,
        [state, first, second, third, control, 2 / 9, 1 / 3, 4 / 9, result],
        device=device,
    )

    np.testing.assert_allclose(
        result.numpy(), [0.3125, 1.375], rtol=ROUNDOFF, atol=0
    )
    np.testing.assert_array_equal(state.numpy(), [0.25, 1.5])


def test_rk_error_matches_embedded_quadrature_of_cubic_inventory(device):
    """The 3(2) pair differs by 1/64 for y'=3t² over a 1/2 s trial."""
    # y(0)=0, y(1/2)=1/8. Embedded second-order quadrature yields 9/64.
    old, candidate, first, second, third, fourth, atol, rtol, control = (
        _float_arrays(
            device,
            [0],
            [0.125],
            [0],
            [0.1875],
            [0.421875],
            [0.75],
            [0.03125],
            [0],
            [0.5, 0, 1, 0.5, 0.03125, 1, 0],
        )
    )
    norm = wp.zeros(1, dtype=wp.float64, device=device)
    wp.launch(
        controller.rk_error,
        1,
        [
            old,
            candidate,
            first,
            second,
            third,
            fourth,
            atol,
            rtol,
            control,
            norm,
        ],
        device=device,
    )

    assert norm.numpy()[0] == pytest.approx(0.5, rel=ROUNDOFF, abs=0)


def test_ros_rhs_combines_signed_prior_increments_per_second(device):
    """The autonomous ROS-3 third stage includes both earlier increments."""
    rate, first, second, control = _float_arrays(
        device,
        [10.0, 4.0],
        [0.25, 0.125],
        [-0.125, 0.25],
        [0.5, 0, 1, 0.5, 0.0625, 1, 0],
    )
    result = wp.empty(2, dtype=wp.float64, device=device)
    wp.launch(
        controller.ros_rhs,
        2,
        [rate, first, second, control, 3, result],
        device=device,
    )

    # KPP ROS-3 tableau with signed c_{3,1} and c_{3,2} divided by h.
    c31 = 4.07599564525377
    c32 = 9.20767942983308
    np.testing.assert_allclose(
        result.numpy(),
        [10 + c31 / 2 - c32 / 4, 4 + c31 / 4 + c32 / 2],
        rtol=ROUNDOFF,
        atol=0,
    )
