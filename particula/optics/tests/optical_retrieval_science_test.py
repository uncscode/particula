"""Analytical optical retrieval checks from particle size to detector response."""

import numpy as np
import pytest
import warp as wp
from particula.gpu.tests.cuda_availability import cuda_available
from particula.optics.gpu import retrieval as device_retrieval
from particula.optics.retrieval import (
    EffectiveIndexModel,
    MixingStateModel,
    OpticalGrid,
    OpticalObservations,
    _Residual,
    dry_volume_fractions,
)
from scipy.optimize import brentq

# A few float64 rounding units for conversions, reductions and complex mixing.
ROUNDOFF = 8e-15


def _polarizability(index):
    """Dimensionless Lorentz–Lorenz function of a complex refractive index."""
    return (index**2 - 1) / (index**2 + 2)


def test_integrated_diameter_bins_use_geometric_midpoints_without_rescaling():
    """Unequal mobility-diameter intervals retain their assigned m⁻³ counts."""
    counts = [[5e8, 2e9], [3e9, 8e7]]
    grid = OpticalGrid.from_diameter_bins(
        np.array([50, 200, 1800]) * 1e-9,
        counts,
        [450e-9, 700e-9],
        measure="bin_density",
    )

    np.testing.assert_allclose(
        grid.radius, [[50e-9, 300e-9]] * 2, rtol=ROUNDOFF, atol=0
    )
    np.testing.assert_array_equal(grid.number_density, counts)


def test_effective_population_removes_sizing_water_before_optical_growth():
    """Zero curvature gives a closed-form humidity correction and dry limit."""
    measured = np.array([50e-9, 125e-9])
    density = [2e8, 5e8]
    grid = OpticalGrid(measured, density, [550e-9, 550e-9])
    model = EffectiveIndexModel(
        grid,
        relative_humidity=[0.8, 0.0],
        sizing_relative_humidity=[0.5, 0.2],
        kappa=0.25,
        kelvin_length=0,
    )
    dry_index = 1.55 + 0.03j
    radius, index, counts = model._population(np.array([1.55, 0.03]))

    # Vwet/Vdry = 1 + κ RH/(1 − RH) at each of the two measurement RHs.
    measured_to_optical_volume = np.array([2 / 1.25, 1 / 1.0625])
    np.testing.assert_allclose(
        radius,
        np.cbrt(measured_to_optical_volume[:, None]) * measured,
        rtol=ROUNDOFF,
        atol=0,
    )
    # Water and dry material have equal volumes at 80% RH.
    dry_polar = _polarizability(dry_index)
    wet_polar = (dry_polar + _polarizability(1.333)) / 2
    np.testing.assert_allclose(
        _polarizability(index),
        [[wet_polar] * 2, [dry_polar] * 2],
        rtol=ROUNDOFF,
        atol=0,
    )
    np.testing.assert_array_equal(counts, [density, density])


def test_mixing_population_retains_each_dry_species_volume_by_bin():
    """Internal and external subpopulations retain each dry species inventory."""
    radius = np.array([[45, 75], [80, 90]]) * 1e-9
    count = np.array([[8, 12], [16, 24]]) * 1e8
    composition = np.array(
        [[[0.25, 0.75], [0.5, 0.5]], [[0.75, 0.25], [0.125, 0.875]]]
    )
    grid = OpticalGrid(radius, count, [450e-9, 650e-9])
    model = MixingStateModel(
        grid,
        volume_fractions=composition,
        species_index=[1.52, 1.78 + 0.02j],
        species_kappa=[0.35, 0.03],
        relative_humidity=0,
        dry_boundary=120e-9,
    )

    sizes, _, weights = model._population(np.array([0.25, 0.75]))
    volumes = 4 * np.pi / 3 * sizes.reshape((2, 2, 3)) ** 3
    weights = weights.reshape((2, 2, 3))
    np.testing.assert_array_equal(
        weights[..., 0], np.array([[2, 9], [12, 18]]) * 1e8
    )
    represented = weights * volumes
    per_species = represented[..., :1] * composition + represented[..., 1:]
    np.testing.assert_allclose(
        per_species,
        count[..., None]
        * (4 * np.pi / 3 * radius[..., None] ** 3)
        * composition,
        rtol=ROUNDOFF,
        atol=0,
    )


def test_dry_volume_fractions_use_material_density_for_each_species():
    """Different mass fractions can give equal material volumes in a sample."""
    fractions = dry_volume_fractions(
        np.array([[4, 6, 0], [1, 3, 8]]) * 1e-6, [1000, 3000, 4000]
    )
    np.testing.assert_allclose(
        fractions,
        [[2 / 3, 1 / 3, 0], [0.25, 0.25, 0.5]],
        rtol=ROUNDOFF,
        atol=0,
    )


def test_detector_projection_uses_selected_channels_and_group_weights():
    """A detector's exposure-weighted channels remain in inverse metres."""
    response = np.zeros((2, 3, 3))
    response[0, 0, 0], response[0, 2, 0] = 0.25, 0.75
    response[1, 1, 1], response[1, 0, 2] = 0.6, 0.4
    observation = OpticalObservations(response, [0, 0], standard_deviation=1e-5)
    # Every input group has extinction = scattering + absorption.
    coefficients = np.array([[5, 4, 1], [8, 2, 6], [7, 6, 1]]) * 1e-5
    np.testing.assert_allclose(
        observation.project(coefficients),
        np.array([6.5, 1.6]) * 1e-5,
        rtol=ROUNDOFF,
        atol=0,
    )


def test_whitening_retains_shared_channel_calibration_uncertainty():
    """A residual in m⁻¹ becomes dimensionless under correlated errors."""
    observation = OpticalObservations.channels(
        2,
        [(0, "extinction"), (1, "absorption")],
        [0, 0],
        covariance=np.array([[4, 2], [2, 10]]) * 1e-10,
    )
    # Lower factor in units of 1e-5 m⁻¹ is [[2, 0], [1, 3]].
    whitened = observation._whiten(np.array([4, 7]) * 1e-5)
    np.testing.assert_allclose(whitened, [2, 5 / 3], rtol=ROUNDOFF, atol=0)


def test_residual_calculation_projects_adjoint_then_normalizes_by_uncertainty():
    """A manufactured linear optical model has a closed-form fit Jacobian."""
    basis = (
        np.array([[[5, 5], [4, 2], [1, 3]], [[5, 8], [2, 7], [3, 1]]]) * 1e-5
    )

    class LinearOpticalModel:
        wavelength = np.array([450e-9, 650e-9])
        _device = object()

        def _eval(self, point, seeds):
            derivative = (
                None
                if seeds is None
                else seeds.reshape((-1, 6)) @ basis.reshape((6, 2))
            )
            return basis @ point, derivative

    response = np.zeros((2, 2, 3))
    response[0, :, 0] = [0.25, 0.75]
    response[1, 0, 1] = response[1, 1, 2] = 0.5
    observation = OpticalObservations(
        response,
        np.array([9, 4]) * 1e-5,
        standard_deviation=np.array([1, 2]) * 1e-5,
    )
    residual = _Residual(LinearOpticalModel(), observation, "autodiff")
    point = np.array([1, 0.5])

    np.testing.assert_allclose(
        residual.derivative(point),
        [[5, 7.25], [1.75, 0.75]],
        rtol=ROUNDOFF,
        atol=0,
    )
    np.testing.assert_allclose(
        residual.residual(point), [-0.375, 0.125], rtol=ROUNDOFF, atol=0
    )


@pytest.fixture(params=["cpu", "cuda:0"], name="device")
def retrieval_device(request):
    """Select Warp CPU with optional native CUDA."""
    if request.param == "cuda:0" and not cuda_available(wp):
        pytest.skip("native CUDA unavailable")
    return request.param


def _device_array(values, device, *, grad=False):
    return wp.array(values, dtype=wp.float64, device=device, requires_grad=grad)


def test_device_effective_population_hydrates_measured_growth_by_volume(device):
    """Measured diameter growth sets water volume and complex polarizability."""
    radius = np.array([[45, 125], [50, 80]]) * 1e-9
    growth = np.array([[1.0, 1.25], [1.5, 1.125]])
    dry = 1.62 + 0.04j
    water_polar = _polarizability(np.array([1.33, 1.31 + 0.001j]))
    device_water = wp.array(
        np.column_stack((water_polar.real, water_polar.imag)),
        dtype=wp.vec2d,
        device=device,
    )
    wet_radius = wp.empty(radius.shape, dtype=wp.float64, device=device)
    wet_index = wp.empty(radius.shape, dtype=wp.vec2d, device=device)
    unused = _device_array([0.0, 0.0], device)
    wp.launch(
        device_retrieval._effective_population,
        radius.shape,
        [
            _device_array([dry.real, dry.imag], device),
            _device_array(radius, device),
            unused,
            unused,
            unused,
            device_water,
            _device_array(growth**3 - 1, device),
            0.0,
            0,
            1,
            1,
            wet_radius,
            wet_index,
        ],
        device=device,
    )

    np.testing.assert_allclose(
        wet_radius.numpy(), radius * growth, rtol=ROUNDOFF, atol=0
    )
    index = wet_index.numpy()
    actual_polar = _polarizability(index[..., 0] + 1j * index[..., 1])
    dry_volume_fraction = growth**-3
    np.testing.assert_allclose(
        actual_polar,
        dry_volume_fraction * _polarizability(dry)
        + (1 - dry_volume_fraction) * water_polar[:, None],
        rtol=ROUNDOFF,
        atol=0,
    )


def test_device_partition_adjoint_preserves_number_and_resolves_band(device):
    """Number-only exposure has zero slope and optical slopes use local bands."""
    # Each triple gives the internal, species 0 and species 1 endpoints in m⁻³.
    counts = np.array([[8, 2, 6, 16, 12, 4], [12, 9, 3, 20, 5, 15]]) * 1e8
    band = wp.array([[0, 1], [1, 0]], dtype=wp.int32, device=device)
    fraction = _device_array([0.25, 0.75], device, grad=True)
    weight = wp.empty(
        counts.shape, dtype=wp.float64, device=device, requires_grad=True
    )

    with wp.Tape() as tape:
        wp.launch(
            device_retrieval._partition_weights,
            counts.shape,
            [fraction, band, _device_array(counts, device), 3, weight],
            device=device,
        )
    # Seeds are in m² per particle. The first group weights all counts equally.
    response = _device_array(
        np.array([[1, 1, 1, 1, 1, 1], [4, 1, 2, 2, 3, 1]]) * 1e-14, device
    )
    tape.backward(grads={weight: response})

    # Group 1 slopes are (20×2 − 5×3 − 15×1) and (12×4 − 9×1 − 3×2).
    np.testing.assert_allclose(
        fraction.grad.numpy(), [10e-6, 33e-6], rtol=ROUNDOFF, atol=0
    )
    np.testing.assert_array_equal(
        weight.numpy().reshape((2, 2, 3)).sum(axis=-1), counts[:, ::3]
    )


# A kernel-based cache name avoids pytest's padded conda import path.
@wp.kernel(module="unique")
def _evaluate_water(
    kappa: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    humidity: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    bend: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    water: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
):
    lane = wp.tid()
    water[lane] = device_retrieval._water_ratio(
        kappa[lane], humidity[lane], bend[lane]
    )


def test_device_water_ratio_satisfies_curved_subsaturated_equilibrium(device):
    """A known curved root, the planar limit, and dry air solve separately."""
    curved_water, humidity, curvature = 0.331, 0.75, 1.03125
    # Solve κ = w (exp(a/(1+w)^(1/3)) − RH) / RH for the manufactured root.
    kappas = [curved_water * (curvature - humidity) / humidity, 0.25, 0.25]
    bend = np.log(curvature) * 1.1
    water = wp.empty(3, dtype=wp.float64, device=device)
    wp.launch(
        _evaluate_water,
        3,
        [
            _device_array(kappas, device),
            _device_array([humidity, 0.5, 0], device),
            _device_array([bend, 0, bend], device),
            water,
        ],
        device=device,
    )

    np.testing.assert_allclose(
        water.numpy(), [curved_water, 0.25, 0], rtol=ROUNDOFF, atol=0
    )


def test_device_water_adjoint_matches_independent_subsaturated_root(device):
    """κ and RH increase growth while stronger curvature decreases it."""
    point = np.array([0.28, 0.73, 0.035])
    variables = [_device_array([value], device, grad=True) for value in point]
    water = wp.empty(1, dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_evaluate_water, 1, [*variables, water], device=device)
    tape.backward(grads={water: _device_array([1], device)})

    def solve(kappa, humidity, bend):
        def residual(ratio):
            wet_dry_radius = np.cbrt(1 + ratio)
            return (
                ratio * (np.exp(bend / wet_dry_radius) - humidity)
                - kappa * humidity
            )

        return brentq(residual, 0, 2, xtol=1e-15)

    perturbations = np.eye(3) * 1e-5
    expected = [
        (solve(*(point + step)) - solve(*(point - step))) / (2e-5)
        for step in perturbations
    ]
    # Allow central-difference truncation and root roundoff divided by the step.
    np.testing.assert_allclose(
        [value.grad.numpy()[0] for value in variables],
        expected,
        rtol=2e-8,
        atol=0,
    )
