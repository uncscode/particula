"""Analytic wind, sounding and dry-air budgets for small KiD fixtures."""

import numpy as np
import pytest
import warp as wp
from particula.coupling.grid import FlowGrid
from particula.coupling.kid import KidFlow
from particula.flow.kinematic import _kid_warp
from particula.flow.kinematic.kid import (
    HawaiianCumulus,
    KidField,
    KidStratocumulus,
)
from particula.flow.kinematic.kid_profile import KidProfile
from particula.flow.kinematic.kid_squall import KidSquallLine
from particula.gpu.tests.cuda_availability import cuda_available

# Allow float64 cancellation in the affine and trigonometric references.
ROUNDOFF = 2e-14


@pytest.fixture
def profile(monkeypatch):
    """Manufacture nonuniform full levels with different thermodynamic slopes."""
    data = np.array(
        [
            [0, 300, 100000, 0.012, 1.25],
            [100, 290, 99000, 0.008, 1.125],
            [300, 250, 95000, 0.004, 0.625],
        ]
    )
    sounding = KidProfile("cumulus")
    data.setflags(write=False)
    monkeypatch.setitem(sounding.__dict__, "table", data)
    return sounding


def test_profile_samples_thermodynamics_between_levels_and_into_ghost_layer(
    profile,
):
    """Interpolate K, Pa and kg/kg independently, including the upper edge."""
    np.testing.assert_allclose(
        profile.sample([50, 200, 350]),
        [[295, 270, 240], [99500, 97000, 94000], [0.010, 0.006, 0.003]],
        rtol=ROUNDOFF,
        atol=0,
    )


def test_profile_density_gradient_uses_each_local_layer_thickness(profile):
    """Piecewise density gradients in kg/m⁴ use 100 m and 200 m layers."""
    np.testing.assert_array_equal(
        profile.density_gradient([50, 150, 350]),
        [-0.00125, -0.0025, -0.0025],
    )


def test_profile_column_mass_integrates_partial_and_extrapolated_layers(
    profile,
):
    """Area under consecutive density segments gives layer mass in kg/m²."""
    # For 50–200 m, the two trapezoids are 57.8125 and 100 kg/m².
    # For 100–350 m, the end densities are 1.125 and 0.5 kg/m³.
    np.testing.assert_array_equal(
        profile.column_mass([50, 100], [200, 350]), [157.8125, 203.125]
    )


def test_kid_velocity_converts_both_oriented_mass_fluxes_to_wind(
    profile, monkeypatch
):
    """A manufactured ψ = 0.001 xz has east and up fluxes of opposite sign."""

    class BilinearField(KidField):
        """A constant mixed partial gives an exactly divergence-free mass flux."""

        depth = 300.0
        duration = 1.0

        def section(self, x, z, time):
            return 0.001 * x * z, 0.001 * z, 0.001 * x

    field = BilinearField()
    monkeypatch.setitem(field.__dict__, "profile", profile)
    # Divide both flux components by the reference densities at 50 and 200 m.
    np.testing.assert_allclose(
        field.velocity([[2, 1, 50], [4, 3, 200]], time=0.0),
        [[-0.002 / 1.1875, 0, 0.05 / 1.1875], [-0.004 / 0.875, 0, 0.2 / 0.875]],
        rtol=ROUNDOFF,
        atol=0,
    )


def test_hawaiian_control_midpoint_blends_both_source_clock_values():
    """At 950 s the forcing interpolates the 900 and 1000 s source controls."""
    peak, shear = HawaiianCumulus().controls(950)
    cos_thirty = np.sqrt(3) / 2
    np.testing.assert_allclose(
        [peak, shear],
        [1 + 1.75 * (1 - cos_thirty), 900 + 300 * cos_thirty],
        rtol=ROUNDOFF,
        atol=0,
    )


def test_hawaiian_upper_branch_has_analytic_horizontal_and_vertical_derivatives():
    """At 2.2 km the upper branch is descending in streamfunction with height."""
    # At 4950 m, x phase is π/4. At 2200 m, upper z phase is 3π/4.
    # Initial shear is zero, and the source peak mass flux is one.
    psi, dx, dz = HawaiianCumulus().section(
        np.array([4950.0]), np.array([2200.0]), 0.0
    )
    np.testing.assert_allclose(
        [psi[0], dx[0], dz[0]],
        [900 / np.pi, 0.5, -0.45],
        rtol=ROUNDOFF,
        atol=0,
    )


def test_stratocumulus_impermeable_floor_and_lid_have_opposing_tangential_flux():
    """The streamfunction is constant along each lid while shear reverses."""
    field = KidStratocumulus(peak_speed=0.6)
    # At 900 s the reference mass-flux amplitude is half its final value.
    # The vertical to horizontal wavenumber ratio is 1/2.
    psi, dx, dz = field.section(np.array([0, 0]), np.array([0, 1500]), 900)
    np.testing.assert_array_equal(psi, [0, 0])
    np.testing.assert_array_equal(dx, [0, 0])
    np.testing.assert_allclose(dz, [-0.15, 0.15], rtol=ROUNDOFF, atol=0)


def test_squall_lower_stratiform_gradient_includes_staggered_density_slope():
    """Across the sheet midpoint, the horizontal wind sees the density slope."""
    field = KidSquallLine()
    # Both x points are beyond the convective core. Subtraction cancels its
    # contribution and the uniform background shear. At 2500 m, the lower
    # branch peaks, so only the staggered density gradient changes its term.
    _, _, dz = field.section(
        np.array([100000.0, 140000.0]), np.array([2500.0, 2500.0]), 0.0
    )
    # Native right-hand GATE segment following the 2750 m reference level.
    slope = (0.9024370388489871 - 0.9250716632899699) / 250
    delta_horizontal_primitive = 80000 * np.sqrt(2) / np.pi
    assert dz[1] - dz[0] == pytest.approx(
        -1.3 * slope * delta_horizontal_primitive, rel=ROUNDOFF, abs=0
    )


@pytest.fixture(params=["warp:cpu", "cuda:0"], name="device")
def kid_device(request):
    """Run the direct wind kernels on Warp CPU and optional native CUDA."""
    if request.param == "cuda:0" and not cuda_available(wp):
        pytest.skip("native CUDA unavailable")
    return request.param


def _density_table(heights, densities):
    table = np.tile([0.0, 290.0, 90000.0, 0.005, 1.0], (len(heights), 1))
    table[:, 0] = heights
    table[:, 4] = densities
    return table


def test_warp_cumulus_at_center_includes_shear_and_sublevel_density(device):
    """At the core center, x momentum comes solely from the imposed shear."""
    table = _density_table([0, 1700, 3400], [1.25, 1, 0.75])
    velocity = _kid_warp.sample(
        _kid_warp.cumulus,
        table,
        np.array([[4500.0, 0, 850.0]]),
        device,
        (2.0, 810.0),
    )
    # At 850 m the vertical sine is √2/2 and the mean density is 1.125 kg/m³.
    np.testing.assert_allclose(
        velocity,
        [[810 * 850 / (2700**2 * 1.125), 0, np.sqrt(2) / 1.125]],
        rtol=ROUNDOFF,
        atol=0,
    )


def test_warp_stratocumulus_wind_uses_reference_wavenumber_ratio(device):
    """Periodic repeats and the reference layer aspect ratio give both winds."""
    table = _density_table([0, 750, 1500], [1.375, 1, 0.625])
    velocity = _kid_warp.sample(
        _kid_warp.stratocumulus,
        table,
        np.array([[0.0, 0, 500.0], [1875.0, 0, 750.0]]),
        device,
        (0.8,),
    )
    # At x=0, z=500 m the wavenumber ratio and vertical cosine are both 1/2.
    # At x=1875 m, the periodic image is the 375 m vertical-wind maximum.
    np.testing.assert_allclose(
        velocity,
        [[0.2 / 1.125, 0, 0], [0, 0, 0.8]],
        rtol=ROUNDOFF,
        atol=2e-16,
    )


def test_kid_interval_uses_horizontal_area_for_each_cells_dry_carrier(
    monkeypatch,
):
    """Unequal layer masses repeat across columns and scale with slice width."""
    field = KidStratocumulus()
    profile = KidProfile("stratocumulus")
    monkeypatch.setitem(
        profile.__dict__, "table", _density_table([0, 1500], [2.0, 0.5])
    )
    monkeypatch.setitem(field.__dict__, "profile", profile)
    grid = FlowGrid(
        (2, 1, 2),
        ((0, 1500), (0, 4), (0, 1500)),
        ("periodic", "periodic", "closed", "closed", "closed", "closed"),
    )

    initial = KidFlow(field).interval(grid, 0, 1)
    # Each layer is 750 m thick with mean densities 1.625 and 0.875 kg/m³.
    # The area of each column is 750 m × 4 m.
    np.testing.assert_array_equal(
        initial.dry_air_mass, [3656250, 1968750, 3656250, 1968750]
    )
