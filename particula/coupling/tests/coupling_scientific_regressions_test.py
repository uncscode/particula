"""Independent geometry, transport, and particle-mass checks for coupling."""

from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from particula.coupling.flows import (
    DirectionalMixing,
    DuneFlowStrategy,
    StabilityMixing,
    UniformFlow,
)
from particula.coupling.grid import FlowGrid
from particula.coupling.kinematic import streamfunction_transfers
from particula.coupling.prescribed import DuneFlow
from particula.coupling.surface_emission import DustClass
from particula.flow.sounding import Sounding


def test_grid_world_preserves_the_height_datum_and_fixed_lid():
    """A flat grid uses absolute heights and a terrain grid pins both ends."""
    flat = FlowGrid((1, 1, 2), ((0, 4), (0, 3), (500, 540)))
    points = [[1, 2, 500], [1, 2, 530], [3, 2, 540]]
    assert_array_equal(flat.world(points), points)

    terrain = FlowGrid((2, 1, 2), ((0, 4), (0, 3), (0, 20)), bed=(0, 8, 4))
    # The two sampled bed elevations are 4 and 6 m, under a fixed 20 m lid.
    ref = [[1, 1, 0], [1, 2, 10], [3, 1, 5], [3, 2, 20]]
    assert_array_equal(
        terrain.world(ref), [[1, 1, 4], [1, 2, 12], [3, 1, 9.5], [3, 2, 20]]
    )


def test_terrain_grid_faces_form_a_closed_oriented_surface():
    """A sloped layer's vector areas balance on a closed finite volume."""
    grid = FlowGrid((2, 1, 2), ((0, 4), (0, 3), (0, 20)), bed=(0, 8, 4))
    areas = np.stack([grid.face_geometry(side)[1][0] for side in range(6)])
    # First cell's base rises 8 m over 2 m eastward, and its top rises 4 m.
    # Cross each slope edge with the 3 m north edge for the oblique faces.
    # Each side's trapezoid area uses the 10 m and 6 m end heights.
    assert_array_equal(
        areas,
        [
            [-30, 0, 0],
            [18, 0, 0],
            [0, -16, 0],
            [0, 16, 0],
            [24, 0, -6],
            [-12, 0, 6],
        ],
    )
    assert_array_equal(areas.sum(axis=0), [0, 0, 0])


def test_streamfunction_transfers_conserve_oriented_face_volume():
    """For psi=xz per second, the east/upward velocities are (-x,z) in m/s."""
    grid = FlowGrid((2, 2, 2), ((0, 6), (0, 4), (0, 10)))
    x, _, z = grid.edges
    # Each x face is 2 × 5 m² and each z face 3 × 2 m². Multiply
    # the signed normal velocity by those areas and by 0.5 s.
    volume = streamfunction_transfers(grid, np.outer(x, z), 0.5)
    by_x_and_z = np.array(
        [
            [[0, -15, 0, 0, 0, 15], [0, -15, 0, 0, -15, 30]],
            [[15, -30, 0, 0, 0, 15], [15, -30, 0, 0, -15, 30]],
        ]
    )
    assert_array_equal(
        volume.reshape(2, 2, 2, 6),
        np.broadcast_to(by_x_and_z[:, None], (2, 2, 2, 6)),
    )
    assert_array_equal(volume.sum(axis=-1), np.zeros(8))


def _single_column_dune():
    """Span a Gaussian slope with a single planar grid column."""
    sounding = Sounding(
        height=np.array([0.0, 40.0]),
        temperature=np.array([290.0, 286.0]),
        pressure=np.array([100000.0, 99600.0]),
        vapor=np.array([0.012, 0.004]),
        east=np.array([3.0, 7.0]),
        north=np.array([-2.0, 0.0]),
    )
    # This Gaussian falls from 16 to 4 m in x=0 to 40 m. The planar
    # approximation is at 10 m at mid-column and the lid is at 40 m.
    dune = DuneFlow(sounding, 16.0, 40 / np.sqrt(2 * np.log(4)), 40.0)
    grid = FlowGrid((1, 1, 2), ((0, 40), (0, 2), (0, 40)), bed=(16, 4))
    return DuneFlowStrategy(dune), grid


def test_dune_reference_air_uses_the_grid_slope():
    """Wind follows the planar grid streamline, with scalars at world height."""
    flow, grid = _single_column_dune()
    reference = np.array([[20.0, 1.0, 20.0]])
    air = flow.reference_air(grid, reference, 0, "cpu")
    # At eta=20 m the streamline has world height 25 m. Its slope equals
    # half the bed slope of -12/40, giving w=-1 m/s for u=20/3 m/s.
    assert_allclose(
        air, [[20 / 3, -1, -1, 287.5, 99750.0, 0.007]], rtol=3e-15, atol=0
    )


def test_terrain_flow_interval_uses_physical_diffusion_distance():
    """Vertical Fickian exchange uses projected area and actual layer spacing."""
    flow, grid = _single_column_dune()
    interval = flow.interval(grid, 2.0, 5.0, DirectionalMixing((0, 0, 0.25)))
    # K=0.25 m²/s, dt=3 s, projected area=80 m² and center separation=15 m
    # along the vertical grid line. One shared face exchanges 4 m³.
    expected = [[0, 0, 0, 0, 0, 4], [0, 0, 0, 0, 4, 0]]
    assert_allclose(interval.mixing, expected, rtol=2e-15, atol=0)


def test_stability_mixing_matches_local_briggs_variance_derivative():
    """For class F, independently differentiate the rural plume variances."""
    grid = FlowGrid((2, 1, 1), ((100, 1500), (0, 3), (0, 10)))
    flow = UniformFlow((3.0, 0.0, 0.0), 295.0, 100000.0, 0.008)
    mixing = StabilityMixing("F", source_x=-300.0)
    points = np.array([[200.0, 0.0, 5.0], [1200.0, 0.0, 8.0]])
    fetch = np.array([500.0, 1500.0])

    # Briggs (1973), open-country class F crosswind and vertical variances.
    def variance(distance):
        return np.stack(
            [
                (0.04 * distance) ** 2 / (1 + 0.0001 * distance),
                (0.016 * distance / (1 + 0.0003 * distance)) ** 2,
            ]
        )

    step = 0.25  # m; O((step/fetch)²) truncation for each smooth variance
    gradient = (variance(fetch + step) - variance(fetch - step)) / (2 * step)
    # d(sigma²)/dt / 2, with dx/dt=3 m/s.
    for axis, expected in enumerate(1.5 * gradient, start=1):
        assert_allclose(
            mixing.coefficient(flow, grid, points, axis),
            expected,
            rtol=1e-7,
            atol=0,
        )
    assert mixing.coefficient(flow, grid, points, 0) == 0


def test_dust_grain_mass_uses_diameter_and_cubic_scaling():
    """A micron-scale spherical grain has mass density times its volume."""
    grain = DustClass("dust", 0.4, 1e-5, 0.5e-6, 2650.0, (0.8, 0.2))
    larger = replace(grain, diameter=2e-6)
    radius = 0.25e-6  # m
    expected_kg = 2650.0 * (4 / 3) * np.pi * radius**3
    assert_allclose(grain.mass, expected_kg, rtol=3e-15, atol=0)
    assert_allclose(larger.mass / grain.mass, 64.0, rtol=3e-15, atol=0)
