"""Analytical controls for stationary grid geometry and prescribed air."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from particula.coupling.flows import DirectionalMixing, SpatialFlow
from particula.coupling.grid import FlowGrid
from particula.dynamics.parcel import RD, RV, ParcelInitialState


def _ridge():
    """Synthetic 2 by 3 by 8 m reference cells spanning a valley and crest."""
    return FlowGrid(
        (3, 2, 2),
        ((-2, 4), (1, 7), (0, 16)),
        ("periodic", "periodic", "open", "closed", "deposit", "closed"),
        bed=(-4, 4, 8, -4),
    )


def test_ground_interpolates_both_flanks_across_zero():
    """Resolve synthetic subcell bed heights, including negative elevations.

    Particula (2027), FlowGrid piecewise-linear bed in metres
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/particula/coupling/grid.py#L9-L26
    Between successive surveyed edges the rise per metre is +4, +2,
    then -6. Sample off-center in each segment and at the two joins.
    """
    assert_array_equal(
        _ridge().ground([-1.75, 0, 1.5, 2, 2.5, 3.75]),
        [-3, 4, 7, 8, 5, -2.5],
    )


def test_jacobian_allows_expansion_below_the_reference_floor():
    """A deeper column stretches layers just as a ridge compresses them.

    Particula (2026), well-mixed concentration over terrain
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/docs/theory/dynamics/prescribed-transport.md#well-mixed-concentration-over-terrain
    The synthetic edge columns contain 20, 12, 8 and 20 m of air for
    16 reference metres. Translating a flat slab preserves unit stretch.
    """
    assert_array_equal(
        _ridge().jacobian(np.array([-2, 0, 2, 4])), [1.25, 0.75, 0.5, 1.25]
    )
    flat = FlowGrid((1, 1, 1), ((1, 3), (2, 4), (500, 516)))
    assert flat.jacobian(2) == 1


def test_centers_sample_mapped_quarter_heights_in_cell_order():
    """Keep the physical sampling point attached to its synthetic air cell.

    Particula (2027), C-order x, y, z cell IDs
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/docs/guide/processes/parcels.md#use-one-flow-for-parcels-and-stationary-grids
    At the three horizontal midpoints the bed is 0, 6 or 2 m. Bisect
    each half of the segment to 16 m, repeating both levels per y row.
    """
    expected = [
        [x, y, z]
        for x, levels in [(-1, (4, 12)), (1, (8.5, 13.5)), (3, (5.5, 12.5))]
        for y in (2.5, 5.5)
        for z in levels
    ]
    assert_array_equal(_ridge().centers, expected)


def test_volume_integrates_the_trapezoid_under_each_layer():
    """Measure the air available for inventory dilution in every cell.

    Particula (2026), physical volume over terrain
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/docs/theory/dynamics/prescribed-transport.md#well-mixed-concentration-over-terrain
    The synthetic x-z columns have areas (20+12), (12+8) and (8+20)
    m² by the trapezoid rule over 2 m. Each layer gets half the area
    times the 3 m row width. The sloping surface adds no extra air.
    """
    assert_array_equal(_ridge().volume, [48] * 4 + [30] * 4 + [42] * 4)


def test_neighbors_wrap_only_the_periodic_face_pair():
    """Route a synthetic tracer across the seam without changing row or layer.

    Particula (2027), paired periodic and exterior faces
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/particula/coupling/grid.py#L9-L26
    One x step spans four cells in storage, one y step two and one
    layer one. Even an open inlet has no exterior grid cell.
    """
    neighbors = _ridge().neighbors
    # Rows 0..3 and 8..11 straddle the valley. Columns are W E S N B T.
    assert_array_equal(neighbors[:, 0], [*range(8, 12), *range(8)])
    assert_array_equal(neighbors[:, 1], [*range(4, 12), *range(4)])
    assert_array_equal(
        neighbors[:, 2:],
        [
            [-1, 2, -1, 1],
            [-1, 3, 0, -1],
            [0, -1, -1, 3],
            [1, -1, 2, -1],
            [-1, 6, -1, 5],
            [-1, 7, 4, -1],
            [4, -1, -1, 7],
            [5, -1, 6, -1],
            [-1, 10, -1, 9],
            [-1, 11, 8, -1],
            [8, -1, -1, 11],
            [9, -1, 10, -1],
        ],
    )


def test_downslope_face_vectors_and_reference_sampling_points():
    """Resolve the tilted floor and level lid of a synthetic upper cell.

    Particula (2026), terrain mapping and projected face areas
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/docs/theory/dynamics/prescribed-transport.md#well-mixed-concentration-over-terrain
    The upper layer thickens from 4 to 10 m across 2 m. Its floor drops
    6 m, so the outward bottom vector is (0,3,0) cross (2,0,-6) m².
    At mid-height the three bed rises halve to 4, 2 and -6 m. Multiply
    by the 3 m span to get each upper cell's bottom x component.
    Sample the reference faces before applying the terrain transform.
    """
    grid = _ridge()
    points, areas = zip(*(grid.face_geometry(i) for i in range(6)), strict=True)
    assert_array_equal(areas[4][1::2, 0], [12, 12, 6, 6, -18, -18])
    assert_array_equal(
        np.stack(points)[:, 11],
        [
            [2, 5.5, 12],
            [4, 5.5, 12],
            [3, 4, 12],
            [3, 7, 12],
            [3, 5.5, 8],
            [3, 5.5, 16],
        ],
    )
    assert_array_equal(
        np.stack(areas)[:, 11],
        [
            [-12, 0, 0],
            [30, 0, 0],
            [0, -14, 0],
            [0, 14, 0],
            [-18, 0, -6],
            [0, 0, 6],
        ],
    )


class _Strain(SpatialFlow):
    """Synthetic divergence-free affine velocity in SI coordinates."""

    def sample(self, xyz, time, *, device="cpu"):
        x, y, z = xyz.T
        one = np.ones_like(x)
        return np.column_stack(
            (x + time, -2 * y, z + 1, 290 * one, 1e5 * one, 0.005 * one)
        )


def test_interval_balances_strain_and_directional_exchange():
    """Integrate a synthetic incompressible strain over half a second.

    Particula (2026), conservative forcing and independent CFD replay
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/docs/theory/dynamics/prescribed-transport.md#conservative-forcing-and-independent-cfd-replay
    Mean normal components at t=3 s on the x, y and z planes are
    (3,5,7), (0,-8,-16) and (1,9,17) m/s in positive axis directions.
    Multiply by oriented areas of magnitude 32, 16 and 8 m² and 0.5 s.
    Center velocities average the opposing plane velocities.
    Diffusion exchanges K A dt / spacing only at shared faces.
    """
    grid = FlowGrid((2, 2, 2), ((0, 4), (0, 8), (0, 16)), ("open",) * 6)
    frame = _Strain().interval(grid, 2.75, 3.25, DirectionalMixing((0.5, 1, 3)))
    assert (frame.start, frame.end) == (2.75, 3.25)
    speed = [[u, v, w] for u in (4, 6) for v in (-4, -12) for w in (5, 13)]
    assert_array_equal(frame.speed, speed)
    assert_array_equal(frame.air[:, :3], speed)
    assert_array_equal(frame.air[:, 3:], [[290, 1e5, 0.005]] * 8)
    assert_array_equal(frame.diffusivity, [[0.5, 1, 3]] * 8)
    assert_array_equal(
        frame.transfer,
        [
            [*x, *y, *z]
            for x in ((-48, 80), (-80, 112))
            for y in ((0, -64), (64, -128))
            for z in ((-4, 36), (-36, 68))
        ],
    )
    assert_array_equal(
        frame.mixing,
        [
            [*x, *y, *z]
            for x in ((0, 4), (4, 0))
            for y in ((0, 2), (2, 0))
            for z in ((0, 1.5), (1.5, 0))
        ],
    )


class _Shear(SpatialFlow):
    """Synthetic acceleration, shear and ascent with varying air properties."""

    def sample(self, xyz, time, *, device="cpu"):
        x, _, z = xyz.T
        one = np.ones_like(x)
        return np.column_stack(
            (time * one, -x, 2 * one, 280 + x, 1e5 - 10 * z, 0.001 * time * one)
        )


def test_parcel_trace_samples_air_along_the_accelerating_path():
    """Integrate the synthetic velocity (t, -x, 2) in SI units from t=2 s.

    Particula (2027), moving center and thermodynamic trace
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/docs/guide/processes/parcels.md#use-one-flow-for-parcels-and-stationary-grids
    Direct integration gives x=t²/2-1, y=5+(t-2)-(t³-8)/6 and z=96+2t.
    The fourth-degree dense interpolant can represent this cubic path.
    Allow roundoff in the Runge-Kutta stages and sampling.

    Particula (2026), specific volume in m³ per kg of dry air
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/docs/theory/dynamics/parcel-wind-histories.md#vertical-work-in-a-closed-parcel
    Divide each prescribed volume by the moist gas specific volume.
    All three samples must recover the same 0.375 kg of dry air.
    """
    initial = ParcelInitialState(
        np.array([5e-8]),
        np.array([1e7]),
        0.5,
        1e5,
        290,
        0.005,
        dry_air_mass=0.375,
    )
    track, trace = _Shear().parcel_trace(
        "air", [1, 5, 100], [2, 3, 5], initial, provenance="shear"
    )
    assert_array_equal(track.time, [2, 3, 5])
    assert_array_equal(trace.time, [2, 3, 5])
    assert_allclose(
        track.xyz,
        [[1, 5, 100], [3.5, 17 / 6, 102], [11.5, -11.5, 106]],
        rtol=5e-14,
        atol=0,
    )
    assert_allclose(trace.height, [100, 102, 106], rtol=5e-14, atol=0)
    assert_allclose(trace.temperature, [281, 283.5, 291.5], rtol=5e-14, atol=0)
    assert_allclose(trace.pressure, [99000, 98980, 98940], rtol=5e-14, atol=0)
    assert_allclose(trace.vapor, [0.002, 0.003, 0.005], rtol=5e-14, atol=0)
    assert trace.initial.height == 100
    assert trace.initial.temperature == 281
    assert trace.initial.pressure == 99000
    assert trace.initial.vapor == 0.002
    assert trace.initial.dry_air_mass == 0.375
    dry_mass = (
        trace.volume
        * trace.pressure
        / trace.temperature
        / (RD + RV * trace.vapor)
    )
    assert_allclose(dry_mass, [0.375] * 3, rtol=5e-14, atol=0)
