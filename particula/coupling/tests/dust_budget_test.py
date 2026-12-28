"""Synthetic dry dust budgets over uneven terrain and in native discrete boxes."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula.coupling.flow_replay import GridReplay
from particula.coupling.flows import GridInterval
from particula.coupling.grid import FlowGrid
from particula.coupling.grid_inventory import InventoryLayout, Uptake
from particula.coupling.grid_run import GridRun
from particula.coupling.particle_dispersion import ParticleDispersion
from particula.coupling.surface_emission import (
    BedPatch,
    DustClass,
    SurfaceEmission,
    _excess_integral,
)
from particula.gas.gas_data import GasData
from particula.particles.particle_data import ParticleData

# Short products, squared speeds, and differences of comparable float64
# values. Require exact zeros even beside large represented counts.
RTOL = 32 * np.finfo(float).eps
GRID = FlowGrid(
    (2, 1, 2),
    ((0, 6), (0, 2), (0, 10)),
    ("open", "open", "closed", "closed", "deposit", "closed"),
    bed=(0, 4, 4),
)
LAYOUT = InventoryLayout(
    ("tracer", "vapor"), ("coarse", "fine"), ("rock", "salt", "coating")
)


def _still(start, end):
    """Supply four synthetic cells with no background transport."""
    return GridInterval(
        start,
        end,
        np.tile([0, 0, 0, 290, 100000, 0.005], (4, 1)),
        np.zeros((4, 6)),
        np.zeros((4, 6)),
        np.zeros((4, 3)),
        np.zeros((4, 3)),
    )


class _PatchWind:
    """Force erosion separately from the still-air transport control."""

    def reference_air(self, grid, ref, time, device):
        self.xyz = grid.world(ref)
        speed = np.where(self.xyz[:, 0] < 3, 1.0, 2.0)
        return np.column_stack((3 * speed, -4 * speed, 2 * speed))


def _source(mode="binned", *, top=2, reference=2.0, ejection=0.5):
    forcing = GridReplay(GRID, [_still(2, 4), _still(4, 7)], "synthetic")
    wind = _PatchWind()
    source = SurfaceEmission(
        forcing,
        wind,
        (
            BedPatch("toe", 0, 7.0, (35e-9, 10e-9)),
            BedPatch("edge", 0, 2.0, (40e-9, 20e-9)),
            BedPatch("top", top, 3.0, (120e-9, 72e-9)),
        ),
        (
            DustClass(
                "fine", 0.25, 1e-9, 2e-6, 1500.0, (0.75, 0.25, 0.0), 0.001
            ),
            DustClass(
                "coarse", 0.5, 2e-9, 8e-6, 2250.0, (0.2, 0.5, 0.3), 0.004
            ),
        ),
        LAYOUT.materials,
        drag_coefficient=0.01,
        reference_height=reference,
        ejection_height=ejection,
        representation=mode,
    )
    return forcing, wind, source


def test_turning_wind_with_and_without_threshold_crossings():
    """Integrate synthetic turns with two active tails or continuous erosion.

    Particula (2026), wind to vertical mass flux
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/theory/dynamics/surface-emission.md#from-wind-at-a-reference-height-to-vertical-mass-flux
    With north wind 3 m/s the excess is (u²-16)/25 for |u| > 4.
    East wind sweeps 20 m/s linearly. Integrating each tail outward
    from 4 gives (4L² + L³/3) / 500 for lengths L = 4 and 8 m/s.
    Rotating both endpoints by cos θ = 3/5, sin θ = 4/5 preserves
    the speed at every instant while changing both components.
    During continuous erosion, reversing time preserves the integral
    but introduces a linear term in 36 + 36(1 − t)² for 0 ≤ t ≤ 1.
    """
    mean = _excess_integral(
        np.array([-8.0, 3.0]), np.array([12.0, 3.0]), 0.5, 0.01
    )
    assert_allclose(mean, 1.024, rtol=RTOL, atol=0)
    rotated = _excess_integral(
        np.array([-7.2, -4.6]), np.array([4.8, 11.4]), 0.5, 0.01
    )
    assert_allclose(rotated, 1.024, rtol=RTOL, atol=0)

    # At 6 m/s north and 0 to 6 m/s east, mean squared speed is
    # 36 + 36/3. The entire path exceeds the 5 m/s speed threshold.
    north = np.array([0.0, 6.0])
    northeast = np.array([6.0, 6.0])
    for start, end in ((north, northeast), (northeast, north)):
        continuous = _excess_integral(start, end, 0.5, 0.01)
        assert_allclose(continuous, 23 / 25, rtol=RTOL, atol=0)


def test_patch_heights_and_horizontal_friction_speed():
    """Recover two physical heights and ignore synthetic vertical wind.

    Particula (2026), reference wind and mapped terrain
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/theory/dynamics/surface-emission.md#from-wind-at-a-reference-height-to-vertical-mass-flux
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/theory/dynamics/prescribed-transport.md#well-mixed-concentration-over-terrain
    The linear bed is 2 and 4 m high at the patch centers. Add 2 m
    for sampling and 0.5 m for launch. Horizontal speeds of 5 and 10
    m/s give one tenth those speeds for friction at Cd = 0.01.
    """
    _, wind, source = _source()
    assert_allclose(
        wind.xyz, [[1.5, 1, 4], [1.5, 1, 4], [4.5, 1, 6]], rtol=RTOL, atol=0
    )
    assert_allclose(
        source.positions,
        [[1.5, 1, 2.5], [1.5, 1, 2.5], [4.5, 1, 4.5]],
        rtol=RTOL,
        atol=0,
    )
    assert_allclose(
        source.friction_velocity, [[0.5, 0.5, 1.0]] * 3, rtol=RTOL, atol=0
    )


def test_erosion_exhausts_only_the_local_class():
    """Cap synthetic release for each patch and size independently.

    Particula (2026), integrating a gust and depleting the bed
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/theory/dynamics/surface-emission.md#integrating-a-gust-and-depleting-the-bed
    In µg/m²/s the fine and coarse fluxes are (3, 0) on the slope
    and (15, 6) at the top. Multiply by 7, 2 and 3 m² and then by
    2 or 3 s. The toe exhausts first, both top classes during interval two.
    """
    _, _, source = _source()
    emitted = np.array(
        [[[35, 0], [12, 0], [90, 36]], [[0, 0], [18, 0], [30, 36]]]
    )
    bed = np.array(
        [
            [[35, 10], [40, 20], [120, 72]],
            [[0, 10], [28, 20], [30, 36]],
            [[0, 10], [10, 20], [0, 0]],
        ]
    )
    assert_allclose(source.emitted, emitted * 1e-9, rtol=RTOL, atol=0)
    assert_allclose(source.remaining, bed * 1e-9, rtol=RTOL, atol=0)


def test_shared_cell_receives_both_patches_in_named_bins():
    """Sum synthetic grains in reversed size order after two gas lanes.

    Particula (2026), closing the dry-material budget
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/theory/dynamics/surface-emission.md#closing-the-dry-material-budget
    A 1 µm radius sphere at 1500 kg/m³ weighs 2π × 10⁻¹⁵ kg.
    Four times the radius and 1.5 times the density give 96 times
    this mass. In interval one the shared cell receives 35 + 12 µg
    fine, the top 90 µg fine and 36 µg coarse. Split by mass fraction.
    """
    _, _, source = _source()
    field = source.field_increment(0, LAYOUT, 4)
    assert_array_equal(field[:, :2], 0)
    assert_allclose(
        field[:, 2:4],
        np.array([[0, 47], [0, 0], [36 / 96, 90], [0, 0]])
        * (1e6 / (2 * np.pi)),
        rtol=RTOL,
        atol=0,
    )
    assert_allclose(
        field[:, 4:],
        np.array(
            [
                [0, 0, 0, 35.25, 11.75, 0],
                [0] * 6,
                [7.2, 18, 10.8, 67.5, 22.5, 0],
                [0] * 6,
            ]
        )
        * 1e-9,
        rtol=RTOL,
        atol=0,
    )

    # After the toe is depleted only the edge feeds cell 0 (18 µg fine).
    second = source.field_increment(1, LAYOUT, 4)
    assert_allclose(second[0, 3], 18e-9 / (2e-15 * np.pi), rtol=RTOL, atol=0)
    assert_allclose(second[0, 7:], [13.5e-9, 4.5e-9, 0], rtol=RTOL, atol=0)


def test_resolved_releases_keep_grain_properties_and_launch_interval():
    """Match each synthetic weighted record to its own dry mass and slip.

    Particula (2026), closing the dry-material budget and grid releases
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/theory/dynamics/surface-emission.md#closing-the-dry-material-budget
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/guide/processes/parcels.md#use-one-flow-for-parcels-and-stationary-grids
    Sphere volume times density gives 2π or 192π pg
    per grain. Multiply by represented count to recover
    the patch debit in kg. Settling speeds are prescribed in m/s.
    """
    forcing, _, source = _source("resolved")
    releases = source.bind(forcing, LAYOUT)
    expected = [
        (0, "0", 1, 35),
        (0, "0", 1, 12),
        (0, "2", 1, 90),
        (0, "2", 4, 36),
        (1, "0", 1, 18),
        (1, "2", 1, 30),
        (1, "2", 4, 36),
    ]
    positions = {"0": (1.5, 1, 2.5), "2": (4.5, 1, 4.5)}
    observed = []
    for release in releases:
        p = release.particle
        assert_allclose(p.position, positions[p.cell], rtol=RTOL, atol=0)
        if p.radius == 1e-6:
            density, slip, mass, fractions = (
                1500,
                0.001,
                2e-15 * np.pi,
                [0.75, 0.25, 0.0],
            )
        else:
            assert p.radius == 4e-6
            density, slip, mass, fractions = (
                2250,
                0.004,
                192e-15 * np.pi,
                [0.2, 0.5, 0.3],
            )
        assert (p.density, release.slip, p.charge) == (density, slip, 0)
        assert_allclose(p.masses, mass * np.array(fractions), rtol=RTOL, atol=0)
        observed.append(
            (release.interval, p.cell, p.radius * 1e6, p.count * mass * 1e9)
        )
    for actual, target in zip(sorted(observed), sorted(expected), strict=True):
        assert actual[:3] == target[:3]
        assert_allclose(actual[3], target[3], rtol=RTOL, atol=0)


def _native():
    """Two synthetic samples of distinct size from 24 and 18 m³ cells."""
    grid = FlowGrid((2, 1, 1), ((0, 6), (0, 2), (0, 6)), bed=(0, 4, 2))
    gas = GasData(
        ["tracer", "vapor"],
        np.array([0.1, 0.2]),
        np.array([[1.0, 2.0], [3.0, 5.0]]) * 1e-9,
        np.array([False, True]),
    )
    particles = ParticleData(
        masses=np.array([[[10, 20, 30], [0, 4, 1]], [[50, 0, 10], [2, 1, 0]]])
        * 1e-15,
        population=np.array([[2.0, 5.0], [7.0, 3.0]]),
        charge=np.zeros((2, 2)),
        density=np.array([2500.0, 2000.0, 1000.0]),
        volume=np.array([0.5, 0.25]),
        distribution_type="discrete",
    )
    return grid, gas, particles


def test_pack_multimaterial_samples_per_physical_cell():
    """Scale synthetic particle counts independently of gas density.

    Particula (2026), stationary grid inventories
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/guide/processes/parcels.md#use-one-flow-for-parcels-and-stationary-grids
    A 6 m² footprint with mean depths 4 and 3 m contains 48 half-m³
    and 72 quarter-m³ samples respectively. Each count carries its own
    three masses in pg. Gas in µg/m³ scales with the full cell volume.
    """
    inventory = LAYOUT.pack(*_native())
    assert_allclose(
        inventory[:, :2],
        np.array([[24, 48], [54, 90]]) * 1e-9,
        rtol=RTOL,
        atol=0,
    )
    assert_array_equal(inventory[:, 2:4], [[96, 240], [504, 216]])
    assert_allclose(
        inventory[:, 4:],
        np.array(
            [
                [960, 1920, 2880, 0, 960, 240],
                [25200, 0, 5040, 432, 216, 0],
            ]
        )
        * 1e-15,
        rtol=RTOL,
        atol=0,
    )


def test_unpack_new_mixtures_keeps_empty_size_coordinate():
    """Decode a synthetic post-transport state unrelated to the template.

    Particula (2026), stationary grid inventories
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/guide/processes/parcels.md#use-one-flow-for-parcels-and-stationary-grids
    A sample takes 1/48 or 1/72 of the cell count. Divide pg by
    whole-cell counts for pg per grain. The vacant coarse bin keeps
    its original (50, 0, 10) pg coordinate without contributing mass.
    """
    grid, gas, particles = _native()
    state = np.array(
        [
            [
                72e-9,
                24e-9,
                12,
                96,
                120e-15,
                360e-15,
                0,
                96e-15,
                192e-15,
                288e-15,
            ],
            [36e-9, 72e-9, 0, 144, 0, 0, 0, 0, 288e-15, 144e-15],
        ]
    )
    original_gas = gas.concentration.copy()
    original_counts = particles.population.copy()
    original_masses = particles.masses.copy()
    vapor, grains = LAYOUT.unpack(grid, state, gas, particles)
    assert vapor is not gas and grains is not particles
    assert_array_equal(gas.concentration, original_gas)
    assert_array_equal(particles.population, original_counts)
    assert_array_equal(particles.masses, original_masses)
    assert_allclose(
        vapor.concentration,
        np.array([[3, 1], [2, 4]]) * 1e-9,
        rtol=RTOL,
        atol=0,
    )
    assert_array_equal(grains.volume, [0.5, 0.25])
    assert_array_equal(grains.population, [[0.25, 2], [0, 2]])
    assert_allclose(
        grains.masses,
        np.array([[[10, 30, 0], [1, 2, 3]], [[50, 0, 10], [0, 2, 1]]]) * 1e-15,
        rtol=RTOL,
        atol=0,
    )


def test_each_size_requires_number_and_material_together():
    """Reject synthetic mass without grains and grains without mass.

    Particula (2026), stationary grid inventories
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/guide/processes/parcels.md#use-one-flow-for-parcels-and-stationary-grids
    Extensive kg equal represented count times positive grain mass.
    One pure component suffices. A fine-bin trace cannot be carried
    by a coarse grain even if the cell totals are positive.
    """
    state = np.array([[0, 0, 2, 0, 2e-14, 0, 0, 0, 0, 0.0]])
    LAYOUT.validate(state, 1)
    for lane in (3, 9):
        invalid = state.copy()
        invalid[0, lane] = 1 if lane == 3 else 1e-18
        with pytest.raises(ValueError, match="number and material"):
            LAYOUT.validate(invalid, 1)


def test_named_uptake_only_enriches_occupied_fine_bins():
    """Track half of a synthetic vapor through nonleading named lanes.

    Particula (2026), first-order uptake on stationary grids
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/guide/processes/parcels.md#use-one-flow-for-parcels-and-stationary-grids
    Over 2 s at ln(2)/2 per second, exp(-kt) = 1/2 where fine
    grains exist. Lost vapor kg enter the second fine material only,
    even when a coarse population is present in the same cell.
    """
    state = np.zeros((4, 10))
    state[:, :2] = [
        [1e-12, 8e-12],
        [2e-12, 6e-12],
        [3e-12, 4e-12],
        [4e-12, 2e-12],
    ]
    state[:2, 2] = 100
    state[:2, 4] = 5e-12
    state[1:3, 3] = 500
    state[1:3, 7] = 2e-12
    state[1, 8] = 1e-12
    expected = state.copy()
    expected[1:3, 1] = [3e-12, 2e-12]
    expected[1:3, 8] = [4e-12, 2e-12]
    forcing = GridReplay(GRID, [_still(2, 4)], "synthetic")
    run = GridRun(
        forcing,
        LAYOUT,
        state,
        uptake=Uptake("vapor", "fine", "salt", np.log(2) / 2),
    )
    run.advance()
    assert_allclose(run.snapshot()["state"], expected, rtol=RTOL, atol=0)


def test_terrain_jump_fractions_use_half_cells_at_absorbers():
    """Balance shared exchange and distinguish open, bed and closed faces.

    Particula (2026), well-mixed concentration over terrain
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/theory/dynamics/prescribed-transport.md#well-mixed-concentration-over-terrain
    Synthetic 2 s frame. Shared 3 m³ moves 1/8 and 1/6 of cells
    holding 24 and 18 m³. For an absorbing face the gradient to zero
    spans half a cell. Divide K A Δt / (width/2) by cell volume.
    Projected area A times width equals volume at the bed (depths
    4 and 3 m) and east end (3 m wide). At the west end A is
    2 × 5 = 10 m² over the low edge of the slope. There K = 0.1
    m²/s gives 0.1 × 10 × 2 / (1.5 × 24) = 1/18 in the lower cell.
    """
    frame = _still(2, 4)
    frame.mixing[0, 1] = frame.mixing[2, 0] = 3.0
    frame.diffusivity[:] = [
        [0.1, 0, 0.4],
        [0.2, 0, 0.3],
        [0.45, 0, 0.3375],
        [0.9, 0, 0.5],
    ]
    shared = frame.mixing.copy()
    constant, jumps = ParticleDispersion(1, 2.0).coefficients(GRID, frame)
    expected = np.zeros((4, 6))
    expected[0, 1], expected[2, 0] = 1 / 8, 1 / 6
    expected[0, 4], expected[2, 4] = 0.1, 0.15
    expected[:2, 0] = [1 / 18, 1 / 9]
    expected[2:, 1] = [0.2, 0.4]
    assert_array_equal(frame.mixing, shared)
    assert_array_equal(constant, 0)
    assert_allclose(jumps, expected, rtol=RTOL, atol=0)


def test_bed_sources_must_fit_the_physical_column():
    """Reject synthetic sources outside the bed layer or sampled column.

    Particula (2026), terrain mapping and launch heights
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/theory/dynamics/prescribed-transport.md#well-mixed-concentration-over-terrain
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/particula/coupling/surface_emission.py#L225-L250
    The plateau leaves 10 − 4 = 6 m of air, with 3 m per layer.
    Both invalid heights fit the uncompressed reference grid. Cell 3
    lies above the bed, even when the height itself is admissible.
    """
    with pytest.raises(ValueError, match="inside the bottom cell"):
        _source(ejection=3.5)
    with pytest.raises(ValueError, match="below the lid"):
        _source(reference=6.5)
    with pytest.raises(ValueError, match="bottom cells"):
        _source(top=3)


def test_binned_dust_requires_matching_forcing_and_materials():
    """Reject synthetic schedules that would misassign emitted mass.

    Particula (2026), dry-material budgets and binding contract
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/docs/theory/dynamics/surface-emission.md#closing-the-dry-material-budget
    https://github.com/uncscode/particula/blob/bda6d7de31df9a12675672de8ebcb9ee669cae34/particula/coupling/surface_emission.py#L281-L292
    Each interval must receive its own integrated kg. Class names locate
    the size bins, but the fraction vector assigns materials by position.
    """
    forcing, _, source = _source()
    source.bind(forcing, LAYOUT)
    other = GridReplay(GRID, [_still(2, 5), _still(5, 7)], "synthetic")
    with pytest.raises(ValueError, match="forcing"):
        source.bind(other, LAYOUT)
    reordered = InventoryLayout(
        LAYOUT.gases, LAYOUT.bins, LAYOUT.materials[::-1]
    )
    with pytest.raises(ValueError, match="material order"):
        source.bind(forcing, reordered)
    missing = InventoryLayout(LAYOUT.gases, ("fine",), LAYOUT.materials)
    with pytest.raises(ValueError, match="missing surface size class"):
        source.bind(forcing, missing)
