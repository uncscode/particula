"""Mass closure and analytical controls for finite-bed dust emission."""

import pickle
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from math import fsum, ulp
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from particula.coupling.flow_replay import GridReplay
from particula.coupling.flows import SpatialFlow, UniformFlow
from particula.coupling.grid import FlowGrid
from particula.coupling.grid_inventory import InventoryLayout
from particula.coupling.grid_run import GridRun, Release
from particula.coupling.prescribed import Sounding
from particula.coupling.sounding_sequence import (
    ChangingSoundingFlow,
    SoundingSequence,
)
from particula.coupling.surface_emission import (
    BedPatch,
    DustClass,
    SurfaceEmission,
)
from particula.dynamics.parcel_motion import Particle

GRID = FlowGrid(
    (1, 1, 1),
    ((0, 10), (0, 1), (0, 5)),
    ("periodic", "periodic", *("closed",) * 4),
)
LAYOUT = InventoryLayout((), ("fine", "coarse"), ("silica", "oxide"))
CLASSES = (
    DustClass("fine", 1.0, 1.0, 2e-6, 2500.0, (0.8, 0.2)),
    DustClass("coarse", 1.0, 1.0, 8e-6, 2500.0, (0.3, 0.7)),
)
PATCH = BedPatch("crest", 0, 2.0, (2.0, 10.0))


def setup(winds, times, *, north=0.0, device="cpu"):
    """Prescribe exact linear winds between knots in a uniform column."""
    profiles = tuple(
        Sounding(
            [0.0, 5.0],
            [288.0, 288.0],
            [1e5, 0.99e5],
            [0.01, 0.01],
            [w, w],
            [north, north],
        )
        for w in winds
    )
    flow = ChangingSoundingFlow(
        SoundingSequence(
            tuple(times), profiles, "0 s", "synthetic uniform column"
        )
    )
    return GridReplay.record(
        GRID, flow, times, device=device, provenance="synthetic"
    ), flow


def source(
    forcing,
    flow,
    mode,
    *,
    patches=(PATCH,),
    classes=CLASSES,
    device="cpu",
    capacity=None,
):
    """Use Cd=1 to let prescribed wind equal friction velocity."""
    return SurfaceEmission(
        forcing,
        flow,
        patches,
        classes,
        LAYOUT.materials,
        reference_height=0.5,
        ejection_height=0.25,
        drag_coefficient=1.0,
        representation=mode,
        capacity=capacity,
        device=device,
    )


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_two_gust_inventory_and_restart(mode, device, tmp_path):
    """One class exhausts in gust one; each mode closes against the same dry kg."""
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    forcing, flow = setup(
        [0.0, 2.0, 0.0, 2.0, 0.0], np.arange(5.0), device=device
    )
    surf = source(forcing, flow, mode, device=device)
    # Integral from 1/2 to 1 of (4t²-1) dt = 2/3; multiply by area 2.
    expected = np.array([[2.0, 16.0 / 3.0]])

    def fresh():
        return GridRun(
            forcing,
            LAYOUT,
            np.zeros((1, LAYOUT.width)),
            surface=surf,
            device=device,
        )

    run = fresh()
    run.advance()
    path = tmp_path / "restart.npz"
    run.checkpoint(path)
    clone = fresh()
    clone.restore(path)
    while run.index < len(forcing.frames):
        run.advance()
        clone.advance()
    for key, arr in run.snapshot().items():
        np.testing.assert_array_equal(arr, clone.snapshot()[key])
    out = run.budget()
    np.testing.assert_allclose(out["surface_emitted_kg"], expected)
    np.testing.assert_allclose(
        out["surface_bed_kg"], np.array(PATCH.available) - expected
    )
    np.testing.assert_allclose(surf.emitted[2:, 0, 0], 0.0)
    kg = expected[0, :, None] * np.array([d.fractions for d in CLASSES])
    counts = expected[0] / np.array([d.mass for d in CLASSES])
    if mode == "binned":
        np.testing.assert_allclose(out["state"][:2], counts)
        np.testing.assert_allclose(out["state"][2:].reshape(2, 2), kg)
    else:
        np.testing.assert_allclose(
            out["airborne"], [counts.sum(), 0.0, *kg.sum(axis=0)]
        )
        for j in range(2):
            records = surf.records[:, 2] == j
            np.testing.assert_allclose(
                run.payload[records].sum(axis=0), [counts[j], 0.0, *kg[j]]
            )
    np.testing.assert_allclose(
        out["bed_mass"] + kg.sum(axis=0),
        np.asarray(PATCH.available)
        @ np.asarray([d.fractions for d in CLASSES]),
    )
    # Corrupting a patch's inventory must fail before changing the run.
    with np.load(path) as data:
        saved = dict(data)
    saved["surface_bed_kg"] += 1.0
    np.savez(path, **saved)
    with pytest.raises(ValueError, match="source phase"):
        clone.restore(path)


@pytest.mark.parametrize(
    ("winds", "mass"),
    [([0.5, 0.5], 0.0), ([2.0, 2.0], 6.0), ([-2.0, 2.0], 4.0 / 3.0)],
)
def test_crossings_and_constant_control(winds, mass):
    """Exercise below-threshold, constant and two-sided threshold crossings."""
    forcing, flow = setup(winds, [0.0, 1.0])
    patch = replace(PATCH, available=(20.0, 20.0))
    surf = source(forcing, flow, "binned", patches=(patch,))
    np.testing.assert_allclose(surf.emitted.sum(axis=0), [[mass, mass]])


def test_capacity_and_multiple_patches():
    """Preflight capacity across the full schedule; allow shared bottom cells."""
    forcing, flow = setup([2.0, 2.0], [0.0, 1.0])
    patches = (PATCH, replace(PATCH, name="toe", area=0.5))
    with pytest.raises(ValueError, match="capacity"):
        source(forcing, flow, "resolved", patches=patches, capacity=3)
    surf = source(forcing, flow, "resolved", patches=patches, capacity=4)
    assert len({r.particle.id for r in surf.bind(forcing, LAYOUT)}) == 4
    other = source(forcing, flow, "binned", patches=patches)
    run = GridRun(forcing, LAYOUT, np.zeros((1, LAYOUT.width)), surface=other)
    run.advance()
    np.testing.assert_allclose(
        run.budget()["state"][2:].reshape(2, 2).sum(axis=1), [3.5, 7.5]
    )


@pytest.mark.parametrize("n", [1, 32])
def test_sub_spacing_debits_exhaust_bed_on_time(n, tmp_path):
    """At 3 × 2⁻¹⁰ kg/s the prefix removes exactly six stock spacings."""
    flow = UniformFlow((2.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    stock = 3 * 2.0**-10
    patch = BedPatch("bed", 0, 2.0**-10, (stock, 0.0))
    prefix = [k * 2.0**-50 / n for k in range(n + 1)]
    times = [*prefix, 1.0, 1.25]
    forcing = GridReplay.record(GRID, flow, times, provenance="steady")
    surf = source(forcing, flow, "resolved", patches=[patch])
    expected = [stock - stock * t for t in prefix] + [0, 0]
    np.testing.assert_array_equal(surf.remaining[:, 0, 0], expected)
    assert surf.remaining[n, 0, 0].hex() == "0x1.7fffffffffffap-9"
    np.testing.assert_array_equal(surf.emitted[:n, 0, 0], 3 * 2.0**-60 / n)
    assert surf.emitted[-1, 0, 0] == 0
    assert fsum(surf.emitted[:, 0, 0]) == stock
    np.testing.assert_array_equal(surf.records[:, 0], np.arange(n + 1))

    path = tmp_path / "steady.npz"
    forcing.save(path)
    rebuilt = source(
        GridReplay.load(path), flow, "resolved", patches=[patch], capacity=n + 1
    )
    assert rebuilt.identity == surf.identity
    with pytest.raises(ValueError, match="capacity"):
        source(forcing, flow, "resolved", patches=[patch], capacity=n)


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_small_debit_survives_near_exhaustion(mode):
    """A debit hidden in the initial float64 stock becomes visible in the tail."""
    flow = UniformFlow((2.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    patches = (
        BedPatch("crest", 0, 1.0, (3.0, 6.0)),
        BedPatch("toe", 0, 0.5, (0.0, 1.5), start_threshold=1.5),
    )
    tiny = 2.0**-100
    gap = 2.0**-51
    times = [-tiny, 0.0, 1 - gap, 1.0]
    tail = 3 * (gap - tiny)
    for end in (1.25, np.longdouble(1.25)):
        forcing = GridReplay.record(
            GRID, flow, [*times, end], provenance="tail"
        )
        surf = source(forcing, flow, mode, patches=patches)
        np.testing.assert_array_equal(
            surf.emitted[0], [[3 * tiny, 3 * tiny], [0, 1.5 * tiny]]
        )
        np.testing.assert_array_equal(
            surf.remaining[2], [[tail, 3 + 3 * gap], [0, tail / 2]]
        )
        np.testing.assert_array_equal(
            surf.emitted[2], [[tail, 3 * gap], [0, tail / 2]]
        )
        np.testing.assert_array_equal(surf.emitted[3], [[0, 0.75], [0, 0]])


def test_sub_spacing_debits_within_frame():
    """A large first segment must not hide later releases in the same frame."""
    prefix = [k * 2.0**-55 for k in range(33)]
    knots = [-1.0, *prefix, 1.0]
    _, wind = setup([2.0] * len(knots), knots)
    steady, _ = setup([2.0] * 3, [-1.0, prefix[-1], 1.0])
    patch = BedPatch("bed", 0, 1.0, (6.0, 0.0))
    surf = source(steady, wind, "binned", patches=[patch])
    debit = 3 * 2.0**-50
    np.testing.assert_array_equal(surf.emitted[:, 0, 0], [3 + debit, 3 - debit])
    np.testing.assert_array_equal(surf.remaining[:, 0, 0], [6, 3 - debit, 0])


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize("clock", [float, np.longdouble])
def test_subnormal_releases_conserve_grid_inventory(mode, clock, tmp_path):
    """Six 3/4-unit requests must transfer only four float64 units of kg."""
    unit = ulp(0.0)
    times = [clock(k) * 2.0**-56 for k in range(7)]
    still = UniformFlow((0.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(GRID, still, times, provenance="still")
    wind = UniformFlow((2.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    layout = InventoryLayout(("tracer",), ("fine",), ("dry",))
    dust = replace(CLASSES[0], coefficient=2.0**-1020, fractions=(1.0,))

    def schedule(capacity):
        return SurfaceEmission(
            forcing,
            wind,
            [BedPatch("bed", 0, 1.0, (4 * unit,))],
            [dust],
            layout.materials,
            reference_height=0.5,
            ejection_height=0.25,
            drag_coefficient=1.0,
            representation=mode,
            capacity=capacity,
        )

    surf = schedule(None)
    # Round the balance to the nearest unit, keeping a half unit on the bed.
    expected = np.array([4, 3, 3, 2, 1, 0, 0]) * unit
    np.testing.assert_array_equal(surf.remaining[:, 0, 0], expected)
    np.testing.assert_array_equal(surf.emitted[:, 0, 0], -np.diff(expected))
    assert fsum(surf.emitted.ravel()) == 4 * unit
    if mode == "resolved":
        np.testing.assert_array_equal(surf.records[:, 0], [0, 2, 3, 4])
        with pytest.raises(ValueError, match="capacity"):
            schedule(3)

    initial = np.array([[7.0, 0.0, 0.0]])
    run = GridRun(forcing, layout, initial.copy(), surface=surf)
    run.advance()
    run.advance()
    path = tmp_path / "half-unit.npz"
    run.checkpoint(path)
    clone = GridRun(forcing, layout, initial.copy(), surface=schedule(4))
    clone.restore(path)
    for i in range(3, len(times)):
        run.advance()
        clone.advance()
        budget = clone.budget()
        kg = budget["state" if mode == "binned" else "airborne"][-1]
        assert budget["state"][0] == 7.0
        assert kg == 4 * unit - expected[i]
        assert budget["bed_mass"][0] == expected[i]
    for key, value in run.snapshot().items():
        np.testing.assert_array_equal(value, clone.snapshot()[key])


def _mixed_units(mode, fractions, patches, units, capacity=None):
    """Request half the stock per patch in each of two equal frames."""
    still = UniformFlow((0.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(
        GRID, still, [0.0, 2.0**-56, 2.0**-55], provenance="mixture"
    )
    dust = replace(
        CLASSES[0], coefficient=units * 2.0**-1019, fractions=fractions
    )
    schedule = SurfaceEmission(
        forcing,
        UniformFlow((1.0, 1.0, 0.0), 290.0, 1e5, 0.005),
        [BedPatch(str(p), 0, 1.0, (units * ulp(0.0),)) for p in range(patches)],
        [dust],
        LAYOUT.materials,
        reference_height=0.5,
        ejection_height=0.25,
        drag_coefficient=1.0,
        representation=mode,
        capacity=capacity,
    )
    return forcing, schedule


@pytest.mark.parametrize("case", ["binned", "resolved", "pooled"])
@pytest.mark.parametrize("method", ["deepcopy", "pickle"])
def test_schedule_copy_preserves_delivery(case, method):
    """Copied schedules must bind and deliver the same inventory by frame."""
    if case == "pooled":
        forcing, surf = _mixed_units("binned", (0.5, 0.5), 2, 1)
    else:
        forcing, wind = setup([2.0, 2.0, 2.0], [0.0, 0.25, 0.5])
        surf = source(forcing, wind, case)
    if method == "deepcopy":
        clone = deepcopy(surf)
    else:
        # Only deserialize the schedule created in this test.
        clone = pickle.loads(pickle.dumps(surf))  # noqa: S301
    assert clone is not surf
    assert clone.identity == surf.identity
    original, copied = (
        GridRun(forcing, LAYOUT, np.zeros((1, LAYOUT.width)), surface=schedule)
        for schedule in (surf, clone)
    )
    for _ in forcing.frames:
        original.advance()
        copied.advance()
        actual = copied.budget()
        for key, expected in original.budget().items():
            np.testing.assert_array_equal(actual[key], expected)
    if case == "pooled":
        np.testing.assert_array_equal(actual["state"][2:4], [ulp(0.0)] * 2)


@pytest.mark.parametrize(
    ("patches", "fractions", "expected"),
    [
        (2, (0.5, 0.5), [1, 1]),
        (4, (0.25, 0.75), [1, 3]),
    ],
)
def test_binned_partition_after_cell_sum(patches, fractions, expected):
    """Combine minimum units within a bin before taking material shares."""
    forcing, surf = _mixed_units("binned", fractions, patches, 1)
    kg = np.array(expected) * ulp(0.0)
    run = GridRun(forcing, LAYOUT, np.zeros((1, LAYOUT.width)), surface=surf)
    for _ in forcing.frames:
        np.testing.assert_array_equal(run.budget()["bed_mass"], kg)
        np.testing.assert_array_equal(run.budget()["state"], 0)
        run.advance()
    budget = run.budget()
    np.testing.assert_array_equal(budget["bed_mass"], 0)
    np.testing.assert_array_equal(budget["state"][2:], [*kg, 0, 0])
    assert budget["state"][0] == patches * ulp(0.0) / CLASSES[0].mass
    np.testing.assert_array_equal(budget["surface_emitted_kg"], ulp(0.0))


@pytest.mark.parametrize("fractions", [(True, False), (False, True)])
@pytest.mark.parametrize("patches", [2, 4])
def test_pooled_boolean_material_selectors(fractions, patches):
    """A two-kg grain needs two minimum mass units for a nonzero count."""
    q = ulp(0.0)
    forcing, layout, surf = _ceiling_schedule(
        "binned",
        [0.0, 1.0],
        rate=1.0,
        density=12 / np.pi,
        fractions=fractions,
        patches=[BedPatch(str(i), 0, 0.25, (q,)) for i in range(patches)],
    )
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    run.advance()
    kg = patches * q
    expected = [kg / 2, kg if fractions[0] else 0, kg if fractions[1] else 0]
    np.testing.assert_array_equal(run.budget()["state"], expected)


@pytest.mark.parametrize("fractions", [(0.5, 0.5), (0.25, 0.75)])
def test_unrepresentable_materials_rejected_before_capacity(fractions):
    """A resolved slot cannot borrow material from a neighboring patch."""
    with pytest.raises(ValueError, match="surface material"):
        _mixed_units("resolved", fractions, 4, 1, capacity=0)
    with pytest.raises(ValueError, match="surface material"):
        _mixed_units("binned", fractions, 1, 1)


def test_resolved_minimum_material_and_asymmetric_share():
    """Each weighted slot delivers one and three minimum material units."""
    forcing, surf = _mixed_units("resolved", (0.25, 0.75), 1, 8, capacity=2)
    run = GridRun(forcing, LAYOUT, np.zeros((1, LAYOUT.width)), surface=surf)
    kg = np.array([1, 3]) * ulp(0.0)
    for i in range(3):
        budget = run.budget()
        np.testing.assert_array_equal(budget["bed_mass"], (2 - i) * kg)
        np.testing.assert_array_equal(budget["pending"][2:], (2 - i) * kg)
        np.testing.assert_array_equal(budget["airborne"][2:], i * kg)
        if i < 2:
            grain = run.releases[i].particle
            assert grain.count == 4 * ulp(0.0) / CLASSES[0].mass
            np.testing.assert_array_equal(
                grain.masses, CLASSES[0].mass * np.array([0.25, 0.75])
            )
            run.advance()


def test_fractional_units_accumulate_across_frames_and_wind_knots():
    """Keep independent quarter- and half-unit demands until representable."""
    unit = ulp(0.0)
    step = 2.0**-56
    times = [np.longdouble(k) * step for k in (0, 1, 3, 5, 8)]
    steady = UniformFlow((1.0, 1.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(GRID, steady, times, provenance="fractions")
    _, split = setup([1.0] * 9, [k * step for k in range(9)], north=1.0)
    patches = [
        BedPatch("a", 0, 2.0**-1020, (2 * unit, 0.0)),
        BedPatch("b", 0, 2.0**-1019, (0.0, 4 * unit), start_threshold=1.0),
    ]
    # A single minimum unit can only fund a pure-material slot.
    pure = [
        replace(CLASSES[0], fractions=(1.0, 0.0)),
        replace(CLASSES[1], fractions=(0.0, 1.0)),
    ]
    for wind in (steady, split):
        surf = source(forcing, wind, "resolved", patches=patches, classes=pure)
        np.testing.assert_array_equal(
            surf.emitted[:, 0, 0] / unit, [0, 1, 0, 1]
        )
        np.testing.assert_array_equal(
            surf.emitted[:, 1, 1] / unit, [0, 1, 1, 2]
        )
        np.testing.assert_array_equal(surf.remaining[-1], 0)
        assert len(surf.records) == 5


@pytest.mark.parametrize("start", [None, 1.5])
@pytest.mark.parametrize(("speed", "kg"), [(0.5, 0.0), (2.0, 1.0)])
def test_overflowing_mass_scale_respects_zero_and_stock(start, speed, kg):
    """Zero supply or excess stays zero, even when the mass scale overflows."""
    forcing, wind = setup([speed, speed], [0.0, 10.0])
    patches = [BedPatch("bed", 0, 1.0, (1.0, 1.0, 0.0), start_threshold=start)]
    classes = [
        replace(CLASSES[0], coefficient=1e308),
        replace(CLASSES[1], coefficient=0.0),
        replace(CLASSES[0], name="empty", coefficient=1e308),
    ]
    with np.errstate(over="raise", invalid="raise"):
        surf = SurfaceEmission(
            forcing,
            wind,
            patches,
            classes,
            LAYOUT.materials,
            reference_height=0.5,
            ejection_height=0.25,
            drag_coefficient=1.0,
            representation="resolved",
            capacity=int(kg),
        )
    np.testing.assert_array_equal(surf.emitted[0, 0], [kg, 0, 0])
    np.testing.assert_array_equal(surf.remaining[1, 0], [1 - kg, 1, 0])
    if start is not None:
        np.testing.assert_array_equal(surf.moving, speed > start)


def test_overflowing_scale_with_short_duration():
    """A large area times coefficient can still give a finite partial debit."""
    flow = UniformFlow((2.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(
        GRID, flow, [0.0, 2.0**-1022], provenance="short"
    )
    surf = SurfaceEmission(
        forcing,
        flow,
        [BedPatch("bed", 0, 2.0, (20.0,))],
        [replace(CLASSES[0], coefficient=2.0**1023)],
        LAYOUT.materials,
        reference_height=0.5,
        ejection_height=0.25,
        drag_coefficient=1.0,
        representation="binned",
    )
    assert surf.emitted[0, 0, 0] == 12.0
    assert surf.remaining[1, 0, 0] == 8.0


def _largest_bed(mode, dt):
    """Request 3 × 2¹⁰²³ kg/s in still transport with π kg grains."""
    still = UniformFlow((0.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(
        GRID, still, [i * dt for i in range(5)], provenance="ceiling"
    )
    stock = float(np.finfo(float).max)
    layout = InventoryLayout((), ("dust",), ("dry",))
    surf = SurfaceEmission(
        forcing,
        UniformFlow((2.0, 0.0, 0.0), 290.0, 1e5, 0.005),
        [BedPatch("bed", 0, 1.0, (stock,))],
        [DustClass("dust", 1.0, 2.0**1023, 1.0, 6.0, (1.0,))],
        layout.materials,
        reference_height=0.5,
        ejection_height=0.25,
        drag_coefficient=1.0,
        representation=mode,
    )
    return forcing, layout, surf


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize("wide", [False, True])
def test_largest_bed_closes_in_grid_and_budget(mode, wide):
    """Both sequential and accurately summed releases must stay finite."""
    if wide and np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("requires extended precision")
    dt = (
        np.longdouble(16012798675095087) / 2.0**56
        if wide
        else float.fromhex("0x1.c71c71c71c6ecp-3")
    )
    forcing, layout, surf = _largest_bed(mode, dt)
    stock = float(np.finfo(float).max)
    assert surf.remaining[-1, 0, 0] == 0
    assert np.all(surf.emitted > 0)
    assert fsum(surf.emitted.ravel()) == stock
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    for _ in forcing.frames:
        run.advance()
    budget = run.budget()
    assert budget["surface_emitted_kg"][0, 0] == stock
    assert budget["state" if mode == "binned" else "airborne"][-1] == stock


def _ceiling_schedule(
    mode,
    times,
    *,
    density=6.0,
    diameter=1.0,
    calm=False,
    stock=float(np.finfo(float).max),
    rate=2.0**1023,
    speed=(1.0, 1.0, 0.0),
    fractions=(1.0,),
    grid=GRID,
    transport=None,
    patches=None,
):
    """Use steady winds and still transport by default at the mass ceiling."""
    still = UniformFlow((0.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(
        grid, transport or still, list(times), provenance="ceiling"
    )
    layout = InventoryLayout(
        (), ("dust",), tuple(f"dry{i}" for i in range(len(fractions)))
    )
    dust = DustClass("dust", 1.0, rate, diameter, density, fractions)
    surf = SurfaceEmission(
        forcing,
        still if calm else UniformFlow(speed, 290.0, 1e5, 0.005),
        patches or [BedPatch("bed", 0, 1.0, (stock,))],
        [dust],
        layout.materials,
        reference_height=0.5,
        ejection_height=0.25,
        drag_coefficient=1.0,
        representation=mode,
    )
    return forcing, layout, surf


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize(
    ("n", "duration", "loss"),
    [(9, 0.7, 0), (11, 2 / 3, 0), (9, 2 / 3, 1), (17, 0.8, 0)],
)
def test_roundoff_at_exhaustion_keeps_finite_prefixes(mode, n, duration, loss):
    """Use the exact rounded frame demands as an independent prefix oracle."""
    stock = float(np.finfo(float).max)
    spacing = ulp(stock)
    stock -= loss * spacing
    times = [i * (duration / n) for i in range(n + 1)]
    forcing, layout, surf = _ceiling_schedule(
        mode, times, stock=stock, speed=(2.0, 0.0, 0.0)
    )
    emitted = surf.emitted[:, 0, 0]
    last = np.flatnonzero(emitted)[-1]
    demands = 3 * np.diff(times) * 2.0**1023
    np.testing.assert_array_equal(emitted[:last], demands[:last])
    np.testing.assert_array_equal(emitted[last + 1 :], 0.0)
    assert surf.remaining[last + 1, 0, 0] == 0
    # Sequential addition leaves less room than exact subtraction. The
    # final debit must still fit the available stock at its own scale.
    available = fsum([stock, *(-emitted[:last])])
    assert 0 <= available - emitted[last] <= 1e-14 * available
    assert 0 <= stock - fsum(emitted) <= 2 * spacing
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    for i in range(n + 1):
        budget = run.budget()
        assert all(np.isfinite(a).all() for a in budget.values())
        assert budget["surface_emitted_kg"][0, 0] == fsum(emitted[:i])
        if i < n:
            run.advance()
    delivered = budget["state" if mode == "binned" else "airborne"][-1]
    assert 0 <= stock - delivered <= 2 * spacing


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_cannot_discard_half_the_closing_release(mode):
    """A small stock-relative error can be a large fraction of the tail."""
    step = 2.0**-52
    a = -3 * step
    b = a + step / 2 + 2.0**-60
    c = b + step / 2 + 2.0**-60
    with pytest.raises(ValueError, match="finite surface releases"):
        _ceiling_schedule(mode, [-2.0, a, b, c, 0.0])


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize(
    ("stock", "units"),
    [(1e-320, (607, 1417)), (1e-310, (6072067599219, 14168157731512))],
)
def test_conserving_subnormal_split(mode, stock, units):
    """Nearest material amounts can close even at coarse resolution."""
    forcing, layout, surf = _ceiling_schedule(
        mode,
        [0.0, 0.3],
        stock=stock,
        rate=3e-5,
        diameter=8e-6,
        density=2650.0,
        fractions=(0.3, 0.7),
    )
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    expected = np.array(units) * ulp(0.0)
    assert fsum(expected) == stock
    np.testing.assert_array_equal(run.budget()["bed_mass"], expected)
    run.advance()
    budget = run.budget()
    np.testing.assert_array_equal(budget["bed_mass"], 0)
    np.testing.assert_array_equal(
        budget["state" if mode == "binned" else "airborne"][-2:], expected
    )


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_conserving_splits_cannot_accumulate_material_drift(mode):
    """Four 4-unit releases give 4 and 12 units instead of 5 and 11."""
    with pytest.raises(ValueError, match="surface material"):
        _ceiling_schedule(
            mode,
            np.arange(5.0),
            stock=16 * ulp(0.0),
            rate=4 * ulp(0.0),
            density=6 / np.pi,
            fractions=(0.3, 0.7),
        )


def _coarse_schedule(mode, cells, units, frames):
    """Emit the requested number of minimum mass units per second."""
    grid = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 1)), ("closed",) * 6)
    patches = [
        BedPatch(str(i), cell, n / 20, (n * frames * ulp(0.0),))
        for i, (cell, n) in enumerate(zip(cells, units, strict=True))
    ]
    return _ceiling_schedule(
        mode,
        range(frames + 1),
        grid=grid,
        patches=patches,
        rate=20 * ulp(0.0),
        density=6 / np.pi,
        fractions=(0.3, 0.7),
    )


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_opposite_material_errors_cannot_cancel_across_lanes(mode):
    """Each lane drifts by 20 units even though the total would close."""
    for cells in [(0, 1), (1, 0)]:
        with pytest.raises(ValueError, match="surface material"):
            _coarse_schedule(mode, cells, (4, 6), 100)
    if mode == "resolved":
        with pytest.raises(ValueError, match="surface material"):
            _coarse_schedule(mode, (0, 0), (4, 6), 100)


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_partition_checks_completed_frame_independent_of_patch_order(mode):
    """The four direct splits total 5 and 13 units in either order."""
    for units in [(4, 4, 4, 6), (6, 4, 4, 4)]:
        forcing, layout, surf = _coarse_schedule(mode, (0,) * 4, units, 1)
        assert not surf._grouped
        run = GridRun(
            forcing, layout, np.zeros((2, layout.width)), surface=surf
        )
        run.advance()
        delivered = run.budget()["state" if mode == "binned" else "airborne"]
        np.testing.assert_array_equal(
            delivered[-2:], np.array([5, 13]) * ulp(0.0)
        )


def test_partition_checks_class_total_after_local_pooling():
    """Pooling 12 units gives +0.4 and the other cell adds +0.2 units."""
    for cells in [(0, 0, 0, 1), (1, 1, 1, 0)]:
        with pytest.raises(ValueError, match="surface material"):
            _coarse_schedule("binned", cells, (4, 4, 4, 6), 1)


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_normal_release_with_coarse_trace(mode):
    """A one-spacing error in ordinary shares leaves a real trace intact."""
    q = ulp(0.0)
    forcing, layout, surf = _ceiling_schedule(
        mode,
        [0.0, 0.8],
        stock=1.0,
        rate=1.0,
        density=6 / np.pi,
        fractions=(0.3, 0.7, q),
    )
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    run.advance()
    delivered = run.budget()["state" if mode == "binned" else "airborne"]
    np.testing.assert_array_equal(delivered[-3:], [0.8 * 0.3, 0.8 * 0.7, q])


def _trace_fractions():
    """Return a normalized mixture with four minimum-unit traces."""
    q = ulp(0.0)
    # Telescoping dyadic differences leave exactly four units for the traces.
    edges = [2.0**-i for i in range(0, 1072, 52)] + [4 * q]
    return (
        tuple(a - b for a, b in zip(edges[:-1], edges[1:], strict=True))
        + (q,) * 4
    )


@pytest.mark.parametrize("part", [0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.375])
def test_pooled_trace_uses_original_patch_masses(part):
    """All cell totals round to 0.75, only some can fund two trace units."""
    q = ulp(0.0)
    spacing = ulp(0.75)
    amounts = (0.75 - spacing, part * spacing)

    def schedule(order, n):
        return _ceiling_schedule(
            "binned",
            np.arange(n + 1.0),
            rate=1.0,
            density=6 / np.pi,
            fractions=_trace_fractions(),
            patches=[
                BedPatch(str(i), 0, kg, (kg * n,)) for i, kg in enumerate(order)
            ],
        )

    for order in (amounts, amounts[::-1]):
        # The exact target for each trace in units of q is
        # n * (0.75 + (part - 1) * spacing). Equality at 1.5 is allowed.
        for n in (1, 2):
            if n == 2 and part < 1:
                with pytest.raises(ValueError, match="surface material"):
                    schedule(order, n)
                continue
            forcing, layout, surf = schedule(order, n)
            run = GridRun(
                forcing, layout, np.zeros((1, layout.width)), surface=surf
            )
            for i in range(n):
                np.testing.assert_array_equal(surf.emitted[i, :, 0], order)
                run.advance()
                np.testing.assert_array_equal(
                    run.budget()["state"][-4:], (i + 1) * q
                )


def test_interleaved_pooled_and_direct_classes():
    """Both outer classes must pool each frame, the middle must stay direct."""
    q = ulp(0.0)
    still = UniformFlow((0.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    wind = UniformFlow((1.0, 1.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(GRID, still, range(5), provenance="pooled")
    layout = InventoryLayout((), ("a", "b", "c"), ("x", "y"))
    grain = 3 * 2.0**-50
    classes = [
        DustClass(name, 1.0, rate, 1.0, mass * 6 / np.pi, (0.5, 0.5))
        for name, rate, mass in zip(
            layout.bins, (q, 2 * q, q), (1.0, grain, 1.0), strict=True
        )
    ]
    patches = [
        BedPatch(name, 0, 1.0, (4 * q, 8 * q, 4 * q)) for name in ("p", "r")
    ]
    surf = SurfaceEmission(
        forcing,
        wind,
        patches,
        classes,
        layout.materials,
        drag_coefficient=1.0,
        reference_height=0.5,
        ejection_height=0.25,
        representation="binned",
    )
    # Applying a neighbouring key to class b changes its count by one q.
    count = 2 * (2 * q / grain)
    assert count != 4 * q / grain
    expected = [2 * q, count, 2 * q, q, q, 2 * q, 2 * q, q, q]
    for i in range(4):
        np.testing.assert_array_equal(
            surf.field_increment(i, layout, 1)[0], expected
        )


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_normalized_trace_drift_is_bounded_across_frames(mode):
    """Each of four trace materials rounds 0.75 up to one minimum unit."""
    q = ulp(0.0)
    fractions = _trace_fractions()

    def schedule(n):
        return _ceiling_schedule(
            mode,
            np.arange(n + 1.0),
            stock=3.0,
            rate=0.75,
            density=6 / np.pi,
            fractions=fractions,
        )

    forcing, layout, surf = schedule(2)
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    for i in (1, 2):
        run.advance()
        delivered = run.budget()["state" if mode == "binned" else "airborne"]
        np.testing.assert_array_equal(delivered[-4:], i * q)
    for n in (3, 4):
        with pytest.raises(ValueError, match="surface material"):
            schedule(n)


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_monotone_emitted_budget_with_appended_tiny_frame(mode):
    """The tiny positive tail must not change the earlier summation rule."""
    steps = np.random.default_rng(5).uniform(0.05, 0.15, size=12)
    times = [*(-np.cumsum(steps)[::-1]), 0.0]
    histories = []
    for clock in (times, [*times, 1e-20]):
        forcing, layout, surf = _ceiling_schedule(
            mode,
            clock,
            stock=100.0,
            rate=1.0,
            density=6 / np.pi,
            speed=(2.0, 0.0, 0.0),
        )
        run = GridRun(
            forcing, layout, np.zeros((1, layout.width)), surface=surf
        )
        history = []
        for _ in forcing.frames:
            run.advance()
            history.append(run.budget()["surface_emitted_kg"][0, 0])
            assert history[-1] == fsum(surf.emitted[: run.index, 0, 0])
        histories.append(history)
    assert surf.emitted[-1, 0, 0] > 0
    assert histories[0] == histories[1][:-1]
    assert np.all(np.diff(histories[1]) >= 0)


def test_emitted_budget_retains_small_releases_after_a_large_one():
    """Each of eight tiny withdrawals adds an eighth of a spacing to 1 kg."""
    times = [-1.0, *(i * 2.0**-55 for i in range(9))]
    forcing, layout, surf = _ceiling_schedule(
        "binned", times, stock=2.0, rate=1.0, density=6 / np.pi
    )
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    for i in range(9):
        run.advance()
        assert run.budget()["surface_emitted_kg"][0, 0] == 1.0 + i * 2.0**-55


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_budget_uses_current_bed_at_every_boundary(mode, tmp_path):
    """Adding rounded final free stock and pending releases would overflow."""
    stock = float(np.finfo(float).max)
    spacing = ulp(stock)
    forcing, layout, surf = _ceiling_schedule(
        mode,
        [0.0, 1.0, 2.0],
        rate=0.75 * spacing,
        density=6 / np.pi,
    )
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    path = tmp_path / "rounded.npz"
    for i, expected in enumerate((stock, stock - spacing, stock - spacing)):
        run.checkpoint(path)
        run.restore(path)
        budget = run.budget()
        assert budget["bed_mass"][0] == expected
        assert budget["surface_bed_kg"][0, 0] == expected
        pending = (2 - i) * 0.75 * spacing if mode == "resolved" else 0
        assert budget["pending"][-1] == pending
        if i < 2:
            run.advance()


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize("side", [31, 33, 64])
def test_bed_material_rounds_once_across_patches(mode, side, tmp_path):
    """Finite class totals can still overflow or lose a spacing when added."""
    stock = float(np.finfo(float).max)
    unit = ulp(stock)
    still = UniformFlow((0.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(GRID, still, [0.0, 1.0], provenance="bed")
    wind = UniformFlow((1.0, 1.0, 0.0), 290.0, 1e5, 0.005)
    layout = InventoryLayout((), ("a", "b"), ("dry",))
    classes = [
        DustClass("a", 1.0, 33 * unit / 16, 1.0, 6 / np.pi, (1.0,)),
        DustClass("b", 1.0, 4 * unit, 1.0, 6 / np.pi, (1.0,)),
    ]
    patches = [
        BedPatch("main", 0, 1 / 8, (stock - 2 * unit, unit / 2)),
        BedPatch("left", 0, 1 / 4, (side * unit / 64, 0.0)),
        BedPatch("right", 0, 1 / 4, (side * unit / 64, 0.0)),
    ]
    for order in (patches, patches[::-1]):
        surf = SurfaceEmission(
            forcing,
            wind,
            order,
            classes,
            layout.materials,
            reference_height=0.5,
            ejection_height=0.25,
            drag_coefficient=1.0,
            representation=mode,
        )
        run = GridRun(
            forcing, layout, np.zeros((1, layout.width)), surface=surf
        )
        path = tmp_path / "aggregate.npz"
        run.checkpoint(path)
        run.restore(path)
        # The exact offset from the maximum is (side - 48) / 32 spacings.
        if side == 64:
            with pytest.raises(
                FloatingPointError, match="bed material exceeds float64"
            ):
                run.budget()
            continue
        expected = stock if side == 33 else stock - unit
        assert run.budget()["bed_mass"][0] == expected
        run.advance()
        assert run.budget()["bed_mass"][0] == stock - 2 * unit


def test_near_limit_split_includes_the_manual_bed_before_rounding():
    """Rounding the surface share first would overflow the first material."""
    stock = float(np.finfo(float).max)
    unit = ulp(stock)
    forcing, layout, surf = _ceiling_schedule(
        "resolved",
        [0.0, 1.0],
        calm=True,
        fractions=(0.5, 0.5),
        patches=[
            BedPatch("main", 0, 1.0, (stock - unit,)),
            BedPatch("side", 0, 1.0, (17 * unit / 32,)),
        ],
    )
    # Each surface share is M/2 - 15U/64. Adding M/2 + U/2 to
    # the first gives M + 17U/64, below the overflow midpoint.
    run = GridRun(
        forcing,
        layout,
        np.zeros((1, layout.width)),
        surface=surf,
        bed=[2.0**1023, 0.0],
    )
    np.testing.assert_array_equal(run.budget()["bed_mass"], [stock, stock / 2])


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize("case", ["eight", "tie", "seventeen", "implicit"])
def test_manual_reservations_near_ceiling(mode, case, tmp_path):
    """Round free stock and pending manual mass together, even on restore."""
    maximum = float(np.finfo(float).max)
    unit = ulp(maximum)
    q = ulp(0.0)
    forcing, layout, surf = _ceiling_schedule(
        mode, [0.0, 1.0, 2.0], calm=True, stock=0.0
    )
    if case == "seventeen":
        # Dropping row 1 changes which terms are added together first.
        amounts = [q] * 17
        amounts[0] = unit / 2 - 2.0**917
        amounts[8] = amounts[16] = 2.0**915
    elif case == "tie":
        # Rounded free stock + 1.5 spacings would overflow at frame zero.
        amounts = [1.5 * unit]
    else:
        amounts = [
            maximum - 2 * unit,
            1.0,
            *([33 * unit / 64] * 3),
            1.0,
            1.0,
            1.0,
        ]
        if case == "implicit":
            amounts = sorted(amounts, reverse=True)
    releases = [
        Release(
            Particle(
                str(i),
                "0",
                (0.5, 0.5, 0.5),
                0.5,
                6 / np.pi,
                1.0 if case == "seventeen" else kg,
                (kg if case == "seventeen" else 1.0,),
                0.0,
            ),
            0.0,
            int(i != 1),
        )
        for i, kg in enumerate(amounts)
    ]
    # An initially airborne record never draws on the manual bed.
    releases.append(
        Release(
            Particle(
                "air", "0", (0.5, 0.5, 0.5), 0.5, 6 / np.pi, 1.0, (unit,), 0.0
            ),
            0.0,
            -1,
        )
    )

    def fresh():
        return GridRun(
            forcing,
            layout,
            np.zeros((1, layout.width)),
            surface=surf,
            releases=releases,
            bed=None if case == "implicit" else [maximum],
        )

    path = tmp_path / "manual.npz"
    with localcontext() as ctx, np.errstate(over="raise"):
        ctx.prec = 1800
        exact = Decimal.from_float
        reserved = sum(map(exact, amounts))
        free = 0 if case == "implicit" else exact(maximum) - reserved
        run = fresh()
        for i in range(3):
            pending = sum(
                exact(m)
                for r, m in zip(releases[:-1], amounts, strict=True)
                if r.interval >= i
            )
            run.checkpoint(path)
            run = fresh()
            run.restore(path)
            result = run.budget()
            assert result["bed_mass"][0] == float(free + pending)
            assert result["pending"][-1] == float(pending)
            assert result["pending"][0] == (
                sum(r.interval >= i for r in releases)
                if case == "seventeen"
                else float(pending)
            )
            if i < 2:
                run.advance()


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_exact_bed_threshold_independent_of_order(mode):
    """The main patch can absorb every smaller patch in an ordinary sum."""
    half = 2.0**1023
    gap = 2.0**970
    for n, side in ((4, gap / 4), (3, 3 * gap / 8)):
        patches = [BedPatch("main", 0, 0.25, (half - gap,))]
        patches.extend(BedPatch(str(i), 0, 0.125, (side,)) for i in range(n))
        for order in (patches, patches[::-1]):
            forcing, layout, surf = _ceiling_schedule(
                mode, [0.0, 1.0], calm=True, patches=order
            )
            run = GridRun(
                forcing, layout, np.zeros((1, layout.width)), surface=surf
            )
            assert run.budget()["bed_mass"][0] == half


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize(
    ("mass", "count"),
    [(2.0**1023, 1), (float(np.finfo(float).max), 1), (2.0**1021, 4)],
)
def test_equivalent_manual_beds_cross_restore(mode, mass, count, tmp_path):
    """A declared bed exactly funding pending records has no free kg."""
    forcing, layout, surf = _ceiling_schedule(
        mode, [0.0, 1.0], calm=True, stock=0.0
    )
    particle = Particle(
        "manual",
        "0",
        (0.5, 0.5, 0.5),
        0.5,
        6 / np.pi,
        1.0,
        (mass / count,),
        0.0,
    )
    releases = [
        Release(replace(particle, id=str(i)), 0.0, 0) for i in range(count)
    ]
    implicit, explicit = (
        GridRun(
            forcing,
            layout,
            np.zeros((1, layout.width)),
            surface=surf,
            releases=releases,
            bed=bed,
        )
        for bed in (None, [mass])
    )
    path = tmp_path / "same-bed.npz"
    for writer, reader in ((implicit, explicit), (explicit, implicit)):
        writer.checkpoint(path)
        reader.restore(path)
        assert reader.budget()["bed_mass"][0] == mass


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_material_scale_can_cross_exact_bed_threshold(mode):
    """Each term is below the unscaled cutoff, but this material exceeds it."""
    half = 2.0**1023
    # Stay below the cutoff even if it is rounded down one extra step.
    high = half / 11 - 4 * ulp(half / 11)
    share = 1.0 + 1e-14
    stocks = [high - i * ulp(high) for i in (0, 1, 2, 3, 5, 7, 11, 13, 17, 19)]
    with localcontext() as ctx:
        ctx.prec = 500
        exact = Decimal.from_float
        expected = float(sum(map(exact, stocks)) * exact(share) + exact(high))
    assert expected > half
    for i in range(len(stocks)):
        order = stocks[i:] + stocks[:i]
        patches = [
            BedPatch(str(j), 0, 1.0, (kg,)) for j, kg in enumerate(order)
        ]
        forcing, layout, surf = _ceiling_schedule(
            mode, [0.0, 1.0], calm=True, fractions=(share,), patches=patches
        )
        run = GridRun(
            forcing,
            layout,
            np.zeros((1, layout.width)),
            surface=surf,
            bed=[high],
        )
        assert run.budget()["bed_mass"][0] == expected


def test_finite_bed_with_unrepresentable_pending_checkpoint(tmp_path):
    """Converted payloads can reach the overflow midpoint before launch."""
    maximum = float(np.finfo(float).max)
    patches = [BedPatch(name, 0, 1.0, (maximum / 2,)) for name in ("a", "b")]
    forcing, layout, surf = _ceiling_schedule(
        "resolved", [0.0, 1.0], density=18 / np.pi, patches=patches
    )
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    assert run.budget()["bed_mass"][0] == maximum
    with pytest.raises(
        FloatingPointError, match="reserved material exceeds float64"
    ):
        run.checkpoint(tmp_path / "pending.npz")


def test_manual_bed_identity_and_overflow(tmp_path):
    """Equal rounded free kg can hide different funding after restore."""
    maximum = float(np.finfo(float).max)
    unit = ulp(maximum)
    forcing, layout, surf = _ceiling_schedule(
        "resolved", [0.0, 1.0], calm=True, stock=unit / 2
    )
    particle = Particle(
        "manual", "0", (0.5, 0.5, 0.5), 0.5, 6 / np.pi, 1.0, (unit / 2,), 0.0
    )

    def fresh(kg, records):
        return GridRun(
            forcing,
            layout,
            np.zeros((1, layout.width)),
            surface=surf,
            releases=records,
            bed=[kg],
        )

    releases = [Release(particle, 0.0, 0)]
    run = fresh(maximum, releases)
    other = fresh(maximum - unit, releases)
    np.testing.assert_array_equal(run.bed_residual, other.bed_residual)
    run.advance()
    path = tmp_path / "manual.npz"
    run.checkpoint(path)
    with pytest.raises(ValueError, match="configuration"):
        other.restore(path)
    with pytest.raises(
        FloatingPointError, match="bed material exceeds float64"
    ):
        fresh(maximum, releases).budget()
    too_much = [
        Release(replace(particle, id=str(i), masses=(maximum,)), 0.0, 0)
        for i in range(2)
    ]
    with pytest.raises(
        FloatingPointError, match="reserved material exceeds float64"
    ):
        fresh(maximum, too_much)


def test_manual_bed_and_surface_reservations(tmp_path):
    """Only manual pending mass is independent of the current patch balance."""
    forcing, layout, surf = _ceiling_schedule(
        "resolved", [0.0, 1.0, 2.0], stock=3.0, rate=1.0, density=6 / np.pi
    )
    slot = surf.bind(forcing, layout)[1]
    manual = replace(slot, particle=replace(slot.particle, id="manual"))
    run = GridRun(
        forcing,
        layout,
        np.zeros((1, layout.width)),
        surface=surf,
        releases=[manual],
        bed=[5.0],
    )
    path = tmp_path / "manual.npz"
    for i, expected in enumerate((8.0, 7.0, 5.0)):
        run.checkpoint(path)
        run.restore(path)
        budget = run.budget()
        assert budget["bed_mass"][0] == expected
        assert budget["pending"][-1] == expected - 5.0
        if i < 2:
            run.advance()


def test_genuine_bed_overflow_is_visible():
    """Two independently funded beds can exceed float64 in one material."""
    forcing, layout, surf = _ceiling_schedule("resolved", [0.0, 1.0], calm=True)
    run = GridRun(
        forcing,
        layout,
        np.zeros((1, layout.width)),
        surface=surf,
        bed=[np.finfo(float).max],
    )
    with pytest.raises(
        FloatingPointError, match="bed material exceeds float64"
    ):
        run.budget()


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_trace_fraction_checked_before_rounding_ratio(mode):
    """0.75 q per slot rounds to q, then q / 0.75 also rounds to q."""
    unit = ulp(0.0)
    with pytest.raises(ValueError, match="surface material"):
        _ceiling_schedule(
            mode,
            np.arange(5.0),
            stock=3.0,
            rate=0.75,
            density=6 / np.pi,
            fractions=(1.0, unit),
        )
    forcing, layout, surf = _ceiling_schedule(
        mode,
        np.arange(5.0),
        stock=3.0,
        rate=0.75,
        density=6 / np.pi,
        fractions=(1.0, 4 * unit),
    )
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    for i in range(5):
        budget = run.budget()
        assert budget["bed_mass"][-1] == (4 - i) * 3 * unit
        assert (
            budget["state" if mode == "binned" else "airborne"][-1]
            == i * 3 * unit
        )
        if i < 4:
            run.advance()


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_count_ceiling_below_mass_ceiling(mode):
    """Two releases of 2**1023 grains cannot coexist in float64."""
    stock = 2.0**1023
    times = [0.0, 1.0, 2.0]
    with pytest.raises(ValueError, match="finite surface releases"):
        _ceiling_schedule(
            mode, times, stock=stock, rate=stock / 2, density=3 / np.pi
        )
    forcing, layout, surf = _ceiling_schedule(
        mode, times, stock=stock, rate=stock / 2, density=6 / np.pi
    )
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    for _ in forcing.frames:
        run.advance()
    assert run.budget()["state" if mode == "binned" else "airborne"][0] == stock


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_counts_share_capacity_across_patches(mode):
    """Two half patches together demand 2**1024 half-kg grains."""
    with pytest.raises(ValueError, match="finite surface releases"):
        _ceiling_schedule(
            mode,
            [0.0, 1.0, 2.0],
            rate=2.0**1022,
            density=3 / np.pi,
            patches=[BedPatch(name, 0, 0.5, (2.0**1022,)) for name in "ab"],
        )


def test_periodic_self_transfer_retains_counts():
    """A face returning to the source cell frees no count capacity."""
    grid = FlowGrid(
        (1, 1, 1), ((0.0, 1.0),) * 3, ("periodic", "periodic", *("closed",) * 4)
    )
    with pytest.raises(ValueError, match="finite surface releases"):
        _ceiling_schedule(
            "binned",
            [0.0, 1.0, 2.0],
            stock=2.0**1023,
            rate=2.0**1022,
            density=3 / np.pi,
            grid=grid,
            transport=UniformFlow((0.5, 0.0, 0.0), 290.0, 1e5, 0.005),
        )


def test_export_between_binned_releases_can_keep_count_finite():
    """Each emission adds 2**1023 grains, then half the cell leaves."""
    grid = FlowGrid(
        (1, 1, 1), ((0.0, 1.0),) * 3, ("open", "open", *("closed",) * 4)
    )
    transport = UniformFlow((0.5, 0.0, 0.0), 290.0, 1e5, 0.005)
    forcing, layout, surf = _ceiling_schedule(
        "binned",
        [0.0, 1.0, 2.0],
        stock=2.0**1023,
        rate=2.0**1022,
        density=3 / np.pi,
        grid=grid,
        transport=transport,
    )
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    for _ in forcing.frames:
        run.advance()
    assert run.budget()["state"][0] == 0.75 * 2.0**1023
    assert run.budget()["exports"][0] == 1.25 * 2.0**1023


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize("exhaust", [True, False])
def test_cannot_shorten_release_while_stock_remains(mode, exhaust):
    """Sequential addition runs out of room before the physical bed does."""
    step = 2.0**-52
    a = -3 * step
    b = a + step / 2 + 2.0**-60
    c = b + step / 2 + 2.0**-60
    times = [-2.0, a, b, c, c + (0.98 if exhaust else 0.75) * step]
    if exhaust:
        times.append(times[-1] + 0.02 * step)
    with pytest.raises(ValueError, match="finite surface releases"):
        _ceiling_schedule(mode, times)


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize("diameter", [1e-150, 1e150])
def test_only_positive_emission_requires_finite_grain_conversion(
    mode, diameter
):
    """Skip unused conversions and reject impossible payloads even under ignore."""
    with np.errstate(all="raise"):
        forcing, layout, surf = _ceiling_schedule(
            mode, [0.0, 1.0], diameter=diameter, calm=True
        )
        assert len(surf.records) == 0
        run = GridRun(
            forcing, layout, np.zeros((1, layout.width)), surface=surf
        )
        run.advance()
        assert run.budget()["bed_mass"][0] == np.finfo(float).max
    for flag in ("ignore", "raise"):
        with (
            np.errstate(all=flag),
            pytest.raises(ValueError, match="finite surface releases"),
        ):
            _ceiling_schedule(mode, [0.0, 1.0], diameter=diameter)


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_ceiling_grain_count_must_fit_across_frames(mode):
    """Each count fits for π/8 kg grains, but their sum would overflow."""
    with pytest.raises(ValueError, match="finite surface releases"):
        _ceiling_schedule(mode, [0.0, 0.5, 1.0, 1.5, 2.0], diameter=0.5)


@pytest.mark.parametrize("adjust_tail", [False, True])
def test_pending_payload_rounds_to_finite_stock(adjust_tail, tmp_path):
    """Resolve exact pending totals on both sides of the overflow midpoint."""
    if adjust_tail:
        # The original converted mass exceeds max by 17/32 of a spacing.
        clock = [
            0.0,
            *map(
                float.fromhex,
                (
                    "0x1.1656c3b49a39fp-5",
                    "0x1.fa55891b23f7bp-2",
                    "0x1.2b368892344a3p-1",
                    "0x1.790e40c16ee44p+0",
                    "0x1.aa31e7606b835p+0",
                    "0x1.c9d6879d33b1fp+0",
                    "0x1.e26a89e385712p+0",
                ),
            ),
            2.0,
        ]
    else:
        # An intermediate fsum overflow hides an excess of only 13/32.
        clock = [
            0.0,
            *map(
                float.fromhex,
                (
                    "0x1.2fda7e32b8fbfp-5",
                    "0x1.6b0095a71a38bp-2",
                    "0x1.e7f2f0a6be61bp-2",
                    "0x1.0786df9ca26b1p-1",
                    "0x1.3fda974171ac3p-1",
                    "0x1.9319fb0ed9d70p+0",
                    "0x1.a97e9a18486c3p+0",
                ),
            ),
            2.0,
        ]
    forcing, layout, surf = _ceiling_schedule("resolved", clock)
    original = _ceiling_schedule("binned", clock)[2].emitted.copy()
    if adjust_tail:
        original[-1] = np.nextafter(original[-1], 0.0)
    np.testing.assert_array_equal(surf.emitted, original)
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    stock = np.finfo(float).max
    path = tmp_path / "pending.npz"
    run.checkpoint(path)
    with np.load(path) as saved:
        assert saved["bed_mass"][0] == stock
    run.restore(path)
    assert run.budget()["pending"][-1] == stock
    for _ in forcing.frames:
        run.advance()
    assert run.budget()["airborne"][-1] == stock


@pytest.mark.parametrize("case", ["single", "pair", "tiny", "ordinary"])
def test_direct_bin_preserves_representable_patches(case):
    """Only combine patches if a direct delivery cannot represent a lane."""
    stock = float(np.finfo(float).max)
    trace = 4 * ulp(0.0)
    amounts = [0.6 * stock, 0.6 * stock]
    fractions = (0.5, 0.5, trace)
    diameter, density = 1.0, 12 / np.pi
    if case == "single":
        amounts = [stock]
        density = 18 / np.pi
    elif case == "tiny":
        amounts = [trace, *amounts]
        fractions = (0.5, 0.5)
    elif case == "ordinary":
        amounts = [1.0, 0.1]
        diameter, density = 100e-9, 1000.0
        fractions = (1 / 3, 2 / 3, 1e-290)
    forcing, layout, surf = _ceiling_schedule(
        "binned",
        [0.0, 4.0],
        rate=stock / 2,
        diameter=diameter,
        density=density,
        fractions=fractions,
        patches=[
            BedPatch(str(p), 0, 0.5, (amount,))
            for p, amount in enumerate(amounts)
        ],
    )
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    run.advance()
    grain = density * np.pi / 6 * diameter**3
    expected = np.zeros(layout.width)
    for amount in amounts:
        expected += [amount / grain, *(amount * np.array(fractions))]
    np.testing.assert_array_equal(run.budget()["state"], expected)


@pytest.mark.parametrize("large", [False, True])
def test_tiny_bin_preserves_other_cells(large):
    """Only pool the affected cell, even at opposite float64 limits."""
    unit = ulp(0.0)
    grid = FlowGrid(
        (2, 1, 1), ((0.0, 2.0), (0.0, 1.0), (0.0, 1.0)), ("closed",) * 6
    )
    still = UniformFlow((0.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(grid, still, [0.0, 2.0], provenance="two cells")
    if large:
        a = b = 0.6 * float(np.finfo(float).max)
        fractions = (0.5, 0.5)
        grain = 2.0
        tiny = 4 * unit
    else:
        a, b = 1.0, 0.1
        fractions = (1 / 3, 2 / 3)
        grain = 1.0
        tiny = 3 * unit
    dust = DustClass("dust", 1.0, 2.0**1022, 1.0, grain * 6 / np.pi, fractions)
    layout = InventoryLayout((), ("dust",), ("a", "b"))
    patches = [BedPatch("a", 1, 0.5, (a,)), BedPatch("b", 1, 0.5, (b,))]

    def advance(beds):
        surf = SurfaceEmission(
            forcing,
            UniformFlow((2.0, 0.0, 0.0), 290.0, 1e5, 0.005),
            beds,
            [dust],
            layout.materials,
            reference_height=0.5,
            ejection_height=0.25,
            drag_coefficient=1.0,
            representation="binned",
        )
        run = GridRun(
            forcing, layout, np.zeros((2, layout.width)), surface=surf
        )
        if large:
            np.testing.assert_array_equal(run.budget()["bed_mass"], [a, b])
        run.advance()
        return run.snapshot()["state"]

    normal = advance(patches)
    together = advance([BedPatch("tiny", 0, 0.5, (tiny,)), *patches])
    np.testing.assert_array_equal(together[1], normal[1])
    np.testing.assert_array_equal(
        together[0], [tiny / grain, *(tiny * np.array(fractions))]
    )


def test_resolved_closing_release_can_move_down_one_spacing():
    """Keep two prefixes unchanged when the final payload rounds too high."""
    if np.finfo(np.longdouble).nmant < 62:
        pytest.skip("requires extended precision")
    ticks = (0, 964250112079842224, 3461052887764002639, 2**62 - 512)
    times = [np.longdouble(t) / 2.0**61 for t in ticks]
    forcing, layout, surf = _ceiling_schedule("resolved", times)
    expected = [
        float((b - a) * 2**962)
        for a, b in zip(ticks[:-1], ticks[1:], strict=True)
    ]
    expected[-1] = np.nextafter(expected[-1], 0.0)
    np.testing.assert_array_equal(surf.emitted[:, 0, 0], expected)
    assert len(surf.records) == 3
    assert fsum(expected) == np.finfo(float).max
    run = GridRun(forcing, layout, np.zeros((1, layout.width)), surface=surf)
    for _ in forcing.frames:
        run.advance()
    assert run.budget()["airborne"][-1] == np.finfo(float).max
    assert run.budget()["bed_mass"][0] == 0


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_largest_prefix_independent_of_trailing_empty_frame(mode, tmp_path):
    """Pairwise summation overflows on 15 frames but fits on 16."""
    if np.finfo(np.longdouble).nmant < 62:
        pytest.skip("requires extended precision")
    ticks = [
        0,
        2708505601824500,
        89826582568167149,
        93490978276639539,
        467483539375743498,
        977621839315389857,
        1059989449966901272,
        1344516749713026395,
        1512497167443914460,
        2234164365950976414,
        2452171812982356779,
        2616443014339941537,
        3641336444061031216,
        3727859030201832016,
        3755613617500506997,
        2**62,
        2**62 + 2**20,
    ]
    times = [np.longdouble(t) / 2.0**61 for t in ticks]
    stock = float(np.finfo(float).max)
    for clock in (times[:-1], times):
        forcing, layout, surf = _ceiling_schedule(
            mode, clock, density=12.0 / np.pi
        )
        run = GridRun(
            forcing, layout, np.zeros((1, layout.width)), surface=surf
        )
        # The same 15 releases make up the entire pending bed at index zero.
        path = tmp_path / "ceiling.npz"
        run.checkpoint(path)
        with np.load(path) as saved:
            assert saved["bed_mass"][0] == (stock if mode == "resolved" else 0)
        run.restore(path)
        for i in range(len(clock)):
            budget = run.budget()
            assert budget["surface_emitted_kg"][0, 0] == fsum(
                surf.emitted[:i, 0, 0]
            )
            if i >= 15:
                assert budget["surface_emitted_kg"][0, 0] == stock
                assert (
                    budget["state" if mode == "binned" else "airborne"][-1]
                    == stock
                )
                assert budget["bed_mass"][0] == 0
            if i < len(forcing.frames):
                run.advance()


def test_largest_bed_rejects_overflow_after_grain_conversion():
    """Rounding kg through grain count can overflow a finite release sum."""
    _, _, surf = _largest_bed("binned", 1 / 3)
    assert fsum(surf.emitted.ravel()) == np.finfo(float).max
    with pytest.raises(ValueError, match="finite surface releases"):
        _largest_bed("resolved", 1 / 3)


def test_shear_tangent_at_midpoint():
    """The wind norm touches threshold once, with positive flux on both sides."""
    forcing, flow = setup([-1.0, 1.0], [0.0, 1.0], north=1.0)
    coarse, _ = setup([0.0, 0.0], [0.0, 1.0])
    for history in (forcing, coarse):
        surf = source(history, flow, "binned")
        np.testing.assert_allclose(surf.emitted.sum(axis=0), 2.0 / 3.0)


@pytest.mark.parametrize("start", [None, 1.5])
def test_later_clock_does_not_reopen_an_exhausted_bed(start, tmp_path):
    """At 3 kg/s the first float64 interval debits exactly 1 kg."""
    flow = UniformFlow((2.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    patch = BedPatch("bed", 0, 1.0, (1.0, 0.0), start_threshold=start)
    identities = set()
    for last in (1.0, np.longdouble(1), np.longdouble(1) + 2.0**-60):
        forcing = GridReplay.record(
            GRID, flow, [0.0, 1 / 3, 0.5, last], provenance="steady"
        )
        surf = source(forcing, flow, "resolved", patches=[patch])
        np.testing.assert_array_equal(surf.emitted[:, 0, 0], [1, 0, 0])
        np.testing.assert_array_equal(surf.remaining[:, 0, 0], [1, 0, 0, 0])
        np.testing.assert_array_equal(surf.records, [[0, 0, 0]])
        if start is not None:
            np.testing.assert_array_equal(surf.moving, True)
        path = tmp_path / "forcing.npz"
        forcing.save(path)
        loaded = GridReplay.load(path)
        rebuilt = source(loaded, flow, "resolved", patches=[patch], capacity=1)
        assert rebuilt.identity == surf.identity
        identities.add(surf.identity)
    if np.finfo(np.longdouble).nmant >= 60:
        assert len(identities) == 3


def test_extended_frame_keeps_a_real_second_release():
    """A wide start leaves 2⁻⁵⁴ kg, which needs its own slot."""
    if np.finfo(np.longdouble).nmant < 60:
        pytest.skip("requires extended precision")
    flow = UniformFlow((2.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    patch = BedPatch("bed", 0, 1.0, (4.0, 0.0))
    forcing = GridReplay.record(
        GRID, flow, [-1.0, 0.0, 1 / 3, 0.5], provenance="steady"
    )
    # The same zero is float64 on the left and longdouble on the right.
    first, second, third = forcing.frames
    wide = GridReplay(
        GRID, [first, replace(second, start=np.longdouble(0)), third], "wide"
    )
    assert wide.identity != forcing.identity
    # Reversing the precision change must leave the second debit in float64.
    narrow = GridReplay(
        GRID, [replace(first, end=np.longdouble(0)), second, third], "narrow"
    )
    plain = source(narrow, flow, "resolved", patches=[patch], capacity=2)
    np.testing.assert_array_equal(plain.remaining[:, 0, 0], [4, 1, 0, 0])
    surf = source(wide, flow, "resolved", patches=[patch], capacity=3)
    assert surf.remaining[2, 0, 0] == surf.emitted[2, 0, 0] == 2.0**-54
    np.testing.assert_array_equal(surf.records[:, 0], [0, 1, 2])
    with pytest.raises(ValueError, match="capacity"):
        source(wide, flow, "resolved", patches=[patch], capacity=2)


@pytest.mark.parametrize("start", [None, 1.5])
@pytest.mark.parametrize("wide_end", [False, True])
def test_sounding_split_keeps_frame_precision(start, wide_end):
    """A redundant sounding must not narrow either part of a wide frame."""
    if np.finfo(np.longdouble).nmant < 60:
        pytest.skip("requires extended precision")
    flow = UniformFlow((2.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    if wide_end:
        times = [0.0, np.longdouble(1 / 3) + 2.0**-60, 0.5]
        knot, stock, residual = 1 / 3, 1.0, 2.0**-54 - 3 * 2.0**-60
    else:
        times = [np.longdouble(-1), 1 / 3, 0.5]
        knot, stock, residual = 0.0, 4.0, 2.0**-54
    patch = BedPatch("bed", 0, 1.0, (stock, 0.0), start_threshold=start)
    forcing = GridReplay.record(GRID, flow, times, provenance="steady")
    _, split = setup([2, 2, 2], [-1, knot, 1])
    for wind in (flow, split):
        surf = source(forcing, wind, "resolved", patches=[patch])
        assert surf.remaining[1, 0, 0] == surf.emitted[1, 0, 0] == residual
        with pytest.raises(ValueError, match="capacity"):
            source(forcing, wind, "resolved", patches=[patch], capacity=1)


@pytest.mark.parametrize("wide_first", [False, True])
@pytest.mark.parametrize("sampled_motion", [False, True])
def test_shared_wind_uses_each_frames_clock(
    wide_first, sampled_motion, tmp_path
):
    """Both frames must agree with their isolated wind samples at 1/3 s."""
    if np.finfo(np.longdouble).nmant < 62:
        pytest.skip("requires extended precision")
    _, flow = setup([2, 4], [0, 1])
    narrow = np.float64(1 / 3)
    wide = np.longdouble(narrow)
    left, right = (wide, narrow) if wide_first else (narrow, wide)
    first = GridReplay.record(GRID, flow, [0, left], provenance="first")
    last = GridReplay.record(
        GRID, flow, [right, wide + 2.0**-62], provenance="last"
    )
    both = GridReplay(GRID, first.frames + last.frames, "joined")
    threshold = float.fromhex("0x1.5555555555555p+1")
    patch = BedPatch(
        "bed",
        0,
        1.0,
        (1.0,),
        start_threshold=threshold if sampled_motion else None,
    )
    wind = (
        SimpleNamespace(reference_air=flow.reference_air)
        if sampled_motion
        else flow
    )

    def schedule(forcing, capacity=None):
        return SurfaceEmission(
            forcing,
            wind,
            [patch],
            [replace(CLASSES[0], threshold=threshold)],
            LAYOUT.materials,
            reference_height=0.5,
            ejection_height=0.25,
            drag_coefficient=1.0,
            representation="resolved",
            capacity=capacity,
        )

    prefix, suffix = schedule(first), schedule(last)
    expected = np.concatenate([prefix.emitted, suffix.emitted])
    # Only the narrow sample rises above the threshold.
    active = 1 if wide_first else 0
    assert expected[active, 0, 0] > 0
    assert expected[1 - active, 0, 0] == 0
    surf = schedule(both)
    np.testing.assert_array_equal(surf.emitted, expected)
    np.testing.assert_array_equal(surf.records, [[active, 0, 0]])
    np.testing.assert_array_equal(
        surf.friction_velocity[:2], prefix.friction_velocity
    )
    path = tmp_path / "joined.npz"
    both.save(path)
    assert schedule(GridReplay.load(path), capacity=1).identity == surf.identity


@pytest.mark.parametrize("wide_index", [0, 2])
def test_motion_uses_original_sounding_clock(wide_index, tmp_path):
    """A replay endpoint cannot replace a coincident bracketing sounding."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("requires extended precision")

    class TypedSounding(ChangingSoundingFlow):
        def reference_air(self, grid, coord, time, device):
            air = super().reference_air(grid, coord, time, device)
            return air.astype(
                np.float64 if isinstance(time, np.longdouble) else np.float32
            )

    _, constant = setup([1.0 + 2.0**-26] * 2, [0.0, 1.0])
    wind = TypedSounding(constant.sequence)
    patches = [
        BedPatch("sand", 0, 1.0, (4.0,), start_threshold=1.0),
        BedPatch("dust", 0, 1.0, (4.0,)),
    ]

    def schedule(forcing, capacity=None):
        return SurfaceEmission(
            forcing,
            wind,
            patches,
            [replace(CLASSES[0], coefficient=2.0**26)],
            LAYOUT.materials,
            reference_height=0.5,
            ejection_height=0.25,
            drag_coefficient=1.0,
            representation="resolved",
            capacity=capacity,
        )

    times = [0.0, 0.5, 1.0]
    calm = UniformFlow((0.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    plain = GridReplay.record(GRID, calm, times, provenance="plain")
    baseline = schedule(plain, capacity=0)
    times[wide_index] = np.longdouble(times[wide_index])
    mixed = GridReplay.record(GRID, calm, times, provenance="mixed")
    surf = schedule(mixed)
    # Both sounding records sample 1 m/s. Only the memoryless patch uses
    # the above-threshold replay sample, on the adjacent half-second ramp.
    np.testing.assert_array_equal(surf.moving, baseline.moving)
    np.testing.assert_array_equal(surf.remaining[:, 0], 4.0)
    np.testing.assert_array_equal(surf.emitted[:, 0], 0.0)
    speeds = np.ones(3)
    speeds[wide_index] += 2.0**-26
    np.testing.assert_array_equal(surf.friction_velocity[:, 0], speeds)
    active = wide_index // 2
    np.testing.assert_array_equal(surf.records, [[active, 1, 0]])
    np.testing.assert_allclose(
        surf.emitted[active, 1, 0], 0.5 * (1 + 2.0**-26 / 3), rtol=1e-15, atol=0
    )
    path = tmp_path / "sounding.npz"
    mixed.save(path)
    assert schedule(GridReplay.load(path), capacity=1).identity == surf.identity


@pytest.mark.parametrize(
    ("dtype", "east", "north", "kg"),
    [
        (np.float16, 300.0, 0.0, 4.0),
        (np.float16, 200.0, 200.0, 4.0),
        (np.float16, 2.0**-20, 0.0, 0.0),
        (np.float32, 2.0**-80, 0.0, 0.0),
        (np.float16, 1.0, 1.0, 0.0),
    ],
)
def test_narrow_wind_diagnostic_preserves_speed(dtype, east, north, kg):
    """Keep a representable speed even when its square overflows or vanishes."""

    class NarrowWind(SpatialFlow):
        def sample(self, xyz, time, *, device="cpu"):
            row = np.array(
                [east, north, 0.0, 290.0, 5e4, 0.005],
                dtype=dtype if time == 0 else np.float64,
            )
            return np.tile(row, (len(xyz), 1))

    flow = NarrowWind()
    forcing = GridReplay.record(GRID, flow, [0.0, 1.0], provenance="mixed")
    surf = SurfaceEmission(
        forcing,
        flow,
        [BedPatch("bed", 0, 1.0, (4.0,))],
        [CLASSES[0]],
        LAYOUT.materials,
        reference_height=1.0,
        ejection_height=0.25,
        drag_coefficient=1e-4,
        representation="resolved",
        capacity=1,
    )
    speed = np.hypot(east, north)
    # An ordinary float16 norm keeps its original rounding.
    first = float(dtype(speed)) if east == 1.0 else speed
    np.testing.assert_array_equal(
        surf.friction_velocity[:, 0], [0.01 * first, 0.01 * speed]
    )
    np.testing.assert_array_equal(surf.emitted, kg)


@pytest.mark.parametrize(
    (
        "dtype",
        "left",
        "right",
        "drag",
        "threshold",
        "coefficient",
        "first",
        "second",
    ),
    [
        (np.float16, 300.0, 300.0, 1e-4, 1.0, 1 / 8, 1.0, 1.0),
        (np.float16, 32768.0, -32768.0, 2.0**-28, 1.0, 1 / 8, 1 / 12, 3 / 8),
        (np.float16, 128.0, -128.0, 2.0**-12, 1.0, 1 / 8, 1 / 12, 3 / 8),
        (np.float16, 2.0**-20, 2.0**-20, 1.0, 2.0**-21, 1 / 8, 3 / 8, 3 / 8),
        (np.float32, 0.0, 2.0**-80, 1.0, 2.0**-81, 1 / 8, 1 / 12, 3 / 8),
        # A subnormal squared speed loses the north component before
        # drag scales it. Only that component contributes to the release.
        (
            np.float16,
            (2.0**-12, 2.0**-24),
            (2.0**-12, 2.0**-24),
            2.0**12,
            2.0**-6,
            2.0**24,
            1.0,
            1.0,
        ),
        # Only the squared change is subnormal. Mean excess over the ramp
        # is the eastward change plus one third of the squared change.
        (
            np.float16,
            1.0,
            (1 + 2.0**-10, 2.0**-24),
            1.0,
            1.0,
            1.0,
            2.0**-10 + (2.0**-20 + 2.0**-48) / 3,
            2.0**-9 + 2.0**-20 + 2.0**-48,
        ),
        # Only the mixed dot product is subnormal. Integrate the square
        # of the north wind, (2^-12 + t/8)^2, over one second.
        (
            np.float16,
            (1.0, 2.0**-12),
            (1.0, 2.0**-12 + 1 / 8),
            4.0,
            2.0,
            1.0,
            2.0**-24 + 2.0**-15 + 1 / 192,
            (2.0**-12 + 1 / 8) ** 2,
        ),
        # The dot is 2⁻⁵⁴. With threshold one step below 2, the
        # normalized excess ends at about 2⁻⁵² with unit slope.
        # The integral is about 2⁻¹⁰⁵, requiring a slot before the hold.
        (
            np.float32,
            (1.0, 1.0),
            (2.0, 2.0**-54),
            1.0,
            2.0 - 2.0**-52,
            2.0**105,
            1.0,
            3.0,
        ),
        # An exactly perpendicular change keeps ordinary float16 rounding.
        (
            np.float16,
            1.0,
            (1.0, 1.0),
            1.0,
            1.0,
            1.0,
            float(np.float16(1 / 3)),
            1.0,
        ),
        (
            np.float16,
            1.0,
            2.0,
            1.0,
            1.0,
            1 / 8,
            float(np.float16(4 / 3)) / 8,
            3 / 8,
        ),
        # Preserve the float16 result even when a small tail correction
        # underflows after the shear polynomial is already formed.
        (
            np.float16,
            2.0,
            -513 / 512,
            1.0,
            1.0,
            1 / 8,
            909 / 16384,
            1025 / 2**21,
        ),
        # The drag scalar can round to zero or up to the first subnormal.
        (np.float16, 64.0, 64.0, 2.0**-25, 2.0**-7, 1.0, 1.0, 1.0),
        (np.float16, 100.0, 100.0, 5e-8, 0.023, 1 / 8, 0.0, 0.0),
        (np.float32, 1e18, 1e18, 1e-46, 1e-6, 1 / 8, 4.0, 0.0),
        # Squared speed is exact, but squared threshold is subnormal.
        # The speed ratio is 16/3, so the release is (256/9 - 1)/32.
        (
            np.float16,
            2.0**-10,
            2.0**-10,
            1.0,
            3 * 2.0**-14,
            1 / 32,
            247 / 288,
            247 / 288,
        ),
        (
            np.float32,
            2.0**-74,
            2.0**-74,
            1.0,
            0.87 * 2.0**-74,
            1.0,
            1 / 0.87**2 - 1,
            1 / 0.87**2 - 1,
        ),
    ],
)
def test_narrow_frame_shear_range(
    dtype, left, right, drag, threshold, coefficient, first, second
):
    """Preserve narrow rounding unless wind differences or products lose range.

    At unit area and unit duration, for a normalized ramp from 0
    to 2 or a reversal from 2 to -2, the mean positive excess is 2/3.
    A 1 to 2 ramp has mean 4/3 and retains the ordinary float16 result.
    """

    class NarrowFrame(SpatialFlow):
        def sample(self, xyz, time, *, device="cpu"):
            wind = left if time == 0 else right
            if np.isscalar(wind):
                wind = (wind, 0.0)
            row = np.array(
                [*wind, 0, 290, 5e4, 0.005],
                dtype=dtype if time <= 1 else np.float64,
            )
            return np.tile(row, (len(xyz), 1))

    wind = NarrowFrame()
    dust = replace(CLASSES[0], threshold=threshold, coefficient=coefficient)

    def schedule(times, capacity):
        forcing = GridReplay.record(GRID, wind, times, provenance="narrow")
        return SurfaceEmission(
            forcing,
            wind,
            [BedPatch("bed", 0, 1.0, (4.0,))],
            [dust],
            LAYOUT.materials,
            reference_height=1.0,
            ejection_height=0.25,
            drag_coefficient=drag,
            representation="resolved",
            capacity=capacity,
        )

    times = [0.0, 1.0, np.longdouble(2)]
    frames = np.flatnonzero([first, second])
    with np.errstate(under="ignore"):
        prefix = schedule(times[:2], 1)
        surf = schedule(times, len(frames))
    with np.errstate(under="raise"):
        assert schedule(times, len(frames)).identity == surf.identity
    np.testing.assert_array_equal(surf.emitted[:1], prefix.emitted)
    np.testing.assert_allclose(
        surf.emitted[:, 0, 0], [first, second], rtol=1e-15, atol=0
    )
    np.testing.assert_allclose(
        surf.remaining[:, 0, 0],
        [4, 4 - first, 4 - first - second],
        rtol=1e-15,
        atol=0,
    )
    np.testing.assert_array_equal(surf.records[:, 0], frames)
    if len(frames):
        with pytest.raises(ValueError, match="capacity"):
            schedule(times, len(frames) - 1)


@pytest.mark.parametrize(
    ("dtype", "east", "north", "coefficient"),
    [
        (np.float16, 1.0, 2.0**-12, 1.0),
        (np.float16, 1.0, 2.0**-12, 3.0 * 2**24),
        # The raw integral is normal. Only the final division underflows.
        (np.float16, 128.0, 2.0**-6, 1.0),
        (np.float32, 2.0, 2.0**-74, 1.0),
    ],
)
def test_narrow_tangent_release(dtype, east, north, coefficient):
    """The tangent's excess is (north * t / east)² throughout frame one."""

    class TangentWind(SpatialFlow):
        def sample(self, xyz, time, *, device="cpu"):
            u = 3.0 if east == 2 and time > 1 else east
            row = np.array(
                [u, north if time > 0 else 0, 0, 290, 5e4, 0.005],
                dtype=dtype if time <= 1 else np.float64,
            )
            return np.tile(row, (len(xyz), 1))

    flow = TangentWind()
    forcing = GridReplay.record(
        GRID, flow, [0.0, 1.0, np.longdouble(2)], provenance="tangent"
    )
    dust = replace(CLASSES[0], threshold=east, coefficient=coefficient)

    def schedule(capacity):
        return SurfaceEmission(
            forcing,
            flow,
            [BedPatch("bed", 0, 1.0, (4.0,))],
            [dust],
            LAYOUT.materials,
            reference_height=1.0,
            ejection_height=0.25,
            drag_coefficient=1.0,
            representation="resolved",
            capacity=capacity,
        )

    first = coefficient * (north / east) ** 2 / 3
    # Frame two has a steady wind or an eastward ramp from 2 to 3 m/s.
    second = 7 / 12 if east == 2 else coefficient * (north / east) ** 2
    for policy in ("ignore", "raise"):
        with np.errstate(under=policy):
            surf = schedule(2)
            np.testing.assert_allclose(
                surf.emitted[:, 0, 0], [first, second], rtol=1e-15, atol=0
            )
            np.testing.assert_array_equal(
                surf.remaining[:, 0, 0], [4, 4 - first, 4 - first - second]
            )
            np.testing.assert_array_equal(surf.records[:, 0], [0, 1])
            with pytest.raises(ValueError, match="capacity"):
                schedule(1)


def _single_narrow_frame(left, right, cd, stop, capacity, coefficient=1.0):
    """Integrate one second of float32 wind over a square metre."""

    class Wind(SpatialFlow):
        def sample(self, xyz, time, *, device="cpu"):
            u = left if time == 0 else right
            row = np.array([*u, 0, 290, 1e5, 0.005], dtype=np.float32)
            return np.tile(row, (len(xyz), 1))

    wind = Wind()
    return SurfaceEmission(
        GridReplay.record(GRID, wind, [0.0, 1.0], provenance="range"),
        wind,
        [BedPatch("bed", 0, 1.0, (4.0,))],
        [replace(CLASSES[0], threshold=stop, coefficient=coefficient)],
        LAYOUT.materials,
        reference_height=1.0,
        ejection_height=0.25,
        drag_coefficient=cd,
        representation="resolved",
        capacity=capacity,
    )


def test_narrow_contact_probes_preserve_caller_error_policy():
    """Only the endpoint check needs the tiny final squared wind."""
    high, low = (2.0**127, 0), (2.0**-149, 0)
    drag, threshold = 1.1 * 2.0**-759, 2.0**-254

    # Positive part of 8.8 (1-t)² - 1 to float64 accuracy.
    kg = 8.8 / 3 - 1 + 2 / (3 * np.sqrt(8.8))
    for policy in ("ignore", "raise", "warn"):
        with np.errstate(under=policy):
            surf = _single_narrow_frame(high, low, drag, threshold, 1)
            np.testing.assert_allclose(surf.emitted, kg, rtol=1e-15, atol=0)
            with pytest.raises(ValueError, match="capacity"):
                _single_narrow_frame(high, low, drag, threshold, 0)
            # With the tiny wind first, the other endpoint is at contact.
            contact = _single_narrow_frame(
                low, high, (1.1 * 2.0**-380) ** 2, 1.1 * 2.0**-253, 0
            )
            np.testing.assert_array_equal(contact.emitted, 0)
            assert np.geterr()["under"] == policy

    # Without contact the tiny starting shear enters the quadratic itself.
    with (
        np.errstate(under="raise"),
        pytest.raises(FloatingPointError, match="underflow"),
    ):
        _single_narrow_frame(low, high, drag, threshold, 1)


@pytest.mark.parametrize(
    ("x", "y", "cd", "threshold", "coefficient", "kg"),
    [
        # Computed shear rounds one float64 step below threshold².
        (
            float.fromhex("0x1.018p-70"),
            float.fromhex("0x1.6a09e4p-97"),
            float.fromhex("0x1.fa0d6532457e6p+99"),
            2.0**-20,
            float.fromhex("0x1.188dc09bb3d5ep+54"),
            1,
        ),
        # Opposite error: the true excess is negative.
        (
            float.fromhex("0x1.1912cep-70"),
            float.fromhex("0x1.7ae606p-97"),
            float.fromhex("0x1.918004995ffbap+100"),
            1.375 * 2.0**-20,
            2.0**52,
            0,
        ),
        # Float64 loses the low bits of these integer thresholds and drags.
        (2.0**-70, 2.0**-97, 2.0**250, 2**55 + 3, 2.0**54, 0),
        (2.0**-70, 0.0, 2.0**250, 2**55 - 1, 2.0**54, 1),
        (2.0**-70, 0.0, 2**60 + 1, 2.0**-40, 2.0**60, 1),
        (2.0**-70, 2.0**-101, 2**60 - 1, 2.0**-40, 2.0**60, 0),
    ],
)
def test_narrow_retry_checks_both_sides_of_contact(
    x, y, cd, threshold, coefficient, kg
):
    """Check release against the exact binary inputs at constant wind."""
    with localcontext() as context:
        context.prec = 100
        shear = Decimal(cd) * (Decimal(x) ** 2 + Decimal(y) ** 2)
        excess = shear / Decimal(threshold) ** 2 - 1
        assert float(max(0, excess) * Decimal(coefficient)) == kg
    wind = (x, y)
    slots = int(kg > 0)
    surf = _single_narrow_frame(wind, wind, cd, threshold, slots, coefficient)
    np.testing.assert_array_equal(surf.emitted, kg)
    np.testing.assert_array_equal(surf.remaining[:, 0, 0], [4, 4 - kg])
    assert len(surf.records) == slots
    if slots:
        with pytest.raises(ValueError, match="capacity"):
            _single_narrow_frame(wind, wind, cd, threshold, 0, coefficient)


def test_narrow_retry_retains_excess_below_float64_resolution():
    """Drag times east² equals the threshold². North² gives 1 kg/s."""

    class SmallWind(SpatialFlow):
        def sample(self, xyz, time, *, device="cpu"):
            row = np.array(
                [2.0**-70, 2.0**-100, 0, 290, 1e5, 0.005],
                dtype=np.float32 if time <= 1 else np.longdouble,
            )
            return np.tile(row, (len(xyz), 1))

    flow = SmallWind()
    dust = replace(CLASSES[0], threshold=2.0**-20, coefficient=2.0**60)

    def schedule(times, capacity):
        return SurfaceEmission(
            GridReplay.record(GRID, flow, times, provenance="small"),
            flow,
            [BedPatch("bed", 0, 1.0, (4.0,))],
            [dust],
            LAYOUT.materials,
            reference_height=1.0,
            ejection_height=0.25,
            drag_coefficient=2.0**100,
            representation="resolved",
            capacity=capacity,
        )

    times = [0.0, 1.0, np.longdouble(2)]
    for policy in ("ignore", "raise"):
        with np.errstate(under=policy):
            np.testing.assert_array_equal(schedule(times[:2], 1).emitted, 1)
            if np.finfo(np.longdouble).nmant >= 60:
                surf = schedule(times, 2)
                np.testing.assert_array_equal(surf.emitted, 1)
                np.testing.assert_array_equal(
                    surf.remaining[:, 0, 0], [4, 3, 2]
                )
                np.testing.assert_array_equal(surf.records[:, 0], [0, 1])
                with pytest.raises(ValueError, match="capacity"):
                    schedule(times, 1)


def test_float32_turn_lost_in_float64_subtraction():
    """The exact dot is 2⁻⁵⁴ even though both float32 and float64 give zero."""
    # Normalized excess at t=1 is 2⁻¹¹⁰ with unit slope to float64
    # accuracy. The tiny triangular tail integrates to 2⁻²²¹.
    surf = _single_narrow_frame(
        (1.0, 1.0), (2.0, 2.0**-54), 1.0, 2.0, 1, 2.0**221
    )
    np.testing.assert_array_equal(surf.emitted, 1.0)
    np.testing.assert_array_equal(surf.remaining[:, 0, 0], [4, 3])
    assert len(surf.records) == 1


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize(
    "dtype, left, right, drag, threshold, coefficient, expected",
    [
        # The change is 3 * (1537, -1025) / 4096 before subtraction rounds.
        (
            np.float16,
            (1025 / 4096, 1537 / 4096),
            (5636 / 4096, -1538 / 4096),
            4.0,
            0.5,
            1 / 16,
            [0.751953125, 1.97265625],
        ),
        # Exact dot terms cancel, but float64 subtraction leaves 2⁻⁹⁰.
        (
            np.float32,
            (3 * 2.0**-45, 9 * 2.0**-21),
            (216.0, 2.0**-69),
            1.0,
            100.0,
            1.0,
            [0.8638418912887573, 3.1361581087112427],
        ),
    ],
)
def test_perpendicular_change_keeps_checkpoint_rounding(
    mode, dtype, left, right, drag, threshold, coefficient, expected, tmp_path
):
    """A true perpendicular change preserves the legacy release history."""

    class TurningWind(SpatialFlow):
        def sample(self, xyz, time, *, device="cpu"):
            u = left if time == 0 else right
            row = np.array([*u, 0, 290, 5e4, 0.005], dtype=dtype)
            return np.tile(row, (len(xyz), 1))

    flow = TurningWind()
    forcing = GridReplay.record(GRID, flow, [0.0, 1.0, 2.0], provenance="turn")
    dust = replace(CLASSES[0], threshold=threshold, coefficient=coefficient)

    def fresh():
        surf = SurfaceEmission(
            forcing,
            flow,
            [BedPatch("bed", 0, 1.0, (4.0,))],
            [dust],
            LAYOUT.materials,
            reference_height=1.0,
            ejection_height=0.25,
            drag_coefficient=drag,
            representation=mode,
        )
        np.testing.assert_array_equal(surf.emitted[:, 0, 0], expected)
        return GridRun(
            forcing, LAYOUT, np.zeros((1, LAYOUT.width)), surface=surf
        )

    run = fresh()
    run.advance()
    path = tmp_path / "turn.npz"
    run.checkpoint(path)
    clone = fresh()
    clone.restore(path)
    run.advance()
    clone.advance()
    for key, value in run.snapshot().items():
        np.testing.assert_array_equal(value, clone.snapshot()[key])


def test_reused_wind_buffer_does_not_overwrite_a_completed_frame():
    """A provider can reuse one array across all calls, including a new start."""

    class BorrowedWind:
        def reference_air(self, grid, coord, time, device):
            self.buffer[:, 0] = 2 - 2 * min(time, 0.5)
            return self.buffer

    flow = BorrowedWind()
    flow.buffer = np.zeros((1, 6))
    calm = UniformFlow((0.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    first = GridReplay.record(
        GRID, calm, [0, np.longdouble(0.5)], provenance="first"
    )
    last = GridReplay.record(
        GRID, calm, [0.5, np.longdouble(1)], provenance="last"
    )
    both = GridReplay(GRID, first.frames + last.frames, "joined")
    patches = [BedPatch("bed", 0, 1.0, (1.0, 0.0))]
    surf = source(both, flow, "resolved", patches=patches, capacity=1)
    np.testing.assert_array_equal(surf.friction_velocity[:, 0], [2, 1, 1])
    np.testing.assert_allclose(
        surf.emitted[:, 0, 0], [2 / 3, 0], rtol=1e-15, atol=0
    )
    np.testing.assert_array_equal(surf.records, [[0, 0, 0]])
    with pytest.raises(ValueError, match="capacity"):
        source(both, flow, "resolved", patches=patches, capacity=0)


class _ClockWind(SpatialFlow):
    """Return horizontal components at the sampling clock's precision."""

    velocity = (1.0, 2.0**-31)

    def sample(self, xyz, time, *, device="cpu"):
        row = np.array(
            [*self.velocity, 0, 290, 1e5, 0.005], dtype=np.asarray(time).dtype
        )
        return np.tile(row, (len(xyz), 1))


@pytest.mark.parametrize("motion", [False, True])
@pytest.mark.parametrize("wide_end", [False, True])
def test_wind_precision_is_local_to_the_frame(wide_end, motion, tmp_path):
    """Wind squared is 1 + 2⁻⁶², resolvable in wide or exact arithmetic."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("requires extended precision")
    flow = _ClockWind()
    end = np.longdouble(0) if wide_end else 0.0
    first = GridReplay.record(GRID, flow, [-0.25, end], provenance="first")
    last = GridReplay.record(
        GRID, flow, [0.0, np.longdouble(0.25)], provenance="last"
    )
    both = GridReplay(GRID, first.frames + last.frames, "joined")
    patch = BedPatch(
        "bed", 0, 1.0, (1.0, 0.0), start_threshold=1.0 if motion else None
    )

    def schedule(forcing, capacity=None):
        return source(
            forcing, flow, "resolved", patches=[patch], capacity=capacity
        )

    prefix, suffix, joined = map(schedule, (first, last, both))
    expected = [2.0**-64 if wide_end or motion else 0, 2.0**-64]
    np.testing.assert_array_equal(joined.emitted[:, 0, 0], expected)
    np.testing.assert_array_equal(
        joined.emitted, np.concatenate([prefix.emitted, suffix.emitted])
    )
    np.testing.assert_array_equal(
        joined.friction_velocity[:2], prefix.friction_velocity
    )
    if motion:
        np.testing.assert_array_equal(joined.moving, True)
    slots = int(np.count_nonzero(expected))
    assert len(joined.records) == slots
    with pytest.raises(ValueError, match="capacity"):
        schedule(both, slots - 1)
    path = tmp_path / "sample.npz"
    both.save(path)
    assert schedule(GridReplay.load(path), slots).identity == joined.identity


def test_motion_preserves_extended_wind_components():
    """A sampled speed above stop can round to stop in float64."""
    if np.finfo(np.longdouble).nmant < 60:
        pytest.skip("requires extended precision")
    flow = _ClockWind()
    flow.velocity = (np.longdouble(1) + 2.0**-60, 0.0)
    forcing = GridReplay.record(
        GRID, flow, [np.longdouble(0), np.longdouble(0.25)], provenance="wide"
    )
    patch = BedPatch("bed", 0, 1.0, (1.0, 0.0), start_threshold=1.0)
    surf = source(forcing, flow, "resolved", patches=[patch])
    np.testing.assert_array_equal(surf.moving, True)
    assert surf.emitted[0, 0, 0] == 2.0**-61


def test_sub_float64_wind_interval():
    """A 2⁻⁶⁰ s interval over 2 m² supplies 6 × 2⁻⁶⁰ kg per class."""
    dt = 2.0**-60
    end = np.longdouble(1) + dt
    if end == 1:
        pytest.skip("requires extended precision")
    flow = UniformFlow((2.0, 0.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(GRID, flow, [1.0, end], provenance="short")
    surf = source(forcing, flow, "binned")
    np.testing.assert_array_equal(surf.wind_times, [1.0, end])
    np.testing.assert_array_equal(surf.emitted[0, 0], [6 * dt, 6 * dt])


def test_later_clock_preserves_interpolated_wind_and_interior_knot():
    """Keep the float64 ramp sample at 1/3 s and the split at 1 s."""
    _, flow = setup([2, 4, 2], [0, 1, 2])
    schedules = []
    for last in (2.0, np.longdouble(2)):
        forcing, _ = setup([0] * 4, [0.0, 1 / 3, 1.5, last])
        schedules.append(source(forcing, flow, "binned"))
    plain, mixed = schedules
    np.testing.assert_array_equal(mixed.wind_times, [0, 1 / 3, 1, 1.5, 2])
    np.testing.assert_array_equal(
        mixed.friction_velocity, plain.friction_velocity
    )
    np.testing.assert_array_equal(mixed.emitted[:2], plain.emitted[:2])
    np.testing.assert_array_equal(mixed.remaining[:3], plain.remaining[:3])


def test_extended_wind_knots_bind_surface_restart(tmp_path, monkeypatch):
    """Ignore x87 padding but retain interior sounding times in the key."""
    if (
        not np.little_endian
        or np.finfo(np.longdouble).nmant != 63
        or np.dtype(np.longdouble).itemsize <= 10
    ):
        pytest.skip("requires padded little-endian x87 timestamps")
    forcing, _ = setup([0, 0], np.array([0, 2], dtype=np.longdouble))
    _, flow = setup([0, 0, 0], [0, 1, 2])
    _, shifted = setup([0, 0, 0], [0, 0.5, 2])
    sample = SurfaceEmission._sample_and_integrate

    def padded(self, *args):
        sample(self, *args)
        for values in (self.wind_times, self.friction_velocity):
            if values.dtype == np.longdouble:
                raw = values.view(np.uint8).reshape(values.size, -1)
                raw[:, 10:] = padding

    monkeypatch.setattr(SurfaceEmission, "_sample_and_integrate", padded)
    padding = 0
    original = source(forcing, flow, "binned")
    wide = source(forcing, _ClockWind(), "binned")
    assert original.identity != source(forcing, shifted, "binned").identity
    initial = np.zeros((1, LAYOUT.width))
    run = GridRun(forcing, LAYOUT, initial, surface=original)
    run.advance()
    path = tmp_path / "forcing.npz"
    checkpoint = tmp_path / "step.npz"
    forcing.save(path)
    run.checkpoint(checkpoint)
    loaded = GridReplay.load(path)
    padding = 255
    rebuilt = source(loaded, flow, "binned")
    again = source(loaded, _ClockWind(), "binned")
    assert again.friction_velocity.tobytes() != wide.friction_velocity.tobytes()
    assert again.identity == wide.identity
    np.testing.assert_array_equal(rebuilt.wind_times, [0, 1, 2])
    assert rebuilt.wind_times.tobytes() != original.wind_times.tobytes()
    assert rebuilt.identity == original.identity
    resumed = GridRun(loaded, LAYOUT, initial, surface=rebuilt)
    resumed.restore(checkpoint)
    assert resumed.index == run.index


def test_extended_motion_knot_preserves_emission():
    """Translate a 0 to 20 m/s ramp without moving the start of saltation."""
    offset = float(2**30)
    duration = np.spacing(offset)
    patch = BedPatch("bed", 0, 1.0, (1.0,), start_threshold=1.5)
    dust = replace(CLASSES[0], coefficient=1e-4)
    # Integrate Cd (20 x)^2 - 1 from the start threshold in fractional
    # time x. Binary 0.01 puts the crossing just before x = 3/4.
    with localcontext() as ctx:
        ctx.prec = 60
        scale = Decimal.from_float(0.01) * 400
        crossing = Decimal("1.5") / scale.sqrt()
        split = Decimal("0.75")
        expected = [
            float(scale * (b**3 - a**3) / 3 - (b - a))
            * duration
            * dust.coefficient
            for a, b in ((crossing, split), (split, Decimal(1)))
        ]
    for start in (0.0, offset):
        knot = np.longdouble(start) + 0.75 * duration
        if knot - start != 0.75 * duration:
            pytest.skip("longdouble cannot resolve the interior knot")
        _, flow = setup([0.0, 20.0], [start, start + duration])
        forcing = GridReplay.record(
            GRID, flow, [start, knot, start + duration], provenance="ramp"
        )
        surf = SurfaceEmission(
            forcing,
            flow,
            [patch],
            [dust],
            LAYOUT.materials,
            reference_height=0.5,
            ejection_height=0.25,
            drag_coefficient=0.01,
            representation="binned",
        )
        np.testing.assert_array_equal(surf.friction_velocity[:, 0], [0, 1.5, 2])
        np.testing.assert_allclose(
            surf.emitted[:, 0, 0], expected, rtol=2e-15, atol=0
        )


def test_internal_wind_knot_and_patch_area():
    """Preserve a triangular gust when transport has only one long interval."""
    steady, _ = setup([0.0, 0.0], [0.0, 2.0])
    _, gust = setup([0.0, 2.0, 0.0], [0.0, 1.0, 2.0])
    surf = source(steady, gust, "binned")
    np.testing.assert_allclose(surf.emitted[0, 0], [2.0, 8.0 / 3.0])
    with pytest.raises(ValueError, match="area exceeds"):
        source(steady, gust, "binned", patches=(replace(PATCH, area=11.0),))


@pytest.mark.parametrize(
    ("minutes", "grams"),
    [
        ([8] * 60, 0.0),
        ([8, 7] * 30, 0.0),
        ([9] + [8] * 59, 1.670),
        ([9, 7] * 30, 1.892),
    ],
)
def test_hourly_sand_histories(minutes, grams):
    """Reproduce constant minute holds, not linear ramps between samples."""
    dust = replace(
        CLASSES[0], threshold=np.sqrt(0.100 / 1.2), coefficient=1.795e-6
    )
    patch = BedPatch(
        "sand", 0, 1.0, (1.0,), start_threshold=np.sqrt(0.150 / 1.2)
    )
    holds = {u: setup([u, u], [0.0, 60.0]) for u in set(minutes)}
    total = 0.0
    for speed in minutes:
        surf = SurfaceEmission(
            *holds[speed],
            [patch],
            [dust],
            LAYOUT.materials,
            reference_height=2.0,
            ejection_height=0.25,
            drag_coefficient=0.0016313,
            representation="binned",
        )
        total += surf.emitted[0, 0, 0]
        patch = replace(
            patch,
            available=tuple(surf.remaining[-1, 0]),
            initially_moving=surf.moving[-1, 0],
        )
    assert round(total * 1000, 3) == grams


def test_motion_crossings_and_internal_knot():
    """At unit acceleration, start at 2 s and stop at 5 s."""
    patch = replace(
        PATCH, area=1.0, available=(50.0, 50.0), start_threshold=2.0
    )
    _, gust = setup([0, 3, 0], [0, 3, 6])
    coarse, _ = setup([0, 0], [0, 6])
    split, _ = setup([0] * 7, range(7))
    whole = source(coarse, gust, "binned", patches=[patch])
    parts = source(split, gust, "binned", patches=[patch])
    # Integrate (u² - 1) from 2 to 3, then 3 to 2 and 2 to 1.
    expected = [0, 0, 16 / 3, 16 / 3, 4 / 3, 0]
    np.testing.assert_allclose(parts.emitted[:, 0, 0], expected, rtol=1e-14)
    np.testing.assert_array_equal(parts.moving[:, 0], [0, 0, 1, 1, 1, 0, 0])
    np.testing.assert_allclose(whole.emitted, sum(expected), rtol=1e-14)
    # Splitting changes the order of subtractions from the finite bed.
    for surf in (whole, parts):
        np.testing.assert_allclose(
            surf.remaining[-1], 38, rtol=0, atol=np.spacing(38.0)
        )


@pytest.mark.parametrize("north", [0.6, 1.0])
def test_vector_reversal_and_tangent(north):
    """Stop on the way in (including a touch), restart on the way out."""
    patch = replace(
        PATCH,
        area=1.0,
        available=(50.0, 50.0),
        start_threshold=np.hypot(1.5, north),
    )
    _, wind = setup([-2, 2], [0, 4], north=north)

    # With east x=t-2, integrate x² + north² - 1 on each active leg.
    def primitive(x):
        return x**3 / 3 + (north**2 - 1) * x

    off = -0.8 if north == 0.6 else 0.0
    kg = primitive(off) - primitive(-2) + primitive(2) - primitive(1.5)
    for times in ([0, 4], [0, 1, 2, 3, 4]):
        forcing, _ = setup([0] * len(times), times)
        surf = source(forcing, wind, "binned", patches=[patch])
        np.testing.assert_allclose(surf.emitted.sum(axis=0), kg, rtol=1e-14)
        assert surf.moving[-1, 0]


def test_equal_thresholds_preserve_single_threshold_release():
    """Identical start and stop levels preserve the exact original integral."""
    forcing, wind = setup([0, 1, 1, 2, -2, 0], range(6))
    plain = source(forcing, wind, "resolved")
    equal = source(
        forcing, wind, "resolved", patches=[replace(PATCH, start_threshold=1.0)]
    )
    assert plain.moving is None
    for key in ("emitted", "remaining", "records"):
        np.testing.assert_array_equal(getattr(equal, key), getattr(plain, key))


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize(
    ("initial", "speed", "coarse"), [(True, 1.5, 2.5), (False, 2, 10 / 3)]
)
def test_independent_patches_share_motion_across_classes(
    mode, initial, speed, coarse, tmp_path
):
    """Restart in the band, with depleted fines and a second patch at rest."""
    patch = replace(PATCH, area=1.0, start_threshold=2.0, available=(0.1, 10.0))
    patches = [
        replace(patch, start_threshold=2.5),
        replace(patch, name="toe", initially_moving=initial),
    ]
    forcing, flow = setup([speed, 1.5, 1.5], [0, 1, 2])

    def fresh():
        return GridRun(
            forcing,
            LAYOUT,
            np.zeros((1, LAYOUT.width)),
            surface=source(forcing, flow, mode, patches=patches),
        )

    run = fresh()
    run.advance()
    path = tmp_path / "moving.npz"
    run.checkpoint(path)
    with np.load(path) as archive:
        saved = dict(archive)
    np.testing.assert_array_equal(saved["surface_moving"], [False, True])
    clone = fresh()
    clone.restore(path)
    assert clone.index == 1
    run.advance()
    clone.advance()
    for key, value in run.snapshot().items():
        np.testing.assert_array_equal(clone.snapshot()[key], value)
    out = clone.budget()
    kg = np.array([[0, 0], [0.1, coarse]])
    np.testing.assert_allclose(
        out["surface_emitted_kg"], kg, rtol=1e-15, atol=0
    )
    np.testing.assert_allclose(
        out["surface_bed_kg"] + kg,
        [p.available for p in patches],
        rtol=1e-15,
        atol=0,
    )
    airborne = (
        out["state"][2:].reshape(2, 2).sum(axis=0)
        if mode == "binned"
        else out["airborne"][2:]
    )
    np.testing.assert_allclose(
        airborne,
        kg.sum(axis=0) @ np.array([d.fractions for d in CLASSES]),
        rtol=1e-14,
    )

    for bad in ([True, False], [0, 1], None):
        if bad is None:
            del saved["surface_moving"]
        else:
            saved["surface_moving"] = bad
        np.savez(path, **saved)
        with pytest.raises(ValueError, match="sand motion"):
            clone.restore(path)
        assert clone.index == 2


def test_motion_validation_and_replay_identity():
    """Reject ambiguous sand properties and bind motion even with zero flux."""
    for invalid in (0, -1, np.inf, np.nan, True, [2]):
        with pytest.raises(ValueError, match="start threshold"):
            replace(PATCH, start_threshold=invalid)
    with pytest.raises(ValueError, match="initially_moving"):
        replace(PATCH, initially_moving=True)
    with pytest.raises(ValueError, match="boolean"):
        replace(PATCH, start_threshold=2.0, initially_moving=1)
    forcing, flow = setup([0, 0], [0, 1])
    with pytest.raises(ValueError, match="common class threshold"):
        source(
            forcing,
            flow,
            "binned",
            patches=[replace(PATCH, start_threshold=0.9)],
        )
    patch = replace(PATCH, start_threshold=2.0)
    classes = (CLASSES[0], replace(CLASSES[1], threshold=1.1))
    with pytest.raises(ValueError, match="common class threshold"):
        SurfaceEmission(
            forcing,
            flow,
            [patch],
            classes,
            LAYOUT.materials,
            reference_height=2.0,
            ejection_height=0.25,
            drag_coefficient=1.0,
            representation="binned",
        )
    sources = [
        source(forcing, flow, "binned", patches=[p])
        for p in (
            PATCH,
            patch,
            replace(patch, initially_moving=True),
            replace(patch, start_threshold=3.0),
        )
    ]
    assert len({s.identity for s in sources}) == len(sources)
    for surf in sources[1:]:
        assert not surf.moving.flags.writeable
        assert not surf.moving.any()


def _steady_sand(
    mode, clock, speed, drag, start, *, stop=0.5, moving=False, capacity=None
):
    flow = UniformFlow((speed, 0.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(
        GRID, flow, [clock(0), clock(1)], provenance="steady"
    )
    patch = BedPatch("bed", 0, 1.0, (4.0,), start, moving)
    surf = SurfaceEmission(
        forcing,
        flow,
        [patch],
        [DustClass("fine", stop, 1.0, 2e-6, 2500.0, (1.0, 0.0))],
        LAYOUT.materials,
        drag_coefficient=drag,
        reference_height=1.0,
        ejection_height=0.25,
        representation=mode,
        capacity=capacity,
    )
    return forcing, surf


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize("clock", [np.float64, np.longdouble])
@pytest.mark.parametrize("parameter", ["integer drag", "wide start"])
@pytest.mark.parametrize(
    ("side", "moving"), [(-1, False), (0, False), (1, False), (-1, True)]
)
def test_sand_onset_precision(mode, clock, parameter, side, moving):
    """A miss by 2⁻⁶⁰ keeps the previous state, contact starts motion."""
    if parameter == "integer drag":
        speed, drag, start = 2.0**-30, 2**60 + side, 1.0
    else:
        if np.finfo(np.longdouble).nmant < 60:
            pytest.skip("requires extended precision")
        speed, drag, start = 1.0, 1.0, np.longdouble(1) - side * 2.0**-60
    args = mode, clock, speed, drag, start
    forcing, surf = _steady_sand(*args, moving=moving)
    active = side >= 0 or moving
    # The moving rate is 4 * u_star² - 1, rounding to 3 kg/s on both sides.
    kg = 3.0 if active else 0.0
    np.testing.assert_array_equal(surf.moving, [[active], [active]])
    np.testing.assert_array_equal(surf.emitted, [[[kg]]])
    np.testing.assert_array_equal(surf.remaining[:, 0, 0], [4, 4 - kg])
    slots = int(active and mode == "resolved")
    assert surf.records.shape == (slots, 3)
    if slots:
        np.testing.assert_array_equal(surf.records, [[0, 0, 0]])
        with pytest.raises(ValueError, match="capacity"):
            _steady_sand(*args, moving=moving, capacity=0)
    rebuilt = _steady_sand(*args, moving=moving, capacity=slots)[1]
    assert rebuilt.identity == surf.identity
    run = GridRun(forcing, LAYOUT, np.zeros((1, LAYOUT.width)), surface=surf)
    run.advance()
    budget = run.budget()
    np.testing.assert_array_equal(budget["surface_bed_kg"], [[4 - kg]])
    np.testing.assert_array_equal(budget["surface_emitted_kg"], [[kg]])
    airborne = budget["airborne"] if mode == "resolved" else budget["state"]
    assert airborne[2] == kg


def test_sand_onset_at_gust_peak():
    """Touching the start at a single knot activates the whole falling leg."""
    forcing, flow = setup([0, 1, 0.75], [0, 1, 2])
    dust = replace(CLASSES[0], threshold=0.5)
    for start, active in ((1.0, True), (Fraction(2**60 + 1, 2**60), False)):
        patch = BedPatch("bed", 0, 1.0, (4.0,), start)
        surf = source(
            forcing,
            flow,
            "resolved",
            patches=[patch],
            classes=[dust],
            capacity=int(active),
        )
        np.testing.assert_array_equal(
            surf.moving[:, 0], [False, active, active]
        )
        # Integrate 4(1 - t/4)² - 1 over the second frame only.
        np.testing.assert_array_equal(
            surf.emitted[:, 0, 0], [0, 25 / 12 if active else 0]
        )


def test_stop_and_drag_preserve_the_motion_band():
    """Even when the displayed speed equals the stop, motion can persist."""
    if np.finfo(np.longdouble).nmant < 60:
        pytest.skip("requires extended precision")
    one = np.longdouble(1)
    delta = 2.0**-60
    for drag, stop, kg in (
        (one + delta, 1.0, delta),
        (1.0, one - delta, 2 * delta),
        (1.0, one, 0.0),
        (1.0, one + delta, 0.0),
    ):
        _, surf = _steady_sand(
            "resolved", float, 1.0, drag, 2.0, stop=stop, moving=True
        )
        np.testing.assert_array_equal(surf.moving, kg > 0)
        assert surf.emitted.item() == kg
        assert len(surf.records) == int(kg > 0)


def test_motion_threshold_order_is_exact():
    """A mixed integer and floating pair may compare equal after promotion."""
    forcing, flow = setup([0, 0], [0, 1])
    stop = 2**60 + 1
    patch = replace(PATCH, start_threshold=np.float64(2**60))
    classes = tuple(replace(d, threshold=stop) for d in CLASSES)
    with pytest.raises(ValueError, match="common class threshold"):
        source(forcing, flow, "binned", patches=[patch], classes=classes)
    with pytest.raises(ValueError, match="common class threshold"):
        source(
            forcing,
            flow,
            "binned",
            patches=[replace(patch, start_threshold=2**61)],
            classes=[
                classes[0],
                replace(classes[1], threshold=np.float64(2**60)),
            ],
        )


@pytest.mark.parametrize("wide", [False, True])
def test_motion_restart_binds_unrounded_inputs(tmp_path, wide):
    """Identical still beds cannot exchange distinct motion parameters."""

    def fresh(**params):
        forcing, surf = _steady_sand("resolved", float, 0.0, **params)
        return GridRun(
            forcing, LAYOUT, np.zeros((1, LAYOUT.width)), surface=surf
        )

    if wide and np.finfo(np.longdouble).nmant < 60:
        pytest.skip("requires extended precision")
    if wide:
        args = dict(drag=1.0, start=1.0, stop=0.5)
        delta = np.longdouble(2) ** -60
    else:
        args = dict(drag=2**60, start=2**60, stop=2**59)
        delta = 1
    run = fresh(**args)
    run.advance()
    path = tmp_path / "rest.npz"
    run.checkpoint(path)
    same = fresh(**{**args, "start": float(args["start"])})
    same.restore(path)
    assert same.index == 1
    for key in args:
        other = fresh(**{**args, key: args[key] + delta})
        before = other.snapshot()
        with pytest.raises(ValueError, match="configuration"):
            other.restore(path)
        assert other.index == 0
        for name, value in other.snapshot().items():
            np.testing.assert_array_equal(value, before[name])


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(True),
        1j,
        np.array(1.0),
        np.array([1.0]),
        [1],
        np.nan,
        np.inf,
        2**1024,
    ],
)
def test_motion_parameter_requires_finite_real_scalars(bad):
    """Reject ambiguous input before comparison or identity generation."""
    with pytest.raises(ValueError, match="start threshold"):
        replace(PATCH, start_threshold=bad)
    with pytest.raises(ValueError, match="dust threshold"):
        replace(CLASSES[0], threshold=bad)
    with pytest.raises(ValueError, match="drag coefficient"):
        _steady_sand("binned", float, 1.0, bad, 1.0)


@pytest.mark.parametrize("integer", [int, np.int64, np.uint64])
def test_motion_parameter_scalar_types(integer):
    """Retain rational starts and NumPy integer drag without integer overflow."""
    start = Fraction(integer(2**60 + 1), 2**60)
    _, surf = _steady_sand(
        "resolved",
        float,
        2.0**-30,
        np.uint64(2**60),
        start,
        stop=np.float32(0.5),
        capacity=0,
    )
    assert surf.patches[0].start_threshold == start
    assert not surf.moving.any()
    assert surf.emitted.item() == 0.0


def test_motion_start_rounds_to_largest_float(tmp_path):
    """Previously accepted starts must remain distinct even in calm air."""
    limit = int(np.finfo(float).max)

    def fresh(start):
        forcing, surf = _steady_sand(
            "resolved", float, 0.0, 1.0, start, capacity=0
        )
        assert surf.patches[0].start_threshold == start
        assert not surf.moving.any()
        assert surf.remaining[-1].item() == 4.0
        return GridRun(
            forcing, LAYOUT, np.zeros((1, LAYOUT.width)), surface=surf
        )

    path = tmp_path / "rounded.npz"
    original = fresh(float(limit))
    original.advance()
    original.checkpoint(path)
    fresh(limit).restore(path)
    integer = fresh(limit + 1)
    rational = fresh(Fraction(3 * limit + 1, 3))
    for run in (integer, rational):
        with pytest.raises(ValueError, match="configuration"):
            run.restore(path)
        assert run.index == 0
    integer.checkpoint(path)
    with pytest.raises(ValueError, match="configuration"):
        rational.restore(path)
    for overflow in (2**1024, Fraction(2**1024)):
        with pytest.raises(ValueError, match="start threshold"):
            replace(PATCH, start_threshold=overflow)


def test_motion_contact_at_largest_float():
    """A wind exactly at float64 max misses starts a fraction above it."""
    if np.finfo(np.longdouble).maxexp < 2048:
        pytest.skip("squared wind needs extended exponent range")
    limit = int(np.finfo(float).max)
    forcing, _ = setup([0, 0], np.array([0, 1], dtype=np.longdouble))
    flow = _ClockWind()
    flow.velocity = (float(limit), 0.0)
    dust = replace(CLASSES[0], threshold=limit // 2)
    for start in (limit, limit + 1, Fraction(3 * limit + 1, 3)):
        surf = source(
            forcing,
            flow,
            "resolved",
            patches=[BedPatch("bed", 0, 1.0, (4.0,), start)],
            classes=[dust],
        )
        np.testing.assert_array_equal(surf.moving, start == limit)
        assert surf.emitted.item() == (3.0 if start == limit else 0.0)


def _range_source(
    mode,
    start,
    stop,
    coefficient,
    *,
    velocity=(0.0, 1.0),
    drag=1.0,
    capacity=None,
    clock=np.float64,
    area=1.0,
    duration=1.0,
):
    times = [clock(0), clock(duration)]
    # Keep one transport frame even during a reversal.
    forcing, _ = setup([0, 0], times)
    _, flow = setup(velocity, times)
    surf = SurfaceEmission(
        forcing,
        flow,
        [BedPatch("bed", 0, area, (4.0,), start_threshold=start)],
        # One kg per grain isolates the debit from count conversion.
        [DustClass("fine", stop, coefficient, 1.0, 6 / np.pi, (1.0,))],
        ("dry",),
        drag_coefficient=drag,
        reference_height=1.0,
        ejection_height=0.25,
        representation=mode,
        capacity=capacity,
    )
    return forcing, surf


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize("clock", [np.float64, np.longdouble])
@pytest.mark.parametrize("exponent", [1073, 1074, 1075, 1076, 1077])
@pytest.mark.parametrize(
    ("stop", "coefficient"), [(2.0**-510, 2.0**55), (0.5, 1e10)]
)
def test_motion_short_rising_release(mode, clock, exponent, stop, coefficient):
    """Integrate (t/stop)² - 1 from an exact late start to one second."""
    start = 1 - Fraction(1, 2**exponent)
    kg = float(
        Fraction(coefficient)
        * ((1 - start**3) / (3 * Fraction(stop) ** 2) - (1 - start))
    )
    args = mode, start, stop, coefficient
    slots = int(mode == "resolved")
    with np.errstate(all="raise"):
        _, surf = _range_source(*args, capacity=slots, clock=clock)
    np.testing.assert_array_equal(surf.moving[:, 0], [False, True])
    assert surf.emitted.item() == kg
    assert surf.remaining[-1].item() == 4 - kg
    assert len(surf.records) == slots
    if slots:
        with pytest.raises(ValueError, match="capacity"):
            _range_source(*args, capacity=0, clock=clock)


@pytest.mark.parametrize("mode", ["binned", "resolved"])
def test_motion_short_release_delivery(mode, tmp_path):
    """One kg lifted in the final 2⁻¹⁰⁷⁵ s must reach the air."""
    start = 1 - Fraction(1, 2**1075)
    layout = InventoryLayout((), ("fine",), ("dry",))

    def fresh():
        forcing, surf = _range_source(mode, start, 2.0**-510, 2.0**55)
        return GridRun(
            forcing, layout, np.zeros((1, layout.width)), surface=surf
        )

    run = fresh()
    path = tmp_path / "short.npz"
    run.checkpoint(path)
    clone = fresh()
    clone.restore(path)
    clone.advance()
    budget = clone.budget()
    assert budget["surface_bed_kg"].item() == 3.0
    assert budget["surface_emitted_kg"].item() == 1.0
    delivered = budget["airborne" if mode == "resolved" else "state"]
    assert delivered[-1] == 1.0


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize("rising", [False, True])
def test_motion_tiny_mean_survives_scaling(mode, rising):
    """A brief rising or falling leg can have a sub-float64 integral."""

    # With u=1 and a tiny perpendicular component the speed just exceeds
    # the unit stop. A change in the east component crosses it near u=1.
    class Wind(SpatialFlow):
        def sample(self, xyz, time, *, device="cpu"):
            east = float(time) if rising else 1.0 - float(time)
            return np.tile(
                [east, 2.0**-275, 0.0, 290.0, 1e5, 0.005], (len(xyz), 1)
            )

    forcing, _ = setup([0, 0], [0, 1])
    surf = SurfaceEmission(
        forcing,
        Wind(),
        [BedPatch("bed", 0, 1.0, (4.0,), 1.0)],
        [DustClass("fine", 1.0, 2.0**1022, 2e-6, 2500.0, (1.0,))],
        ("dry",),
        drag_coefficient=1.0,
        reference_height=1.0,
        ejection_height=0.25,
        representation=mode,
    )
    # Excess on the active leg is 2⁻⁵⁵⁰ - 2t + t² from the high end.
    # Its leading integral is 2⁻¹¹⁰² before multiplying by 2¹⁰²².
    assert surf.emitted.item() == 2.0**-80
    np.testing.assert_array_equal(surf.moving[:, 0], [not rising, rising])


@pytest.mark.parametrize(
    "velocity", [(1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (-1.0, 1.0)]
)
def test_motion_overflow_before_scaling(velocity):
    """Tiny coefficients can keep the debit below stock despite huge shear."""
    stop = 2.0**-520
    _, surf = _range_source(
        "resolved", 2 * stop, stop, 2.0**-1040, velocity=velocity
    )
    # The tiny omitted region near u=0 is below the precision of either mass.
    kg = 1.0 if velocity == (1.0, 1.0) else 1 / 3
    assert surf.emitted.item() == kg
    assert surf.remaining[-1].item() == 4 - kg


@pytest.mark.parametrize(
    ("exponent", "units"), [(1075, 1), (1076, 1), (1077, 0)]
)
def test_motion_range_near_minimum_mass(exponent, units):
    """At 1075 the true demand is just below 1.5 minimum mass units."""
    start = 1 - Fraction(1, 2**exponent)
    _, surf = _range_source("resolved", start, 0.5, 1.0, capacity=units)
    assert surf.emitted.item() == units * ulp(0.0)
    assert len(surf.records) == units
    assert surf.remaining[-1].item() == 4.0


def test_motion_range_extended_drag_and_stop():
    """A wide normalized flux need not empty a bed after area and time scaling."""
    if np.finfo(np.longdouble).maxexp < 2048:
        pytest.skip("requires extended exponent range")
    wide = np.longdouble(2)
    for drag, stop in ((wide**1200, 1.0), (1.0, wide**-600)):
        _, surf = _range_source(
            "resolved",
            2 * stop,
            stop,
            2.0**-400,
            velocity=(1.0, 1.0),
            drag=drag,
            area=2.0**-400,
            duration=2.0**-400,
        )
        assert surf.emitted.item() == 1.0
        assert surf.remaining[-1].item() == 3.0
        _, empty = _range_source(
            "resolved", 2 * stop, stop, 1.0, velocity=(1.0, 1.0), drag=drag
        )
        assert empty.emitted.item() == 4.0
        assert empty.remaining[-1].item() == 0.0


def test_motion_range_small_constant_excess():
    """A perpendicular component can matter after physical scaling."""
    wind = _ClockWind()
    wind.velocity = (1.0, 2.0**-600)
    forcing, _ = setup([0, 0], [0.0, 1.0])
    surf = source(
        forcing,
        wind,
        "resolved",
        patches=[BedPatch("bed", 0, 1.0, (4.0,), 1.0)],
        classes=[replace(CLASSES[0], coefficient=2.0**1020)],
    )
    assert surf.emitted.item() == 2.0**-180
    assert len(surf.records) == 1


@pytest.mark.parametrize(
    ("speed", "drag", "stop", "start", "kg"),
    [
        (0.0, 2**1023, 0.5, 0.7, 0.0),
        (2.0**-512, 2**1023, 0.5, 0.7, 1.0),
        (1.0, 1.0, 2**512, 2**513, 0.0),
    ],
    ids=["calm", "moving", "large-stop"],
)
def test_motion_range_memoryless_limits(speed, drag, stop, start, kg):
    """An unsupported memoryless patch rejects the whole mixed schedule."""
    flow = UniformFlow((speed, 0.0, 0.0), 290.0, 1e5, 0.005)
    forcing = GridReplay.record(GRID, flow, [0.0, 1.0], provenance="steady")
    motion = BedPatch("motion", 0, 1.0, (4.0,), start)
    plain = BedPatch("plain", 0, 1.0, (4.0,))

    def schedule(*patches, cd=drag):
        return SurfaceEmission(
            forcing,
            flow,
            patches,
            [replace(CLASSES[0], threshold=stop)],
            LAYOUT.materials,
            drag_coefficient=cd,
            reference_height=1.0,
            ejection_height=0.25,
            representation="resolved",
        )

    surf = schedule(motion)
    assert surf.emitted.item() == kg
    for patches in ((plain,), (motion, plain), (plain, motion)):
        with pytest.raises(ValueError, match="memoryless shear"):
            schedule(*patches)
    assert schedule(motion).identity == surf.identity
    if kg:
        # Halving the drag brings the doubled coefficient in range and
        # puts both patches exactly at the stop.
        mixed = schedule(plain, motion, cd=drag // 2)
        assert not mixed.moving.any()
        assert not mixed.emitted.any()


def test_motion_range_native_wide_start():
    """A finite extended scalar can exceed the Python float exponent range."""
    if np.finfo(np.longdouble).maxexp < 2048:
        pytest.skip("requires extended exponent range")
    start = np.longdouble("1e400")
    _, surf = _range_source("resolved", start, 0.5, 1.0, capacity=0)
    assert surf.patches[0].start_threshold == start
    assert not surf.moving.any()
    assert surf.remaining[-1].item() == 4.0


def test_scaled_tangent_stops_before_band():
    """A non-unit drag must not round a tangent above the stop level."""
    cd = 0.0016313
    stop = np.sqrt(cd)
    dust = replace(CLASSES[0], threshold=stop)
    patch = BedPatch("sand", 0, 1.0, (500.0,), start_threshold=0.3)
    _, wind = setup([-8.5, 5.0], [0, 13.5], north=1.0)
    for times in ([0, 13.5], [0, 8.5, 13.5]):
        forcing, _ = setup([0] * len(times), times)
        surf = SurfaceEmission(
            forcing,
            wind,
            [patch],
            [dust],
            LAYOUT.materials,
            reference_height=2.0,
            ejection_height=0.25,
            drag_coefficient=cd,
            representation="binned",
        )
        # The excess equals east² until east reaches zero. The final
        # wind is too weak to restart the patch.
        np.testing.assert_allclose(surf.emitted.sum(), 8.5**3 / 3, rtol=1e-14)
        assert not surf.moving[-1, 0]


@pytest.mark.parametrize("mode", ["binned", "resolved"])
@pytest.mark.parametrize(
    ("left", "right", "before", "after", "scale"),
    [
        ((8.5, -3.5), (3.5, 8.5), 1, 1, 1),
        ((8.125, 3.65625), (-1.625, 7.71875), 15, 11, 16),
        ((8.1875, -2.75), (4.28125, 6.625), 14, 11, 16),
    ],
)
def test_oblique_tangent_and_just_above_stop(
    left, right, before, after, scale, mode
):
    """Rotated minima at speed 6.5 must agree with an explicit knot."""
    end = before + after
    patch = BedPatch(
        "sand", 0, 1.0, (100.0,), start_threshold=0.6, initially_moving=True
    )
    profiles = tuple(
        Sounding(
            [0, 5], [288, 288], [1e5, 0.99e5], [0.01, 0.01], [u, u], [v, v]
        )
        for u, v in (left, right, right)
    )
    wind = ChangingSoundingFlow(
        SoundingSequence((0, end, end + 60), profiles, "0 s", "oblique tangent")
    )
    # Excess is ((t-before)/scale)² on the turn. Only a patch that
    # misses the stop can emit during the following minute in the band.
    first = before**3 / (3 * scale**2)
    rest = (after**3 / 3 + 60 * after**2) / scale**2
    for times in (
        [0, end + 60],
        [0, before, end, end + 60],
        [0, 0.4, end + 60],
    ):
        forcing, _ = setup([0] * len(times), times)
        for stop, expected in (
            (0.40625, first),
            (np.nextafter(0.40625, 0), first + rest),
        ):
            surf = SurfaceEmission(
                forcing,
                wind,
                [patch],
                [replace(CLASSES[0], threshold=stop)],
                LAYOUT.materials,
                reference_height=2.0,
                ejection_height=0.25,
                drag_coefficient=1 / 256,
                representation=mode,
            )
            np.testing.assert_allclose(surf.emitted.sum(), expected, rtol=1e-14)
            assert surf.moving[-1, 0] == (stop < 0.40625)
            if before in times and stop == 0.40625:
                assert not surf.moving[1, 0]
                np.testing.assert_array_equal(surf.emitted[1:], 0.0)
                if mode == "resolved":
                    np.testing.assert_array_equal(surf.records, [[0, 0, 0]])


@pytest.mark.parametrize("drag", [0.0, 1.0])
def test_mixed_patch_modes_and_zero_drag(drag):
    """Only the patches with memory respond to their prior motion."""
    forcing, flow = setup([1.5, 1.5], [0, 1])
    patch = replace(PATCH, name="sand", start_threshold=2.0)
    surf = SurfaceEmission(
        forcing,
        flow,
        [PATCH, patch, replace(patch, name="toe", initially_moving=True)],
        CLASSES,
        LAYOUT.materials,
        reference_height=2.0,
        ejection_height=0.25,
        drag_coefficient=drag,
        representation="binned",
    )
    expected = np.array([[2.0, 2.5], [0.0, 0.0], [2.0, 2.5]]) * drag
    np.testing.assert_array_equal(surf.emitted[0], expected)
    np.testing.assert_array_equal(surf.moving, [[False, False, drag > 0]] * 2)


@pytest.mark.parametrize(
    (
        "left",
        "right",
        "duration",
        "contact",
        "drag",
        "stop",
        "start",
        "kg",
        "moving",
    ),
    [
        ((-1, 1), (3, np.nextafter(1.0, np.inf)), 6, 1.5, 1, 1, 4, 554, True),
        ((-1, 2), (2, -1), 6, 3, 1 / 128, 1 / 16, 1 / 4, 9, False),
        ((-7, 1), (18, 1), 25, 7, 1, 1, 50, 343 / 3, False),
    ],
)
def test_motion_at_roundoff_boundary(
    left, right, duration, contact, drag, stop, start, kg, moving
):
    """Separate a sub-ulp miss, a scaled contact and an exact event second."""
    patch = BedPatch(
        "bed", 0, 1.0, (1000.0,), start_threshold=start, initially_moving=True
    )
    profiles = tuple(
        Sounding(
            [0, 5], [288, 288], [1e5, 0.99e5], [0.01, 0.01], [u, u], [v, v]
        )
        for u, v in (left, right, right)
    )
    wind = ChangingSoundingFlow(
        SoundingSequence(
            (0, duration, duration + 60), profiles, "0 s", "tangent"
        )
    )
    for times in (
        [0, duration + 60],
        [0, 0.4, contact, duration, duration + 60],
    ):
        forcing, _ = setup([0] * len(times), times)
        surf = SurfaceEmission(
            forcing,
            wind,
            [patch],
            [replace(CLASSES[0], threshold=stop)],
            LAYOUT.materials,
            reference_height=2.0,
            ejection_height=0.25,
            drag_coefficient=drag,
            representation="binned",
        )
        assert surf.moving[-1, 0] == moving
        if contact in times:
            assert surf.moving[times.index(contact), 0] == moving
        np.testing.assert_allclose(surf.emitted.sum(), kg, rtol=1e-14)


def test_adjacent_replay_times_cannot_empty_a_calm_bed():
    """Time differences from the segment origin can round to the same float."""
    start = 0.2500000000000001
    _, wind = setup([0, 0], [start, 2])
    times = [start, 1.5, np.nextafter(1.5, np.inf), 2]
    forcing, _ = setup([0] * 4, times)
    surf = source(
        forcing, wind, "binned", patches=[replace(PATCH, start_threshold=2.0)]
    )
    np.testing.assert_array_equal(surf.emitted, 0.0)
    np.testing.assert_array_equal(surf.remaining[-1, 0], PATCH.available)


@pytest.mark.parametrize(
    ("winds", "initial"), [([2.0, -1.0], True), ([1.0, 4.0], False)]
)
def test_boundary_immediately_before_and_after_crossing(winds, initial):
    """The float 1/3 precedes the exact crossing, its successor follows it."""
    _, wind = setup(winds, [0, 1])
    times = [0, 1 / 3, np.nextafter(1 / 3, np.inf), 1]
    forcing, _ = setup([0] * 4, times)
    patch = replace(
        PATCH, start_threshold=3.0 if initial else 2.0, initially_moving=initial
    )
    surf = source(forcing, wind, "binned", patches=[patch])
    np.testing.assert_array_equal(surf.moving[1:3, 0], [initial, not initial])


def test_replay_ends_inside_a_near_miss():
    """A partial replay must use both original winds to decide contact."""
    profiles = tuple(
        Sounding(
            [0, 5], [288, 288], [1e5, 0.99e5], [0.01, 0.01], [u, u], [v, v]
        )
        for u, v in ((-1.0, 1.0), (3.0, np.nextafter(1.0, np.inf)))
    )
    wind = ChangingSoundingFlow(
        SoundingSequence((0, 6), profiles, "0 s", "near miss")
    )
    patch = replace(PATCH, area=1.0, start_threshold=4.0, initially_moving=True)
    for times in ([0, 2.25], [0, 2.25, 6]):
        forcing, _ = setup([0] * len(times), times)
        surf = source(forcing, wind, "binned", patches=[patch])
        assert surf.moving[1, 0]
        np.testing.assert_allclose(surf.emitted[0], 0.5625, rtol=1e-14)


def test_equal_threshold_constant_contact_reserves_no_records():
    """Interpolation roundoff at a replay knot must not create dust slots."""
    _, flow = setup([9.0, 9.0], [0, 1])
    patch = replace(PATCH, start_threshold=9 / 32)
    classes = [replace(d, threshold=9 / 32) for d in CLASSES]
    for times in ([0, 1], [0, 0.059, 1]):
        forcing, _ = setup([0] * len(times), times)
        surf = SurfaceEmission(
            forcing,
            flow,
            [patch],
            classes,
            LAYOUT.materials,
            reference_height=2.0,
            ejection_height=0.25,
            drag_coefficient=1 / 1024,
            representation="resolved",
            capacity=0,
        )
        assert not surf.moving.any()
        assert not surf.emitted.any()
        assert len(surf.records) == 0
