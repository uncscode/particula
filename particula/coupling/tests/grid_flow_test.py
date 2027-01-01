"""Independent physical controls for spatial providers, fixed grids and replay."""

import json
import sys
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from importlib.util import find_spec

import numpy as np
import pytest
import warp as wp
from particula.coupling.flow_factory import FlowFactory, UniformFlowBuilder
from particula.coupling.flow_replay import GridReplay
from particula.coupling.flows import (
    DirectionalMixing,
    StabilityMixing,
    UniformFlow,
)
from particula.coupling.grid import FlowGrid
from particula.coupling.grid_inventory import InventoryLayout, Uptake
from particula.coupling.grid_run import GridRun, HostTransport, Release
from particula.coupling.prescribed import Sounding
from particula.dynamics.parcel import ParcelInitialState
from particula.dynamics.parcel_motion import Particle
from particula.gas.gas_data import GasData
from particula.particles.particle_data import ParticleData

GAS = InventoryLayout(("dust-vapor",))
WIND = UniformFlow((1.0, 0.0, 0.0), 290.0, 100000.0, 0.008)
PERIODIC = ("periodic", "periodic", *["closed"] * 4)
OPEN = ("open", "open", *["closed"] * 4)
PARAMS = dict(velocity=(1, 0, 0), temperature=290, pressure=100000, vapor=0.008)


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Require actual CUDA when running the qualified device matrix."""
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("NVIDIA CUDA unavailable")
    return request.param


def record(grid, flow=WIND, times=(0, 1), mix=None, device="cpu"):
    """Generate accepted forcing using the selected provider."""
    return GridReplay.record(
        grid, flow, times, mix, device=device, provenance="analytical test"
    )


def test_factory_and_trajectory(tmp_path):
    """Check all construction routes, path replay and capability rejection."""
    direct = UniformFlow(**PARAMS)
    for flow in (
        direct,
        UniformFlowBuilder().set_parameters(PARAMS).build(),
        FlowFactory().get_strategy("uniform", PARAMS),
    ):
        np.testing.assert_allclose(
            flow.sample([[0, 1, 2]], 0)[0], [1, 0, 0, 290, 1e5, 0.008]
        )
    template = ParcelInitialState(
        np.array([5e-8]), np.array([1e7]), 0.5, 1e5, 290, 0.005
    )
    track, trace = flow.parcel_trace(
        "air", [0, 0, 2], [0, 1, 2], template, provenance="uniform"
    )
    np.testing.assert_allclose(track.xyz[:, 0], [0, 1, 2])
    path = tmp_path / "air.csv"
    trace.save(path)
    trajectory = FlowFactory().get_strategy("trajectory_replay", {"path": path})
    np.testing.assert_array_equal(
        trajectory.trajectory("air").volume, trace.volume
    )
    grid = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 1)))
    with pytest.raises(TypeError):
        record(grid, trajectory)
    with pytest.raises(ValueError):
        trajectory.trajectory("other")
    with pytest.raises(ValueError):
        FlowFactory().get_strategy("uniform", {"vapor": 0})


def test_uniform_pressure_conversion():
    """Non-SI input converts through Pint or identifies the missing extra."""
    params = dict(PARAMS, pressure=1000, pressure_units="hPa")
    factory = FlowFactory()
    if find_spec("pint") is None:
        with pytest.raises(ImportError, match="Install pint"):
            factory.get_strategy("uniform", params)
    else:
        flow = factory.get_strategy("uniform", params)
        np.testing.assert_allclose(flow.sample([[0, 0, 0]], 0)[0, 4], 1e5)


def test_periodic_translation_and_numerical_spread(device):
    """Donor-cell displacement and known artificial variance under refinement."""
    errors = []
    for dx in (1.0, 0.5):
        n = int(64 / dx)
        grid = FlowGrid((n, 1, 1), ((0, 64), (0, 2), (0, 3)), PERIODIC)
        a = np.zeros((n, 1))
        a[int(58 / dx)] = 2
        flow = record(grid, times=(0, 9), device=device)
        run = GridRun(flow, GAS, a, device=device)
        run.advance()
        mass = run.snapshot()["state"][:, 0]
        displacement = (
            grid.centers[:, 0] - grid.centers[int(58 / dx), 0] + 32
        ) % 64 - 32
        mean = mass @ displacement / 2
        var = mass @ (displacement - mean) ** 2 / 2
        sub = np.ceil(9 / dx / 0.8)
        np.testing.assert_allclose(
            [mass.sum(), mean, var],
            [2, 9, 9 * dx * (1 - 9 / dx / sub)],
            atol=2e-12,
        )
        errors.append(var)
    assert errors[1] < errors[0]


def test_diffusion_puff(device):
    """A narrow impulse has exact second moments 2 K t in all active axes."""
    grid = FlowGrid((23, 21, 19), ((-11.5, 11.5), (-10.5, 10.5), (-9.5, 9.5)))
    k = np.array([0.24, 0.16, 0.10])
    f = record(
        grid,
        replace(WIND, velocity=(0, 0, 0)),
        times=(0, 2),
        mix=DirectionalMixing(k),
        device=device,
    )
    a = np.zeros((len(grid.volume), 1))
    a[len(a) // 2] = 3
    r = GridRun(f, GAS, a, device=device)
    r.advance()
    mass = r.snapshot()["state"][:, 0]
    assert mass.min() >= 0
    np.testing.assert_allclose(mass.sum(), 3)
    np.testing.assert_allclose(mass @ grid.centers, 0, atol=1e-13)
    np.testing.assert_allclose(mass @ grid.centers**2 / 3, 4 * k, rtol=1e-12)


def test_native_and_host_contract(device):
    """Native extensive conversion and host ownership with post-transport uptake."""
    grid = FlowGrid((2, 1, 1), ((0, 4), (0, 3), (0, 1)), PERIODIC)
    f = record(grid, times=(0, 1, 2), device=device)
    layout = InventoryLayout(("A", "B"), ("coarse",), ("dry", "condensed"))
    gas = GasData(
        ["A", "B"],
        np.array([0.1, 0.2]),
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([True, False]),
    )
    particles = ParticleData(
        masses=np.array([[[2.0, 0.0]], [[1.0, 2.0]]]),
        population=np.array([[5.0], [7.0]]),
        charge=np.zeros((2, 1)),
        density=np.ones(2),
        volume=np.ones(2),
        distribution_type="discrete",
    )
    a = layout.pack(grid, gas, particles)
    np.testing.assert_array_equal(a[0], [6, 12, 30, 60, 0])
    g, p = layout.unpack(grid, a, gas, particles)
    np.testing.assert_array_equal(g.concentration, gas.concentration)
    np.testing.assert_array_equal(p.masses, particles.masses)
    sink = Uptake("A", "coarse", "condensed", np.log(2))
    run = GridRun(f, layout, a, owner="host", uptake=sink, device=device)
    zeros = np.zeros_like(a)
    with pytest.raises(ValueError):
        run.advance()
    with pytest.raises(ValueError):
        run.advance(HostTransport(0, 0.5, a, zeros, zeros))
    assert run.index == 0
    host = HostTransport(0, 1, a[::-1].copy(), zeros, zeros)
    run.advance(host)
    end = run.snapshot()["state"]
    np.testing.assert_allclose(end[:, 0], host.inventories[:, 0] / 2)
    np.testing.assert_allclose(end[:, 4], host.inventories[:, 4] + end[:, 0])
    np.testing.assert_array_equal(end[:, 1:4], host.inventories[:, 1:4])
    local = GridRun(f, layout, a, device=device)
    with pytest.raises(ValueError):
        local.advance(host)
    local.advance()
    np.testing.assert_allclose(local.budget()["state"], a.sum(axis=0))
    invalid = a.copy()
    invalid[0, 2] = 0
    with pytest.raises(ValueError):
        GridRun(f, layout, invalid)


@pytest.mark.parametrize(
    "ends, gain, concentration",
    [
        (("open", "open"), [0, 0, 0, 0], [1, 1, 1, 1]),
        (("open", "closed"), [0, 0, 0, 1], [1, 1, 1, 2]),
        (("closed", "closed"), [-1, 0, 0, 1], [0.25, 0.75, 1, 2]),
    ],
)
def test_net_volume_gain_at_walls(ends, gain, concentration):
    """One second of wind moves one cell volume through each open face."""
    grid = FlowGrid((4, 1, 1), ((0, 4), (0, 1), (0, 1)), ends + ("closed",) * 4)
    forcing = record(grid)
    np.testing.assert_array_equal(forcing.net_volume_gain_fraction(), [gain])
    run = GridRun(forcing, GAS, grid.volume[:, None], inlet=1.0)
    run.advance()
    np.testing.assert_array_equal(
        run.snapshot()["state"][:, 0] / grid.volume, concentration
    )


def test_short_intervals_and_replay(tmp_path, device):
    """A short host advance records its actual time and paired volume exactly."""

    class ShortFlow(UniformFlow):
        def interval(self, grid, start, end, mixing, *, device="cpu"):
            return super().interval(
                grid, start, min(start + 0.5, end), mixing, device=device
            )

    grid = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 1)), OPEN)
    forcing = record(grid, ShortFlow(**PARAMS), device=device)
    np.testing.assert_array_equal(forcing.times, [0, 0.5, 1])
    path = tmp_path / "grid.npz"
    forcing.save(path)
    replay = FlowFactory().get_strategy("grid_replay", {"path": path})
    assert replay.identity == forcing.identity
    replayed = record(grid, replay)
    initial = np.array([[0.0], [1.0]])
    runs = [
        GridRun(f, GAS, initial, inlet=2.0, device=device)
        for f in (forcing, replayed)
    ]
    for r in runs:
        r.advance()
        r.advance()
    for k, v in runs[0].snapshot().items():
        np.testing.assert_array_equal(v, runs[1].snapshot()[k])
    budget = runs[0].budget()
    np.testing.assert_allclose(
        budget["state"], 1 + budget["imports"] - budget["exports"]
    )
    assert budget["imports"][0] == 2
    with pytest.raises(ValueError):
        replay.interval(grid, 0, 0.1)
    bad = forcing.frames[0].transfer.copy()
    bad[0, 1] += 1
    with pytest.raises(ValueError):
        GridReplay(grid, [replace(forcing.frames[0], transfer=bad)], "invalid")


def test_deposition_restart_and_escape(tmp_path, device):
    """Restart on either side of a pickup conserves mass, ID, charge and fate."""
    grid = FlowGrid(
        (4, 1, 2),
        ((0, 4), (0, 1), (0, 2)),
        ("open", "open", "closed", "closed", "deposit", "closed"),
    )
    f = record(grid, times=(0, 1, 2, 4), device=device)
    grain = Particle(
        "sand", "0", (0.25, 0.5, 0.5), 75e-6, 2600, 2, (0.03, 0.01), -2
    )
    dust = Particle(
        "dust", "7", (3.5, 0.5, 1.2), 5e-6, 2600, 3, (0.001, 0.002), 1
    )
    releases = [Release(grain, 1.0, 1), Release(dust, 0.0, -1)]

    def make():
        return GridRun(
            f,
            GAS,
            np.ones((8, 1)),
            releases=releases,
            bed=[0.1, 0.05],
            device=device,
        )

    reference = make()
    for _ in f.frames:
        reference.advance()
    for stop in (1, 2):
        r = make()
        for _ in range(stop):
            r.advance()
        p = tmp_path / "state.npz"
        r.checkpoint(p)
        r = make()
        r.restore(p)
        while r.index < len(f.frames):
            r.advance()
        for k, v in reference.snapshot().items():
            np.testing.assert_array_equal(v, r.snapshot()[k])
        s = r.snapshot()
        np.testing.assert_allclose(s["event_time"], [1.5, 0.5])
        np.testing.assert_allclose(
            s["world"], [[0.75, 0.5, 0], [4.0, 0.5, 1.2]]
        )
        np.testing.assert_array_equal(s["status"], [2, 3])
        b = r.budget()
        np.testing.assert_allclose(
            b["bed_mass"] + b["deposited"][2:], [0.1, 0.05]
        )
        np.testing.assert_allclose(b["escaped"], [3, 3, 0.003, 0.006])


def _reversing_run(device, boundaries, nz, dt, start, wind, slip):
    grid = FlowGrid((2, 1, nz), ((0, 2), (0, 1), (0, 2)), tuple(boundaries))
    frames = [
        UniformFlow(velocity, 290, 1e5, 0.005).interval(
            grid, t, t + dt, DirectionalMixing(), device=device
        )
        for t, velocity in [(0, wind), (dt, tuple(-v for v in wind))]
    ]
    forcing = GridReplay(grid, frames, "wind reversal")
    cell = int(start[0]) * nz + int(start[2] * nz / 2)
    grain = Particle("p", str(cell), start, 1e-6, 1000, 4, (1e-15,), -2)
    return GridRun(
        forcing,
        GAS,
        np.zeros((2 * nz, 1)),
        releases=[Release(grain, slip)],
        device=device,
    )


@pytest.mark.parametrize(
    "outlet, nz, start, wind, contact",
    [
        # East outlet at an internal layer face or the closed floor.
        (0, 2, (1.5, 0.5, 1.5), (1, 0, 0), (2, 0.5, 1)),
        (0, 2, (1.5, 0.5, 0.5), (1, 0, 0), (2, 0.5, 0)),
        # South outlet and bottom outlet, with the other axis on either
        # side of the outlet in traversal order.
        (1, 2, (0.5, 0.5, 1.5), (0, -1, 0), (0.5, 0, 1)),
        (2, 2, (0.5, 0.5, 0.5), (1, 0, 0), (1, 0.5, 0)),
        # No subdivision, a later layer crossing, and a one-ulp near miss.
        (0, 1, (1.5, 0.5, 1.5), (1, 0, 0), (2, 0.5, 1)),
        (0, 2, (1.5, 0.5, 1.625), (1, 0, 0), (2, 0.5, 1.125)),
        (0, 2, (np.nextafter(1.5, 0), 0.5, 1.5), (1, 0, 0), None),
    ],
    ids=["layer", "floor", "south", "bottom", "one-layer", "offset", "miss"],
)
def test_outlet_at_substep_end(
    tmp_path, device, outlet, nz, start, wind, contact
):
    """An outlet hit is final even when wind reverses after a restart."""
    boundaries = ["closed"] * 6
    boundaries[2 * outlet : 2 * outlet + 2] = ["open", "open"]

    def make():
        return _reversing_run(device, boundaries, nz, 0.5, start, wind, 1.0)

    def advance_and_check(run, time):
        assert run.advance() == time
        snapshot = run.snapshot()
        budget = run.budget()
        hit = contact is not None
        world = contact if hit else (start[0] + (1 - time), 0.5, 1.5 - time)
        np.testing.assert_array_equal(snapshot["ids"], ["p"])
        np.testing.assert_array_equal(snapshot["world"], [world])
        np.testing.assert_array_equal(snapshot["status"], [3 if hit else 1])
        np.testing.assert_array_equal(
            snapshot["event_time"], [0.5 if hit else -1]
        )
        payload = [4, -8, 4e-15]
        np.testing.assert_array_equal(budget["escaped"], payload if hit else 0)
        np.testing.assert_array_equal(budget["airborne"], 0 if hit else payload)
        np.testing.assert_array_equal(budget["deposited"], 0)
        np.testing.assert_array_equal(budget["pending"], 0)

    run = make()
    advance_and_check(run, 0.5)
    path = tmp_path / "outlet.npz"
    run.checkpoint(path)
    restored = make()
    restored.restore(path)
    for current in (run, restored):
        advance_and_check(current, 1.0)


@pytest.mark.parametrize(
    "nz, dt, x, z, wind, slip, deposit",
    [
        (1, 0.2, 1.76, 1.14, (1.2, 0, 0), 0.7, False),
        (2, 0.2, 1.76, 1.14, (1.2, 0, 0), 0.7, False),
        (1, 0.5, 1.45, 1.15, (1.1, 0, 0), 0.3, False),
        (2, 0.5, 1.45, 1.15, (1.1, 0, 0), 0.3, False),
        (1, 0.6, 1.22, 1.82, (1.3, 0, 0.3), 0.0, False),
        (2, 0.2, 1.14, 1.76, (-0.7, 0, 1.2), 0.0, True),
    ],
    ids=["coarse", "layer", "coarse-fma", "layer-fma", "closed-lid", "deposit"],
)
def test_uninterrupted_contact_time(
    tmp_path, device, nz, dt, x, z, wind, slip, deposit
):
    """Another face reached a few ulps earlier cannot delay absorption."""
    boundaries = ("closed",) * 5 + ("deposit",) if deposit else OPEN

    def make():
        return _reversing_run(
            device, boundaries, nz, dt, (x, 0.5, z), wind, slip
        )

    run = make()
    for i in (1, 2):
        assert run.advance() == i * dt
        snapshot = run.snapshot()
        np.testing.assert_array_equal(snapshot["status"], [2 if deposit else 3])
        np.testing.assert_array_equal(snapshot["event_time"], [dt])
        assert snapshot["world"][0, 2 if deposit else 0] == 2.0
        budget = run.budget()
        payload = [4, -8, 4e-15]
        np.testing.assert_array_equal(
            budget["escaped"], 0 if deposit else payload
        )
        np.testing.assert_array_equal(
            budget["deposited"], payload if deposit else 0
        )
        np.testing.assert_array_equal(budget["airborne"], 0)
        if i == 1:
            path = tmp_path / "decimal.npz"
            run.checkpoint(path)
            run = make()
            run.restore(path)


def test_outlet_miss_despite_rounded_position(device):
    """An arrival after dt can still round to the outlet coordinate."""
    wind = (np.nextafter(1.0, 0), 0, 0)
    run = _reversing_run(device, OPEN, 2, 0.5, (1.5, 0.5, 1.15), wind, 0.3)
    for x in (2.0, 1.5):
        run.advance()
        snapshot = run.snapshot()
        assert snapshot["world"][0, 0] == x
        np.testing.assert_array_equal(snapshot["status"], [1])
        np.testing.assert_array_equal(snapshot["event_time"], [-1])
        np.testing.assert_array_equal(run.budget()["escaped"], 0)


@pytest.mark.parametrize("dt", [0.25, 0.5])
@pytest.mark.parametrize("periodic", [False, True])
def test_outlet_before_simultaneous_wrap_or_layer(device, dt, periodic):
    """Keep the incident cell and coordinate for early and endpoint ties."""
    boundaries = (*OPEN[:4], "periodic", "periodic") if periodic else OPEN
    z = 0.25 if periodic else 1.25
    run = _reversing_run(
        device, boundaries, 2, dt, (1.75, 0.5, z), (1, 0, 0), 1.0
    )
    run.advance()
    snapshot = run.snapshot()
    np.testing.assert_array_equal(snapshot["event_time"], [0.25])
    np.testing.assert_array_equal(snapshot["world"], [[2, 0.5, z - 0.25]])
    np.testing.assert_array_equal(snapshot["cells"], [2 if periodic else 3])
    np.testing.assert_array_equal(run.budget()["escaped"], [4, -8, 4e-15])


@pytest.mark.parametrize(
    "speed, x, cell", [(1.0, 0.0, 0), (np.nextafter(1.0, 0), 2.0, 2)]
)
def test_wrap_and_settle_at_endpoint(tmp_path, device, speed, x, cell):
    """Only a computed seam hit wraps, even when both positions round to 2."""

    def make():
        return _reversing_run(
            device, PERIODIC, 2, 0.5, (1.5, 0.5, 1.5), (speed, 0, 0), 1.0
        )

    run = make()
    run.advance()
    path = tmp_path / "seam.npz"
    run.checkpoint(path)
    restored = make()
    restored.restore(path)
    for current in (run, restored):
        snapshot = current.snapshot()
        np.testing.assert_array_equal(snapshot["world"], [[x, 0.5, 1]])
        np.testing.assert_array_equal(snapshot["cells"], [cell])
        np.testing.assert_array_equal(snapshot["status"], [1])
        np.testing.assert_array_equal(snapshot["event_time"], [-1])
        current.advance()
        # Reversing at the wrapped seam crosses back at zero elapsed time.
        np.testing.assert_array_equal(current.snapshot()["cells"], [2])
        np.testing.assert_array_equal(
            current.snapshot()["world"], [[1.5, 0.5, 0.5]]
        )
        np.testing.assert_array_equal(
            current.budget()["airborne"], [4, -8, 4e-15]
        )


@pytest.mark.parametrize(
    "start, modes, world, cell, fate",
    [
        # East wrap, south wrap, layer crossing.
        (
            (1.75, 0.25, 1.25),
            ("periodic", "periodic", "closed"),
            (0, 2, 1),
            2,
            1,
        ),
        # Internal x, south wrap and closed floor.
        ((0.75, 0.25, 0.25), ("closed", "periodic", "closed"), (1, 2, 0), 6, 1),
        # Closed east wall, internal y and bottom wrap.
        ((1.75, 1.25, 0.25), ("closed", "closed", "periodic"), (2, 1, 2), 5, 1),
        # Either absorbing face stops all updates on the incident side.
        ((1.75, 0.25, 1.25), ("open", "periodic", "closed"), (2, 0, 1), 5, 3),
        (
            (1.75, 1.25, 0.25),
            ("periodic", "closed", "deposit"),
            (2, 1, 0),
            6,
            2,
        ),
    ],
)
def test_three_face_endpoint(device, start, modes, world, cell, fate):
    """Resolve a corner once, including an absorbing face on either axis."""
    boundaries = tuple(mode for mode in modes for _ in range(2))
    grid = FlowGrid((2, 2, 2), ((0, 2),) * 3, boundaries)
    wind = UniformFlow((1, -1, 0), 290, 1e5, 0.005)
    initial = np.ravel_multi_index(tuple(map(int, start)), grid.shape)
    grain = Particle("p", str(initial), start, 1e-6, 1000, 4, (1e-15,), -2)
    run = GridRun(
        record(grid, wind, (0, 0.25, 0.5), device=device),
        GAS,
        np.zeros((8, 1)),
        releases=[Release(grain, slip=1.0)],
        device=device,
    )
    run.advance()
    snapshot = run.snapshot()
    np.testing.assert_array_equal(snapshot["world"], [world])
    np.testing.assert_array_equal(snapshot["cells"], [cell])
    np.testing.assert_array_equal(snapshot["status"], [fate])
    np.testing.assert_array_equal(
        snapshot["event_time"], [-1 if fate == 1 else 0.25]
    )
    if fate != 1:
        run.advance()
        for key in ("world", "cells", "status", "event_time"):
            np.testing.assert_array_equal(run.snapshot()[key], snapshot[key])
    budget = run.budget()
    for code, name in enumerate(
        ("pending", "airborne", "deposited", "escaped")
    ):
        np.testing.assert_array_equal(
            budget[name], [4, -8, 4e-15] if code == fate else 0
        )


def test_earlier_bed_contact_precedes_outlet(device):
    """A grain that deposits after 0.25 s cannot reach the outlet at 0.5 s."""
    grid = FlowGrid(
        (2, 1, 1),
        ((0, 2), (0, 1), (0, 1)),
        ("open", "open", "closed", "closed", "deposit", "closed"),
    )
    grain = Particle(
        "p", "1", (1.5, 0.5, 0.25), 1e-6, 1000, 4, (1e-15, 2e-15), -2
    )
    run = GridRun(
        record(grid, times=(0, 0.5), device=device),
        GAS,
        np.zeros((2, 1)),
        releases=[Release(grain, 1.0)],
        device=device,
    )
    run.advance()
    snapshot = run.snapshot()
    np.testing.assert_array_equal(snapshot["event_time"], [0.25])
    np.testing.assert_array_equal(snapshot["world"], [[1.75, 0.5, 0]])
    budget = run.budget()
    np.testing.assert_array_equal(budget["deposited"], [4, -8, 4e-15, 8e-15])
    np.testing.assert_array_equal(budget["escaped"], 0)


@pytest.mark.parametrize("plane", ["xz", "xy"])
def test_extruded_grid(plane, device):
    """A slice and uniform extrusion produce identical concentrations."""
    dims = ([9, 1, 8], [9, 3, 8]) if plane == "xz" else ([9, 8, 1], [9, 8, 3])
    axis = 1 if plane == "xz" else 2
    results = []
    for shape in dims:
        bounds = ((0, 9), (0, 8), (0, 8))
        grid = FlowGrid(tuple(shape), bounds, PERIODIC)
        a = (1 + np.sin(grid.centers[:, 0]) ** 2) * grid.volume
        r = GridRun(
            record(
                grid, mix=DirectionalMixing((0.1, 0.02, 0.03)), device=device
            ),
            GAS,
            a[:, None],
            device=device,
        )
        r.advance()
        results.append(
            (r.snapshot()["state"][:, 0] / grid.volume).reshape(shape)
        )
    np.testing.assert_allclose(results[1], np.repeat(results[0], 3, axis=axis))


# Briggs open-country Table A-1 evaluated at 100, 305 and 505 metres.
WIDTHS = {
    "A": ((21.89082, 66.09955, 108.39669), (20.0, 61.0, 101.0)),
    "B": ((15.92060, 48.07240, 78.83396), (12.0, 36.6, 60.6)),
    "C": ((10.94541, 33.04978, 54.19835), (7.92118, 23.68820, 38.50239)),
    "D": ((7.96030, 24.03620, 39.41698), (5.59503, 15.15817, 22.85572)),
    "E": ((5.97022, 18.02715, 29.56273), (2.91262, 8.38296, 13.15675)),
    "F": ((3.98015, 12.01810, 19.70849), (1.55340, 4.47091, 7.01693)),
}


@pytest.mark.parametrize("stability", list(WIDTHS))
@pytest.mark.parametrize("axis", [1, 2])
def test_briggs_steady_grid(stability, axis, device):
    """At steady state both marginal widths approach tabulated rural curves."""
    inlet_sigma, first, last = WIDTHS[stability][axis - 1]
    # A six-sigma outer boundary isolates spreading from domain truncation.
    bounds = [(100, 510), (0, 1), (0, 1)]
    bounds[axis] = (-6 * last, 6 * last) if axis == 1 else (0, 6 * last)
    shape = [41, 1, 1]
    shape[axis] = 100 if axis == 1 else 50
    grid = FlowGrid(tuple(shape), tuple(bounds), OPEN)
    mix = StabilityMixing(stability, 0)
    wind = replace(WIND, velocity=(5.0, 0.0, 0.0))
    f = record(grid, wind, (0, 220), mix, device=device)
    cross = grid.centers[:, axis]
    inlet = np.exp(-0.5 * (cross / inlet_sigma) ** 2)[:, None, None]
    initial = np.zeros((len(cross), 1))
    r = GridRun(f, GAS, initial, inlet=inlet, device=device)
    r.advance()
    mass = r.snapshot()["state"][:, 0].reshape(41, -1)
    coords = cross.reshape(41, -1)
    # dx=10 m gives a half-cell (~5 m) longitudinal bias at steady state.
    for station, target in [(20, first), (40, last)]:
        width = np.sqrt(
            mass[station] @ coords[station] ** 2 / mass[station].sum()
        )
        assert width == pytest.approx(target, rel=0.022)


def test_dune_refinement(device):
    """Conserve a uniform tracer and converge to the continuous dune track."""
    sounding = Sounding(
        [0, 100], [290, 289], [1e5, 99000], [0.008, 0.006], [4, 4], [0, 0]
    )
    factory = FlowFactory()
    assert factory.get_strategy("sounding", {"sounding": sounding}).sample(
        [[0, 0, 50]], 0, device=device
    )[0, 3] == pytest.approx(289.5)
    flow = factory.get_strategy(
        "dune", dict(sounding=sounding, height=8, width=15, lid=100)
    )
    start = (-20.0, 0.5, float(flow.dune.ground(-20) + 2))
    expected = flow.dune.track(start, [0, 12], settling=0.4)
    assert expected.deposition_time is not None
    errors = []
    for n in (12, 96):
        edges = np.linspace(-30, 30, n + 1)
        grid = FlowGrid(
            (n, 1, 8),
            ((-30, 30), (0, 1), (0, 100)),
            ("open", "open", "closed", "closed", "deposit", "closed"),
            tuple(flow.dune.ground(edges)),
        )
        f = record(grid, flow, (0, 12), device=device)
        np.testing.assert_allclose(
            f.net_volume_gain_fraction(), 0, rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(
            f.frames[0].transfer.sum(axis=1), 0, atol=2e-12
        )
        i = np.searchsorted(edges, start[0], side="right") - 1
        p = Particle("dust", str(i * 8), start, 1e-5, 2600, 1, (0.001,), 0)
        run = GridRun(
            f,
            GAS,
            grid.volume[:, None],
            inlet=1,
            releases=[Release(p, 0.4)],
            device=device,
        )
        run.advance()
        s = run.snapshot()
        np.testing.assert_allclose(
            s["state"][:, 0] / grid.volume, 1, atol=2e-14
        )
        assert s["status"][0] == 2
        np.testing.assert_allclose(
            s["world"][0, 2], grid.ground(s["world"][0, 0]), atol=1e-13
        )
        errors.append(abs(s["world"][0, 0] - expected.xyz[-1, 0]))
    assert errors[1] < errors[0]
    assert errors[1] < 60 / 96


def test_full_array_cpu_cuda_parity():
    """Compare replay, every lane, particle state and ledgers at common times."""
    if not wp.is_cuda_available():
        pytest.skip("requires NVIDIA GPU")
    grid = FlowGrid(
        (9, 5, 4),
        ((0, 9), (0, 5), (0, 4)),
        ("open", "open", "periodic", "periodic", "deposit", "closed"),
    )
    mixing = DirectionalMixing((0.02, 0.03, 0.05))
    flow = UniformFlow((1.0, 0.5, 0.0), 290.0, 1e5, 0.008)
    layout = InventoryLayout(("organic",), ("fine",), ("dry", "organic"))
    a = np.zeros((len(grid.volume), 4))
    a[7] = [1e-9, 1e4, 1e-11, 0]
    p = Particle("cross", "0", (0.4, 0.7, 0.8), 1e-5, 2000, 3, (1e-12,), -1)
    runs = []
    for dev in ("cpu", "cuda:0"):
        f = record(grid, flow, (0, 0.7, 2, 5), mixing, device=dev)
        runs.append(
            GridRun(
                f,
                layout,
                a,
                uptake=Uptake("organic", "fine", "organic", 0.2),
                releases=[Release(p, 0.3, 1)],
                device=dev,
            )
        )
    for _ in range(3):
        for run in runs:
            run.advance()
        left, right = [run.snapshot() for run in runs]
        for key in (
            "state",
            "imports",
            "exports",
            "world",
            "cells",
            "status",
            "event_time",
        ):
            np.testing.assert_allclose(
                left[key], right[key], rtol=2e-12, atol=0
            )
        np.testing.assert_array_equal(left["ids"], right["ids"])
        budgets = [r.budget() for r in runs]
        for key, value in budgets[0].items():
            np.testing.assert_allclose(
                value, budgets[1][key], rtol=2e-12, atol=0
            )


def test_provider_reuses_buffer_and_host_error():
    """Copy accepted host buffers before requesting the next time."""
    g = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 1)))
    template = record(g).frames[0]
    buffer = template.air.copy()

    class Borrowed:
        def interval(self, grid, start, end, mixing, *, device):
            buffer[:, 3] = 290 + start
            return replace(template, start=start, end=end, air=buffer)

    f = record(g, Borrowed(), (0, 1, 2))
    assert f.frames[0].air[0, 3] == 290
    assert f.frames[1].air[0, 3] == 291
    a = np.ones((2, 1))
    run = GridRun(f, GAS, a, owner="host")
    with pytest.raises(ValueError, match="boundary transfers"):
        run.advance(HostTransport(0, 1, 2 * a, 0 * a, 0 * a))
    assert run.index == 0
    np.testing.assert_array_equal(run.snapshot()["state"], a)


@pytest.mark.parametrize("owner", ["particula", "host"])
def test_narrow_clock_uptake_and_flight(device, owner):
    """Use the accepted half-life while preserving the host's field inputs."""
    grid = FlowGrid((1, 1, 1), ((0, 2), (0, 1), (0, 1)))
    start, end = np.float16(2.0**-12), np.float16(1)
    dt = 1 - 2.0**-12
    frame = WIND.interval(grid, start, end, None)
    initial = np.array([[8e-6, 6, 0, 6e-17]])
    grain = Particle("p", "0", (0.5, 0.5, 0.5), 1e-6, 1000, 4, (1e-15,), -2)
    run = GridRun(
        GridReplay(grid, [frame], "narrow clock"),
        InventoryLayout(("gas",), ("fine",), ("product", "seed")),
        initial,
        releases=[Release(grain, 0)],
        uptake=Uptake("gas", "fine", "product", np.log(2) / dt),
        owner=owner,
        device=device,
    )
    host = None
    if owner == "host":
        zero = np.zeros_like(initial)
        host = HostTransport(start, end, initial, zero, zero)
    assert run.advance(host) == end
    state = run.snapshot()
    np.testing.assert_array_equal(state["world"], [[0.5 + dt, 0.5, 0.5]])
    np.testing.assert_allclose(
        state["state"], [[4e-6, 6, 4e-6, 6e-17]], rtol=4e-15, atol=0
    )
    np.testing.assert_array_equal(initial, [[8e-6, 6, 0, 6e-17]])


def test_substep_contact_time_at_nonzero_start(device):
    """The second step starts halfway between consecutive float16 times."""
    dt = 2.0**-10
    grid = FlowGrid((1, 1, 1), ((0, dt), (0, 1), (0, 1)), OPEN)
    frame = WIND.interval(grid, np.float16(1), np.float16(1 + dt), None)
    grain = Particle("p", "0", (dt / 4, 0.5, 0.5), 1e-6, 1000, 4, (1e-15,), -2)
    run = GridRun(
        GridReplay(grid, [frame], "short interval"),
        GAS,
        np.zeros((1, 1)),
        releases=[Release(grain, 0)],
        device=device,
    )
    run.advance()
    state = run.snapshot()
    np.testing.assert_array_equal(state["status"], [3])
    np.testing.assert_array_equal(state["event_time"], [1 + 0.75 * dt])
    np.testing.assert_array_equal(run.budget()["escaped"], [4, -8, 4e-15])


@pytest.mark.parametrize(
    "start,cells,units",
    [
        (0.0, 1, 3),
        (2.0**30, 1, 3),  # Second substep rounds up at the origin.
        (2.0**30, 1, 1),  # Second substep rounds down.
        (0.0, 8, 11),
        (2.0**30, 8, 11),  # Ten exactly representable substeps.
        (0.0, 5, 5),  # Seven exact substeps, but 6 * duration rounds.
        (np.longdouble(2**30), 1, 3),
    ],
)
def test_grid_escape_clock(tmp_path, device, start, cells, units):
    """A translated clock preserves interior and endpoint flights at 1 m/s."""
    from particula.coupling.flow_replay import LiveGrid

    unit = float(np.spacing(1.0 if cells == 5 else 2.0**30))
    if isinstance(start, np.longdouble):
        start += 0.75 * unit
        if start - 2**30 != 0.75 * unit:
            pytest.skip("longdouble has no extra precision on this platform")
    width = 1 + units * unit
    end = start + width
    grid = FlowGrid((cells, 1, 1), ((0, width), (0, 1), (0, 1)), OPEN)
    releases = [
        Release(
            Particle(name, "0", (x, 0.5, 0.5), 1e-6, 1000, 4, (1e-15,), -2), 0
        )
        for name, x in (("endpoint", 0), ("interior", 2 * unit))
    ]

    def make(forcing):
        return GridRun(
            forcing, GAS, np.zeros((cells, 1)), releases=releases, device=device
        )

    live = LiveGrid(grid, start, "clock")
    run = make(live)
    frame = WIND.interval(grid, start, end, None, device=device)
    assert run.advance_interval(frame) == end
    expected = run.snapshot()
    np.testing.assert_array_equal(
        expected["event_time"], [float(end), float(end - 2 * unit)]
    )
    np.testing.assert_array_equal(expected["status"], [3, 3])
    np.testing.assert_array_equal(expected["cells"], [cells - 1] * 2)
    np.testing.assert_array_equal(expected["world"], [[width, 0.5, 0.5]] * 2)

    path = tmp_path / "escape.npz"
    run.checkpoint(path)
    history = live.recording()
    resumed = make(LiveGrid(grid, start, "clock", history=history))
    resumed.restore(path)
    replay = make(history)
    assert replay.advance() == end
    for current in (run, resumed, replay):
        np.testing.assert_array_equal(
            current.budget()["escaped"], [8, -16, 8e-15]
        )
        actual = current.snapshot()
        for key, value in expected.items():
            np.testing.assert_array_equal(actual[key], value)

    with np.load(path) as archive:
        data = dict(archive)
    for bad in (
        np.nextafter(float(start), -np.inf),
        np.nextafter(float(end) + 1e-12, np.inf),
    ):
        data["event_time"][0] = bad
        np.savez(path, **data)
        with pytest.raises(ValueError, match="invalid particle event times"):
            resumed.restore(path)
        np.testing.assert_array_equal(
            resumed.snapshot()["event_time"], expected["event_time"]
        )
    if start == 0:
        # The legacy allowance is representable at this clock scale.
        for late in (end + 5e-13, end + 1e-12):
            data["event_time"][0] = late
            np.savez(path, **data)
            resumed.restore(path)
            assert resumed.snapshot()["event_time"][0] == late


@pytest.mark.parametrize("start", [0.0, 2.0**30, -0.25])
def test_interior_contact_near_clock_midpoint(device, start):
    """Round a westward flight once, including near cancellation at zero."""
    grid = FlowGrid((1, 1, 1), ((0, 0.275), (0, 1), (0, 1)), OPEN)
    wind = UniformFlow((-0.9, 0, 0), 290, 1e5, 0.005)
    forcing = record(grid, wind, (start, start + 0.5), device=device)
    # Contact falls in the second of three substeps. At 2**30 s it lies
    # just above a midpoint, which a rounded local offset can erase.
    x = float.fromhex("0x1.147b10ccccccdp-2")
    grain = Particle("p", "0", (x, 0.5, 0.5), 1e-6, 1000, 4, (1e-15,), -2)
    run = GridRun(
        forcing,
        GAS,
        np.zeros((1, 1)),
        releases=[Release(grain, 0)],
        device=device,
    )
    run.advance()
    state = run.snapshot()
    expected = float(Fraction(start) + Fraction(x) / Fraction(0.9))
    np.testing.assert_array_equal(state["event_time"], [expected])
    np.testing.assert_array_equal(state["world"], [[0, 0.5, 0.5]])
    np.testing.assert_array_equal(run.budget()["escaped"], [4, -8, 4e-15])


def test_large_finite_third_substep_contact(device):
    """The last launch offsets by two thirds of a finite 1e308 s interval."""
    grid = FlowGrid((1, 1, 1), ((0, 1e8), (0, 1), (0, 1)), OPEN)
    wind = UniformFlow((9e-301, 0, 0), 290, 1e5, 0.005)
    frame = wind.interval(grid, 0.0, 1e308, None)
    frame.transfer[0, 1] = 2 * grid.volume[0]  # Three transport substeps.
    grain = Particle("p", "0", (2e7, 0.5, 0.5), 1e-6, 1000, 4, (1e-15,), -2)
    run = GridRun(
        GridReplay(grid, [frame], "large interval"),
        GAS,
        np.zeros((1, 1)),
        releases=[Release(grain, 0)],
        device=device,
    )
    run.advance()
    state = run.snapshot()
    np.testing.assert_array_equal(state["status"], [3])
    np.testing.assert_allclose(state["event_time"], [8e7 / 9e-301], rtol=1e-15)


def test_particle_endpoint_beyond_float64(device):
    """Reject an infinite device clock even when the duration fits."""
    from particula.coupling.flow_replay import LiveGrid

    if np.finfo(np.longdouble).max == np.finfo(float).max:
        pytest.skip("longdouble has no extra range on this platform")
    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3)
    live = LiveGrid(grid, 1e308, "large endpoint")
    wind = UniformFlow((0, 0, 0), 290, 1e5, 0.005)
    frame = wind.interval(grid, 1e308, np.longdouble("2e308"), None)
    grain = Particle("p", "0", (0.5, 0.5, 0.5), 1e-6, 1000, 4, (1e-15,), -2)
    run = GridRun(
        live, GAS, np.zeros((1, 1)), releases=[Release(grain, 0)], device=device
    )
    with pytest.raises(ValueError, match="float64 particle interval"):
        run.advance_interval(frame)
    assert run.index == 0 and not live.frames
    assert run.advance_interval(replace(frame, end=1.5e308)) == 1.5e308


def test_unrepresentable_particle_step_is_retryable(device):
    """A two-step exchange cannot split the smallest float64 duration."""
    from particula.coupling.flow_replay import LiveGrid

    grid = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 1)))
    live = LiveGrid(grid, 0, "short interval")
    grain = Particle("p", "0", (0.5, 0.5, 0.5), 1e-6, 1000, 4, (1e-15,), -2)
    run = GridRun(
        live, GAS, np.eye(2, 1), releases=[Release(grain, 0, 0)], device=device
    )
    frame = WIND.interval(grid, 0.0, 1.0, None)
    tiny = replace(frame, end=np.finfo(float).smallest_subnormal)
    before = run.snapshot()
    with pytest.raises(ValueError, match="particle substep"):
        run.advance_interval(tiny)
    assert run.index == 0 and not live.frames and live.times == [0.0]
    after = run.snapshot()
    for key in before:
        np.testing.assert_array_equal(after[key], before[key])
    assert run.advance_interval(frame) == 1.0
    np.testing.assert_array_equal(run.snapshot()["state"], [[0.25], [0.75]])
    np.testing.assert_array_equal(run.snapshot()["cells"], [1])
    np.testing.assert_array_equal(run.budget()["airborne"], [4, -8, 4e-15])


@pytest.mark.parametrize("owner", ["particula", "host"])
@pytest.mark.parametrize("fraction", [0.25, 0.75])
def test_short_particle_duration_at_large_start(device, owner, fraction):
    """Subtract the accepted times before rounding the duration for Warp."""
    from particula.coupling.flow_replay import LiveGrid

    start = float(2**30)
    unit = np.spacing(start)
    end = np.longdouble(start) + fraction * unit
    if end - start != fraction * unit:
        pytest.skip("longdouble has no extra precision on this platform")
    grid = FlowGrid((1, 1, 1), ((0, 4 * unit), (0, 1), (0, 1)), OPEN)
    live = LiveGrid(grid, start, "short flight")
    # The outlet is 7/8 of one float64 spacing away at 1 m/s.
    x = (4 - 0.875) * unit
    grain = Particle("p", "0", (x, 0.5, 0.5), 1e-6, 1000, 4, (1e-15,), -2)
    zero = np.zeros((1, 1))
    run = GridRun(
        live,
        GAS,
        zero,
        releases=[Release(grain, 0)],
        owner=owner,
        device=device,
    )
    host = (
        HostTransport(start, end, zero, zero, zero) if owner == "host" else None
    )
    assert (
        run.advance_interval(WIND.interval(grid, start, end, None), host) == end
    )
    assert live.times[-1] == end
    state = run.snapshot()
    np.testing.assert_array_equal(
        state["world"], [[x + fraction * unit, 0.5, 0.5]]
    )
    np.testing.assert_array_equal(state["status"], [1])
    np.testing.assert_array_equal(state["event_time"], [-1])
    budget = run.budget()
    np.testing.assert_array_equal(budget["airborne"], [4, -8, 4e-15])
    np.testing.assert_array_equal(budget["escaped"], 0)


@pytest.mark.parametrize("owner", ["particula", "host"])
def test_live_particle_clock_preserves_accepted_endpoint(device, owner):
    """Continue from the exact boundary returned by the previous interval."""
    from particula.coupling.flow_replay import LiveGrid

    end = np.nextafter(np.longdouble(1), np.longdouble(2))
    if end == float(end):
        pytest.skip("longdouble has no extra precision on this platform")
    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3)
    live = LiveGrid(grid, 0, "extended host clock")
    wind = UniformFlow((0, 0, 0), 290, 1e5, 0.005)
    grain = Particle("p", "0", (0.5, 0.5, 0.5), 1e-6, 1000, 4, (1e-15,), -2)
    zero = np.zeros((1, 1))
    run = GridRun(
        live,
        GAS,
        zero,
        releases=[Release(grain, 0)],
        owner=owner,
        device=device,
    )
    start = 0.0
    for stop in (end, 2.0):
        frame = wind.interval(grid, start, stop, None)
        host = None
        if owner == "host":
            host = HostTransport(start, stop, zero, zero, zero)
            # Rounding either end of the shared boundary breaks the match.
            rounded = replace(host, start=float(start), end=float(stop))
            with pytest.raises(ValueError, match="endpoints must match"):
                run.advance_interval(frame, rounded)
        start = run.advance_interval(frame, host)
        assert start == live.times[-1] == stop
    assert run.index == 2 and live.frames[1].start == end
    np.testing.assert_array_equal(run.snapshot()["world"], [[0.5, 0.5, 0.5]])
    np.testing.assert_array_equal(run.budget()["airborne"], [4, -8, 4e-15])


@pytest.mark.parametrize("wide", [False, True])
def test_host_integer_clock_mismatch_is_retryable(wide):
    """Rounding either integer host boundary must not shorten a step."""
    from particula.coupling.flow_replay import LiveGrid

    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3)
    origin = 2**64 if wide else 2**53
    start = np.longdouble(origin) if wide else origin
    if start + 4 == start:
        pytest.skip("longdouble cannot resolve this clock")
    live = LiveGrid(grid, start, "integer seconds")
    run = GridRun(live, GAS, [[1.0]], owner="host")
    frame = WIND.interval(grid, start, start + 4, None)
    host = HostTransport(start, start + 4, [[2.0]], [[1.0]], [[0.0]])
    before = run.snapshot()
    for wrong in (
        replace(host, start=origin + 1),
        replace(host, end=origin + 3),
    ):
        with pytest.raises(ValueError):
            run.advance_interval(frame, wrong)
        assert run.index == 0 and not live.frames and live.times == [start]
        after = run.snapshot()
        for key, value in before.items():
            np.testing.assert_array_equal(after[key], value)
    assert run.advance_interval(frame, host) == start + 4
    np.testing.assert_array_equal(run.snapshot()["state"], [[2.0]])


@pytest.mark.parametrize("fraction", [0.25, 0.75, 1.0])
@pytest.mark.parametrize("start", [0.0, float(2**30)])
@pytest.mark.parametrize("owner", ["particula", "host"])
def test_replay_short_flight(tmp_path, device, fraction, start, owner):
    """Only a full spacing reaches the outlet, even after a host restart."""
    from particula.coupling.flow_replay import LiveGrid

    unit = np.spacing(float(2**30))
    end = np.longdouble(start) + fraction * unit
    if end - start != fraction * unit:
        pytest.skip("longdouble has no extra precision on this platform")
    grid = FlowGrid((1, 1, 1), ((0, 4 * unit), (0, 1), (0, 1)), OPEN)
    grain = Particle(
        "p", "0", (3.125 * unit, 0.5, 0.5), 1e-6, 1000, 4, (1e-15,), -2
    )
    initial = np.ones((1, 1))

    def transport(left, right):
        if owner == "host":
            zero = np.zeros_like(initial)
            return HostTransport(left, right, initial, zero, zero)
        return None

    def run(forcing):
        return GridRun(
            forcing,
            GAS,
            initial,
            releases=[Release(grain, 0, 0)],
            bed=[4e-15],
            owner=owner,
            device=device,
        )

    live = LiveGrid(grid, start, "flight")
    original = run(live)
    frame = WIND.interval(grid, start, end, None)
    host = transport(start, end)
    assert original.advance_interval(frame, host) == end
    prefix = live.recording()
    path = tmp_path / "forcing.npz"
    prefix.save(path)
    loaded = GridReplay.load(path)
    assert loaded.identity == prefix.identity
    assert loaded.times[1] - loaded.times[0] == fraction * unit
    assert loaded.interval(grid, start, end).end == end
    replay = run(loaded)
    assert replay.advance(host) == end
    saved = tmp_path / "offline.npz"
    run_prefix = run(prefix)
    run_prefix.advance(host)
    run_prefix.checkpoint(saved)
    restored = run(loaded)
    restored.restore(saved)
    checkpoint = tmp_path / "live.npz"
    original.checkpoint(checkpoint)
    resumed = run(LiveGrid(grid, start, "flight", history=loaded))
    resumed.restore(checkpoint)
    payload = [4, -8, 4e-15]
    expected = original.snapshot()
    for current in (original, replay, restored, resumed):
        budget = current.budget()
        np.testing.assert_array_equal(budget["pending"], 0)
        np.testing.assert_array_equal(budget["bed_mass"], 0)
        np.testing.assert_array_equal(
            budget["escaped"], payload if fraction == 1 else 0
        )
        np.testing.assert_array_equal(
            budget["airborne"], payload if fraction < 1 else 0
        )
        state = current.snapshot()
        for key, value in expected.items():
            np.testing.assert_array_equal(state[key], value)
    stop = start + 2 * unit
    for current in (original, resumed):
        current.advance_interval(
            WIND.interval(grid, end, stop, None), transport(end, stop)
        )
        np.testing.assert_array_equal(current.budget()["escaped"], payload)
    assert resumed.forcing.recording().identity == live.recording().identity


def test_replay_clock_history_collision(tmp_path):
    """Identical fields at distinct interior boundaries cannot share a checkpoint."""
    from particula.coupling.flow_replay import LiveGrid

    start = np.longdouble(2**30)
    step = np.spacing(float(start))
    if start + step / 4 == start:
        pytest.skip("longdouble has no extra precision on this platform")
    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3)
    still = UniformFlow((0, 0, 0), 290, 1e5, 0.005)
    first = start + step / 8
    a = record(grid, still, (first, start + step / 4, start + step))
    b = record(grid, still, (first, start + 3 * step / 8, start + step))
    assert a.identity != b.identity
    assert a.times[0] == first
    assert a.interval(grid, a.times[1], start + step) is a.frames[1]
    with pytest.raises(ValueError, match="endpoints"):
        a.interval(grid, start, start + step)
    live = LiveGrid(grid, first, a.provenance)
    assert live.start == first
    assert live.identity != LiveGrid(grid, start, a.provenance).identity
    original = GridRun(live, GAS, [[1]])
    for frame in a.frames:
        original.advance_interval(frame)
    checkpoint = tmp_path / "live.npz"
    original.checkpoint(checkpoint)
    path = tmp_path / "forcing.npz"
    a.save(path)
    loaded = GridReplay.load(path)
    assert loaded.identity == a.identity
    assert record(grid, loaded, (first, start + step)).identity == a.identity
    matching = LiveGrid(grid, first, a.provenance, history=loaded)
    GridRun(matching, GAS, [[1]]).restore(checkpoint)
    wrong = LiveGrid(grid, first, b.provenance, history=b)
    with pytest.raises(ValueError, match="time mismatch"):
        GridRun(wrong, GAS, [[1]]).restore(checkpoint)


@pytest.mark.parametrize("key", ["inlet", "inlet_mixing_ratio"])
def test_inlet_checkpoint_precision(device, tmp_path, key):
    """Old raw inlet bytes must not match newly converted trace forcing."""
    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3, OPEN)
    wind = UniformFlow((0.5, 0, 0), 290, 101325, 0)
    frames = [wind.interval(grid, t, t + 1, None) for t in (0, 1)]
    if key == "inlet_mixing_ratio":
        frames = [replace(f, dry_air_mass=np.ones(1)) for f in frames]
    replay = GridReplay(grid, frames, key)
    path = tmp_path / "inlet.npz"

    def make(inlet):
        return GridRun(replay, GAS, [[0.0]], device=device, **{key: inlet})

    def legacy(values):
        # Schema 1 recorded raw bytes without their dtype. Keep the actual
        # state but reproduce that signature using the same bytes as float64.
        run = make(values)
        run.advance()
        run.checkpoint(path)
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        meta = json.loads(str(data.pop("metadata")))
        meta.pop("inlet_dtype", None)
        meta.update(schema=1, signature=make(values.view(np.float64)).signature)
        np.savez(path, metadata=json.dumps(meta), **data)

    legacy(np.array([1], dtype=np.int64))
    tiny = np.finfo(float).smallest_subnormal
    for dtype in (object, np.dtype("f8").newbyteorder("S"), np.longdouble):
        if np.dtype(dtype) == np.float64:
            continue
        run = make(np.array([tiny], dtype=dtype))
        with pytest.raises(ValueError, match="checkpoint"):
            run.restore(path)
        assert run.index == 0
        np.testing.assert_array_equal(run.snapshot()["state"], 0)
        run.advance()
        run.advance()
        np.testing.assert_array_equal(run.snapshot()["state"], 0)

    native = np.array([0.25])
    swapped = native.astype(native.dtype.newbyteorder("S"))
    legacy(swapped)
    with pytest.raises(ValueError, match="checkpoint"):
        make(swapped).restore(path)
    legacy(native)
    resumed = make(native)
    resumed.restore(path)
    assert resumed.snapshot()["state"][0, 0] == 0.125
    resumed.advance()
    assert resumed.snapshot()["state"][0, 0] == 0.1875

    current = make(swapped)
    current.advance()
    current.checkpoint(path)
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    meta = json.loads(str(data.pop("metadata")))
    assert meta["schema"] == 2
    assert meta["inlet_dtype"] == native.dtype.str
    restored = make(np.array([0.25], dtype=object))
    restored.restore(path)
    restored.advance()
    np.testing.assert_array_equal(restored.snapshot()["state"], [[0.1875]])
    with pytest.raises(ValueError, match="checkpoint"):
        make(np.array([0.5])).restore(path)
    meta["inlet_dtype"] = swapped.dtype.str
    np.savez(path, metadata=json.dumps(meta), **data)
    with pytest.raises(ValueError, match="checkpoint"):
        make(native).restore(path)


@pytest.mark.parametrize("schema", [1, 2])
def test_replay_clock_legacy(tmp_path, schema):
    """Keep the original float64 time vector and checkpoint keys."""
    from particula.coupling.flow_replay import LiveGrid

    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3)
    mass = None if schema == 1 else np.ones(1)
    frame = replace(WIND.interval(grid, 0.0, 1.0, None), dry_air_mass=mass)
    replay = GridReplay(grid, [frame], "legacy")
    path = tmp_path / "legacy.npz"
    replay.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert json.loads(str(data["metadata"]))["schema"] == schema
        np.testing.assert_array_equal(
            data["time"], np.array([0.0, 1.0]), strict=True
        )
    loaded = GridReplay.load(path)
    assert loaded.identity == replay.identity
    # Pre-change identities hash the native byte order of the field arrays.
    if sys.byteorder == "little":
        assert (
            loaded.identity
            == {
                1: "1fc67c2634f0547532d56481a07b44d03f151e4cd5bce0354b4b075e5c22ad85",
                2: "161cdf1ec85c6874914f82b5d08da4b5a32eab55745761805c4c7698168faa76",
            }[schema]
        )
        assert LiveGrid(grid, 0, "legacy").identity == (
            "12d1004186f9491b027dbd4b83d6b0098ef8d87f079f8ee1161959605d13ed58"
        )


@pytest.mark.parametrize(
    "start", [np.longdouble("-0"), np.longdouble("0"), -0.0]
)
def test_replay_clock_signed_zero(tmp_path, start):
    """Rebind from the saved start without changing the live checkpoint key."""
    from particula.coupling.flow_replay import LiveGrid

    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3)
    live = LiveGrid(grid, start, "signed zero")
    original = GridRun(live, GAS, [[1]])
    original.advance_interval(WIND.interval(grid, start, 1.0, None))
    checkpoint = tmp_path / "live.npz"
    original.checkpoint(checkpoint)
    path = tmp_path / "prefix.npz"
    prefix = live.recording()
    prefix.save(path)
    loaded = GridReplay.load(path)
    assert np.signbit(loaded.times[0]) == np.signbit(start)
    assert loaded.identity == prefix.identity
    rebound = LiveGrid(grid, loaded.times[0], live.provenance, history=loaded)
    assert rebound.identity == live.identity
    resumed = GridRun(rebound, GAS, [[1]])
    resumed.restore(checkpoint)
    assert resumed.index == 1


def test_replay_precision_mixed_frames(tmp_path):
    """An extended prefix must not promote an ordinary frame's subtraction."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3)
    tiny = 2.0**-54
    first = replace(WIND.interval(grid, 0, tiny, None), dry_air_mass=np.ones(1))
    second = replace(first, start=tiny, end=1.0)
    prefix = replace(first, start=np.longdouble(0), end=np.longdouble(tiny))
    replay = GridReplay(grid, [prefix, second], "mixed")
    path = tmp_path / "mixed.npz"
    replay.save(path)
    loaded = GridReplay.load(path)
    assert loaded.identity == replay.identity
    assert loaded.frames[1].end - loaded.frames[1].start == 1.0
    assert loaded.frames[0].end == tiny
    np.testing.assert_array_equal(loaded.frames[1].dry_air_mass, [1.0])
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    meta = json.loads(str(arrays["metadata"]))
    assert meta["schema"] == 3
    meta["clock_format"][0] += 1
    np.savez(path, **{**arrays, "metadata": json.dumps(meta)})
    with pytest.raises(ValueError, match="incompatible extended grid clock"):
        GridReplay.load(path)
    # A different exponent still decodes to negative zero but is noncanonical.
    malformed = arrays["time"].copy()
    malformed[0, 0] = "-0p0"
    np.savez(path, **{**arrays, "time": malformed})
    with pytest.raises(ValueError, match="invalid extended grid time"):
        GridReplay.load(path)
    arrays["time"][0, 1] = "1p-99999"
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="invalid extended grid time"):
        GridReplay.load(path)


@pytest.mark.parametrize("end", [np.nan, np.inf, 0, 2**53 + 1, 1j, True])
def test_replay_clock_rejection(end):
    """Invalid or lossy seconds cannot commit a live frame."""
    from particula.coupling.flow_replay import LiveGrid

    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3)
    live = LiveGrid(grid, 0, "retry")
    run = GridRun(live, GAS, [[1]])
    frame = WIND.interval(grid, 0, 1, None)
    with pytest.raises(ValueError):
        run.advance_interval(replace(frame, end=end))
    assert not live.frames and run.index == 0
    assert run.advance_interval(frame) == 1.0


def test_live_step_replay_and_resume(tmp_path, device):
    """Bind before the next host time is known; restart from matching history."""
    from particula.coupling.flow_replay import LiveGrid

    grid = FlowGrid((4, 1, 1), ((0, 4), (0, 1), (0, 1)), PERIODIC)
    initial = np.eye(4, 1)
    live = LiveGrid(grid, 0, "test host")
    r = GridRun(live, GAS, initial, device=device)
    for start, end in [(0.0, 0.3), (0.3, 1.0)]:
        f = WIND.interval(grid, start, end, None, device=device)
        r.advance_interval(f)
        if start == 0:
            p = tmp_path / "live.npz"
            r.checkpoint(p)
            binding = LiveGrid(grid, 0, "test host", history=live.recording())
            r = GridRun(binding, GAS, initial, device=device)
            r.restore(p)
            live = binding
    archive = live.recording()
    offline = GridRun(archive, GAS, initial, device=device)
    for _ in archive.frames:
        offline.advance()
    np.testing.assert_array_equal(
        offline.snapshot()["state"], r.snapshot()["state"]
    )
    assert live.times == [0.0, 0.3, 1.0]
    with pytest.raises(ValueError):
        r.advance_interval(f)
    external = GridRun(
        LiveGrid(grid, 0, "host transport"),
        GAS,
        initial,
        owner="host",
        device=device,
    )
    f = archive.frames[0]
    transported = initial[::-1].copy()
    zero = initial * 0
    external.advance_interval(f, HostTransport(0, 0.3, transported, zero, zero))
    np.testing.assert_array_equal(external.snapshot()["state"], transported)


@pytest.mark.parametrize("sample_volume", [[1.0, 1.0], [4.0, 3.0], [0.25, 4.0]])
def test_native_inventory_round_trip_in_unequal_cells(sample_volume):
    """Each cell's physical volume independently converts densities to amounts."""
    grid = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 4)), bed=(0, 0, 2))
    layout = InventoryLayout(("A",), ("bin",), ("dry",))
    gas = GasData(
        ["A"], np.array([0.1]), np.array([[2.0], [3.0]]), np.array([True])
    )
    particles = ParticleData(
        masses=np.array([[[2.0]], [[3.0]]]),
        population=np.array([[5.0], [7.0]]) * np.array(sample_volume)[:, None],
        charge=np.zeros((2, 1)),
        density=np.ones(1),
        volume=np.array(sample_volume),
        distribution_type="discrete",
    )

    np.testing.assert_array_equal(grid.volume, [4, 3])
    inventory = layout.pack(grid, gas, particles)
    np.testing.assert_array_equal(inventory, [[8, 20, 40], [9, 21, 63]])
    restored_gas, restored_particles = layout.unpack(
        grid, inventory, gas, particles
    )
    np.testing.assert_array_equal(restored_gas.concentration, gas.concentration)
    np.testing.assert_array_equal(
        restored_particles.population, particles.population
    )
    np.testing.assert_array_equal(restored_particles.masses, particles.masses)

    np.testing.assert_array_equal(restored_particles.volume, sample_volume)
    particles.population[1, 0] = 0
    empty = layout.pack(grid, gas, particles)
    np.testing.assert_array_equal(empty[1], [9, 0, 0])
    _, restored = layout.unpack(grid, empty, gas, particles)
    np.testing.assert_array_equal(restored.masses, particles.masses)


def test_pack_preserves_occupancy_and_uptake_across_sample_volumes(device):
    """Equal densities give identical cell inventories and one half-life."""
    volume = 2.0**-80
    grid = FlowGrid((1, 1, 5), ((0, volume), (0, 1), (0, 5)))
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    gas = GasData(["gas"], [0.1], np.ones((5, 1)), [True])
    samples = np.exp2([0, 990, 995, 1000, 1000])
    particles = ParticleData(
        masses=np.tile([2.0**-50, 0.0], (5, 1, 1)),
        population=samples[:, None].copy(),
        charge=np.zeros((5, 1)),
        density=np.full(2, 1000.0),
        volume=samples,
        distribution_type="discrete",
    )
    particles.population[-1] = 0
    with np.errstate(all="raise"):
        initial = layout.pack(grid, gas, particles)
    expected = np.tile([volume, volume, 2.0**-130, 0.0], (5, 1))
    expected[-1, 1:] = 0
    np.testing.assert_array_equal(initial, expected)

    still = replace(WIND, velocity=(0, 0, 0))
    run = GridRun(
        record(grid, still, device=device),
        layout,
        initial,
        uptake=Uptake("gas", "fine", "product", np.log(2)),
        device=device,
    )
    run.advance()
    expected[:-1, 0] = expected[:-1, 3] = 2.0**-81
    np.testing.assert_allclose(
        run.snapshot()["state"], expected, rtol=1e-15, atol=0
    )


def test_pack_extreme_ratios_and_subnormal_counts():
    """Preserve finite counts even with overflowing or rounded volume ratios."""
    grid, layout, gas, particles = _seed_column()
    grid = FlowGrid(grid.shape, ((0, 0.5), (0, 1), (0, 40)))
    tiny = np.finfo(float).smallest_subnormal
    large = 1.5 * 2.0**1023
    particles.volume[:3] = [tiny, large, 1.0]
    particles.population[:3, 0] = [tiny, large, 2 * tiny]
    particles.masses[:, 0, 0] = 1
    particles.volume[-1] = tiny  # Empty bin with overflowing volume ratio.
    with np.errstate(all="raise"):
        inventory = layout.pack(grid, gas, particles)
    np.testing.assert_array_equal(
        inventory[:3, 1:3], [[0.5, 0.5], [0.5, 0.5], [tiny, tiny]]
    )
    np.testing.assert_array_equal(inventory[3:, 1:], 0)


def test_pack_rounds_cell_count_once():
    """Rounding 1/10 first can lift an exact half unit above the zero tie."""
    grid, layout, gas, particles = _seed_column()
    grid = FlowGrid(grid.shape, ((0, 1), (0, 1), (0, 40)))
    tiny = np.finfo(float).smallest_subnormal
    particles.volume[0] = 10.0
    particles.masses[0, 0, 0] = 1.0
    particles.population[0, 0] = 5 * tiny
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="cell count"):
            layout.pack(grid, gas, particles)
        particles.population[0, 0] = 6 * tiny
        inventory = layout.pack(grid, gas, particles)
    np.testing.assert_array_equal(inventory[0, 1:], [tiny, tiny, 0])


@pytest.mark.parametrize(
    "population, sample",
    [(1.0, np.finfo(float).smallest_subnormal), (2.0**-1000, 2.0**1000)],
)
def test_pack_rejects_unrepresentable_cell_count(population, sample):
    """An occupied native bin must give a finite positive cell count."""
    grid, layout, gas, particles = _seed_column()
    particles.population[0, 0] = population
    particles.volume[0] = sample
    with (
        np.errstate(all="raise"),
        pytest.raises(ValueError, match="cell count"),
    ):
        layout.pack(grid, gas, particles)
    assert particles.population[0, 0] == population


@pytest.mark.parametrize("scale", [1.0, 2.0**512])
def test_pack_rechecks_material_just_below_overflow(scale):
    """Two rounded factors can hide overflow of the final material mass."""
    grid, layout, gas, particles = _seed_column()
    width = 1.2132430839780066
    grid = FlowGrid(grid.shape, ((0, width), (0, 1), (0, 40)))
    particles.volume[0] = 1.9986767590974097
    # Shift the exponent from count to mass so only the material is
    # near overflow in the second case, with the same exact product.
    particles.population[0, 0] = np.finfo(float).max / scale
    mass = 1.64738359978456 * scale
    particles.masses[0, 0, 0] = mass
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="material"):
            layout.pack(grid, gas, particles)
        particles.masses[0, 0, 0] = np.nextafter(mass, 0.0)
        inventory = layout.pack(grid, gas, particles)
    assert inventory[0, 2] == np.nextafter(np.finfo(float).max, 0.0)


def test_pack_rounds_material_from_unrounded_cell_count():
    """A quarter of five subnormal units still carries a half-kg tracer."""
    grid, layout, gas, particles = _seed_column()
    grid = FlowGrid(grid.shape, ((0, 1), (0, 1), (0, 40)))
    tiny = np.finfo(float).smallest_subnormal
    particles.volume[0] = 4
    particles.population[0, 0] = 5 * tiny
    particles.masses[0, 0] = [1.0, 0.5]
    with np.errstate(all="raise"):
        inventory = layout.pack(grid, gas, particles)
        # The exact count is 1.25 units and the tracer is 0.625 units.
        np.testing.assert_array_equal(inventory[0, 1:], [tiny, tiny, tiny])
        particles.population[0, 0] = 4 * tiny
        with pytest.raises(ValueError, match="material"):
            layout.pack(grid, gas, particles)


def test_pack_checks_trace_material_with_normal_cell_count():
    """A rounded count of 0.1 lifts a half-unit tracer above the zero tie."""
    grid, layout, gas, particles = _seed_column()
    grid = FlowGrid(grid.shape, ((0, 1), (0, 1), (0, 40)))
    tiny = np.finfo(float).smallest_subnormal
    particles.volume[0] = 10
    particles.population[0, 0] = 1
    particles.masses[0, 0] = [1.0, 5 * tiny]
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="material"):
            layout.pack(grid, gas, particles)
        particles.masses[0, 0, 1] = 6 * tiny
        inventory = layout.pack(grid, gas, particles)
    np.testing.assert_array_equal(inventory[0, 1:], [0.1, 0.1, tiny])


def test_pack_requires_reconstructible_particle_mass():
    """Rounding the cell count down must not hide per-particle overflow."""
    grid, layout, gas, particles = _seed_column()
    grid = FlowGrid(grid.shape, ((0, 1), (0, 1), (0, 40)))
    particles.volume[0] = 4
    particles.population[0, 0] = 5 * np.finfo(float).smallest_subnormal
    particles.masses[0, 0, 0] = np.finfo(float).max
    # The cell count rounds from 1.25 subnormal units to one. Dividing
    # the finite cell mass by that stored count would give 1.25 * max.
    with (
        np.errstate(all="raise"),
        pytest.raises(ValueError, match="per-particle"),
    ):
        layout.pack(grid, gas, particles)


def test_gas_only_native_inventory_preserves_empty_particle_axes():
    """Transport the gas mass in cells without particle or material lanes."""
    grid = FlowGrid((1, 1, 1), ((0, 2), (0, 1), (0, 4)))
    layout = InventoryLayout(("A",))
    gas = GasData(["A"], np.array([0.1]), np.array([[3.0]]), np.array([True]))
    particles = ParticleData(
        masses=np.empty((1, 0, 0)),
        population=np.empty((1, 0)),
        charge=np.empty((1, 0)),
        density=np.empty(0),
        volume=np.array([0.25]),
        distribution_type="discrete",
    )
    lanes = layout.pack(grid, gas, particles)
    np.testing.assert_array_equal(lanes, [[24.0]])
    restored_gas, restored = layout.unpack(grid, lanes, gas, particles)
    np.testing.assert_array_equal(restored_gas.concentration, [[3.0]])
    assert restored.masses.shape == (1, 0, 0)
    assert restored.population.shape == (1, 0)


def _seed_column():
    grid = FlowGrid((1, 1, 40), ((0, 25), (0, 25), (0, 1000)), ("closed",) * 6)
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    gas = GasData(["gas"], [0.18], np.full((40, 1), 1e-6), [True])
    counts = np.zeros((40, 1))
    counts[0] = 1e8
    mass = np.zeros((40, 1, 2))
    mass[:, 0, 0] = 1400 * np.pi / 6 * (30e-9) ** 3
    particles = ParticleData(
        masses=mass,
        population=counts,
        charge=np.zeros_like(counts),
        density=np.array([1400.0, 1200.0]),
        volume=grid.volume.copy(),
        distribution_type="discrete",
    )
    return grid, layout, gas, particles


@pytest.mark.parametrize(
    "uptake, accepted, error",
    [
        (None, 35, "same bins"),
        (Uptake("gas", "fine", "product", 0.01), 36, "per-particle mass"),
    ],
)
def test_dilute_column_restart(device, tmp_path, uptake, accepted, error):
    """Reject the first unrepresentable tail without discarding any inventory."""
    grid, layout, gas, particles = _seed_column()
    initial = layout.pack(grid, gas, particles)
    replay = record(
        grid,
        UniformFlow((0, 0, 0), 298.15, 101325, 0.008),
        np.arange(39),
        DirectionalMixing((0, 0, 1e-6)),
    )
    run = GridRun(replay, layout, initial, uptake=uptake, device=device)
    for step in range(1, accepted + 1):
        run.advance()
        state = run.snapshot()["state"]
        occupied = state[:, 1] > 0
        np.testing.assert_array_equal(
            occupied, np.any(state[:, 2:] > 0, axis=1)
        )
        # Each step reaches one new cell, even for subnormal counts.
        assert occupied[step]
        _, native = layout.unpack(grid, state, gas, particles)
        native.validate_representation()
        np.testing.assert_array_equal(native.population[:, 0], state[:, 1])
        totals = state.sum(axis=0)
        np.testing.assert_allclose(
            totals[1:3], initial[0, 1:3], rtol=5e-15, atol=0
        )
        np.testing.assert_allclose(
            totals[0] + totals[3], 0.625, rtol=5e-15, atol=0
        )

    if uptake:
        # The leading cell still receives a full second of uptake even
        # though its count is subnormal. No neighboring product reaches it
        # except by the 1.6e-9 fraction mixed in from the previous cell.
        assert 0 < state[accepted, 1] < np.finfo(float).tiny
        assert state[accepted, 3] == pytest.approx(
            initial[0, 0] * -np.expm1(-0.01), rel=2e-9, abs=0
        )
    with pytest.raises(ValueError, match=error):
        run.advance()
    assert run.index == accepted
    np.testing.assert_array_equal(run.snapshot()["state"], state)
    path = tmp_path / "tail.npz"
    run.checkpoint(path)
    restored = GridRun(replay, layout, initial, uptake=uptake, device=device)
    restored.restore(path)
    assert restored.index == accepted
    np.testing.assert_array_equal(restored.snapshot()["state"], state)


def test_mass_without_count_rejects_live_interval(device):
    """Two half-cell substeps round the smallest count away but move mass."""
    from particula.coupling.flow_replay import LiveGrid

    grid = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 1)), OPEN)
    live = LiveGrid(grid, 0, "open row")
    frame = WIND.interval(grid, 0, 1, None)
    layout = InventoryLayout(("gas",), ("fine",), ("seed",))
    particle = Particle(
        "grain", "0", (0.5, 0.5, 0.5), 1e-5, 2000, 3, (1e-12,), 0
    )
    run = GridRun(
        live,
        layout,
        [[0, np.nextafter(0.0, 1.0), 1e-17], [1, 0, 0]],
        inlet=[1, 0, 0],
        releases=[Release(particle, 0, 0)],
        device=device,
    )
    before = run.snapshot()
    with pytest.raises(ValueError, match="same bins"):
        run.advance_interval(frame)
    assert run.index == 0 and not live.frames and live.times == [0.0]
    after = run.snapshot()
    for key in before:
        np.testing.assert_array_equal(after[key], before[key])


@pytest.mark.parametrize(
    "tail", [[3.568e-318, 0, 1.55e-4], [4, 1, np.nextafter(0.0, 1.0)]]
)
def test_unpack_rejects_unrepresentable_particle_mass(tail):
    """Reject overflow and disappearance of an individual material."""
    grid, layout, gas, particles = _seed_column()
    state = layout.pack(grid, gas, particles)
    state[-1, 1:] = tail
    with pytest.raises(ValueError, match="per-particle mass"):
        layout.unpack(grid, state, gas, particles)


def test_unpack_checks_total_mass_per_particle():
    """Two finite material masses can overflow a particle's total mass."""
    grid, layout, gas, particles = _seed_column()
    state = layout.pack(grid, gas, particles)
    state[0, 1:] = [1e-308, 1, 1]
    with np.errstate(over="raise"):
        with pytest.raises(ValueError, match="per-particle mass"):
            layout.unpack(grid, state, gas, particles)

        state[0, 1] = 2e-308
        _, native = layout.unpack(grid, state, gas, particles)
        assert native.total_mass[0, 0] == pytest.approx(1e308, rel=1e-15)
        assert np.isfinite(native.effective_density).all()
        np.testing.assert_array_equal(native.masses[1:], particles.masses[1:])


def test_uptake_rejects_overflowing_total_mass(device):
    """Each material would give 1e308 kg per particle after uptake."""
    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3, ("closed",) * 6)
    replay = record(grid, UniformFlow((0, 0, 0), 298.15, 101325, 0.008))
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    run = GridRun(
        replay,
        layout,
        [[2, 1e-308, 1, 0]],
        uptake=Uptake("gas", "fine", "product", np.log(2)),
        device=device,
    )
    before = run.snapshot()
    with pytest.raises(ValueError, match="per-particle mass"):
        run.advance()
    assert run.index == 0
    after = run.snapshot()
    for key in before:
        np.testing.assert_array_equal(after[key], before[key])


def test_uptake_rejects_order_dependent_mass_overflow(device):
    """Tiny additions can vanish in a serial sum but overflow a pairwise sum."""
    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3, ("closed",) * 6)
    replay = record(grid, UniformFlow((0, 0, 0), 298.15, 101325, 0.008))
    materials = tuple(f"m{i}" for i in range(8))
    layout = InventoryLayout(("gas",), ("fine",), materials)
    count = np.finfo(float).tiny
    # Half the gas gives float64.max kg per particle. Each trace material
    # adds a quarter of the spacing at that limit.
    gas = 2 * (np.finfo(float).max * count)
    initial = np.array([[gas, count, 0, *([2.0**-53] * 7)]])
    run = GridRun(
        replay,
        layout,
        initial,
        uptake=Uptake("gas", "fine", "m0", np.log(2)),
        device=device,
    )
    with pytest.raises(ValueError, match="per-particle mass"):
        run.advance()
    assert run.index == 0
    np.testing.assert_array_equal(run.snapshot()["state"], initial)


@pytest.mark.parametrize("case", ["below", "limit", "above", "two"])
def test_finite_mass_sum_margin(device, case):
    """Test adjacent finite totals and the two-material maximum."""
    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3, ("closed",) * 6)
    replay = record(grid, UniformFlow((0, 0, 0), 298.15, 101325, 0.008))
    layout = InventoryLayout(("gas",), ("fine",), ("a", "b", "c"))
    info = np.finfo(float)
    count = info.tiny
    limit = info.max * (1 - 2 * info.eps)
    dominant = {
        "below": np.nextafter(limit, 0),
        "limit": limit,
        "above": np.nextafter(limit, np.inf),
        "two": info.max,
    }[case]
    # The trace contributions of 1 kg per particle round away, leaving
    # a finite sum even for the first float above the three-material limit.
    initial = np.array(
        [
            [
                2 * (dominant * count),
                count,
                0,
                count,
                0 if case == "two" else count,
            ]
        ]
    )
    run = GridRun(
        replay,
        layout,
        initial,
        uptake=Uptake("gas", "fine", "a", np.log(2)),
        device=device,
    )
    if case == "above":
        with pytest.raises(ValueError, match="per-particle mass"):
            run.advance()
        assert run.index == 0
        np.testing.assert_array_equal(run.snapshot()["state"], initial)
    else:
        run.advance()
        expected = initial.copy()
        expected[0, 0] = expected[0, 2] = dominant * count
        np.testing.assert_array_equal(run.snapshot()["state"], expected)


def test_saturated_uptake_live_and_recorded(device):
    """A finite rate times a long interval can exceed the float64 range."""
    from particula.coupling.flow_replay import LiveGrid

    grid = FlowGrid((1, 1, 1), ((0, 1),) * 3, ("closed",) * 6)
    flow = UniformFlow((0, 0, 0), 298.15, 101325, 0.008)
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    for source in (LiveGrid(grid, 0, "still"), record(grid, flow, (0.0, 10.0))):
        run = GridRun(
            source,
            layout,
            [[1, 1, 1, 0]],
            uptake=Uptake("gas", "fine", "product", 1e308),
            device=device,
        )
        with np.errstate(over="raise", invalid="raise"):
            if isinstance(source, LiveGrid):
                run.advance_interval(flow.interval(grid, 0.0, 10.0, None))
            else:
                run.advance()
        np.testing.assert_array_equal(run.snapshot()["state"], [[0, 1, 1, 1]])


def test_half_cell_export_of_subnormal_inventory(device):
    """Both the remaining and exported halves fit exactly in float64."""
    grid = FlowGrid((1, 1, 1), ((0, 25),) * 3, OPEN)
    flow = UniformFlow((12.5, 0, 0), 298.15, 101325, 0.008)
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    tiny = np.finfo(float).smallest_subnormal
    half = np.array([[0.5, tiny, tiny, 0]])
    run = GridRun(record(grid, flow), layout, 2 * half, device=device)
    with np.errstate(under="raise"):
        run.advance()
    result = run.snapshot()
    np.testing.assert_array_equal(result["state"], half)
    np.testing.assert_array_equal(result["exports"], half)
    np.testing.assert_array_equal(result["imports"], 0)


@pytest.mark.parametrize(
    "initial, expected",
    [
        ([[1], [1e300]], [[0.5], [5e299]]),
        ([[1], [1e300], [1]], [[0.5], [5e299], [5e299]]),
        ([[1e300]], [[1e300]]),
        (
            [[1, 1, 1, 0], [1e300, 1, 1, 0]],
            [[0.5, 0.5, 0.5, 0], [5e299, 1, 1, 0]],
        ),
    ],
)
def test_half_cell_transfer_without_finite_donor_density(
    device, initial, expected
):
    """Half a finite inventory fits even when its concentration overflows."""
    cells = len(initial)
    grid = FlowGrid(
        (cells, 1, 1),
        ((0, cells * 1e-4), (0, 1e-4), (0, 1e-4)),
        PERIODIC if cells == 1 else OPEN,
    )
    flow = UniformFlow((5e-5, 0, 0), 298.15, 101325, 0.008)
    layout = (
        GAS
        if len(initial[0]) == 1
        else InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    )
    run = GridRun(record(grid, flow), layout, initial, device=device)
    with np.errstate(over="raise", invalid="raise"):
        run.advance()
    state = run.snapshot()
    np.testing.assert_allclose(state["state"], expected, rtol=2e-15, atol=0)
    np.testing.assert_allclose(
        (state["state"] + state["exports"]).sum(axis=0),
        np.sum(initial, axis=0),
        rtol=2e-15,
        atol=0,
    )


def test_half_cell_internal_transfer_of_subnormal_inventory(device):
    """Keep both halves even if the donor's count per m³ rounds to zero."""
    grid = FlowGrid((2, 1, 1), ((0, 50), (0, 25), (0, 25)), OPEN)
    flow = UniformFlow((12.5, 0, 0), 298.15, 101325, 0.008)
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    tiny = np.finfo(float).smallest_subnormal
    half = np.array([0.5, tiny, tiny, 0])
    run = GridRun(
        record(grid, flow), layout, [2 * half, np.zeros(4)], device=device
    )
    with np.errstate(under="raise"):
        run.advance()
    np.testing.assert_array_equal(run.snapshot()["state"], [half, half])


@pytest.mark.parametrize("cells", [1, 2])
@pytest.mark.parametrize("gas_only", [False, True])
def test_zero_exchange_needs_no_donor_concentration(device, cells, gas_only):
    """A stationary inventory needs no division by the tiny cell volume."""
    grid = FlowGrid(
        (cells, 1, 1),
        ((0, cells * 1e-4), (0, 1e-4), (0, 1e-4)),
        ("closed",) * 6,
    )
    replay = record(grid, UniformFlow((0, 0, 0), 298.15, 101325, 0.008))
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    initial = np.tile([1e300, 1, 1, 0], (cells, 1))
    if gas_only:
        layout, initial = GAS, initial[:, :1].copy()
    run = GridRun(replay, layout, initial, device=device)
    with np.errstate(over="raise", invalid="raise"):
        run.advance()
    assert run.index == 1
    np.testing.assert_array_equal(run.snapshot()["state"], initial)


def _trace_box(volume):
    """One occupied cell with matching physical and sample volumes."""
    grid = FlowGrid((1, 1, 1), ((0, volume), (0, 1), (0, 1)))
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    gas = GasData(["gas"], [0.18], np.ones((1, 1)), [True])
    particles = ParticleData(
        masses=np.array([[[1.0, 0.0]]]),
        population=np.ones((1, 1)),
        charge=np.zeros((1, 1)),
        density=np.ones(2),
        volume=grid.volume.copy(),
        distribution_type="discrete",
    )
    return grid, layout, gas, particles


@pytest.mark.parametrize("volume", [1.5, 0.7, 0.3])
@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_pack_after_strong_uptake(device, volume, policy):
    """The subnormal gas survives conversion to kg/m³ and back to kg."""
    grid, layout, gas, particles = _trace_box(volume)
    still = UniformFlow((0, 0, 0), 290, 101325, 0)
    run = GridRun(
        record(grid, still, (0, 715)),
        layout,
        [[1, 1, 1, 0]],
        uptake=Uptake("gas", "fine", "product", 1.0),
        device=device,
    )
    run.advance()
    state = run.snapshot()["state"]
    assert state[0, 0] == float(Decimal(-715).exp())
    with np.errstate(under=policy):
        settings = np.geterr()
        native = layout.unpack(grid, state, gas, particles)
        packed = layout.pack(grid, *native)
        assert np.geterr() == settings
    np.testing.assert_array_equal(packed, state)


@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_wide_trace_inventory(device, policy):
    """Reinitialize from the 70% share retained after a host export."""
    grid, layout, gas, particles = _trace_box(1.0)
    survivor = float(Decimal(-715).exp())
    wide = np.array([[survivor, 1, 1, 1]], dtype=np.longdouble)
    with np.errstate(under="ignore"):
        wide *= np.longdouble("0.7")
    retained = float(Decimal(survivor) * Decimal("0.7"))
    expected = [[retained, 0.7, 0.7, 0.7]]
    replay = record(grid)
    with np.errstate(under=policy):
        settings = np.geterr()
        validated = layout.validate(wide, 1)
        native, _ = layout.unpack(grid, wide, gas, particles)
        run = GridRun(replay, layout, wide, device=device, inlet=wide)
        assert np.geterr() == settings
    np.testing.assert_array_equal(validated, expected)
    assert native.concentration[0, 0] == retained
    inlet = run.inlet.numpy() if run.gpu else run.inlet
    assert inlet.dtype == np.float64
    np.testing.assert_array_equal(inlet[:, 0], expected)
    np.testing.assert_array_equal(run.snapshot()["state"], expected)


@pytest.mark.parametrize("dtype", [np.float64, np.longdouble])
def test_pack_rejects_gas_range_loss(dtype):
    """Rounding a nonzero concentration to zero kg loses the entire gas."""
    grid, layout, gas, particles = _trace_box(0.3)
    gas.concentration = np.array(
        [[np.finfo(float).smallest_subnormal]], dtype=dtype
    )
    with np.errstate(under="raise"):
        with pytest.raises(ValueError, match="gas inventory"):
            layout.pack(grid, gas, particles)


def test_wide_trace_inventory_rejects_invalid_lanes():
    """A cast cannot hide negative traces or admit an unoccupied bin."""
    layout = InventoryLayout(("gas",), ("fine",), ("seed",))
    wide = np.ones((1, 3), dtype=np.longdouble)
    with np.errstate(under="raise"):
        wide[0, 0] = -np.finfo(np.longdouble).smallest_subnormal
        with pytest.raises(ValueError, match="invalid grid inventories"):
            layout.validate(wide, 1)
        wide[0] = [3.016097934134e-311, 0, 1]
        with pytest.raises(ValueError, match="same bins"):
            layout.validate(wide, 1)


@pytest.mark.skipif(
    bool(np.finfo(np.longdouble).minexp >= np.finfo(float).minexp),
    reason="requires a wider exponent range",
)
@pytest.mark.parametrize("policy", ["ignore", "warn", "raise"])
@pytest.mark.parametrize(
    "lanes", [(0,), (1, 2), (3,)], ids=["gas", "bin", "product"]
)
def test_initial_inventory_preserves_nonzero_lanes(device, policy, lanes):
    """Reject loss of gas, a whole occupied bin or a single material."""
    grid, layout, _, _ = _trace_box(1.0)
    replay = record(grid)
    expected = np.array([[0.0, 1.0, 1.0, 0.0]])
    expected[0, lanes] = np.finfo(float).smallest_subnormal
    initial = expected.astype(np.longdouble)
    with np.errstate(under=policy):
        settings = np.geterr()
        run = GridRun(replay, layout, initial, device=device)
        np.testing.assert_array_equal(run.snapshot()["state"], expected)
        initial[0, lanes] /= 4
        # Public validation checks occupancy after rounding. Construction
        # also checks the original values before publishing the state.
        stored = layout.validate(initial, 1)
        np.testing.assert_array_equal(stored[0, lanes], 0)
        with pytest.raises(ValueError, match="unrepresentable initial"):
            GridRun(replay, layout, initial, device=device)
        assert np.geterr() == settings


@pytest.mark.skipif(
    bool(np.finfo(np.longdouble).minexp >= np.finfo(float).minexp),
    reason="requires a wider exponent range",
)
@pytest.mark.parametrize("policy", ["ignore", "warn", "raise"])
def test_unpack_requires_representable_gas_mass(policy):
    """Even a recoverable concentration requires a storable gas inventory."""
    grid, layout, gas, particles = _trace_box(0.25)
    step = np.longdouble(np.finfo(float).smallest_subnormal)
    inventory = np.array([[step / 4, 1, 1, 0]], dtype=np.longdouble)
    with np.errstate(under=policy):
        with pytest.raises(ValueError, match="gas"):
            layout.unpack(grid, inventory, gas, particles)
        inventory[0, 0] = step
        restored, _ = layout.unpack(grid, inventory, gas, particles)
    assert restored.concentration[0, 0] == 4 * step


@pytest.mark.skipif(
    bool(np.finfo(np.longdouble).minexp >= np.finfo(float).minexp),
    reason="requires a wider exponent range",
)
@pytest.mark.parametrize("policy", ["ignore", "warn", "raise"])
def test_unpack_requires_representable_particle_lanes(policy):
    """Do not erase an entire occupied bin or one material before scaling."""
    grid, layout, gas, particles = _trace_box(0.25)
    particles.volume[:] = 1
    step = np.longdouble(np.finfo(float).smallest_subnormal)
    with np.errstate(under=policy):
        for amount in (step / 4, step):
            for row in ([0, amount, amount, 0], [0, 0.25, 0.25, amount]):
                inventory = np.array([row], dtype=np.longdouble)
                if amount < step:
                    with pytest.raises(ValueError, match="inventory"):
                        layout.unpack(grid, inventory, gas, particles)
                    continue
                _, native = layout.unpack(grid, inventory, gas, particles)
                assert native.population[0, 0] == 4 * row[1]
                assert native.masses[0, 0, 0] == 1
                assert native.masses[0, 0, 1] == 4 * row[3]


@pytest.mark.parametrize("policy", ["raise", "warn"])
@pytest.mark.parametrize("dtype", [np.float64, np.longdouble])
def test_single_step_trace_inlet(device, policy, dtype):
    """A 1.5 m³ transfer rounds 1.5 stored units to two units."""
    grid = FlowGrid((1, 1, 1), ((0, 3), (0, 1), (0, 1)), OPEN)
    replay = record(grid, UniformFlow((1.5, 0, 0), 290, 101325, 0))
    step = np.finfo(float).smallest_subnormal
    with np.errstate(under="ignore"):
        inlet = np.array([np.longdouble(step) * 2 / 3], dtype=dtype)
    with np.errstate(under=policy):
        settings = np.geterr()
        run = GridRun(replay, GAS, [[0.0]], inlet=inlet, device=device)
        run.advance()
        assert np.geterr() == settings
    result = run.snapshot()
    np.testing.assert_array_equal(result["imports"], [[2 * step]])
    np.testing.assert_array_equal(result["state"], [[2 * step]])


def test_single_step_inlet_preserves_overflow_signal():
    """Only underflow is expected when multiplying a finite inlet."""
    grid = FlowGrid((1, 1, 1), ((0, 3), (0, 1), (0, 1)), OPEN)
    replay = record(grid, UniformFlow((1.5, 0, 0), 290, 101325, 0))
    run = GridRun(replay, GAS, [[0.0]], inlet=np.finfo(float).max)
    with (
        np.errstate(all="raise"),
        pytest.raises(FloatingPointError, match="overflow"),
    ):
        run.advance()


@pytest.mark.parametrize("dtype", [np.float64, np.int64, np.longdouble])
def test_single_field_grid_inventory(device, dtype):
    """A single numeric field represents one scalar per inventory lane."""
    grid, layout, gas, particles = _trace_box(0.25)
    rows = np.zeros((1, 4), dtype=[("quantity", dtype)])
    rows["quantity"] = [[1, 1, 1, -0.0]]
    with np.errstate(all="raise"):
        stored = layout.validate(rows, 1)
        run = GridRun(record(grid), layout, rows, inlet=rows, device=device)
        restored, native = layout.unpack(grid, rows, gas, particles)
    state = run.snapshot()["state"]
    inlet = run.inlet.numpy() if run.gpu else run.inlet
    np.testing.assert_array_equal(stored, [[1, 1, 1, 0]])
    np.testing.assert_array_equal(state, stored)
    np.testing.assert_array_equal(inlet[:, 0], stored)
    np.testing.assert_array_equal(restored.concentration, [[4.0]])
    np.testing.assert_array_equal(native.masses, [[[1.0, 0.0]]])
    for value in (state[0, 3], inlet[0, 0, 3], native.masses[0, 0, 1]):
        assert np.signbit(value) == (dtype is not np.int64)


@pytest.mark.skipif(
    bool(np.finfo(np.longdouble).minexp >= np.finfo(float).minexp),
    reason="requires a wider exponent range",
)
@pytest.mark.parametrize("policy", ["ignore", "warn", "raise"])
def test_single_field_grid_range(policy):
    """Check the original field before a trace rounds to zero."""
    grid, layout, gas, particles = _trace_box(1.0)
    replay = record(grid)
    step = np.finfo(float).smallest_subnormal
    rows = np.ones((1, 4), dtype=[("mass", np.longdouble)])
    rows["mass"][0, 3] = step
    with np.errstate(under=policy):
        run = GridRun(replay, layout, rows, inlet=rows)
        _, native = layout.unpack(grid, rows, gas, particles)
        assert run.snapshot()["state"][0, 3] == step
        assert run.inlet[0, 0, 3] == step
        assert native.masses[0, 0, 1] == step
        rows["mass"][0, 3] /= 4
        stored = layout.validate(rows, 1)
        assert stored[0, 3] == 0
        with pytest.raises(ValueError, match="unrepresentable initial"):
            GridRun(replay, layout, rows)
        with pytest.raises(ValueError, match="unrepresentable inlet"):
            GridRun(replay, layout, stored, inlet=rows)
        with pytest.raises(ValueError, match="unrepresentable.*inventory"):
            layout.unpack(grid, rows, gas, particles)


@pytest.mark.parametrize("dtype", [str, bytes, object])
@pytest.mark.parametrize("zero", ["0", "-0.0", "0e-40"])
def test_text_zero_survives_grid_conversion(dtype, zero):
    """Numeric text for an absent product is a valid zero in both paths."""
    grid, layout, gas, particles = _trace_box(0.25)
    rows = np.array([["1", "1", "1", zero]], dtype=dtype)
    expected = layout.validate(rows, 1)
    with np.errstate(all="raise"):
        restored, native = layout.unpack(grid, rows, gas, particles)
        run = GridRun(record(grid), layout, expected, inlet=rows)
    np.testing.assert_array_equal(restored.concentration, [[4.0]])
    np.testing.assert_array_equal(native.masses, [[[1.0, 0.0]]])
    np.testing.assert_array_equal(run.inlet[:, 0], expected)
    assert np.signbit(native.masses[0, 0, 1]) == (zero == "-0.0")


@pytest.mark.parametrize("dtype", [str, bytes, object])
@pytest.mark.parametrize("trace", ["1e-325", "-1e-9000"])
def test_text_trace_cannot_become_zero_in_grid_conversion(dtype, trace):
    """A nonzero significand still counts below the longdouble range."""
    grid, layout, gas, particles = _trace_box(0.25)
    rows = np.array([["1", "1", "1", trace]], dtype=dtype)
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="unrepresentable.*inventory"):
            layout.unpack(grid, rows, gas, particles)
        with pytest.raises(ValueError, match="unrepresentable inlet"):
            GridRun(record(grid), layout, [[1, 1, 1, 0]], inlet=rows)


@pytest.mark.parametrize(
    "dtype", [str, bytes, np.dtypes.StringDType(), object, memoryview]
)
@pytest.mark.parametrize("text", ["-0.0E-8888", "1e-9000"])
def test_wrapped_grid_text(dtype, text):
    """A scalar wrapper must preserve the distinction between zero and loss."""
    grid, layout, gas, particles = _trace_box(0.25)
    rows = np.array([[1, 1, 1, 0]], dtype=object)
    rows[0, 3] = (
        memoryview(text.encode())
        if dtype is memoryview
        else np.array(text, dtype=dtype)
    )
    with np.errstate(all="raise"):
        stored = layout.validate(rows, 1)
        assert stored[0, 3] == 0
        if text == "1e-9000":
            with pytest.raises(ValueError, match="unrepresentable.*inventory"):
                layout.unpack(grid, rows, gas, particles)
            with pytest.raises(ValueError, match="unrepresentable inlet"):
                GridRun(record(grid), layout, stored, inlet=rows)
            return
        _, native = layout.unpack(grid, rows, gas, particles)
        run = GridRun(record(grid), layout, stored, inlet=rows)
    np.testing.assert_array_equal(native.masses, [[[1.0, 0.0]]])
    np.testing.assert_array_equal(run.inlet[:, 0], stored)
    assert np.signbit(native.masses[0, 0, 1])
    assert np.signbit(run.inlet[0, 0, 3])


def test_unpack_gas_concentration_range():
    """A positive gas mass must give a finite, positive concentration."""
    grid, layout, gas, particles = _seed_column()
    state = layout.pack(grid, gas, particles)
    state[0, 0] = 1e-320  # kg in 15,625 m³ rounds to zero kg/m³.
    with np.errstate(under="raise", over="raise"):
        with pytest.raises(ValueError, match="gas concentration"):
            layout.unpack(grid, state, gas, particles)

        # The smallest positive float64 concentration is still usable.
        smallest = np.finfo(float).smallest_subnormal
        state[0, 0] = smallest * grid.volume[0]
        restored, native = layout.unpack(grid, state, gas, particles)
        assert restored.concentration[0, 0] == smallest
        assert layout.pack(grid, restored, native)[0, 0] == state[0, 0]

        small_cells = FlowGrid((1, 1, 40), ((0, 1), (0, 1), (0, 20)))
        state[0, 0] = np.finfo(float).max
        with pytest.raises(ValueError, match="gas concentration"):
            layout.unpack(small_cells, state, gas, particles)


@pytest.mark.parametrize(
    "width, target, count, expected",
    [
        (0.5, 1e308, 0.0, 0.0),
        (0.5, 1e308, 1e-308, 8.0),
        (2.0, np.finfo(float).smallest_subnormal, 2.0**1023, 2.0**-54),
    ],
)
def test_unpack_extreme_sample_volume_ratio(width, target, count, expected):
    """A volume ratio outside float64 can give a finite sample population."""
    grid, layout, gas, particles = _seed_column()
    grid = FlowGrid(grid.shape, ((0, width), (0, width), (0, width * 40)))
    particles.volume[:] = target
    state = np.zeros((40, 4))
    state[0] = [0, count, count, 0]
    with np.errstate(all="raise"):
        _, result = layout.unpack(grid, state, gas, particles)
    assert result.population[0, 0] == pytest.approx(expected, rel=1e-15, abs=0)
    np.testing.assert_array_equal(result.population[1:], 0)


def test_unpack_rounds_sample_population_once():
    """A normal volume ratio puts the product just above half a float64 unit."""
    grid, layout, gas, particles = _seed_column()
    grid = FlowGrid(grid.shape, ((0, 1), (0, 1), (0, 40)))
    particles.volume[0] = float.fromhex("0x1.0000000000001p-1000")
    count = float.fromhex("0x1.fffffffffffffp-76")
    state = np.zeros((40, 4))
    state[0] = [0, count, count, 0]
    with np.errstate(all="raise"):
        _, result = layout.unpack(grid, state, gas, particles)
    assert result.population[0, 0] == np.finfo(float).smallest_subnormal

    # The adjacent smaller count puts the product below the halfway point.
    state[0, 1:3] = np.nextafter(count, 0.0)
    with pytest.raises(ValueError, match="sample population"):
        layout.unpack(grid, state, gas, particles)


def test_unpack_rejects_sample_count_underflow():
    """A tiny sample cannot always represent an occupied physical cell."""
    grid, layout, gas, particles = _seed_column()
    state = layout.pack(grid, gas, particles)
    state[-1, 1:] = [1e-322, 0, 1e-17]
    particles.volume[-1] = 1
    with pytest.raises(ValueError, match="sample population"):
        layout.unpack(grid, state, gas, particles)
    particles.volume[-1] = 1e308
    state[-1, 1:] = [1e8, 1, 0]
    with pytest.raises(ValueError, match="sample population"):
        layout.unpack(grid, state, gas, particles)


@pytest.mark.parametrize("with_uptake", [False, True])
def test_host_and_internal_transport_check_final_mass(device, with_uptake):
    """A trace product needs to be representable only after local uptake."""
    grid = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 1)), ("closed",) * 6)
    replay = record(grid, UniformFlow((0.49, 0, 0), 290, 1e5, 0.008))
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    tiny = np.finfo(float).smallest_subnormal
    initial = np.array([[1, 5, 5, 3 * tiny], [1, 0, 0, 0]])
    # Transport moves 49% of the first cell into the second. The product
    # there rounds to one subnormal unit, or zero when divided by 2.45.
    moved = np.array([[0.51, 2.55, 2.55, 2 * tiny], [1.49, 2.45, 2.45, tiny]])
    zeros = np.zeros_like(initial)
    host = HostTransport(0, 1, moved, zeros, zeros)
    uptake = (
        Uptake("gas", "fine", "product", np.log(2)) if with_uptake else None
    )
    for owner, data in (("particula", None), ("host", host)):
        run = GridRun(
            replay, layout, initial, owner=owner, uptake=uptake, device=device
        )
        if owner == "host":
            # Keep the totals, but leave the second count without material.
            # Uptake must not disguise a host occupancy error.
            invalid = moved.copy()
            invalid[:, 2:] = initial[:, 2:]
            with pytest.raises(ValueError, match="same bins"):
                run.advance(replace(host, inventories=invalid))
            assert run.index == 0
            np.testing.assert_array_equal(run.snapshot()["state"], initial)
        if with_uptake:
            run.advance(data)
            np.testing.assert_allclose(
                run.snapshot()["state"],
                [[0.255, 2.55, 2.55, 0.255], [0.745, 2.45, 2.45, 0.745]],
                rtol=1e-15,
                atol=0,
            )
        else:
            with pytest.raises(ValueError, match="per-particle mass"):
                run.advance(data)
            assert run.index == 0
            np.testing.assert_array_equal(run.snapshot()["state"], initial)


def test_retry_host_uptake_after_mass_overflow(device):
    """Reject overflowing uptake without committing the host import twice."""
    grid = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 1)), OPEN)
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    initial = np.array([[0, 1e-312, 1e-24, 0], [0, 0, 0, 0]])
    run = GridRun(
        record(grid),
        layout,
        initial,
        owner="host",
        uptake=Uptake("gas", "fine", "product", np.log(2)),
        device=device,
    )
    imports = np.zeros_like(initial)
    imports[0, 0] = 1
    exports = np.zeros_like(initial)
    host = HostTransport(0, 1, initial + imports, imports, exports)
    with pytest.raises(ValueError, match="per-particle mass"):
        run.advance(host)
    np.testing.assert_array_equal(run.snapshot()["state"], initial)
    # Retry with the imported gas transported to the unseeded cell.
    corrected = initial.copy()
    corrected[1, 0] = 1
    run.advance(replace(host, inventories=corrected))
    np.testing.assert_array_equal(run.snapshot()["state"], corrected)
    np.testing.assert_array_equal(run.snapshot()["imports"], imports)
