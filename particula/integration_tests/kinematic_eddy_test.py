"""End-to-end controls for the ICMW8 eddy, tracer transport and replay."""

import json
from dataclasses import replace

import numpy as np
import pytest
import warp as wp
from particula.coupling import FlowFactory, FlowGrid
from particula.coupling.flow_replay import GridReplay, LiveGrid
from particula.coupling.grid_inventory import InventoryLayout
from particula.coupling.grid_run import GridRun
from particula.dynamics.parcel import ParcelInitialState
from scipy.integrate import quad

LENGTH = 1500.0
BOUNDARIES = ("periodic", "periodic", "closed", "closed", "closed", "closed")
LAYOUT = InventoryLayout(("vapor",), ("fine",), ("salt", "organic"))


def reference_air(z):
    """Return paper-era hydrostatic pressure (Pa) and dry density (kg/m³).

    Use the constants in libcloudph++ revision 37967bce, moist_air.hpp,
    earth.hpp and hydrostatic.hpp. The archived C++ uses single precision.
    Here its equations are evaluated in double precision.
    """
    r = 0.0075
    rd, rv = 8.3144621 / 0.02897, 8.3144621 / 0.018
    kappa = rd / 1005
    rm = (rd + r * rv) / (1 + r)
    exner = (101500 / 100000) ** kappa - 9.81 * kappa * z / (289 * rm)
    pressure = 100000 * exner ** (1 / kappa)
    return pressure, pressure / ((rd + r * rv) * 289 * exner)


@pytest.fixture
def grid():
    """Finite-thickness vertical section with a periodic horizontal seam."""
    return FlowGrid(
        (12, 1, 8),
        ((0, LENGTH), (0, 7), (0, LENGTH)),
        BOUNDARIES,
    )


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Exercise both transport implementations where available."""
    if request.param == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("requires NVIDIA CUDA")
    return request.param


def test_factory_eddy_parcel_crossing(tmp_path):
    """Predict an off-axis parcel crossing by quadrature in altitude."""
    kx = 2 * np.pi / LENGTH
    kz = np.pi / LENGTH
    x0, z0 = LENGTH / 6, LENGTH / 4
    z1 = LENGTH / 2
    invariant = np.cos(kx * x0) * np.sin(kz * z0)

    def inverse_speed(z):
        # Eliminate x from w using the conserved streamfunction.
        _, rho = reference_air(z)
        return rho / (1.2 * np.sqrt(np.sin(kz * z) ** 2 - invariant**2))

    duration = quad(inverse_speed, z0, z1, epsabs=1e-10)[0]
    x1 = np.arccos(invariant / np.sin(kz * z1)) / kx
    flow = FlowFactory().get_strategy("stratocumulus_eddy")
    aerosol = ParcelInitialState(
        np.array([50e-9]), np.array([1e7]), 0.5, 101500, 289, 0.0075
    )
    track, trace = flow.parcel_trace(
        "marker",
        [x0, 3, z0],
        np.linspace(0, duration, 15),
        aerosol,
        provenance="ICMW8 constant-streamfunction crossing",
    )
    np.testing.assert_allclose(track.xyz[-1], [x1, 3, z1], atol=2e-5, rtol=0)
    x, _, z = track.xyz.T
    np.testing.assert_allclose(
        np.cos(kx * x) * np.sin(kz * z), invariant, rtol=2e-7
    )
    np.testing.assert_allclose(trace.pressure, reference_air(z)[0], rtol=5e-10)
    path = tmp_path / "trajectory.csv"
    trace.save(path)
    restored = FlowFactory().get_strategy("trajectory_replay", {"path": path})
    np.testing.assert_array_equal(
        restored.trajectory("marker").time, trace.time
    )


def test_staggered_eddy_flux_and_mixing_ratio(grid, device, tmp_path):
    """Check staggered mass flux, each inventory lane, and exact restart."""
    flow = FlowFactory().get_strategy("stratocumulus_eddy")
    times = [0, 10, 180, 450]
    recording = GridReplay.record(
        grid, flow, times, device=device, provenance="paper-era staggered grid"
    )
    first = recording.frames[0]
    dx, dy, dz = grid.spacing
    x, _, z = grid.coordinates.T
    # Integrate continuous flux at each positive face, independent of the
    # production stencil. sinc is the finite-face averaging factor.
    dt = times[1]
    east = (
        0.6
        * np.cos(2 * np.pi * (x + dx / 2) / LENGTH)
        * np.cos(np.pi * z / LENGTH)
        * np.sinc(dz / (2 * LENGTH))
        * dy
        * dz
        * dt
    )
    top = (
        1.2
        * np.sin(2 * np.pi * x / LENGTH)
        * np.sin(np.pi * (z + dz / 2) / LENGTH)
        * np.sinc(dx / LENGTH)
        * dx
        * dy
        * dt
    )
    np.testing.assert_allclose(first.transfer[:, 1], east, atol=3e-11)
    np.testing.assert_allclose(first.transfer[:, 5], top, atol=3e-11)
    np.testing.assert_allclose(first.transfer.sum(axis=1), 0, atol=2e-11)
    np.testing.assert_array_equal(first.transfer[:, 2:4], 0)
    # Hydrostatic weight of dry air in a layer follows from both edge
    # pressures, independently of how the provider integrates density.
    p0, _ = reference_air(z - dz / 2)
    p1, _ = reference_air(z + dz / 2)
    mass = dx * dy * (p0 - p1) / (9.81 * 1.0075)
    np.testing.assert_allclose(first.dry_air_mass, mass, rtol=2e-13)

    path = tmp_path / "eddy.npz"
    recording.save(path)
    replay = FlowFactory().get_strategy("grid_replay", {"path": path})
    assert replay.identity == recording.identity
    rates = np.array([1e-8, 1e3, 3e-12, 2e-15])
    initial = mass[:, None] * rates
    # Keep gas spatially uniform; localize the aerosol to expose transport
    # that silently leaves every constituent in its release cell.
    seed = len(x) // 4
    initial[:, 1:] = 0
    initial[seed, 1:] = mass[seed] * rates[1:]
    run = GridRun(recording, LAYOUT, initial, device=device)
    run.advance()
    state = run.snapshot()["state"]
    np.testing.assert_allclose(state[:, 0] / mass, rates[0], rtol=1e-13, atol=0)
    expected = np.zeros(len(x))
    expected[seed] = mass[seed]
    for face, transfer in enumerate(first.transfer[seed]):
        if transfer > 0:
            expected[seed] -= transfer
            expected[grid.neighbors[seed, face]] += transfer
    np.testing.assert_allclose(
        state[:, 1:], expected[:, None] * rates[1:], atol=0, rtol=3e-13
    )
    ckpt = tmp_path / "checkpoint.npz"
    run.checkpoint(ckpt)
    resumed = GridRun(replay, LAYOUT, initial, device=device)
    resumed.restore(ckpt)
    for _ in times[2:]:
        run.advance()
        resumed.advance()
    state = run.snapshot()["state"]
    np.testing.assert_array_equal(resumed.snapshot()["state"], state)
    np.testing.assert_allclose(
        state.sum(axis=0), initial.sum(axis=0), rtol=2e-13, atol=0
    )
    np.testing.assert_allclose(state[:, 0] / mass, rates[0], rtol=2e-13, atol=0)
    np.testing.assert_array_equal(run.budget()["exports"], 0)
    np.testing.assert_array_equal(run.budget()["imports"], 0)


def test_dry_mass_is_bound_to_history(grid, tmp_path):
    """Reject corrupted live input atomically and incompatible restarts."""
    flow = FlowFactory().get_strategy("stratocumulus_eddy")
    recorded = GridReplay.record(grid, flow, [0, 1], provenance="mass test")
    frame = recorded.frames[0]
    altered = replace(frame, dry_air_mass=frame.dry_air_mass * 1.001)
    different = GridReplay(grid, [altered], "altered mass")
    assert recorded.identity != different.identity
    layout = InventoryLayout(("vapor",))
    initial = np.ones((len(grid.volume), 1))
    live = LiveGrid(grid, 0, "dry")
    original = GridRun(live, layout, initial)
    invalid_mass = frame.dry_air_mass.copy()
    invalid_mass[3] = 0
    face_error = frame.transfer.copy()
    face_error[2, 1] += 1
    for invalid in (
        replace(frame, dry_air_mass=invalid_mass),
        replace(frame, transfer=face_error),
    ):
        with pytest.raises(ValueError):
            original.advance_interval(invalid)
        assert original.index == 0
        assert not live.frames
        np.testing.assert_array_equal(original.snapshot()["state"], initial)
    original.advance_interval(frame)
    ckpt = tmp_path / "live.npz"
    original.checkpoint(ckpt)
    wrong_live = LiveGrid(grid, 0, "dry", GridReplay(grid, [altered], "dry"))
    wrong = GridRun(wrong_live, layout, initial)
    with pytest.raises(ValueError):
        wrong.restore(ckpt)
    np.testing.assert_array_equal(wrong.snapshot()["state"], initial)


def test_legacy_volume_identity_and_archive_schema(tmp_path):
    """A schema-1 uniform flow retains its pre-eddy checkpoint identity."""
    grid = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 1)), BOUNDARIES)
    wind = FlowFactory().get_strategy(
        "uniform",
        dict(velocity=(1, 0, 0), temperature=290, pressure=100000, vapor=0.008),
    )
    recorded = GridReplay.record(grid, wind, [0, 0.25], provenance="legacy")
    path = tmp_path / "old.npz"
    recorded.save(path)
    replay = GridReplay.load(path)
    # Captured using the pre-feature volume recorder at the upstream base.
    assert replay.identity == (
        "a2a2fcca8384abdec58e04bf3ebaf88255b16f4fa2ef97cfee53e6103e63d070"
    )
    assert replay.frames[0].dry_air_mass is None
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    meta = json.loads(str(arrays["metadata"]))
    assert meta["schema"] == 1
    assert "dry_air_mass" not in arrays
    meta["schema"] = 2
    np.savez(path, **dict(arrays, metadata=json.dumps(meta)))
    with pytest.raises(ValueError):
        GridReplay.load(path)
