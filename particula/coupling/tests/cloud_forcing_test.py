"""Independent controls for open dry-air budgets and both mixing closures."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp
from particula.coupling.flow_replay import GridReplay, LiveGrid
from particula.coupling.flows import DirectionalMixing, UniformFlow
from particula.coupling.grid import FlowGrid
from particula.coupling.grid_inventory import InventoryLayout
from particula.coupling.grid_run import GridRun, Release
from particula.coupling.kinematic import StratocumulusFlow
from particula.coupling.particle_dispersion import ParticleDispersion
from particula.dynamics.parcel_motion import Particle
from particula.flow.kinematic.stratocumulus import StratocumulusEddy


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Run the same controls on host and CUDA transport."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("requires NVIDIA CUDA")
    return request.param


@pytest.mark.parametrize("sign", [-1, 1])
def test_open_dry_mass_budget_and_inlet_units(sign, device):
    """Balance independent gas, number and material fluxes in either direction."""
    grid = FlowGrid(
        (2, 1, 1), ((0, 2), (0, 1), (0, 1)), ("open",) * 2 + ("closed",) * 4
    )
    frame = UniformFlow((sign, 0, 0), 290, 100000, 0.005).interval(
        grid, 0, 0.25, DirectionalMixing()
    )
    mass = np.array([2.0, 4.0])
    frame = replace(frame, dry_air_mass=mass, transfer=2 * frame.transfer)
    layout = InventoryLayout(("gas",), ("bin",), ("salt", "dust"))
    ratio = np.array([0.01, 25.0, 2e-9, 3e-9])
    initial = mass[:, None] * ratio
    replay = GridReplay(grid, [frame], "two unequal air masses")
    run = GridRun(
        replay, layout, initial, inlet_mixing_ratio=ratio, device=device
    )
    run.advance()
    np.testing.assert_allclose(run.snapshot()["state"], initial)
    for name in ("imports", "exports"):
        np.testing.assert_allclose(run.budget()[name], ratio * 0.5)
    live = LiveGrid(grid, 0, "mixed units")
    wrong = GridRun(live, layout, initial, inlet=ratio, device=device)
    with pytest.raises(ValueError, match="inlet measure"):
        wrong.advance_interval(frame)
    np.testing.assert_array_equal(wrong.snapshot()["state"], initial)
    assert not live.frames and wrong.index == 0


def test_well_mixed_scalar_and_face_conductance(device):
    """A uniform dry-air ratio survives circulation and symmetric diffusion."""
    flow = StratocumulusFlow(StratocumulusEddy(nominal_speed=-0.6))
    grid = FlowGrid(
        (8, 1, 12),
        ((0, 1500), (0, 5), (0, 1500)),
        ("periodic",) * 2 + ("closed",) * 4,
    )
    mixing = DirectionalMixing((9, 0, 13))
    replay = GridReplay.record(
        grid, flow, [0.0, 200.0], mixing, device=device, provenance="well mixed"
    )
    f = replay.frames[0]
    dx, dy, dz = grid.spacing
    z = grid.centers[:, 2]
    internal = grid.neighbors[:, 5] >= 0
    np.testing.assert_allclose(
        f.mixing[internal, 5],
        200
        * 13
        * dx
        * dy
        / dz
        * flow.eddy.profile.density(z[internal] + dz / 2),
    )
    np.testing.assert_allclose(f.mixing[:, 1], 200 * 9 * f.dry_air_mass / dx**2)
    initial = f.dry_air_mass[:, None] * 2e-7
    run = GridRun(replay, InventoryLayout(("gas",)), initial, device=device)
    run.advance()
    np.testing.assert_allclose(run.snapshot()["state"], initial, rtol=1e-14)


def test_physical_space_particle_walk_well_mixed(device):
    """Constant Cartesian K preserves uniform volume density at reflecting walls."""
    grid = FlowGrid(
        (1, 1, 10),
        ((0, 1500), (0, 3), (0, 1500)),
        ("periodic",) * 2 + ("closed",) * 4,
    )
    flow = StratocumulusFlow(StratocumulusEddy(nominal_speed=0))
    f = GridReplay.record(
        grid,
        flow,
        [0, 30],
        DirectionalMixing((0, 0, 100)),
        device=device,
        provenance="well mixed markers",
    )
    n = 4000
    heights = (np.arange(n) + 0.5) * 1500 / n
    releases = [
        Release(
            Particle(
                str(i),
                str(int(z // 150)),
                (750, 1.5, z),
                1e-6,
                1000,
                1,
                (1e-15,),
                0,
            ),
            0,
        )
        for i, z in enumerate(heights)
    ]
    run = GridRun(
        f,
        InventoryLayout(("gas",)),
        np.zeros((10, 1)),
        releases=releases,
        dispersion=ParticleDispersion(501, 1),
        device=device,
    )
    run.advance()
    state = run.snapshot()
    counts = np.bincount(state["cells"], minlength=10)
    assert np.all(state["status"] == 1)
    assert np.max(np.abs(counts - n / 10)) < 5 * np.sqrt(n * 0.1 * 0.9)
