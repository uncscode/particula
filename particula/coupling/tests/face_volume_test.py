"""Range and conservation checks for integrated spatial face volumes."""

from fractions import Fraction

import numpy as np
import pytest
import warp as wp
from particula.coupling.flow_replay import LiveGrid
from particula.coupling.flows import SoundingFlow, UniformFlow
from particula.coupling.grid import FlowGrid
from particula.coupling.grid_inventory import InventoryLayout
from particula.coupling.grid_run import GridRun
from particula.flow.sounding import Sounding


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Run sampling and transport on the selected Warp device."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize(
    "h, dt",
    [
        (2.0**-60, 1.0),  # Ordinary intermediate rate.
        (2.0**-60, 2.0**900),  # Rate below the smallest subnormal.
        (2.0**60, 2.0**-911),  # Rate above the largest finite float.
    ],
)
def test_half_cell_export(device, sign, profile, h, dt):
    """A clean inlet replaces half the gas, number and material inventory."""
    grid = FlowGrid((1, 1, 1), ((0, h),) * 3, ("open", "open", *["closed"] * 4))
    u = sign * h / (2 * dt)
    if profile:
        flow = SoundingFlow(
            Sounding(
                [0, h], [290] * 2, [1e5] * 2, [0.008] * 2, [u] * 2, [0] * 2
            )
        )
    else:
        flow = UniformFlow((u, 0, 0), 290, 1e5, 0.008)
    frame = flow.interval(grid, 0.0, dt, None, device=device)
    assert frame.air[0, 0] == u
    half = sign * h**3 / 2
    np.testing.assert_array_equal(frame.transfer, [[-half, half, 0, 0, 0, 0]])
    np.testing.assert_array_equal(frame.mixing, 0)

    initial = np.array([[h**3, 8.0, 3.0]])
    run = GridRun(
        LiveGrid(grid, 0.0, "half cell"),
        InventoryLayout(("gas",), ("fine",), ("seed",)),
        initial,
        device=device,
    )
    run.advance_interval(frame)
    result = run.snapshot()
    np.testing.assert_array_equal(result["imports"], 0)
    np.testing.assert_array_equal(result["exports"], initial / 2)
    np.testing.assert_array_equal(result["state"], initial / 2)


@pytest.mark.parametrize("boundary", ["closed", "periodic"])
def test_paired_faces(device, boundary):
    """An internal half-cell step redistributes gas without external loss."""
    h = 2.0**-60
    grid = FlowGrid(
        (2, 1, 1),
        ((0, 2 * h), (0, h), (0, h)),
        (boundary, boundary, *["closed"] * 4),
    )
    flow = UniformFlow((2.0**-961, 0, 0), 290, 1e5, 0.008)
    frame = flow.interval(grid, 0.0, 2.0**900, None, device=device)
    half = h**3 / 2
    seam = half if boundary == "periodic" else 0.0
    np.testing.assert_array_equal(
        frame.transfer[:, :2], [[-seam, half], [-half, seam]]
    )
    run = GridRun(
        LiveGrid(grid, 0.0, "paired faces"),
        InventoryLayout(("gas",)),
        [[h**3], [0.0]],
        device=device,
    )
    run.advance_interval(frame)
    result = run.snapshot()
    np.testing.assert_array_equal(result["state"], [[half], [half]])
    np.testing.assert_array_equal(result["imports"], 0)
    np.testing.assert_array_equal(result["exports"], 0)


@pytest.mark.parametrize(
    "velocity, dt",
    [
        ((0.0, 0.0, 0.0), 1.0),
        ((0.1, -0.3, 0.5), 1.25),
        ((1.5 * 2.0**-954, -(2.0**-961), 0.0), 2.0**900),
        ((2.0**900, -(2.0**-900), 1.0), 2.0**200),
    ],
)
def test_signed_volume_across_scales(velocity, dt):
    """Check partially rounded rates and overflowing displacements exactly."""
    h = 2.0**-60
    grid = FlowGrid((1, 1, 1), ((0, h),) * 3, ("open",) * 6)
    flow = UniformFlow(velocity, 290, 1e5, 0.008)
    with np.errstate(over="raise", under="raise"):
        frame = flow.interval(grid, 0.0, dt, None)
    expected = []
    for speed in velocity:
        volume = float(Fraction(speed) * Fraction(dt) * Fraction(h) ** 2)
        expected.extend((-volume, volume))
    np.testing.assert_array_equal(frame.transfer[0], expected)


def test_ordinary_replay_bytes():
    """Preserve the original rounding and zero signs used in replay IDs."""
    grid = FlowGrid((1, 1, 1), ((0, 1.1), (0, 2.3), (0, 0.7)), ("open",) * 6)
    flow = UniformFlow((0.0, -0.3, 0.7), 290, 1e5, 0.008)
    dt = 1.3
    frame = flow.interval(grid, 0.0, dt, None)
    expected = np.empty_like(frame.transfer)
    for side in range(6):
        _, area = grid.face_geometry(side)
        expected[:, side] = np.einsum("ij,ij->i", frame.air[:, :3], area) * dt
    assert frame.transfer.tobytes() == expected.tobytes()
