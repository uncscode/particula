"""Range and conservation checks for integrated spatial face volumes."""

from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp
from particula.coupling.flow_replay import LiveGrid
from particula.coupling.flows import (
    SoundingFlow,
    SpatialFlow,
    UniformFlow,
    _swept_volume,
)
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


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "width, area, speed, dt",
    [
        pytest.param(
            float.fromhex("0x1.ef2058d6aed9ep+873"),
            float.fromhex("0x1.08b96ea6c006ap+150"),
            float.fromhex("0x1.0075a3b3a58c2p+950"),
            float.fromhex("0x1.ee3d3acefd622p-77"),
            id="largest-finite",
        ),
        pytest.param(
            2.0**-950,
            float.fromhex("0x1.fffffffffffffp-121"),
            float.fromhex("0x1.0000000000001p-970"),
            2.0**15,
            id="above-half-subnormal",
        ),
    ],
)
def test_range_endpoints(device, sign, width, area, speed, dt):
    """Round once even if a rounded intermediate crosses a range limit."""
    grid = FlowGrid(
        (1, 1, 1),
        ((0, width), (0, area), (0, 1)),
        ("open", "open", *["closed"] * 4),
    )
    flow = UniformFlow((sign * speed, 0, 0), 290, 1e5, 0.008)
    expected = float(Fraction(sign * speed) * Fraction(area) * Fraction(dt))
    with np.errstate(over="raise"):
        frame = flow.interval(grid, 0.0, dt, None, device=device)
    np.testing.assert_array_equal(frame.transfer[0, :2], [-expected, expected])
    if abs(expected) == np.finfo(float).smallest_subnormal:
        # The donor spans sixteen minimum volumes. One of them leaves.
        run = GridRun(
            LiveGrid(grid, 0.0, "minimum volume"),
            InventoryLayout(("gas",)),
            [[16.0]],
            device=device,
        )
        run.advance_interval(frame)
        result = run.snapshot()
        np.testing.assert_array_equal(result["state"], [[15.0]])
        np.testing.assert_array_equal(result["exports"], [[1.0]])


def test_overflow_only_on_conducting_faces():
    """True overflow follows NumPy policy and closed faces stay zero."""
    bounds = ((0, 1), (0, 1.5), (0, 1))
    flow = UniformFlow((1.5 * 2.0**1023, 0, 0), 290, 1e5, 0.008)
    closed = FlowGrid((1, 1, 1), bounds)
    opened = FlowGrid((1, 1, 1), bounds, ("open",) * 6)
    with np.errstate(over="raise"):
        np.testing.assert_array_equal(
            flow.interval(closed, 0.0, 1.0, None).transfer, 0
        )
        with pytest.raises(FloatingPointError):
            flow.interval(opened, 0.0, 1.0, None)


def _sampled_wind_frame(speed, dt):
    """Preserve the custom sampler's native wind dtype."""

    class Sampler(SpatialFlow):
        def sample(self, xyz, time, *, device="cpu"):
            row = np.array([speed, 0, 0, 290, 100000, 0], dtype=speed.dtype)
            return np.tile(row, (len(xyz), 1))

    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1), (0, 2.0**-520), (0, 1)),
        ("open", "open", *["closed"] * 4),
    )
    return Sampler().interval(grid, np.zeros_like(dt), dt, None)


@pytest.mark.parametrize(
    "speed, dt, expected",
    [
        (np.int32(-1), 2.0**-530, -(2.0**-1050)),
        (np.int64(1), 2.0**-530, 2.0**-1050),
        (np.uint64(1), 2.0**-530, 2.0**-1050),
        (np.float32(1), 2.0**-530, 2.0**-1050),
        (np.float64(1), np.array([2.0**-530]), 2.0**-1050),
        # Narrowing either integer to float64 would produce a tie at
        # half the minimum subnormal, which rounds to zero.
        (np.int64(-(2**53 + 1)), 2.0**-608, -(2.0**-1074)),
        (np.uint64(2**63 + 1), 2.0**-618, 2.0**-1074),
        (
            np.nextafter(np.longdouble(1), np.longdouble(2)),
            2.0**-555,
            2.0**-1074,
        ),
        (
            np.float64(1),
            np.nextafter(np.longdouble(2.0**-555), np.longdouble(1)),
            2.0**-1074,
        ),
    ],
)
def test_sampled_wind_precision(speed, dt, expected):
    """A custom sampler can supply integer winds even at the range limits."""
    frame = _sampled_wind_frame(speed, dt)
    np.testing.assert_array_equal(frame.transfer[0, :2], [-expected, expected])


@pytest.mark.parametrize("sign", [-1, 1])
def test_integer_wind_wide_clock(sign):
    """Rounding the wind first can move the volume one float above tiny."""
    speed = np.int64(sign * (2**60 - 64))
    dt = np.ldexp(np.longdouble(1) + np.longdouble(5) * 2.0**-55, -562)
    frame = _sampled_wind_frame(speed, dt)
    expected = float(int(speed) * Fraction(*dt.as_integer_ratio()) / 2**520)
    np.testing.assert_array_equal(frame.transfer[0, :2], [-expected, expected])


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("dtype", [np.float64, np.longdouble])
def test_floating_wind_wide_clock(sign, dtype):
    """A wide intermediate can round to a float64 tie just above tiny."""
    if dtype is np.float64:
        wind_delta, time_delta = 2.0**-51, 2.0**-53
    else:
        wind_delta = np.ldexp(np.longdouble(1), 1 - np.finfo(dtype).nmant)
        time_delta = np.longdouble(2.0**-53) - wind_delta
    speed = dtype(sign * (1 + wind_delta))
    dt = np.ldexp(np.longdouble(1) + time_delta, -502)
    frame = _sampled_wind_frame(speed, dt)
    expected = float(
        Fraction(*speed.as_integer_ratio())
        * Fraction(*dt.as_integer_ratio())
        / 2**520
    )
    np.testing.assert_array_equal(frame.transfer[0, :2], [-expected, expected])


@pytest.mark.parametrize("shape", [(), (1,), (1, 1), (1, 1, 1)])
@pytest.mark.parametrize(
    "area, dt, volume",
    [
        (1.0, 0.5, 0.5),
        (2.0**-520, 2.0**-530, 2.0**-1050),
        (
            2.0**-520,
            np.nextafter(np.longdouble(2.0**-555), np.longdouble(1)),
            2.0**-1074,
        ),
    ],
)
def test_singleton_clock_faces(shape, area, dt, volume):
    """One duration applies to both cells regardless of endpoint rank."""
    grid = FlowGrid(
        (2, 1, 1),
        ((0, 2), (0, area), (0, 1)),
        ("open", "open", *["closed"] * 4),
    )
    flow = UniformFlow((1, 0, 0), 290, 1e5, 0.008)
    end = np.full(shape, dt)
    start = np.zeros_like(end)
    frame = flow.interval(grid, start, end, None)
    assert frame.start is start and frame.end is end
    np.testing.assert_array_equal(
        frame.transfer[:, :2], [[-volume, volume]] * 2
    )


def test_multiple_clock_values_rejected():
    """Two clock values cannot supply a separate duration for each cell."""
    grid = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 1)))
    flow = UniformFlow((1, 0, 0), 290, 1e5, 0.008)
    with pytest.raises(ValueError):
        flow.interval(grid, np.zeros(2), np.ones(2), None)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "dt, rounded",
    [
        (2.0**-555, 0.0),  # Half the minimum subnormal.
        (2.0**-556, 0.0),
        (2.0**-560, 0.0),  # Outside the exact arithmetic band.
        (1.5 * 2.0**-555, 2.0**-1074),
    ],
)
def test_inexact_tiny_volume_policy(sign, dt, rounded):
    """Respect NumPy underflow traps even when a tiny transfer rounds up."""
    bounds = ((0, 1), (0, 2.0**-520), (0, 1))
    grid = FlowGrid((1, 1, 1), bounds, ("open", "open", *["closed"] * 4))
    flow = UniformFlow((sign, 0, 0), 290, 1e5, 0.008)
    with np.errstate(under="ignore"):
        frame = flow.interval(grid, 0.0, dt, None)
    expected = np.array([-sign * rounded, sign * rounded])
    assert frame.transfer[0, :2].tobytes() == expected.tobytes()
    with np.errstate(under="raise"):
        with pytest.raises(FloatingPointError, match="underflow"):
            flow.interval(grid, 0.0, dt, None)


def test_exact_minimum_and_zero_volumes_do_not_trap():
    """Exact minimum transfers and still or closed faces need no rounding."""
    bounds = ((0, 1), (0, 2.0**-520), (0, 1))
    grid = FlowGrid((1, 1, 1), bounds, ("open",) * 6)
    closed = FlowGrid((1, 1, 1), bounds)
    flow = UniformFlow((1, 0, 0), 290, 1e5, 0.008)
    with np.errstate(under="raise"):
        frame = flow.interval(grid, 0.0, 2.0**-554, None)
        blocked = flow.interval(closed, 0.0, 2.0**-555, None)
    tiny = np.finfo(float).smallest_subnormal
    np.testing.assert_array_equal(frame.transfer, [[-tiny, tiny, 0, 0, 0, 0]])
    np.testing.assert_array_equal(blocked.transfer, 0)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "area, dt",
    [
        (2.0**-520, 2.0**-502),  # Smallest normal.
        (2.0**-520, np.nextafter(2.0**-502, 0.0)),  # Half a unit below.
        (2.0**-520, 2.0**-502 * (1 - 2.0**-52)),  # Largest subnormal.
        (1.5 * 2.0**-520, (2 / 3) * 2.0**-502),  # Quarter unit below.
        (2.0**-520 * (1 + 2.0**-52), 2.0**-502 * (1 - 2.0**-52)),
    ],
)
def test_smallest_normal_policy(sign, area, dt):
    """Match host underflow detection within one subnormal unit of tiny."""
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1), (0, area), (0, 1)),
        ("open", "open", *["closed"] * 4),
    )
    flow = UniformFlow((sign, 0, 0), 290, 1e5, 0.008)
    expected = float(sign * Fraction(area) * Fraction(dt))
    with np.errstate(under="ignore"):
        frame = flow.interval(grid, 0.0, dt, None)
    np.testing.assert_array_equal(frame.transfer[0, :2], [-expected, expected])

    # With unit wind, a single NumPy multiply gives the host's policy.
    with np.errstate(under="raise"):
        try:
            np.multiply(sign * area, dt)
        except FloatingPointError:
            with pytest.raises(FloatingPointError, match="underflow"):
                flow.interval(grid, 0.0, dt, None)
        else:
            flow.interval(grid, 0.0, dt, None)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "wind, area, dt, deficit",
    [
        (1.0, 1.0, 1.0, None),
        (1.0, 1.5, np.nextafter(2 / 3, 1.0), None),  # Rounds down to tiny.
        (1.0, 1.0, np.nextafter(1.0, 0.0), 0.5),
        (1.0, 1.5, 2 / 3, 0.25),
        (1.0, 1 + 2.0**-52, 1 - 2.0**-52, 0.25),
        # Integer winds up to 64 below 2**60 round up to it in frexp.
        (np.int64(2**60 + 1), 1.0, 2.0**-60, None),
        (np.int64(2**60), 1.0, 2.0**-60, None),
        (np.int64(2**60 - 1), 1.0, 2.0**-60, 0.25),
        (np.int64(2**60 - 64), 1.0, 2.0**-60, 0.25),
        (np.int64(2**60 - 81), 1.0, 2.0**-60, 0.5),
    ],
)
def test_underflow_probe_at_smallest_normal(sign, wind, area, dt, deficit):
    """Check the probe's exact deficit even on hosts that ignore it."""
    out = np.zeros(1)
    with (
        np.errstate(under="ignore"),
        patch.object(np, "multiply", wraps=np.multiply) as multiply,
    ):
        _swept_volume(
            np.array([sign * wind]),
            np.array([area * 2.0**-520]),
            dt * 2.0**-502,
            np.array([True]),
            out,
        )
    tiny = np.finfo(float).tiny
    assert out[0] == sign * tiny
    if deficit is None:
        multiply.assert_not_called()
    else:
        multiply.assert_called_once()
        left, right = multiply.call_args.args
        product = Fraction(left) * Fraction(right)
        assert (Fraction(tiny) - sign * product) * 2**1074 == deficit
