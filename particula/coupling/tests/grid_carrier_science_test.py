"""Analytical checks of cell transport, exchange and physical inventories."""

import math
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
import warp as wp
from particula.coupling import grid_warp
from particula.coupling.flow_replay import (
    GridReplay,
    LiveGrid,
    _dry_mass,
    validated_interval,
)
from particula.coupling.flows import GridInterval
from particula.coupling.grid import FlowGrid
from particula.coupling.grid_inventory import InventoryLayout, Uptake
from particula.coupling.grid_run import (
    GridRun,
    HostTransport,
    Release,
    _uptake_factors,
)
from particula.dynamics.parcel_motion import Particle
from particula.gpu.tests.cuda_availability import cuda_available

# Float64 roundoff for the few signed contributions in each exact budget.
ROUNDOFF = 4e-15
GASES = InventoryLayout(("tracer-a", "tracer-b"))


def _two_cells(*, open_ends=False):
    ends = ("open", "open") if open_ends else ("closed", "closed")
    return FlowGrid((2, 1, 1), ((0, 4), (0, 1), (0, 1)), ends + ("closed",) * 4)


def _still_interval(grid):
    cells = len(grid.volume)
    return GridInterval(
        start=0.0,
        end=1.0,
        air=np.tile([0.0, 0.0, 0.0, 290.0, 101325.0, 0.005], (cells, 1)),
        transfer=np.zeros((cells, 6)),
        mixing=np.zeros((cells, 6)),
        speed=np.zeros((cells, 3)),
        diffusivity=np.zeros((cells, 3)),
    )


def test_net_volume_gain_uses_physical_volumes_and_interval_totals():
    """A 3 m³/s transfer connects terrain cells of 3 and 2 m³."""
    grid = FlowGrid((2, 1, 1), ((0, 4), (0, 1), (0, 2)), bed=(0, 1, 1))
    frames = []
    for start, end in [(0, 0.5), (0.5, 1.5)]:
        frame = replace(_still_interval(grid), start=start, end=end)
        frame.transfer[0, 1] = 3 * (end - start)
        frame.transfer[1, 0] = -frame.transfer[0, 1]
        frame.mixing[0, 1] = frame.mixing[1, 0] = 0.25
        frames.append(frame)
    replay = GridReplay(grid, frames, "terrain transfer")
    np.testing.assert_array_equal(
        replay.net_volume_gain_fraction(), [[-0.5, 0.75], [-1, 1.5]]
    )


def test_net_volume_gain_rejects_dry_air_units():
    """A balanced dry-air replay has no volume transfers to diagnose."""
    grid = _two_cells()
    frame = replace(_still_interval(grid), dry_air_mass=np.array([2.0, 3.0]))
    replay = GridReplay(grid, [frame], "fixed dry air")
    with pytest.raises(ValueError, match="volume-based"):
        replay.net_volume_gain_fraction()


def test_fixed_dry_air_mass_requires_cellwise_flux_balance():
    """Equal and opposite kg fluxes can close globally while cells gain or lose."""
    transfer = np.zeros((2, 6))
    transfer[0, 1] = 0.5
    transfer[1, 0] = -0.5

    with pytest.raises(ValueError, match="balanced face fluxes"):
        _dry_mass([2.0, 3.0], transfer)


def test_validated_interval_rejects_nonreciprocal_turbulent_exchange():
    """A common face exchanges the same carrier volume in either direction."""
    grid = _two_cells()
    frame = _still_interval(grid)
    frame.mixing[0, 1] = frame.mixing[1, 0] = 0.25
    accepted = validated_interval(grid, frame)
    np.testing.assert_array_equal(
        accepted.mixing[:, :2], [[0, 0.25], [0.25, 0]]
    )

    frame.mixing[1, 0] = 0.5
    with pytest.raises(ValueError, match="shared face transfers"):
        validated_interval(grid, frame)


def test_prepare_inlet_preserves_cell_specific_mixing_ratios():
    """An inlet can prescribe distinct kg of tracer per kg of dry air by cell."""
    ratios = np.array([[[2, 5]], [[7, 11]]]) * 1e-6
    measure, table, legacy = GridRun._prepare_inlet(None, ratios, GASES, 2)

    assert measure == "mass"
    assert legacy
    np.testing.assert_array_equal(
        table, np.array([[[2, 5]] * 6, [[7, 11]] * 6]) * 1e-6
    )


@pytest.mark.parametrize("key", ["inlet", "inlet_mixing_ratio"])
@pytest.mark.parametrize("dtype", [np.longdouble, object])
@pytest.mark.parametrize("tiny_units", [2, 3])
def test_trace_inlet_uses_stored_precision(
    device, tmp_path, key, dtype, tiny_units
):
    """Use the same float64 inlet for both gathers and checkpoint identity."""
    grid = FlowGrid(
        (1, 2, 1),
        ((0, 1), (0, 2), (0, 1)),
        ("open", "open", "closed", "closed", "open", "open"),
    )
    frame = _still_interval(grid)
    if key == "inlet_mixing_ratio":
        frame = replace(frame, dry_air_mass=np.ones(2))
    # The second cell forces two substeps. An odd number of float64
    # units at its inlet also forces preparation of a temporary table.
    tiny = tiny_units * np.finfo(float).smallest_subnormal
    frame.transfer[:, 0] = [-0.5, -tiny]
    frame.transfer[:, 1] = [0.5, tiny]
    frame.transfer[1, 4:] = [-1, 1]
    replay = GridReplay(grid, [frame, replace(frame, start=1, end=2)], key)
    layout = InventoryLayout(("gas",))
    initial = np.zeros((2, 1))
    wide = np.zeros((2, 6, 1), dtype=dtype)
    gas = float(Decimal(-715).exp())
    with np.errstate(under="ignore"):
        wide[0, 0, 0] = np.longdouble(gas) * np.longdouble("0.7")
        stored = wide.astype(float)
    assert stored[0, 0, 0] == float(Decimal(gas) * Decimal("0.7"))
    path = tmp_path / "trace-inlet.npz"
    with np.errstate(under="raise"):
        run = GridRun(replay, layout, initial, device=device, **{key: wide})
        run.advance()
        run.checkpoint(path)
        control = GridRun(
            replay, layout, initial, device=device, **{key: stored}
        )
        assert control.signature == run.signature
        control.restore(path)
    share = float(Decimal(float(stored[0, 0, 0])) / 4)
    retained = float(Decimal(share) * Decimal("0.75"))
    result = run.snapshot()
    assert result["imports"][0, 0] == 2 * share
    assert result["state"][0, 0] == retained + share
    with np.errstate(under="warn"):
        run.advance()
        control.advance()
    restored = control.snapshot()
    for name, values in run.snapshot().items():
        np.testing.assert_array_equal(restored[name], values)


@pytest.mark.skipif(
    bool(np.finfo(np.longdouble).minexp >= np.finfo(float).minexp),
    reason="requires a wider exponent range",
)
@pytest.mark.parametrize("dtype", [np.longdouble, object])
def test_reject_inlet_below_storage_range(device, dtype):
    """A large boundary volume could turn a lost trace into a normal mass."""
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1e20), (0, 1), (0, 1)),
        ("open", "open") + ("closed",) * 4,
    )
    frame = _still_interval(grid)
    frame.transfer[0, :2] = [-5e19, 5e19]
    inlet = np.array([np.longdouble("1e-325")], dtype=dtype)
    assert float(inlet[0] * np.longdouble("5e19")) == 5e-306
    with np.errstate(under="raise"), pytest.raises(ValueError, match="inlet"):
        GridRun(
            GridReplay(grid, [frame], "tiny inlet"),
            InventoryLayout(("gas",)),
            [[0.0]],
            inlet=inlet,
            device=device,
        )


def test_step_schedule_accounts_for_settling_in_compressed_layers():
    """The physical layer thickness sets the vertical slip contribution to CFL."""
    grid = FlowGrid((1, 1, 2), ((0, 1), (0, 1), (0, 1)), bed=(0.5, 0.5))
    particle = Particle(
        "grain", "0", (0.5, 0.5, 0.625), 20e-6, 1500.0, 1.0, (5e-11,), 0.0
    )
    run = GridRun(
        LiveGrid(grid, 0, "compressed layer"),
        GASES,
        np.zeros((2, 2)),
        releases=[Release(particle, slip=0.25)],
    )
    frame = _still_interval(grid)
    frame.speed[:, 2] = -0.125

    # The 0.5 m reference layers are 0.25 m thick. In 1 s slip crosses
    # one physical layer and the prescribed wind crosses 0.25 reference layers.
    steps, _, _ = run._step_schedule(frame, dt=1.0, cfl=0.125)

    assert steps == 2  # ceil(1.25 / 0.8)


def test_grid_uptake_resolves_weak_first_order_transfer():
    """The first-order sink retains relative accuracy at rate × time = 1e-11."""
    layout = InventoryLayout(("gas",), ("fine",), ("product", "seed"))
    run = GridRun(
        LiveGrid(_two_cells(), 0, "weak sink"),
        layout,
        [[8e-6, 6, 0, 6e-17], [9e-6, 0, 0, 0]],
        uptake=Uptake("gas", "fine", "product", rate=1e-9),
    )
    run._apply_uptake(0.01)

    # The linear limit differs from the exact integrated amount by 5e-12
    # relatively. The product starts at zero, so the tiny increment is resolved.
    state = run.snapshot()["state"]
    assert state[0, 2] == pytest.approx(8e-17, rel=6e-12, abs=0)
    np.testing.assert_array_equal(state[1], [9e-6, 0, 0, 0])


@pytest.mark.parametrize(
    "rate, seconds, gas",
    [
        (1e-200, 1e-150, 1e300),  # Exposure rounds to zero.
        (1e-150, 1e-200, 1e300),
        (1e-160, 1e-163, 1e300),  # Positive but only two subnormal units.
        (1e-163, 1e-160, 1e300),
        (1e-200, 1e-100, 1e300),  # Normal exposure.
        (0.0, 1e-150, 1e300),
        (1e-200, 1e-150, 0.0),
        (2.0**-600, 2.0**-500, 2.0**26),  # Smallest stored product.
        (2.0**-600, 2.0**-500, 2.0**24),  # Below storage precision.
        (2.0**-1050, 2.0**-1047, 2.0**1023),
        (2.0**-1074, 2.0**-1074, 1e308),  # No finite gas can transfer.
        (2.0**-1074, 1.5, 1e308),  # Multiplying gas by time first overflows.
        (1.5, 2.0**-1074, 1e308),
    ],
)
@pytest.mark.parametrize("clock", [float, np.longdouble])
def test_weak_uptake_product(device, clock, rate, seconds, gas):
    """Resolve product kg independently of the gas spacing and clock dtype."""
    grid = _two_cells()
    frame = replace(_still_interval(grid), end=clock(seconds))
    initial = [[gas, 1, 1, 0], [gas, 0, 0, 0]]
    run = GridRun(
        GridReplay(grid, [frame], "weak uptake"),
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        initial,
        uptake=Uptake("gas", "fine", "product", rate),
        device=device,
    )
    with np.errstate(under="raise"):
        settings = np.geterr()
        run.advance()
        assert np.geterr() == settings
    # For x = rate * seconds <= 1e-300 the relative correction to M*x
    # is at most x/2. Decimal keeps the intermediate exposure in range.
    expected = float(Decimal(gas) * Decimal(rate) * Decimal(seconds))
    state = run.snapshot()["state"]
    assert state[0, 3] == pytest.approx(expected, rel=ROUNDOFF, abs=0)
    np.testing.assert_array_equal(state[0, :3], initial[0][:3])
    np.testing.assert_array_equal(state[1], initial[1])

    # GridRun uses NumPy on CPU. Exercise the Warp kernel on both devices.
    direct = _array(np.array(initial), device)
    factors = _uptake_factors(rate, frame.end)
    wp.launch(
        grid_warp._uptake_occupied,
        2,
        [direct, 0, 1, 3, *factors, 2, 4],
        device=device,
    )
    np.testing.assert_allclose(direct.numpy(), state, rtol=ROUNDOFF, atol=0)


@pytest.mark.parametrize(
    "rate, seconds, gas",
    [
        (2.0**-600, 1.04 * 2.0**-500, float.fromhex("0x1.ec4ec4ec4ec4fp+24")),
        # Rounding rate * seconds first puts gas on the wrong side.
        (
            1.04 * 2.0**-600,
            1.99 * 2.0**-500,
            float.fromhex("0x1.eec816f536b91p+23"),
        ),
        (
            1.04 * 2.0**-600,
            1.99 * 2.0**-460,  # Positive subnormal exposure in float64.
            float.fromhex("0x1.eec816f536b91p-17"),
        ),
        (
            1.2 * 2.0**-600,
            1.8 * 2.0**-500,
            float.fromhex("0x1.da12f684bda13p+23"),
        ),
        (2.0**-600, 2.0**-500, 2.0**25),  # Linear transfer exactly halfway.
        (2.0**-600, 2.0**-500, 3 * 2.0**25),  # Round 1.5 units down.
        # Normal masses at linear ties on either side of a spacing change.
        (1.5 * 2.0**-600, 2.0**-500, float.fromhex("0x1.0000000000001p+100")),
        (1.5 * 2.0**-600, 2.0**-500, float.fromhex("0x1.8000000000002p+100")),
        (2.0**-600, 2.0**-422, 2.0**1023),
        # Absorb the extra exposure scale into the gas or rounding unit.
        (2.0**-100, 2.0**-120, 1.0),
        (2.0**-100, 2.0**-120, 2.0**1023),
        (2.0**-600, 1.2 * 2.0**-500, float.fromhex("0x1.4p+26")),
        (2.0**-600, 1.2 * 2.0**-500, float.fromhex("0x1.0aaaaaaaaaaabp+27")),
        # An intermediate rounds up to the first change in mass spacing.
        (
            1.2 * 2.0**-600,
            1.3 * 2.0**-500,
            float.fromhex("0x1.4834834834833p+78"),
        ),
        (
            1.04 * 2.0**-600,
            1.99 * 2.0**-500,
            float.fromhex("0x1.eec816f536b91p+75"),
        ),
        (
            2.0**-600,
            np.nextafter(np.longdouble(2.0**-500), np.longdouble(1)),
            2.0**25,
        ),
        (
            2.0**-600,
            np.nextafter(np.longdouble(2.0**-422), np.longdouble(1)),
            2.0**-53,
        ),
    ],
)
def test_weak_uptake_midpoints(device, rate, seconds, gas):
    """Resolve product kg even when an intermediate rounds to a tie."""
    grid = FlowGrid((3, 1, 1), ((0, 3), (0, 1), (0, 1)), ("closed",) * 6)
    masses = [math.nextafter(gas, 0), gas, math.nextafter(gas, math.inf)]
    initial = np.array([[mass, 1, 1, 0] for mass in masses])
    frame = replace(_still_interval(grid), end=seconds)
    run = GridRun(
        GridReplay(grid, [frame], "first product"),
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        initial,
        uptake=Uptake("gas", "fine", "product", rate),
        device=device,
    )
    # Resolve even the quadratic correction at a linear half-unit tie.
    with localcontext() as context:
        context.prec = 720
        numerator, denominator = seconds.as_integer_ratio()
        x = Decimal(rate) * numerator / denominator
        fraction = 1 - (-x).exp()
        expected = initial.copy()
        expected[:, 3] = [float(Decimal(m) * fraction) for m in masses]
    with np.errstate(all="raise"):
        run.advance()
    np.testing.assert_array_equal(run.snapshot()["state"], expected)
    direct = _array(initial.copy(), device)
    wp.launch(
        grid_warp._uptake_occupied,
        3,
        [direct, 0, 1, 3, *_uptake_factors(rate, seconds), 2, 4],
        device=device,
    )
    np.testing.assert_array_equal(direct.numpy(), expected)


@pytest.mark.parametrize(
    "count, gas, rejected, accepted",
    [
        (3, float.fromhex("0x1.4p+26"), 1, 2),
        (5, float.fromhex("0x1.0aaaaaaaaaaabp+27"), 0.5, 1),
    ],
)
def test_weak_uptake_live_retry(device, count, gas, rejected, accepted):
    """Reject lost per-particle mass, then accept three stored units."""
    grid = _two_cells()
    live = LiveGrid(grid, 0, "subnormal product")
    run = GridRun(
        live,
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        [[1e300, 1, 1, 0], [gas, count, 1, 0]],
        uptake=Uptake("gas", "fine", "product", 2.0**-600),
        device=device,
    )
    # In this duration the first case transfers just below 1.5 units and
    # the second just above 2.5. Two units would reverse both decisions.
    seconds = 1.2 * 2.0**-500
    frame = _still_interval(grid)
    before = run.snapshot()
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="unrepresentable per-particle"):
            run.advance_interval(replace(frame, end=seconds * rejected))
        assert run.index == 0 and not live.frames
        after = run.snapshot()
        for key, value in before.items():
            np.testing.assert_array_equal(after[key], value)
        run.advance_interval(replace(frame, end=seconds * accepted))
    assert run.index == len(live.frames) == 1
    assert run.snapshot()["state"][1, 3] == 3 * 2.0**-1074


@pytest.mark.parametrize(
    "gas, rate, seconds",
    [
        (2.0**26, 2.0**-600, 2.0**-500),
        (float.fromhex("0x1.ec4ec4ec4ec4fp+24"), 2.0**-600, 1.04 * 2.0**-500),
        # The exact exposure lies just above the smallest normal but
        # rounds to it on the device and with an ordinary clock.
        *[
            (
                2.0**-53,
                (1 + 2.0**-52) * 2.0**-500,
                clock((1 - 2.0**-53) * 2.0**-522),
            )
            for clock in (float, np.longdouble)
        ],
        pytest.param(
            1.0,
            2.0**-540,
            np.longdouble(2.0**-535) + np.longdouble(2.0**-595),
            marks=pytest.mark.skipif(
                np.finfo(np.longdouble).nmant < 60,
                reason="requires a clock retaining the 60th fraction bit",
            ),
        ),
    ],
)
def test_weak_uptake_per_particle_underflow_rolls_back(
    device, gas, rate, seconds
):
    """A stored product that vanishes per particle rejects the live frame."""
    grid = _two_cells()
    live = LiveGrid(grid, 0, "weak uptake")
    initial = [[1e300, 1, 1, 0], [gas, 4, 1, 0]]
    run = GridRun(
        live,
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        initial,
        uptake=Uptake("gas", "fine", "product", rate),
        device=device,
    )
    direct = _array(np.array(initial), device)
    wp.launch(
        grid_warp._uptake_occupied,
        2,
        [direct, 0, 1, 3, *_uptake_factors(rate, seconds), 2, 4],
        device=device,
    )
    assert direct.numpy()[1, 3] == 2.0**-1074
    before = run.snapshot()
    with np.errstate(under="raise"):
        with pytest.raises(ValueError, match="unrepresentable per-particle"):
            run.advance_interval(replace(_still_interval(grid), end=seconds))
    assert run.index == 0 and not live.frames
    after = run.snapshot()
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value)
    run.advance_interval(replace(_still_interval(grid), end=seconds / 4))
    assert run.index == len(live.frames) == 1
    assert run.snapshot()["state"][1, 3] == 0


def _bounded_masses(gas, rate, seconds):
    """Enclose both remaining and transferred kg with exact Taylor sums."""
    x = Fraction(rate) * Fraction(*seconds.as_integer_ratio())
    assert 0 < x < 41
    mass = term = remaining = Fraction(gas)
    for order in range(1, 221):
        term *= -x / order
        remaining += term
        if order % 2 and order > x:
            # Once terms decrease, consecutive sums bound exp(-x).
            low, high = remaining, remaining - term
            if float(low) == float(high) and float(mass - high) == float(
                mass - low
            ):
                return float(low), float(mass - low)
    raise AssertionError("Taylor bounds straddle a cell mass midpoint")


@pytest.mark.parametrize("clock", [float, np.longdouble])
@pytest.mark.parametrize(
    "rate, seconds, gas, count",
    [
        # M*x = 1.5 units exactly. The exponential transfers slightly less.
        (1.5 * 2.0**-500, 2.0**-522, 2.0**-52, 3),
        # Rounding x first moves the transfer above half a unit.
        (
            1.2134590953915524e-116,
            2.3172401996822246e-192,
            float.fromhex("0x1.9526f64f21b71p-54"),
            2,
        ),
        (1.5 * 2.0**-100, 2.0**-100, 2.0**-874, 3),
        (0.1, 1.0, float.fromhex("0x0.4000000000013p-1022"), 214287084336436),
        (math.log(2), 1.0, 3 * 2.0**-1074, 3),
    ],
)
def test_normal_exposure_tiny_transfer(
    device, clock, rate, seconds, gas, count
):
    """Check cell rounding, then acceptance using the stored product."""
    seconds = clock(seconds)
    masses = [math.nextafter(gas, 0), gas, math.nextafter(gas, math.inf)]
    unit = 2.0**-1074
    initial = np.array(
        [[m, 1, 1, 0] for m in masses] + [[gas, 1, 1, unit], [gas, 0, 0, 0]]
    )
    expected = initial.copy()
    for row in expected[:-1]:
        _, amount = _bounded_masses(float(row[0]), rate, seconds)
        row[0] -= amount
        row[3] += amount
    grid = FlowGrid((5, 1, 1), ((0, 5), (0, 1), (0, 1)), ("closed",) * 6)
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    sink = Uptake("gas", "fine", "product", rate)
    frame = replace(_still_interval(grid), end=seconds)
    direct = _array(initial.copy(), device)
    wp.launch(
        grid_warp._uptake_occupied,
        len(initial),
        [direct, 0, 1, 3, *_uptake_factors(rate, seconds), 2, 4],
        device=device,
    )
    np.testing.assert_array_equal(direct.numpy(), expected)
    for number in (1, count):
        initial[1, 1] = expected[1, 1] = number
        live = LiveGrid(grid, 0, "normal exposure")
        run = GridRun(live, layout, initial, uptake=sink, device=device)
        before = run.snapshot()
        product = float(expected[1, 3])
        with np.errstate(all="raise"):
            if product and product / number == 0:
                with pytest.raises(
                    ValueError, match="unrepresentable per-particle"
                ):
                    run.advance_interval(frame)
                assert run.index == 0 and not live.frames and live.times == [0]
                after = run.snapshot()
                for key, value in before.items():
                    np.testing.assert_array_equal(after[key], value)
                # Retry from the same boundary with no resolved transfer.
                run.advance_interval(replace(frame, end=seconds / 8))
                expected = initial
            else:
                run.advance_interval(frame)
        assert run.index == len(live.frames) == 1
        np.testing.assert_array_equal(run.snapshot()["state"], expected)


@pytest.mark.parametrize(
    "gas, rate, seconds",
    [
        (
            float.fromhex("0x1.931e3b9283dabp-822"),
            float.fromhex("0x1.7337c5884b4c1p-200"),
            np.longdouble("0.87588839325025578573"),
        ),
        (
            float.fromhex("0x1.40086244e9d50p-1020"),
            float.fromhex("0x1.45802090d8d6fp-1"),
            0.803402126405802,
        ),
    ],
)
def test_transfer_estimate_guard(device, gas, rate, seconds):
    """An estimate one spacing above twice tiny still needs refinement."""
    _, product = _bounded_masses(gas, rate, seconds)
    assert product == 2.0**-1021
    grid = _two_cells()
    initial = np.array([[gas, 1, 1, 0], [gas, 2.0**54, 1, 0]])
    direct = _array(initial.copy(), device)
    wp.launch(
        grid_warp._uptake_occupied,
        2,
        [direct, 0, 1, 3, *_uptake_factors(rate, seconds), 2, 4],
        device=device,
    )
    np.testing.assert_array_equal(direct.numpy()[:, 3], product)
    run = GridRun(
        LiveGrid(grid, 0, "refinement threshold"),
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        initial,
        uptake=Uptake("gas", "fine", "product", rate),
        device=device,
    )
    with pytest.raises(ValueError, match="unrepresentable per-particle"):
        run.advance_interval(replace(_still_interval(grid), end=seconds))
    assert run.index == 0 and not run.forcing.frames
    np.testing.assert_array_equal(run.snapshot()["state"], initial)


def test_uptake_wide_ratio_projection(device):
    """A 110-bit input fits binary128 even on hosts with narrower clocks."""
    gas = float.fromhex("0x1.1dd1440477451p-874")
    rate = float.fromhex("0x1.0632910713010p-101")
    seconds = Fraction(1135173211342109708107505098764721, 1 << 210)
    # M*x just exceeds q/2. The nonlinear correction reverses the sign
    # of that difference and must survive packing the shared factor.
    assert Fraction(gas) * Fraction(rate) * seconds > Fraction(1, 1 << 1075)
    assert _bounded_masses(gas, rate, seconds) == (gas, 0.0)
    initial = np.array([[gas, 2, 1, 0]], dtype=float)
    direct = _array(initial.copy(), device)
    wp.launch(
        grid_warp._uptake_occupied,
        1,
        [direct, 0, 1, 3, *_uptake_factors(rate, seconds), 2, 4],
        device=device,
    )
    np.testing.assert_array_equal(direct.numpy(), initial)
    # Pass the exact ratio only to the arithmetic, not the public clock API.
    run = GridRun(
        LiveGrid(_two_cells(), 0, "wide input ratio"),
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        np.repeat(initial, 2, axis=0),
        uptake=Uptake("gas", "fine", "product", rate),
        device=device,
    )
    run._apply_uptake(seconds)
    np.testing.assert_array_equal(run.snapshot()["state"][:, 3], 0.0)


_WIDE_ONE = np.longdouble(1)
_LOG_TWO = np.longdouble(np.log(2.0))


@pytest.mark.parametrize(
    "rate, gas, count, rejected, accepted",
    [
        # The next 64-bit tick moves the nonlinear product from q to 2q.
        # A 113-bit clock needs more than one tick to cross the midpoint.
        pytest.param(
            2.0**-100,
            1.5 * 2.0**-974,
            3,
            _WIDE_ONE,
            max(
                np.nextafter(_WIDE_ONE, np.longdouble(2)), _WIDE_ONE + 2.0**-63
            ),
            marks=pytest.mark.skipif(
                np.finfo(np.longdouble).nmant <= 52, reason="needs wider clock"
            ),
        ),
        # The transfer branch includes the computed float64 cutoff.
        (1.0, 5 * 2.0**-1074, 4, np.nextafter(_LOG_TWO, np.longdouble(0)), 1.0),
        (1.0, 5 * 2.0**-1074, 4, _LOG_TWO, 1.0),
        # Just above float64 log(2), the true survivor still exceeds 2.5q.
        pytest.param(
            1.0,
            5 * 2.0**-1074,
            4,
            np.nextafter(_LOG_TWO, _WIDE_ONE),
            _WIDE_ONE,
            marks=pytest.mark.skipif(
                np.finfo(np.longdouble).nmant < 56, reason="needs wider clock"
            ),
        ),
        (1.0, 2.0**-1074, 2, 1.0, np.longdouble("0.6931471805599453")),
        (1.0, 5 * 2.0**-1074, 5, np.longdouble("0.6931471805599453"), 1.0),
        # Rounding the survival fraction first reverses the decisions at 1 s.
        (float.fromhex("0x1.62e42fefa39efp+0"), 2 * 2.0**-1074, 3, 1.0, 2.0),
        (float.fromhex("0x1.ac89b834770d4p+0"), 8 * 2.0**-1074, 12, 0.5, 1.0),
    ],
)
def test_tiny_uptake_live_decisions(
    device, rate, gas, count, rejected, accepted
):
    """Check survivor, product, prior material and retry at the same boundary."""
    grid = FlowGrid((3, 1, 1), ((0, 3), (0, 1), (0, 1)), ("closed",) * 6)
    live = LiveGrid(grid, 0, "tiny uptake")
    initial = np.array(
        [[gas, 1, 1, 0], [gas, count, 1, 0], [gas, count, 1, 8 * 2.0**-1074]]
    )
    run = GridRun(
        live,
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        initial,
        uptake=Uptake("gas", "fine", "product", rate),
        device=device,
    )
    if rate == 2.0**-100:
        assert rejected < accepted and float(accepted) == float(rejected)
    before = run.snapshot()
    for seconds in (rejected, accepted):
        remaining, product = _bounded_masses(gas, rate, seconds)
        assert (product > 0 and product / count == 0) == (seconds == rejected)
        expected = initial.copy()
        expected[:, 0] = remaining
        expected[:, 3] += product
        direct = _array(initial.copy(), device)
        wp.launch(
            grid_warp._uptake_occupied,
            len(initial),
            [direct, 0, 1, 3, *_uptake_factors(rate, seconds), 2, 4],
            device=device,
        )
        np.testing.assert_array_equal(direct.numpy(), expected)
        frame = replace(_still_interval(grid), end=seconds)
        with np.errstate(all="raise"):
            if seconds == rejected:
                with pytest.raises(
                    ValueError, match="unrepresentable per-particle"
                ):
                    run.advance_interval(frame)
                assert run.index == 0 and not live.frames and live.times == [0]
                after = run.snapshot()
                for key, value in before.items():
                    np.testing.assert_array_equal(after[key], value)
            else:
                run.advance_interval(frame)
                assert run.index == len(live.frames) == 1
                np.testing.assert_array_equal(run.snapshot()["state"], expected)


@pytest.mark.parametrize(
    "seconds",
    [
        1.75,
        math.nextafter(40.0, 0.0),
        40.0,
        math.nextafter(40.0, math.inf),
    ],
)
def test_tiny_survival_limits(device, seconds):
    """Straddle the initial kg and exposure limits for survivor refinement."""
    limit = 2.0**-1021
    masses = [math.nextafter(limit, 0), limit, math.nextafter(limit, math.inf)]
    grid = FlowGrid((3, 1, 1), ((0, 3), (0, 1), (0, 1)), ("closed",) * 6)
    initial = np.array([[m, 1, 1, 0] for m in masses])
    expected = initial.copy()
    for i, gas in enumerate(masses):
        expected[i, 0], expected[i, 3] = _bounded_masses(gas, 1.0, seconds)
    frame = replace(_still_interval(grid), end=seconds)
    run = GridRun(
        GridReplay(grid, [frame], "tiny survival"),
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        initial,
        uptake=Uptake("gas", "fine", "product", 1.0),
        device=device,
    )
    with np.errstate(all="raise"):
        run.advance()
    np.testing.assert_array_equal(run.snapshot()["state"], expected)
    direct = _array(initial.copy(), device)
    factors = _uptake_factors(1.0, seconds)
    assert (factors[3][0] > 0) == (seconds < 40)
    wp.launch(
        grid_warp._uptake_occupied,
        len(initial),
        [direct, 0, 1, 3, *factors, 2, 4],
        device=device,
    )
    np.testing.assert_array_equal(direct.numpy(), expected)


@pytest.mark.parametrize(
    "gas, rate, seconds, count",
    [
        # A wider clock puts a normal cell mass at the count threshold.
        (
            float.fromhex("0x1.d8836beb0aff2p+920"),
            float.fromhex("0x1.8fa09facca787p-649"),
            np.longdouble("3.3296323741784626384e-113"),
            float.fromhex("0x1.d8836beb0b000p+973"),
        ),
        # A one-ulp error in cell kg flips per-particle validity in
        # opposite directions for these two ordinary-clock cases.
        (
            float.fromhex("0x1.0000000000001p+39"),
            1.5 * 2.0**-600,
            float.fromhex("0x1.fffffffffffffp-461"),
            1.5 * 2.0**54,
        ),
        (
            1.5 * 2.0**100,
            1.5 * 2.0**-600,
            float.fromhex("0x1.0000000000001p-500"),
            float.fromhex("0x1.2000000000001p+76"),
        ),
        (
            1.5 * 2.0**100,
            2.0**-600,
            np.ldexp(
                np.longdouble(1)
                + np.longdouble(2.0**-53)
                + np.longdouble(2.0**-63),
                -500,
            ),
            float.fromhex("0x1.8000000000001p+75"),
        ),
    ],
)
def test_weak_uptake_normal_product_gate(device, gas, rate, seconds, count):
    """Validate the stored cell mass at neighboring particle counts."""
    with localcontext() as context:
        context.prec = 800
        n, d = seconds.as_integer_ratio()
        exposure = Decimal(rate) * n / d
        product = float(Decimal(gas) * (1 - (-exposure).exp()))
    assert product == _bounded_masses(gas, rate, seconds)[1]
    assert product > 2 * np.finfo(float).tiny
    grid = _two_cells()
    frame = replace(_still_interval(grid), end=seconds)
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    for number in (
        count,
        math.nextafter(count, 0),
        math.nextafter(count, math.inf),
    ):
        initial = [[gas, number, 1, 0], [gas, 1, 1, 0]]
        live = LiveGrid(grid, 0, "normal cell mass")
        run = GridRun(
            live,
            layout,
            initial,
            device=device,
            uptake=Uptake("gas", "fine", "product", rate),
        )
        before = run.snapshot()
        with np.errstate(all="raise"):
            # Divide the rounded cell mass, with exact half-units going
            # to zero. Doubling the duration makes a failed frame valid.
            if number >= math.ldexp(product, 1075):
                with pytest.raises(
                    ValueError, match="unrepresentable per-particle"
                ):
                    run.advance_interval(frame)
                assert run.index == 0 and not live.frames
                after = run.snapshot()
                for key, value in before.items():
                    np.testing.assert_array_equal(after[key], value)
                run.advance_interval(replace(frame, end=seconds * 2))
                expected = product * 2
            else:
                run.advance_interval(frame)
                expected = product
        assert run.index == len(live.frames) == 1
        np.testing.assert_array_equal(run.snapshot()["state"][:, 3], expected)
    direct = _array(np.array(initial), device)
    wp.launch(
        grid_warp._uptake_occupied,
        2,
        [direct, 0, 1, 3, *_uptake_factors(rate, seconds), 2, 4],
        device=device,
    )
    np.testing.assert_array_equal(direct.numpy()[:, 3], product)


@pytest.mark.parametrize("normal_exposure", [False, True])
def test_weak_uptake_mixed_clock_restart(device, tmp_path, normal_exposure):
    """Recover both product increments across a float64 clock boundary."""
    grid = _two_cells()
    # Keep rate * dt = 2**-1100. Where possible, use a duration that
    # would itself vanish if narrowed to float64 before scaling.
    wide = np.finfo(np.longdouble).minexp <= -1600
    seconds = np.ldexp(np.longdouble(1), -1600 if wide else -600)
    sink = Uptake("gas", "fine", "product", 2.0 ** (500 if wide else -500))
    gas = 2.0**900
    increment = 2.0**-200
    if normal_exposure:
        seconds = np.longdouble(2.0**-522)
        sink = replace(sink, rate=1.5 * 2.0**-500)
        gas = 2.0**-52
        increment = 2.0**-1074
    still = _still_interval(grid)
    frames = [
        replace(still, start=-seconds, end=0.0),
        replace(still, start=0.0, end=seconds),
    ]
    replay = GridReplay(grid, frames, "mixed clocks")
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    initial = [[gas, 1, 1, 0], [1, 0, 0, 0]]
    run = GridRun(replay, layout, initial, uptake=sink, device=device)
    run.advance()
    assert run.snapshot()["state"][0, 3] == increment
    direct = _array(np.array(initial), device)
    wp.launch(
        grid_warp._uptake_occupied,
        2,
        [direct, 0, 1, 3, *_uptake_factors(sink.rate, seconds), 2, 4],
        device=device,
    )
    np.testing.assert_array_equal(direct.numpy(), run.snapshot()["state"])
    replay.save(tmp_path / "forcing.npz")
    run.checkpoint(tmp_path / "state.npz")
    saved = GridReplay.load(tmp_path / "forcing.npz")
    restored = GridRun(saved, layout, initial, uptake=sink, device=device)
    restored.restore(tmp_path / "state.npz")
    for current in (run, restored):
        with np.errstate(under="warn"):
            current.advance()
        np.testing.assert_array_equal(
            current.snapshot()["state"],
            [[gas, 1, 1, 2 * increment], initial[1]],
        )


@pytest.mark.parametrize("seconds, pieces", [(37, 1), (40, 1), (40, 8)])
def test_uptake_survival_and_next_export(device, tmp_path, seconds, pieces):
    """A half-cell flush exports half the surviving gas before more uptake."""
    grid = FlowGrid(
        (1, 1, 1), ((0, 10),) * 3, ("open", "open") + ("closed",) * 4
    )
    still = _still_interval(grid)
    frames = [
        replace(
            still, start=i * seconds / pieces, end=(i + 1) * seconds / pieces
        )
        for i in range(pieces)
    ]
    flush = _still_interval(grid)
    flush.transfer[0, :2] = [-500, 500]
    frames.append(replace(flush, start=seconds, end=seconds + 1))
    replay = GridReplay(grid, frames, "still then flush")
    layout = InventoryLayout(
        ("tracer", "gas"), ("coarse",), ("seed", "product")
    )
    initial = [[1e-5, 1e-3, 1e10, 2e-4, 0]]
    sink = Uptake("gas", "coarse", "product", rate=1.0)
    run = GridRun(replay, layout, initial, uptake=sink, device=device)
    for _ in range(pieces):
        run.advance()

    gas = 1e-3 * math.exp(-seconds)
    product = 1e-3 - gas
    np.testing.assert_allclose(
        run.budget()["state"],
        [1e-5, gas, 1e10, 2e-4, product],
        rtol=ROUNDOFF,
        atol=0,
    )
    path = tmp_path / "still.npz"
    run.checkpoint(path)
    restored = GridRun(replay, layout, initial, uptake=sink, device=device)
    restored.restore(path)
    for current in (run, restored):
        current.advance()
        budget = current.budget()
        np.testing.assert_allclose(
            budget["exports"],
            [5e-6, gas / 2, 5e9, 1e-4, product / 2],
            rtol=ROUNDOFF,
            atol=0,
        )
        remaining = gas / 2 * math.exp(-1)
        np.testing.assert_allclose(
            budget["state"],
            [5e-6, remaining, 5e9, 1e-4, 5e-4 - remaining],
            rtol=ROUNDOFF,
            atol=0,
        )
    resumed = restored.snapshot()
    for key, value in run.snapshot().items():
        np.testing.assert_array_equal(resumed[key], value)


@pytest.mark.parametrize(
    "rate, gas",
    [
        (0, 1e-3),
        (1e-18, 1e-3),
        (1e-4, 1e-310),
        (1, 1e-3),
        (37, 1e-3),
        (40, 1e-3),
        (800, 1e100),
        (800, 1e-3),
    ],
)
def test_uptake_small_component(device, rate, gas):
    """Only occupied cells react, even when one fraction rounds to one."""
    grid = _two_cells()
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    initial = [[gas, 1, 1, 0], [gas, 0, 0, 0]]
    run = GridRun(
        LiveGrid(grid, 0, "first-order uptake"),
        layout,
        initial,
        uptake=Uptake("gas", "fine", "product", rate),
        device=device,
    )
    with np.errstate(under="raise"):
        run.advance_interval(_still_interval(grid))
    state = run.snapshot()["state"]
    with localcontext() as context:
        context.prec = 60
        survival = Decimal(-rate).exp()
        expected = [
            float(Decimal(gas) * factor) for factor in (survival, 1 - survival)
        ]
    np.testing.assert_allclose(
        state[0, [0, 3]], expected, rtol=ROUNDOFF, atol=0
    )
    np.testing.assert_array_equal(state[1], initial[1])
    # GridRun on CPU uses NumPy. Exercise the Warp CPU kernel directly too.
    direct = _array(np.array(initial), device)
    wp.launch(
        grid_warp._uptake_occupied,
        2,
        [direct, 0, 1, 3, *_uptake_factors(rate, 1.0), 2, 4],
        device=device,
    )
    np.testing.assert_allclose(direct.numpy(), state, rtol=ROUNDOFF, atol=0)


@pytest.mark.parametrize("clock", [np.float64, np.longdouble])
@pytest.mark.parametrize(
    "seconds, rate", [(708, 1), (710, 1), (750, 1), (1, 800)]
)
@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_uptake_storage_rounding(device, clock, seconds, rate, policy):
    """Round subnormal and vanishing gas only after computing survival."""
    grid = _two_cells()
    end = clock(seconds)
    if seconds == 708:
        # The larger inventory resolves a quarter of a float64 clock tick
        # on wider clocks, just before exp(-dt) becomes subnormal.
        end += clock(2.0**-45)
    frame = replace(_still_interval(grid), start=clock(0), end=end)
    run = GridRun(
        GridReplay(grid, [frame], "storage precision"),
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        [[1e-3, 1, 1, 0], [1e100, 1, 1, 0]],
        uptake=Uptake("gas", "fine", "product", rate),
        device=device,
    )
    with np.errstate(under=policy):
        settings = np.geterr()
        run.advance()
        assert np.geterr() == settings
    state = run.snapshot()["state"]
    numerator, denominator = end.as_integer_ratio()
    survival = (-Decimal(numerator) * rate / denominator).exp()
    assert state[0, 0] == float(Decimal(1e-3) * survival)
    assert state[1, 0] == pytest.approx(
        float(Decimal(1e100) * survival), rel=ROUNDOFF, abs=0
    )
    np.testing.assert_array_equal(state[:, 3], [1e-3, 1e100])


@pytest.mark.parametrize("clock", [np.float64, np.longdouble])
@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_weak_uptake_after_strong_frame(device, clock, policy, tmp_path):
    """A short second frame consumes part of the subnormal gas tail."""
    grid = _two_cells()
    still = _still_interval(grid)
    frames = [
        replace(still, start=clock(0), end=clock(715)),
        replace(still, start=clock(715), end=clock(715.0001)),
    ]
    replay = GridReplay(grid, frames, "strong then weak uptake")
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    initial = [[1, 1, 1, 0], [1e-310, 0, 0, 0]]
    sink = Uptake("gas", "fine", "product", 1.0)
    run = GridRun(replay, layout, initial, uptake=sink, device=device)
    run.advance()
    assert run.snapshot()["state"][0, 0] == float(Decimal(-715).exp())
    path = tmp_path / "strong.npz"
    run.checkpoint(path)
    restored = GridRun(replay, layout, initial, uptake=sink, device=device)
    restored.restore(path)
    expected = float(Decimal(-715.0001).exp())
    for current in (run, restored):
        with np.errstate(under=policy):
            settings = np.geterr()
            current.advance()
            assert np.geterr() == settings
        np.testing.assert_array_equal(
            current.snapshot()["state"], [[expected, 1, 1, 1], initial[1]]
        )


def test_strong_uptake_product_overflow_rolls_back(device):
    """A permissible gas underflow must not hide an overflowing product."""
    grid = _two_cells()
    run = GridRun(
        LiveGrid(grid, 0, "product overflow"),
        InventoryLayout(("gas",), ("fine",), ("product",)),
        [[1e-3, 1, 1], [1e308, 1, 1e308]],
        uptake=Uptake("gas", "fine", "product", 1.0),
        device=device,
    )
    frame = replace(_still_interval(grid), end=np.longdouble(710))
    before = run.snapshot()
    with np.errstate(under="raise"):
        settings = np.geterr()
        with pytest.raises(ValueError, match="overflow|invalid grid"):
            run.advance_interval(frame)
        assert np.geterr() == settings
    assert run.index == 0
    after = run.snapshot()
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value)


@pytest.mark.parametrize("policy", ["raise", "warn"])
@pytest.mark.parametrize("seconds, neighbor", [(720, 0.0), (715, 0.25)])
def test_transport_after_strong_uptake(
    device, tmp_path, policy, seconds, neighbor
):
    """Half stays in the donor. The rest leaves or reaches the next cell."""
    grid = _two_cells(open_ends=True)
    still = replace(_still_interval(grid), end=seconds)
    flush = replace(_still_interval(grid), start=seconds, end=seconds + 1)
    # Each cell has 2 m³. At 720 s even halving the gas requires rounding.
    # At 715 s the half is exact but each quarter needs rounding.
    exported = 0.5 - neighbor
    flush.transfer[0, :2] = [2 * exported, 2 * neighbor]
    flush.transfer[1, 0] = -2 * neighbor
    replay = GridReplay(grid, [still, flush], "trace gas exchange")
    layout = InventoryLayout(("gas",), ("fine",), ("seed", "product"))
    initial = [[1, 1, 1, 0], [0, 0, 0, 0]]
    sink = Uptake("gas", "fine", "product", 1.0)
    run = GridRun(replay, layout, initial, uptake=sink, device=device)
    run.advance()
    gas = float(Decimal(-seconds).exp())
    assert run.snapshot()["state"][0, 0] == gas
    path = tmp_path / "before-flush.npz"
    run.checkpoint(path)
    restored = GridRun(replay, layout, initial, uptake=sink, device=device)
    restored.restore(path)

    def cell(share):
        # Transport rounds the transferred mass before the next uptake.
        remaining = float(Decimal(gas * share) * Decimal(-1).exp())
        return [remaining, share, share, share]

    for current in (run, restored):
        with np.errstate(under=policy):
            settings = np.geterr()
            current.advance()
            assert np.geterr() == settings
        result = current.snapshot()
        np.testing.assert_array_equal(
            result["state"], [cell(0.5), cell(neighbor)]
        )
        np.testing.assert_array_equal(
            result["exports"],
            [[gas * exported, exported, exported, exported], [0, 0, 0, 0]],
        )
        np.testing.assert_array_equal(result["imports"], 0)


@pytest.mark.parametrize("policy", ["raise", "warn"])
def test_host_after_strong_uptake(device, policy):
    """A subnormal host budget must still reject a missing gas lane."""
    grid = _two_cells()
    still = replace(_still_interval(grid), end=715)
    next_frame = replace(still, start=715, end=716)
    initial = np.array([[1.0, 1, 1, 0], [0, 0, 0, 0]])
    run = GridRun(
        GridReplay(grid, [still, next_frame], "stationary host"),
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        initial,
        uptake=Uptake("gas", "fine", "product", 1.0),
        owner="host",
        device=device,
    )
    zero = np.zeros_like(initial)
    run.advance(HostTransport(0, 715, initial, zero, zero))
    before = run.snapshot()
    assert before["state"][0, 0] == float(Decimal(-715).exp())
    host = HostTransport(715, 716, before["state"], zero, zero)
    missing = before["state"].copy()
    missing[0, 0] = 0
    with np.errstate(under=policy):
        settings = np.geterr()
        with pytest.raises(ValueError, match="inventories disagree"):
            run.advance(replace(host, inventories=missing))
        assert run.index == 1
        after = run.snapshot()
        for key, value in before.items():
            np.testing.assert_array_equal(after[key], value)
        run.advance(host)
        assert np.geterr() == settings
    assert run.snapshot()["state"][0, 0] == float(Decimal(-716).exp())


@pytest.mark.parametrize("policy", ["raise", "warn"])
@pytest.mark.parametrize("wide", ["inventories", "imports", "exports"])
def test_wide_host_after_strong_uptake(device, policy, wide):
    """Round each host input independently when moving 30% of trace gas."""
    grid = _two_cells(open_ends=True)
    still = replace(_still_interval(grid), end=715)
    frames = [still, replace(still, start=715, end=716)]
    initial = np.array([[1.0, 1, 1, 0], [0, 0, 0, 0]])
    run = GridRun(
        GridReplay(grid, frames, "wide host"),
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        initial,
        uptake=Uptake("gas", "fine", "product", 1.0),
        owner="host",
        device=device,
    )
    zero = np.zeros_like(initial)
    run.advance(HostTransport(0, 715, initial, zero, zero))
    before = run.snapshot()["state"]
    gas = Decimal(float(Decimal(-715).exp()))
    assert before[0, 0] == float(gas)
    share = float(gas * Decimal("0.3"))
    with np.errstate(under="ignore"):
        moved = before.astype(np.longdouble) * np.longdouble("0.3")
        rows = before - moved
        if wide == "inventories":
            # Redistribute to the second cell without a boundary flux.
            rows[1] = moved[0]
            host = HostTransport(715, 716, rows, zero, zero)
        elif wide == "imports":
            # Equal import and export leave the original inventory intact.
            host = HostTransport(715, 716, before, moved, moved.astype(float))
        else:
            host = HostTransport(715, 716, rows.astype(float), zero, moved)

    with np.errstate(under=policy):
        settings = np.geterr()
        run.advance(host)
        assert np.geterr() == settings
    result = run.snapshot()
    transfer = [[share, 0.3, 0.3, 0.3], [0, 0, 0, 0]]
    np.testing.assert_array_equal(
        result["imports"], transfer if wide == "imports" else zero
    )
    np.testing.assert_array_equal(
        result["exports"], zero if wide == "inventories" else transfer
    )
    left = float(gas) if wide == "imports" else float(gas * Decimal("0.7"))
    right = share if wide == "inventories" else 0.0
    np.testing.assert_array_equal(
        result["state"][:, 0],
        [float(Decimal(value) * Decimal(-1).exp()) for value in (left, right)],
    )


@pytest.mark.parametrize("tenths, error", [(3, 1), (5, -1)])
def test_host_split_must_balance_after_rounding(device, tenths, error):
    """Round the export first when both gas shares land on half steps."""
    grid = _two_cells(open_ends=True)
    still = replace(_still_interval(grid), end=720)
    frames = [still, replace(still, start=720, end=721)]
    initial = np.array([[1.0, 1, 1, 0], [0, 0, 0, 0]])
    run = GridRun(
        GridReplay(grid, frames, "host split"),
        InventoryLayout(("gas",), ("fine",), ("seed", "product")),
        initial,
        uptake=Uptake("gas", "fine", "product", 1.0),
        owner="host",
        device=device,
    )
    zero = np.zeros_like(initial)
    run.advance(HostTransport(0, 720, initial, zero, zero))
    before = run.snapshot()
    gas = before["state"][0, 0]
    assert gas == float(Decimal(-720).exp())

    # Split in units of the smallest float64 spacing so the two exact
    # halves of a step survive until conversion, even for a 30% export.
    step = np.finfo(float).smallest_subnormal
    units = gas / step
    outgoing = units * tenths / 10
    rows = before["state"].astype(np.longdouble)
    exports = np.zeros_like(rows)
    with np.errstate(under="ignore"):
        exports[0, 0] = np.longdouble(outgoing) * step
        rows[0, 0] = np.longdouble(units - outgoing) * step
        rounded = exports.astype(float)
        stored = rows.astype(float)
    assert stored[0, 0] + rounded[0, 0] - gas == error * step

    with np.errstate(under="raise"):
        with pytest.raises(ValueError, match="inventories disagree"):
            run.advance(HostTransport(720, 721, rows, zero, exports))
        assert run.index == 1
        after = run.snapshot()
        for key, value in before.items():
            np.testing.assert_array_equal(after[key], value)

        retained = before["state"] - rounded
        run.advance(HostTransport(720, 721, retained, zero, rounded))
    assert run.index == 2
    result = run.snapshot()
    assert rounded[0, 0] == round(outgoing) * step
    np.testing.assert_array_equal(result["exports"], rounded)
    np.testing.assert_array_equal(result["imports"], zero)
    expected = float(Decimal(float(retained[0, 0])) * Decimal(-1).exp())
    assert result["state"][0, 0] == expected


@pytest.mark.skipif(
    bool(
        np.finfo(np.longdouble).smallest_subnormal
        >= np.finfo(float).smallest_subnormal
    ),
    reason="longdouble has no smaller subnormals on this platform",
)
@pytest.mark.parametrize("field", ["inventories", "imports", "exports"])
@pytest.mark.parametrize("policy", ["ignore", "raise", "warn"])
@pytest.mark.parametrize("dtype", [np.longdouble, object])
def test_host_rejects_negative_before_rounding(device, field, policy, dtype):
    """A negative trace must not become an admissible signed zero."""
    grid = _two_cells()
    initial = np.zeros((2, 2))
    run = GridRun(
        LiveGrid(grid, 0, "host sign check"),
        GASES,
        initial,
        owner="host",
        device=device,
    )
    frame = _still_interval(grid)
    host = HostTransport(0, 1, initial, initial, initial)
    values = initial.astype(dtype)
    tiny = np.finfo(np.longdouble).smallest_subnormal
    values[0, 0] = -tiny
    candidate = replace(host, **{field: values})
    before = run.snapshot()
    with np.errstate(under=policy):
        settings = np.geterr()
        with pytest.raises(ValueError, match="invalid"):
            run.advance_interval(frame, candidate)
        assert run.index == 0
        assert not run.forcing.frames
        after = run.snapshot()
        for key, value in before.items():
            np.testing.assert_array_equal(after[key], value)
        # Genuine negative zero and a positive share below float64 range
        # remain admissible on retry.
        values[0] = [-0.0, tiny]
        run.advance_interval(frame, candidate)
        assert np.geterr() == settings
    assert run.index == 1
    for value in run.snapshot().values():
        np.testing.assert_array_equal(value, initial)


def test_host_boundary_budget_closes_for_each_species_before_publication():
    """Opposite mass errors cancel in the aggregate but misroute two tracers."""
    grid = _two_cells(open_ends=True)
    frame = _still_interval(grid)
    initial = np.array([[5, 2], [3, 4]]) * 1e-6
    run = GridRun(
        LiveGrid(grid, 0, "externally transported fields"),
        GASES,
        initial,
        owner="host",
    )
    # Imports add 1 mg of A and exports remove 2 mg of B. The final totals
    # therefore must be [9, 4] mg, even though the forged [8, 5] sums to 13 mg.
    imported = np.array([[1, 0], [0, 0]]) * 1e-6
    exported = np.array([[0, 0], [0, 2]]) * 1e-6
    final = np.array([[4, 3], [4, 2]]) * 1e-6

    before = run.snapshot()
    with pytest.raises(ValueError, match="inventories disagree"):
        run.advance_interval(
            frame, HostTransport(0, 1, final, imported, exported)
        )
    assert run.index == 0
    np.testing.assert_array_equal(run.snapshot()["state"], initial)
    assert not run.forcing.frames
    assert run.forcing.times == [0.0]
    after = run.snapshot()
    for ledger in ("imports", "exports"):
        np.testing.assert_array_equal(after[ledger], before[ledger])

    # Retry the same interval with the corrected allocation. Each boundary
    # transfer must appear exactly once, even after the rejected attempt.
    corrected = np.array([[5, 2], [4, 2]]) * 1e-6
    run.advance_interval(
        frame, HostTransport(0, 1, corrected, imported, exported)
    )
    accepted = run.snapshot()
    np.testing.assert_array_equal(accepted["state"], corrected)
    np.testing.assert_array_equal(accepted["imports"], imported)
    np.testing.assert_array_equal(accepted["exports"], exported)
    assert run.forcing.times == [0.0, 1.0]


def test_volume_exchange_precedes_uptake_over_the_full_interval(device):
    """Mix a gas pulse into a seeded cell before applying its half-life."""
    grid = FlowGrid((3, 1, 1), ((0, 6), (0, 1), (0, 1)))
    frame = replace(_still_interval(grid), end=3.0)
    frame.mixing[:-1, 1] = frame.mixing[1:, 0] = 1.0
    run = GridRun(
        LiveGrid(grid, 0, "gas exchange and uptake"),
        InventoryLayout(("gas",), ("fine",), ("product", "seed")),
        [[8e-6, 0, 0, 0], [0, 0, 0, 0], [0, 6, 0, 6e-17]],
        uptake=Uptake("gas", "fine", "product", rate=np.log(2) / 3),
        device=device,
    )
    run.advance_interval(frame)

    # The central cell exchanges its full 2 m³, requiring two substeps.
    # Each face exchanges 1/4 of a cell per substep. Gas in mg goes from
    # [8, 0, 0] to [6, 2, 0] to [5, 2.5, 0.5]. Seeds travel in reverse
    # and reach the left cell only on step two. Then 3 s of uptake halves
    # the gas in every cell, including the last one to receive seeds.
    np.testing.assert_allclose(
        run.snapshot()["state"],
        [
            [2.5e-6, 0.375, 2.5e-6, 0.375e-17],
            [1.25e-6, 1.875, 1.25e-6, 1.875e-17],
            [0.25e-6, 3.75, 0.25e-6, 3.75e-17],
        ],
        rtol=ROUNDOFF,
        atol=0,
    )


@pytest.mark.parametrize("owner", ["particula", "host"])
@pytest.mark.parametrize("with_uptake", [False, True])
@pytest.mark.parametrize("dilute", [False, True])
def test_occupancy_before_uptake(device, owner, with_uptake, dilute):
    """A settling neighbor cannot supply the missing seed of another bin."""
    grid = FlowGrid(
        (2, 1, 1),
        ((0, 3), (0, 1), (0, 3)),
        ("closed",) * 4 + ("open", "closed"),
        bed=(2, 2, 0),
    )
    # Transfer 1/4 of the 1.5 m³ donor and export 1/4 of the 3 m³
    # receiver through its floor, both from the pre-transport inventory.
    frame = _still_interval(grid)
    frame.transfer[0, 1] = 0.375
    frame.transfer[1, 0] = -0.375
    frame.transfer[1, 4] = 0.75
    layout = InventoryLayout(("gas",), ("fine", "coarse"), ("seed", "water"))
    uptake = (
        Uptake("gas", "coarse", "water", np.log(2)) if with_uptake else None
    )
    count = 2.0**-1000 if dilute else 8.0
    seed = float(np.finfo(float).smallest_subnormal) if dilute else 8e-17
    initial = np.array(
        [[0, 0, count, 0, 0, seed, 0], [8e-16, 4, 0, 4e-18, 0, 0, 0]]
    )
    moved = np.array(
        [
            [0, 0, 0.75 * count, 0, 0, 0.75 * seed, 0],
            [6e-16, 3, count / 4, 3e-18, 0, seed / 4, 0],
        ]
    )
    exports = np.zeros_like(initial)
    exports[1] = [2e-16, 1, 0, 1e-18, 0, 0, 0]
    host = None
    if owner == "host":
        host = HostTransport(0, 1, moved, np.zeros_like(initial), exports)
    live = LiveGrid(grid, 0, "unequal volumes")
    run = GridRun(
        live, layout, initial, owner=owner, uptake=uptake, device=device
    )
    if dilute:
        assert moved[1, 2] > 0 and moved[1, 5] == 0
        before = run.snapshot()
        with pytest.raises(ValueError, match="same bins"):
            run.advance_interval(frame, host)
        assert run.index == 0 and not live.frames and live.times == [0.0]
        after = run.snapshot()
        for key in before:
            np.testing.assert_array_equal(after[key], before[key])
        return

    assert run.advance_interval(frame, host) == 1
    expected = moved.copy()
    if with_uptake:
        expected[1, [0, 6]] = 3e-16  # One half-life after the floor loss.
    result = run.snapshot()
    np.testing.assert_allclose(result["state"], expected, rtol=ROUNDOFF, atol=0)
    np.testing.assert_allclose(
        result["exports"], exports, rtol=ROUNDOFF, atol=0
    )


@pytest.mark.parametrize("units", [1, 3])
@pytest.mark.parametrize("normal_mass", [False, True])
def test_substeps_preserve_interval_mixing(device, units, normal_mass):
    """Two half steps must keep the original flux even for odd subnormals."""
    grid = FlowGrid((4, 1, 1), ((0, 4), (0, 1), (0, 1)), ("closed",) * 6)
    tiny = np.finfo(float).smallest_subnormal
    mass = units * (1.0 if normal_mass else tiny)
    frame = replace(_still_interval(grid), dry_air_mass=np.full(4, mass))
    frame.mixing[0, 1] = frame.mixing[1, 0] = units * tiny
    # An independent pair ensures two steps even for normal carrier mass.
    frame.mixing[2, 1] = frame.mixing[3, 0] = mass
    layout = InventoryLayout(("gas",), ("fine",), ("seed",))
    initial = np.zeros((4, 3))
    initial[0] = [4, 2, 2]
    run = GridRun(
        GridReplay(grid, [frame], "mixing"), layout, initial, device=device
    )
    with np.errstate(under="raise"):
        run.advance()
    state = run.snapshot()["state"]
    moved = initial[0] * (tiny if normal_mass else 0.5)
    np.testing.assert_array_equal(state[1], moved)
    np.testing.assert_array_equal(state[0], initial[0] - moved)
    np.testing.assert_array_equal(state.sum(axis=0), initial[0])


def test_substeps_preserve_boundary_ledgers(device):
    """Each step imports one subnormal unit and exports one kg per tracer."""
    grid = _two_cells(open_ends=True)
    tiny = np.finfo(float).smallest_subnormal
    frame = replace(_still_interval(grid), dry_air_mass=np.full(2, tiny))
    frame.transfer[:, :2] = [-tiny, tiny]
    run = GridRun(
        GridReplay(grid, [frame], "through flow"),
        GASES,
        np.full((2, 2), 2.0),
        inlet_mixing_ratio=[2.0, 2.0],
        device=device,
    )
    run.advance()
    result = run.snapshot()
    np.testing.assert_array_equal(result["imports"][0], [2 * tiny, 2 * tiny])
    np.testing.assert_array_equal(result["exports"][1], [2, 2])


@pytest.mark.parametrize(
    "ratio, units", [(1 / 3, 0), (np.nextafter(1 / 3, 1), 2)]
)
def test_inlet_rounds_each_substep_once(device, ratio, units):
    """The two ratios straddle a half-unit import on each of two substeps."""
    grid = FlowGrid(
        (1, 2, 1), ((0, 1), (0, 2), (0, 1)), ("open", "open") + ("closed",) * 4
    )
    tiny = np.finfo(float).smallest_subnormal
    mass = np.array([3 * tiny, 2.0])
    frame = replace(_still_interval(grid), dry_air_mass=mass)
    frame.transfer[:, 0] = -mass
    frame.transfer[:, 1] = mass
    inlet = np.zeros((2, 6, 2))
    inlet[0, 0] = [ratio, 2.0]
    # The other face carries a normal flow and a tiny inlet mixing ratio.
    inlet[1, 0] = [tiny, 1.0]
    run = GridRun(
        GridReplay(grid, [frame], "inlet rounding"),
        GASES,
        np.zeros((2, 2)),
        inlet_mixing_ratio=inlet,
        device=device,
    )
    run.advance()
    np.testing.assert_array_equal(
        run.snapshot()["imports"], [[units * tiny, 6 * tiny], [2 * tiny, 2.0]]
    )


@pytest.mark.parametrize(
    "steps, flux_units, ratio, expected_units",
    [
        (3, 3, 2.5, 6),  # 2.5 units per step rounds to two.
        (5, 5, 0.5, 0),  # Half a unit rounds to zero, as does the seed.
        (3, 2, 0.75, 0),  # The carrier share itself is not representable.
        (3, 1, 1.75, 3),  # A share below one unit still imports a unit.
    ],
)
def test_odd_substeps_round_inlet_ties_to_even(
    device, steps, flux_units, ratio, expected_units
):
    """Splitting the inlet must not create a count without material."""
    grid = FlowGrid(
        (1, 2, 1), ((0, 1), (0, 2), (0, 1)), ("open", "open") + ("closed",) * 4
    )
    tiny = np.finfo(float).smallest_subnormal
    flux = flux_units * tiny
    frame = replace(_still_interval(grid), dry_air_mass=np.array([flux, 1.0]))
    # The independent second row determines the number of substeps.
    frame.transfer[:, 0] = [-flux, -(steps - 0.5) * 0.8]
    frame.transfer[:, 1] = -frame.transfer[:, 0]
    inlet = np.zeros((2, 6, 3))
    inlet[0, 0] = [ratio, ratio, np.nextafter(ratio, 0)]
    layout = InventoryLayout(("gas",), ("fine",), ("seed",))
    run = GridRun(
        GridReplay(grid, [frame], "odd substeps"),
        layout,
        np.zeros((2, 3)),
        inlet_mixing_ratio=inlet,
        device=device,
    )
    run.advance()
    assert run.index == 1
    np.testing.assert_array_equal(
        run.snapshot()["imports"][0], expected_units * tiny
    )
    np.testing.assert_array_equal(
        run.inlet.numpy() if run.gpu else run.inlet, inlet
    )
    assert frame.transfer[0, 0] == -flux


@pytest.mark.parametrize("dry_mass", [8.0, 2.0**1023])
@pytest.mark.parametrize("units", [1, 12])
def test_face_transfer_with_subnormal_fraction(device, dry_mass, units):
    """Preserve the flux when the carrier fraction loses significant bits."""
    grid = _two_cells(open_ends=True)
    flux = units * np.finfo(float).smallest_subnormal
    right = dry_mass / 2
    frame = replace(
        _still_interval(grid), dry_air_mass=np.array([dry_mass, right])
    )
    frame.transfer[:, :2] = [-flux, flux]
    # Each donor carries one kg of its own tracer per kg of dry air.
    # For 12 units over 8 kg the fraction rounds from 1.5 units to 2.
    run = GridRun(
        GridReplay(grid, [frame], "trace dry-air flux"),
        GASES,
        [[dry_mass, 0], [0, right]],
        device=device,
    )
    with np.errstate(under="raise", over="raise"):
        run.advance()
    result = run.snapshot()
    np.testing.assert_array_equal(
        result["state"], [[dry_mass, 0], [flux, right]]
    )
    np.testing.assert_array_equal(result["exports"], [[0, 0], [0, flux]])


def test_host_grid_transport_balances_advection_mixing_and_open_boundaries():
    """One substep uses each donor's fixed dry-air mass and separate ledgers."""
    grid = _two_cells(open_ends=True)
    frame = replace(_still_interval(grid), dry_air_mass=np.array([1.0, 2.0]))
    frame.transfer[:, :2] = [-0.5, 0.5]
    frame.mixing[0, 1] = frame.mixing[1, 0] = 0.25
    inlet = np.zeros((2, 6, 2))
    inlet[0, 0] = np.array([2, 4]) * 1e-6
    run = GridRun(
        LiveGrid(grid, 0, "dry-air transport"),
        GASES,
        np.array([[4, 10], [12, 8]]) * 1e-6,
        inlet_mixing_ratio=inlet,
    )

    run.advance_interval(frame)
    state = run.snapshot()
    # Left keeps 1/4 of its mass, gains 1/8 of right, plus the exterior inflow.
    # Right keeps 5/8 of its mass, gains 3/4 of left.
    np.testing.assert_allclose(
        state["state"],
        np.array([[3.5, 5.5], [10.5, 12.5]]) * 1e-6,
        rtol=ROUNDOFF,
        atol=0,
    )
    np.testing.assert_allclose(
        state["imports"],
        np.array([[1, 2], [0, 0]]) * 1e-6,
        rtol=ROUNDOFF,
        atol=0,
    )
    np.testing.assert_allclose(
        state["exports"],
        np.array([[0, 0], [3, 2]]) * 1e-6,
        rtol=ROUNDOFF,
        atol=0,
    )


def test_frame_limits_total_outgoing_fraction_across_two_faces():
    """Simultaneous exchange on two periodic faces needs two substeps."""
    grid = FlowGrid(
        (3, 1, 1), ((0, 3), (0, 1), (0, 1)), ("periodic",) * 2 + ("closed",) * 4
    )
    frame = _still_interval(grid)
    frame.mixing[:, :2] = 0.75
    run = GridRun(
        LiveGrid(grid, 0, "closed mixing ring"),
        InventoryLayout(("tracer",)),
        np.array([[8], [0], [0]]) * 1e-6,
    )

    run.advance_interval(frame)

    # Each substep retains 1/4 and exchanges 3/8 with either neighbor.
    # The pulse [8, 0, 0] mg becomes [2, 3, 3] and then [2.75, 2.625, 2.625].
    np.testing.assert_allclose(
        run.snapshot()["state"].ravel(),
        np.array([2.75, 2.625, 2.625]) * 1e-6,
        rtol=ROUNDOFF,
        atol=0,
    )


@pytest.fixture(params=["cpu", "cuda:0"], name="device")
def grid_device(request):
    """Run the Warp kernels on CPU and optionally native CUDA."""
    if request.param == "cuda:0" and not cuda_available(wp):
        pytest.skip("native CUDA unavailable")
    return request.param


def _array(values, device, *, dtype=wp.float64):
    return wp.array(values, dtype=dtype, device=device)


def test_warp_transport_diffuses_with_donor_concentrations(device):
    """Equal m³ of exchange between unequal cells have unequal mass fluxes."""
    neighbors = _array(
        [[-1, 1, -1, -1, -1, -1], [0, -1, -1, -1, -1, -1]],
        device,
        dtype=wp.int32,
    )
    with_exchange = _array([[0, 0.5, 0, 0, 0, 0], [0.5, 0, 0, 0, 0, 0]], device)
    volume = _array([2, 5], device)
    old = _array(np.array([[10, 8], [5, 35]]) * 1e-6, device)
    inlet = wp.zeros((2, 6, 2), dtype=wp.float64, device=device)
    state, imports, exports = [wp.zeros_like(old) for _ in range(3)]
    wp.launch(
        grid_warp.transport,
        (2, 2),
        [
            neighbors,
            with_exchange,
            with_exchange,
            volume,
            inlet,
            old,
            state,
            imports,
            exports,
        ],
        device=device,
    )

    # Exchanging 0.5 m³ moves 2 mg of A left to right and 1.5 mg of B in reverse.
    np.testing.assert_allclose(
        state.numpy(),
        np.array([[8, 9.5], [7, 33.5]]) * 1e-6,
        rtol=ROUNDOFF,
        atol=0,
    )
    np.testing.assert_array_equal(imports.numpy(), np.zeros((2, 2)))
    np.testing.assert_array_equal(exports.numpy(), np.zeros((2, 2)))


def test_warp_uptake_moves_mass_only_to_occupied_bins(device):
    """A fixed fraction is deposited once regardless of represented count."""
    initial = np.array(
        [[4, 5, 9, 2], [8, 0, 0, 1], [8, 13, 14, 4]], dtype=float
    )
    initial[:, [0, 2, 3]] *= 1e-6
    state = _array(initial, device)
    wp.launch(grid_warp.uptake, 3, [state, 0, 1, 2, 0.25], device=device)

    expected = initial.copy()
    expected[:, 0] = np.array([3, 8, 6]) * 1e-6
    expected[:, 2] = np.array([10, 0, 16]) * 1e-6
    np.testing.assert_allclose(state.numpy(), expected, rtol=ROUNDOFF, atol=0)


@pytest.mark.parametrize("retain", [False, True])
def test_warp_uptake_requires_material_in_the_receiving_bin(device, retain):
    """Deposit once only when the middle bin has both count and material."""
    # Two gases, three counts, then (seed, product) kg for each bin.
    # Gas 1 feeds the middle bin (count 3, seed 7, product 8).
    initial = np.array(
        [
            [1, 8, 0, 2, 0, 0, 0, 0, 0, 0, 0],  # Count alone.
            [1, 8, 1, 2, 1, 0, 3, 0, 0, 4, 0],  # Material only next door.
            [1, 8, 0, 0, 0, 0, 0, 5, 0, 0, 0],  # Seed without count.
            [1, 8, 0, 2, 0, 0, 0, 0, 5, 0, 0],  # Product alone.
            [1, 8, 0, 2, 0, 0, 0, 5, 0, 0, 0],  # Seed alone.
            [1, 8, 0, 2, 0, 0, 0, 5, 3, 0, 0],  # Both materials.
        ],
        dtype=float,
    )
    expected = initial.copy()
    # Retain or transfer one quarter of 8 kg in the last three rows.
    expected[3:, 1] = 2 if retain else 6
    expected[3:, 8] = [11, 6, 9] if retain else [7, 2, 5]
    state = _array(initial, device)
    wp.launch(
        grid_warp._uptake_occupied,
        len(initial),
        [state, 1, 3, 8, retain, 0.25, 1.0, grid_warp._Exposure(), 7, 9],
        device=device,
    )
    np.testing.assert_array_equal(state.numpy(), expected)


def test_warp_particle_totals_keep_signed_charge_and_mass_by_fate(device):
    """Deposited charges cancel partially while other fates stay separate."""
    fate = _array([2, 1, 0, 3, 2], device, dtype=wp.int32)
    payloads = np.array(
        [
            [3, -6, 9, 4],
            [2, 2, 4, 8],
            [5, 15, 5, 15],
            [4, -16, 16, 12],
            [7, 7, 14, 7],
        ],
        dtype=float,
    )
    payloads[:, 2:] *= 1e-15
    totals = wp.zeros((4, 4), dtype=wp.float64, device=device)
    wp.launch(
        grid_warp.particle_totals,
        payloads.shape,
        [fate, _array(payloads, device), totals],
        device=device,
    )

    total = totals.numpy()
    np.testing.assert_array_equal(
        total[:, :2], [[5, 15], [2, 2], [10, 1], [4, -16]]
    )
    np.testing.assert_allclose(
        total[:, 2:],
        np.array([[5, 15], [4, 8], [23, 11], [16, 12]]) * 1e-15,
        rtol=ROUNDOFF,
        atol=0,
    )
