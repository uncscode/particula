"""Analytical controls for prescribed parcel histories and tracer transport."""

from dataclasses import replace
from decimal import Decimal, localcontext
from math import exp, expm1, pi

import numpy as np
import pytest
import warp as wp
from particula.dynamics import _parcel_experiment as experiment
from particula.dynamics.parcel import ParcelInitialState
from particula.dynamics.parcel_cluster import (
    Connection,
    ParcelCluster,
    run_cluster,
)
from particula.dynamics.parcel_replay import OrganicForcing, ParcelTrace, replay
from particula.dynamics.tests.parcel_fixtures import (  # noqa: F401
    parcel_device_fixture,
)
from particula.gpu.kernels import parcel_replay as kernels

# A few float64 products, reductions and elementary functions. Never let
# an absolute floor in kg conceal a missing trace constituent.
RTOL = 5e-14


def _trace(name="A"):
    """Synthetic 2 kg dry-air parcel with two independently occupied bins."""
    initial = ParcelInitialState(
        np.array([50e-9, 100e-9]),
        np.array([3e6, 1e6]),
        0.5,
        85_000.0,
        293.0,
        0.008,
        dry_air_mass=2.0,
    )
    return ParcelTrace(
        name,
        "synthetic",
        np.array([4, 5, 6]),
        np.zeros(3),
        np.full(3, 293.0),
        np.full(3, 85_000.0),
        np.full(3, 2.0),
        np.full(3, 0.008),
        initial,
        np.array([100e-9, 150e-9]),
        dry_density=1500.0,
    )


@pytest.mark.parametrize("depth", [1e-17, 1e-10, 0.5, 1.0, 40.0, 1600.0])
def test_local_preserves_both_first_order_reservoirs(device, depth):
    """Resolve weak uptake and the residual gas after strong uptake.

    OpenStax (2019), Chemistry 2e §12.4, first-order reactions
    https://openstax.org/books/chemistry-2e/pages/12-4-integrated-rate-laws
    Particula developers (2026), Replaying prescribed water vapor
    https://particula.science/theory/thermodynamics/parcel-dynamics/
    At fixed volume dG/dt = -kG gives G/G0 = exp(-k dt). In this synthetic
    source-free parcel the complementary mass goes to bins in a 3:1 count
    ratio. The extreme cases probe continuous mass arithmetic below
    molecular resolution. Evaluate each small fraction directly.
    """
    mass = 8e-9  # kg
    trace = replace(_trace(), organic=OrganicForcing("soa", mass, 2 * depth))
    # Two half-second steps to the first record.
    result = replay(trace, max_step=0.5, device=device, stop_index=1)
    np.testing.assert_allclose(
        result.organic_gas[1], mass * exp(-2 * depth), rtol=RTOL, atol=0
    )
    np.testing.assert_allclose(
        result.bin_organic[1],
        -mass * expm1(-2 * depth) * np.array([0.75, 0.25]),
        rtol=RTOL,
        atol=0,
    )


def test_local_particle_free_parcel_retains_all_organic_gas(device):
    """Without particles the first-order sink has no receiving surface.

    Particula developers (2026), Replaying prescribed water vapor
    https://particula.science/theory/thermodynamics/parcel-dynamics/
    The sink applies only with particles present. In a synthetic isolated
    parcel with no source and zero represented count, all 8 µg must stay
    in the gas even with a prescribed uptake coefficient of 1 s⁻¹.
    """
    trace = _trace()
    trace = replace(
        trace,
        initial=replace(trace.initial, number=np.zeros(2)),
        organic=OrganicForcing(initial_gas=8e-9, uptake_rate=1.0),
    )
    result = replay(trace, max_step=0.5, device=device)
    np.testing.assert_array_equal(result.organic_gas, [8e-9] * 3)
    np.testing.assert_array_equal(result.bin_organic, np.zeros((3, 2)))


@pytest.mark.parametrize("depth", [float.fromhex("0x1p-1074"), 746.0])
def test_local_rounds_trace_mass_after_scaling(device, depth):
    """A tiny fraction can still represent several float64 mass increments.

    OpenStax (2019), Chemistry 2e §12.4, first-order reactions
    https://openstax.org/books/chemistry-2e/pages/12-4-integrated-rate-laws
    Scale the synthetic parcel by 10⁹ at fixed concentrations. After 1 s,
    8 exp(-k) kg survives and the two bins share the balance 3:1. Use 400
    decimal digits to resolve a gain of order 10⁻³²³ kg before rounding
    each mass once. These numerical limits have no molecular interpretation.
    """
    trace = _trace()
    trace = replace(
        trace,
        initial=replace(
            trace.initial, dry_air_mass=2e9, number=trace.initial.number * 1e9
        ),
        volume=trace.volume * 1e9,
        organic=OrganicForcing(initial_gas=8.0, uptake_rate=depth),
    )
    result = replay(trace, max_step=1.0, device=device, stop_index=1)
    with localcontext() as context:
        context.prec = 400
        gas = 8 * (-Decimal(depth)).exp()
        gain = 8 - gas
        expected = [float(gas), float(3 * gain / 4), float(gain / 4)]
    np.testing.assert_array_equal(
        [result.organic_gas[1], *result.bin_organic[1]], expected
    )


def test_forcing_uses_midpoint_state_and_full_history_ramp():
    """Interpolate extensive vapor and volume before taking their ratio.

    Particula developers (2026), Replaying prescribed water vapor and
    Sensitivities at a fixed time
    https://particula.science/theory/thermodynamics/parcel-dynamics/
    Synthetic second interval only. At 5.5 s, 2 kg dry air carries
    0.014 kg vapor in 2.5 m³. The full 4–6 s ramp is already 75% complete.
    """
    trace = replace(
        _trace(),
        volume=np.array([2, 2, 3]),
        vapor=np.array([0.008, 0.01, 0.004]),
    )
    _, vapor, mid = experiment._forcing(trace, np.array([5.0, 6.0]), 0.2)
    np.testing.assert_allclose(vapor, [0.022, 0.0096], rtol=RTOL, atol=0)
    np.testing.assert_allclose(mid[0, 2:4], [0.0056, 0.75], rtol=RTOL, atol=0)


def test_initial_counts_liquid_shells_including_empty_padding():
    """Count only the spherical water shell in each synthetic bin.

    Particula developers (2026), liquid mass in the droplet growth law
    https://particula.science/theory/thermodynamics/parcel-dynamics/
    In units of a 50 nm sphere the two shells occupy 8-1 and 27-8
    volumes. Multiply by 1000 kg/m³ and by represented count, independent
    of the dry density and air volume. A third padding bin carries nothing.
    """
    state, _ = experiment._initial([_trace()], 3)
    unit = 4 * pi / 3 * (50e-9) ** 3 * 1000
    np.testing.assert_allclose(
        state[0, 5::3], unit * np.array([21e6, 19e6, 0]), rtol=RTOL, atol=0
    )


@pytest.mark.parametrize("carrier", ["gas", "particles", "water"])
def test_exchange_schedule_limits_concurrent_withdrawals_per_carrier(carrier):
    """Budget the outgoing volume separately for each transported quantity.

    Particula developers (2026), Exchange between parcels
    https://particula.science/theory/thermodynamics/parcel-dynamics/
    Synthetic 0.5 s steps. Each selective 3 m³/s exit needs 1.5 m³.
    Two such exits fit a 3 m³ donor exactly but overdraw a 2 m³ donor
    only when both withdraw the same carrier during the second step.
    """
    ids = ["A", "B", "C", "D", "E"]
    steps = np.array([4, 4.5, 5])
    volumes = np.ones((3, 5))
    volumes[:, 0] = [3, 2, 4]
    exits = [
        Connection("A", "B", 3),
        Connection("A", "C", 3, gas=False, particles=True),
        Connection("A", "D", 3, gas=False, water=True),
    ]
    extra = replace(
        exits[["gas", "particles", "water"].index(carrier)],
        receiver="E",
        active_intervals=((4, 4.5),),
    )
    *_, enabled = experiment._exchange_schedule(
        ids, [*exits, extra], steps, volumes
    )
    np.testing.assert_array_equal(enabled[:, -1], [1, 0])
    with pytest.raises(ValueError, match="aggregate"):
        experiment._exchange_schedule(
            ids, [*exits, replace(extra, active_intervals=())], steps, volumes
        )


def test_face_ledgers_integrate_each_transferred_material():
    """Recover cumulative class inventories at sparse observation times.

    Particula developers (2026), Exchange between parcels
    https://particula.science/theory/thermodynamics/parcel-dynamics/
    Synthetic transfers are amounts per step. A 100 nm core has eight
    times the volume of a 50 nm core. Density converts dry m³ to kg,
    separately from the co-transported water and organic coatings.
    """
    trace = _trace()
    flux = np.zeros((3, 1, 10))
    flux[:, 0, 4::3] = [[2, 1], [1, 3], [4, 2]]
    flux[:, 0, 5::3] = np.array([[2, 4], [4, 5], [3, 7]]) * 1e-18
    flux[:, 0, 6::3] = np.array([[1, 3], [2, 8], [2, 1]]) * 1e-19
    _, detailed = experiment._face_ledgers(
        flux,
        [0, 2, 3],
        [("A", "B")],
        [[0, 1, 0, 1, 0]],
        trace.initial.dry_radius[None, :],
        [trace, _trace("B")],
    )
    face = detailed["A", "B"]
    volume = 4 * pi / 3 * (50e-9) ** 3 * np.array([[0, 0], [3, 32], [7, 48]])
    for field, expected in (
        ("dry_volume", volume),
        ("dry_mass", 1500 * volume),
        ("bin_water", 1e-18 * np.array([[0, 0], [6, 9], [9, 16]])),
        ("bin_organic", 1e-19 * np.array([[0, 0], [3, 11], [5, 12]])),
    ):
        np.testing.assert_allclose(face[field], expected, rtol=RTOL, atol=0)


def test_parcel_result_accounts_for_net_vapor_import(device):
    """Separate imported vapor from local phase change and restoration.

    Particula developers (2026), Replaying prescribed water vapor
    https://particula.science/theory/thermodynamics/parcel-dynamics/
    Send 1/8 of a synthetic 16 g vapor inventory each second. Since both
    vapor histories are fixed, the reservoir must replace each exported
    2 g and remove each import, plus supply the local liquid increase.
    No liquid crosses this face, so its change is independently observable.
    """
    cluster = ParcelCluster.regular(
        {key: _trace(key) for key in "AB"},
        shape=(2, 1, 1),
        widths=(1, 1, 1),
        connections=[Connection("A", "B", 0.25, gas=False, water=True)],
    )
    result = run_cluster(cluster, max_step=1, device=device)
    for key, sign in (("A", 1), ("B", -1)):
        parcel = result.parcels[key]
        change = parcel.liquid - parcel.liquid[0]
        assert change[-1] < 0  # subsaturated evaporation
        np.testing.assert_allclose(
            parcel.water_restored,
            sign * np.array([0, 0.002, 0.004]) + change,
            rtol=RTOL,
            atol=0,
        )


def _array(values, device, dtype=wp.float64):
    return wp.array(np.asarray(values), dtype=dtype, device=device)


def test_exchange_separates_vapor_particles_and_local_ledgers(device):
    """Move selective fractions of the pre-exchange donor inventories.

    Particula developers (2026), Exchange between parcels
    https://particula.science/theory/thermodynamics/parcel-dynamics/
    In 0.5 s, 1 and 2 m³/s sample 1/8 and 1/4 of a synthetic 4 m³
    donor. Transfer vapor from its prescribed mass, never the cumulative
    net vapor import. Local source and phase-change records stay put.
    """
    previous = [
        [8e-9, 3e-9, -2e-8, 4e-5, 8e6, 4e-10, 8e-10],
        [1e-9, 0, 0, 0, 1e6, 1e-10, 1e-11],
        [0] * 7,
    ]
    edges = [[0, 1, 1, 0, 1], [0, 2, 0, 1, 0], [1, 2, 1, 1, 1]]
    flux = wp.empty((3, 7), dtype=wp.float64, device=device)
    wp.launch(
        kernels.exchange,
        flux.shape,
        inputs=[
            _array(previous, device),
            _array([4, 1, 2], device),
            _array(edges, device, wp.int32),
            _array([1, 2, 1], device),
            _array([1, 1, 0], device),
            _array([0.032, 0.008, 0.016], device),
            0.5,
        ],
        outputs=[flux],
        device=device,
    )
    np.testing.assert_allclose(
        flux.numpy(),
        [
            [1e-9, 0, 0, 0.004, 0, 0, 0],
            [0, 0, 0, 0, 2e6, 1e-10, 2e-10],
            [0] * 7,
        ],
        rtol=RTOL,
        atol=0,
    )


def test_gather_closes_a_directed_cycle_with_unequal_fluxes(device):
    """Check both signs of simultaneous internal transfers in each cell.

    Ketcheson, LeVeque and del Razo (2020), Part II, finite volume update
    https://doi.org/10.1137/1.9781611976212
    Integrating the flux difference over each cell leaves inflow minus
    outflow. Synthetic A→B→C→A transfers of 3, 5, 1 µg change gas by
    -2, -2, +4 µg. Vapor transfers of 4, 2, 3 mg give -1, +2, -1 mg.
    """
    previous = np.zeros((3, 4))
    previous[:, 0] = [5e-9, 7e-9, 2e-9]
    flux = np.zeros_like(previous)
    flux[:, 0] = [3e-9, 5e-9, 1e-9]
    flux[:, 3] = [4e-6, 2e-6, 3e-6]
    edges = [[0, 1, 1, 0, 1], [1, 2, 1, 0, 1], [2, 0, 1, 0, 1]]
    result = wp.empty(previous.shape, dtype=wp.float64, device=device)
    wp.launch(
        kernels.gather,
        previous.shape,
        inputs=[
            _array(previous, device),
            _array(edges, device, wp.int32),
            _array(flux, device),
        ],
        outputs=[result],
        device=device,
    )
    np.testing.assert_allclose(
        result.numpy()[:, [0, 3]],
        [[3e-9, -1e-6], [5e-9, 2e-6], [6e-9, -1e-6]],
        rtol=RTOL,
        atol=0,
    )


def test_population_count_keeps_fractional_represented_particles(device):
    """Sum represented counts, including fractional transfer into a class.

    Particula developers (2026), Exchange between parcels
    https://particula.science/theory/thermodynamics/parcel-dynamics/
    A synthetic 1/8 share of three particles adds 0.375 to 2²⁴.
    This increment survives in double precision. Empty bins and a
    gas-only parcel add no particles, regardless of their gas mass.
    """
    state = np.zeros((2, 13))
    state[:, 0] = 1e-8
    state[0, 4::3] = [2**24, 0, 0.375]
    count = wp.empty(2, dtype=wp.float64, device=device)
    wp.launch(
        kernels.population_count,
        2,
        inputs=[_array(state, device)],
        outputs=[count],
        device=device,
    )
    np.testing.assert_array_equal(count.numpy(), [16777216.375, 0])


def test_observe_terminal_inventory_and_its_derivative(device):
    """A kg in any selected bin contributes one kg to the observed total.

    Particula developers (2026), Sensitivities at a fixed time
    https://particula.science/theory/thermodynamics/parcel-dynamics/
    For a synthetic sum of extensive bin masses, the derivative is one
    for every selected mass and zero for all other cells and components.
    Gas has only one contribution, independent of the number of bins.
    """
    state = np.zeros((2, 10))
    state[1] = [7e-9, 0, 0, 0, 5e6, 2e-10, 4e-9, 3e6, 9e-10, 1e-9]
    for lane, indices, total in (
        (0, [0], 7e-9),
        (1, [5, 8], 1.1e-9),
        (2, [6, 9], 5e-9),
    ):
        values = _array(state, device)
        values.requires_grad = True
        loss = wp.empty(1, dtype=wp.float64, device=device, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(
                kernels.observe,
                1,
                inputs=[values, 1, lane],
                outputs=[loss],
                device=device,
            )
        tape.backward(loss)
        expected = np.zeros_like(state)
        expected[1, indices] = 1
        np.testing.assert_array_equal(values.grad.numpy(), expected)
        np.testing.assert_allclose(loss.numpy(), [total], rtol=RTOL, atol=0)


@pytest.mark.parametrize(
    "depth,phase", [(np.log(2), "particle"), (1e-17, "particle"), (40.0, "gas")]
)
def test_run_cluster_delays_second_hop_and_differentiates_uptake(
    device, depth, phase
):
    """A pulse needs two steps to reach a sink two connections away.

    Particula developers (2026), Exchange between parcels and Sensitivities
    at a fixed time
    https://particula.science/theory/thermodynamics/parcel-dynamics/
    Synthetic 1 s steps move 1/4 of A and 1/2 of B, using their old
    inventories. C gets 1 of 8 µg at step two. Both terminal phases
    scale linearly with the first flow Q. Their slopes equal their
    masses divided by 0.5 m³/s, even for tiny uptake or gas survival.
    """
    traces = {key: _trace(key) for key in "ABC"}
    traces["A"] = replace(traces["A"], organic=OrganicForcing(initial_gas=8e-9))
    traces["C"] = replace(
        traces["C"], organic=OrganicForcing(uptake_rate=depth)
    )
    cluster = ParcelCluster.regular(
        traces,
        shape=(3, 1, 1),
        widths=(1, 1, 1),
        connections=[Connection("A", "B", 0.5), Connection("B", "C", 1.0)],
    )
    result = run_cluster(
        cluster, max_step=1, device=device, gradient=("A", "B", "C", phase)
    )
    for key, gas in {
        "A": [8, 6, 4.5],
        "B": [0, 2, 2.5],
        "C": [0, 0, exp(-depth)],
    }.items():
        np.testing.assert_allclose(
            result.parcels[key].organic_gas,
            np.array(gas) * 1e-9,
            rtol=RTOL,
            atol=0,
        )
    np.testing.assert_allclose(
        result.parcels["C"].organic_particle,
        [0, 0, -1e-9 * expm1(-depth)],
        rtol=RTOL,
        atol=0,
    )
    fraction = exp(-depth) if phase == "gas" else -expm1(-depth)
    assert result.flow_gradient == pytest.approx(
        2e-9 * fraction, rel=RTOL, abs=0
    )
