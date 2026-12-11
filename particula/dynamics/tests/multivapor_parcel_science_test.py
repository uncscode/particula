"""Continuum multivapor parcel budgets and resident-kernel contracts."""

import numpy as np
import pytest
from particula.dynamics.multivapor_parcel import (
    MultiVaporParcelInitialState,
    ParcelTendencies,
    ParcelVapor,
    _uncertain_fluxes,
    multivapor_trajectory,
)
from particula.particles.activity_strategies import ActivityIdealMass
from particula.util.constants import (
    GAS_CONSTANT,
    MOLECULAR_WEIGHT_AIR,
    STANDARD_GRAVITY,
)

# These are small Float64 identities and well-conditioned linear systems.
ROUND_OFF = 5e-13


@pytest.fixture
def initial():
    """Build two micron-scale classes with exchanged lanes in gas order."""
    return MultiVaporParcelInitialState(
        masses=np.array([[5.0, 7.0, 12.0], [8.0, 11.0, 35.0]]) * 1e-15,
        number=np.array([3e8, 7e8]),
        vapor=np.array([6e-6, 0.022]),
        material_names=("organic", "inert", "water"),
        density=np.array([1350.0, 1600.0, 1000.0]),
        vapors=(
            ParcelVapor("organic", 0, 0.09, 1.7, 303.15, 8.7e5, 7e-6),
            ParcelVapor("water", 2, 0.01801528, 2809.0, 296.15, 2.5e6, 2.11e-5),
        ),
        activity_strategy=ActivityIdealMass(),
        pressure=95000.0,
        temperature=298.15,
        dry_air_mass=2.5,
        height=15.0,
    )


def test_trajectory_extensive_volume_and_water_partial_pressure(initial):
    """Apply the ideal gas law to total moles and Dalton's law to water."""
    time = np.array([0.0, 3.0])
    p = np.array([95000.0, 92000.0])
    t = np.array([initial.temperature, initial.vapors[1].reference_temperature])
    q = np.array([[6e-6, 0.022], [4e-6, 0.017]])
    masses = np.stack((initial.masses, 1.3 * initial.masses))
    history = multivapor_trajectory(initial, time, p, t, q, masses, 2.0)

    organic, water = initial.vapors
    dry_moles = initial.dry_air_mass / MOLECULAR_WEIGHT_AIR
    water_moles = q[:, 1] * initial.dry_air_mass / water.molar_mass
    organic_moles = q[:, 0] * initial.dry_air_mass / organic.molar_mass
    total_moles = dry_moles + water_moles + organic_moles
    np.testing.assert_allclose(
        history.volume, total_moles * GAS_CONSTANT * t / p, rtol=ROUND_OFF
    )
    np.testing.assert_allclose(
        history.supersaturation[1],
        p[1] * (water_moles[1] / total_moles[1]) / water.reference_pressure - 1,
        rtol=ROUND_OFF,
    )


def _surface_oracle(initial):
    """Solve two diffusion laws with one shared steady conductive heat sink."""
    masses = initial.masses
    properties = np.array(
        [
            (
                GAS_CONSTANT / v.molar_mass,
                v.latent_heat,
                v.reference_pressure,
                v.reference_temperature,
                v.diffusivity,
            )
            for v in initial.vapors
        ]
    )
    gas_r, latent, psat_ref, tref, diffusivity = properties.T
    t = initial.temperature
    p = initial.pressure
    radius = np.cbrt(np.sum(masses / initial.density, axis=1) / (4 * np.pi / 3))
    activity = masses / masses.sum(axis=1, keepdims=True)
    specific_volume = (
        (GAS_CONSTANT / MOLECULAR_WEIGHT_AIR + initial.vapor @ gas_r) * t / p
    )
    ambient_density = initial.vapor / specific_volume

    curvature_energy = (
        2
        * initial.surface_tension
        / (initial.density[[0, 2]] * radius[:, None])
    )
    # Equilibrium vapor density is activity * vapor pressure / (R_i T).
    exponent = (latent / tref + (curvature_energy - latent) / t) / gas_r
    surface_density = (
        activity[:, [0, 2]] * psat_ref * np.exp(exponent) / (gas_r * t)
    )
    density_slope = surface_density * (
        (latent - curvature_energy) / (gas_r * t**2) - 1 / t
    )
    diffusion_conductance = (
        4
        * np.pi
        * radius[:, None]
        * diffusivity
        * (t / 273.15) ** 1.94
        * (101325.0 / p)
    )
    # Air conductivity correlation at the fixture's 298.15 K, W/(m K).
    conductive_sink = 4 * np.pi * radius * 0.02555865
    free = diffusion_conductance * (ambient_density - surface_density)
    slope = diffusion_conductance * density_slope
    flux = np.array(
        [
            np.linalg.solve(np.eye(2) + np.outer(b, latent) / sink, source)
            for b, sink, source in zip(
                slope, conductive_sink, free, strict=True
            )
        ]
    )
    return properties, specific_volume, activity, free, slope, flux


def test_tendencies_close_simultaneous_species_and_enthalpy_budgets(initial):
    """Water grows while organic evaporates, with shared heat and finite gas."""
    _, specific_volume, _, _, _, expected_flux = _surface_oracle(initial)
    updraft = 1.4
    dp, dt, dq, flux = ParcelTendencies(initial, updraft).rates(
        initial.pressure, initial.temperature, initial.vapor, initial.masses
    )

    assert np.all(expected_flux[:, 0] < 0) and np.all(expected_flux[:, 1] > 0)
    np.testing.assert_allclose(flux, expected_flux, rtol=ROUND_OFF, atol=0)
    expected_dq = -(initial.number @ expected_flux) / initial.dry_air_mass
    np.testing.assert_allclose(dq, expected_dq, rtol=ROUND_OFF, atol=0)
    np.testing.assert_allclose(
        1005.0 * dt,
        specific_volume * dp - expected_dq @ [8.7e5, 2.5e6],
        rtol=ROUND_OFF,
    )


@pytest.fixture
def heat_balance():
    """Manufacture a water sign reversal driven by organic activity error."""
    latent = np.array([2.5e6, 1.0e6])
    free = np.array([0.435, 3.0]) * 1e-12
    slope = np.array([0.2, 0.3]) * 1e-12
    equilibrium = np.array([2.0, 4.0]) * 1e-12
    conduction = 1e-6
    gas_order_errors = np.array([[0.0, np.log(4 / 3)], [0.0, 1e-4], [0.0, 0.0]])

    def solve(source, derivative):
        return np.linalg.solve(
            np.eye(2) + np.outer(derivative, latent) / conduction, source
        )

    nominal = solve(free, slope)
    # A permitted 4/3 organic activity raises its surface density and slope.
    endpoint = solve(free - equilibrium * [0, 1 / 3], slope * [1, 4 / 3])
    assert nominal[0] < 0 < endpoint[0] and min(nominal[1], endpoint[1]) > 0
    return (
        latent,
        free,
        slope,
        equilibrium,
        conduction,
        gas_order_errors,
        nominal,
    )


def test_uncertain_fluxes_includes_cross_vapor_heat_error(heat_balance):
    """An error in one vapor can change another vapor's flux direction."""
    latent, free, slope, equilibrium, conduction, errors, nominal = heat_balance
    sink = conduction + slope @ latent
    offset = (free @ latent) / sink
    result = _uncertain_fluxes(
        np.tile(nominal, (3, 1)),
        np.tile(equilibrium, (3, 1)),
        np.tile(slope, (3, 1)),
        np.full(3, sink),
        np.full(3, offset),
        errors,
        latent,
        np.array([True, True]),
    )
    np.testing.assert_array_equal(result, [True, False, False])


@pytest.fixture(params=["cpu", "cuda"])
def backend(request):
    """Use identical oracles on Warp CPU and native CUDA when available."""
    wp = pytest.importorskip("warp")
    from particula.execution import _multivapor_parcel_kernels as kernels

    wp.init()
    if request.param == "cuda" and not wp.is_cuda_available():
        pytest.skip("native CUDA is unavailable")

    def upload(values, *, integer=False):
        return wp.array(
            np.asarray(values, dtype=np.int32 if integer else np.float64),
            dtype=wp.int32 if integer else wp.float64,
            device=request.param,
        )

    def launch(kernel, *inputs, dim=1):
        wp.launch(kernel, dim=dim, inputs=list(inputs), device=request.param)

    return kernels, upload, launch


def test_unpack_preserves_per_vapor_inventory_with_reordered_lanes(backend):
    """Recover gas from condensed kg/particle and the two class counts."""
    k, put, launch = backend
    m0 = np.array([[3, 17, 8], [5, 29, 16]]) * 1e-15
    masses = np.array([[2, 17, 10], [3, 29, 18]]) * 1e-15
    q0 = np.array([2e-3, 3e-6])
    counts = np.array([2e8, 7e8])
    scale = np.array([[2, 3], [4, 5]]) * 1e-15
    y = np.r_[0.8, 1.2, (masses[:, [2, 0]] / scale).ravel()]
    p, t, q, output = put([0]), put([0]), put([0, 0]), put(np.zeros((1, 2, 3)))
    invalid, detail = put([0], integer=True), put([0] * 5, integer=True)

    launch(
        k.unpack,
        put(y),
        put(m0),
        put(q0),
        put(scale),
        put([2, 0], integer=True),
        put([counts]),
        1e5,
        250.0,
        2.5,
        p,
        t,
        q,
        output,
        invalid,
        detail,
        2,
    )
    np.testing.assert_array_equal(invalid.numpy(), [0])
    np.testing.assert_allclose(
        output.numpy()[0], masses, rtol=ROUND_OFF, atol=0
    )
    # Compare each gas change separately so the water reservoir cannot mask it.
    np.testing.assert_allclose(
        (q.numpy() - q0) * 2.5,
        counts @ (m0 - masses)[:, [2, 0]],
        rtol=ROUND_OFF,
        atol=0,
    )


def test_hydro_uses_all_gas_moles_and_loaded_air_weight(backend):
    """Check specific volume and the sign of descent pressure tendency."""
    k, put, launch = backend
    q = np.array([0.012, 0.031])
    molar_mass = np.array([0.090, 0.01801528])
    rd = GAS_CONSTANT / MOLECULAR_WEIGHT_AIR
    air_moles = 1 / MOLECULAR_WEIGHT_AIR + sum(q / molar_mass)
    expected_volume = air_moles * GAS_CONSTANT * 298.0 / 91000.0
    loading_gw = 1.05 * STANDARD_GRAVITY * (-0.7)
    volume, dp = put([0]), put([0])
    launch(
        k.hydro,
        put([91000]),
        put([298]),
        put(q),
        put((GAS_CONSTANT / molar_mass).reshape(2, 1)),
        rd,
        loading_gw,
        volume,
        dp,
    )
    np.testing.assert_allclose(
        volume.numpy(), [expected_volume], rtol=ROUND_OFF
    )
    np.testing.assert_allclose(
        dp.numpy(), [-loading_gw / expected_volume], rtol=ROUND_OFF
    )


def test_fluxes_recover_common_surface_temperature_solution(backend, initial):
    """Solve the signed two-vapor continuum flux system in Float64."""
    k, put, launch = backend
    props, volume, activity, free, slope, flux = _surface_oracle(initial)
    actual = [put(np.zeros((2, 2))) for _ in range(3)]
    launch(
        k.fluxes,
        put([initial.pressure]),
        put([initial.temperature]),
        put(initial.vapor),
        put([volume]),
        put(initial.masses[None]),
        put(initial.number[None]),
        put(initial.density),
        put([0, 2], integer=True),
        put(props),
        initial.surface_tension,
        put(activity[None]),
        *actual,
        dim=2,
    )
    for device_output, expected in zip(
        actual, (free, slope, flux), strict=True
    ):
        np.testing.assert_allclose(
            device_output.numpy(), expected, rtol=ROUND_OFF, atol=0
        )


def test_accumulate_combines_signed_latent_heat_and_expansion_work(backend):
    """Scale stage rates after summing the class-specific physical heat."""
    k, put, launch = backend
    flux = np.array([[-1.0, 2.0], [-3.0, 1.0]]) * 1e-12
    counts = np.array([2e8, 5e8])
    latent = np.array([8e5, 2.5e6])
    scale = np.array([[2, 4], [8, 16]]) * 1e-12
    result, counters, invalid = (
        put(np.zeros(6)),
        put([0] * 5, integer=True),
        put([0], integer=True),
    )
    launch(
        k.accumulate,
        put([0.8]),
        put([-12]),
        put(flux),
        put([counts]),
        put(np.column_stack((np.zeros(2), latent))),
        put(scale),
        2.5,
        90000.0,
        290.0,
        1005.0,
        result,
        counters,
        invalid,
    )
    raw = result.numpy()
    np.testing.assert_allclose(
        raw[2:].reshape(2, 2) * scale, flux, rtol=ROUND_OFF
    )
    expected_heat = sum(latent * (counts @ flux)) / 2.5
    np.testing.assert_allclose(
        raw[1] * 290 * 1005, -9.6 + expected_heat, rtol=ROUND_OFF
    )


def test_flux_guard_follows_vapor_lanes_and_shared_temperature(
    backend, heat_balance
):
    """Refine near a possible flux sign change, ignoring an inert error lane."""
    k, put, launch = backend
    latent, free, slope, equilibrium, conduction, errors, nominal = heat_balance
    t, p, volume = 298.15, 101325.0, 0.83
    # Manufacture the same conduction and ambient terms as the analytic solve.
    radius = conduction / (4 * np.pi * 0.02555865)
    mass = 1000 * (4 * np.pi / 3) * radius**3
    vapor = np.array([0.01, 0.015])
    gas_r = np.array([460.0, 95.0])
    diffusivity = (free + equilibrium) * volume / (4 * np.pi * radius * vapor)
    diffusivity *= (273.15 / t) ** 1.94
    props = np.column_stack((gas_r, latent, np.zeros((2, 2)), diffusivity))
    errors_by_material = np.column_stack(
        (errors[:, 1], [0.0, 0.0, 1.0], errors[:, 0])
    )
    uncertain = put(np.zeros((1, 3)), integer=True)

    launch(
        k.flux_guard,
        put([p]),
        put([t]),
        put(vapor),
        put([volume]),
        put(np.full((1, 3, 3), mass / 3)),
        put([1000] * 3),
        put([2, 0], integer=True),
        put(props),
        put(np.tile(free, (3, 1))),
        put(np.tile(slope, (3, 1))),
        put(np.tile(nominal, (3, 1))),
        put(errors_by_material[None]),
        uncertain,
        dim=3,
    )
    np.testing.assert_array_equal(uncertain.numpy(), [[1, 0, 0]])


def test_perturb_respects_vapor_depletion_on_the_liquid_boundary(backend):
    """A dry lane can borrow at most half the remaining vapor for a derivative."""
    k, put, launch = backend
    y = np.array([1, 1, 0.5, 0.5, 0.5, 0.0])
    scale = np.array([[2, 4], [8, 16]]) * 1e-15
    m0 = np.zeros((2, 3))
    m0[:, [2, 0]] = y[2:].reshape(2, 2) * scale
    vapor = 4e-17
    number = np.array([[3e7, 7e7]])
    ytrial, delta = put(np.zeros(6)), put([0])
    launch(
        k.perturb,
        put(y),
        ytrial,
        5,
        delta,
        put([0.002, vapor]),
        put(m0),
        put([2, 0], integer=True),
        put(scale),
        put(number),
        2.0,
        dim=6,
    )
    trial = ytrial.numpy()
    np.testing.assert_array_equal(trial[:5], y[:5])
    np.testing.assert_allclose(
        trial[5] * scale[1, 1] * number[0, 1], vapor, rtol=ROUND_OFF, atol=0
    )
    np.testing.assert_array_equal(delta.numpy(), [trial[5]])


def test_linearize_builds_shifted_conservative_exchange_jacobian(backend):
    """The Jacobian of a linear two-reservoir exchange is exact at finite step."""
    k, put, launch = backend
    jacobian = np.array([[-2.0, 3.0], [2.0, -3.0]])
    state = np.array([2.0, 0.5])
    h = 0.2
    delta = 0.125
    actual = put(np.zeros((2, 2)))
    for column, offset in enumerate(np.eye(2) * delta):
        launch(
            k.linearize,
            put(jacobian @ state),
            put(jacobian @ (state + offset)),
            put([delta]),
            put([0, 0, 0, h]),
            actual,
            column,
            dim=2,
        )
    # KPP ROS3 stage matrix, with gamma fixed by the published method.
    gamma = 0.435866521508459
    np.testing.assert_allclose(
        actual.numpy(),
        np.eye(2) / (h * gamma) - jacobian,
        rtol=ROUND_OFF,
        atol=0,
    )


def test_solve_carries_the_prior_ros3_mass_increment_with_its_sign(backend):
    """Solve the shifted exchange system with the second-stage signed source."""
    k, put, launch = backend
    matrix = np.array([[4.0, -2.0], [-1.0, 5.0]])
    packed_lu = [[4.0, -2.0], [-0.25, 4.5]]
    rhs = np.array([-2.0, 2.2])
    prior_increment = np.array([0.3, -0.3])
    h = 0.25
    out = put([0, 0])
    launch(
        k.solve,
        put(packed_lu),
        put([0, 1], integer=True),
        put([0, 0, 0, h]),
        put(rhs),
        put(prior_increment),
        put([0, 0]),
        2,
        out,
    )
    # KPP ROS3 C(2,1); the prior stage is an increment rather than a rate.
    forcing = rhs - 1.0156171083877702 * prior_increment / h
    np.testing.assert_allclose(
        matrix @ out.numpy(), forcing, rtol=ROUND_OFF, atol=0
    )
