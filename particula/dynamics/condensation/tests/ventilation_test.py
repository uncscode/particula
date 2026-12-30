"""Airflow corrections for two drops sharing one water reservoir."""

import numpy as np
import particula as par
import pytest
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.prepared_condensation import plan_condensation
from particula.util.constants import GAS_CONSTANT as R

T, P = 283.15, 90000.0
M, D, L = 0.01801528, 2.55e-5, 2.477e6
RADII = np.array([1e-4, 2.5e-4])
VAPOR = np.array([1.4, 2.92])
HEAT = np.array([1.2, 3.1])
SAT = 1227.8601695778723  # Buck saturation at 10 °C [Pa]


def _case(rh=0.7, *, latent=L, **options):
    """Represent unequal drop counts in a sub-unit volume."""
    particles = par.particles.ParticleData(
        masses=(4 * np.pi / 3 * 1000 * RADII**3)[None, :, None],
        density=np.array([1000.0]),
        population=np.array([[3.0, 2.0]]),
        charge=np.zeros((1, 2)),
        volume=np.array([1e-5]),
        distribution_type="particle_resolved",
    )
    gas = par.gas.GasData(
        name=["water"],
        molar_mass=np.array([M]),
        concentration=np.array([[rh * SAT * M / (R * T)]]),
        partitioning=np.array([True]),
    )
    state = par.Aerosol(
        particles=particles,
        gas=gas,
        environment=par.gas.EnvironmentData(
            temperature=np.array([T]),
            pressure=np.array([P]),
            saturation_ratio=np.array([[rh]]),
        ),
    )
    strategy = par.dynamics.CondensationLatentHeat(
        molar_mass=M,
        diffusion_coefficient=D,
        latent_heat=latent,
        activity_strategy=par.particles.ActivityIdealMass(),
        surface_strategy=par.particles.SurfaceStrategyVolume(
            density=1000.0, surface_tension=0.0728
        ),
        vapor_pressure_strategy=par.gas.WaterBuckStrategy(),
        species_map=CondensationSpeciesMap(("water",), ((0, 0),)),
        **options,
    )
    return state, strategy


def _expected(rh, vapor, heat, transition=None, alpha=1.0):
    """Eliminate surface warming between the vapor and heat balances."""
    kn = 3 * D / np.sqrt(8 * R * T / (np.pi * M)) / RADII
    beta = (1 + kn) / (1 + 0.283 * kn / 0.75 + kn * (1 + kn) / (0.75 * alpha))
    surface = SAT * np.exp(2 * 0.0728 * M / (1000 * R * T * RADII))
    mass = 4 * np.pi * RADII * D * beta * vapor
    conductivity = (4.39 + 0.071 * T) * 1e-3
    thermal = 4 * np.pi * RADII * conductivity * heat
    thermal *= beta if transition is None else transition
    slope = surface * M / (R * T**2) * (L * M / (R * T) - 1)
    return (rh * SAT - surface) * M / (R * T) / (1 / mass + slope * L / thermal)


@pytest.mark.parametrize("transition", [None, 0.65])
@pytest.mark.parametrize(
    "vapor,heat", [(VAPOR, None), (None, HEAT), (VAPOR, HEAT)]
)
def test_independent_conductances(vapor, heat, transition):
    """Velocity must not change the molecular diffusion path or accommodation."""
    state, strategy = _case(
        vapor_ventilation_factor=vapor,
        heat_ventilation_factor=heat,
        heat_transition_factor=transition,
        accommodation_coefficient=0.002,
    )
    actual = strategy.mass_transfer_rate(state.particles, state.gas, T, P)
    expected = _expected(
        0.7,
        1 if vapor is None else vapor,
        1 if heat is None else heat,
        transition,
        0.002,
    )
    np.testing.assert_allclose(actual[:, 0], expected, rtol=2e-14, atol=0)


@pytest.mark.parametrize("transition", [None, 0.01, 1.0])
def test_still_air_and_equal_enhancements(transition):
    """Match the 0.50 mm fixed-gas control and scale both conductances."""
    state, still = _case(update_gases=False, heat_transition_factor=transition)
    args = state.particles, state.gas, T, P
    base = still.mass_transfer_rate(*args)
    if transition is None:
        assert base[1, 0] == pytest.approx(
            -8.899572146554093e-11, rel=1e-12, abs=0
        )
    for factor in (1.0, np.ones(2), VAPOR):
        _, strategy = _case(
            vapor_ventilation_factor=factor,
            heat_ventilation_factor=factor,
            heat_transition_factor=transition,
            update_gases=False,
        )
        actual = strategy.mass_transfer_rate(*args)
        if np.all(factor == 1):
            np.testing.assert_array_equal(actual, base)
        np.testing.assert_allclose(
            actual[:, 0], base[:, 0] * factor, rtol=1e-14, atol=0
        )
    gas = state.gas.concentration.copy()
    strategy.step(*args, time_step=0.25)
    np.testing.assert_array_equal(state.gas.concentration, gas)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "rh,dt", [(0.7, 1.0), (1.3, 1.0), (0.7, 150.0), (1.3, 500.0)]
)
def test_one_physical_step(mode, rh, dt):
    """Bound each release and share limited vapor in proportion to demand."""
    state, strategy = _case(
        rh, vapor_ventilation_factor=VAPOR, heat_ventilation_factor=HEAT
    )
    process = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
    particles = state.particles
    before = particles.masses[0, :, 0].copy()
    count = particles.population[0].copy()
    volume = particles.volume.item()
    available = state.gas.concentration.item() * volume
    rates = _expected(rh, VAPOR, HEAT)
    np.testing.assert_allclose(
        process.rate(state).reshape(-1),
        rates * count / volume,
        rtol=2e-14,
        atol=0,
    )
    expected = np.maximum(rates * dt, -before)
    if count @ expected > available:
        expected *= available / (count @ expected)
    process.execute(state, time_step=dt)
    change = particles.masses[0, :, 0] - before
    remaining = state.gas.concentration.item() * volume
    assert remaining >= 0 and np.all(particles.masses >= 0)
    np.testing.assert_allclose(change, expected, rtol=2e-12, atol=0)
    assert available - remaining == pytest.approx(
        count @ change, rel=2e-12, abs=0
    )
    assert strategy.last_latent_heat_energy == pytest.approx(
        L * (count @ change), rel=2e-12, abs=0
    )
    if dt == 150 and rh < 1:
        assert particles.population[0, 0] == 0 < particles.population[0, 1]
    if dt == 500 and rh > 1:
        assert remaining <= 1e-14 * available


@pytest.mark.parametrize(
    "name", ["heat_ventilation_factor", "vapor_ventilation_factor"]
)
@pytest.mark.parametrize(
    "bad", [0.9, -1, np.inf, np.nan, True, "2", [], [[1]], [1, np.nan], 1j]
)
def test_invalid_enhancement(name, bad):
    """Reject reductions, non-numeric inputs and ambiguous shapes."""
    with pytest.raises(ValueError, match=name):
        _case(**{name: bad})


@pytest.mark.parametrize(
    "bad", [np.array([2.0]), np.array([1.0, 2.0, 3.0]), np.array([2.0, np.nan])]
)
def test_revalidate_before_step(bad):
    """Even a length-one vector cannot silently broadcast over the drops."""
    state, strategy = _case(heat_ventilation_factor=HEAT)
    initial = state.particles.masses.copy()
    vapor = state.gas.concentration.copy()
    strategy.vapor_ventilation_factor = bad
    with pytest.raises(ValueError, match="vapor_ventilation_factor"):
        strategy.step(state.particles, state.gas, T, P, time_step=0.0)
    np.testing.assert_array_equal(state.particles.masses, initial)
    np.testing.assert_array_equal(state.gas.concentration, vapor)


def test_no_heat_balance():
    """Vapor still acts on isothermal flux, but heat needs a heat balance."""
    state, strategy = _case(latent=0.0)
    args = state.particles, state.gas, T, P
    base = strategy.mass_transfer_rate(*args)
    strategy.vapor_ventilation_factor = VAPOR
    np.testing.assert_allclose(
        strategy.mass_transfer_rate(*args)[:, 0],
        base[:, 0] * VAPOR,
        rtol=1e-14,
        atol=0,
    )
    strategy.heat_ventilation_factor = HEAT
    with pytest.raises(ValueError, match="requires latent heat"):
        strategy.mass_transfer_rate(*args)


def test_unsupported_modes():
    """Reject before upload or update instead of running still-air physics."""
    state, strategy = _case(vapor_ventilation_factor=VAPOR)
    process = par.dynamics.MassCondensation(
        strategy, algorithm_mode="mixed_precision"
    )
    with pytest.raises(ValueError, match="mixed_precision"):
        process.rate(state)
    with pytest.raises(ValueError, match="mixed_precision"):
        process.execute(state, time_step=1.0)
    with pytest.raises(ValueError, match="ventilation"):
        plan_condensation(par.dynamics.MassCondensation(strategy), state)


def test_checkpoint_configuration():
    """Preserve old default identity and bind both ventilation fields."""
    state, strategy = _case()
    process = par.dynamics.MassCondensation(strategy)
    still = CPUSimulation(state, process, time_step=1.0).checkpoint()
    fields = dict(still.processes[0][2])["condensation_strategy"][2]
    assert not any("ventilation" in key for key, _ in fields)
    strategy.vapor_ventilation_factor = VAPOR
    strategy.heat_ventilation_factor = HEAT
    owner = CPUSimulation(state, process, time_step=1.0)
    owner.step(1.0)
    saved = owner.checkpoint()
    CPUSimulation.resume(saved, process)
    for name in ("vapor_ventilation_factor", "heat_ventilation_factor"):
        previous = getattr(strategy, name)
        setattr(strategy, name, 1.2)
        with pytest.raises(ValueError, match="configuration"):
            CPUSimulation.resume(saved, process)
        setattr(strategy, name, previous)


def test_builder_and_factory():
    """Fresh parameter loads clear both optional factors."""
    required = dict(
        molar_mass=M,
        diffusion_coefficient=D,
        accommodation_coefficient=1.0,
        latent_heat=L,
    )
    options = dict(vapor_ventilation_factor=VAPOR, heat_ventilation_factor=2.0)
    builder = par.dynamics.CondensationLatentHeatBuilder().set_parameters(
        required
    )
    builder.set_heat_ventilation_factor(2.0).set_vapor_ventilation_factor(VAPOR)
    factory = par.dynamics.CondensationFactory()
    for strategy in (
        builder.build(),
        factory.get_strategy("latent_heat", {**required, **options}),
    ):
        np.testing.assert_array_equal(strategy.vapor_ventilation_factor, VAPOR)
        assert strategy.heat_ventilation_factor == 2.0
    assert not builder.set_parameters(required).build()._has_ventilation


def test_continuum_scaling_and_shape():
    """Equal airflow factors cancel in resistance, even at large values."""
    rate = par.dynamics.get_mass_transfer_rate_latent_heat
    args = (10.0, 4 * np.pi * 1.0e-4 * D, T, M, L, 0.0245, SAT, D)
    factors = np.array([1.0, 2.92, np.finfo(float).max])
    expected = rate(*args) * factors
    actual = rate(
        *args, vapor_ventilation_factor=factors, heat_ventilation_factor=factors
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)


def test_extreme_airflow_preserves_finite_heat_limited_rates():
    """Avoid overflowing the vapor flux or underflowing the heat fraction."""
    transport = np.array([1e-6, 1e6, 1e-6])
    thermal = np.array([1e-200, 1.0, 1e-200])
    vapor = np.array([1e200, 1e308, np.finfo(float).max])
    latent = np.array([L, L, 0.0])
    pressure = np.array([[-1.0], [0.0], [1.0]])
    actual = par.dynamics.get_mass_transfer_rate_latent_heat(
        pressure,
        transport,
        T,
        M,
        latent,
        0.0245,
        SAT,
        D,
        vapor_transition_factor=1.0,
        heat_transition_factor=thermal,
        vapor_ventilation_factor=vapor,
    )
    slope = SAT * M / (R * T**2) * (L * M / (R * T) - 1)
    # Add resistances per unit unventilated vapor conductance.
    resistance = 1 / vapor + D * slope * latent / (0.0245 * thermal)
    expected = pressure * transport * M / (R * T) / resistance
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)


def test_airflow_adds_no_gas_laws():
    """Only the two prescribed enhancements distinguish the observations."""
    from particula import citations

    def observed(**factors):
        state, strategy = _case(**factors)
        with citations.collect() as run:
            strategy.step(state.particles, state.gas, T, P, time_step=1.0)
        (snapshot,) = run.cite().snapshots()
        return set(snapshot.data()["observed"])

    still = observed()
    ventilated = observed(
        vapor_ventilation_factor=VAPOR, heat_ventilation_factor=HEAT
    )
    assert {key for key in still if key.startswith("gas.")} == {
        "gas.vapor_pressure.buck.liquid",
        "gas.latent_heat.constant",
        "gas.thermal_conductivity",
    }
    airflow = {
        "condensation.ventilation.vapor",
        "condensation.ventilation.heat",
    }
    assert still.isdisjoint(airflow)
    assert ventilated == still | airflow


def test_nonpositive_ventilated_resistance_is_atomic():
    """An unphysical heat balance cannot publish either inventory."""
    state, strategy = _case(latent=1e5, vapor_ventilation_factor=1e5)
    before = state.particles.masses.copy()
    vapor = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="Thermal resistance"):
        strategy.step(state.particles, state.gas, T, P, time_step=1.0)
    np.testing.assert_array_equal(state.particles.masses, before)
    np.testing.assert_array_equal(state.gas.concentration, vapor)


@pytest.mark.parametrize("sign", [-1, 1])
def test_common_enhancement_preserves_tiny_heat_limited_flux(sign):
    """A large common enhancement can rescue a tiny heat-limited rate."""
    rate = par.dynamics.get_mass_transfer_rate_latent_heat
    transport = np.array([1e-20, 1e-290])
    heat = np.array([1e-308, 1e-30])
    actual = rate(
        sign,
        transport,
        T,
        M,
        L,
        0.0245,
        SAT,
        D,
        vapor_transition_factor=1.0,
        heat_transition_factor=heat,
        vapor_ventilation_factor=np.array([1e200, 1e300]),
        heat_ventilation_factor=1e200,
    )
    slope = SAT * M / (R * T**2) * (L * M / (R * T) - 1)
    # Vapor resistance is negligible in these heat-limited cases.
    limit = (
        (sign * transport * 1e200 * M / (R * T))
        * heat
        * 0.0245
        / (D * slope * L)
    )
    np.testing.assert_allclose(actual, limit, rtol=1e-14, atol=0)


@pytest.mark.parametrize("heat_flow", [1e100, 2e100])
def test_ventilation_before_rounding_the_unventilated_flux(heat_flow):
    """Both the isothermal and the heat-limited flux can underflow early."""
    transport = np.array([1e-290, 1e-290])
    pressure = np.array([1.0, -1e-50])
    conductivity = np.array([1e-80, 0.0245])
    actual = par.dynamics.get_mass_transfer_rate_latent_heat(
        pressure,
        transport,
        T,
        M,
        L,
        conductivity,
        SAT,
        D,
        vapor_ventilation_factor=1e100,
        heat_ventilation_factor=heat_flow,
    )
    slope = SAT * M / (R * T**2) * (L * M / (R * T) - 1)
    resistance = 1e-100 + D * slope * L / (conductivity * heat_flow)
    expected = (transport / resistance) * pressure * M / (R * T)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)


def test_particle_axis_in_broadcast_rate_helper():
    """A column varies by particle even when species and slot counts match."""
    rate = par.dynamics.get_mass_transfer_rate_latent_heat
    args = (
        np.array([[-2.0, 3.0], [4.0, -5.0]]),
        1.0e-7,
        T,
        M,
        L,
        0.0245,
        SAT,
        D,
    )
    factors = VAPOR[:, None]
    actual = rate(
        *args, vapor_ventilation_factor=factors, heat_ventilation_factor=factors
    )
    np.testing.assert_allclose(
        actual, rate(*args) * factors, rtol=1e-14, atol=0
    )


@pytest.mark.parametrize(
    "law", [None, par.gas.PowerLawLatentHeat(1e6, 270.0, 0.5)]
)
def test_no_heat_balance_with_skipped_species(law):
    """Skipping all species still validates the prescribed heat enhancement."""
    state, strategy = _case(
        latent=0.0,
        latent_heat_strategy=law,
        heat_ventilation_factor=2.0,
        skip_partitioning_indices=[0],
    )
    with pytest.raises(ValueError, match="requires latent heat"):
        strategy.mass_transfer_rate(state.particles, state.gas, T, P)


def test_public_preparation_rejects_ventilation():
    """Reject at the public preparation boundary even on Warp CPU."""
    pytest.importorskip("warp")
    state, strategy = _case(heat_ventilation_factor=HEAT)
    with pytest.raises(ValueError, match="ventilation"):
        par.dynamics.MassCondensation(strategy).prepare(
            state, device="cpu", time_step=1.0
        )
