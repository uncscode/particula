"""Native continuous condensation against independent growth and budgets."""

import numpy as np
import numpy.testing as npt
import pytest
from scipy.integrate import quad

from particula.aerosol import Aerosol
from particula.dynamics.condensation.condensation_strategies import (
    CondensationIsothermal,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.execution.condensation_ode import CondensationODE
from particula.execution.forcing import EnvironmentForcing
from particula.gas import EnvironmentData, GasData
from particula.gas.vapor_pressure_strategies import (
    AntoineVaporPressureStrategy,
    ArblasterLiquidVaporPressureStrategy,
    ClausiusClapeyronStrategy,
    ConstantVaporPressureStrategy,
    LiquidClausiusHybridStrategy,
    TableVaporPressureStrategy,
    WaterBuckStrategy,
)
from particula.particles import ParticleData
from particula.particles.activity_strategies import ActivityIdealMass
from particula.particles.surface_strategies import SurfaceStrategyVolume
from particula.util.constants import GAS_CONSTANT


def case(boxes=1):
    """Create two slots, non-unit volume and reversed full-gas map."""
    mass = 4 * np.pi * 1000 * 1e-18 / 3
    volume = np.linspace(0.3, 0.8, boxes)
    p = ParticleData(
        masses=np.tile(np.array([[[mass], [0.0]]]), (boxes, 1, 1)),
        population=np.column_stack([1e9 * volume, np.zeros(boxes)]),
        charge=np.zeros((boxes, 2)),
        density=np.array([1000.0]),
        volume=volume,
        distribution_type="particle_resolved",
    )
    g = GasData(
        name=["inert", "vapor"],
        molar_mass=np.array([0.028, 0.018]),
        concentration=np.tile([[0.1, 1e-5]], (boxes, 1)),
        partitioning=np.array([False, True]),
    )
    e = EnvironmentData(
        temperature=np.full(boxes, 298.15),
        pressure=np.full(boxes, 101325.0),
        saturation_ratio=np.zeros((boxes, 2)),
    )
    strategy = CondensationIsothermal(
        molar_mass=np.array([0.028, 0.018]),
        diffusion_coefficient=2e-5,
        activity_strategy=ActivityIdealMass(),
        surface_strategy=SurfaceStrategyVolume(density=1000.0),
        vapor_pressure_strategy=ConstantVaporPressureStrategy(0.0),
        species_map=CondensationSpeciesMap(("inert", "vapor"), ((1, 0),)),
    )
    return Aerosol(particles=p, gas=g, environment=e), strategy


def reference_duration():
    """Integrate dt/d(r/r0) directly to target r/r0=1.2."""
    mean_free_path = (2 * 1.8e-5 / 101325) / np.sqrt(
        8 * 0.018 / (np.pi * 8.31446261815324 * 298.15)
    )
    mass = 4 * np.pi * 1000 * 1e-18 / 3

    def inverse(x):
        kn = mean_free_path / (1e-6 * x)
        correction = 0.75 * (1 + kn) / (kn**2 + 1.283 * kn + 0.75)
        gas = 1e-5 - 1e9 * mass * (x**3 - 1)
        return 1000 * 1e-12 * x / (2e-5 * correction * gas)

    return quad(inverse, 1, 1.2, epsabs=1e-12, epsrel=1e-12)[0]


@pytest.mark.parametrize("method", ["rk23", "ros2"])
def test_native_growth_reference_and_all_species_budget(method):
    """Both methods reach independent radius while preserving inert/empty lanes."""
    aerosol, strategy = case()
    initial = aerosol.particles.masses.copy()
    total = (
        aerosol.particles.species_mass_density[0, 0]
        + aerosol.gas.concentration[0, 1]
    )
    owner = CondensationODE(
        aerosol,
        strategy,
        method=method,
        rtol=1e-5,
        particle_atol=1e-23,
        gas_atol=1e-13,
        dynamic_viscosity=1.8e-5,
    )
    duration = reference_duration()
    while owner.time < duration:
        owner.step(duration)
    result = owner.snapshot()
    npt.assert_allclose(result.particles.radii[0, 0] / 1e-6, 1.2, rtol=2e-5)
    npt.assert_allclose(
        result.particles.species_mass_density[0, 0]
        + result.gas.concentration[0, 1],
        total,
        rtol=3e-13,
    )
    npt.assert_array_equal(result.particles.masses[0, 1], [0])
    npt.assert_array_equal(result.gas.concentration[:, 0], [0.1])
    npt.assert_array_equal(aerosol.particles.masses, initial)
    # Snapshots are detached from accepted state and each other.
    result.particles.masses[:] = 99
    assert owner.snapshot().particles.masses.max() < 1e-12


def test_batched_nonunit_volumes_match_individual_box():
    """Shared controller retains native counts/volume and independent boxes."""
    aerosol, strategy = case(2)
    owner = CondensationODE(aerosol, strategy)
    while owner.time < 0.1:
        owner.step(0.1)
    output = owner.snapshot()
    npt.assert_allclose(
        output.particles.masses[0], output.particles.masses[1], rtol=1e-14
    )
    npt.assert_allclose(
        output.gas.concentration[0], output.gas.concentration[1], rtol=1e-14
    )
    npt.assert_array_equal(
        output.particles.population, aerosol.particles.population
    )


def test_forcing_uses_absolute_time_and_owner_configuration_is_detached():
    """Forcing and caller edits cannot leak into retained process configuration."""
    aerosol, strategy = case()
    owner = CondensationODE(
        aerosol, strategy, time=2, forcing=lambda t: (298.15 + t, 101325.0)
    )
    strategy.diffusion_coefficient = 999
    aerosol.gas.concentration[:] = 0
    while owner.time < 2.01:
        owner.step(2.01)
    result = owner.snapshot()
    npt.assert_allclose(result.environment.temperature, [300.16])
    assert result.gas.concentration[0, 0] == 0.1


@pytest.mark.parametrize("boxes", [1, 4])
@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
def test_forced_initial_pressure_ignores_stored_antoine_pole(boxes, method):
    """A step schedule can skip the inert gas pole in the stored state."""
    aerosol, strategy = case(boxes)
    strategy.vapor_pressure_strategy = [
        AntoineVaporPressureStrategy(-4.0, 0.1, 300.0),
        ConstantVaporPressureStrategy(0.0),
    ]
    schedule = EnvironmentForcing(
        [0.0, 0.002], [285.0, 310.0], 93000.0, mode="step"
    )

    def run(mode, stored):
        aerosol.environment.temperature[:] = stored
        owner = CondensationODE(
            aerosol,
            strategy,
            algorithm_mode=mode,
            method=method,
            forcing=schedule,
            first_step=0.001,
        )
        assert owner.step(0.001) == 0.001
        return owner.snapshot()

    expected = run("reference", 285.0)
    assert np.all(expected.gas.concentration[:, 1] < 1e-5)
    for stored in (285.0, 300.0):
        actual = run("optimized", stored)
        npt.assert_array_equal(aerosol.environment.temperature, stored)
        npt.assert_array_equal(actual.environment.temperature, 285.0)
        npt.assert_array_equal(actual.gas.concentration[:, 0], 0.1)
        npt.assert_allclose(
            actual.gas.concentration, expected.gas.concentration, rtol=1e-12
        )
        npt.assert_allclose(
            actual.particles.masses, expected.particles.masses, rtol=1e-12
        )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("boxes", [1, 4])
def test_initial_pressure_checks_inert_gas_at_active_temperature(mode, boxes):
    """Sample callable forcing once and reject the pole only when in use."""
    aerosol, strategy = case(boxes)
    strategy.vapor_pressure_strategy = [
        AntoineVaporPressureStrategy(-4.0, 0.1, 300.0),
        ConstantVaporPressureStrategy(0.0),
    ]
    calls = []
    temperatures = np.full(boxes, 285.0)

    def forcing(time):
        calls.append(time)
        return temperatures, 93000.0

    def create():
        return CondensationODE(
            aerosol, strategy, algorithm_mode=mode, forcing=forcing, time=2.0
        )

    aerosol.environment.temperature[-1] = 300.0
    with pytest.raises(ValueError, match="pure vapor pressure"):
        CondensationODE(aerosol, strategy, algorithm_mode=mode)
    create()
    assert calls == [2.0]
    aerosol.environment.temperature[-1] = 285.0
    temperatures[-1] = 300.0
    with pytest.raises(ValueError, match="pure vapor pressure"):
        create()
    assert calls == [2.0, 2.0]


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("boxes", [1, 4])
@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
@pytest.mark.parametrize(
    ("endpoint", "lane"), [(np.nan, None), (-1.0, 1), (np.inf, 0)]
)
def test_invalid_forced_vapor_pressure_preserves_accepted_state(
    mode, boxes, method, endpoint, lane
):
    """Reject even an invalid inert pressure in the last box before mapping."""
    aerosol, strategy = case(boxes)
    aerosol.gas.concentration[:, 1] = 1e-9
    table = TableVaporPressureStrategy(
        np.array([1e-3, endpoint]), np.array([298.15, 300.0])
    )
    if lane is None:
        strategy.vapor_pressure_strategy = table
    else:
        laws = [ConstantVaporPressureStrategy(1e-3)] * 2
        laws[lane] = table
        strategy.vapor_pressure_strategy = laws

    def forcing(time):
        temperatures = np.full(boxes, 298.15)
        # The ramp begins after the final internal ROS3 stage.
        temperatures[-1] += 1.85 * np.clip((time - 0.00175) / 0.00025, 0, 1)
        return temperatures, 101325.0

    owner = CondensationODE(
        aerosol,
        strategy,
        algorithm_mode=mode,
        method=method,
        forcing=forcing,
        first_step=0.001,
    )
    assert owner.step(0.001) == 0.001
    before = owner.snapshot()
    with pytest.raises(ValueError, match="pure vapor pressure"):
        owner.step(0.002)
    assert owner.time == 0.001
    after = owner.snapshot()
    npt.assert_array_equal(after.gas.concentration, before.gas.concentration)
    npt.assert_array_equal(after.particles.masses, before.particles.masses)
    npt.assert_array_equal(after.environment.temperature, 298.15)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
@pytest.mark.parametrize("per_gas", [False, True])
@pytest.mark.parametrize("offset", [300.0, 300.0001], ids=["pole", "overflow"])
def test_forced_antoine_domain_error_aborts_trial(
    mode, method, per_gas, offset
):
    """A singular or overflowing pressure cannot be retried as a shorter step."""
    aerosol, strategy = case(4)
    aerosol.gas.concentration[:, 1] = 1e-9
    law = AntoineVaporPressureStrategy(-4.0, 0.1, offset)
    strategy.vapor_pressure_strategy = (
        [ConstantVaporPressureStrategy(0.0), law] if per_gas else law
    )
    bound = 1e-8

    def forcing(time):
        temperatures = np.full(4, 298.15)
        if time == bound:
            temperatures[2] = 300.0
        return temperatures, 101325.0

    def create(start):
        return CondensationODE(
            aerosol,
            strategy,
            algorithm_mode=mode,
            method=method,
            time=start,
            forcing=forcing,
            first_step=bound,
            max_step=bound,
        )

    with pytest.raises(ValueError, match="pure vapor pressure"):
        create(bound)
    owner = create(0.0)
    before = owner.snapshot()
    with pytest.raises(ValueError, match="pure vapor pressure"):
        owner.step(bound)
    assert owner.time == 0.0
    after = owner.snapshot()
    npt.assert_array_equal(after.gas.concentration, before.gas.concentration)
    npt.assert_array_equal(after.particles.masses, before.particles.masses)
    assert owner.step(bound / 2) == bound / 2


@pytest.mark.parametrize("method", ["ros2", "ros3"])
def test_forced_pressure_uses_exact_bound(method):
    """A rounded time plus step would miss the invalid pressure at the bound."""
    start, bound = 0.0004, 0.0009000000000000001
    assert start + (bound - start) < bound
    aerosol, strategy = case()
    strategy.vapor_pressure_strategy = TableVaporPressureStrategy(
        np.array([0.0, -1.0]), np.array([298.15, 300.0])
    )
    owner = CondensationODE(
        aerosol,
        strategy,
        method=method,
        forcing=lambda t: (300.0 if t == bound else 298.15, 101325.0),
        time=start,
        first_step=0.001,
    )
    with pytest.raises(ValueError, match="pure vapor pressure"):
        owner.step(bound)
    assert owner.time == start


def test_ros3_pressure_at_step_knot_uses_frozen_segment():
    """The new pressure law value applies only after the step forcing jump."""
    aerosol, strategy = case()
    strategy.vapor_pressure_strategy = TableVaporPressureStrategy(
        np.array([0.0, -1.0]), np.array([298.15, 300.0])
    )
    owner = CondensationODE(
        aerosol,
        strategy,
        method="ros3",
        forcing=EnvironmentForcing(
            [0, 0.001], [298.15, 300.0], 101325.0, mode="step"
        ),
        first_step=0.001,
    )
    assert owner.step(0.002) == 0.001
    npt.assert_array_equal(owner.snapshot().environment.temperature, 300.0)
    with pytest.raises(ValueError, match="pure vapor pressure"):
        owner.step(0.002)
    assert owner.time == 0.001


@pytest.mark.parametrize(
    "law",
    [
        ConstantVaporPressureStrategy(0.001),
        WaterBuckStrategy(),
        TableVaporPressureStrategy(
            np.array([1e-3, 1.5e-3]), np.array([298.15, 300.0])
        ),
        AntoineVaporPressureStrategy(1.0, 1100.0, 0.0),
        AntoineVaporPressureStrategy(*map(np.float64, (1.0, 1100.0, 0.0))),
        ClausiusClapeyronStrategy(40000.0, 298.15, 0.1),
        ArblasterLiquidVaporPressureStrategy((-14.5, 0.0, -120.0, 0.0, 0.0)),
        LiquidClausiusHybridStrategy(
            (-14.5, 0.0, -120.0, 0.0, 0.0), 40000.0, 298.15, 0.1, 299.0, 0.5
        ),
    ],
    ids=lambda law: type(law).__name__,
)
def test_batched_forcing_evaluates_native_laws_once_per_stage(monkeypatch, law):
    """Vectorized RK23 stages agree with the per-box reference for each law."""
    aerosol, strategy = case(8)
    aerosol.gas.concentration[:, 1] = 1e-9
    strategy.vapor_pressure_strategy = [ConstantVaporPressureStrategy(0.0), law]
    temperatures = np.linspace(298.15, 300.0, 8)

    def forcing(time):
        return temperatures, 101325.0

    reference = CondensationODE(
        aerosol, strategy, forcing=forcing, algorithm_mode="reference"
    )
    # Avoid adaptive retries for the much higher water pressure.
    bound = 1e-6 if isinstance(law, WaterBuckStrategy) else 0.001
    assert reference.step(bound) == bound
    expected = reference.snapshot()
    owner = CondensationODE(aerosol, strategy, forcing=forcing)
    calls = []
    original = type(law).pure_vapor_pressure

    def record(self, temperature):
        calls.append(temperature)
        return original(self, temperature)

    monkeypatch.setattr(type(law), "pure_vapor_pressure", record)
    assert owner.step(bound) == bound
    # The inert gas also uses a constant law.
    count = 8 if isinstance(law, ConstantVaporPressureStrategy) else 4
    npt.assert_array_equal(calls, np.tile(temperatures, (count, 1)))
    actual = owner.snapshot()
    npt.assert_array_equal(actual.gas.concentration[:, 0], 0.1)
    assert np.all(actual.gas.concentration[:, 1] > 1e-9)
    npt.assert_allclose(
        actual.gas.concentration, expected.gas.concentration, rtol=1e-12
    )
    npt.assert_allclose(
        actual.particles.masses, expected.particles.masses, rtol=1e-12
    )


@pytest.mark.parametrize(
    "law_type, coefficients",
    [
        (
            AntoineVaporPressureStrategy,
            tuple(map(np.float32, (8.07131, 1730.63, 39.724))),
        ),
        (
            ClausiusClapeyronStrategy,
            tuple(map(np.float32, (40000, 298.15, 3167))),
        ),
        (
            ArblasterLiquidVaporPressureStrategy,
            ((0, 0, np.float32(-1000), 0, 0),),
        ),
        (
            LiquidClausiusHybridStrategy,
            (
                (0, 0, np.float32(-1000), 0, 0),
                np.float32(40000),
                298.15,
                3167,
                300,
            ),
        ),
    ],
    ids=["antoine", "clausius", "arblaster", "hybrid"],
)
def test_batched_forcing_preserves_scalar_coefficient_precision(
    law_type, coefficients
):
    """Small supersaturation above the scalar Kelvin pressure must cause growth."""
    law = law_type(*coefficients)
    aerosol, strategy = case(4)
    strategy.vapor_pressure_strategy = [ConstantVaporPressureStrategy(0.0), law]
    tension = float(strategy.surface_strategy.surface_tension)
    kelvin = np.exp(2 * tension * 0.018 / (GAS_CONSTANT * 300 * 1000 * 1e-6))
    equilibrium = float(law.pure_vapor_pressure(300.0)) * kelvin
    initial = equilibrium * (1 + 1e-7) * 0.018 / (GAS_CONSTANT * 300)
    aerosol.gas.concentration[:, 1] = initial

    def advance(mode):
        owner = CondensationODE(
            aerosol,
            strategy,
            algorithm_mode=mode,
            forcing=lambda t: (300.0, 101325.0),
        )
        assert owner.step(1e-6) == 1e-6
        result = owner.snapshot()
        assert np.all(result.gas.concentration[:, 1] < initial)
        return result.particles.masses

    reference = advance("reference")
    npt.assert_allclose(advance("optimized"), reference, rtol=1e-12)


@pytest.fixture
def narrow_hybrid():
    """Blend across 0.01 K with finite branch pressures at 290 K."""
    return LiquidClausiusHybridStrategy(
        (-14.5, 0.0, -120.0, 0.0, 0.0), 40000.0, 298.15, 0.1, 300.0, 0.01
    )


@pytest.mark.parametrize(
    "temperature, branch",
    [(290.0, "liquid_strategy"), (307.07, "clausius_strategy")],
)
def test_narrow_hybrid_matches_limiting_rate(
    narrow_hybrid, temperature, branch
):
    """The direct single-box rate stays finite in either tail."""
    aerosol, strategy = case()

    def rate(law):
        strategy.vapor_pressure_strategy = [
            ConstantVaporPressureStrategy(0.0),
            law,
        ]
        return strategy.mass_transfer_rate(
            aerosol.particles, aerosol.gas, temperature, 101325.0
        )

    with np.errstate(under="raise"):
        npt.assert_array_equal(
            rate(narrow_hybrid), rate(getattr(narrow_hybrid, branch))
        )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("boxes", [1, 4])
@pytest.mark.parametrize(
    "temperature, branch",
    [(290.0, "liquid_strategy"), (307.07, "clausius_strategy")],
)
def test_narrow_hybrid_matches_limiting_step(
    mode, boxes, narrow_hybrid, temperature, branch
):
    """A saturated logistic weight must not invalidate finite pressures."""
    aerosol, strategy = case(boxes)

    def advance(law):
        strategy.vapor_pressure_strategy = [
            ConstantVaporPressureStrategy(0.0),
            law,
        ]
        owner = CondensationODE(
            aerosol,
            strategy,
            algorithm_mode=mode,
            forcing=lambda t: (temperature, 101325.0),
        )
        assert owner.step(1e-6) == 1e-6
        return owner.snapshot()

    with np.errstate(under="raise"):
        expected = advance(getattr(narrow_hybrid, branch))
        actual = advance(narrow_hybrid)
    npt.assert_array_equal(actual.gas.concentration, expected.gas.concentration)
    npt.assert_array_equal(actual.particles.masses, expected.particles.masses)


def test_narrow_hybrid_rejects_overflow_in_zero_weight_branch():
    """A zero Clausius weight cannot conceal an overflowing branch pressure."""
    aerosol, strategy = case(4)
    strategy.vapor_pressure_strategy = [
        ConstantVaporPressureStrategy(0.0),
        LiquidClausiusHybridStrategy(
            (-14.5, 0.0, -120.0, 0.0, 0.0), 1e8, 200.0, 0.1, 300.0, 0.01
        ),
    ]
    with pytest.raises(ValueError, match="pure vapor pressure"):
        CondensationODE(aerosol, strategy, forcing=lambda t: (290.0, 101325.0))


@pytest.mark.parametrize("child", ["liquid_strategy", "clausius_strategy"])
def test_batched_forcing_respects_hybrid_child_override(monkeypatch, child):
    """An overridden hybrid child still receives a scalar, even on an inert gas."""
    hybrid = LiquidClausiusHybridStrategy(
        (-14.5, 0.0, -120.0, 0.0, 0.0), 40000.0, 298.15, 0.1, 299.0
    )

    def scalar_pressure(temperature):
        assert np.ndim(temperature) == 0
        return np.nan if temperature == 300.0 else 0.1

    monkeypatch.setattr(
        getattr(hybrid, child), "pure_vapor_pressure", scalar_pressure
    )
    aerosol, strategy = case(4)
    strategy.vapor_pressure_strategy = [
        hybrid,
        ConstantVaporPressureStrategy(0.0),
    ]
    owner = CondensationODE(
        aerosol,
        strategy,
        forcing=lambda t: (298.15 if t == 0 else 300.0, 101325.0),
    )
    with pytest.raises(ValueError, match="pure vapor pressure"):
        owner.step(0.001)
    assert owner.time == 0.0
    npt.assert_array_equal(
        owner.snapshot().gas.concentration, aerosol.gas.concentration
    )


def test_batched_forcing_preserves_scalar_calls_for_custom_laws():
    """Custom per-gas laws need only support the native scalar temperature."""

    class ScalarPressure(ConstantVaporPressureStrategy):
        def pure_vapor_pressure(self, temperature):
            assert np.ndim(temperature) == 0
            return 0.0

    aerosol, strategy = case(4)
    strategy.vapor_pressure_strategy = [
        ScalarPressure(0.0),
        ConstantVaporPressureStrategy(0.0),
    ]
    owner = CondensationODE(
        aerosol, strategy, forcing=lambda t: (300.0, 101325.0)
    )
    assert owner.step(0.001) == 0.001


@pytest.mark.parametrize("boxes", [1, 4])
def test_forced_vapor_pressure_rejects_wrong_gas_width(boxes):
    """A provider must still return a scalar or full gas vector after forcing."""

    class WrongWidth(ConstantVaporPressureStrategy):
        def pure_vapor_pressure(self, temperature):
            if np.all(temperature == 300.0):
                return np.zeros(3)
            return super().pure_vapor_pressure(temperature)

    aerosol, strategy = case(boxes)
    strategy.vapor_pressure_strategy = WrongWidth(0.0)
    for mode in ("reference", "optimized"):
        with pytest.raises(ValueError, match="scalar or full-gas ordered"):
            CondensationODE(
                aerosol,
                strategy,
                algorithm_mode=mode,
                forcing=lambda time: (300.0, 101325.0),
            )


@pytest.mark.parametrize("method", ["rk23", "ros3"])
@pytest.mark.parametrize("boxes", [1, 4])
@pytest.mark.parametrize(
    "pressure", [1e-3, np.array([1e-3]), np.array([0, 1e-3])]
)
def test_forced_pressure_broadcasts_before_mapping(method, boxes, pressure):
    """The second gas receives evaporated mass for every valid pressure shape."""
    aerosol, strategy = case(boxes)
    aerosol.gas.concentration[:, 1] = 1e-9
    strategy.vapor_pressure_strategy = ConstantVaporPressureStrategy(pressure)

    def run(mode):
        owner = CondensationODE(
            aerosol,
            strategy,
            algorithm_mode=mode,
            method=method,
            forcing=lambda time: (300.0, 101325.0),
        )
        assert owner.step(0.001) == 0.001
        return owner.snapshot()

    expected = run("reference")
    actual = run("optimized")
    assert np.all(actual.gas.concentration[:, 1] > 1e-9)
    npt.assert_array_equal(actual.gas.concentration[:, 0], 0.1)
    npt.assert_allclose(
        actual.gas.concentration, expected.gas.concentration, rtol=1e-12
    )
    npt.assert_allclose(
        actual.particles.masses, expected.particles.masses, rtol=1e-12
    )


def test_failed_trial_retains_native_snapshot_and_time():
    """Exhausted trial budget cannot publish partial masses or gas state."""
    aerosol, strategy = case()
    owner = CondensationODE(
        aerosol,
        strategy,
        first_step=100,
        max_step=100,
        max_trials=1,
        dynamic_viscosity=1.8e-5,
    )
    with pytest.raises(RuntimeError):
        owner.step(100)
    npt.assert_array_equal(
        owner.snapshot().particles.masses, aerosol.particles.masses
    )
    npt.assert_array_equal(
        owner.snapshot().gas.concentration, aerosol.gas.concentration
    )
    assert owner.time == 0
