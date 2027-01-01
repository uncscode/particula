"""Fixed-step growth with positive counts below air-density resolution."""

from fractions import Fraction

import numpy as np
import pytest
from particula import Aerosol, CPUExecutionContext
from particula.dynamics import (
    CondensationIsothermal,
    CondensationIsothermalStaggered,
    CondensationLatentHeat,
    MassCondensation,
)
from particula.dynamics.condensation._native_step import (
    UnderflowTransfer,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.gas import EnvironmentData, GasData
from particula.gas.vapor_pressure_strategies import (
    ConstantVaporPressureStrategy,
)
from particula.particles import ParticleData, StatisticalParticleData
from particula.particles.activity_strategies import ActivityIdealMolar
from particula.particles.surface_strategies import SurfaceStrategyVolume


def _case(particles, kind, mode):
    """Map water vapor to the second material, keeping an inert dry core."""
    options = {}
    if issubclass(kind, CondensationIsothermalStaggered):
        options = dict(theta_mode="half", num_batches=2, random_state=359)
    elif issubclass(kind, CondensationLatentHeat):
        options = dict(latent_heat=2.4e6)
    molar = np.array([0.01801528])
    strategy = kind(
        molar_mass=molar.copy(),
        diffusion_coefficient=np.array([2.4e-5]),
        accommodation_coefficient=np.ones(1),
        activity_strategy=ActivityIdealMolar(np.array([0.150, molar[0]])),
        surface_strategy=SurfaceStrategyVolume(
            surface_tension=0.072, density=1000.0
        ),
        vapor_pressure_strategy=ConstantVaporPressureStrategy(2330.0),
        species_map=CondensationSpeciesMap(("water",), ((0, 1),)),
        update_gases=True,
        **options,
    )
    size = particles.n_boxes
    return MassCondensation(strategy, algorithm_mode=mode), Aerosol(
        particles=particles,
        gas=GasData(
            name=["water"],
            molar_mass=molar,
            concentration=np.full((size, 1), 0.025),
            partitioning=np.array([True]),
        ),
        environment=EnvironmentData(
            temperature=np.full(size, 295.0),
            pressure=np.full(size, 101325.0),
            saturation_ratio=np.ones((size, 1)),
        ),
    )


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize(
    "kind",
    [
        CondensationIsothermal,
        CondensationIsothermalStaggered,
        CondensationLatentHeat,
    ],
)
def test_statistical_growth_survives_density_underflow(kind, mode):
    """Compare each endpoint and box inventory across four sample volumes."""
    diameter = np.geomspace(2e-6, 2.16e-6, 10)
    dry = np.pi / 6 * diameter**3 * 1500.0
    count = 720 * np.finfo(float).tiny
    resolved = ParticleData(
        masses=np.tile(dry[:, None], (4, 1, 1)),
        population=np.full((4, 10), count / 10),
        charge=np.zeros((4, 10)),
        density=np.array([1500.0]),
        volume=np.array([0.5, 2e18, 1.0, 8e19]),
        distribution_type="particle_resolved",
    )
    fit = StatisticalParticleData.from_resolved(
        resolved, species=("organic",), capacity=1, buffer_capacity=1
    )
    process, state = _case(fit, kind, mode)
    # Bulk kg/m³/s can round to zero with positive counts and finite kg/s.
    rates = process.rate(state)
    assert rates[0, 0, 1] > 0
    np.testing.assert_array_equal(rates[[1, 3]], 0)
    population = fit.population.copy()
    context = CPUExecutionContext(392, ("4", "1", "7", "2"))
    process.execute(state, 0.01, sub_steps=4, context=context)
    water = fit.water_mass_inventory
    assert water[0] > 0
    np.testing.assert_array_equal(water, water[0])
    if kind is CondensationIsothermal and mode != "mixed_precision":
        np.testing.assert_allclose(
            water, 8.6684e-319, rtol=0, atol=2 * np.spacing(0.0)
        )
    control = fit.boxes[0].packet["node_mass"]
    assert np.all(control[..., 1] > 0)
    for box in fit.boxes:
        np.testing.assert_allclose(
            box.packet["node_mass"], control, rtol=2e-13, atol=0
        )
    np.testing.assert_array_equal(fit.population, population)
    np.testing.assert_array_equal(state.gas.concentration, 0.025)
    if kind is CondensationLatentHeat:
        energy = process.last_latent_heat_energy
        assert energy[0] > 0
        np.testing.assert_allclose(energy, energy[0], rtol=5e-4, atol=0)

    state.gas.concentration.fill(0)
    process.execute(state, 1e-4, context=context)
    assert 0 < fit.water_mass_inventory[0] < water[0]
    np.testing.assert_array_equal(
        fit.water_mass_inventory, fit.water_mass_inventory[0]
    )
    np.testing.assert_array_equal(state.gas.concentration[[1, 3]], 0)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("density", [1e9, 1e14])
def test_dilute_and_ordinary_members_share_gas_limit(mode, density):
    """Only ordinary counts debit measurable vapor, and free slots stay free."""
    volume = 8e19
    particles = ParticleData(
        masses=np.array([[[6e-15, 0], [6e-15, 0], [0, 0]]]),
        population=np.array([[np.finfo(float).tiny, density * volume, 0]]),
        charge=np.zeros((1, 3)),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([volume]),
        distribution_type="particle_resolved",
    )
    process, state = _case(particles, CondensationIsothermal, mode)
    rate = process.rate(state)[0, :, 1]
    np.testing.assert_array_equal(rate[[0, 2]], 0)
    duration = 0.01
    demand = rate[1] * duration
    assert (demand > 0.025) == (density == 1e14)
    process.execute(state, duration)
    water = particles.masses[0, :, 1]
    expected = min(demand, 0.025)
    np.testing.assert_allclose(
        water[:2], expected / density, rtol=2e-14, atol=0
    )
    np.testing.assert_array_equal(particles.masses[0, 2], 0)
    remaining = state.gas.concentration[0, 0]
    assert remaining >= 0
    np.testing.assert_allclose(0.025 - remaining, expected, rtol=2e-13, atol=0)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize(
    "kind", [CondensationIsothermal, CondensationIsothermalStaggered]
)
@pytest.mark.parametrize(
    "size,water,count,volume",
    [
        (1, 1000.0, 1e-20, 1e305),
        (3, 10.0, 1e-20, 1e305),
        (5, 0.375, np.spacing(0.0), 3.0),
        # The stored 7/6 lies just above the tie, even though multiplying
        # by three in float64 rounds back to exactly 3.5.
        (1, 7 / 6, 3 * np.spacing(0.0), 7.0),
        (1, np.nextafter(7 / 6, 2.0), 3 * np.spacing(0.0), 7.0),
    ],
)
def test_resolvable_release_from_zero_density_rejects_atomically(
    mode, kind, size, water, count, volume
):
    """A bulk release can survive even when every member density vanished."""
    release = Fraction(count) * Fraction(water) / Fraction(volume)
    assert count / volume == 0
    assert float(release * size) > 0
    if size > 1:
        assert float(release) == 0
    particles = ParticleData(
        masses=np.tile([1.0, water], (2, size, 1)),
        population=np.full((2, size), count),
        charge=np.zeros((2, size)),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([0.125, volume]),
        distribution_type="particle_resolved",
    )
    process, state = _case(particles, kind, mode)
    state.gas.concentration.fill(0)
    context = CPUExecutionContext(88, ("first", "second"))
    before = particles.masses.copy()
    with pytest.raises(ValueError, match="number density.*zero"):
        process.execute(state, 1e20, context=context)
    np.testing.assert_array_equal(particles.masses, before)
    np.testing.assert_array_equal(particles.population, count)
    np.testing.assert_array_equal(state.gas.concentration, 0)
    particles.volume[1] = 0.125
    process.execute(state, 1e20, context=context)
    np.testing.assert_array_equal(particles.masses[..., 1], 0)
    np.testing.assert_allclose(
        state.gas.concentration,
        size * (count / 0.125 * water),
        rtol=1e-14,
        atol=0,
    )


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize(
    "kind", ["particle_resolved", "discrete", "continuous_pdf"]
)
def test_latent_energy_uses_count_when_density_vanishes(mode, kind):
    """Check signed J independently of the zero gas debit in kg/m³."""
    count = 1e-20
    pdf = kind == "continuous_pdf"
    widths = np.array([0.5e-6, 1.5e-6, 1e-6]) if pdf else np.ones(3)
    particles = ParticleData(
        masses=np.tile([6e-15, 0.0], (1, 3, 1)),
        population=np.full((1, 3), count),
        charge=np.zeros((1, 3)),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([1e305]),
        distribution_type=kind,
        radius_grid=np.array([1e-6, 2e-6, 4e-6]) if pdf else None,
    )
    process, state = _case(particles, CondensationLatentHeat, mode)
    for vapor, sign in [(0.025, 1), (0.0, -1)]:
        state.gas.concentration.fill(vapor)
        before = particles.masses[0, :, 1].copy()
        process.execute(state, 1e-3)
        delta = particles.masses[0, :, 1] - before
        assert np.all(sign * delta > 0)
        np.testing.assert_array_equal(state.gas.concentration, vapor)
        np.testing.assert_allclose(
            process.last_latent_heat_energy,
            np.dot(delta, widths) * count * 2.4e6,
            rtol=2e-15,
            atol=0,
        )


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize(
    "kind", [CondensationIsothermal, CondensationIsothermalStaggered]
)
@pytest.mark.parametrize(
    "units,water", [(3, np.nextafter(7 / 6, 0.0)), (2, 1.75)]
)
def test_release_below_or_at_half_quantum_commits(mode, kind, units, water):
    """The lower neighbor and an exact tie both round to zero gas release."""
    count = units * np.spacing(0.0)
    assert float(Fraction(count) * Fraction(water) / 7) == 0
    particles = ParticleData(
        masses=np.array([[[1.0, water]]]),
        population=np.array([[count]]),
        charge=np.zeros((1, 1)),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([7.0]),
        distribution_type="particle_resolved",
    )
    process, state = _case(particles, kind, mode)
    state.gas.concentration.fill(0)
    process.execute(state, 1e20)
    np.testing.assert_array_equal(particles.masses, [[[1.0, 0.0]]])
    np.testing.assert_array_equal(particles.population, count)
    np.testing.assert_array_equal(state.gas.concentration, 0)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
def test_staggered_reversal_cannot_cancel_missing_gas_transfer(mode):
    """The wet node grows before its neighbor depletes vapor, then shrinks."""
    particles = ParticleData(
        masses=np.array([[[1.0, 1000.0], [1.0, 0.0]]]),
        population=np.array([[1e-20, 1e300]]),
        charge=np.zeros((1, 2)),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([1e305]),
        distribution_type="particle_resolved",
    )
    process, state = _case(particles, CondensationIsothermalStaggered, mode)
    strategy = process.condensation_strategy
    strategy.shuffle_each_step = False
    state.gas.concentration.fill(0.034223039332758285)
    # The first half step starts at twice the wet member's equilibrium.
    rate = strategy.mass_transfer_rate(particles, state.gas, 295.0, 101325.0)
    assert rate[0, 1] * 5e11 * 1e-20 / 1e305 > 0
    before = particles.masses.copy()
    gas = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="number density.*zero"):
        process.execute(state, 1e12)
    np.testing.assert_array_equal(particles.masses, before)
    np.testing.assert_array_equal(state.gas.concentration, gas)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("boxes", [1, 4])
def test_mixed_zero_and_subnormal_weights_retain_full_energy(mode, boxes):
    """Both members contribute to heat even when neither changes bulk gas."""
    particles = ParticleData(
        masses=np.tile([6e-15, 0.0], (boxes, 2, 1)),
        population=np.tile([1e-20, 1e-17], (boxes, 1)),
        charge=np.zeros((boxes, 2)),
        density=np.array([1500.0, 1000.0]),
        volume=np.full(boxes, 1e305),
        distribution_type="particle_resolved",
    )
    process, state = _case(particles, CondensationLatentHeat, mode)
    weights = particles.slot_concentration_density
    assert np.all(weights[:, 0] == 0)
    assert np.all(weights[:, 1] > 0)
    process.execute(state, 1e-3)
    expected = particles.masses[:, :, 1] @ np.array([1e-20, 1e-17]) * 2.4e6
    assert np.all(expected > 0)
    np.testing.assert_allclose(
        process.last_latent_heat_energy, expected, rtol=2e-15, atol=0
    )
    np.testing.assert_array_equal(state.gas.concentration, 0.025)


@pytest.mark.parametrize(
    "count,volume,deltas,expected",
    [
        (1e-310, 1e308, [1e-15], 2.4e-319),
        (1e-20, 1e305, [1.0, 2.0**-60, -1.0], 2.0816681711721684e-32),
    ],
)
def test_latent_heat_survives_product_underflow_and_cancellation(
    count, volume, deltas, expected
):
    """The final energy is representable even when a mass subtotal is lost."""
    delta = np.array(deltas)
    masses = np.column_stack((np.ones(delta.size), np.maximum(-delta, 0.0)))
    particles = ParticleData(
        masses=masses[None],
        population=np.full((1, delta.size), count),
        charge=np.zeros((1, delta.size)),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([volume]),
        distribution_type="particle_resolved",
    )
    staged = masses.copy()
    staged[:, 1] += delta
    transfer = UnderflowTransfer(
        particles,
        0,
        particles.slot_concentration_density[0],
        np.array([1]),
        np.zeros(1),
    )
    actual = transfer.check(staged, np.zeros(1), np.array([2.4e6]))
    assert actual == expected


def _opposite_heat_case(mode, exponent, boxes=1):
    """Equal concentrations at two scales with one unresolvable density."""
    particles = ParticleData(
        masses=np.tile([1.0, 0.0, 16.0], (boxes, 2, 1)),
        population=np.tile([2.0**exponent, 2.0**-100], (boxes, 1)),
        charge=np.zeros((boxes, 2)),
        density=np.full(3, 1000.0),
        volume=np.full(boxes, 2.0 ** (exponent + 14)),
        distribution_type="particle_resolved",
    )
    molar = np.full(2, 0.018)
    strategy = CondensationLatentHeat(
        molar_mass=molar.copy(),
        diffusion_coefficient=np.full(2, 2.4e-5),
        accommodation_coefficient=np.ones(2),
        activity_strategy=ActivityIdealMolar(np.array([0.15, *molar])),
        surface_strategy=SurfaceStrategyVolume(
            surface_tension=0.072, density=1000.0
        ),
        vapor_pressure_strategy=ConstantVaporPressureStrategy(2330.0),
        species_map=CondensationSpeciesMap(("a", "b"), ((0, 1), (1, 2))),
        latent_heat=2.4e6,
        update_gases=True,
    )
    return MassCondensation(strategy, algorithm_mode=mode), Aerosol(
        particles=particles,
        gas=GasData(
            name=["a", "b"],
            molar_mass=molar,
            concentration=np.tile([2.0**-10, 0.0], (boxes, 1)),
            partitioning=np.ones(2, dtype=bool),
        ),
        environment=EnvironmentData(
            temperature=np.full(boxes, 295.0),
            pressure=np.full(boxes, 101325.0),
            saturation_ratio=np.ones((boxes, 2)),
        ),
    )


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("exponent", [975, 1000])
def test_finite_heat_survives_opposite_overflowing_lanes(mode, exponent):
    """Only the final signed energy has to fit in a float64."""
    process, state = _opposite_heat_case(mode, exponent)
    particles = state.particles
    assert particles.slot_concentration_density[0, 1] == 0
    initial = particles.masses[0].copy()
    process.execute(state, 1e20)
    change = particles.masses[0] - initial
    assert np.all(change[:, 1] > 0)
    assert np.all(change[:, 2] == -16)
    expected = sum(
        Fraction(dm) * Fraction(count) * 2400000
        for row, count in zip(change, particles.population[0], strict=True)
        for dm in row[1:]
    )
    assert float(expected) < 0
    assert process.last_latent_heat_energy[0] == float(expected)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("boxes", [1, 4])
def test_out_of_range_heat_rejects_before_publication(mode, boxes):
    """An unbalanced last box cannot publish a partial substep."""
    process, state = _opposite_heat_case(mode, 1000, boxes)
    state.gas.concentration[-1, 0] /= 2
    particles = state.particles
    before = particles.masses.copy()
    counts = particles.population.copy()
    gas = state.gas.concentration.copy()
    with pytest.raises(
        ValueError, match="latent heat energy must remain finite"
    ):
        process.execute(state, 1e20)
    np.testing.assert_array_equal(particles.masses, before)
    np.testing.assert_array_equal(particles.population, counts)
    np.testing.assert_array_equal(state.gas.concentration, gas)
    assert not hasattr(process, "last_latent_heat_energy")
    assert process.condensation_strategy.last_latent_heat_energy == 0
    state.gas.concentration[-1, 0] *= 2
    process.execute(state, 1e20)
    assert np.all(process.last_latent_heat_energy < 0)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize(
    "kind",
    [
        CondensationIsothermal,
        CondensationIsothermalStaggered,
        CondensationLatentHeat,
    ],
)
@pytest.mark.parametrize(
    "water,gas_units",
    [
        ([1.75], 1),
        ([1.75], 2),
        ([1.75], 3),
        ([np.nextafter(1.75, 0.0)], 1),
        ([np.nextafter(1.75, 2.0)], 1),
        ([0.75, 0.375], 0),
        ([0.25, 0.375], 0),
        ([0.0, 0.375], 0),
    ],
)
def test_exact_release_checks_absolute_gas_and_ordinary_members(
    mode, kind, water, gas_units
):
    """Omitted fractions can change the final rounding of the gas store."""
    q = np.spacing(0.0)
    size = len(water)
    volume, counts = (7.0, [2 * q]) if size == 1 else (2.0, [q, 2 * q])
    initial = gas_units * q
    particles = ParticleData(
        masses=np.column_stack((np.ones(size), water))[None],
        population=np.array([counts]),
        charge=np.zeros((1, size)),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([volume]),
        distribution_type="particle_resolved",
    )
    process, state = _case(particles, kind, mode)
    state.gas.concentration.fill(initial)
    before = particles.masses.copy()
    released = sum(
        Fraction(m) * Fraction(n) for m, n in zip(water, counts, strict=True)
    ) / Fraction(volume)
    if float(Fraction(initial) + released) != initial:
        with pytest.raises(ValueError, match="number density.*zero"):
            process.execute(state, 1e20)
        np.testing.assert_array_equal(particles.masses, before)
    else:
        process.execute(state, 1e20)
        np.testing.assert_array_equal(particles.masses[..., 1], 0.0)
    np.testing.assert_array_equal(state.gas.concentration, initial)
    np.testing.assert_array_equal(particles.population, [counts])


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
def test_positive_heat_overflow_rejects_before_publication(mode):
    """A single extreme uptake cannot publish infinite heat."""
    particles = ParticleData(
        masses=np.tile([1.0, 0.0], (1, 2, 1)),
        population=np.array([[2.0**1000, 2.0**-100]]),
        charge=np.zeros((1, 2)),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([2.0**1014]),
        distribution_type="particle_resolved",
    )
    process, state = _case(particles, CondensationLatentHeat, mode)
    state.gas.concentration.fill(2.0**-10)
    before = particles.masses.copy()
    with pytest.raises(
        ValueError, match="latent heat energy must remain finite"
    ):
        process.execute(state, 1e20)
    np.testing.assert_array_equal(particles.masses, before)
    np.testing.assert_array_equal(state.gas.concentration, 2.0**-10)


@pytest.mark.parametrize("gas_units", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "uptake", [np.nextafter(1.75, 0.0), 1.75, np.nextafter(1.75, 2.0)]
)
def test_staged_uptake_at_half_quantum(gas_units, uptake):
    """A gas debit can round differently from a standalone mass transfer."""
    q = np.spacing(0.0)
    particles = ParticleData(
        masses=np.array([[[1.0, 0.0]]]),
        population=np.array([[2 * q]]),
        charge=np.zeros((1, 1)),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([7.0]),
        distribution_type="particle_resolved",
    )
    gas = np.array([gas_units * q])
    transfer = UnderflowTransfer(
        particles,
        0,
        particles.slot_concentration_density[0],
        np.array([1]),
        gas,
    )
    staged = np.array([[1.0, uptake]])
    debit = Fraction(uptake) * Fraction(2 * q) / 7
    if float(debit) > 0 or float(Fraction(gas[0]) - debit) != gas[0]:
        with pytest.raises(ValueError, match="number density.*zero"):
            transfer.check(staged, gas)
    else:
        assert transfer.check(staged, gas) == 0.0


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("dilute_first", [True, False])
def test_staggered_tie_uses_the_current_batch_store(mode, dilute_first):
    """The half-quantum release changes an odd store only in the first order."""
    q = np.spacing(0.0)
    order = [0, 1] if dilute_first else [1, 0]
    particles = ParticleData(
        masses=np.array([[[1.0, 1.75], [1.0, 1.0]]])[:, order],
        population=np.array([[2 * q, 7 * q]])[:, order],
        charge=np.zeros((1, 2)),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([7.0]),
        distribution_type="particle_resolved",
    )
    process, state = _case(particles, CondensationIsothermalStaggered, mode)
    process.condensation_strategy.shuffle_each_step = False
    state.gas.concentration.fill(q)
    before = particles.masses.copy()
    if dilute_first:
        with pytest.raises(ValueError, match="number density.*zero"):
            process.execute(state, 1e20)
        np.testing.assert_array_equal(particles.masses, before)
        np.testing.assert_array_equal(state.gas.concentration, q)
    else:
        process.execute(state, 1e20)
        np.testing.assert_array_equal(particles.masses[..., 1], 0.0)
        np.testing.assert_array_equal(state.gas.concentration, 2 * q)


def _split_case(kind, mode, boxes):
    """Only the last box can release a full gas increment in one call."""
    volume = np.full(boxes, 16.0)
    volume[-1] = 4.0
    particles = ParticleData(
        masses=np.tile([1.0, 3.6], (boxes, 1, 1)),
        population=np.full((boxes, 1), np.spacing(0.0)),
        charge=np.zeros((boxes, 1)),
        density=np.array([1500.0, 1000.0]),
        volume=volume,
        distribution_type="particle_resolved",
    )
    process, state = _case(particles, kind, mode)
    state.gas.concentration.fill(0.0)
    if kind is CondensationIsothermalStaggered:
        process.condensation_strategy.theta_mode = "random"
    context = CPUExecutionContext(315, tuple(map(str, range(boxes))))
    return process, state, context


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize(
    "kind",
    [
        CondensationIsothermal,
        CondensationIsothermalStaggered,
        CondensationLatentHeat,
    ],
)
@pytest.mark.parametrize("boxes,steps", [(1, 2), (4, 4), (1, 8), (4, 16)])
def test_substeps_share_omissions_until_first_resolvable_release(
    mode, kind, boxes, steps
):
    """Replay the actual trajectory with one call per accepted substep."""
    duration = 7163523.7 * (3 if kind is CondensationLatentHeat else 1)
    process, state, context = _split_case(kind, mode, boxes)
    control, replay, other = _split_case(kind, mode, boxes)
    q = Fraction(float(np.spacing(0.0)))
    # Separate calls have no common rounding carry. Find the first step
    # that would make the cumulative realized release visible in one call.
    for index in range(steps):
        before = replay.particles.masses.copy()
        energy = getattr(control, "last_latent_heat_energy", None)
        control.execute(replay, duration / steps, context=other)
        after = replay.particles.masses[-1, 0, 1]
        assert (
            float((Fraction(before[-1, 0, 1]) - Fraction(after)) * q / 4) == 0
        )
        if float((Fraction(3.6) - Fraction(after)) * q / 4) > 0:
            assert index > 0
            break
    else:
        pytest.fail("expected a resolvable cumulative release")
    assert float((Fraction(3.6) - Fraction(after)) * q / 4) == float(q)
    with pytest.raises(ValueError, match="number density.*zero"):
        process.execute(state, duration, sub_steps=steps, context=context)
    np.testing.assert_array_equal(state.particles.masses, before)
    np.testing.assert_array_equal(state.gas.concentration, 0)
    if kind is CondensationLatentHeat:
        np.testing.assert_array_equal(process.last_latent_heat_energy, energy)
        assert np.all(energy < 0)

    # A fresh call can accept that same small release. Its RNG stream and
    # last-step heat must match the replay despite the rejected attempt.
    process.execute(state, duration / steps, context=context)
    np.testing.assert_array_equal(
        state.particles.masses, replay.particles.masses
    )
    np.testing.assert_array_equal(state.gas.concentration, 0)
    if kind is CondensationLatentHeat:
        np.testing.assert_array_equal(
            process.last_latent_heat_energy, control.last_latent_heat_energy
        )


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize(
    "kind",
    [
        CondensationIsothermal,
        CondensationIsothermalStaggered,
        CondensationLatentHeat,
    ],
)
def test_substeps_below_gas_resolution_commit(mode, kind):
    """A cumulative release below half a quantum remains a valid update."""
    process, state, context = _split_case(kind, mode, 1)
    duration = 7163523.7 * (1 if kind is CondensationLatentHeat else 0.5)
    process.execute(state, duration, sub_steps=8, context=context)
    water = state.particles.masses[0, 0, 1]
    assert 0 < 3.6 - water < 2.0
    np.testing.assert_array_equal(state.gas.concentration, 0)
    if kind is CondensationLatentHeat:
        assert process.last_latent_heat_energy[0] < 0


@pytest.mark.parametrize("initial", [0, 1, 2, 3])
def test_earlier_omission_combines_with_ordinary_release_by_material(initial):
    """An omitted quarter quantum and an ordinary quarter reach a tie."""
    q = np.spacing(0.0)
    particles = ParticleData(
        masses=np.array([[[1.0, 0.5, 0.0], [1.0, 0.25, 0.0]]]),
        population=np.array([[q, 2 * q]]),
        charge=np.zeros((1, 2)),
        density=np.full(3, 1000.0),
        volume=np.array([2.0]),
        distribution_type="particle_resolved",
    )
    weights = particles.slot_concentration_density[0]
    gas = np.array([initial * q, 0.0])
    carry = {}
    first = UnderflowTransfer(
        particles, 0, weights, np.array([2, 1]), gas[::-1], carry
    )
    staged = particles.masses[0].copy()
    staged[0, 1] = 0.0
    first.check(staged, gas[::-1])
    particles.masses[0] = staged
    second = UnderflowTransfer(
        particles, 0, weights, np.array([1, 2]), gas, carry
    )
    staged[1, 1] = 0.0
    if initial % 2:
        with pytest.raises(ValueError, match="number density.*zero"):
            second.check(staged, gas)
    else:
        assert second.check(staged, gas) == 0.0


def test_nonuniform_exact_reduction_preserves_small_heat_after_cancellation():
    """Extreme opposite products leave only a smaller member's contribution."""
    counts = np.array([2.0**800, 2.0**700, 2.0**-900, 1e-310])
    delta = np.array([2.0**400, -(2.0**500), 2.0**-100, 1e-15])
    masses = np.column_stack((np.ones(4), np.maximum(-delta, 0.0)))
    particles = ParticleData(
        masses=masses[None],
        population=counts[None],
        charge=np.zeros((1, 4)),
        density=np.array([1500.0, 1000.0]),
        volume=np.array([1e20]),
        distribution_type="particle_resolved",
    )
    staged = masses.copy()
    staged[:, 1] += delta
    gas = np.zeros(1)
    transfer = UnderflowTransfer(
        particles,
        0,
        particles.slot_concentration_density[0],
        np.array([1]),
        gas,
    )
    expected = sum(
        Fraction(n) * Fraction(dm) * 2400000
        for n, dm in zip(counts, delta, strict=True)
    )
    assert transfer.check(staged, gas, np.array([2.4e6])) == float(expected) > 0


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "kind",
    [
        CondensationIsothermal,
        CondensationIsothermalStaggered,
        CondensationLatentHeat,
    ],
)
@pytest.mark.parametrize("derived", ["process", "strategy", "both"])
def test_inherited_steps_retain_call_local_gas_carry(mode, kind, derived):
    """An inherited step must stop at the same first unaccounted release."""

    class InheritedProcess(MassCondensation):
        pass

    class InheritedLaw(kind):
        pass

    law = kind if derived == "process" else InheritedLaw
    runner = MassCondensation if derived == "strategy" else InheritedProcess
    duration = 7163523.7 * (3 if kind is CondensationLatentHeat else 1)

    def make_case():
        configured, state, _ = _split_case(law, mode, 1)
        return runner(
            configured.condensation_strategy, algorithm_mode=mode
        ), state

    process, state = make_case()
    control, expected = make_case()
    control.execute(expected, duration / 2)
    with pytest.raises(ValueError, match="number density.*zero"):
        process.execute(state, duration, sub_steps=2)
    np.testing.assert_array_equal(
        state.particles.masses, expected.particles.masses
    )
    np.testing.assert_array_equal(state.gas.concentration, 0.0)
    if kind is CondensationLatentHeat:
        np.testing.assert_array_equal(
            process.last_latent_heat_energy, control.last_latent_heat_energy
        )
    for owner in (process, process.condensation_strategy):
        assert owner._gas_roundoff is None
        assert owner._underflow_carry is None
    process.execute(state, duration / 2)
    control.execute(expected, duration / 2)
    np.testing.assert_array_equal(
        state.particles.masses, expected.particles.masses
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_custom_condensation_hooks_keep_their_state_and_rollback(mode):
    """Custom hooks retain dispatch, caller state and substep transactions."""
    calls = []

    class CustomLaw(CondensationIsothermal):
        def step(self, particle, gas_species, **kwargs):
            assert self._underflow_carry is self._gas_roundoff is None
            calls.append(gas_species.concentration.item())
            gas_species.concentration[0, 0] += 1
            if len(calls) == 2:
                raise ValueError("custom step rejected")
            return particle, gas_species

    class CustomProcess(MassCondensation):
        attempts = 0

        def _execute_steps(self, *args, **kwargs):
            self.attempts += 1
            return super()._execute_steps(*args, **kwargs)

    process, state, _ = _split_case(CustomLaw, mode, 1)
    with pytest.raises(ValueError, match="custom step rejected"):
        process.execute(state, 1.0, sub_steps=2)
    assert calls == [0.0, 1.0]
    np.testing.assert_array_equal(state.gas.concentration, 1.0)
    base, state, _ = _split_case(CondensationIsothermal, mode, 1)
    custom = CustomProcess(base.condensation_strategy, algorithm_mode=mode)
    assert custom.execute(state, 1.0, sub_steps=2) is state
    assert custom.attempts == 1
    assert custom._underflow_carry is custom._gas_roundoff is None


def test_custom_shallow_copy_cannot_expose_private_carry():
    """Sharing a custom owner cannot bind transient buffers to the caller."""

    class SharedProcess(MassCondensation):
        def __copy__(self):
            return self

    class SharedLaw(CondensationIsothermal):
        def __copy__(self):
            return self

    for runner, law in [
        (SharedProcess, CondensationIsothermal),
        (MassCondensation, SharedLaw),
    ]:
        configured, state, _ = _split_case(law, "reference", 1)
        strategy = configured.condensation_strategy
        process = runner(strategy, algorithm_mode="reference")
        process.execute(state, 1.0, sub_steps=2)
        for owner in (process, strategy):
            assert owner._gas_roundoff is None
            assert owner._underflow_carry is None


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("duration", [1e-4, -1.0, 0.0])
def test_isothermal_call_leaves_unrelated_diagnostic_alone(mode, duration):
    """A private runner cannot publish heat for an isothermal law."""

    class ReadOnlyDiagnostic(MassCondensation):
        @property
        def last_latent_heat_energy(self):
            return None

    base, state, _ = _split_case(CondensationIsothermal, mode, 1)
    state.particles.population.fill(4)
    state.particles.masses[...] = [6e-15, 3.6e-15]
    before = state.particles.masses.copy()
    process = ReadOnlyDiagnostic(
        base.condensation_strategy, algorithm_mode=mode
    )
    if duration < 0:
        with pytest.raises(ValueError, match="time_step"):
            process.execute(state, duration, sub_steps=2)
    else:
        assert process.execute(state, duration, sub_steps=2) is state
    if duration <= 0:
        np.testing.assert_array_equal(state.particles.masses, before)
        np.testing.assert_array_equal(state.gas.concentration, 0)
    else:
        assert state.particles.masses[0, 0, 1] < before[0, 0, 1]
        assert state.gas.concentration.item() > 0


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
def test_process_reconstruction_can_omit_runtime_law(mode):
    """Each staged box gets the caller's law even if serialized state omits it."""

    class CallerOnlyStrategy(MassCondensation):
        def __getstate__(self):
            state = vars(self).copy()
            del state["condensation_strategy"]
            return state

    base, state, _ = _split_case(CondensationIsothermal, mode, 1)
    process = CallerOnlyStrategy(
        base.condensation_strategy, algorithm_mode=mode
    )
    with pytest.raises(ValueError, match="number density.*zero"):
        process.execute(state, 7163523.7, sub_steps=2)
    assert 1.79 < state.particles.masses[0, 0, 1] < 1.81
    assert process.condensation_strategy is base.condensation_strategy
    assert process._gas_roundoff is process._underflow_carry is None


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("managed", [False, True])
def test_singleton_law_cannot_retain_a_failed_calls_gas_carry(mode, managed):
    """A reduction returning a shared owner must not contaminate a retry."""
    from copy import copy

    from particula.execution.adapters.condensation import (
        CondensationExecutionConfig,
        CPUCondensationExecutionAdapter,
        CPUCondensationExecutionState,
        CPUCondensationState,
    )
    from particula.execution.tests.condensation_adapter_test import (
        _configuration,
    )

    class NamedLaw(CondensationIsothermal):
        def __reduce_ex__(self, protocol):
            return "SINGLETON"

    process, state, _ = _split_case(NamedLaw, mode, 1)
    law = process.condensation_strategy
    assert copy(law) is law
    duration = 7163523.7

    def advance(steps):
        if managed:
            payload = CPUCondensationState(
                CondensationExecutionConfig(_configuration()), state
            )
            request = CPUCondensationExecutionState(
                payload, steps * duration / 2, steps, process
            )
            result = CPUCondensationExecutionAdapter().execute(request)
            return result.backend_result.value
        return process.execute(state, steps * duration / 2, sub_steps=steps)

    with pytest.raises(ValueError, match="number density.*zero"):
        advance(2)
    assert process.condensation_strategy is law
    assert law._gas_roundoff is law._underflow_carry is None
    control, expected, _ = _split_case(NamedLaw, mode, 1)
    control.execute(expected, duration / 2)
    np.testing.assert_array_equal(
        state.particles.masses, expected.particles.masses
    )
    assert advance(1) is state
    control.execute(expected, duration / 2)
    np.testing.assert_array_equal(
        state.particles.masses, expected.particles.masses
    )
    np.testing.assert_array_equal(
        state.gas.concentration, expected.gas.concentration
    )
    assert law._gas_roundoff is law._underflow_carry is None


def test_reconstructed_process_cannot_rebind_caller_law_or_rng():
    """A reconstructed process may be the live caller, not the private runner."""

    class NamedProcess(MassCondensation):
        __slots__ = ("algorithm_mode", "uninitialized")

        def __reduce_ex__(self, protocol):
            return get_process, ()

    def get_process():
        return process

    class NamedLaw(CondensationIsothermalStaggered):
        def __reduce_ex__(self, protocol):
            return "SINGLETON"

    base, state, _ = _split_case(NamedLaw, "reference", 1)
    law = base.condensation_strategy
    process = NamedProcess(law, algorithm_mode="reference")
    control, expected, _ = _split_case(
        CondensationIsothermalStaggered, "reference", 1
    )
    rng = np.random.default_rng(359)
    law.random_state = rng
    law.theta_mode = "random"
    other = np.random.default_rng(359)
    control.condensation_strategy.random_state = other
    duration = 7163523.7
    with pytest.raises(ValueError, match="number density.*zero"):
        process.execute(state, duration, sub_steps=2)
    for attempt in range(2):
        if attempt:
            process.execute(state, duration / 2)
        control.execute(expected, duration / 2)
        assert process.condensation_strategy is law
        assert law.random_state is rng
        assert rng.bit_generator.state == other.bit_generator.state
        assert law._gas_roundoff is law._underflow_carry is None
        np.testing.assert_array_equal(
            state.particles.masses, expected.particles.masses
        )


@pytest.mark.parametrize("target", ["process", "strategy"])
def test_instance_reduction_cannot_publish_carry(target):
    """Even an exact native type may supply a singleton reduction."""
    from copy import copy

    process, state, _ = _split_case(CondensationIsothermal, "reference", 1)
    law = process.condensation_strategy
    owner = process if target == "process" else law
    owner.__reduce_ex__ = lambda protocol: "SINGLETON"
    assert copy(owner) is owner
    with pytest.raises(ValueError, match="number density.*zero"):
        process.execute(state, 7163523.7, sub_steps=2)
    assert process.condensation_strategy is law
    assert owner._gas_roundoff is owner._underflow_carry is None
    process.execute(state, 7163523.7 / 2)
    assert 0.34 < state.particles.masses[0, 0, 1] < 0.35


def _fresh_condensation_case(kind, statistical):
    """Use the same quarter-quantum number density in either storage."""
    base, state, _ = _split_case(kind, "reference", 1)
    if statistical:
        state.particles.population.fill(2.0**-1022)
        state.particles.volume.fill(2.0**54)
        state.particles = StatisticalParticleData.from_resolved(
            state.particles,
            species=("organic",),
            water_index=1,
            capacity=1,
            buffer_capacity=1,
            attempts=0,
        )
    return base, state


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize(
    "kind",
    [
        CondensationIsothermal,
        CondensationIsothermalStaggered,
        CondensationLatentHeat,
    ],
)
def test_reconstruction_into_live_process_keeps_fresh_calls_independent(
    kind, statistical, registered
):
    """Restoring copy state must never put a private runner on the caller."""

    class Cached(MassCondensation):
        instance = None

        def __new__(cls, *args, **kwargs):
            if cls.instance is None:
                cls.instance = super().__new__(cls)
            return cls.instance

    class Registered(MassCondensation):
        def __reduce_ex__(self, protocol):
            return get_process, (), vars(self).copy()

    def get_process():
        return process

    base, state = _fresh_condensation_case(kind, statistical)
    law = base.condensation_strategy
    process = (Registered if registered else Cached)(
        law, algorithm_mode="reference"
    )
    duration = 7163523.7 * (3 if kind is CondensationLatentHeat else 1)
    control, expected = _fresh_condensation_case(kind, statistical)
    control.execute(expected, duration / 2)
    with pytest.raises(ValueError, match="number density.*zero"):
        process.execute(state, duration, sub_steps=2)

    private = {
        "_gas_roundoff",
        "_underflow_carry",
        "_staged_latent_heat",
        "_condensation_source",
    }
    for current in (state, _fresh_condensation_case(kind, statistical)[1]):
        if current is not state:
            process.execute(current, duration / 2)
        assert process.condensation_strategy is law
        for owner in (process, law):
            assert private.isdisjoint(vars(owner))
        if statistical:
            np.testing.assert_array_equal(
                current.particles.water_mass_inventory,
                expected.particles.water_mass_inventory,
            )
            assert current.particles.boxes[0].clock == duration / 2
        else:
            np.testing.assert_array_equal(
                current.particles.masses, expected.particles.masses
            )
        np.testing.assert_array_equal(current.gas.concentration, 0)
        if kind is CondensationLatentHeat:
            np.testing.assert_array_equal(
                process.last_latent_heat_energy, control.last_latent_heat_energy
            )
            assert (
                law.last_latent_heat_energy
                == control.condensation_strategy.last_latent_heat_energy
            )

    _, many, context = _split_case(kind, "reference", 3)
    assert process.execute(many, 1.0, context=context) is many
    assert process.condensation_strategy is law


def test_native_reconstruction_sees_only_the_original_configuration():
    """Keep custom reconstruction and recheck instance hooks on later calls."""
    from particula.dynamics.particle_process import _uses_condensation_carry

    observed = []

    class Configured(MassCondensation):
        def __getstate__(self):
            observed.append((self is process, set(vars(self))))
            return vars(self).copy()

    base, state, _ = _split_case(CondensationIsothermal, "reference", 1)
    process = Configured(base.condensation_strategy, algorithm_mode="reference")
    keys = set(vars(process))
    assert _uses_condensation_carry(process)
    process.execute(state, 1.0, sub_steps=2)
    assert observed == [(True, keys)] * 2
    assert set(vars(process)) == keys
    calls = []
    validate = process._validate_batch

    def custom_validate(aerosol):
        calls.append(process._gas_roundoff)
        validate(aerosol)

    process._validate_batch = custom_validate
    assert not _uses_condensation_carry(process)
    process.execute(state, 1.0, sub_steps=2)
    assert calls == [None]
    assert observed[-2:] == [(True, set(vars(process)))] * 2
