"""Check finite-reservoir debits against realized particle changes."""

from fractions import Fraction

import numpy as np
import particula as par
import pytest
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)


def _case(mode, volumes, *, update=True, multiple=False, staggered=False):
    """Use one dry core per member, distinct densities and permuted gases."""
    volumes = np.asarray(volumes)
    boxes = len(volumes)
    counts = 1e5 * volumes * np.linspace(1.0, 0.5, boxes)
    particles = par.particles.ParticleData(
        masses=np.tile([0.0, 4e-18, 0.0], (boxes, 1, 1)),
        population=counts[:, None],
        density=np.array([1000.0, 1400.0, 1200.0]),
        charge=np.zeros((boxes, 1)),
        volume=volumes,
        distribution_type="particle_resolved",
    )
    gas = par.gas.GasData(
        name=["B", "inert", "A"],
        molar_mass=np.array([0.032, 0.029, 0.018]),
        concentration=np.tile([0.007, 0.2, 0.01], (boxes, 1)),
        partitioning=np.array([True, False, True]),
    )
    state = par.Aerosol(
        particles=particles,
        gas=gas,
        environment=par.gas.EnvironmentData(
            temperature=np.full(boxes, 298.15),
            pressure=np.full(boxes, 101325.0),
            saturation_ratio=np.ones((boxes, 3)),
        ),
    )
    cls = (
        par.dynamics.CondensationIsothermalStaggered
        if staggered
        else par.dynamics.CondensationIsothermal
    )
    pairs = ((2, 0), (0, 2)) if multiple else ((2, 0),)
    strategy = cls(
        molar_mass=gas.molar_mass.copy(),
        activity_strategy=par.particles.ActivityIdealMass(),
        surface_strategy=par.particles.SurfaceStrategyVolume(density=1000.0),
        vapor_pressure_strategy=par.gas.ConstantVaporPressureStrategy(1000.0),
        species_map=CondensationSpeciesMap(tuple(gas.name), pairs),
        update_gases=update,
        **({"theta_mode": "half"} if staggered else {}),
    )
    return state, par.dynamics.MassCondensation(strategy, algorithm_mode=mode)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("steps", [32, 128])
@pytest.mark.parametrize("volume", [0.25, 1.0, 4.0])
def test_substep_gas_debit(mode, steps, volume):
    """Both too much and too little rounded uptake must be corrected."""
    state, process = _case(mode, [volume])
    before = state.particles.species_mass_inventory.copy()
    gas = state.gas.concentration
    process.execute(state, 8.96e-9, sub_steps=steps)
    gain = (state.particles.species_mass_inventory - before)[0] / volume
    assert gain[0] > 50 * np.spacing(0.01)
    np.testing.assert_array_equal(gain[1:], 0)
    np.testing.assert_array_equal(gas[0, :2], [0.007, 0.2])
    assert abs(gas[0, 2] - (0.01 - gain[0])) <= np.spacing(0.01)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("volumes", [[0.25], [0.25, 1.0, 2.0, 4.0]])
@pytest.mark.parametrize("evaporation", [False, True])
def test_mapped_transfers(mode, volumes, evaporation):
    """Exercise vectorized growth and per-lane evaporation in independent boxes."""
    state, process = _case(mode, volumes, multiple=True)
    particles = state.particles
    if evaporation:
        particles.masses[:, 0, 2] = 4e-18
        process.condensation_strategy.vapor_pressure_strategy.vapor_pressure = (
            1800.0
        )
    before = particles.masses.copy()
    initial = state.gas.concentration.copy()
    process.execute(state, 8.96e-9, sub_steps=128)
    gain = (
        (particles.masses - before)[:, 0]
        * particles.population
        / particles.volume[:, None]
    )
    assert np.all(gain[:, 0] > 0)
    assert np.all(gain[:, 2] < 0 if evaporation else gain[:, 2] > 0)
    np.testing.assert_array_equal(gain[:, 1], 0)
    np.testing.assert_array_equal(state.gas.concentration[:, 1], initial[:, 1])
    expected = initial[:, [2, 0]] - gain[:, [0, 2]]
    np.testing.assert_array_max_ulp(
        state.gas.concentration[:, [2, 0]], expected, maxulp=1
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("update", [False, True])
@pytest.mark.parametrize("evaporate", [False, True])
def test_staggered_reservoir(mode, update, evaporate):
    """Staggered exchanges retain the caller's prescribed reservoir."""
    state, process = _case(mode, [0.25], update=update, staggered=True)
    if evaporate:
        state.particles.masses[0, 0, 0] = 4e-18
        process.condensation_strategy.vapor_pressure_strategy.vapor_pressure = (
            6000.0
        )
    before = state.particles.masses[0, 0, 0]
    process.execute(state, 8.96e-9, sub_steps=128)
    gain = (state.particles.masses[0, 0, 0] - before) * 1e5
    assert (-gain if evaporate else gain) > 50 * np.spacing(0.01)
    if update:
        assert abs(state.gas.concentration[0, 2] - (0.01 - gain)) <= np.spacing(
            0.01
        )
    else:
        assert state.gas.concentration[0, 2] == 0.01


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_last_committed_gas_feeds_rates_and_survives_failure(mode, monkeypatch):
    """Fail the second box after checking the live gas in every rate call."""
    from particula._cpu_batch import detached
    from particula.dynamics.condensation import _optimized_cpu

    volumes = [0.25, 4.0]
    state, process = _case(mode, volumes)
    expected, control = _case(mode, volumes)
    dt = 7e-11
    control.execute(expected, 8 * dt, sub_steps=8)
    assert np.all(expected.gas.concentration[:, 2] < 0.01)
    calls = 0

    def check(masses, gas):
        nonlocal calls
        box = calls % 2
        density = state.particles.population[box, 0] / volumes[box]
        assert gas[2] == 0.01 - masses[0, 0] * density
        calls += 1
        if calls == 18:
            raise ValueError("second box rejected")

    with monkeypatch.context() as patch:
        if mode == "reference":
            cls = par.dynamics.CondensationIsothermal
            original = cls.mass_transfer_rate

            def reference(self, particle, gas_species, *args):
                check(particle.masses[0], gas_species.concentration[0])
                return original(self, particle, gas_species, *args)

            patch.setattr(cls, "mass_transfer_rate", reference)
        else:
            fast = _optimized_cpu.evaluate_fast_box_rates

            def optimized(plan, box, masses, population, gas, **kwargs):
                check(masses, gas)
                return fast(plan, box, masses, population, gas, **kwargs)

            patch.setattr(_optimized_cpu, "evaluate_fast_box_rates", optimized)
        with pytest.raises(ValueError, match="second box rejected"):
            process.execute(state, 16 * dt, sub_steps=16)

    np.testing.assert_array_equal(
        state.particles.masses, expected.particles.masses
    )
    np.testing.assert_array_equal(
        state.gas.concentration, expected.gas.concentration
    )
    # Reusing the runnable after replacement must start a fresh balance.
    state.gas.concentration[:, 2] = 0.015
    other = detached(state)
    _, fresh = _case(mode, volumes)
    process.execute(state, 8 * dt, sub_steps=8)
    fresh.execute(other, 8 * dt, sub_steps=8)
    np.testing.assert_array_equal(
        state.particles.masses, other.particles.masses
    )
    np.testing.assert_array_equal(
        state.gas.concentration, other.gas.concentration
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_pdf_gas_debit_excludes_moving_empty_pivot(mode):
    """Integrate actual mass changes on the unchanged nonuniform grid."""
    from particula.dynamics.coagulation.coagulation_strategy.tests.pdf_growth_test import (
        _growth_case,
    )

    grid = np.array([30.0, 50.0, 90.0]) * 1e-9
    pdf = np.array([2e12, 0.0, 4e12])
    p, gas, strategy = _growth_case(grid, pdf, 0.25)
    state = par.Aerosol(
        particles=p,
        gas=gas,
        environment=par.gas.EnvironmentData([298.15], [101325.0], [[1.0]]),
    )
    before = p.masses[0, :, 0].copy()
    process = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
    process.execute(state, 1e-8, sub_steps=128)
    change = p.masses[0, :, 0] - before
    assert change[1] > 0
    gain = np.trapezoid(pdf * change, grid)
    assert gain > 5 * np.spacing(2e-7)
    assert abs(gas.concentration.item() - (2e-7 - gain)) <= np.spacing(2e-7)
    np.testing.assert_array_equal(p.population[0], 0.25 * pdf)
    np.testing.assert_array_equal(p.radius_grid, grid)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize(
    "batches,scale,large_first,steps",
    [
        (1, 1.0, False, 2),
        (129, 1.0, True, 2),
        (129, 1.0, False, 2),
        (129, 1e9, False, 1),
        (1025, 1e9, False, 2),
    ],
)
def test_staggered_batches_share_available_gas(
    mode, batches, scale, large_first, steps
):
    """Tiny earlier transfers must reduce what a gas-limited batch can take."""
    state, process = _case(mode, [0.25], staggered=True)
    counts = np.full((1, batches), 2.5e4 / scale)
    large = 0 if large_first else -1
    counts[0, large] = 1e24 / scale
    particles = par.particles.ParticleData(
        masses=np.tile([0.0, 4e-18, 0.0], (1, batches, 1)),
        population=counts.copy(),
        density=state.particles.density,
        charge=np.zeros_like(counts),
        volume=np.array([0.25]),
        distribution_type="particle_resolved",
    )
    state = par.Aerosol(
        particles=particles, gas=state.gas, environment=state.environment
    )
    strategy = process.condensation_strategy
    strategy.num_batches = batches
    strategy.shuffle_each_step = False
    strategy.vapor_pressure_strategy.vapor_pressure = 1e-20
    initial = state.gas.concentration[0, 2]
    if mode == "reference" and steps == 1:
        strategy.step(particles, state.gas, 298.15, 101325.0, 1.4e-10 * scale)
    else:
        process.execute(state, 1.4e-10 * scale, sub_steps=steps)
    assert strategy._gas_roundoff is None

    # Sum exact products of the stored floats so a large cohort or a
    # rounded bulk reduction cannot hide the smaller cohorts' uptake.
    gain = sum(
        Fraction(float(mass)) * Fraction(float(count))
        for mass, count in zip(
            particles.masses[0, :, 0], counts[0], strict=True
        )
    ) / Fraction(0.25)
    remaining = state.gas.concentration[0, 2]
    assert 0 <= remaining <= np.spacing(initial)
    assert np.all(particles.masses >= 0)
    np.testing.assert_array_equal(particles.population, counts)
    np.testing.assert_array_equal(particles.masses[0, :, 1], 4e-18)
    if batches > 1 and not large_first:
        assert np.all(particles.masses[0, :-1, 0] > 0)
    error = gain + Fraction(float(remaining)) - Fraction(float(initial))
    assert abs(error) <= Fraction(float(np.spacing(initial)))
