"""Publication of latent heat with reconstructed statistical particles."""

from dataclasses import replace

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics import CondensationLatentHeat
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.dynamics.condensation.tests.statistical_condensation_test import (
    _make_case,
    _wet_inventory,
)
from particula.gas.vapor_pressure_strategies import (
    ConstantVaporPressureStrategy,
)
from particula.particles import StatisticalParticleData


@pytest.mark.parametrize("prior_success", [False, True])
def test_second_box_rejection_preserves_energy_until_retry(prior_success):
    """Overflow only the second box's shape moment after native transfer."""
    process, _, source = _make_case(CondensationLatentHeat)
    strategy = process.condensation_strategy
    particles = source.particles
    resolved = replace(
        particles,
        masses=np.concatenate((particles.masses, particles.masses * 1e246)),
        population=np.full((2, particles.n_particles), 10.0),
        charge=np.zeros((2, particles.n_particles)),
        volume=np.array([0.4, 1e235]),
    )
    env = source.environment
    batch = Aerosol(
        particles=StatisticalParticleData.from_resolved(
            resolved,
            species=("organic",),
            water_index=1,
            capacity=8,
            attempts=0,
        ),
        gas=replace(
            source.gas,
            concentration=np.repeat(source.gas.concentration, 2, axis=0),
        ),
        environment=replace(
            env,
            temperature=np.repeat(env.temperature, 2),
            pressure=np.repeat(env.pressure, 2),
            saturation_ratio=np.repeat(env.saturation_ratio, 2, axis=0),
        ),
    )
    if prior_success:
        process.execute(batch, 0.5)
        energy = process.last_latent_heat_energy.copy()
        assert strategy.last_latent_heat_energy is None

    vapor = batch.gas.concentration[1, 2]
    batch.gas.concentration[1, 2] = 1e161
    gas = batch.gas.concentration.copy()
    mass = _wet_inventory(batch)
    population = batch.particles.population.copy()
    with (
        pytest.warns(RuntimeWarning, match="overflow encountered in add"),
        pytest.raises(ValueError, match="invalid statistical shape fields"),
    ):
        process.execute(batch, 1.0)

    np.testing.assert_array_equal(batch.gas.concentration, gas)
    np.testing.assert_array_equal(_wet_inventory(batch), mass)
    np.testing.assert_array_equal(batch.particles.population, population)
    if prior_success:
        np.testing.assert_array_equal(process.last_latent_heat_energy, energy)
        assert strategy.last_latent_heat_energy is None
    else:
        assert not hasattr(process, "last_latent_heat_energy")
        assert strategy.last_latent_heat_energy == 0.0

    batch.gas.concentration[1, 2] = vapor
    process.execute(batch, 0.5)
    assert process.last_latent_heat_energy.shape == (2,)
    assert strategy.last_latent_heat_energy is None
    if prior_success:
        assert process.last_latent_heat_energy[0] != energy[0]
    change = _wet_inventory(batch)[0] - mass[0]
    np.testing.assert_allclose(
        process.last_latent_heat_energy[0], change.sum() * 2.4e6, rtol=1e-12
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_rejection_after_retirement_keeps_committed_substep(monkeypatch, mode):
    """The first substep retires a dry member and forces a fresh binding."""
    process, state, source = _make_case(CondensationLatentHeat, pairs=((2, 0),))
    process.algorithm_mode = mode
    source.particles.masses[0, 0, 1] = 0
    state.particles = StatisticalParticleData.from_resolved(
        source.particles, species=("organic",), water_index=1
    )
    state.gas.concentration[:] = 0
    strategy = process.condensation_strategy
    strategy.vapor_pressure_strategy = ConstantVaporPressureStrategy(
        np.array([1.0, 1.0, 1e7])
    )
    initial_dry = state.particles.species_mass_inventory.sum()
    restore = StatisticalCondensationLayout.restore

    def reject_second(layout, nodes, elapsed):
        """Reject the second reconstruction after the first has committed."""
        if state.particles.boxes[0].clock > 0:
            raise ValueError("rejected second reconstruction")
        return restore(layout, nodes, elapsed)

    monkeypatch.setattr(StatisticalCondensationLayout, "restore", reject_second)
    with pytest.raises(ValueError, match="rejected second reconstruction"):
        process.execute(state, 20.0, sub_steps=2)

    assert state.particles.boxes[0].clock == 10.0
    assert state.particles.species_mass_inventory.sum() == 0
    expected = -initial_dry * 2.4e6
    np.testing.assert_allclose(
        process.last_latent_heat_energy, [expected], rtol=1e-12
    )
    assert strategy.last_latent_heat_energy == pytest.approx(
        expected, rel=1e-12
    )
