"""Publication of latent heat with reconstructed statistical particles."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics import CondensationLatentHeat, MassCondensation
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.dynamics.condensation.tests.condensation_occupancy_test import (
    _split_case,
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


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("registered", [False, True])
def test_statistical_reconstruction_keeps_call_local_carry(mode, registered):
    """The second release is visible only when combined with the first."""

    class Registered(MassCondensation):
        def __reduce_ex__(self, protocol):
            return get_process, ()

    def get_process():
        return process

    class PersistedFieldsOnly(MassCondensation):
        def __getstate__(self):
            return {
                k: v for k, v in vars(self).items() if not k.startswith("_")
            }

    base, state, _ = _split_case(CondensationLatentHeat, mode, 1)
    law = base.condensation_strategy
    runner = Registered if registered else PersistedFieldsOnly
    process = runner(law, algorithm_mode=mode)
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
    initial = Fraction(state.particles.water_mass_inventory.item())
    rng = state.particles.boxes[0].rng.copy()
    step = 10745285.55
    with pytest.raises(ValueError, match="number density.*zero"):
        process.execute(state, 2 * step, sub_steps=2)

    quantum = Fraction(float(np.spacing(0.0))) * 2**54
    prefix = Fraction(state.particles.water_mass_inventory.item())
    assert 0 < initial - prefix < quantum / 2
    assert state.particles.boxes[0].clock == step
    np.testing.assert_allclose(
        float(prefix), 4.1619756785420846e-308, rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(
        process.last_latent_heat_energy,
        [-9.235896509001218e-302],
        rtol=1e-13,
        atol=0,
    )
    assert law.last_latent_heat_energy == process.last_latent_heat_energy.item()
    assert process.condensation_strategy is law
    np.testing.assert_array_equal(state.gas.concentration, 0)
    np.testing.assert_array_equal(state.particles.boxes[0].rng, rng)
    for owner in (process, law):
        assert owner._gas_roundoff is owner._underflow_carry is None

    assert process.execute(state, step) is state
    end = Fraction(state.particles.water_mass_inventory.item())
    assert 0 < prefix - end < quantum / 2 < initial - end < quantum
    assert state.particles.boxes[0].clock == 2 * step
    assert process.condensation_strategy is law
    np.testing.assert_allclose(
        process.last_latent_heat_energy,
        [float((end - prefix) * 2400000)],
        rtol=1e-13,
        atol=0,
    )
    assert law.last_latent_heat_energy == process.last_latent_heat_energy.item()
    np.testing.assert_array_equal(state.gas.concentration, 0)
    np.testing.assert_array_equal(state.particles.boxes[0].rng, rng)


@pytest.mark.parametrize("target", ["process", "strategy"])
def test_shared_reconstruction_cannot_publish_failed_heat(monkeypatch, target):
    """A distinct copy may share the live owner's attribute dictionary."""
    process, state, _ = _make_case(CondensationLatentHeat)
    law = process.condensation_strategy
    owner = process if target == "process" else law

    def shared():
        alias = object.__new__(type(owner))
        alias.__dict__ = vars(owner)
        return alias

    owner.__reduce_ex__ = lambda protocol: (shared, ())
    boxes = state.particles.boxes
    gas = state.gas.concentration.copy()

    def reject(*args):
        raise ValueError("rejected reconstruction")

    with monkeypatch.context() as patch:
        patch.setattr(StatisticalCondensationLayout, "restore", reject)
        with pytest.raises(ValueError, match="rejected reconstruction"):
            process.execute(state, 0.5)
    assert state.particles.boxes is boxes
    np.testing.assert_array_equal(state.gas.concentration, gas)
    assert process.condensation_strategy is law
    assert not hasattr(process, "last_latent_heat_energy")
    assert law.last_latent_heat_energy == 0
    process.execute(state, 0.5)
    assert process.condensation_strategy is law
    assert (
        law.last_latent_heat_energy
        == process.last_latent_heat_energy.item()
        != 0
    )


def test_statistical_custom_process_keeps_copy_and_execution_hooks():
    """A custom runner owns the dispatch of each detached native step."""
    calls = []

    class CustomProcess(MassCondensation):
        staged = False

        def __copy__(self):
            result = object.__new__(type(self))
            vars(result).update(vars(self))
            result.staged = True
            return result

        def _execute_steps(self, *args, **kwargs):
            calls.append(self.staged)
            assert self._underflow_carry is self._gas_roundoff is None
            return super()._execute_steps(*args, **kwargs)

    base, state, _ = _make_case(CondensationLatentHeat)
    process = CustomProcess(base.condensation_strategy)
    process.execute(state, 1.0, sub_steps=2)
    assert calls == [False, True, True]
    assert process.condensation_strategy is base.condensation_strategy
    assert process.last_latent_heat_energy.item() != 0


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("duration", [0.0, -1.0])
@pytest.mark.parametrize("readonly", [False, True])
def test_no_diagnostic_access_without_publication(mode, duration, readonly):
    """A fresh array on every read does not mean a substep published heat."""
    accesses = []

    def read_energy(self):
        accesses.append("read")
        return np.zeros(1)

    def write_energy(self, value):
        accesses.append("write")

    class Defensive(MassCondensation):
        last_latent_heat_energy = property(
            read_energy, None if readonly else write_energy
        )

    base, state, _ = _split_case(CondensationLatentHeat, mode, 1)
    process = Defensive(base.condensation_strategy, algorithm_mode=mode)
    if duration < 0:
        with pytest.raises(ValueError, match="time_step"):
            process.execute(state, duration, sub_steps=2)
    else:
        assert process.execute(state, duration, sub_steps=2) is state
    assert accesses == []


@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize("late_error", [False, True])
def test_defensive_diagnostic_receives_only_last_accepted_heat(
    statistical, late_error
):
    """A staged result reaches the caller once, including on late rejection."""
    writes = []

    class Defensive(MassCondensation):
        @property
        def last_latent_heat_energy(self):
            pytest.fail("publication should not read the caller's property")

        @last_latent_heat_energy.setter
        def last_latent_heat_energy(self, value):
            writes.append((self, value.copy()))

    base, state, _ = _split_case(CondensationLatentHeat, "reference", 1)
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
    law = base.condensation_strategy
    process = Defensive(law, algorithm_mode="reference")
    if late_error:
        with pytest.raises(ValueError, match="number density.*zero"):
            process.execute(state, 21490571.1, sub_steps=2)
    else:
        process.execute(state, 7163523.7, sub_steps=2)
    assert process.condensation_strategy is law
    ((owner, energy),) = writes
    assert owner is process
    assert energy.item() == law.last_latent_heat_energy < 0


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize("steps", [1, 2])
def test_latent_copy_uses_registered_owner(mode, statistical, steps):
    """The copy protocol may keep a key outside the owner's attributes."""
    from copy import copy
    from weakref import WeakKeyDictionary

    registry = WeakKeyDictionary()
    restored = []

    class Registered(MassCondensation):
        def __getstate__(self):
            return registry[self], vars(self).copy()

        def __setstate__(self, saved):
            token, config = saved
            vars(self).update(config)
            registry[self] = token
            restored.append((token, set(config)))

    base, fitted, resolved = _make_case(CondensationLatentHeat)
    state = fitted if statistical else resolved
    law = base.condensation_strategy
    process = Registered(law, algorithm_mode=mode)
    token = object()
    registry[process] = token
    config = vars(process).copy()
    independent = copy(process)
    assert independent is not process
    assert registry[independent] is token
    restored.clear()
    assert process.execute(state, 0.002, sub_steps=steps) is state
    assert restored == [(token, set(config))] * steps
    assert registry[process] is token
    assert process.condensation_strategy is law
    assert all(vars(process)[key] is value for key, value in config.items())
    assert set(vars(process)) == set(config) | {"last_latent_heat_energy"}
    assert (
        process.last_latent_heat_energy.item()
        == law.last_latent_heat_energy
        != 0
    )
    if statistical:
        assert state.particles.boxes[0].clock == 0.002
