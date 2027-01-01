"""Resolved gas debits must track represented births within one native call."""

from dataclasses import replace
from math import fsum

import numpy as np
import pytest
from particula import Aerosol, dynamics, gas, particles
from particula.dynamics.nucleation.species_mapping import NucleationSpeciesMap
from particula.particles.exhaustion import ExhaustionControls
from particula.util.constants import AVOGADRO_NUMBER


def _case(coefficient, capacity, volumes=(0.25,)):
    """Map B, inert, A into A, B with one molecule of each per event."""
    boxes = len(volumes)
    names = ("B", "inert", "A")
    state = Aerosol(
        particles=particles.ParticleData(
            masses=np.zeros((boxes, capacity, 2)),
            population=np.zeros((boxes, capacity)),
            charge=np.zeros((boxes, capacity)),
            density=np.array([1000.0, 1200.0]),
            volume=np.array(volumes),
            distribution_type="particle_resolved",
        ),
        gas=gas.GasData(
            name=list(names),
            molar_mass=np.array([0.02, 0.029, 0.1]),
            concentration=np.tile([2e-14, 0.15, 1e-4], (boxes, 1)),
            partitioning=np.array([True, False, True]),
        ),
        environment=gas.EnvironmentData(
            np.full(boxes, 298.0), np.full(boxes, 1e5), np.ones((boxes, 3))
        ),
    )
    strategy = dynamics.ActivationNucleationStrategy(
        coefficient,
        dynamics.NucleationValidityDomain(
            dynamics.ClosedInterval(1.0, 1e30),
            dynamics.ClosedInterval(200.0, 400.0),
        ),
        dynamics.InjectionComposition((1, 0, 1)),
        dynamics.FormationMetadata(7e-10),
    )
    mapping = NucleationSpeciesMap(names, ((2, 0), (0, 1)))
    return state, dynamics.Nucleation(
        dynamics.NucleationSourceConfig(strategy, 2, mapping),
        dynamics.NucleationCommitConfig(
            1e20,
            0.0,
            ExhaustionControls(),
            np.ones(boxes),
            np.ones(boxes),
            np.full(boxes, 0.01),
        ),
    )


def _check_transfer(state, before):
    """Compare each debit with independently summed kg per m³ of births."""
    p = state.particles
    for box, volume in enumerate(p.volume):
        for lane, material in ((2, 0), (0, 1)):
            gain = fsum(p.population[box] * p.masses[box, :, material]) / volume
            debit = before[box, lane] - state.gas.concentration[box, lane]
            assert abs(gain - debit) <= np.spacing(before[box, lane])
    np.testing.assert_array_equal(state.gas.concentration[:, 1], before[:, 1])


@pytest.mark.parametrize("coefficient", [5e-17, 8e-17])
@pytest.mark.parametrize("steps", [1, 32, 128])
def test_mapped_substep_debits(coefficient, steps):
    """Both rounding directions accumulate independently by box and gas."""
    state, process = _case(coefficient, steps, (0.25, 4.0))
    state.gas.concentration[1, 2] = 1.3e-4
    before = state.gas.concentration.copy()
    process.execute(state, 128.0, sub_steps=steps)
    # Precursor depletion changes the rate by less than 2e-14 here.
    events = coefficient * 128 * before[:, 2] * AVOGADRO_NUMBER / 0.1
    np.testing.assert_allclose(
        state.particles.population.sum(axis=1),
        events * state.particles.volume,
        rtol=3e-14,
        atol=0,
    )
    _check_transfer(state, before)


def test_scarce_second_reactant_limits_births_and_both_debits():
    """B supplies two full substeps and half of the third."""
    state, process = _case(5e-17, 4)
    state.gas.concentration[0, 0] = 2.5e-21
    before = state.gas.concentration.copy()
    process.execute(state, 4.0, sub_steps=4)
    count = 5e-17 * 1e-4 * AVOGADRO_NUMBER / 0.1 * 0.25
    np.testing.assert_allclose(
        state.particles.population[0],
        [count, count, count / 2, 0.0],
        rtol=3e-15,
        atol=0,
    )
    assert state.gas.concentration[0, 0] == 0.0
    _check_transfer(state, before)


def test_failed_substep_keeps_corrected_prefix_only():
    """The last box runs out of slots after four successful substeps."""
    state, process = _case(5e-17, 5, (0.25, 4.0))
    process.commit_config = replace(
        process.commit_config,
        exhaustion_controls=ExhaustionControls(False, False),
    )
    p = state.particles
    p.population[1, 0] = 1.0
    p.masses[1, 0] = [1e-21, 0.0]
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="exhaustion policy"):
        process.execute(state, 5.0, sub_steps=5)
    assert np.count_nonzero(p.population[0]) == 4
    assert np.count_nonzero(p.population[1]) == 5
    np.testing.assert_array_equal(
        before[:, 2] - state.gas.concentration[:, 2], np.spacing(1e-4)
    )


def test_volume_scaling_preserves_debit_density():
    """Two slots per step fit after halving the sample on the second step."""
    state, process = _case(5e-17, 3)
    process.commit_config = replace(
        process.commit_config,
        maximum_slot_weight=5000.0,
        exhaustion_controls=ExhaustionControls(False, True),
        requested_scale=np.array([0.5]),
        minimum_scale=np.array([0.5]),
    )
    before = state.gas.concentration.copy()
    process.execute(state, 2.0, sub_steps=2)
    assert state.particles.volume[0] == 0.125
    assert before[0, 2] - state.gas.concentration[0, 2] == np.spacing(1e-4)
    _check_transfer(state, before)


def test_roundoff_ends_at_call_boundary():
    """Two independent calls each remove less than half a precursor spacing."""
    state, process = _case(2.5e-17, 4)
    before = state.gas.concentration.copy()
    for _ in range(2):
        process.execute(state, 2.0, sub_steps=2)
        assert state.gas.concentration[0, 2] == before[0, 2]
    assert np.count_nonzero(state.particles.population) == 4
