"""Separate physical survival, measurement noise and CPU continuation."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from particula import experimental_design as ed
from particula.aerosol import Aerosol
from particula.dynamics import Dilution, DilutionStrategy
from particula.execution.cpu_simulation import CPUSimulation
from particula.particles import ParticleData, StatisticalParticleData
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
)


def _chamber():
    """Fit one cohort with 336 members and a one-second half-life."""
    resolved = ParticleData(
        masses=np.array([[[1e-18]]]),
        population=np.array([[336.0]]),
        charge=np.zeros((1, 1)),
        density=np.array([1000.0]),
        volume=np.array([1e-6]),
        distribution_type="particle_resolved",
    )
    particles = StatisticalParticleData.from_resolved(
        resolved, species=("core",), capacity=1, buffer_capacity=0
    )
    particles.boxes[0].rng[:] = (31, 17)
    process = Dilution(
        DilutionStrategy(np.log(2)), statistical_survival="binomial"
    )
    return _build_test_aerosol(particles), process


def test_independent_survival_and_replay():
    """Use physical counts before adding any instrument error."""
    initial, process = _chamber()
    initial.gas.concentration[:] = 1.0
    response = ed.StateResponse(
        "count", "1", ("particles",), lambda a: a.particles.population.sum()
    )
    instrument = ed.InstrumentUncertainty(["count"], reading_cov=[[1]])

    def run(i, *, campaign=0, realize=None, detector=instrument):
        return ed.simulate_experiment(
            initial,
            process,
            [0, 1, 2],
            [response],
            detector,
            time_step=1.0,
            seed=26,
            campaign_id=campaign,
            run_id=i,
            realize=realize,
        )

    runs = [run(i) for i in range(128)]
    counts = np.stack([r.expected.values[:, 0] for r in runs])
    assert_array_equal(counts[:, 0], 336)
    # Binomial(336, 1/2). Five standard errors for the mean and variance
    # (the normal approximation slightly overestimates the variance error).
    first = counts[:, 1]
    assert abs(first.mean() - 168) < 5 * np.sqrt(84 / first.size)
    assert abs(first.var(ddof=1) - 84) < 5 * 84 * np.sqrt(2 / (first.size - 1))

    for i in (7, 0, 3):
        replay = run(i)
        assert_array_equal(replay.expected.values, runs[i].expected.values)
        assert_array_equal(replay.observed.values, runs[i].observed.values)
    assert any(
        not np.array_equal(
            run(i, campaign=1).expected.values, runs[i].expected.values
        )
        for i in range(4)
    )
    quiet = run(7, detector=ed.InstrumentUncertainty(["count"]))
    assert_array_equal(quiet.observed.values, runs[7].expected.values)
    assert not np.array_equal(quiet.observed.values, runs[7].observed.values)

    # A preparation callback may return a shared fitted state.
    def fixed_preparation(state, configured, rng):
        rng.random(10)
        return initial, configured

    prepared = run(7, realize=fixed_preparation)
    assert_array_equal(prepared.expected.values, runs[7].expected.values)
    assert_array_equal(prepared.observed.values, runs[7].observed.values)
    assert_array_equal(initial.particles.boxes[0].rng, [31, 17])
    assert initial.particles.population.sum() == 336
    assert initial.particles.boxes[0].clock == 0
    assert_array_equal(initial.gas.concentration, [[1.0]])
    initial.particles.boxes[0].rng[:] = (89, 42)
    assert_array_equal(run(7).expected.values, runs[7].expected.values)


def test_invalid_state_reaches_cpu_validation():
    """Detachment must not turn an unsupported carrier into a native one."""

    class DerivedAerosol(Aerosol):
        """Statistical execution accepts only the exact native type."""

    initial, process = _chamber()
    derived = DerivedAerosol(
        particles=initial.particles,
        gas=initial.gas,
        environment=initial.environment,
    )
    for state in (None, SimpleNamespace(particles=initial.particles), derived):
        with pytest.raises(TypeError, match="a native Aerosol"):
            ed.simulate_experiment(
                state,
                process,
                [1],
                [ed.StateResponse("count", "1", ("particles",), lambda a: 1.0)],
                ed.InstrumentUncertainty(["count"]),
                time_step=1.0,
                seed=0,
            )


def test_cpu_checkpoint_continues_survival_stream():
    """An existing CPU trajectory keeps its particle root and draw count."""
    initial, process = _chamber()
    owner = CPUSimulation(initial, process, time_step=1, root_seed=99)
    assert_array_equal(owner.snapshot().particles.boxes[0].rng, [31, 17])
    owner.step(1)
    saved = owner.snapshot().particles.boxes[0].rng
    assert saved[1] > 17
    resumed = CPUSimulation.resume(owner.checkpoint(), process)
    assert_array_equal(resumed.snapshot().particles.boxes[0].rng, saved)
    owner.step(2)
    resumed.step(2)
    expected = owner.snapshot().particles
    actual = resumed.snapshot().particles
    assert_array_equal(actual.population, expected.population)
    assert_array_equal(actual.boxes[0].rng, expected.boxes[0].rng)
