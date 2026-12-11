"""Adaptive statistical shape, conservation, rejection and restart contracts."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from particula import Aerosol
from particula.dynamics import (
    CondensationIsothermal,
    CondensationIsothermalStaggered,
    CondensationLatentHeat,
)
from particula.dynamics.condensation.tests.statistical_condensation_test import (
    _make_case,
)
from particula.execution.condensation_ode import CondensationODE
from particula.execution.cpu_restart import (
    checkpoint_condensation,
    load_cpu_checkpoint,
    resume_condensation,
    save_cpu_checkpoint,
)
from particula.execution.recording import run_until
from particula.particles import ParticleData
from particula.particles.tests.statistical_condensation_shape_test import (
    _one_flank,
)


@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
@pytest.mark.parametrize(
    ("kind", "closed"),
    [(CondensationIsothermal, True), (CondensationIsothermalStaggered, False)],
)
def test_weighted_singletons_match_resolved_rates(method, kind, closed):
    """Preserve both mapped species, nonunit volume and dry/water lane order."""
    process, source, resolved = _make_case(
        kind, update=closed, water_index=0, pairs=((2, 1), (1, 0))
    )
    strategy = process.condensation_strategy
    options = dict(
        method=method, rtol=1e-4, particle_atol=1e-24, gas_atol=1e-12
    )
    owner = CondensationODE(
        source, strategy, statistical_water_index=0, **options
    )
    reference = CondensationODE(resolved, strategy, **options)
    stop = 2e-6
    actual = run_until(owner, stop).snapshot()
    expected = run_until(reference, stop).snapshot()
    inventories = np.column_stack(
        (
            actual.particles.water_mass_inventory,
            actual.particles.species_mass_inventory,
        )
    )
    np.testing.assert_allclose(
        inventories,
        expected.particles.species_mass_inventory,
        rtol=3e-13,
        atol=0,
    )
    np.testing.assert_allclose(
        actual.gas.concentration, expected.gas.concentration, rtol=3e-13, atol=0
    )
    initial = np.column_stack(
        (
            source.particles.water_mass_inventory,
            source.particles.species_mass_inventory,
        )
    )
    if closed:
        transferred = (source.gas.concentration - actual.gas.concentration)[
            :, [1, 2]
        ] * source.particles.volume[:, None]
        np.testing.assert_allclose(
            inventories - initial, transferred, rtol=1e-7, atol=1e-22
        )
    else:
        np.testing.assert_array_equal(
            source.gas.concentration, actual.gas.concentration
        )
    assert actual.particles.boxes[0].clock == stop
    assert source.particles.boxes[0].clock == 0


def test_rejected_statistical_trial_preserves_accepted_state():
    """A failed internal stage must not advance clocks, shape, RNG or gas."""
    process, source, _ = _make_case()
    owner = CondensationODE(
        source,
        process.condensation_strategy,
        first_step=100,
        max_step=100,
        max_trials=1,
        time=4,
    )
    initial = owner.snapshot()
    with pytest.raises(RuntimeError):
        owner.step(104)
    actual = owner.snapshot()
    assert owner.time == 4
    assert owner.solver.statistics.rejected == 1
    assert actual.particles.boxes[0].clock == 0
    for field in initial.particles.boxes[0].packet:
        np.testing.assert_array_equal(
            actual.particles.boxes[0].packet[field],
            initial.particles.boxes[0].packet[field],
        )
    np.testing.assert_array_equal(
        actual.particles.boxes[0].rng, initial.particles.boxes[0].rng
    )
    np.testing.assert_array_equal(
        actual.gas.concentration, initial.gas.concentration
    )


def test_statistical_box_rejects_finite_step_latent_heat_strategy():
    """The adaptive isothermal contract rejects finite-step latent heating."""
    process, source, _ = _make_case(CondensationLatentHeat)
    with pytest.raises(TypeError, match="isothermal"):
        CondensationODE(source, process.condensation_strategy)


def test_statistical_restart_preserves_shape_and_clock(tmp_path):
    """Disk restart must retain controller coordinates and original clock offset."""
    process, source, _ = _make_case(compressed=True)
    source.particles.boxes[0].clock = 18
    owner = CondensationODE(
        source,
        process.condensation_strategy,
        method="ros3",
        time=5,
        statistical_flank_intervals=3,
    )
    run_until(owner, 5.000001)
    saved = checkpoint_condensation(owner)
    path = tmp_path / "statistical.pcr"
    save_cpu_checkpoint(saved, path)
    resumed = resume_condensation(
        load_cpu_checkpoint(path), process.condensation_strategy
    )
    stop = 5.0000025
    for simulation in (owner, resumed):
        run_until(simulation, stop)
    np.testing.assert_array_equal(resumed.solver.state, owner.solver.state)
    assert resumed.solver.statistics == owner.solver.statistics
    actual, expected = resumed.snapshot(), owner.snapshot()
    assert actual.particles.boxes[0].clock == 18 + (stop - 5)
    for field in expected.particles.boxes[0].packet:
        np.testing.assert_array_equal(
            actual.particles.boxes[0].packet[field],
            expected.particles.boxes[0].packet[field],
        )
    np.testing.assert_array_equal(
        actual.gas.concentration, expected.gas.concentration
    )
    native_base, template, origin = saved.base
    future = replace(saved, base=(native_base, template, saved.time + 1))
    with pytest.raises(ValueError, match="layout origin"):
        resume_condensation(future, process.condensation_strategy)
    extra_coordinate = replace(
        saved,
        state=np.append(saved.state, 0.0),
        rtol=np.append(saved.rtol, saved.rtol[-1]),
        atol=np.append(saved.atol, saved.atol[-1]),
    )
    with pytest.raises(ValueError, match="adaptive coordinates"):
        resume_condensation(extra_coordinate, process.condensation_strategy)
    invalid_state = saved.state.copy()
    # This box maps both wet materials; its first two coordinates are one node.
    invalid_state[:2] = 0
    with pytest.raises(ValueError, match="physical domain"):
        resume_condensation(
            replace(saved, state=invalid_state), process.condensation_strategy
        )
    mismatched = native_base[0].copy()
    mismatched.masses[0, 0, 0] *= 1.02
    corrupt = replace(
        saved, base=((mismatched, *native_base[1:]), template, origin)
    )
    with pytest.raises(ValueError, match="initial|layout"):
        resume_condensation(corrupt, process.condensation_strategy)


def _dry_diameter_width(particles):
    """Return the 20th-to-80th percentile dry-diameter width in nanometers."""
    total = particles.population.sum()

    def percentile(probability):
        """Locate one diameter percentile by inverting the continuous number CDF."""

        def residual(diameter):
            """Return the signed represented count error at a trial diameter in nm."""
            count = particles.get_distributions(0, [diameter * 1e-9], [1])[
                "number"
            ][0]
            return count / total - probability

        return brentq(residual, 1, 1e4)

    return percentile(0.8) - percentile(0.2)


def test_flank_refinement_converges_in_mass_and_size_spread():
    """Refine the statistical quadrature against independently sampled exact quantiles."""
    process, source, _ = _make_case(pairs=((2, 0),))
    source.particles = _one_flank()
    population = 1e9
    source.particles.boxes[0].weight[:] = population
    source.gas.concentration[0, 2] = 4e-5
    # For a triangular flank with normalized density 2t, t = sqrt(rank).
    rank = np.linspace(0, 1, 401)
    position = np.sqrt(rank)
    masses = np.column_stack((1 + 7 * position, 0.06 + 0.06 * position)) * 1e-18
    counts = np.full(rank.size, population / (rank.size - 1))
    counts[[0, -1]] *= 0.5
    resolved = Aerosol(
        particles=ParticleData(
            masses=masses[None],
            population=counts[None],
            density=np.array([1500.0, 1000.0]),
            volume=np.ones(1),
            charge=np.ones((1, len(rank))),
            distribution_type="particle_resolved",
        ),
        gas=source.gas.copy(),
        environment=source.environment.copy(),
    )
    options = dict(
        rtol=1e-7, particle_atol=1e-29, gas_atol=1e-16, max_step=0.01
    )
    strategy = process.condensation_strategy
    reference = run_until(
        CondensationODE(resolved, strategy, **options), 0.05
    ).snapshot()
    dry_mass = reference.particles.masses[0, :, 0]
    diameter = 1e9 * np.cbrt(6 * dry_mass / (np.pi * 1500))
    reference_width = diameter[320] - diameter[80]
    reference_mass = np.dot(dry_mass, counts)
    errors = []
    for intervals in (1, 4, 16):
        owner = CondensationODE(
            source, strategy, statistical_flank_intervals=intervals, **options
        )
        result = run_until(owner, 0.05).snapshot().particles
        errors.append(
            (
                abs(result.species_mass_inventory[0, 0] / reference_mass - 1),
                abs(_dry_diameter_width(result) / reference_width - 1),
            )
        )
    assert (np.diff(errors, axis=0) < 0).all()
    assert max(errors[-1]) < 1e-3
