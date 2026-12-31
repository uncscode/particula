"""Conservation and composition checks for statistical chemistry."""

from dataclasses import replace

import numpy as np
import pytest
from particula.dynamics import CondensationIsothermal, MassCondensation
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.dynamics.chemistry.statistical import StatisticalChemistry
from particula.dynamics.chemistry.tests.process_test import state_and_process
from particula.dynamics.chemistry.tests.resolved_test import (
    experiment,
    reference,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.particles import (
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles.tests.statistical_capability_matrix_test import (
    _make_condensation_strategy,
    _make_statistical_aerosol,
)


def _fit(state, resolved, columns, capacity=2):
    """Fit the four-material reaction fixture and bind its original lanes."""
    state.particles = StatisticalParticleData.from_resolved(
        state.particles,
        species=("core", "product", "material2", "material3"),
        capacity=capacity,
        buffer_capacity=0,
        attempts=0,
    )
    binding = resolved.bound.mechanism.bind_statistical(state, columns)
    return StatisticalChemistry(binding, resolved.solver)


@pytest.mark.parametrize("case", ["uptake", "bulk"])
def test_singleton_reference(case):
    """Check finite gas and per-box stoichiometry against independent solutions."""
    state, resolved, columns = experiment(case)
    state.particles.volume[:] = [0.5, 2.0]
    state.particles.charge[:, :2] = [-2, 3]
    expected_gas, expected_mass = reference(state, case, 1.5)
    process = _fit(state, resolved, columns)
    particles = state.particles
    before = (
        particles.species_mass_inventory.sum(1)
        + state.gas.concentration.sum(1) * particles.volume
    )
    counts = particles.population.copy()
    charge = particles.charge_inventory.copy()
    assert process.execute(state, 1.5, sub_steps=2) is state
    np.testing.assert_allclose(
        state.gas.concentration, expected_gas, rtol=5e-8, atol=1e-16
    )
    np.testing.assert_allclose(
        particles.species_mass_inventory,
        (expected_mass[:, :2] * counts[:, :, None]).sum(axis=1),
        rtol=4e-8,
        atol=1e-28,
    )
    np.testing.assert_allclose(
        particles.species_mass_inventory.sum(1)
        + state.gas.concentration.sum(1) * particles.volume,
        before,
        rtol=1e-12,
        atol=0,
    )
    np.testing.assert_array_equal(particles.population, counts)
    np.testing.assert_array_equal(particles.charge_inventory, charge)
    assert all(box.clock == 1.5 for box in particles.boxes)


def _get_mixed_bulk():
    """Fit a varying reactant split with constant mass and density."""
    state, resolved, columns = experiment("bulk", equal=True)
    particles = state.particles
    fraction = np.linspace(0.05, 0.95, 144)
    mixture = np.column_stack(
        (
            np.ones_like(fraction),
            np.zeros_like(fraction),
            fraction,
            1 - fraction,
        )
    )
    particles.masses = np.tile(mixture, (2, 1, 1)) * 1e-18
    particles.population = np.full((2, len(fraction)), 1e6)
    particles.charge = np.zeros_like(particles.population)
    return state, _fit(state, resolved, columns)


def _get_particle_growth(state, intervals=1):
    """Map the first gas to inert core without altering reactant masses."""
    from particula.particles.activity_strategies import ActivityIdealMolar

    strategy = _make_condensation_strategy(CondensationIsothermal)
    strategy.molar_mass = state.gas.molar_mass.copy()
    strategy.activity_strategy = ActivityIdealMolar(
        np.array([0.02, 0.03, 0.02, 0.01, 0.018])
    )
    strategy.species_map = CondensationSpeciesMap(
        tuple(state.gas.name), ((0, 0),)
    )
    return MassCondensation(strategy, statistical_flank_intervals=intervals)


@pytest.mark.parametrize("detach", [False, True])
def test_nonlinear_mixing_retains_reactant_covariance(detach):
    """A+B production depends on mean A times B within each member."""
    state, process = _get_mixed_bulk()
    _, nodes = StatisticalCondensationLayout.from_particles(
        state.particles, quadrature="rank"
    )

    # Equal density keeps volume constant. Evaluate the initial bimolecular
    # extent independently before the first small interval.
    def initial_rate(members):
        """Evaluate product formation in kg/s from the member inventories."""
        volume = members.masses[0].sum(1) / 1000
        moles_a = members.masses[0, :, 3] / 0.01
        moles_b = members.masses[0, :, 2] / 0.02
        rate = 0.0006 * np.exp(-200 / (8.31446261815324 * 298))
        return (
            0.03
            * rate
            * np.sum(members.population[0] * moles_a * moles_b / volume)
        )

    product_rate = initial_rate(nodes)
    _, averaged = StatisticalCondensationLayout.from_particles(
        state.particles, quadrature="subgroup"
    )
    assert initial_rate(averaged) > 1.001 * product_rate
    if detach:
        session = StatisticalParticleTransport.from_populations(state.particles)
        detached = session.to_statistical_particles(0)
        state.particles = replace(
            state.particles, boxes=(detached.boxes[0], state.particles.boxes[1])
        )
    duration = 1e-8
    process.execute(state, duration)
    np.testing.assert_allclose(
        state.particles.species_mass_inventory[0, 1] / duration,
        product_rate,
        rtol=5e-7,
        atol=0,
    )


def test_metadata_and_failure_are_atomic():
    """A changed registry or exhausted solver cannot publish a partial step."""
    state, resolved, columns = experiment("uptake")
    process = _fit(state, resolved, columns)
    initial = state.particles.boxes
    gas = state.gas.concentration.copy()
    process.execute(state, time_step=0)
    assert state.particles.boxes is initial
    with pytest.raises(ValueError, match="RK23"):
        StatisticalChemistry(process.bound, ChemistrySolver(method="ros3"))
    limited = StatisticalChemistry(
        process.bound, replace(resolved.solver, max_trials=1)
    )
    with pytest.raises(RuntimeError, match="trial"):
        limited.execute(state, 1)
    assert state.particles.boxes is initial
    np.testing.assert_array_equal(state.gas.concentration, gas)
    state.particles.species = state.particles.species[::-1]
    with pytest.raises(ValueError, match="rebind"):
        process.execute(state, 1)
    np.testing.assert_array_equal(state.gas.concentration, gas)


@pytest.mark.parametrize("method", ["rk23", "ros3"])
def test_gas_only_preserves_the_fitted_population(method):
    """Gas kinetics need no particle quadrature or packet mutation."""
    state, process = state_and_process("arrhenius", method)
    control, _ = state_and_process("arrhenius", method)
    state.particles = StatisticalParticleData.from_resolved(
        state.particles, species=("core",), capacity=1
    )
    boxes = state.particles.boxes
    process.execute(state, 0.1, sub_steps=2)
    process.execute(control, 0.1, sub_steps=2)
    np.testing.assert_array_equal(
        state.gas.concentration, control.gas.concentration
    )
    assert state.particles.boxes is boxes


def _get_gas_growth():
    """Bind a precursor reaction and a single condensable product."""
    state = _make_statistical_aerosol()
    state.gas.molar_mass[1] = state.gas.molar_mass[0]
    state.gas.name[1] = "precursor"
    mechanism = ReactionMechanism(
        {
            "version": 1,
            "basis": "mol/m^3-air",
            "species": {"gas:organic": {}, "gas:precursor": {}},
            "reactions": [
                {
                    "id": "convert",
                    "reactants": {"gas:precursor": 1},
                    "products": {"gas:organic": 1},
                    "rate": {"type": "constant", "k": 0.5, "units": "1/s"},
                }
            ],
        }
    )
    chemistry = GasChemistry(mechanism.bind(state.gas))

    strategy = _make_condensation_strategy(CondensationIsothermal)
    strategy.molar_mass = state.gas.molar_mass.copy()
    strategy.species_map = CondensationSpeciesMap(
        tuple(state.gas.name), ((0, 0),)
    )
    growth = MassCondensation(
        strategy,
        statistical_water_index=1,
    )
    return state, chemistry, growth


def test_gas_chemistry_then_growth():
    """Sequential condensation consumes the accepted gas concentration."""
    state, chemistry, growth = _get_gas_growth()
    initial = state.particles.species_mass_inventory.copy()
    gas = state.gas.concentration.copy()
    (chemistry | growth).execute(state, 0.01)
    assert state.particles.species_mass_inventory[0, 0] > initial[0, 0]
    np.testing.assert_allclose(
        state.particles.species_mass_inventory[0, 0]
        + state.gas.concentration[0, 0] * state.particles.volume[0],
        initial[0, 0]
        + (gas[0, 0] - gas[0, 1] * np.expm1(-0.005))
        * state.particles.volume[0],
        rtol=1e-8,
        atol=0,
    )


def test_reversible_kinetics_approach_equilibrium():
    """A reversible first-order pair approaches its analytic partition."""
    state, resolved, columns = experiment("bulk")
    _fit(state, resolved, columns)
    mechanism = ReactionMechanism(
        {
            "version": 2,
            "basis": "mol/m^3-phase",
            "species": {
                "particle:A": {"molar_mass_kg_per_mol": 0.01},
                "particle:B": {"molar_mass_kg_per_mol": 0.01},
            },
            "reactions": [
                {
                    "id": name,
                    "reactants": {source: 1},
                    "products": {target: 1},
                    "rate": {"type": "constant", "k": rate, "units": "1/s"},
                }
                for name, source, target, rate in [
                    ("forward", "particle:A", "particle:B", 2.0),
                    ("reverse", "particle:B", "particle:A", 1.0),
                ]
            ],
        }
    )
    bound = mechanism.bind_statistical(
        state, {"particle:A": 3, "particle:B": 1}
    )
    initial = state.particles.species_mass_inventory[:, 3].copy()
    duration = 6.0
    StatisticalChemistry(bound, resolved.solver).execute(state, duration)
    final = state.particles.species_mass_inventory
    np.testing.assert_allclose(
        final[:, 1],
        -initial * (2 / 3) * np.expm1(-3 * duration),
        rtol=1e-8,
        atol=0,
    )
    np.testing.assert_allclose(
        final[:, 1] + final[:, 3], initial, rtol=1e-12, atol=0
    )


def test_unrepresentable_second_box_time_is_atomic():
    """A late clock failure must discard uptake in both boxes."""
    state, resolved, columns = experiment("uptake")
    process = _fit(state, resolved, columns)
    boxes = state.particles.boxes
    boxes[1].clock = 1e25
    gas = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="clock"):
        process.execute(state, 0.1)
    np.testing.assert_array_equal(state.gas.concentration, gas)
    assert state.particles.boxes is boxes
    assert boxes[0].clock == 0


def test_inert_water_contributes_to_bulk_dilution():
    """Moving the inert water column to the last lane preserves wet volume."""
    state, resolved, _ = experiment("bulk")
    _, expected = reference(state, "bulk", 0.5)
    inventory = (expected * state.particles.population[:, :, None]).sum(1)
    state.particles = StatisticalParticleData.from_resolved(
        state.particles, species=("C", "B", "A"), water_index=0, capacity=2
    )
    bound = resolved.bound.mechanism.bind_statistical(
        state, {"particle:C": 0, "particle:B": 1, "particle:A": 2}
    )
    StatisticalChemistry(bound, resolved.solver).execute(state, 0.5)
    np.testing.assert_allclose(
        state.particles.species_mass_inventory,
        inventory[:, 1:],
        rtol=4e-8,
        atol=0,
    )
    np.testing.assert_allclose(
        state.particles.water_mass_inventory,
        inventory[:, 0],
        rtol=1e-14,
        atol=0,
    )


def test_empty_box_cannot_consume_gas():
    """Padding in an empty box must not draw from either gas reservoir."""
    state, resolved, columns = experiment("uptake")
    state.particles.masses[0] = 0
    state.particles.population[0] = 0
    gas = state.gas.concentration.copy()
    process = _fit(state, resolved, columns)
    process.execute(state, 0.1)
    np.testing.assert_array_equal(state.gas.concentration[0], gas[0])
    np.testing.assert_array_equal(state.particles.species_mass_inventory[0], 0)
    assert state.gas.concentration[1, 1] < gas[1, 1]
