"""Complete evaporation cannot leave prescribed populations without material."""

import numpy as np
import numpy.testing as npt
import pytest
from particula import Aerosol, citations, dynamics, gas, particles
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.dynamics.condensation.tests.condensation_cpu_modes_test import (
    _multivapor_fixture,
)
from particula.dynamics.condensation.tests.species_mapping_test import (
    make_state,
    native_strategy,
    snapshot,
)
from particula.util.constants import GAS_CONSTANT

T, P = 298.15, 101325.0
MODES = ("reference", "optimized", "mixed_precision")


def _check_wall_step(p):
    """Apply a real wall sink to the last accepted bin masses."""
    wall = dynamics.RectangularWallLossStrategy(
        wall_eddy_diffusivity=5e-3,
        chamber_dimensions=(1.0, 1.0, 0.2),
        distribution_type=p.distribution_type,
    )
    rate = wall.rate(p, T, P)
    assert np.all(rate[p.population[0] > 0] < 0)
    expected = p.population[0] + rate * p.volume[0] * 1e-3
    masses, charge = p.masses.copy(), p.charge.copy()
    wall.step(p, T, P, 1e-3)
    npt.assert_allclose(p.population[0], expected, rtol=2e-15, atol=0)
    npt.assert_array_equal(p.masses, masses)
    npt.assert_array_equal(p.charge, charge)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
@pytest.mark.parametrize("dt,step", [(0.25, 1), (0.0025, 2), (0.00025, 17)])
def test_pure_bins_stop_before_complete_evaporation(mode, kind, dt, step):
    """At 1.6 Pa a pure droplet with flat saturation 2 Pa can only shrink."""
    p = particles.create_lognormal_binned_particle_data(
        distribution_type=kind,
        radius_bins=np.array([25, 50, 150, 500, 900]) * 1e-9,
        mode=200e-9,
        geometric_standard_deviation=1.8,
        number_concentration=1e8,
        density=1200.0,
        charge=2.0,
        volume=0.5,
    )
    vapor = gas.GasData(
        ["SVOC"], [0.15], [[1.6 * 0.15 / (GAS_CONSTANT * T)]], [True]
    )
    state = Aerosol(
        particles=p, gas=vapor, environment=gas.EnvironmentData([T], [P], [[1]])
    )
    process = dynamics.MassCondensation(
        dynamics.CondensationIsothermal(
            molar_mass=0.15,
            diffusion_coefficient=8e-6,
            update_gases=False,
            activity_strategy=particles.ActivityIdealMass(),
            surface_strategy=particles.SurfaceStrategyVolume(
                density=1200.0, surface_tension=0.08
            ),
            vapor_pressure_strategy=gas.ConstantVaporPressureStrategy(2.0),
            species_map=CondensationSpeciesMap(("SVOC",), ((0, 0),)),
        ),
        algorithm_mode=mode,
    )
    initial = p.population.copy(), vapor.concentration.copy()
    for _ in range(step - 1):
        old = p.masses.copy()
        process.execute(state, dt)
        assert np.all((0 < p.masses) & (p.masses < old))
    npt.assert_array_equal(p.population, initial[0])
    npt.assert_array_equal(p.charge, 2)
    npt.assert_array_equal(vapor.concentration, initial[1])
    before = snapshot(p, vapor)
    with (
        citations.collect() as run,
        pytest.raises(ValueError, match="occupied bin"),
    ):
        process.execute(state, dt)
    assert not run.cite().snapshots()
    assert snapshot(p, vapor) == before
    assert np.all(process.rate(state) < 0)
    _check_wall_step(p)

    # A saved state from before this guard must not seed a new droplet.
    p.masses[0, 0, 0] = 0
    depleted = snapshot(p, vapor)
    with pytest.raises(ValueError, match="occupied bin"):
        process.rate(state)
    with pytest.raises(ValueError, match="occupied bin"):
        process.execute(state, dt)
    assert snapshot(p, vapor) == depleted


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
def test_volatile_loss_requires_a_surviving_core(mode, kind):
    """Only the occupied bins exchange mass, including on a nonuniform PDF."""
    p, vapor, mapping = make_state(kind, volume=4.0)
    p.charge[:] = [-2, 0, 3]
    p.population[0, 1] = 0
    p.masses[0, 1] = 0
    if kind == "continuous_pdf":
        p.population *= 1e9
    vapor.concentration[0, 1:] = 0
    state = Aerosol(
        particles=p,
        gas=vapor,
        environment=gas.EnvironmentData([T], [P], [[0] * 3]),
    )
    law = native_strategy(
        dynamics.CondensationIsothermalStaggered,
        vapor,
        mapping,
        theta_mode="half",
        num_batches=2,
        shuffle_each_step=False,
    )
    process = dynamics.MassCondensation(law, algorithm_mode=mode)
    before = snapshot(p, vapor)
    with pytest.raises(ValueError, match="occupied bin"):
        process.execute(state, 1e6)
    assert snapshot(p, vapor) == before

    # Keep material 1 as an unmapped core, then lose all of material 0.
    law.species_map = CondensationSpeciesMap(mapping.gas_names, ((2, 0),))
    population, charge = p.population.copy(), p.charge.copy()
    cores = p.masses[..., 1].copy()
    inventory = p.masses[0, :, 0] * population[0]
    released = (
        inventory.sum()
        if kind == "discrete"
        else np.trapezoid(inventory, p.radius_grid)
    )
    process.execute(state, 1e6)
    npt.assert_array_equal(p.masses[..., 0], 0)
    npt.assert_array_equal(p.masses[..., 1], cores)
    npt.assert_array_equal(p.population, population)
    npt.assert_array_equal(p.charge, charge)
    npt.assert_allclose(
        vapor.concentration[0, 2] * 4, released, rtol=1e-14, atol=0
    )
    npt.assert_array_equal(vapor.concentration[0, :2], [9e-9, 0])
    _check_wall_step(p)


@pytest.mark.parametrize("mode", MODES)
def test_last_box_rejects_whole_substep(mode):
    """The shared transport plan must also check boxes after the first."""
    state, law = _multivapor_fixture(
        boxes=4, slots=3, n_mat=2, n_vol=2, latent=True
    )
    p = state.particles
    p.distribution_type = "discrete"
    state.gas.concentration[-1] = 0
    process = dynamics.MassCondensation(law, algorithm_mode=mode)
    process.execute(state, 1e-6)
    energy = process.last_latent_heat_energy.copy()
    before = snapshot(p, state.gas)
    with pytest.raises(ValueError, match="occupied bin"):
        process.execute(state, 1e6)
    assert snapshot(p, state.gas) == before
    npt.assert_array_equal(process.last_latent_heat_energy, energy)

    p.masses[-1, 0] = 0
    before = snapshot(p, state.gas)
    with pytest.raises(ValueError, match="occupied bin"):
        process.rate(state)
    with pytest.raises(ValueError, match="occupied bin"):
        process.execute(state, 1e-6)
    assert snapshot(p, state.gas) == before


@pytest.mark.parametrize("adaptive", [False, True])
def test_gpu_planning_does_not_apply_fixed_cpu_depletion_policy(adaptive):
    """Re-preparing a GPU session must retain its own admission rules."""
    from particula.execution._adaptive_condensation_plan import (
        plan_adaptive_condensation,
    )
    from particula.execution.prepared_processes import _plan_process
    from particula.recipes.tests.isothermal_test import (
        _direct_runnable,
        water_box,
    )

    state = water_box(ratio=0.98)
    process = _direct_runnable()

    def plan():
        if adaptive:
            return plan_adaptive_condensation(
                process.condensation_strategy, state
            )
        return _plan_process(process, state)

    initial = plan()
    assert state.particles.population[0, 0] > 0
    state.particles.masses[0, 0, 0] = 0
    assert plan() == initial
    with pytest.raises(ValueError, match="occupied bin"):
        process.rate(state)
