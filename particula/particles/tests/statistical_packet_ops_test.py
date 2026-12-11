"""Regression tests for unified v3/v4 packet dispatch and F04 invariants."""

import numpy as np
import pytest
from particula.aerosol import Aerosol
from particula.dynamics.condensation.condensation_strategies import (
    CondensationIsothermal,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.execution.condensation_ode import CondensationODE
from particula.gas import (
    ConstantVaporPressureStrategy,
    EnvironmentData,
    GasData,
)
from particula.particles import (
    ParticleData,
    StatisticalParticleBox,
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles._statistical import packet_ops
from particula.particles._statistical.condensation_shape import (
    _get_shape_packet,
)
from particula.particles.activity_strategies import ActivityIdealMass
from particula.particles.surface_strategies import SurfaceStrategyVolume


def _make_flank_population(*, dry=1.0, water=0.2, weight=1.0, charge=2):
    """Build a single-flank v4 statistical population with configurable state."""
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.array([0]),
        np.array([charge]),
        np.array([0]),
        np.array([[[dry, water], [4.0 * dry, 2.0 * water]]]) * 1e-18,
        np.array([[1 / 3, 2 / 3]]),
        np.array([12]),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=np.array([weight]))
    return StatisticalParticleData((box,), ("organic",), np.array([1.0]), 4, 2)


def test_packet_kind_dispatch_for_v3_exact_v3_fitted_and_v4_shape():
    """Verify packet_ops classifies and summarizes all three packet forms."""
    rng = np.random.default_rng(11)
    # v3 exact singleton
    exact_resolved = ParticleData(
        masses=np.array([[[1e-18, 2e-18, 0.5e-18], [3e-18, 1e-18, 0.2e-18]]]),
        population=np.array([[2.5, 1.25]]),
        charge=np.array([[1.0, -1.0]]),
        density=np.array([1400.0, 1700.0, 1000.0]),
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )
    exact = StatisticalParticleData.from_resolved(
        exact_resolved,
        species=("organic", "sulfate"),
        water_index=2,
        capacity=4,
    )
    assert packet_ops.get_packet_kind(exact.boxes[0].packet) == "exact"
    assert packet_ops.get_active_counts(exact.boxes[0].packet) == (2, 2)
    assert exact.population[0, :2].tolist() == pytest.approx([2.5, 1.25])

    # v3 fitted
    n_members = 40
    masses = np.column_stack(
        (
            rng.lognormal(-41.0, 0.3, n_members),
            rng.lognormal(-41.2, 0.3, n_members),
            rng.lognormal(-42.0, 0.2, n_members),
        )
    )
    fitted_resolved = ParticleData(
        masses=masses[None],
        population=np.full((1, n_members), 3.5),
        charge=np.zeros((1, n_members)),
        density=np.array([1400.0, 1700.0, 1000.0]),
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )
    fitted = StatisticalParticleData.from_resolved(
        fitted_resolved,
        species=("organic", "sulfate"),
        water_index=2,
        capacity=8,
    )
    assert packet_ops.get_packet_kind(fitted.boxes[0].packet) == "fitted"
    assert fitted.population.sum() == pytest.approx(n_members * 3.5)

    # v4 shape
    v4 = _make_flank_population(weight=0.75)
    assert packet_ops.get_packet_kind(v4.boxes[0].packet) == "shape"
    assert packet_ops.get_active_counts(v4.boxes[0].packet) == (1, 1)
    assert v4.population.sum() == pytest.approx(0.75)


def test_dry_free_water_only_survivor_across_diagnostics_transport_and_layout():
    """A dry-free, water-only row remains valid through diagnostics and transport."""
    fit = _make_flank_population(dry=1.0, water=0.5, weight=2.25, charge=-1)
    layout, nodes = StatisticalCondensationLayout.from_particles(fit)
    # Remove all dry mass while keeping positive liquid water on every node.
    nodes.masses[:, :, 0] = 0.0
    water_only = layout.restore(nodes, 1.0)

    water_only.validate_representation()
    assert water_only.population.sum() == pytest.approx(2.25)
    assert water_only.species_mass_inventory[0, 0] == 0.0
    assert water_only.water_mass_inventory[0] == pytest.approx(
        fit.water_mass_inventory[0]
    )
    assert water_only.charge_inventory[0] == pytest.approx(-2.25)
    assert np.isnan(water_only.get_mass_weighted_diameter()[0])

    # Distributions and diagnostic materialization succeed cleanly.
    cdfs = water_only.get_distributions(0, [0.0, 1e-6], [0.0, 1.0])
    np.testing.assert_allclose(cdfs["number"], [2.25, 2.25])
    np.testing.assert_allclose(cdfs["dry_mass"], [0.0, 0.0])
    draw = water_only.materialize(0, seed=5)
    assert draw.population.sum() == pytest.approx(2.25)
    assert draw.masses[0, :, 0].sum() == 0.0
    assert (draw.masses[0, :, 1] * draw.population[0]).sum() == pytest.approx(
        water_only.water_mass_inventory[0]
    )

    # Transport and re-binding into condensation layout preserve water-only rows.
    transport = StatisticalParticleTransport.from_populations(water_only)
    detached = transport.to_statistical_particles(0)
    assert detached.population.sum() == pytest.approx(2.25)
    assert detached.water_mass_inventory[0] == pytest.approx(
        water_only.water_mass_inventory[0]
    )
    layout2, nodes2 = StatisticalCondensationLayout.from_particles(detached)
    restored2 = layout2.restore(nodes2, 0.5)
    assert restored2.water_mass_inventory[0] == pytest.approx(
        water_only.water_mass_inventory[0]
    )


def test_complete_retirement_produces_valid_empty_box_and_adaptive_disallows():
    """Fixed-step retirement yields a valid empty v4 box; adaptive rejects it."""
    fit = _make_flank_population(dry=1.0, water=0.2, weight=1.5, charge=1)
    layout, nodes = StatisticalCondensationLayout.from_particles(fit)
    nodes.masses[:] = 0.0
    nodes.population[:] = 0.0
    nodes.charge[:] = 0.0

    # Adaptive restore forbids retirement.
    with pytest.raises(ValueError, match="does not allow endpoint retirement"):
        layout.restore(nodes, 1.0, allow_retirement=False)

    # Fixed-step restore retires all flanks, subgroups and rows cleanly.
    empty = layout.restore(nodes, 1.0, allow_retirement=True)
    empty.validate_representation()
    assert empty.population.sum() == 0.0
    assert empty.species_mass_inventory[0, 0] == 0.0
    assert empty.water_mass_inventory[0] == 0.0
    assert empty.charge_inventory[0] == 0.0
    assert np.isnan(empty.get_mass_weighted_diameter()[0])
    assert packet_ops.get_active_counts(empty.boxes[0].packet) == (0, 0)
    draw = empty.materialize(0, seed=3)
    assert draw.n_particles == 0
    cdfs = empty.get_distributions(0, [0.0, 1e-6], [0.0, 1.0])
    np.testing.assert_array_equal(cdfs["number"], [0.0, 0.0])

    # Re-binding an already-empty v4 box works cleanly.
    rebound_layout, rebound_nodes = (
        StatisticalCondensationLayout.from_particles(empty)
    )
    assert rebound_nodes.population.sum() == 0.0
    assert rebound_layout.restore(rebound_nodes, 0.5).population.sum() == 0.0


def test_fractional_multiplicities_through_transport_and_condensation():
    """Fractional weights from transport enter condensation with exact closure."""
    left = _make_flank_population(dry=1.0, water=0.1, weight=1 / 3, charge=1)
    right = _make_flank_population(dry=2.0, water=0.2, weight=5 / 7, charge=-1)
    pair = StatisticalParticleTransport.from_populations(left, right)
    pair.exchange(0, 0.37)
    received = pair.to_statistical_particles(1)
    expected_number = (5 / 7) + 0.37 * (1 / 3)
    assert received.population.sum() == pytest.approx(
        expected_number, rel=1e-14
    )
    layout, nodes = StatisticalCondensationLayout.from_particles(received)
    assert nodes.population.sum() == pytest.approx(expected_number, rel=1e-14)
    live = nodes.population > 0
    nodes.masses[live, 0] += 1e-19
    evolved = layout.restore(nodes, 1.0)
    assert evolved.population.sum() == pytest.approx(expected_number, rel=1e-14)


def test_subnormal_and_underflowing_multiplicities_are_rejected():
    """Subnormal weights, endpoint counts or products fail validation."""
    subnormal = packet_ops.MIN_POSITIVE_COUNT / 16.0
    fit = _make_flank_population(weight=1.0)
    fit.boxes[0].weight[0] = subnormal
    with pytest.raises(ValueError, match="invalid row weights"):
        fit.validate_representation()

    # Valid weight and valid node_count individually, but product underflows.
    near_floor = np.sqrt(packet_ops.MIN_POSITIVE_COUNT) * 0.5
    fit_underflow = _make_flank_population(weight=near_floor)
    fit_underflow.boxes[0].packet["node_count"] = np.array(
        [[near_floor / 3, 2 * near_floor / 3]]
    )
    fit_underflow.boxes[0].packet = _get_shape_packet(
        fit_underflow.boxes[0].packet["registry"],
        fit_underflow.boxes[0].packet["rho"],
        fit_underflow.boxes[0].packet["row"],
        fit_underflow.boxes[0].packet["charge"],
        fit_underflow.boxes[0].packet["edge_group"],
        fit_underflow.boxes[0].packet["node_mass"],
        np.array([[near_floor / 3, 2 * near_floor / 3]]),
        fit_underflow.boxes[0].packet["draws"],
    )
    with pytest.raises(ValueError, match="underflow"):
        fit_underflow.validate_representation()

    # Transport exchange rejects transfers whose endpoint multiplicities would
    # underflow MIN_POSITIVE_COUNT (preserving atomic rejection before commit).
    tiny = _make_flank_population(weight=packet_ops.MIN_POSITIVE_COUNT * 4.0)
    other = _make_flank_population(weight=1.0)
    pair = StatisticalParticleTransport.from_populations(tiny, other)
    weights_before = pair._weights.copy()
    with pytest.raises(OverflowError, match="float64 multiplicity resolution"):
        pair.exchange(0, 0.5)
    np.testing.assert_array_equal(pair._weights, weights_before)
    # Both untouched parcels still convert cleanly back to statistical particles.
    pair.to_statistical_particles(0).validate_representation()
    pair.to_statistical_particles(1).validate_representation()


@pytest.mark.parametrize(
    "case",
    [
        "active_zero_mass",
        "retired_nonzero_mass",
        "retired_nonzero_charge",
        "subnormal_active_count",
        "nonzero_padding",
    ],
)
def test_restore_rejects_partially_zeroed_or_invalid_slots(case):
    """Layout restore rejects malformed or partially zeroed solver slots."""
    box_a = _make_flank_population(dry=1.0, water=0.2).boxes[0]
    box_b = _make_flank_population(dry=2.0, water=0.3).boxes[0]
    # Make box_b have only 1 active node (collapsed point) so padding exists.
    box_b.packet = _get_shape_packet(
        box_b.packet["registry"],
        box_b.packet["rho"],
        box_b.packet["row"],
        box_b.packet["charge"],
        box_b.packet["edge_group"],
        np.array([[[0.0, 0.0], [2e-18, 0.3e-18]]]),
        np.array([[0.0, 1.0]]),
        np.array([1]),
    )
    pop = StatisticalParticleData(
        (box_a, box_b), ("organic",), np.array([1.0, 1.0]), 4, 2
    )
    layout, nodes = StatisticalCondensationLayout.from_particles(pop)
    if case == "active_zero_mass":
        nodes.masses[0, 0] = 0.0
    elif case == "retired_nonzero_mass":
        nodes.population[0, 0] = 0.0
    elif case == "retired_nonzero_charge":
        nodes.population[0, 0] = 0.0
        nodes.masses[0, 0] = 0.0
    elif case == "subnormal_active_count":
        nodes.population[0, 0] = packet_ops.MIN_POSITIVE_COUNT / 8.0
    elif case == "nonzero_padding":
        nodes.masses[1, 1, 0] = 1e-20
    with pytest.raises(ValueError):
        layout.restore(nodes, 1.0)


def test_malformed_v4_version_missing_node_mass_is_rejected():
    """A packet declaring version 4 without node_mass routes to v4 validation."""
    fit = _make_flank_population()
    del fit.boxes[0].packet["node_mass"]
    with pytest.raises(ValueError, match="invalid statistical shape fields"):
        fit.validate_representation()


def test_adaptive_ode_rejects_complete_evaporation_without_retiring_nodes():
    """Adaptive ODE fails cleanly at min_step rather than retiring active nodes."""
    fit = _make_flank_population(dry=1e-2, water=0.0, weight=1.0, charge=0)
    # Build dry-only v4 packet where volatile organic completely evaporates.
    packet = fit.boxes[0].packet
    dry_only_mass = packet["node_mass"].copy()
    dry_only_mass[:, :, 1] = 0.0
    fit.boxes[0].packet = _get_shape_packet(
        packet["registry"],
        packet["rho"],
        packet["row"],
        packet["charge"],
        packet["edge_group"],
        dry_only_mass,
        packet["node_count"],
        packet["draws"],
    )
    gas = GasData(
        name=["organic"],
        molar_mass=np.array([0.2]),
        concentration=np.array([[0.0]]),
        partitioning=np.array([True]),
    )
    env = EnvironmentData(
        temperature=np.array([298.15]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.array([[0.0]]),
    )
    aerosol = Aerosol(particles=fit, gas=gas, environment=env)
    strategy = CondensationIsothermal(
        molar_mass=np.array([0.2]),
        vapor_pressure_strategy=ConstantVaporPressureStrategy(1e3),
        activity_strategy=ActivityIdealMass(),
        surface_strategy=SurfaceStrategyVolume(
            surface_tension=np.array([0.05, 0.072]),
            density=np.array([1500.0, 1000.0]),
        ),
        species_map=CondensationSpeciesMap(
            gas_names=("organic",), gas_to_particle=((0, 0),)
        ),
    )
    ode = CondensationODE(
        aerosol,
        strategy,
        method="rk23",
        min_step=1e-4,
        max_step=1.0,
        max_trials=32,
    )
    with pytest.raises(RuntimeError):
        while ode.time < 10.0:
            ode.step(10.0)
    # Accepted snapshot remains valid with zero retired endpoints.
    snap = ode.snapshot()
    snap.particles.validate_representation()
    assert snap.particles.population.sum() == pytest.approx(1.0)
    assert ode.solver.statistics.domain_rejected > 0
