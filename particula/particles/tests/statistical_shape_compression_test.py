"""Tests for F01 shape-node compression, bounded projection and ROS3 budget."""

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics import CondensationIsothermal, MassCondensation
from particula.dynamics.coagulation.statistical_coagulation import (
    StatisticalCoagulationLayout,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.dynamics.multivapor_parcel import ParcelVapor
from particula.dynamics.statistical_parcel import (
    StatisticalParcelHandoff,
    _bind_parcel_layout,
)
from particula.gas import (
    ConstantVaporPressureStrategy,
    EnvironmentData,
    GasData,
)
from particula.particles import (
    ParticleData,
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles._statistical.condensation_shape import (
    _get_condensation_shape,
    _refine_flanks,
    compress_shape_packet,
)
from particula.particles.activity_strategies import (
    ActivityIdealMass,
    ActivityIdealMolar,
)
from particula.particles.surface_strategies import SurfaceStrategyVolume


def _make_multispecies_plume(*, n_members=2000, capacity=64, seed=19):
    """Build a correlated multi-species dry+water resolved plume and fit."""
    rng = np.random.default_rng(seed)
    diam = rng.lognormal(np.log(120e-9), 0.22, n_members)
    vol = (np.pi / 6.0) * diam**3
    f_org = rng.beta(4.0, 2.5, n_members)
    f_rem = 1.0 - f_org
    f_so4 = f_rem * rng.beta(3.0, 2.0, n_members)
    f_bc = np.maximum(0.0, f_rem - f_so4)
    dens = np.array([1400.0, 1770.0, 1800.0, 1000.0])
    dry_tot = vol * (f_org * 1400.0 + f_so4 * 1770.0 + f_bc * 1800.0)
    masses = np.column_stack(
        [
            dry_tot * f_org,
            dry_tot * f_so4,
            dry_tot * f_bc,
            dry_tot * (0.1 + 0.3 * f_so4),
        ]
    )
    resolved = ParticleData(
        masses=masses[None],
        population=np.full((1, n_members), 1e4),
        charge=rng.integers(-1, 2, size=(1, n_members)).astype(float),
        density=dens,
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )
    fit = StatisticalParticleData.from_resolved(
        resolved,
        species=("organic", "sulfate", "bc"),
        water_index=3,
        capacity=capacity,
        attempts=2,
    )
    return resolved, fit


def test_default_rank_coarsened_shape_reduces_nodes_and_conserves_inventory():
    """Default max_ranks=1 gives <=3 nodes/subgroup with exact inventory."""
    _, fit = _make_multispecies_plume()
    v3_packet = fit.boxes[0].packet
    n_subgroups = len(v3_packet["count"])

    compact = _get_condensation_shape(v3_packet)
    full = _get_condensation_shape(v3_packet, max_ranks=9)

    assert len(compact["edge_group"]) <= 2 * n_subgroups
    assert len(compact["edge_group"]) < len(full["edge_group"]) / 4

    # Check exact conservation of number, dry species, water, and charge.
    compact_pop = fit.copy()
    compact_pop.boxes[0].packet = compact
    compact_pop.validate_representation()
    np.testing.assert_allclose(
        compact_pop.population.sum(), fit.population.sum(), rtol=1e-14
    )
    np.testing.assert_allclose(
        compact_pop.species_mass_inventory,
        fit.species_mass_inventory,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        compact_pop.water_mass_inventory, fit.water_mass_inventory, rtol=1e-13
    )
    np.testing.assert_allclose(
        compact_pop.charge_inventory, fit.charge_inventory, rtol=1e-13
    )


@pytest.mark.parametrize("mode", ["flank", "subgroup", "row"])
def test_compress_shape_packet_caps_growth_and_conserves_exact_inventories(
    mode,
):
    """Compressing a refined v4 packet bounds edges/nodes with exact closure."""
    _, fit = _make_multispecies_plume()
    refined = _refine_flanks(_get_condensation_shape(fit.boxes[0].packet), 8)
    compressed = compress_shape_packet(refined, mode=mode)

    pop = fit.copy()
    pop.boxes[0].packet = compressed
    pop.validate_representation()

    n_subgroups = len(fit.boxes[0].packet["count"])
    n_rows = len(fit.boxes[0].weight)
    if mode == "flank":
        assert len(compressed["edge_group"]) <= 2 * n_subgroups
    elif mode == "subgroup":
        assert len(compressed["edge_group"]) == n_subgroups
    elif mode == "row":
        # At most one node per (row, charge) class.
        assert len(compressed["edge_group"]) <= 3 * n_rows

    np.testing.assert_allclose(
        pop.population.sum(), fit.population.sum(), rtol=1e-13
    )
    np.testing.assert_allclose(
        pop.species_mass_inventory, fit.species_mass_inventory, rtol=1e-13
    )
    np.testing.assert_allclose(
        pop.water_mass_inventory, fit.water_mass_inventory, rtol=1e-13
    )
    np.testing.assert_allclose(
        pop.charge_inventory, fit.charge_inventory, rtol=1e-13
    )


@pytest.mark.parametrize("quadrature", ["flank", "subgroup", "row"])
def test_layout_quadrature_modes_round_trip_bytes_and_condensation(quadrature):
    """Layout serialization and condensation preserve closure in all modes."""
    _, fit = _make_multispecies_plume(n_members=600, capacity=48)
    layout, nodes = StatisticalCondensationLayout.from_particles(
        fit, water_index=3, quadrature=quadrature
    )
    payload = layout.to_bytes()
    restored_layout = StatisticalCondensationLayout.from_bytes(
        payload, nodes, require_initial=True
    )
    assert restored_layout.quadrature == quadrature

    live = nodes.population > 0
    nodes.masses[live, 0] += 1e-19
    evolved = restored_layout.restore(nodes, 1.0)
    evolved.validate_representation()
    expected_gain = (nodes.population[live] * 1e-19).sum()
    np.testing.assert_allclose(
        evolved.species_mass_inventory[0, 0] - fit.species_mass_inventory[0, 0],
        expected_gain,
        rtol=1e-13,
    )


def test_condensation_cdf_and_mass_closure_with_coarsened_nodes():
    """Coarsened subgroup flanks track resolved condensation CDFs closely."""
    resolved, fit = _make_multispecies_plume(n_members=2000, capacity=64)
    gas = GasData(
        name=["organic"],
        concentration=np.array([[1e-7]]),
        molar_mass=np.array([0.15]),
        partitioning=np.array([True]),
    )
    env = EnvironmentData(
        temperature=np.array([295.0]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.ones((1, 1)),
    )
    strat = CondensationIsothermal(
        molar_mass=gas.molar_mass.copy(),
        diffusion_coefficient=np.array([8e-6]),
        accommodation_coefficient=np.array([0.8]),
        activity_strategy=ActivityIdealMolar(
            np.array([0.15, 0.132, 0.012, 0.018])
        ),
        surface_strategy=SurfaceStrategyVolume(
            density=1400.0, surface_tension=0.05
        ),
        vapor_pressure_strategy=ConstantVaporPressureStrategy(np.array([1e-4])),
        species_map=CondensationSpeciesMap(("organic",), ((0, 0),)),
        update_gases=True,
    )
    proc = MassCondensation(strat, statistical_water_index=3)
    res_aero = Aerosol(
        particles=resolved.copy(), gas=gas.copy(), environment=env.copy()
    )
    stat_aero = Aerosol(
        particles=fit.copy(), gas=gas.copy(), environment=env.copy()
    )
    org_before = (
        stat_aero.particles.species_mass_inventory[0, 0]
        + stat_aero.gas.concentration[0, 0] * stat_aero.particles.volume[0]
    )
    proc.execute(res_aero, 2.0, sub_steps=4)
    proc.execute(stat_aero, 2.0, sub_steps=4)
    org_after = (
        stat_aero.particles.species_mass_inventory[0, 0]
        + stat_aero.gas.concentration[0, 0] * stat_aero.particles.volume[0]
    )
    assert abs(org_after - org_before) / org_before <= 1e-11
    np.testing.assert_allclose(
        stat_aero.particles.population.sum(),
        fit.population.sum(),
        rtol=1e-14,
    )

    d_grid = np.geomspace(20e-9, 2e-6, 30)
    f_grid = np.linspace(0.0, 1.0, 21)
    stat_cdfs = stat_aero.particles.get_distributions(0, d_grid, f_grid)
    res_m = res_aero.particles.masses[0, :, :3]
    res_w = res_aero.particles.population[0]
    res_d = np.cbrt(
        (6.0 / np.pi) * (res_m @ (1.0 / res_aero.particles.density[:3]))
    )
    res_num_cdf = np.array([res_w[res_d <= c].sum() for c in d_grid])
    diam_err = np.max(
        np.abs(
            stat_cdfs["number"] / stat_cdfs["number"][-1]
            - res_num_cdf / res_num_cdf[-1]
        )
    )
    assert diam_err < 0.02


def test_detached_ranks_count_toward_pair_and_parcel_budgets():
    """The same row budget can require many more cohorts after detachment."""
    _, fit = _make_multispecies_plume()
    session = StatisticalParticleTransport.from_populations(fit)
    detached = session.to_statistical_particles(0)
    StatisticalCoagulationLayout.from_particles(fit)
    with pytest.raises(OverflowError, match="pair budget"):
        StatisticalCoagulationLayout.from_particles(detached)

    vapors = (
        ParcelVapor("organic", 0, 0.15, 0.73, 298.15, 8.7e5, 7e-6),
        ParcelVapor("water", 3, 0.01801528, 3169.0, 298.15, 2.5e6, 2.11e-5),
    )
    compact, _ = _bind_parcel_layout(fit, vapors, 3, 1, "auto")
    selected, nodes = _bind_parcel_layout(detached, vapors, 3, 1, "auto")
    _, full = _bind_parcel_layout(detached, vapors, 3, 1, "flank")
    assert compact.quadrature == "flank"
    assert selected.quadrature == "subgroup"
    assert nodes.n_particles == len(fit.boxes[0].packet["count"])
    assert full.n_particles > nodes.n_particles
    for population in (nodes, full):
        np.testing.assert_allclose(
            population.population.sum(),
            fit.population.sum(),
            rtol=1e-13,
            atol=0,
        )


def test_rising_parcel_auto_quadrature_stays_below_dense_ros3_cap():
    """512-row 2-vapor rising parcel stays well below the 32 MiB ROS3 cap."""
    rng = np.random.default_rng(123)
    n_members = 4000
    diam = rng.lognormal(np.log(120e-9), 0.4, n_members)
    vol = (np.pi / 6.0) * diam**3
    f_org = rng.beta(3.0, 3.0, n_members)
    f_so4 = 1.0 - f_org
    dry = vol * (f_org * 1400.0 + f_so4 * 1770.0)
    masses = np.column_stack([dry * 0.2, dry * f_org, dry * f_so4])
    resolved = ParticleData(
        masses=masses[None],
        population=np.full((1, n_members), 1e4),
        charge=np.zeros((1, n_members)),
        density=np.array([1000.0, 1400.0, 1770.0]),
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )
    fit = StatisticalParticleData.from_resolved(
        resolved,
        species=("organic", "sulfate"),
        water_index=0,
        capacity=512,
        attempts=0,
    )
    water = ParcelVapor("water", 0, 0.01801528, 3169.0, 298.15, 2.5e6, 2.11e-5)
    organic = ParcelVapor("organic", 1, 0.15, 0.73, 298.15, 8.7e5, 7e-6)
    gas = GasData(
        name=["organic", "water"],
        molar_mass=np.array([0.15, 0.01801528]),
        concentration=np.array([[1e-5, 1.5e-2]]),
        partitioning=np.array([True, True]),
    )
    env = EnvironmentData(
        temperature=np.array([298.15]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.array([[1.0, 1.0]]),
    )
    aero = Aerosol(particles=fit, gas=gas, environment=env)
    handoff = StatisticalParcelHandoff(
        aero,
        vapors=(organic, water),
        activity_strategy=ActivityIdealMass(),
    )
    n_coord = 2 + len(handoff.initial.number) * 2
    dense_bytes = n_coord**2 * 8
    assert dense_bytes < 16 * 1024**2  # Well below the 32 MiB cap
    np.testing.assert_allclose(
        handoff.initial.number.sum(), fit.population.sum(), rtol=1e-13
    )

    # Disabled vapor lanes still allocate ROS3 Jacobian coordinates and must
    # be counted in the auto-quadrature node budget.
    disabled_organic = ParcelVapor(
        "organic", 1, 0.15, 0.73, 298.15, 8.7e5, 7e-6, enabled=False
    )
    gas_disabled = GasData(
        name=["organic", "water"],
        molar_mass=np.array([0.15, 0.01801528]),
        concentration=np.array([[1e-5, 1.5e-2]]),
        partitioning=np.array([False, True]),
    )
    aero_disabled = Aerosol(
        particles=fit.copy(), gas=gas_disabled, environment=env.copy()
    )
    handoff_disabled = StatisticalParcelHandoff(
        aero_disabled,
        vapors=(disabled_organic, water),
        activity_strategy=ActivityIdealMass(),
    )
    n_coord_disabled = 2 + len(handoff_disabled.initial.number) * 2
    assert n_coord_disabled**2 * 8 < 16 * 1024**2
