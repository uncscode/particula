"""Conservation, source roles and capacity at statistical birth boundaries."""

from dataclasses import replace

import numpy as np
import pytest
from particula import Aerosol, citations
from particula.dynamics import Dilution, DilutionStrategy, Nucleation
from particula.dynamics.nucleation.nucleation_strategies import (
    ActivationNucleationStrategy,
    InjectionComposition,
    KineticNucleationStrategy,
)
from particula.dynamics.nucleation.species_mapping import NucleationSpeciesMap
from particula.dynamics.nucleation.statistical_source import (
    emit_statistical_particles,
    get_depleted_source_gas,
)
from particula.dynamics.tests.nucleation_runnable_test import (
    _aerosol,
    _commit_config,
    _runnable,
    _source_config,
)
from particula.particles import StatisticalParticleData
from particula.particles.tests.statistical_condensation_shape_test import (
    _one_flank,
)
from particula.util.constants import AVOGADRO_NUMBER


def _scarce_case(law=ActivationNucleationStrategy, capacity=2, buffer=1):
    """Gas order is opposite dry order; the second vapor limits fractional birth."""
    example, source, gas, _ = _aerosol()
    source.masses = np.zeros((1, 3, 2))
    source.density = np.array([1300.0, 1700.0])
    source.volume[:] = 0.5
    fit = StatisticalParticleData.from_resolved(
        source,
        species=("ammonium", "sulfate"),
        capacity=capacity,
        buffer_capacity=buffer,
    )
    gas.partitioning[:] = True
    per_event = np.array([2.0, 1.0]) * gas.molar_mass / AVOGADRO_NUMBER
    gas.concentration[0] = [
        100 * gas.molar_mass[0] / AVOGADRO_NUMBER,
        0.75 * per_event[1],
    ]
    config = _source_config()
    strategy = law(
        coefficient=0.1,
        injection_composition=InjectionComposition((2, 1)),
        validity_domain=config.strategy.validity_domain,
        formation_metadata=config.strategy.formation_metadata,
    )
    mapping = NucleationSpeciesMap(tuple(gas.name), ((0, 1), (1, 0)))
    process = Nucleation(
        replace(config, strategy=strategy, species_map=mapping),
        replace(_commit_config(), maximum_slot_weight=2, source_charge=-2),
    )
    return (
        process,
        Aerosol(particles=fit, gas=gas, environment=example.environment),
        per_event,
    )


@pytest.mark.parametrize(
    "law", [ActivationNucleationStrategy, KineticNucleationStrategy]
)
def test_fractional_precursor_limited_birth_with_dry_permutation(law):
    """Admit 3/8 member, debit its two vapors, and exhaust the scarce precursor."""
    process, aerosol, event_mass = _scarce_case(law)
    initial = aerosol.gas.concentration.copy()
    expected_rate = 10 if law is ActivationNucleationStrategy else 1000
    np.testing.assert_allclose(process.rate(aerosol), [expected_rate])
    process.execute(aerosol, 1)
    particles = aerosol.particles
    np.testing.assert_allclose(particles.population.sum(), 0.375)
    np.testing.assert_allclose(
        particles.species_mass_inventory[0],
        0.375 * event_mass[::-1],
        rtol=2e-15,
        atol=0,
    )
    np.testing.assert_allclose(
        initial - aerosol.gas.concentration,
        0.75 * event_mass[None],
        rtol=1e-14,
        atol=0,
    )
    assert particles.charge_inventory[0] == pytest.approx(-0.75)
    np.testing.assert_array_equal(particles.boxes[0].role, [2])
    assert particles.boxes[0].packet["version"] == 4
    process.execute(aerosol, 2)
    assert particles.boxes[0].clock == 3
    assert particles.population.sum() == pytest.approx(0.375)


def test_emission_refills_exact_points_and_preserves_a_broad_existing_flank():
    """Identical source points top up, distinct material needs a separate slot."""
    fit = _one_flank()
    initial = fit.species_mass_inventory.copy()
    flank = fit.boxes[0].packet["node_mass"][0].copy()
    mass = np.array([7e-20, 2e-20])
    for number in (1.5, 1):
        ledger = emit_statistical_particles(
            fit, number, mass, charge=3, maximum_slot_weight=2
        )
        assert ledger.number[0] == number
        np.testing.assert_allclose(
            ledger.species_mass[0], number * mass[:1], rtol=1e-15, atol=0
        )
        assert ledger.charge[0] == 3 * number
    np.testing.assert_allclose(fit.population, [[1, 2, 0.5]])
    np.testing.assert_array_equal(fit.boxes[0].role, [0, 2, 0])
    np.testing.assert_array_equal(fit.boxes[0].packet["node_mass"][0], flank)
    np.testing.assert_allclose(
        fit.species_mass_inventory - initial,
        [[2.5 * mass[0]]],
        rtol=1e-14,
        atol=0,
    )
    stored = fit.boxes
    with pytest.raises(OverflowError, match="capacity"):
        emit_statistical_particles(fit, 0.1, mass * 2, charge=3)
    assert fit.boxes is stored


def _diluted_point_source():
    """Return one charged, wet point with nonunit endpoint count after dilution."""
    _, aerosol, _ = _scarce_case(capacity=1, buffer=0)
    member_mass = np.array([2.0**-60, 2.0**-61, 2.0**-62])
    emit_statistical_particles(aerosol.particles, 1e16, member_mass, charge=1)
    Dilution(DilutionStrategy(0.25)).execute(aerosol, 1.0)
    return aerosol.particles, member_mass


def _assert_one_member_added(before, after, ledger):
    """Compare extensive inventory increments against the admitted member."""
    np.testing.assert_array_equal(ledger.number, [1.0])
    np.testing.assert_array_equal(after.population - before.population, [[1.0]])
    for inventory, admitted in (
        ("species_mass_inventory", ledger.species_mass),
        ("water_mass_inventory", ledger.water_mass),
        ("charge_inventory", ledger.charge),
    ):
        np.testing.assert_array_equal(
            getattr(after, inventory) - getattr(before, inventory), admitted
        )


def test_refill_after_expected_dilution_preserves_exact_admitted_number():
    """Adding one member to a large diluted point must match its source ledger."""
    particles, member_mass = _diluted_point_source()
    before = particles.copy()
    ledger = emit_statistical_particles(particles, 1, member_mass, charge=1)
    _assert_one_member_added(before, particles, ledger)


def test_full_source_rolls_back_other_box_gas_and_multiplicity():
    """A full second parcel aborts both gas debit and accepted first-box rows."""
    process, aerosol, _ = _scarce_case(capacity=1, buffer=0)
    occupied = aerosol.particles.copy()
    emit_statistical_particles(occupied, 2, [1e-19, 0, 0], charge=1)
    fit = replace(
        aerosol.particles,
        boxes=(aerosol.particles.boxes[0], occupied.boxes[0]),
        box_ids=(0, 1),
        volume=np.array([0.5, 0.5]),
    )
    gas = replace(
        aerosol.gas,
        concentration=np.repeat(aerosol.gas.concentration, 2, axis=0),
    )
    env = replace(
        aerosol.environment,
        temperature=np.repeat(aerosol.environment.temperature, 2),
        pressure=np.repeat(aerosol.environment.pressure, 2),
        saturation_ratio=np.repeat(
            aerosol.environment.saturation_ratio, 2, axis=0
        ),
    )
    process = Nucleation(
        process.source_config,
        replace(
            process.commit_config,
            requested_scale=np.ones(2),
            minimum_scale=np.ones(2),
            minimum_volume=np.ones(2),
        ),
    )
    system = Aerosol(particles=fit, gas=gas, environment=env)
    before = (fit.boxes, gas.concentration.copy())
    with pytest.raises(OverflowError, match="box 1"):
        process.execute(system, 1)
    assert fit.boxes is before[0]
    np.testing.assert_array_equal(gas.concentration, before[1])


def test_statistical_birth_rejects_invalid_charge_before_zero_step():
    """Source charges must belong to the discrete charge classes of the fit."""
    process, aerosol, _ = _scarce_case()
    invalid = Nucleation(
        process.source_config,
        replace(process.commit_config, source_charge=0.25),
    )
    with pytest.raises(ValueError, match="charge"):
        invalid.execute(aerosol, 0)
    with pytest.raises(ValueError, match="charge"):
        emit_statistical_particles(
            aerosol.particles, 1, [1e-18, 0, 0], charge=2**63
        )


@pytest.mark.parametrize("capacity", [1, 2])
def test_nucleation_ledger_tracks_only_committed_substeps(capacity):
    """Compare the per-call source ledger with both parcel gain and gas debit."""
    base, aerosol, per_event = _scarce_case(capacity=capacity, buffer=0)
    aerosol.gas.concentration[0, 1] = 100 * per_event[1]
    initial = aerosol.gas.concentration.copy()
    process = Nucleation(
        base.source_config, replace(base.commit_config, maximum_slot_weight=6.0)
    )
    assert process.last_statistical_source is None
    if capacity == 1:
        with pytest.raises(OverflowError, match="capacity"):
            process.execute(aerosol, 2.0, sub_steps=2)
        expected = 5.0
    else:
        process.execute(aerosol, 2.0, sub_steps=2)
        expected = 9.0
    ledger = process.last_statistical_source
    np.testing.assert_allclose(ledger.number, [expected])
    np.testing.assert_allclose(
        ledger.species_mass,
        aerosol.particles.species_mass_inventory,
        rtol=2e-15,
        atol=0,
    )
    np.testing.assert_allclose(
        (initial - aerosol.gas.concentration)
        * aerosol.particles.volume[:, None],
        ledger.species_mass[:, ::-1],
        rtol=2e-14,
        atol=0,
    )
    np.testing.assert_array_equal(ledger.water_mass, [0])
    np.testing.assert_allclose(ledger.charge, [-2 * expected])
    with pytest.raises(OverflowError, match="capacity"):
        process.execute(aerosol, 100.0)
    assert process.last_statistical_source is ledger
    process.execute(aerosol, 0)
    np.testing.assert_array_equal(process.last_statistical_source.number, [0])


def test_rounded_gas_debit_must_match_admitted_mass():
    """A positive but mis-rounded vapor debit cannot balance the particle source."""
    _, aerosol, _ = _scarce_case()
    gas = aerosol.gas
    gas.concentration[:] = 1
    lower_spacing = 1 - np.nextafter(1.0, 0.0)
    removal = np.zeros_like(gas.concentration)
    removal[:, 0] = 0.51 * lower_spacing
    with pytest.raises(ValueError, match="representable inventory"):
        get_depleted_source_gas(gas, removal)
    removal[:, 0] = lower_spacing
    np.testing.assert_array_equal(
        gas.concentration - get_depleted_source_gas(gas, removal), removal
    )
    np.testing.assert_array_equal(gas.concentration, 1)


def test_extreme_point_geometry_rejects_emission_atomically():
    """A finite extensive source cannot introduce an unrepresentable shape."""
    _, aerosol, _ = _scarce_case()
    original = aerosol.particles.boxes
    with pytest.raises(ValueError, match="mass-diameter"):
        emit_statistical_particles(aerosol.particles, 1e-100, [1e280, 0, 0])
    assert aerosol.particles.boxes is original


@pytest.mark.parametrize("backend", ["native", "cpu", "cuda:0"])
@pytest.mark.parametrize("capacity", [4, 5])
@pytest.mark.parametrize("number", [0.4, np.nextafter(0.4, 1.0)])
def test_fractional_source_uses_only_required_slots(backend, capacity, number):
    """Four tenths fit four 0.1 rows; one additional ULP needs a fifth."""
    import math
    from functools import partial

    _, aerosol, _ = _scarce_case(capacity=capacity, buffer=0)
    particles = aerosol.particles
    emit = partial(emit_statistical_particles, particles)
    owner = None
    if backend != "native":
        wp = pytest.importorskip("warp")
        if backend == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("physical CUDA unavailable")
        from particula.gpu.statistical_source import WarpStatisticalSource

        owner = WarpStatisticalSource(particles, device=backend)
        emit = owner.emit
    if number > 0.4 and capacity == 4:
        with pytest.raises(OverflowError, match="capacity"):
            emit(number, [1.0, 0.0, 0.0], maximum_slot_weight=0.1)
        after = particles if owner is None else owner.to_cpu()
        assert not np.any(after.population)
        return
    ledger = emit(number, [1.0, 0.0, 0.0], maximum_slot_weight=0.1)
    after = particles if owner is None else owner.to_cpu()
    assert ledger.number[0] == number
    np.testing.assert_array_equal(after.population[0, :4], np.full(4, 0.1))
    assert np.count_nonzero(after.population) == (4 if number == 0.4 else 5)
    assert math.fsum(after.population[0]) == number


def test_particle_sources_do_not_claim_direct_rate_citations():
    """Internal rate evaluations do not establish attribution for injection."""
    statistical, state, _ = _scarce_case(KineticNucleationStrategy)
    resolved, *_ = _aerosol()
    for process, aerosol in ((statistical, state), (_runnable(), resolved)):
        with citations.collect() as calls:
            assert np.all(process.rate(aerosol) > 0)
            process.execute(aerosol, 1.0)
        assert aerosol.particles.population.sum() > 0
        assert not any(
            scope.startswith("nucleation.")
            for snapshot in calls.cite().snapshots()
            for scope in snapshot.data()["observed"]
        )
