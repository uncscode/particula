"""Independent source and sink budgets for synthetic statistical parcels."""

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics import (
    ChargedWallLossStrategy,
    Dilution,
    DilutionStrategy,
    Nucleation,
    NucleationCommitConfig,
    NucleationSourceConfig,
    WallLoss,
)
from particula.dynamics.nucleation import (
    ClosedInterval,
    FormationMetadata,
    InjectionComposition,
    KineticNucleationStrategy,
    NucleationValidityDomain,
)
from particula.dynamics.nucleation.species_mapping import NucleationSpeciesMap
from particula.dynamics.nucleation.statistical_source import (
    emit_statistical_particles,
    get_depleted_source_gas,
)
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData, StatisticalParticleData
from particula.particles.exhaustion import ExhaustionControls

# BIPM (2026), SI Brochure, definition of the mole (cited below). Keep this
# measurement scale independent of the constant used by both production paths.
_ENTITIES_PER_MOLE = 6.02214076e23

# Allow roundoff from a few dozen fp64 operations, including packet rebuilds.
# No absolute floor: dry, water and gas inventories can be far below 1e-15 kg.
_RTOL = 64 * np.finfo(float).eps


def _parcels():
    """Two empty parcels in dry order B, A with gas order A, B, inert."""
    empty = ParticleData(
        masses=np.zeros((2, 1, 2)),
        population=np.zeros((2, 1)),
        charge=np.zeros((2, 1)),
        density=np.array([2000.0, 1500.0]),
        volume=np.array([0.25, 2.0]),
        distribution_type="particle_resolved",
    )
    masses = np.array([0.1, 0.04, 0.03])
    return Aerosol(
        particles=StatisticalParticleData.from_resolved(
            empty, species=("B", "A"), capacity=4, buffer_capacity=0
        ),
        gas=GasData(
            name=["A", "B", "inert"],
            molar_mass=masses,
            concentration=np.array([[128, 16, 7], [20, 32, 9]])
            * masses
            / _ENTITIES_PER_MOLE,
            partitioning=np.array([True, True, False]),
        ),
        environment=EnvironmentData(
            temperature=np.array([290.0, 310.0]),
            pressure=np.array([1e5, 9e4]),
            saturation_ratio=np.ones((2, 3)),
        ),
    )


def test_kinetic_birth_switches_to_cospecies_limit_in_one_parcel():
    """Resolve two synthetic half-second steps of J = B²/64 (m⁻³ s⁻¹).

    B is molecules/m³. First births consume 2 and 8 B/m³ and twice as
    much A. At B = 14, 24 the next demands are 49/32 and 4.5 per m³,
    but the second parcel has only four A/m³ left, enough for two events.
    Multiply by 1/4 and 2 m³ only when computing extensive inventories.

    Particula (2026), kinetic rate and statistical birth accounting:
    https://github.com/uncscode/particula/blob/b6c5cb5a677f8eee5d28070e3bd378507da4cf27/docs/guide/processes/nucleation.md#public-api-equations-and-units
    https://github.com/uncscode/particula/blob/b6c5cb5a677f8eee5d28070e3bd378507da4cf27/docs/guide/processes/nucleation.md#birth-and-emission-into-statistical-particles
    BIPM (2026), SI Brochure, definition of the mole:
    https://doi.org/10.59161/AUEZ1291
    """
    aerosol = _parcels()
    source = NucleationSourceConfig(
        strategy=KineticNucleationStrategy(
            coefficient=1 / 32,  # m³/s
            survival_factor=0.5,
            injection_composition=InjectionComposition((2, 1, 0)),
            validity_domain=NucleationValidityDomain(
                ClosedInterval(1.0, 400.0), ClosedInterval(280.0, 320.0)
            ),
            formation_metadata=FormationMetadata(1e-9),
        ),
        precursor_index=1,
        species_map=NucleationSpeciesMap(("A", "B", "inert"), ((0, 1), (1, 0))),
    )
    process = Nucleation(
        source,
        NucleationCommitConfig(
            maximum_slot_weight=32.0,
            source_charge=-2.0,
            exhaustion_controls=ExhaustionControls(),
            requested_scale=np.ones(2),
            minimum_scale=np.ones(2),
            minimum_volume=np.full(2, 0.1),
        ),
    )
    np.testing.assert_allclose(
        process.rate(aerosol), [4, 16], rtol=_RTOL, atol=0
    )
    inert = aerosol.gas.concentration[:, 2].copy()
    process.execute(aerosol, 1.0, sub_steps=2)
    np.testing.assert_array_equal(aerosol.gas.concentration[:, 2], inert)
    np.testing.assert_array_equal(aerosol.particles.volume, [0.25, 2])
    np.testing.assert_array_equal(
        aerosol.particles.water_mass_inventory, [0, 0]
    )
    number = np.array([113 / 128, 20.0])
    dry = number[:, None] * [0.04, 0.2] / _ENTITIES_PER_MOLE
    ledger = process.last_statistical_source
    particles = aerosol.particles
    for actual in (particles.population.sum(1), ledger.number):
        np.testing.assert_allclose(actual, number, rtol=_RTOL, atol=0)
    for actual in (particles.species_mass_inventory, ledger.species_mass):
        np.testing.assert_allclose(actual, dry, rtol=_RTOL, atol=0)
    for actual in (particles.charge_inventory, ledger.charge):
        np.testing.assert_allclose(actual, -2 * number, rtol=_RTOL, atol=0)
    np.testing.assert_array_equal(ledger.water_mass, [0, 0])
    molecules = (
        aerosol.gas.concentration * _ENTITIES_PER_MOLE / aerosol.gas.molar_mass
    )
    # Allow subtraction roundoff at exhaustion of the original 20 A/m³.
    np.testing.assert_allclose(
        molecules,
        [[128 - 113 / 16, 16 - 113 / 32, 7], [0, 22, 9]],
        rtol=_RTOL,
        atol=20 * _RTOL,
    )


def test_vapor_debit_precision_is_relative_to_each_consumed_amount():
    """Bracket the 0.01% gas-debit limit with exact synthetic binary steps.

    Below a power of two, fp64 spacing u is constant across these debits.
    (n + 1/4)u rounds to n u, with relative error 1/(4n+1). Thus 1/10001
    passes and 1/9997 fails even beside a much larger exact withdrawal.
    Particula (2026), statistical gas debit in kg/m³:
    https://github.com/uncscode/particula/blob/b6c5cb5a677f8eee5d28070e3bd378507da4cf27/docs/guide/processes/nucleation.md#birth-and-emission-into-statistical-particles
    """
    gas = _parcels().gas
    gas.concentration[:] = 2.0**-20
    unit = 2.0**-73
    removal = np.zeros_like(gas.concentration)
    removal[:, 0] = 2.0**-21
    removal[1, 1] = 2500.25 * unit
    remaining = get_depleted_source_gas(gas, removal)
    np.testing.assert_array_equal(remaining[:, 0], 2.0**-21)
    np.testing.assert_array_equal(remaining[:, 2], 2.0**-20)
    assert remaining[0, 1] == 2.0**-20
    assert gas.concentration[1, 1] - remaining[1, 1] == 2500 * unit
    removal[1, 1] = 2499.25 * unit
    with pytest.raises(ValueError, match="representable inventory"):
        get_depleted_source_gas(gas, removal)
    np.testing.assert_array_equal(gas.concentration, 2.0**-20)


def test_wet_emissions_keep_charge_and_water_classes_separate():
    """Split synthetic wet pulses only among identical physical members.

    A pulse of N members adds N times each mass (kg) and signed charge
    (elementary units), independent of air volume. Changing charge alone
    or water alone needs another point, even with spare weight in row one.
    The same holds when exchanging dry masses at fixed total member mass.
    Particula (2026), external pulses and matching point rows:
    https://github.com/uncscode/particula/blob/b6c5cb5a677f8eee5d28070e3bd378507da4cf27/docs/guide/processes/nucleation.md#birth-and-emission-into-statistical-particles
    """
    particles = _parcels().particles
    wet = np.array([[2, 3, 1], [4, 3, 4]]) * 1e-21
    ledger = emit_statistical_particles(
        particles, [1.5, 3.25], wet, charge=[-2, 3]
    )
    np.testing.assert_array_equal(ledger.number, [1.5, 3.25])
    np.testing.assert_array_equal(ledger.charge, [-3, 9.75])
    np.testing.assert_allclose(
        ledger.species_mass,
        np.array([[3, 4.5], [13, 9.75]]) * 1e-21,
        rtol=_RTOL,
        atol=0,
    )
    np.testing.assert_allclose(
        ledger.water_mass, np.array([1.5, 13]) * 1e-21, rtol=_RTOL, atol=0
    )
    emit_statistical_particles(particles, 0.5, wet, charge=[2, -3])
    wetter = wet.copy()
    wetter[:, 2] *= 2
    emit_statistical_particles(particles, 0.25, wetter, charge=[-2, 3])
    swapped = wet[:, [1, 0, 2]]
    emit_statistical_particles(particles, 1, swapped, charge=[-2, 3])
    np.testing.assert_array_equal(
        particles.population, [[1.5, 0.5, 0.25, 1], [3.25, 0.5, 0.25, 1]]
    )
    np.testing.assert_array_equal(particles.charge_inventory, [-4.5, 12])
    np.testing.assert_allclose(
        particles.species_mass_inventory,
        np.array([[7.5, 8.75], [19, 16]]) * 1e-21,
        rtol=_RTOL,
        atol=0,
    )
    np.testing.assert_allclose(
        particles.water_mass_inventory,
        np.array([3.5, 21]) * 1e-21,
        rtol=_RTOL,
        atol=0,
    )


def test_diluted_point_refills_and_overflows_in_one_pulse():
    """Preserve both old and new wet stock across a synthetic split refill.

    After one half-life, 3 members leave 1.5. A pulse of 1.25 fills
    the first row to 2 and adds 0.75 to a second without aging either.
    Each still carries (2, 3, 1) × 10⁻²¹ kg and -2 elementary charges.
    Particula (2026), statistical point capacity and exponential survival:
    https://github.com/uncscode/particula/blob/b6c5cb5a677f8eee5d28070e3bd378507da4cf27/docs/guide/processes/nucleation.md#birth-and-emission-into-statistical-particles
    https://github.com/uncscode/particula/blob/b6c5cb5a677f8eee5d28070e3bd378507da4cf27/docs/guide/processes/dilution.md#dilution-of-a-statistical-parcel
    """
    aerosol = _parcels()
    particles = aerosol.particles
    wet = np.array([2, 3, 1]) * 1e-21
    emit_statistical_particles(particles, 3, wet, charge=-2)
    Dilution(DilutionStrategy(np.log(2))).execute(aerosol, 1)
    emit_statistical_particles(
        particles, 1.25, wet, charge=-2, maximum_slot_weight=2
    )
    for box in particles.boxes:
        assert box.clock == 1
        np.testing.assert_allclose(
            box.get_row_inventory(),
            np.array([[4, 6], [1.5, 2.25]]) * 1e-21,
            rtol=_RTOL,
            atol=0,
        )
    np.testing.assert_allclose(
        particles.water_mass_inventory, [2.75e-21] * 2, rtol=_RTOL, atol=0
    )
    np.testing.assert_allclose(
        particles.charge_inventory, [-5.5] * 2, rtol=_RTOL, atol=0
    )


class _SelectiveWall(ChargedWallLossStrategy):
    """Manufactured s⁻¹ rates isolate parcel accounting from chamber physics."""

    def compute_coefficient_from_arrays(
        self,
        particle_radius,
        particle_density,
        particle_charge,
        temperature,
        pressure,
    ):
        """Give negative and positive members one and two halvings per second."""
        return np.select(
            [particle_charge < 0, particle_charge > 0],
            [np.log(2.0), np.log(4.0)],
            default=1000.0,
        )


def _wall():
    """Bind a synthetic charge-selective wall to the statistical runnable."""
    return WallLoss(
        _SelectiveWall(
            wall_eddy_diffusivity=0.03,
            chamber_geometry="spherical",
            chamber_radius=0.4,
            distribution_type="particle_resolved",
        )
    )


@pytest.mark.parametrize("operation", ["rate", "execute"])
def test_wall_receives_wet_geometry_and_local_forcing(monkeypatch, operation):
    """Reconstruct wet spheres from synthetic partial volumes in m³.

    Dry densities 2000 and 1500 kg/m³ and water at 1000 give volumes
    (1+2+1) and (2+2+4) × 10⁻²⁴ m³. Sphere volume is 4πr³/3 and bulk
    density is total mass per wet volume. Counts must enter neither.
    Particula (2026), statistical wall inputs:
    https://github.com/uncscode/particula/blob/b6c5cb5a677f8eee5d28070e3bd378507da4cf27/docs/guide/processes/wall-loss.md#wall-deposition-of-statistical-particles
    """
    aerosol = _parcels()
    emit_statistical_particles(
        aerosol.particles,
        [3, 7],
        np.array([[2, 3, 1], [4, 3, 4]]) * 1e-21,
        charge=[-2, 3],
    )
    process = _wall()
    seen = {}

    def observe(
        particle_radius,
        particle_density,
        particle_charge,
        temperature,
        pressure,
    ):
        seen[temperature] = (
            pressure,
            particle_charge.item(),
            particle_radius.item(),
            particle_density.item(),
        )
        return np.zeros_like(particle_radius)

    monkeypatch.setattr(
        process.wall_loss_strategy, "compute_coefficient_from_arrays", observe
    )
    if operation == "rate":
        process.rate(aerosol)
    else:
        process.execute(aerosol, 1)
    assert set(seen) == {290, 310}
    for temperature, pressure, charge, volume, density in (
        (290, 1e5, -2, 4e-24, 1500),
        (310, 9e4, 3, 8e-24, 1375),
    ):
        p, z, radius, rho = seen[temperature]
        assert (p, z) == (pressure, charge)
        np.testing.assert_allclose(
            4 * np.pi * radius**3 / 3, volume, rtol=_RTOL, atol=0
        )
        np.testing.assert_allclose(rho, density, rtol=_RTOL, atol=0)


def test_selective_wall_rates_and_cumulative_wet_sinks():
    """Integrate two synthetic first-order loss channels for two seconds.

    Initial loss per m³ per second is ln(2) times (N₋ + 2N₊)/V.
    Two one-second steps remove 3/4 of negatives and 15/16 of positives.
    Each lost member takes its own dry species, water (kg) and signed
    charge (elementary units) to the wall, without removing any gas.
    Particula (2026), statistical wall survival and per-call sinks:
    https://github.com/uncscode/particula/blob/b6c5cb5a677f8eee5d28070e3bd378507da4cf27/docs/guide/processes/wall-loss.md#wall-deposition-of-statistical-particles
    """
    aerosol = _parcels()
    particles = aerosol.particles
    gas = aerosol.gas.concentration.copy()
    emit_statistical_particles(
        particles, [3, 7], [2e-21, 3e-21, 1e-21], charge=-2
    )
    emit_statistical_particles(
        particles, [5, 2], [4e-21, 3e-21, 4e-21], charge=3
    )
    process = _wall()
    np.testing.assert_allclose(
        process.rate(aerosol),
        -np.log(2) * np.array([52, 5.5]),
        rtol=_RTOL,
        atol=0,
    )
    process.execute(aerosol, 2, sub_steps=2)
    sink = process.last_statistical_sink
    neg = np.array([9 / 4, 21 / 4])
    pos = np.array([75 / 16, 30 / 16])
    np.testing.assert_allclose(sink["number"], neg + pos, rtol=_RTOL, atol=0)
    np.testing.assert_allclose(
        sink["charge"], 3 * pos - 2 * neg, rtol=_RTOL, atol=0
    )
    np.testing.assert_allclose(
        sink["water_mass"], (neg + 4 * pos) * 1e-21, rtol=_RTOL, atol=0
    )
    dry = np.column_stack((2 * neg + 4 * pos, 3 * (neg + pos))) * 1e-21
    np.testing.assert_allclose(
        sink["dry_species_mass"], dry, rtol=_RTOL, atol=0
    )
    np.testing.assert_array_equal(sink["gas_mass"], np.zeros((2, 3)))
    np.testing.assert_array_equal(aerosol.gas.concentration, gas)
    np.testing.assert_allclose(
        particles.population,
        [[0.75, 5 / 16, 0, 0], [1.75, 2 / 16, 0, 0]],
        rtol=_RTOL,
        atol=0,
    )


def test_retiring_middle_class_preserves_both_surviving_compositions():
    """Remove only the neutral row from three synthetic wet classes.

    At depth 1000 the expected count rounds to zero in fp64. Halving
    four negative and quartering twelve positive members leaves two and
    three, respectively. Their compositions and row IDs must survive.
    The wall receives 2 negative, 8 neutral and 9 positive members, hence
    (96, 105, 86) × 10⁻²¹ kg of B, A and water and 9×3 − 2×2 = 23 charges.
    Particula (2026), zero-count retirement and surviving member masses:
    https://github.com/uncscode/particula/blob/b6c5cb5a677f8eee5d28070e3bd378507da4cf27/docs/guide/processes/wall-loss.md#wall-deposition-of-statistical-particles
    """
    aerosol = _parcels()
    particles = aerosol.particles
    emit_statistical_particles(particles, 4, [2e-21, 3e-21, 1e-21], charge=-2)
    emit_statistical_particles(particles, 8, [7e-21, 9e-21, 6e-21], charge=0)
    emit_statistical_particles(particles, 12, [4e-21, 3e-21, 4e-21], charge=3)
    surviving_ids = [box.row_ids[[0, 2]] for box in particles.boxes]
    process = _wall()
    process.execute(aerosol, 1)
    sink = process.last_statistical_sink
    np.testing.assert_allclose(sink["number"], [19, 19], rtol=_RTOL, atol=0)
    np.testing.assert_allclose(
        sink["dry_species_mass"], [[96e-21, 105e-21]] * 2, rtol=_RTOL, atol=0
    )
    np.testing.assert_allclose(
        sink["water_mass"], [86e-21] * 2, rtol=_RTOL, atol=0
    )
    np.testing.assert_allclose(sink["charge"], [23, 23], rtol=_RTOL, atol=0)
    np.testing.assert_allclose(
        particles.population, [[2, 3, 0, 0]] * 2, rtol=_RTOL, atol=0
    )
    for box, ids in zip(particles.boxes, surviving_ids, strict=True):
        np.testing.assert_array_equal(box.row_ids, ids)
        np.testing.assert_allclose(
            box.get_row_inventory(),
            np.array([[4, 6], [12, 9]]) * 1e-21,
            rtol=_RTOL,
            atol=0,
        )
    np.testing.assert_allclose(
        particles.water_mass_inventory, [14e-21] * 2, rtol=_RTOL, atol=0
    )
    np.testing.assert_allclose(
        particles.charge_inventory, [5] * 2, rtol=_RTOL, atol=0
    )


def test_dilution_exports_absolute_mass_of_every_gas_in_empty_parcels():
    """Flush synthetic gas for two half-lives without any particle rows.

    At fixed volumes 0.25 and 2 m³, 1/4 of each concentration remains.
    Exported kg equal 3/16 and 3/2 times the respective initial kg/m³,
    even for the inert gas. Empty particle inventories stay empty.
    Particula (2026), statistical dilution and full gas order:
    https://github.com/uncscode/particula/blob/b6c5cb5a677f8eee5d28070e3bd378507da4cf27/docs/guide/processes/dilution.md#dilution-of-a-statistical-parcel
    """
    aerosol = _parcels()
    aerosol.gas.concentration[:] = np.array([[16, 32, 48], [2, 6, 10]]) * 1e-9
    process = Dilution(DilutionStrategy(np.log(2) / 3))
    process.execute(aerosol, 6)
    np.testing.assert_allclose(
        aerosol.gas.concentration,
        np.array([[4, 8, 12], [0.5, 1.5, 2.5]]) * 1e-9,
        rtol=_RTOL,
        atol=0,
    )
    sink = process.last_statistical_sink
    np.testing.assert_allclose(
        sink["gas_mass"],
        np.array([[3, 6, 9], [3, 9, 15]]) * 1e-9,
        rtol=_RTOL,
        atol=0,
    )
    for field in ("number", "dry_species_mass", "water_mass", "charge"):
        np.testing.assert_array_equal(sink[field], 0)
    np.testing.assert_array_equal(aerosol.particles.population, 0)
    np.testing.assert_array_equal(aerosol.particles.species_mass_inventory, 0)
    np.testing.assert_array_equal(aerosol.particles.water_mass_inventory, 0)
    np.testing.assert_array_equal(aerosol.particles.charge_inventory, 0)
    np.testing.assert_array_equal(aerosol.particles.volume, [0.25, 2])
