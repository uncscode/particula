"""Wet rising-parcel handoff, activation and closed finite vapor budgets."""

from dataclasses import replace

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics.multivapor_parcel import (
    RD,
    MultiVaporParcelInitialState,
    ParcelVapor,
)
from particula.dynamics.parcel import ParcelRK23, ParcelROS3, run_parcel
from particula.dynamics.statistical_parcel import StatisticalParcelHandoff
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData, StatisticalParticleData
from particula.particles.activity_strategies import (
    ActivityIdealMass,
    ActivityKappaParameter,
)
from particula.util.constants import GAS_CONSTANT


def _make_cloud_parcel(*, two_vapors=False, wet_seed=False):
    """Construct dry interstitial, cloud and large droplet classes at 102% RH."""
    water = ParcelVapor("water", 0, 0.01801528, 3169.0, 298.15, 2.5e6, 2.11e-5)
    organic = ParcelVapor("organic", 1, 0.09, 0.73, 298.15, 8.7e5, 7e-6)
    vapors = (organic, water) if two_vapors else (water,)
    molar_mass = np.array([vapor.molar_mass for vapor in vapors])
    partial_pressure = np.array(([0.4] if two_vapors else []) + [1.02 * 3169])
    pressure, temperature, volume = 101325.0, 298.15, 0.25
    dry_radius = np.array([45e-9, 80e-9, 200e-9])
    wet_radius = np.array([55e-9 if wet_seed else 45e-9, 10e-6, 90e-6])
    density = np.array([1000.0, 1260.0])
    masses = (
        4
        * np.pi
        / 3
        * np.column_stack((wet_radius**3 - dry_radius**3, dry_radius**3))
        * density
    )
    number = np.array([1e6, 1e4, 5.0])
    particles = ParticleData(
        masses=masses[None, :],
        population=number[None, :],
        charge=np.array([[0.0, 1.0, -1.0]]),
        density=density,
        volume=np.array([volume]),
        distribution_type="particle_resolved",
    )
    fitted = StatisticalParticleData.from_resolved(
        particles, species=("organic",), water_index=0, capacity=3, attempts=0
    )
    concentration = partial_pressure * molar_mass / (GAS_CONSTANT * temperature)
    dry_air_mass = (
        (pressure - partial_pressure.sum()) * volume / (RD * temperature)
    )
    aerosol = Aerosol(
        particles=fitted,
        gas=GasData(
            [vapor.name for vapor in vapors],
            molar_mass,
            concentration[None, :],
            np.ones(len(vapors), dtype=bool),
        ),
        environment=EnvironmentData(
            [temperature],
            [pressure],
            [partial_pressure / [vapor.reference_pressure for vapor in vapors]],
        ),
    )
    reference = MultiVaporParcelInitialState(
        masses=masses,
        number=number,
        vapor=concentration * volume / dry_air_mass,
        material_names=("water", "organic"),
        density=density,
        vapors=vapors,
        activity_strategy=ActivityIdealMass(),
        pressure=pressure,
        temperature=temperature,
        dry_air_mass=dry_air_mass,
    )
    return aerosol, reference


def _bind(aerosol, reference):
    """Bind the wet material order without changing the resolved reference."""
    return StatisticalParcelHandoff(
        aerosol,
        vapors=reference.vapors,
        activity_strategy=reference.activity_strategy,
    )


def test_handoff_activates_and_evaporates_with_resolved_reference():
    """A dry 45 nm class activates on ascent and shrinks after a descent."""
    aerosol, reference = _make_cloud_parcel()
    handoff = _bind(aerosol, reference)
    options = dict(steps=2, timestep=0.5, updraft=1.0)
    cloud = run_parcel(handoff.initial, **options)
    resolved = run_parcel(reference, **options)
    np.testing.assert_allclose(
        cloud.wet_radius, resolved.wet_radius, rtol=2e-8, atol=0
    )
    assert cloud.wet_radius[-1, 0] > 2e-6
    assert cloud.volume[-1] > cloud.volume[0]
    original_water = aerosol.particles.water_mass_inventory[0]
    total_water = (
        original_water
        + aerosol.gas.concentration[0, 0] * aerosol.particles.volume[0]
    )
    raised = handoff.aerosol_at(cloud, -1)
    np.testing.assert_allclose(
        raised.particles.water_mass_inventory[0],
        resolved.liquid[-1, 0] * reference.dry_air_mass,
        rtol=2e-11,
    )
    np.testing.assert_allclose(
        raised.particles.water_mass_inventory[0]
        + raised.gas.concentration[0, 0] * raised.particles.volume[0],
        total_water,
        rtol=2e-14,
    )
    assert raised.particles.boxes[0].clock == 1.0
    assert aerosol.particles.boxes[0].clock == 0.0
    assert aerosol.particles.water_mass_inventory[0] == original_water
    descent = _bind(raised, reference)
    np.testing.assert_allclose(
        descent.initial.dry_air_mass, reference.dry_air_mass, rtol=2e-15
    )
    dry = run_parcel(descent.initial, steps=2, timestep=4.0, updraft=-50.0)
    final = descent.aerosol_at(dry, -1)
    assert dry.wet_radius[-1, 0] < 1e-7
    assert dry.wet_radius[-1, 1] < 1e-6
    assert dry.wet_radius[-1, 2] > 80e-6
    assert final.particles.boxes[0].clock == 9.0
    np.testing.assert_allclose(
        final.environment.saturation_ratio[0, 0], 1 + dry.supersaturation[-1]
    )
    np.testing.assert_allclose(
        final.particles.species_mass_inventory,
        aerosol.particles.species_mass_inventory,
        rtol=2e-14,
        atol=0,
    )
    np.testing.assert_array_equal(
        final.particles.population, aerosol.particles.population
    )
    np.testing.assert_allclose(
        final.particles.water_mass_inventory[0]
        + final.gas.concentration[0, 0] * final.particles.volume[0],
        total_water,
        rtol=2e-14,
    )


def test_compressed_parcel_keeps_evolved_distribution_on_return():
    """Rebinding two fitted rows recovers every advanced flank node."""
    source, reference = _make_cloud_parcel()
    dry_mass = np.linspace(1e-16, 1.12e-16, 20)
    particles = ParticleData(
        masses=np.column_stack((2 * dry_mass, dry_mass))[None, :, :],
        population=np.full((1, 20), 1e5),
        density=reference.density.copy(),
        charge=np.zeros((1, 20)),
        volume=source.particles.volume.copy(),
        distribution_type="particle_resolved",
    )
    source.particles = StatisticalParticleData.from_resolved(
        particles,
        species=("organic",),
        water_index=0,
        capacity=2,
        windows=[1.2],
        attempts=0,
    )
    handoff = StatisticalParcelHandoff(
        source,
        vapors=reference.vapors,
        activity_strategy=reference.activity_strategy,
        flank_intervals=4,
    )
    assert len(handoff.initial.number) > source.particles.capacity
    assert np.ptp(handoff.initial.masses[:, 0]) > 0
    cloud = run_parcel(handoff.initial, steps=1, timestep=0.005, updraft=2.0)
    snapshot = handoff.aerosol_at(cloud, -1)
    restored = _bind(snapshot, reference)
    np.testing.assert_array_equal(
        restored.initial.number, handoff.initial.number
    )
    np.testing.assert_allclose(
        restored.initial.masses, cloud.masses[-1], rtol=2e-14, atol=0
    )
    np.testing.assert_allclose(
        restored.initial.vapor, cloud.vapor[-1], rtol=2e-14, atol=0
    )
    assert np.all(restored.initial.masses[:, 0] > handoff.initial.masses[:, 0])


def test_handoff_multiple_vapors_keep_gas_order_and_separate_budgets():
    """Each evolving gas closes against its own liquid mass after expansion."""
    source, reference = _make_cloud_parcel(two_vapors=True, wet_seed=True)
    handoff = _bind(source, reference)
    options = dict(steps=2, timestep=0.001, updraft=8.0)
    observed = run_parcel(handoff.initial, **options)
    expected = run_parcel(reference, **options)
    final = handoff.aerosol_at(observed, -1)
    np.testing.assert_allclose(
        observed.masses, expected.masses, rtol=2e-10, atol=0
    )
    for gas_index, attr in enumerate(
        ("species_mass_inventory", "water_mass_inventory")
    ):
        particle_change = (
            getattr(final.particles, attr).item()
            - getattr(source.particles, attr).item()
        )
        gas_change = (
            final.gas.concentration[0, gas_index] * final.particles.volume[0]
            - source.gas.concentration[0, gas_index]
            * source.particles.volume[0]
        )
        assert particle_change != 0
        np.testing.assert_allclose(
            particle_change, -gas_change, rtol=2e-5, atol=0
        )
    assert final.gas.name == ["organic", "water"]
    np.testing.assert_allclose(
        final.environment.saturation_ratio[0, 1],
        1 + expected.supersaturation[-1],
    )
    with pytest.raises(ValueError, match="another parcel handoff"):
        handoff.aerosol_at(expected, -1)


def test_handoff_rejects_mismatched_reservoirs_and_nonphysical_dry_pressure():
    """A handoff cannot silently reinterpret gas species, flags or pressure."""
    source, reference = _make_cloud_parcel(two_vapors=True)
    options = dict(activity_strategy=reference.activity_strategy)
    with pytest.raises(ValueError, match="gas order"):
        StatisticalParcelHandoff(
            source, vapors=reference.vapors[::-1], **options
        )
    with pytest.raises(ValueError, match="properties"):
        StatisticalParcelHandoff(
            source,
            vapors=(
                replace(reference.vapors[0], enabled=False),
                reference.vapors[1],
            ),
            **options,
        )
    source.gas.concentration *= 100
    with pytest.raises(ValueError, match="dry-air partial pressure"):
        _bind(source, reference)


def test_disabled_vapor_conserves_its_extensive_gas_mass_during_expansion():
    """A passive organic gas dilutes in a rising parcel while water grows."""
    source, reference = _make_cloud_parcel(two_vapors=True, wet_seed=True)
    source.gas.partitioning[0] = False
    reference = replace(
        reference,
        vapors=(
            replace(reference.vapors[0], enabled=False),
            reference.vapors[1],
        ),
    )
    handoff = _bind(source, reference)
    trajectory = run_parcel(
        handoff.initial, steps=1, timestep=0.01, updraft=5.0
    )
    final = handoff.aerosol_at(trajectory, -1)
    assert final.gas.concentration[0, 0] < source.gas.concentration[0, 0]
    np.testing.assert_allclose(
        final.gas.concentration[0, 0] * final.particles.volume,
        source.gas.concentration[0, 0] * source.particles.volume,
        rtol=5e-15,
        atol=0,
    )
    np.testing.assert_allclose(
        final.particles.species_mass_inventory,
        source.particles.species_mass_inventory,
        rtol=1e-15,
        atol=0,
    )
    np.testing.assert_array_equal(
        final.gas.partitioning, source.gas.partitioning
    )
    assert (
        final.particles.water_mass_inventory.item()
        > source.particles.water_mass_inventory.item()
    )


@pytest.mark.parametrize(
    ("field", "dtype"),
    [
        ("partitioning", int),
        ("concentration", np.float32),
        ("molar_mass", np.float32),
    ],
)
def test_reject_raw_gas_schema(field, dtype):
    """Raw replacements cannot be normalized away by packing a parcel."""
    source, reference = _make_cloud_parcel()
    setattr(source.gas, field, getattr(source.gas, field).astype(dtype))
    with pytest.raises(ValueError, match="boolean dtype|float64"):
        _bind(source, reference)


def test_reject_activity_with_different_water_index():
    """The activity law and parcel gas map must identify the same liquid lane."""
    source, reference = _make_cloud_parcel()
    with pytest.raises(ValueError, match="water index disagrees"):
        StatisticalParcelHandoff(
            source,
            vapors=reference.vapors,
            activity_strategy=ActivityKappaParameter(water_index=1),
        )


@pytest.mark.parametrize(
    "controls", [ParcelRK23(rtol=2e-6), ParcelROS3(rtol=2e-6)]
)
def test_resident_cuda_parcel_handoff_matches_cpu(controls):
    """Physical resident parcel outputs restore the same wet and gas budgets."""
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("requires NVIDIA CUDA")
    aiomfac = pytest.importorskip("particula_aiomfac")
    from particula.particles.activity_factories import ActivityFactory

    source, reference = _make_cloud_parcel(wet_seed=True)
    activity = ActivityFactory().get_strategy(
        "aiomfac",
        dict(
            mixture=aiomfac.MixtureSpec(
                {"water": {16: 1}, "organic": {142: 2, 150: 2, 153: 2}}
            ),
            material_mapping={0: "water", 1: "organic"},
        ),
    )
    reference = replace(reference, activity_strategy=activity)
    handoff = _bind(source, reference)
    options = dict(steps=2, timestep=5e-6, updraft=1.0)
    expected = run_parcel(reference, **options)
    actual = run_parcel(
        handoff.initial, **options, device="cuda:0", adaptive=controls
    )
    restored = handoff.aerosol_at(actual, -1)
    np.testing.assert_allclose(
        actual.wet_radius, expected.wet_radius, rtol=2e-5, atol=0
    )
    np.testing.assert_allclose(
        actual.temperature, expected.temperature, rtol=2e-12
    )
    np.testing.assert_allclose(
        restored.particles.water_mass_inventory,
        expected.liquid[-1, 0] * reference.dry_air_mass,
        rtol=2e-7,
        atol=0,
    )
    assert restored.particles.boxes[0].clock == 1e-5
