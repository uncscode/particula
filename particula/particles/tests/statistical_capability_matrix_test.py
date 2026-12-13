"""Verify the statistical capability matrix against preflight and the guide.

Unsupported ordinary-particle paths use ``_reject_statistical_dynamics``.
Process adapters may impose narrower strategy and execution requirements.
"""

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics import (
    ActivationNucleationStrategy,
    ClosedInterval,
    Coagulation,
    CondensationIsothermal,
    CondensationIsothermalStaggered,
    Dilution,
    DilutionStrategy,
    FormationMetadata,
    InjectionComposition,
    MassCondensation,
    Nucleation,
    NucleationCommitConfig,
    NucleationSourceConfig,
    NucleationValidityDomain,
    SphericalWallLossStrategy,
    WallLoss,
)
from particula.dynamics.coagulation.coagulation_strategy.brownian_coagulation_strategy import (
    BrownianCoagulationStrategy,
)
from particula.dynamics.coagulation.coagulation_strategy.turbulent_shear_coagulation_strategy import (
    TurbulentShearCoagulationStrategy,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.dynamics.multivapor_parcel import ParcelVapor
from particula.dynamics.nucleation.species_mapping import NucleationSpeciesMap
from particula.dynamics.parcel import ParcelRK23, run_parcel
from particula.dynamics.statistical_parcel import StatisticalParcelHandoff
from particula.gas import (
    ConstantVaporPressureStrategy,
    EnvironmentData,
    GasData,
)
from particula.particles import ParticleData, StatisticalParticleData
from particula.particles._statistical.capabilities import (
    STATISTICAL_CAPABILITY_MATRIX,
    VALID_STATUSES,
    get_capability_entry,
)
from particula.particles.activity_strategies import (
    ActivityIdealMass,
    ActivityIdealMolar,
)
from particula.particles.exhaustion import ExhaustionControls
from particula.particles.surface_strategies import SurfaceStrategyVolume
from particula_docs import documentation_path


def _make_statistical_aerosol() -> Aerosol:
    """Create a small validated statistical aerosol for preflight tests."""
    resolved = ParticleData(
        masses=np.array([[[1e-18, 2e-19], [2e-18, 4e-19]]]),
        population=np.array([[1e6, 1e6]]),
        charge=np.array([[0.0, 1.0]]),
        density=np.array([1400.0, 1000.0]),
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )
    particles = StatisticalParticleData.from_resolved(
        resolved, species=("organic",), water_index=1, capacity=4
    )
    gas = GasData(
        name=["organic", "water"],
        molar_mass=np.array([0.12, 0.01801528]),
        concentration=np.array([[1e-6, 1e-2]]),
        partitioning=np.array([True, True]),
    )
    env = EnvironmentData(
        temperature=np.array([298.15]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.array([[1.0, 1.0]]),
    )
    return Aerosol(particles=particles, gas=gas, environment=env)


def _make_condensation_strategy(cls):
    options = (
        dict(theta_mode="half", num_batches=2, random_state=7)
        if cls is CondensationIsothermalStaggered
        else {}
    )
    return cls(
        molar_mass=np.array([0.12, 0.01801528]),
        diffusion_coefficient=np.array([1e-5, 2.11e-5]),
        accommodation_coefficient=np.array([1.0, 1.0]),
        activity_strategy=ActivityIdealMolar(np.array([0.12, 0.01801528])),
        surface_strategy=SurfaceStrategyVolume(
            density=1000.0, surface_tension=0.06
        ),
        vapor_pressure_strategy=ConstantVaporPressureStrategy(
            np.array([0.01, 2000.0])
        ),
        species_map=CondensationSpeciesMap(("organic", "water"), ((0, 0),)),
        **options,
    )


def test_capability_matrix_schema_and_rejection_reasons():
    """Every matrix cell uses a valid status and documents rejections."""
    keys = [entry.key for entry in STATISTICAL_CAPABILITY_MATRIX]
    assert len(keys) == len(set(keys))
    for entry in STATISTICAL_CAPABILITY_MATRIX:
        statuses = (
            entry.cpu,
            entry.warp_cpu,
            entry.cuda,
            entry.prepared,
            entry.adaptive,
            entry.capture,
            entry.checkpoint,
        )
        for status in statuses:
            assert status in VALID_STATUSES
        if "explicitly_rejected" in statuses:
            assert entry.rejection_reason.strip(), (
                f"{entry.key} has explicitly_rejected cell without reason"
            )
        assert get_capability_entry(entry.key) is entry


def test_every_explicitly_rejected_matrix_entry_fails_cleanly_at_preflight():
    """Verify every explicitly_rejected row raises cleanly without mutation."""
    rejected_keys = {
        entry.key
        for entry in STATISTICAL_CAPABILITY_MATRIX
        if "explicitly_rejected"
        in (
            entry.cpu,
            entry.warp_cpu,
            entry.cuda,
            entry.prepared,
            entry.adaptive,
            entry.capture,
            entry.checkpoint,
        )
    }
    verified: set[str] = set()

    # 1. condensation_staggered -> prepared rejects on GPU
    aero = _make_statistical_aerosol()
    before_mass = aero.particles.species_mass_inventory.copy()
    staggered = MassCondensation(
        _make_condensation_strategy(CondensationIsothermalStaggered),
        statistical_water_index=1,
    )
    with pytest.raises(ValueError, match="equal-step"):
        staggered.prepare(aero, device="cpu", time_step=0.01)
    np.testing.assert_array_equal(
        aero.particles.species_mass_inventory, before_mass
    )
    verified.add("condensation_staggered")

    # 2. condensation_rising_parcel -> Warp CPU rejected (CUDA conditional graphs required)
    aero = _make_statistical_aerosol()
    water = ParcelVapor("water", 1, 0.01801528, 3169.0, 298.15, 2.5e6, 2.11e-5)
    organic = ParcelVapor("organic", 0, 0.12, 0.73, 298.15, 8.7e5, 7e-6)
    handoff = StatisticalParcelHandoff(
        aero,
        vapors=(organic, water),
        activity_strategy=ActivityIdealMass(),
    )
    with pytest.raises(ValueError, match="Radau|CUDA"):
        run_parcel(
            handoff.initial,
            steps=1,
            timestep=0.01,
            updraft=1.0,
            device="cpu",
            adaptive=ParcelRK23(),
        )
    verified.add("condensation_rising_parcel")

    # 3. coagulation_resolved_kernels -> prepared coagulation has no capture()
    aero = _make_statistical_aerosol()
    coag = Coagulation(
        BrownianCoagulationStrategy(distribution_type="particle_resolved"),
        statistical_max_events=64,
        statistical_max_pair_evaluations=1024,
    )
    with coag.prepare(aero, device="cpu", time_step=0.01) as owner:
        assert not hasattr(owner, "capture")
    verified.add("coagulation_resolved_kernels")

    # 4. coagulation_non_resolved_or_non_brownian_size_first -> rejected on CPU and prepared
    aero = _make_statistical_aerosol()
    binned_coag = Coagulation(
        BrownianCoagulationStrategy(distribution_type="discrete")
    )
    with pytest.raises((NotImplementedError, ValueError)):
        binned_coag.execute(aero, time_step=0.01)
    with pytest.raises((NotImplementedError, ValueError)):
        binned_coag.prepare(aero, device="cpu", time_step=0.01)
    turb_size_first = Coagulation(
        TurbulentShearCoagulationStrategy(
            distribution_type="particle_resolved",
            turbulent_dissipation=1e-3,
            fluid_density=1.2,
        ),
        statistical_sampler="size_first",
        statistical_max_events=64,
        statistical_max_pair_evaluations=1024,
    )
    with pytest.raises((NotImplementedError, ValueError)):
        turb_size_first.execute(aero, time_step=0.01)
    with pytest.raises((NotImplementedError, ValueError)):
        turb_size_first.prepare(aero, device="cpu", time_step=0.01)
    verified.add("coagulation_non_resolved_or_non_brownian_size_first")

    # Single source and loss steps are supported. Graph capture is not.
    aero = _make_statistical_aerosol()
    nuc = Nucleation(
        source_config=NucleationSourceConfig(
            strategy=ActivationNucleationStrategy(
                coefficient=1.0e-7,
                validity_domain=NucleationValidityDomain(
                    ClosedInterval(1.0, 1.0e30),
                    ClosedInterval(200.0, 400.0),
                ),
                injection_composition=InjectionComposition((1, 0)),
                formation_metadata=FormationMetadata(1.0e-9),
            ),
            precursor_index=0,
            species_map=NucleationSpeciesMap(
                gas_names=("organic", "water"),
                gas_to_particle=((0, 0),),
            ),
        ),
        commit_config=NucleationCommitConfig(
            maximum_slot_weight=1.0e20,
            source_charge=0.0,
            exhaustion_controls=ExhaustionControls(),
            requested_scale=np.array([1.0], dtype=np.float64),
            minimum_scale=np.array([1.0], dtype=np.float64),
            minimum_volume=np.array([1.0], dtype=np.float64),
        ),
    )
    wl = WallLoss(
        SphericalWallLossStrategy(
            wall_eddy_diffusivity=1e-3,
            chamber_radius=1.0,
            distribution_type="particle_resolved",
        )
    )
    dil = Dilution(DilutionStrategy(coefficient=0.01))
    for key, process in (
        ("nucleation", nuc),
        ("wall_loss", wl),
        ("dilution", dil),
    ):
        entry = get_capability_entry(key)
        assert (
            entry.cpu,
            entry.warp_cpu,
            entry.cuda,
            entry.prepared,
            entry.checkpoint,
        ) == ("qualified",) * 5
        aero = _make_statistical_aerosol()
        process.execute(aero, time_step=0.01)
        with process.prepare(aero, device="cpu", time_step=0.01) as owner:
            assert not hasattr(owner, "capture")
        verified.add(key)

    # Full pairs compose on resident endpoints. Size-first remains separate.
    aero = _make_statistical_aerosol()
    cond = MassCondensation(
        _make_condensation_strategy(CondensationIsothermal),
        statistical_water_index=1,
    )
    pipeline = cond | coag
    with pipeline.prepare(aero, device="cpu", time_step=0.01) as owner:
        owner.step()
        assert owner.snapshot().particles.boxes[0].clock == 0.01
    with pytest.raises(NotImplementedError, match="full_pairs"):
        (cond | turb_size_first).prepare(aero, device="cpu", time_step=0.01)

    from particula.dynamics.chemistry.tests.process_test import (
        state_and_process,
    )
    from particula.equilibria import Equilibria, LiquidVaporPartitioningStrategy

    gas_state, chemistry = state_and_process("arrhenius", "rk23")
    gas_state.particles = StatisticalParticleData.from_resolved(
        gas_state.particles, species=("core",), capacity=1
    )
    with chemistry.prepare(gas_state, device="cpu", time_step=0.1) as owner:
        assert not owner._plans[0].configuration.capabilities.capture
    verified.add("gas_chemistry")
    equilibrium = Equilibria(
        LiquidVaporPartitioningStrategy(water_activity=0.75)
    )
    with pytest.raises(NotImplementedError, match="Equilibria"):
        equilibrium.execute(aero, 1.0)
    with pytest.raises(NotImplementedError, match="statistical"):
        equilibrium.prepare(aero, device="cpu", time_step=1.0)
    verified.add("statistical_equilibrium")

    from particula.execution.cohort import SeedCohort
    from particula.execution.crossings import DiameterCrossings

    state = _make_statistical_aerosol()
    before = state.particles.species_mass_inventory.copy()
    for observer in (SeedCohort(0, 1), DiameterCrossings()):
        with pytest.raises(ValueError, match="resolved"):
            observer._validate_batch(state)
    np.testing.assert_array_equal(
        state.particles.species_mass_inventory, before
    )
    verified.add("individual_observations")

    assert verified == rejected_keys


def test_docs_reflect_capability_matrix_and_pruned_rate_mode():
    """User guides document the live capability matrix and omit pruned knob."""
    guide = documentation_path() / "guide"
    support_md = (guide / "gpu/support.md").read_text()
    condensation_md = (guide / "processes/condensation.md").read_text()
    construction_md = (guide / "data-model/construction.md").read_text()

    assert "statistical_gpu_rate_mode" not in support_md
    assert "Statistical particle capability matrix" in support_md
    assert "rank-coarsened subgroup-level quadrature" in condensation_md
    assert "max_subgroups_per_row" in construction_md


def test_documented_statistical_capabilities_match_preflight_matrix():
    """Compare every guide cell with its strategy, including pending cases."""
    guide = (documentation_path() / "guide/gpu/support.md").read_text()
    section = guide.split("## Statistical particle capability matrix", 1)[1]
    table = [
        line
        for line in section.split("###", 1)[0].splitlines()
        if line.startswith("|")
    ]
    axes = (
        "cpu",
        "warp_cpu",
        "cuda",
        "prepared",
        "adaptive",
        "capture",
        "checkpoint",
    )
    header = [
        cell.strip().lower().replace(" ", "_")
        for cell in table[0].strip("|").split("|")
    ]
    assert tuple(header[1:]) == axes
    expected = []
    for entry in STATISTICAL_CAPABILITY_MATRIX:
        statuses = [getattr(entry, axis).replace("_", " ") for axis in axes]
        strategy = entry.strategy.replace(" | ", " + ")
        expected.append([f"`{strategy}`", *statuses])
    cells = [
        [
            "not applicable" if value.strip() == "—" else value.strip()
            for value in line.strip("|").split("|")
        ]
        for line in table[2:]
    ]
    assert cells == expected
