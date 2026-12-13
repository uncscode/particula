"""Parity, validation, capture, and checkpoint tests for statistical algorithm_mode."""

from copy import deepcopy

import numpy as np
import pytest

from particula.dynamics import (
    BrownianCoagulationStrategy,
    ChargedCoagulationStrategy,
    Coagulation,
    CombineCoagulationStrategy,
    CoulombGatti2008KernelStrategy,
    Dilution,
    DilutionStrategy,
    HardSphereKernelStrategy,
    MassCondensation,
    Nucleation,
    SedimentationCoagulationStrategy,
    SphericalWallLossStrategy,
    TurbulentShearCoagulationStrategy,
    VanDerWaalsCoagulationStrategy,
    WallLoss,
)
from particula.dynamics.condensation.tests.statistical_condensation_test import (
    _make_case as _make_condensation_case,
)
from particula.dynamics.ions.statistical import (
    advance_statistical_ions,
)
from particula.dynamics.tests.nucleation_runnable_test import (
    _commit_config,
    _source_config,
)
from particula.dynamics.wall_loss.wall_loss_strategies import (
    ChargedWallLossStrategy,
    CoupledRectangularWallLossStrategy,
)
from particula.execution.checkpoint_io import load_checkpoint, save_checkpoint
from particula.execution.prepared import prepare_simulation
from particula.execution.statistical_coupling import (
    StatisticalCoupling,
    StatisticalIonConfig,
)
from particula.gpu.tests.statistical_coagulation_test import (
    _population as _coag_population,
)
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_singleton_fixture,
)

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    """Run parity tests on both Warp CPU and physical CUDA."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


@pytest.mark.parametrize("bad_mode", ["fast", "OPT", "", None, 1, True])
def test_invalid_algorithm_mode_fails_closed(bad_mode):
    """Invalid algorithm_mode values must raise ValueError across all APIs."""
    cond_proc, cond_state, _ = _make_condensation_case(compressed=True)
    wl_strat = SphericalWallLossStrategy(
        wall_eddy_diffusivity=1e-3,
        chamber_radius=0.5,
        distribution_type="particle_resolved",
    )
    dil_strat = DilutionStrategy(0.1)
    nuc_sc = _source_config()
    nuc_cc = _commit_config()
    coag_strat = BrownianCoagulationStrategy("particle_resolved")

    with pytest.raises(ValueError, match="algorithm_mode"):
        MassCondensation(
            cond_proc.condensation_strategy, algorithm_mode=bad_mode
        )
    with pytest.raises(ValueError, match="algorithm_mode"):
        WallLoss(wl_strat, algorithm_mode=bad_mode)
    with pytest.raises(ValueError, match="algorithm_mode"):
        Dilution(dil_strat, algorithm_mode=bad_mode)
    with pytest.raises(ValueError, match="algorithm_mode"):
        Nucleation(nuc_sc, nuc_cc, algorithm_mode=bad_mode)
    with pytest.raises(ValueError, match="algorithm_mode"):
        Coagulation(coag_strat, algorithm_mode=bad_mode)
    with pytest.raises(ValueError, match="algorithm_mode"):
        StatisticalIonConfig(algorithm_mode=bad_mode)

    from particula.execution.gpu_condensation_ode import GPUCondensationODE

    with pytest.raises(ValueError, match="algorithm_mode"):
        GPUCondensationODE(
            cond_state,
            cond_proc.condensation_strategy,
            device="cpu",
            algorithm_mode=bad_mode,
        )

    from particula.gpu.statistical_coagulation import WarpStatisticalCoagulation
    from particula.gpu.statistical_condensation import (
        WarpStatisticalCondensation,
    )
    from particula.gpu.statistical_loss import WarpStatisticalLoss
    from particula.gpu.statistical_source import WarpStatisticalSource

    fit = _coag_population((10.0, 8.0))
    with pytest.raises(ValueError, match="algorithm_mode"):
        WarpStatisticalCoagulation(fit, device="cpu", algorithm_mode=bad_mode)
    with pytest.raises(ValueError, match="algorithm_mode"):
        WarpStatisticalCondensation(
            cond_state.particles, device="cpu", algorithm_mode=bad_mode
        )
    with pytest.raises(ValueError, match="algorithm_mode"):
        WarpStatisticalLoss(fit, device="cpu", algorithm_mode=bad_mode)
    with pytest.raises(ValueError, match="algorithm_mode"):
        WarpStatisticalSource(fit, device="cpu", algorithm_mode=bad_mode)


def test_direct_carriers_reject_conflicting_algorithm_mode():
    """Direct Warp statistical carriers reject mismatched process/step modes."""
    from particula.gpu.statistical_condensation import (
        WarpStatisticalCondensation,
    )
    from particula.gpu.statistical_loss import WarpStatisticalLoss
    from particula.gpu.statistical_source import WarpStatisticalSource

    fit = _coag_population((10.0, 8.0))
    gas_dev = wp.zeros((fit.n_boxes, 1), dtype=wp.float64, device="cpu")
    loss_carrier = WarpStatisticalLoss(
        fit, device="cpu", algorithm_mode="reference"
    )
    with pytest.raises(ValueError, match="algorithm_mode"):
        loss_carrier.step(
            Dilution(DilutionStrategy(0.1), algorithm_mode="optimized"),
            298.15,
            101325.0,
            1.0,
            gas_concentration=gas_dev,
        )

    src_carrier = WarpStatisticalSource(
        fit, device="cpu", algorithm_mode="reference"
    )
    aerosol = _build_test_aerosol(fit)
    nuc = Nucleation(
        _source_config(), _commit_config(), algorithm_mode="optimized"
    )
    with pytest.raises(ValueError, match="algorithm_mode"):
        src_carrier.nucleate(nuc, aerosol.gas, aerosol.environment, 1.0)

    _, cond_state, _ = _make_condensation_case(compressed=True)
    cond_carrier = WarpStatisticalCondensation(
        cond_state.particles, device="cpu", algorithm_mode="reference"
    )
    with pytest.raises(ValueError, match="algorithm_mode"):
        cond_carrier.step(
            None, 298.15, 101325.0, 1.0, algorithm_mode="optimized"
        )


@pytest.mark.parametrize("sampler", ["full_pairs", "size_first"])
def test_statistical_coagulation_opt_matches_ref(device, sampler):
    """Optimized Brownian full_pairs and size_first match reference tickets and state."""
    fit = _coag_population((12.0, 8.0))
    aerosol = _build_test_aerosol(fit)
    strat = BrownianCoagulationStrategy("particle_resolved")
    p_ref = Coagulation(
        strat,
        algorithm_mode="reference",
        statistical_sampler=sampler,
        statistical_max_events=64,
        statistical_max_pair_evaluations=4096,
    )
    p_opt = Coagulation(
        strat,
        algorithm_mode="optimized",
        statistical_sampler=sampler,
        statistical_max_events=64,
        statistical_max_pair_evaluations=4096,
    )
    with (
        p_ref.prepare(
            aerosol, device=device, time_step=2.0, root_seed=17
        ) as s_ref,
        p_opt.prepare(
            aerosol, device=device, time_step=2.0, root_seed=17
        ) as s_opt,
    ):
        for _ in range(4):
            s_ref.step()
            s_opt.step()
        ref_snap = s_ref.snapshot().particles
        opt_snap = s_opt.snapshot().particles
    for b_ref, b_opt in zip(ref_snap.boxes, opt_snap.boxes, strict=True):
        np.testing.assert_array_equal(b_opt.rng, b_ref.rng)
    np.testing.assert_allclose(
        opt_snap.population, ref_snap.population, rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        opt_snap.species_mass_inventory,
        ref_snap.species_mass_inventory,
        rtol=1e-12,
        atol=0,
    )
    np.testing.assert_allclose(
        opt_snap.charge_inventory, ref_snap.charge_inventory, atol=1e-12
    )


@pytest.mark.parametrize(
    "strategy",
    [
        ChargedCoagulationStrategy(
            "particle_resolved",
            kernel_strategy=CoulombGatti2008KernelStrategy(),
        ),
        ChargedCoagulationStrategy(
            "particle_resolved", kernel_strategy=HardSphereKernelStrategy()
        ),
        CombineCoagulationStrategy(
            strategies=[
                BrownianCoagulationStrategy("particle_resolved"),
                SedimentationCoagulationStrategy("particle_resolved"),
                TurbulentShearCoagulationStrategy(
                    "particle_resolved",
                    turbulent_dissipation=0.01,
                    fluid_density=1.2,
                ),
            ]
        ),
        VanDerWaalsCoagulationStrategy(
            "particle_resolved",
            hamaker_constant=7e-21,
            relative_permittivity=1.0,
        ),
    ],
)
def test_statistical_coagulation_general_mechanisms_opt_matches_ref(
    device, strategy
):
    """Optimized general coagulation mechanisms match reference across steps."""
    fit = _coag_population((10.0, 6.0))
    fit.boxes[0].packet["charge"][1] = 0
    aerosol = _build_test_aerosol(fit)
    p_ref = Coagulation(
        strategy,
        algorithm_mode="reference",
        statistical_max_pair_evaluations=512,
    )
    p_opt = Coagulation(
        strategy,
        algorithm_mode="optimized",
        statistical_max_pair_evaluations=512,
    )
    with (
        p_ref.prepare(
            aerosol, device=device, time_step=0.5, root_seed=31
        ) as s_ref,
        p_opt.prepare(
            aerosol, device=device, time_step=0.5, root_seed=31
        ) as s_opt,
    ):
        s_ref.run(3)
        s_opt.run(3)
        ref_p = s_ref.snapshot().particles
        opt_p = s_opt.snapshot().particles
    for b_ref, b_opt in zip(ref_p.boxes, opt_p.boxes, strict=True):
        np.testing.assert_array_equal(b_opt.rng, b_ref.rng)
    np.testing.assert_allclose(
        opt_p.species_mass_inventory,
        ref_p.species_mass_inventory,
        rtol=1e-12,
        atol=0,
    )
    np.testing.assert_allclose(
        opt_p.population, ref_p.population, rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("reduction", ["serial", "chunked", "auto"])
def test_statistical_condensation_opt_matches_ref_and_checkpoint_guard(
    device, reduction, tmp_path
):
    """Optimized condensation matches reference and rejects cross-mode resume."""
    base, state, _ = _make_condensation_case(compressed=True, pairs=((2, 0),))
    p_ref = MassCondensation(
        base.condensation_strategy, algorithm_mode="reference"
    )
    p_opt = MassCondensation(
        base.condensation_strategy, algorithm_mode="optimized"
    )
    with (
        p_ref.prepare(
            state,
            device=device,
            time_step=2e-5,
            condensation_reduction=reduction,
        ) as s_ref,
        p_opt.prepare(
            state,
            device=device,
            time_step=2e-5,
            condensation_reduction=reduction,
        ) as s_opt,
    ):
        if device.startswith("cuda"):
            s_ref.capture()
            s_opt.capture()
        s_ref.run(3)
        s_opt.run(3)
        r_snap = s_ref.snapshot()
        o_snap = s_opt.snapshot()
        np.testing.assert_allclose(
            o_snap.gas.concentration,
            r_snap.gas.concentration,
            rtol=1e-12,
            atol=1e-24,
        )
        np.testing.assert_allclose(
            o_snap.particles.species_mass_inventory,
            r_snap.particles.species_mass_inventory,
            rtol=1e-12,
            atol=1e-24,
        )
        np.testing.assert_allclose(
            o_snap.particles.water_mass_inventory,
            r_snap.particles.water_mass_inventory,
            rtol=1e-12,
            atol=1e-24,
        )
        path = tmp_path / f"cond_{reduction}.npz"
        save_checkpoint(s_ref.checkpoint(), path)
        saved = load_checkpoint(path)
        with pytest.raises(ValueError):
            p_opt.resume(saved, device=device)
        with p_ref.resume(saved, device=device) as resumed:
            resumed.step()
            s_ref.step()
            np.testing.assert_allclose(
                resumed.snapshot().gas.concentration,
                s_ref.snapshot().gas.concentration,
                rtol=1e-14,
                atol=0,
            )


@pytest.mark.parametrize("survival", ["expected", "binomial"])
@pytest.mark.parametrize(
    "factory",
    [
        lambda m, s: Dilution(
            DilutionStrategy(0.15), algorithm_mode=m, statistical_survival=s
        ),
        lambda m, s: WallLoss(
            SphericalWallLossStrategy(
                wall_eddy_diffusivity=1e-3,
                chamber_radius=0.5,
                distribution_type="particle_resolved",
            ),
            algorithm_mode=m,
            statistical_survival=s,
        ),
        lambda m, s: WallLoss(
            ChargedWallLossStrategy(
                wall_eddy_diffusivity=1e-3,
                chamber_geometry="spherical",
                chamber_radius=0.5,
                wall_electric_field=100.0,
                distribution_type="particle_resolved",
            ),
            algorithm_mode=m,
            statistical_survival=s,
        ),
        lambda m, s: WallLoss(
            CoupledRectangularWallLossStrategy(
                wall_eddy_diffusivity=1e-3,
                chamber_dimensions=(1.0, 1.0, 1.0),
                wall_electric_field=50.0,
                field_axis="x",
                distribution_type="particle_resolved",
            ),
            algorithm_mode=m,
            statistical_survival=s,
        ),
    ],
)
def test_statistical_loss_opt_matches_ref_and_checkpoint_guard(
    device, survival, factory, tmp_path
):
    """Optimized wall loss & dilution match reference and guard checkpoints."""
    resolved = _make_singleton_fixture()
    resolved.population[0, :2] = [144.0, 192.0]
    aerosol = _build_test_aerosol(_fit_test_population(resolved, capacity=4))
    aerosol.gas.concentration[:] = [[2e-6], [5e-6]]
    p_ref = factory("reference", survival)
    p_opt = factory("optimized", survival)
    with (
        p_ref.prepare(
            aerosol, device=device, time_step=2.0, root_seed=41
        ) as s_ref,
        p_opt.prepare(
            aerosol, device=device, time_step=2.0, root_seed=41
        ) as s_opt,
    ):
        s_ref.run(2)
        s_opt.run(2)
        r_snap, o_snap = s_ref.snapshot(), s_opt.snapshot()
        r_diag, o_diag = (
            s_ref.process_diagnostics(),
            s_opt.process_diagnostics(),
        )
        for b_ref, b_opt in zip(
            r_snap.particles.boxes, o_snap.particles.boxes, strict=True
        ):
            np.testing.assert_array_equal(b_opt.rng, b_ref.rng)
        np.testing.assert_allclose(
            o_snap.particles.population,
            r_snap.particles.population,
            rtol=1e-12,
            atol=0,
        )
        np.testing.assert_allclose(
            o_snap.gas.concentration,
            r_snap.gas.concentration,
            rtol=1e-13,
            atol=0,
        )
        for key in r_diag:
            np.testing.assert_allclose(
                o_diag[key], r_diag[key], rtol=1e-12, atol=1e-24
            )
        path = tmp_path / "loss.npz"
        save_checkpoint(s_ref.checkpoint(), path)
        saved = load_checkpoint(path)
        with pytest.raises(ValueError, match="original"):
            p_opt.resume(saved, device=device)
        with p_ref.resume(saved, device=device) as resumed:
            resumed.step()
            s_ref.step()
            np.testing.assert_allclose(
                resumed.snapshot().particles.population,
                s_ref.snapshot().particles.population,
                rtol=1e-14,
                atol=0,
            )


def test_statistical_nucleation_opt_matches_ref_and_checkpoint_guard(
    device, tmp_path
):
    """Optimized statistical nucleation matches reference and guards checkpoints."""
    from particula.dynamics.nucleation.tests.statistical_source_test import (
        _scarce_case,
    )

    base_nuc, state, _ = _scarce_case()
    p_ref = Nucleation(
        base_nuc.source_config,
        base_nuc.commit_config,
        algorithm_mode="reference",
    )
    p_opt = Nucleation(
        base_nuc.source_config,
        base_nuc.commit_config,
        algorithm_mode="optimized",
    )
    with (
        p_ref.prepare(state, device=device, time_step=0.1) as s_ref,
        p_opt.prepare(state, device=device, time_step=0.1) as s_opt,
    ):
        s_ref.run(2)
        s_opt.run(2)
        np.testing.assert_allclose(
            s_opt.snapshot().gas.concentration,
            s_ref.snapshot().gas.concentration,
            rtol=1e-13,
            atol=0,
        )
        np.testing.assert_allclose(
            s_opt.snapshot().particles.population,
            s_ref.snapshot().particles.population,
            rtol=1e-13,
            atol=0,
        )
        path = tmp_path / "nuc.npz"
        save_checkpoint(s_ref.checkpoint(), path)
        saved = load_checkpoint(path)
        with pytest.raises(ValueError, match="original"):
            p_opt.resume(saved, device=device)
        with p_ref.resume(saved, device=device) as resumed:
            resumed.step()
            s_ref.step()
            np.testing.assert_allclose(
                resumed.snapshot().particles.population,
                s_ref.snapshot().particles.population,
                rtol=1e-14,
                atol=0,
            )


def test_statistical_ions_and_coupled_pipeline_opt_matches_ref(
    device, tmp_path
):
    """Optimized statistical ions and coupled pipeline match reference exactly."""
    from particula.execution.tests.statistical_coupling_test import (
        _inventory,
        _parcel,
    )

    state = _parcel(charge=(0, 1), count=8.0)
    state.particles.volume[:] = 1e-13
    ions = _inventory(state, [20, 20, 0])

    # 1. Direct advance_statistical_ions parity
    a_ref = deepcopy(state)
    a_opt = deepcopy(state)
    r_ref = advance_statistical_ions(
        a_ref,
        ions,
        0.5,
        production_rate=1e13,
        max_events=64,
        device=device,
        algorithm_mode="reference",
    )
    r_opt = advance_statistical_ions(
        a_opt,
        ions,
        0.5,
        production_rate=1e13,
        max_events=64,
        device=device,
        algorithm_mode="optimized",
    )
    np.testing.assert_array_equal(
        a_opt.particles.boxes[0].rng, a_ref.particles.boxes[0].rng
    )
    np.testing.assert_allclose(
        r_opt.inventory.counts, r_ref.inventory.counts, rtol=1e-13, atol=0
    )

    # 2. Coupled pipeline (Coagulation + WallLoss + Ions) with capture & checkpoint guard
    wl = SphericalWallLossStrategy(
        wall_eddy_diffusivity=1e-3,
        # Keep fractional ion transfers after wall loss large enough to
        # resolve against the accumulated ledger at 1e-10 relative error.
        chamber_radius=0.025,
        distribution_type="particle_resolved",
    )
    coag_strat = BrownianCoagulationStrategy("particle_resolved")
    procs_ref = (
        Coagulation(coag_strat, algorithm_mode="reference"),
        WallLoss(
            wl, algorithm_mode="reference", statistical_survival="expected"
        ),
    )
    procs_opt = (
        Coagulation(coag_strat, algorithm_mode="optimized"),
        WallLoss(
            wl, algorithm_mode="optimized", statistical_survival="expected"
        ),
    )
    coup_ref = StatisticalCoupling(
        ions,
        StatisticalIonConfig(
            production_rate=1e13, max_events=128, algorithm_mode="reference"
        ),
    )
    coup_opt = StatisticalCoupling(
        ions,
        StatisticalIonConfig(
            production_rate=1e13, max_events=128, algorithm_mode="optimized"
        ),
    )
    with (
        prepare_simulation(
            procs_ref,
            state,
            device=device,
            time_step=0.1,
            root_seed=9,
            statistical_coupling=coup_ref,
            statistical_capacity=128,
        ) as s_ref,
        prepare_simulation(
            procs_opt,
            state,
            device=device,
            time_step=0.1,
            root_seed=9,
            statistical_coupling=coup_opt,
            statistical_capacity=128,
        ) as s_opt,
    ):
        if device.startswith("cuda"):
            s_ref.capture()
            s_opt.capture()
        s_ref.run(2)
        s_opt.run(2)
        np.testing.assert_allclose(
            s_opt.ion_inventory.counts,
            s_ref.ion_inventory.counts,
            rtol=1e-12,
            atol=0,
        )
        np.testing.assert_allclose(
            s_opt.snapshot().particles.population,
            s_ref.snapshot().particles.population,
            rtol=1e-12,
            atol=0,
        )
        path = tmp_path / "pipe.npz"
        save_checkpoint(s_ref.checkpoint(), path)
        saved = load_checkpoint(path)
        with pytest.raises(ValueError, match="configuration"):
            from particula.execution.prepared_checkpoint import (
                resume_simulation,
            )

            resume_simulation(procs_opt, saved, device=device)


@pytest.mark.parametrize("method", ["rk23", "ros3"])
def test_adaptive_statistical_condensation_opt_matches_ref(device, method):
    """Optimized GPUCondensationODE & GPUResidentCondensation match reference."""
    from particula.execution.gpu_condensation_ode import GPUCondensationODE
    from particula.execution.gpu_resident_condensation import (
        GPUResidentCondensation,
    )

    base, state, _ = _make_condensation_case(compressed=True, pairs=((2, 0),))
    s_ref = GPUCondensationODE(
        state,
        base.condensation_strategy,
        device=device,
        method=method,
        first_step=1e-6,
        algorithm_mode="reference",
    )
    s_opt = GPUCondensationODE(
        state,
        base.condensation_strategy,
        device=device,
        method=method,
        first_step=1e-6,
        algorithm_mode="optimized",
    )
    while s_ref.time < 2e-5:
        s_ref.step(2e-5)
    while s_opt.time < 2e-5:
        s_opt.step(2e-5)
    np.testing.assert_allclose(
        s_opt.snapshot().gas.concentration,
        s_ref.snapshot().gas.concentration,
        rtol=1e-12,
        atol=1e-24,
    )
    np.testing.assert_allclose(
        s_opt.snapshot().particles.water_mass_inventory,
        s_ref.snapshot().particles.water_mass_inventory,
        rtol=1e-12,
        atol=1e-24,
    )
    if device.startswith("cuda") and wp.is_conditional_graph_supported():
        r_ref = GPUResidentCondensation(
            state,
            base.condensation_strategy,
            device=device,
            method=method,
            first_step=1e-6,
            algorithm_mode="reference",
        )
        r_opt = GPUResidentCondensation(
            state,
            base.condensation_strategy,
            device=device,
            method=method,
            first_step=1e-6,
            algorithm_mode="optimized",
        )
        r_ref.advance(2e-5)
        r_opt.advance(2e-5)
        np.testing.assert_allclose(
            r_opt.snapshot().gas.concentration,
            r_ref.snapshot().gas.concentration,
            rtol=1e-12,
            atol=1e-24,
        )
        np.testing.assert_allclose(
            r_opt.snapshot().particles.water_mass_inventory,
            r_ref.snapshot().particles.water_mass_inventory,
            rtol=1e-12,
            atol=1e-24,
        )


@pytest.mark.parametrize("case", ["bulk", "uptake"])
def test_statistical_chemistry_opt_matches_ref_and_guards_resume(
    device, case, tmp_path
):
    """Optimized StatisticalChemistry matches reference and guards resume."""
    from particula.dynamics.chemistry.resolved import ResolvedChemistry
    from particula.dynamics.chemistry.statistical import StatisticalChemistry
    from particula.dynamics.chemistry.tests.resolved_test import experiment
    from particula.dynamics.chemistry.tests.statistical_test import _fit
    from particula.execution.checkpoint_io import (
        load_checkpoint,
        save_checkpoint,
    )

    state, resolved, columns = experiment(case)
    base_proc = _fit(state, resolved, columns)
    with pytest.raises(ValueError, match="algorithm_mode"):
        StatisticalChemistry(
            base_proc.bound, resolved.solver, algorithm_mode="invalid"
        )
    with pytest.raises(ValueError, match="algorithm_mode"):
        ResolvedChemistry(
            resolved.bound, resolved.solver, algorithm_mode="invalid"
        )

    proc_ref = StatisticalChemistry(
        base_proc.bound, resolved.solver, algorithm_mode="reference"
    )
    proc_opt = StatisticalChemistry(
        base_proc.bound, resolved.solver, algorithm_mode="optimized"
    )
    with (
        proc_ref.prepare(state, device=device, time_step=0.125) as s_ref,
        proc_opt.prepare(state, device=device, time_step=0.125) as s_opt,
    ):
        if device.startswith("cuda"):
            s_ref.capture()
            s_opt.capture()
        s_ref.run(2)
        s_opt.run(2)
        res_ref = s_ref.snapshot()
        res_opt = s_opt.snapshot()
        np.testing.assert_allclose(
            res_opt.gas.concentration,
            res_ref.gas.concentration,
            rtol=1e-10,
            atol=1e-24,
        )
        np.testing.assert_allclose(
            res_opt.particles.species_mass_inventory,
            res_ref.particles.species_mass_inventory,
            rtol=1e-10,
            atol=1e-24,
        )
        path = tmp_path / f"stat_chem_{case}.pcr"
        save_checkpoint(s_ref.checkpoint(), path)
        saved = load_checkpoint(path)
        with pytest.raises(ValueError, match="configuration|mismatch|plan"):
            proc_opt.resume(saved)


def test_multiblock_chemistry_matches_reference(device):
    """Multi-block CUDA conditional-graph chemistry (>=1024 slots) matches ref."""
    from particula import ProcessRegistry
    from particula.aerosol import Aerosol
    from particula.dynamics.chemistry.resolved import ResolvedChemistry
    from particula.dynamics.chemistry.resolved_adapter import (
        ResolvedChemistryAdapter,
    )
    from particula.dynamics.chemistry.resolved_binding import ResolvedBinding
    from particula.dynamics.chemistry.tests.resolved_test import experiment
    from particula.gas import EnvironmentData, GasData
    from particula.particles import ParticleData

    state0, resolved0, _ = experiment("uptake")
    rng = np.random.default_rng(123)
    perm = [1, 2, 3, 0]
    dens = state0.particles.density[perm].copy()
    base_m = np.maximum(state0.particles.masses[0, 0, perm], 1e-18)
    n_particles = 1280
    masses = base_m[None, None, :] * (
        rng.lognormal(0.0, 0.3, size=(1, n_particles, 1)) ** 3
    )
    particles = ParticleData(
        masses=masses,
        population=np.ones((1, n_particles)),
        charge=np.zeros((1, n_particles)),
        density=dens,
        volume=np.array([1e-6]),
        distribution_type="particle_resolved",
    )
    gas = GasData(
        name=list(state0.gas.name),
        molar_mass=state0.gas.molar_mass.copy(),
        concentration=state0.gas.concentration[:1].copy(),
        partitioning=state0.gas.partitioning.copy(),
    )
    env = EnvironmentData(
        temperature=state0.environment.temperature[:1].copy(),
        pressure=state0.environment.pressure[:1].copy(),
        saturation_ratio=state0.environment.saturation_ratio[:1].copy(),
    )
    aerosol = Aerosol(particles=particles, gas=gas, environment=env)
    binding = ResolvedBinding.from_materials(
        resolved0.bound.mechanism,
        gas,
        dens,
        {"particle:Q": 0, "particle:P": 2},
        None,
    )
    reg = ProcessRegistry()
    reg.register(ResolvedChemistry, ResolvedChemistryAdapter())
    proc_ref = ResolvedChemistry(
        binding, resolved0.solver, algorithm_mode="reference"
    )
    proc_opt = ResolvedChemistry(
        binding, resolved0.solver, algorithm_mode="optimized"
    )
    with (
        proc_ref.prepare(
            aerosol, device=device, time_step=0.1, process_registry=reg
        ) as s_ref,
        proc_opt.prepare(
            aerosol, device=device, time_step=0.1, process_registry=reg
        ) as s_opt,
    ):
        s_ref.step()
        s_opt.step()
        if device.startswith("cuda"):
            s_ref.capture()
            s_opt.capture()
        s_ref.step()
        s_opt.step()
        r_ref, r_opt = s_ref.snapshot(), s_opt.snapshot()
        np.testing.assert_allclose(
            r_opt.gas.concentration,
            r_ref.gas.concentration,
            rtol=1e-12,
            atol=1e-24,
        )
        np.testing.assert_allclose(
            r_opt.particles.masses,
            r_ref.particles.masses,
            rtol=1e-12,
            atol=1e-24,
        )


def test_combined_mean_settling_multi_event_matches_reference(device):
    """Linear-in-rho_s multi-event B+S+T matches reference over collisions."""
    from particula.dynamics import (
        BrownianCoagulationStrategy,
        Coagulation,
        CombineCoagulationStrategy,
        SedimentationCoagulationStrategy,
        TurbulentShearCoagulationStrategy,
    )

    fit = _coag_population((16.0, 12.0))
    aerosol = _build_test_aerosol(fit)
    strat = CombineCoagulationStrategy(
        [
            BrownianCoagulationStrategy("particle_resolved"),
            SedimentationCoagulationStrategy("particle_resolved"),
            TurbulentShearCoagulationStrategy(
                "particle_resolved",
                turbulent_dissipation=1e-3,
                fluid_density=1.2,
            ),
        ]
    )
    p_ref = Coagulation(
        strat,
        algorithm_mode="reference",
        statistical_max_events=256,
        statistical_max_pair_evaluations=4096,
    )
    p_opt = Coagulation(
        strat,
        algorithm_mode="optimized",
        statistical_max_events=256,
        statistical_max_pair_evaluations=4096,
    )
    with (
        p_ref.prepare(
            aerosol, device=device, time_step=5.0, root_seed=19
        ) as s_ref,
        p_opt.prepare(
            aerosol, device=device, time_step=5.0, root_seed=19
        ) as s_opt,
    ):
        s_ref.run(3)
        s_opt.run(3)
        r_ref, r_opt = s_ref.snapshot(), s_opt.snapshot()
        for b_ref, b_opt in zip(
            r_ref.particles.boxes, r_opt.particles.boxes, strict=True
        ):
            np.testing.assert_array_equal(b_opt.rng, b_ref.rng)
        np.testing.assert_allclose(
            r_opt.particles.species_mass_inventory,
            r_ref.particles.species_mass_inventory,
            rtol=1e-12,
            atol=1e-24,
        )


@pytest.mark.parametrize(
    "kernel_cls",
    [
        "HardSphereKernelStrategy",
        "CoulombDyachkov2007KernelStrategy",
        "CoulombGatti2008KernelStrategy",
        "CoulombGopalakrishnan2012KernelStrategy",
    ],
)
def test_all_charged_models_multi_event_matches_reference(device, kernel_cls):
    """All charged models match reference across multi-event trajectories."""
    from particula.dynamics import (
        ChargedCoagulationStrategy,
        Coagulation,
        CoulombDyachkov2007KernelStrategy,
        CoulombGatti2008KernelStrategy,
        CoulombGopalakrishnan2012KernelStrategy,
    )
    from particula.dynamics.coagulation.charged_kernel_strategy import (
        HardSphereKernelStrategy,
    )

    registry = {
        "HardSphereKernelStrategy": HardSphereKernelStrategy,
        "CoulombDyachkov2007KernelStrategy": CoulombDyachkov2007KernelStrategy,
        "CoulombGatti2008KernelStrategy": CoulombGatti2008KernelStrategy,
        "CoulombGopalakrishnan2012KernelStrategy": (
            CoulombGopalakrishnan2012KernelStrategy
        ),
    }
    fit = _coag_population((16.0, 12.0))
    fit.boxes[0].packet["charge"][1] = 0
    aerosol = _build_test_aerosol(fit)
    strat = ChargedCoagulationStrategy(
        "particle_resolved", kernel_strategy=registry[kernel_cls]()
    )
    p_ref = Coagulation(
        strat,
        algorithm_mode="reference",
        statistical_max_events=256,
        statistical_max_pair_evaluations=4096,
    )
    p_opt = Coagulation(
        strat,
        algorithm_mode="optimized",
        statistical_max_events=256,
        statistical_max_pair_evaluations=4096,
    )
    with (
        p_ref.prepare(
            aerosol, device=device, time_step=2.0, root_seed=23
        ) as s_ref,
        p_opt.prepare(
            aerosol, device=device, time_step=2.0, root_seed=23
        ) as s_opt,
    ):
        s_ref.run(3)
        s_opt.run(3)
        r_ref, r_opt = s_ref.snapshot(), s_opt.snapshot()
        for b_ref, b_opt in zip(
            r_ref.particles.boxes, r_opt.particles.boxes, strict=True
        ):
            np.testing.assert_array_equal(b_opt.rng, b_ref.rng)
        np.testing.assert_allclose(
            r_opt.particles.species_mass_inventory,
            r_ref.particles.species_mass_inventory,
            rtol=1e-12,
            atol=1e-24,
        )
