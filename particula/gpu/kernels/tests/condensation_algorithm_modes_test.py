"""Verify fixed-step and adaptive GPU condensation algorithm modes (issue #1867)."""

import numpy as np
import pytest

import particula as par
from particula._cpu_batch import detached
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.execution.condensation_ode import CondensationODE
from particula.execution.gpu_condensation_ode import GPUCondensationODE
from particula.execution.gpu_resident_condensation import (
    GPUResidentCondensation,
)
from particula.execution.gpu_restart import (
    checkpoint_gpu_condensation,
    load_gpu_checkpoint,
    resume_gpu_condensation,
    save_gpu_checkpoint,
)
from particula.util.constants import GAS_CONSTANT

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Run on Warp CPU everywhere and real CUDA when available."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _multivapor_case(
    boxes=2,
    slots=64,
    n_mat=4,
    n_vol=4,
    *,
    ratio=2.0,
    sparse=False,
    permute=False,
    latent=False,
):
    """Construct a closed multi-vapor resolved box with unequal box volumes."""
    radii = np.geomspace(70e-9, 240e-9, slots)
    density = np.linspace(1000.0, 1450.0, n_mat)
    masses_1 = (4.0 * np.pi / 3.0) * radii[:, None] ** 3 * density / n_mat
    masses = np.broadcast_to(masses_1, (boxes, slots, n_mat)).copy()
    pop = np.ones((boxes, slots), dtype=np.float64)
    if sparse:
        pop[:, ::3] = 0.0
        masses[:, ::3, :] = 0.0
    volumes = np.linspace(1.0, 2.0, boxes) * (slots / 1e10)
    particles = par.particles.create_resolved_particle_data(
        masses=masses,
        density=density,
        population=pop,
        volume=volumes,
        charge=np.ones((boxes, slots), dtype=np.float64),
    )
    molar = np.linspace(0.018, 0.14, n_mat)
    if permute and n_vol >= 2:
        pairs = tuple((n_vol - 1 - i, i) for i in range(n_vol))
        gas_molar = np.array([molar[n_vol - 1 - i] for i in range(n_vol)])
    else:
        pairs = tuple((i, i) for i in range(n_vol))
        gas_molar = molar[:n_vol].copy()

    temp = 298.15
    vp_vals = np.geomspace(0.01, 0.08, n_vol)
    moles = density / molar
    acts = moles / moles.sum()
    conc = np.empty((boxes, n_vol), dtype=np.float64)
    for g_idx, p_idx in pairs:
        eq_c = (
            acts[p_idx]
            * vp_vals[g_idx]
            * gas_molar[g_idx]
            / (GAS_CONSTANT * temp)
        )
        conc[:, g_idx] = ratio * eq_c
    names = tuple(f"V{i}" for i in range(n_vol))
    gas = par.gas.GasData(
        name=list(names),
        molar_mass=gas_molar,
        concentration=conc,
        partitioning=np.ones(n_vol, dtype=bool),
    )
    env = par.gas.EnvironmentData(
        temperature=np.full(boxes, temp),
        pressure=np.full(boxes, 101325.0),
        saturation_ratio=np.full((boxes, n_vol), ratio),
    )
    aerosol = par.Aerosol(particles=particles, gas=gas, environment=env)
    cls = (
        par.dynamics.CondensationLatentHeat
        if latent
        else par.dynamics.CondensationIsothermal
    )
    kwargs = dict(
        molar_mass=gas_molar,
        diffusion_coefficient=np.linspace(2.4e-5, 1.2e-5, n_vol),
        accommodation_coefficient=np.linspace(1.0, 0.75, n_vol),
        activity_strategy=par.particles.ActivityIdealMolar(molar_mass=molar),
        surface_strategy=par.particles.SurfaceStrategyVolume(
            surface_tension=np.linspace(0.072, 0.045, n_mat),
            density=1000.0,
        ),
        vapor_pressure_strategy=par.gas.ConstantVaporPressureStrategy(vp_vals),
        species_map=CondensationSpeciesMap(names, pairs),
    )
    if latent:
        kwargs["latent_heat"] = 2.26e6
    if latent == "separate":
        kwargs["heat_transition_factor"] = np.linspace(0.3, 0.9, n_vol)
    return aerosol, cls(**kwargs)


@pytest.mark.parametrize("reduction", ["serial", "chunked"])
@pytest.mark.parametrize("latent", [False, True, "separate"])
def test_multivapor_fixed_step_modes_match_cpu_and_conserve(
    device, reduction, latent
):
    """Verify multi-vapor GPU reference, optimized, and mixed_precision vs CPU."""
    base, strategy = _multivapor_case(
        boxes=2,
        slots=96,
        n_mat=5,
        n_vol=4,
        ratio=1.8,
        sparse=True,
        permute=True,
        latent=latent,
    )
    dt = 2e-4
    cpu_ref = detached(base)
    par.dynamics.MassCondensation(strategy, algorithm_mode="reference").execute(
        cpu_ref, time_step=dt, sub_steps=4
    )

    snaps = {}
    for mode in ("reference", "optimized", "mixed_precision"):
        proc = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
        with proc.prepare(
            base, time_step=dt, device=device, condensation_reduction=reduction
        ) as sim:
            if device != "cpu":
                sim.capture()
            sim.step()
            snaps[mode] = sim.snapshot()

    # Exact FP64 parity between GPU reference, GPU optimized, and CPU reference.
    for mode in ("reference", "optimized"):
        np.testing.assert_allclose(
            snaps[mode].particles.masses,
            cpu_ref.particles.masses,
            rtol=1e-11,
            atol=1e-30,
        )
        np.testing.assert_allclose(
            snaps[mode].gas.concentration,
            cpu_ref.gas.concentration,
            rtol=1e-11,
            atol=1e-28,
        )
        # Inert 5th material lane and vacant slots stay untouched.
        np.testing.assert_array_equal(
            snaps[mode].particles.masses[..., 4], base.particles.masses[..., 4]
        )
        np.testing.assert_array_equal(
            snaps[mode].particles.population, base.particles.population
        )

    # Mixed precision meets tight relative tolerance and exact FP64 conservation.
    np.testing.assert_allclose(
        snaps["mixed_precision"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=2e-5,
        atol=1e-28,
    )
    np.testing.assert_allclose(
        snaps["mixed_precision"].gas.concentration,
        snaps["reference"].gas.concentration,
        rtol=2e-5,
        atol=1e-26,
    )
    weights = base.particles.population / base.particles.volume[:, None]
    for mode in ("reference", "optimized", "mixed_precision"):
        for g_idx, p_idx in strategy.species_map.gas_to_particle:
            before = (
                np.sum(base.particles.masses[..., p_idx] * weights, axis=1)
                + base.gas.concentration[:, g_idx]
            )
            after = (
                np.sum(
                    snaps[mode].particles.masses[..., p_idx] * weights, axis=1
                )
                + snaps[mode].gas.concentration[:, g_idx]
            )
            np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-28)


@pytest.mark.parametrize("reduction", ["serial", "chunked"])
@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
def test_failed_step_does_not_reuse_latent_energy(device, reduction, mode):
    """A queued failure must not turn the last transfer into new energy."""
    # Two mapped vapors exercise the general reduction even on small CUDA
    # boxes. No unmapped lane forces the transfer buffer to be cleared.
    base, strategy = _multivapor_case(n_mat=2, n_vol=2, latent=True)
    process = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
    with process.prepare(
        base, time_step=2e-4, device=device, condensation_reduction=reduction
    ) as sim:
        if device != "cpu":
            sim.capture()
        sim.step()
        sim.synchronize()
        call = sim._bindings["condensation"].prepared
        assert np.any(call.energy_transfer.numpy() != 0.0)
        # Simulate a preceding operation latching a device error before the
        # second step. Read the scratch directly because diagnostics fault.
        with sim._scope():
            sim._device_failure.fill_(100)
        sim.step()
        with pytest.raises(ValueError, match="failure 100"):
            sim.synchronize()
        np.testing.assert_array_equal(call.energy_transfer.numpy(), 0.0)


def test_gpu_fixed_step_equilibrium_evaporation_and_restart_guards(device):
    """Verify near-equilibrium sign reversal, full evaporation, and mode guard."""
    # 1) Kelvin sign reversal: small droplets evaporate while large grow.
    base, strategy = _multivapor_case(
        boxes=2, slots=64, n_mat=2, n_vol=2, ratio=1.015
    )
    snaps = {}
    for mode in ("reference", "optimized", "mixed_precision"):
        proc = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
        with proc.prepare(
            base,
            time_step=5e-4,
            device=device,
            condensation_reduction="chunked",
        ) as sim:
            sim.run(4)
            saved = sim.checkpoint()
            if device != "cpu":
                sim.capture()
            sim.run(4)
            expected = sim.snapshot()
        with proc.resume(saved) as cont:
            cont.run(4)
            resumed = cont.snapshot()
        np.testing.assert_array_equal(
            resumed.particles.masses, expected.particles.masses
        )
        np.testing.assert_array_equal(
            resumed.gas.concentration, expected.gas.concentration
        )
        snaps[mode] = expected
        # Cross-mode resume must fail explicitly.
        other = "reference" if mode != "reference" else "mixed_precision"
        with pytest.raises(ValueError, match="configuration/order differs"):
            par.dynamics.MassCondensation(
                strategy, algorithm_mode=other
            ).resume(saved)

    np.testing.assert_allclose(
        snaps["optimized"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=1e-12,
        atol=1e-30,
    )
    # Verify both growth and evaporation occurred in the same population.
    delta_m = (
        snaps["optimized"].particles.masses[..., 0]
        - base.particles.masses[..., 0]
    )
    assert np.any(delta_m > 0.0) and np.any(delta_m < 0.0)

    # 2) Full evaporation retires slots across all three modes.
    evap_base, evap_strat = _multivapor_case(
        boxes=1, slots=32, n_mat=2, n_vol=2, ratio=0.0
    )
    evap_strat.vapor_pressure_strategy = par.gas.ConstantVaporPressureStrategy(
        np.array([1e6, 1e6])
    )
    for mode in ("reference", "optimized", "mixed_precision"):
        proc = par.dynamics.MassCondensation(evap_strat, algorithm_mode=mode)
        with proc.prepare(
            evap_base,
            time_step=1.0,
            device=device,
            condensation_reduction="chunked",
        ) as sim:
            sim.step()
            done = sim.snapshot()
        assert np.all(done.particles.masses == 0.0)
        assert np.all(done.particles.population == 0.0)
        assert np.all(done.particles.charge == 0.0)


@pytest.mark.parametrize("method", ["rk23", "ros3"])
def test_multivapor_adaptive_cpu_gpu_and_resident_parity(
    device, method, tmp_path
):
    """Validate 4-vapor adaptive RK23/ROS3 across CPU, GPU ODE, and Resident."""
    base, strategy = _multivapor_case(
        boxes=2,
        slots=32,
        n_mat=4,
        n_vol=4,
        ratio=1.6,
        sparse=True,
        permute=True,
    )
    horizon = 0.02
    cpu_opt = CondensationODE(
        base, strategy, method=method, rtol=1e-6, algorithm_mode="optimized"
    )
    while cpu_opt.time < horizon:
        cpu_opt.step(horizon)
    expected = cpu_opt.snapshot()

    for mode in ("reference", "optimized"):
        gpu_ode = GPUCondensationODE(
            base,
            strategy,
            device=device,
            method=method,
            rtol=1e-6,
            algorithm_mode=mode,
        )
        while gpu_ode.time < horizon / 2:
            gpu_ode.step(horizon / 2)
        ckpt_path = tmp_path / f"adaptive-{method}-{mode}.pcr"
        save_gpu_checkpoint(checkpoint_gpu_condensation(gpu_ode), ckpt_path)
        while gpu_ode.time < horizon:
            gpu_ode.step(horizon)
        actual = gpu_ode.snapshot()

        loaded = load_gpu_checkpoint(ckpt_path)
        restored = resume_gpu_condensation(loaded, strategy, device=device)
        while restored.time < horizon:
            restored.step(horizon)
        resumed = restored.snapshot()

        np.testing.assert_allclose(
            actual.particles.masses,
            expected.particles.masses,
            rtol=5e-5,
            atol=1e-26,
        )
        np.testing.assert_allclose(
            actual.gas.concentration,
            expected.gas.concentration,
            rtol=5e-5,
            atol=1e-24,
        )
        np.testing.assert_allclose(
            resumed.particles.masses,
            actual.particles.masses,
            rtol=1e-11,
            atol=1e-30,
        )

    if device != "cpu":
        for mode in ("reference", "optimized"):
            resident = GPUResidentCondensation(
                base,
                strategy,
                device=device,
                method=method,
                rtol=1e-6,
                algorithm_mode=mode,
            )
            resident.advance(horizon)
            res_snap = resident.snapshot()
            np.testing.assert_allclose(
                res_snap.particles.masses,
                expected.particles.masses,
                rtol=5e-5,
                atol=1e-26,
            )
            np.testing.assert_allclose(
                res_snap.gas.concentration,
                expected.gas.concentration,
                rtol=5e-5,
                atol=1e-24,
            )


def test_fixed_step_time_evolution_converges_to_adaptive_oracle(device):
    """Check multi-step timestep refinement of GPU modes against CPU ODE oracle."""
    base, strategy = _multivapor_case(
        boxes=1, slots=48, n_mat=4, n_vol=4, ratio=1.8
    )
    horizon = 0.008
    oracle_ode = CondensationODE(
        base, strategy, method="ros3", rtol=1e-9, algorithm_mode="optimized"
    )
    while oracle_ode.time < horizon:
        oracle_ode.step(horizon)
    oracle = oracle_ode.snapshot()

    errors = {}
    for steps in (4, 16):
        dt = horizon / steps
        for mode in ("reference", "optimized", "mixed_precision"):
            proc = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
            with proc.prepare(
                base,
                time_step=dt,
                device=device,
                condensation_reduction="chunked",
            ) as sim:
                sim.run(steps)
                snap = sim.snapshot()
            rel_err = float(
                np.max(
                    np.abs(snap.particles.masses - oracle.particles.masses)
                    / np.maximum(oracle.particles.masses, 1e-30)
                )
            )
            errors[(steps, mode)] = rel_err

    # Refining dt by 4x must reduce temporal discretization error substantially.
    for mode in ("reference", "optimized", "mixed_precision"):
        assert errors[(16, mode)] < errors[(4, mode)] * 0.4
        assert errors[(16, mode)] < 1e-3
    assert abs(errors[(16, "optimized")] - errors[(16, "reference")]) < 1e-11


def test_gpu_kappa_bat_weighted_and_preflight_boundaries(device):
    """Verify kappa, BAT, weighted surface tension, and statistical rejection."""
    # Kappa + composition-weighted surface tension across all 3 modes.
    radii = np.geomspace(80e-9, 200e-9, 64)
    density = np.array([1000.0, 1000.0])
    masses = np.broadcast_to(
        (4.0 * np.pi / 3.0) * radii[:, None] ** 3 * density / 2.0, (1, 64, 2)
    ).copy()
    particles = par.particles.create_resolved_particle_data(
        masses=masses, density=density, population=1.0, volume=1e-6
    )
    gas = par.gas.GasData(
        name=["H2O"],
        molar_mass=np.array([0.018015]),
        concentration=np.array([[0.025]]),
        partitioning=np.array([True]),
    )
    env = par.gas.EnvironmentData(
        temperature=np.array([298.15]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.array([[1.08]]),
    )
    base = par.Aerosol(particles=particles, gas=gas, environment=env)
    kappa_strat = par.dynamics.CondensationIsothermal(
        molar_mass=0.018015,
        diffusion_coefficient=2.4e-5,
        accommodation_coefficient=1.0,
        activity_strategy=par.particles.ActivityKappaParameter(
            kappa=np.array([0.0, 0.3]),
            density=density,
            molar_mass=np.array([0.018015, 0.1]),
            water_index=0,
        ),
        surface_strategy=par.particles.SurfaceStrategyVolume(
            surface_tension=np.array([0.072, 0.04]),
            density=1000.0,
            phase_index=np.array([0, 0]),
        ),
        vapor_pressure_strategy=par.gas.WaterBuckStrategy(),
        species_map=CondensationSpeciesMap(("H2O",), ((0, 0),)),
    )
    out = {}
    for mode in ("reference", "optimized", "mixed_precision"):
        proc = par.dynamics.MassCondensation(kappa_strat, algorithm_mode=mode)
        with proc.prepare(
            base,
            time_step=1e-4,
            device=device,
            condensation_reduction="chunked",
        ) as sim:
            sim.step()
            out[mode] = sim.snapshot()
    np.testing.assert_allclose(
        out["optimized"].particles.masses,
        out["reference"].particles.masses,
        rtol=1e-12,
        atol=1e-30,
    )
    np.testing.assert_allclose(
        out["mixed_precision"].particles.masses,
        out["reference"].particles.masses,
        rtol=2e-5,
        atol=1e-28,
    )

    # BAT 2-vapor across all 3 modes.
    bat_gas = par.gas.GasData(
        name=["H2O", "ORG"],
        molar_mass=np.array([0.01801528, 0.15]),
        concentration=np.array([[0.025, 1e-6]]),
        partitioning=np.array([True, True]),
    )
    bat_env = par.gas.EnvironmentData(
        temperature=np.array([298.15]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.array([[1.08, 2.0]]),
    )
    bat_base = par.Aerosol(
        particles=particles, gas=bat_gas, environment=bat_env
    )
    bat_strat = par.dynamics.CondensationIsothermal(
        molar_mass=np.array([0.01801528, 0.15]),
        diffusion_coefficient=np.array([2.4e-5, 1.0e-5]),
        accommodation_coefficient=np.array([1.0, 0.8]),
        activity_strategy=par.particles.ActivityBAT(0.15, 0.6, 1000.0),
        surface_strategy=par.particles.SurfaceStrategyVolume(
            surface_tension=0.072, density=1000.0
        ),
        vapor_pressure_strategy=[
            par.gas.WaterBuckStrategy(),
            par.gas.ConstantVaporPressureStrategy(0.01),
        ],
        species_map=CondensationSpeciesMap(("H2O", "ORG"), ((0, 0), (1, 1))),
    )
    bat_out = {}
    for mode in ("reference", "optimized", "mixed_precision"):
        proc = par.dynamics.MassCondensation(bat_strat, algorithm_mode=mode)
        with proc.prepare(
            bat_base,
            time_step=1e-4,
            device=device,
            condensation_reduction="chunked",
        ) as sim:
            sim.step()
            bat_out[mode] = sim.snapshot()
    np.testing.assert_allclose(
        bat_out["optimized"].particles.masses,
        bat_out["reference"].particles.masses,
        rtol=1e-12,
        atol=1e-30,
    )
    np.testing.assert_allclose(
        bat_out["mixed_precision"].particles.masses,
        bat_out["reference"].particles.masses,
        rtol=2e-5,
        atol=1e-28,
    )

    # Statistical GPU condensation must explicitly reject mixed_precision.
    stat_particles = par.particles.StatisticalParticleData.from_resolved(
        particles, species=("dry",), water_index=0
    )
    stat_aerosol = par.Aerosol(
        particles=stat_particles, gas=gas, environment=env
    )
    mp_proc = par.dynamics.MassCondensation(
        kappa_strat, algorithm_mode="mixed_precision", statistical_water_index=0
    )
    with pytest.raises(ValueError, match="algorithm_mode"):
        mp_proc.prepare(stat_aerosol, time_step=1e-4, device=device)


@pytest.mark.parametrize("uptake_limited", [False, True])
def test_gpu_multiblock_large_single_box_capture_and_conservation(
    uptake_limited,
):
    """Verify multi-block CUDA path (>16384 slots) for fast and scaled paths."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    base, strategy = _multivapor_case(
        boxes=1, slots=20000, n_mat=4, n_vol=4, ratio=2.0
    )
    if uptake_limited:
        base.gas.concentration[:] = 1e-13
    snaps = {}
    for mode in ("reference", "optimized", "mixed_precision"):
        proc = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
        with proc.prepare(
            base,
            time_step=1e-4,
            device="cuda:0",
            condensation_reduction="chunked",
        ) as sim:
            sim.capture()
            sim.run(2)
            snaps[mode] = sim.snapshot()

    np.testing.assert_allclose(
        snaps["optimized"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=1e-12,
        atol=1e-30,
    )
    np.testing.assert_allclose(
        snaps["optimized"].gas.concentration,
        snaps["reference"].gas.concentration,
        rtol=1e-12,
        atol=1e-28,
    )
    np.testing.assert_allclose(
        snaps["mixed_precision"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=2e-5,
        atol=1e-28,
    )
    weights = base.particles.population / base.particles.volume[:, None]
    for mode in ("reference", "optimized", "mixed_precision"):
        for g_idx, p_idx in strategy.species_map.gas_to_particle:
            before = (
                np.sum(base.particles.masses[..., p_idx] * weights, axis=1)
                + base.gas.concentration[:, g_idx]
            )
            after = (
                np.sum(
                    snaps[mode].particles.masses[..., p_idx] * weights, axis=1
                )
                + snaps[mode].gas.concentration[:, g_idx]
            )
            np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-28)


@pytest.mark.parametrize("n_vol", [1, 4])
@pytest.mark.parametrize(
    "owner_cls", [GPUCondensationODE, GPUResidentCondensation]
)
def test_gpu_ros3_multiblock_schur_matches_reference(n_vol, owner_cls):
    """Verify multi-block ROS3 Schur path (>=32768 slots) on host & resident."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    base, strategy = _multivapor_case(
        boxes=1, slots=33000, n_mat=n_vol, n_vol=n_vol, ratio=1.8
    )
    snaps = {}
    for mode in ("reference", "optimized"):
        owner = owner_cls(
            base,
            strategy,
            device="cuda:0",
            method="ros3",
            rtol=1e-5,
            algorithm_mode=mode,
        )
        if hasattr(owner, "advance"):
            owner.advance(0.01)
        else:
            while owner.time < 0.01:
                owner.step(0.01)
        snaps[mode] = owner.snapshot()
    np.testing.assert_allclose(
        snaps["optimized"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=1e-9,
        atol=1e-28,
    )
    np.testing.assert_allclose(
        snaps["optimized"].gas.concentration,
        snaps["reference"].gas.concentration,
        rtol=1e-9,
        atol=1e-26,
    )


@pytest.mark.parametrize("method", ["rk23", "ros3"])
def test_adaptive_rejected_steps_and_trial_invalidation_parity(device, method):
    """Verify trial-domain rejection & step-size backoff parity on CPU & GPU."""
    # Large first_step forces rejected trials / gas-domain backoff before accepting.
    base, strategy = _multivapor_case(
        boxes=1, slots=16, n_mat=2, n_vol=2, ratio=2.0
    )
    horizon = 0.5
    controls = dict(
        method=method,
        rtol=1e-6,
        first_step=horizon,
        max_step=horizon,
        min_step=1e-10,
    )
    cpu_ref = CondensationODE(
        base, strategy, algorithm_mode="reference", **controls
    )
    cpu_opt = CondensationODE(
        base, strategy, algorithm_mode="optimized", **controls
    )
    while cpu_ref.time < horizon:
        cpu_ref.step(horizon)
    while cpu_opt.time < horizon:
        cpu_opt.step(horizon)
    assert (
        cpu_ref.solver.statistics.rejected
        + cpu_ref.solver.statistics.domain_rejected
        > 0
    )
    assert (
        cpu_opt.solver.statistics.rejected
        + cpu_opt.solver.statistics.domain_rejected
        > 0
    )
    np.testing.assert_allclose(
        cpu_opt.snapshot().particles.masses,
        cpu_ref.snapshot().particles.masses,
        rtol=1e-7,
        atol=1e-28,
    )

    gpu_snaps = {}
    for mode in ("reference", "optimized"):
        g = GPUCondensationODE(
            base, strategy, device=device, algorithm_mode=mode, **controls
        )
        while g.time < horizon:
            g.step(horizon)
        assert g.statistics.rejected + g.statistics.domain_rejected > 0
        gpu_snaps[mode] = g.snapshot()
    np.testing.assert_allclose(
        gpu_snaps["optimized"].particles.masses,
        gpu_snaps["reference"].particles.masses,
        rtol=1e-7,
        atol=1e-28,
    )
    if device != "cpu":
        res_snaps = {}
        for mode in ("reference", "optimized"):
            r = GPUResidentCondensation(
                base, strategy, device=device, algorithm_mode=mode, **controls
            )
            r.advance(horizon)
            assert r.statistics.rejected + r.statistics.domain_rejected > 0
            res_snaps[mode] = r.snapshot()
        np.testing.assert_allclose(
            res_snaps["optimized"].particles.masses,
            res_snaps["reference"].particles.masses,
            rtol=1e-7,
            atol=1e-28,
        )


@pytest.mark.parametrize("activity_kind", ["ideal", "kappa"])
@pytest.mark.parametrize("uptake_limited", [False, True])
@pytest.mark.parametrize("latent", [False, True, "separate"])
def test_gpu_single_launch_4substep_coop_parity_and_capture(
    activity_kind, uptake_limited, latent
):
    """Verify single-launch 4-substep cooperative CUDA kernel (N<=1024, 1 vol)."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    radii = np.geomspace(80e-9, 200e-9, 512)
    density = np.array([1000.0, 1200.0])
    masses = np.broadcast_to(
        (4.0 * np.pi / 3.0) * radii[:, None] ** 3 * density / 2.0, (2, 512, 2)
    ).copy()
    particles = par.particles.create_resolved_particle_data(
        masses=masses, density=density, population=1.0, volume=1e-6
    )
    gas_c = 1e-13 if uptake_limited else 0.025
    gas = par.gas.GasData(
        name=["H2O"],
        molar_mass=np.array([0.018015]),
        concentration=np.full((2, 1), gas_c),
        partitioning=np.array([True]),
    )
    env = par.gas.EnvironmentData(
        temperature=np.full(2, 298.15),
        pressure=np.full(2, 101325.0),
        saturation_ratio=np.full((2, 1), 1.08),
    )
    base = par.Aerosol(particles=particles, gas=gas, environment=env)
    act = (
        par.particles.ActivityIdealMolar(molar_mass=np.array([0.018015, 0.1]))
        if activity_kind == "ideal"
        else par.particles.ActivityKappaParameter(
            kappa=np.array([0.0, 0.3]),
            density=density,
            molar_mass=np.array([0.018015, 0.1]),
            water_index=0,
        )
    )
    cls = (
        par.dynamics.CondensationLatentHeat
        if latent
        else par.dynamics.CondensationIsothermal
    )
    kwargs = dict(
        molar_mass=0.018015,
        diffusion_coefficient=2.4e-5,
        accommodation_coefficient=1.0,
        activity_strategy=act,
        surface_strategy=par.particles.SurfaceStrategyVolume(
            surface_tension=0.072, density=1000.0
        ),
        vapor_pressure_strategy=par.gas.WaterBuckStrategy(),
        species_map=CondensationSpeciesMap(("H2O",), ((0, 0),)),
    )
    if latent:
        kwargs["latent_heat"] = 2.44e6
    if latent == "separate":
        kwargs["heat_transition_factor"] = 0.6
    strategy = cls(**kwargs)
    snaps = {}
    for mode in ("reference", "optimized", "mixed_precision"):
        proc = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
        with proc.prepare(
            base,
            time_step=1e-4,
            device="cuda:0",
            condensation_reduction="chunked",
        ) as sim:
            sim.capture()
            sim.run(3)
            snaps[mode] = sim.snapshot()
    np.testing.assert_allclose(
        snaps["optimized"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=1e-12,
        atol=1e-30,
    )
    np.testing.assert_allclose(
        snaps["optimized"].gas.concentration,
        snaps["reference"].gas.concentration,
        rtol=1e-12,
        atol=1e-28,
    )
    np.testing.assert_allclose(
        snaps["mixed_precision"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=2e-5,
        atol=1e-28,
    )


def test_fsal_rk23_reduces_rate_calls_on_cpu_and_host_gpu(device):
    """FSAL RK23 reuses k4 as next k1 on CPU CondensationODE & GPUCondensationODE."""
    base, strategy = _multivapor_case(
        boxes=1, slots=32, n_mat=4, n_vol=4, ratio=1.8
    )
    cpu_ref = CondensationODE(
        base, strategy, method="rk23", rtol=1e-5, algorithm_mode="reference"
    )
    cpu_opt = CondensationODE(
        base, strategy, method="rk23", rtol=1e-5, algorithm_mode="optimized"
    )
    while cpu_ref.time < 0.05:
        cpu_ref.step(0.05)
    while cpu_opt.time < 0.05:
        cpu_opt.step(0.05)
    assert (
        cpu_opt.solver.statistics.accepted == cpu_ref.solver.statistics.accepted
    )
    assert cpu_opt.solver.statistics.accepted >= 4
    assert cpu_opt.solver.statistics.rate_calls == (
        3 * cpu_opt.solver.statistics.accepted + 1
    )
    assert cpu_ref.solver.statistics.rate_calls == (
        4 * cpu_ref.solver.statistics.accepted
    )

    gpu_ref = GPUCondensationODE(
        base,
        strategy,
        device=device,
        method="rk23",
        rtol=1e-5,
        algorithm_mode="reference",
    )
    gpu_opt = GPUCondensationODE(
        base,
        strategy,
        device=device,
        method="rk23",
        rtol=1e-5,
        algorithm_mode="optimized",
    )
    while gpu_ref.time < 0.05:
        gpu_ref.step(0.05)
    while gpu_opt.time < 0.05:
        gpu_opt.step(0.05)
    assert gpu_opt.statistics.accepted == gpu_ref.statistics.accepted
    assert gpu_opt.statistics.rate_calls == 3 * gpu_opt.statistics.accepted + 1
    assert gpu_ref.statistics.rate_calls == 4 * gpu_ref.statistics.accepted
    np.testing.assert_allclose(
        gpu_opt.snapshot().particles.masses,
        gpu_ref.snapshot().particles.masses,
        rtol=1e-12,
        atol=1e-30,
    )


@pytest.mark.parametrize("uptake_limited", [False, True])
@pytest.mark.parametrize("latent", [False, True])
def test_gpu_multivapor_4substep_parity_capture_and_conservation(
    uptake_limited, latent
):
    """Verify multi-vapor 4-substep CUDA parity, uptake limiting, and capture."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    base, strategy = _multivapor_case(
        boxes=4,
        slots=512,
        n_mat=5,
        n_vol=4,
        ratio=1.8,
        sparse=True,
        permute=True,
        latent=latent,
    )
    if uptake_limited:
        base.gas.concentration[:] = 1e-13
    snaps = {}
    for mode in ("reference", "optimized", "mixed_precision"):
        proc = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
        with proc.prepare(
            base,
            time_step=2e-4,
            device="cuda:0",
            condensation_reduction="chunked",
        ) as sim:
            sim.capture()
            sim.run(3)
            snaps[mode] = sim.snapshot()

    np.testing.assert_allclose(
        snaps["optimized"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=1e-12,
        atol=1e-30,
    )
    np.testing.assert_allclose(
        snaps["optimized"].gas.concentration,
        snaps["reference"].gas.concentration,
        rtol=1e-12,
        atol=1e-28,
    )
    np.testing.assert_array_equal(
        snaps["optimized"].particles.masses[..., 4],
        base.particles.masses[..., 4],
    )
    np.testing.assert_allclose(
        snaps["mixed_precision"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=2e-5,
        atol=1e-28,
    )
    weights = base.particles.population / base.particles.volume[:, None]
    for mode in ("reference", "optimized", "mixed_precision"):
        for g_idx, p_idx in strategy.species_map.gas_to_particle:
            before = (
                np.sum(base.particles.masses[..., p_idx] * weights, axis=1)
                + base.gas.concentration[:, g_idx]
            )
            after = (
                np.sum(
                    snaps[mode].particles.masses[..., p_idx] * weights, axis=1
                )
                + snaps[mode].gas.concentration[:, g_idx]
            )
            np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-28)


def test_mixed_precision_preserves_ideal_molar_equilibrium(device):
    """Isolate ideal activities by making the Kelvin factor round to one."""
    base, strategy = _multivapor_case(
        boxes=1, slots=8, n_mat=2, n_vol=2, ratio=1.0
    )
    strategy.surface_strategy.surface_tension[:] = 1e-25
    process = par.dynamics.MassCondensation(
        strategy, algorithm_mode="mixed_precision"
    )
    with process.prepare(
        base, time_step=1e-3, device=device, condensation_reduction="chunked"
    ) as sim:
        if device != "cpu":
            sim.capture()
        sim.step()
        result = sim.snapshot()
    np.testing.assert_array_equal(
        result.particles.masses, base.particles.masses
    )
    np.testing.assert_array_equal(
        result.gas.concentration, base.gas.concentration
    )


@pytest.mark.parametrize("n_vol,absent", [(1, 0), (2, 0), (2, 1)])
def test_kappa_ros3_endpoint_jacobian(device, n_vol, absent):
    """Check the one-sided activity slope for dry seeds and pure water."""
    base, strategy = _multivapor_case(boxes=1, slots=3, n_mat=2, n_vol=n_vol)
    base.particles.masses[..., absent] = 0.0
    strategy.activity_strategy = par.particles.ActivityKappaParameter(
        kappa=np.array([0.0, 0.5]),
        density=base.particles.density,
        molar_mass=np.array([0.018, 0.14]),
        water_index=0,
    )
    slopes = {}
    for mode in ("reference", "optimized"):
        owner = GPUCondensationODE(
            base, strategy, device=device, method="ros3", algorithm_mode=mode
        )
        owner._ros3.linearize(owner)
        local = owner._ros3.local.numpy().reshape(3, n_vol, n_vol)
        slopes[mode] = local[:, 0, absent].copy()
    # The reference kernel perturbs only into the admissible domain.
    np.testing.assert_allclose(
        slopes["optimized"], slopes["reference"], rtol=2e-6, atol=1e-10
    )


@pytest.mark.parametrize("n_vol", [1, 2])
def test_prepared_paths_follow_temperature_at_fixed_diffusivity(device, n_vol):
    """Refresh mapped paths after capture, with no direct pressure effect."""
    base, strategy = _multivapor_case(
        boxes=2, slots=64, n_mat=2, n_vol=n_vol, permute=True
    )
    # Identical inventories at different pressures. One vapor exercises
    # the cooperative CUDA path and two exercise the mapped proposal.
    base.particles.volume[:] = base.particles.volume[0]
    strategy.surface_strategy = par.particles.SurfaceStrategyVolume(
        surface_tension=0.072, density=1000.0
    )
    dt = 2e-4
    expected = detached(base)
    reference = par.dynamics.MassCondensation(
        strategy, algorithm_mode="reference"
    )
    process = par.dynamics.MassCondensation(
        strategy, algorithm_mode="optimized"
    )
    with process.prepare(
        base, time_step=dt, device=device, condensation_reduction="chunked"
    ) as sim:
        if device != "cpu":
            sim.capture()
        for temperature in (298.15, 320.0):
            sim.update_environment(
                temperature=temperature, pressure=[101325.0, 80000.0]
            )
            sim.step()
            actual = sim.snapshot()
            expected.environment.temperature[:] = temperature
            reference.execute(expected, time_step=dt, sub_steps=4)
            for values, target in (
                (actual.particles.masses, expected.particles.masses),
                (actual.gas.concentration, expected.gas.concentration),
            ):
                np.testing.assert_array_equal(values[0], values[1])
                np.testing.assert_allclose(values, target, rtol=1e-11, atol=0)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("boxes,n_vol", [(1, 1), (2, 1), (2, 2)])
def test_nonpositive_independent_resistance_faults_replay(
    device, mode, boxes, n_vol
):
    """A negative saturation density slope can invalidate the linearization."""
    base, strategy = _multivapor_case(
        boxes=boxes, n_mat=2, n_vol=n_vol, latent=True
    )
    # Only the warm box has a negative slope. A first-substep failure
    # must also guard the cold box before its inventory is updated.
    base.environment.temperature[1:] = 200.0
    strategy._latent_heat_strategy = par.gas.ConstantLatentHeat(1e5)
    strategy.heat_transition_factor = 1e-12
    process = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
    with pytest.raises(ValueError, match="Thermal resistance"):
        process.rate(base)
    with process.prepare(
        base, time_step=1e-4, device=device, condensation_reduction="chunked"
    ) as sim:
        if device != "cpu":
            sim.capture()
        call = sim._bindings["condensation"].prepared
        before = call.particle_masses.numpy().copy()
        gas = call.gas_concentration.numpy().copy()
        sim.step()
        with pytest.raises(ValueError, match="Thermal resistance"):
            sim.synchronize()
        np.testing.assert_array_equal(call.particle_masses.numpy(), before)
        np.testing.assert_array_equal(call.gas_concentration.numpy(), gas)
