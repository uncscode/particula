"""Compare fixed-step and adaptive condensation modes on CPU and CUDA.

Run with ``python -m scripts.gpu_studies.condensation_modes [--large] [--cpu]
[--adaptive] [--ablation]``.
Each GPU fixed-step comparison advances the same trajectory across
``reference``, ``optimized``, and ``mixed_precision``, rotating mode order
across synchronized pairs. Preparation, graph capture, and downloads are
excluded from GPU step timings.
"""

import argparse
import json
from contextlib import ExitStack
from time import perf_counter_ns

import numpy as np
import particula as par
import warp as wp
from particula._cpu_batch import detached
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.execution.condensation_ode import CondensationODE
from particula.execution.gpu_condensation_ode import GPUCondensationODE
from particula.execution.gpu_resident_condensation import (
    GPUResidentCondensation,
)
from particula.util.constants import GAS_CONSTANT

MODES = ("reference", "optimized", "mixed_precision")
STEPS = 8
DT = 1e-4


def initial_state(boxes, slots, materials, ratio, sparse=False, *, volatiles=1):
    """Build resolved spheres with ``volatiles`` exchanging species.

    Each material occupies equal initial volume. Ratio is relative to the
    ideal-molar flat surface before Kelvin correction. One slot represents
    one particle, or zero in the alternating vacancies of the sparse case.
    """
    radius = np.geomspace(80e-9, 220e-9, slots)
    density = np.linspace(1000.0, 1500.0, materials)
    mass = (4.0 * np.pi / 3.0) * radius[:, None] ** 3 * density / materials
    population = np.ones((boxes, slots), dtype=np.float64)
    if sparse:
        population[:, ::2] = 0.0
        mass[::2] = 0.0
    particles = par.particles.create_resolved_particle_data(
        masses=np.broadcast_to(mass, (boxes, slots, materials)).copy(),
        density=density,
        population=population,
        volume=slots / 1e10 * np.linspace(1.0, 2.0, boxes),
    )
    molar = np.linspace(0.018, 0.15, materials)
    vol_molar = molar[:volatiles].copy()
    temperature = 298.15
    vp_vals = (
        np.array([0.01])
        if volatiles == 1
        else np.geomspace(0.01, 0.1, volatiles)
    )
    moles = density / molar
    acts = (moles / moles.sum())[:volatiles]
    conc = ratio * acts * vp_vals * vol_molar / (GAS_CONSTANT * temperature)
    names = (
        ("V",) if volatiles == 1 else tuple(f"V{i}" for i in range(volatiles))
    )
    gas = par.gas.GasData(
        name=list(names),
        molar_mass=vol_molar,
        concentration=np.broadcast_to(conc[None, :], (boxes, volatiles)).copy(),
        partitioning=np.ones(volatiles, dtype=bool),
    )
    environment = par.gas.EnvironmentData(
        temperature=np.full(boxes, temperature),
        pressure=np.full(boxes, 101325.0),
        saturation_ratio=np.broadcast_to(
            (ratio * acts)[None, :], (boxes, volatiles)
        ).copy(),
    )
    strategy = par.dynamics.CondensationIsothermal(
        molar_mass=vol_molar,
        diffusion_coefficient=np.full(volatiles, 2.4e-5),
        accommodation_coefficient=np.ones(volatiles),
        activity_strategy=par.particles.ActivityIdealMolar(molar_mass=molar),
        surface_strategy=par.particles.SurfaceStrategyVolume(
            surface_tension=0.072, density=1000.0
        ),
        vapor_pressure_strategy=par.gas.ConstantVaporPressureStrategy(
            vp_vals if volatiles > 1 else float(vp_vals[0])
        ),
        species_map=CondensationSpeciesMap(
            names, tuple((i, i) for i in range(volatiles))
        ),
    )
    return (
        par.Aerosol(particles=particles, gas=gas, environment=environment),
        strategy,
    )


def validate(initial, result, ratio, volatiles=1):
    """Check signed exchange, vacancies, inert masses, and kg/m³ closure."""
    particles = result.particles
    for lane in range(volatiles):
        gas = result.gas.concentration[:, lane]
        before = initial.gas.concentration[:, lane]
        if not np.all((before - gas) * (ratio - 1.0) > 0.0):
            raise ValueError("unexpected vapor exchange direction")
    for values in (particles.masses, result.gas.concentration):
        if not np.all(np.isfinite(values) & (values >= 0.0)):
            raise ValueError("nonphysical terminal state")
    np.testing.assert_array_equal(
        particles.population, initial.particles.population
    )
    if particles.n_species > volatiles:
        np.testing.assert_array_equal(
            particles.masses[..., volatiles:],
            initial.particles.masses[..., volatiles:],
        )
    for lane in range(volatiles):
        change = (
            particles.masses[..., lane] - initial.particles.masses[..., lane]
        )
        gain = (change * particles.population).sum(axis=1) / particles.volume
        np.testing.assert_allclose(
            gain,
            initial.gas.concentration[:, lane]
            - result.gas.concentration[:, lane],
            rtol=2e-10,
            atol=1e-25,
        )


def measure(
    boxes,
    slots,
    materials,
    ratio,
    sparse=False,
    *,
    volatiles=1,
    reduction="auto",
):
    """Return synchronized GPU full-step samples and terminal parity errors."""
    initial, strategy = initial_state(
        boxes, slots, materials, ratio, sparse, volatiles=volatiles
    )
    times = {mode: [] for mode in MODES}
    with ExitStack() as stack:
        simulations = {}
        for mode in MODES:
            process = par.dynamics.MassCondensation(
                strategy, algorithm_mode=mode
            )
            sim = stack.enter_context(
                process.prepare(
                    initial,
                    time_step=DT,
                    device="cuda:0",
                    condensation_reduction=reduction,
                )
            )
            sim.capture()
            sim.run(STEPS)
            sim.synchronize()
            simulations[mode] = sim
        for rep in range(10):
            order = MODES[rep % len(MODES) :] + MODES[: rep % len(MODES)]
            for mode in order:
                sim = simulations[mode]
                start = perf_counter_ns()
                sim.run(STEPS)
                sim.synchronize()
                times[mode].append((perf_counter_ns() - start) / STEPS / 1000.0)
        snaps = {mode: simulations[mode].snapshot() for mode in MODES}

    for result in snaps.values():
        validate(initial, result, ratio, volatiles=volatiles)
    ref = snaps["reference"]
    opt = snaps["optimized"]
    mp = snaps["mixed_precision"]
    np.testing.assert_allclose(
        opt.particles.masses, ref.particles.masses, rtol=2e-12, atol=1e-32
    )
    np.testing.assert_allclose(
        opt.gas.concentration, ref.gas.concentration, rtol=2e-12, atol=1e-30
    )
    np.testing.assert_allclose(
        mp.particles.masses, ref.particles.masses, rtol=2e-5, atol=1e-28
    )
    np.testing.assert_allclose(
        mp.gas.concentration, ref.gas.concentration, rtol=2e-5, atol=1e-26
    )
    t_ref = float(np.median(times["reference"]))
    return dict(
        kind="gpu_fixed",
        boxes=boxes,
        slots=slots,
        materials=materials,
        volatiles=volatiles,
        ratio=ratio,
        sparse=sparse,
        reduction=reduction,
        quartiles_us={
            mode: np.percentile(values, [25, 50, 75]).tolist()
            for mode, values in times.items()
        },
        speedup_opt=t_ref / float(np.median(times["optimized"])),
        speedup_mp=t_ref / float(np.median(times["mixed_precision"])),
        max_rel_mass_opt=float(
            np.max(
                np.abs(opt.particles.masses - ref.particles.masses)
                / np.maximum(ref.particles.masses, 1e-30)
            )
        ),
        max_rel_mass_mp=float(
            np.max(
                np.abs(mp.particles.masses - ref.particles.masses)
                / np.maximum(ref.particles.masses, 1e-30)
            )
        ),
    )


def measure_cpu_fixed(boxes, slots, materials, ratio, *, volatiles=1):
    """Compare CPU MassCondensation reference, optimized, and mixed modes."""
    initial, strategy = initial_state(
        boxes, slots, materials, ratio, volatiles=volatiles
    )
    times = {mode: [] for mode in MODES}
    snaps = {}
    for mode in MODES:
        warm = detached(initial)
        par.dynamics.MassCondensation(strategy, algorithm_mode=mode).execute(
            warm, time_step=DT, sub_steps=4
        )
        state = detached(initial)
        proc = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
        for _ in range(5):
            start = perf_counter_ns()
            proc.execute(state, time_step=DT, sub_steps=4)
            times[mode].append((perf_counter_ns() - start) / 1e6)
        snaps[mode] = state
    for result in snaps.values():
        validate(initial, result, ratio, volatiles)
    ref, opt, mp = (
        snaps["reference"],
        snaps["optimized"],
        snaps["mixed_precision"],
    )
    np.testing.assert_allclose(
        opt.particles.masses, ref.particles.masses, rtol=1e-13, atol=1e-32
    )
    np.testing.assert_allclose(
        mp.particles.masses, ref.particles.masses, rtol=2e-5, atol=1e-28
    )
    t_ref = float(np.median(times["reference"]))
    return dict(
        kind="cpu_fixed",
        boxes=boxes,
        slots=slots,
        materials=materials,
        volatiles=volatiles,
        median_ms={mode: float(np.median(v)) for mode, v in times.items()},
        speedup_opt=t_ref / float(np.median(times["optimized"])),
        speedup_mp=t_ref / float(np.median(times["mixed_precision"])),
    )


def _validate_adaptive_pair(initial, snapshots, volatiles):
    """Check each budget and both inventories outside the timed interval."""
    ref = snapshots["reference"]
    opt = snapshots["optimized"]
    for result in (ref, opt):
        validate(initial, result, ratio=2.0, volatiles=volatiles)
    np.testing.assert_allclose(
        opt.particles.masses, ref.particles.masses, rtol=1e-8, atol=1e-30
    )
    np.testing.assert_allclose(
        opt.gas.concentration, ref.gas.concentration, rtol=1e-8, atol=1e-26
    )
    return float(
        np.max(
            np.abs(opt.particles.masses - ref.particles.masses)
            / np.maximum(ref.particles.masses, 1e-30)
        )
    )


def measure_adaptive(  # noqa: C901
    boxes, slots, materials, volatiles, method, horizon=0.05
):
    """Compare CPU ODE, GPU ODE, and GPU Resident reference vs optimized."""
    initial, strategy = initial_state(
        boxes, slots, materials, 2.0, volatiles=volatiles
    )
    out = dict(
        kind="adaptive",
        method=method,
        boxes=boxes,
        slots=slots,
        materials=materials,
        volatiles=volatiles,
    )
    # CPU CondensationODE (only up to moderate size to stay brisk)
    if boxes * slots <= 2000:
        cpu_t = {}
        cpu_s = {}
        for mode in ("reference", "optimized"):
            start = perf_counter_ns()
            ode = CondensationODE(
                initial,
                strategy,
                method=method,
                rtol=1e-5,
                algorithm_mode=mode,
            )
            while ode.time < horizon:
                ode.step(horizon)
            cpu_t[mode] = (perf_counter_ns() - start) / 1e6
            cpu_s[mode] = ode.snapshot()
        out["cpu_ode_ms"] = cpu_t
        out["cpu_ode_speedup"] = cpu_t["reference"] / cpu_t["optimized"]
        out["cpu_ode_max_rel_mass"] = _validate_adaptive_pair(
            initial, cpu_s, volatiles
        )

    # GPU ODE & GPU Resident
    for label, cls in (
        ("gpu_ode", GPUCondensationODE),
        ("gpu_resident", GPUResidentCondensation),
    ):
        gpu_t = {}
        gpu_s = {}
        for mode in ("reference", "optimized"):
            warm = cls(
                initial,
                strategy,
                device="cuda:0",
                method=method,
                rtol=1e-5,
                algorithm_mode=mode,
            )
            if hasattr(warm, "advance"):
                warm.advance(horizon)
            else:
                while warm.time < horizon:
                    warm.step(horizon)
            wp.synchronize_device("cuda:0")
            if hasattr(warm, "close"):
                warm.close()

            sim = cls(
                initial,
                strategy,
                device="cuda:0",
                method=method,
                rtol=1e-5,
                algorithm_mode=mode,
            )
            wp.synchronize_device("cuda:0")
            start = perf_counter_ns()
            if hasattr(sim, "advance"):
                sim.advance(horizon)
            else:
                while sim.time < horizon:
                    sim.step(horizon)
            wp.synchronize_device("cuda:0")
            gpu_t[mode] = (perf_counter_ns() - start) / 1e6
            gpu_s[mode] = sim.snapshot()
            if hasattr(sim, "close"):
                sim.close()
        out[f"{label}_ms"] = gpu_t
        out[f"{label}_speedup"] = gpu_t["reference"] / gpu_t["optimized"]
        out[f"{label}_max_rel_mass"] = _validate_adaptive_pair(
            initial, gpu_s, volatiles
        )
    return out


def measure_gpu_ablation(boxes, slots, materials, volatiles):
    """Isolate proposal fusion vs reduction fusion vs full optimized/mp."""
    from particula.gpu.conversion import (
        to_warp_gas_data,
        to_warp_particle_data,
    )
    from particula.gpu.kernels import _condensation_native as native_kernels
    from particula.gpu.kernels import _condensation_opt as cond_opt
    from particula.gpu.kernels import _condensation_parallel as parallel_kernels
    from particula.gpu.kernels import condensation as ck
    from particula.gpu.kernels.thermodynamics import (
        THERMODYNAMICS_MODE_CONSTANT,
        ThermodynamicsConfig,
        _refresh_vapor_pressure_kernel,
    )
    from particula.gpu.species_mapping import prepare_condensation_species_map

    dev = "cuda:0"
    stream = wp.get_stream(dev)
    initial, strategy = initial_state(
        boxes, slots, materials, 2.0, volatiles=volatiles
    )
    vp_vals = (
        np.array([0.01])
        if volatiles == 1
        else np.geomspace(0.01, 0.1, volatiles)
    )
    molar = np.linspace(0.018, 0.15, materials)

    def make_prepared(mode):
        wp_p = to_warp_particle_data(initial.particles, device=dev)
        wp_g = to_warp_gas_data(initial.gas, device=dev)
        wp_th = ThermodynamicsConfig(
            modes=wp.full(
                volatiles,
                THERMODYNAMICS_MODE_CONSTANT,
                dtype=wp.int32,
                device=dev,
            ),
            parameters=wp.array(
                np.column_stack([vp_vals, np.zeros((volatiles, 3))]),
                dtype=wp.float64,
                device=dev,
            ),
            molar_mass_reference=wp_g.molar_mass,
        )
        binding = prepare_condensation_species_map(
            wp_p,
            wp_g,
            gas_names=initial.gas.name,
            species_map=strategy.species_map,
        )
        act = ck.CondensationActivitySurfaceConfig(
            kappas=wp.zeros(materials, dtype=wp.float64, device=dev),
            molar_mass_reference=wp.array(molar, dtype=wp.float64, device=dev),
            activity_mode=0,
            surface_tension_mode=0,
            water_species_index=-1 if volatiles > 1 else 0,
        )
        return ck._prepare_condensation_step_gpu(
            wp_p,
            wp_g,
            wp.full(boxes, 298.15, dtype=wp.float64, device=dev),
            wp.full(boxes, 101325.0, dtype=wp.float64, device=dev),
            DT,
            surface_tension=wp.full(
                materials, 0.072, dtype=wp.float64, device=dev
            ),
            mass_accommodation=wp.ones(volatiles, dtype=wp.float64, device=dev),
            diffusion_coefficient_vapor=wp.full(
                volatiles, 2.4e-5, dtype=wp.float64, device=dev
            ),
            thermodynamics=wp_th,
            activity_surface=act,
            species_binding=binding,
            reduction="chunked",
            algorithm_mode=mode,
        )

    def event_ms(fn):
        fn()
        wp.synchronize_stream(stream)
        samples = []
        for _ in range(10):
            e0 = wp.Event(enable_timing=True)
            e1 = wp.Event(enable_timing=True)
            stream.record_event(e0)
            fn()
            stream.record_event(e1)
            wp.synchronize_event(e1)
            samples.append(wp.get_event_elapsed_time(e0, e1))
        return float(np.median(samples))

    p_ref = make_prepared("reference")
    p_opt = make_prepared("optimized")
    p_mp = make_prepared("mixed_precision")
    nb, np_, _ = p_opt.dimensions
    ng = p_opt.gas_species_count
    opt = p_opt.opt_scratch

    def fused_prop_only():
        wp.launch(
            ck._clear_mass_transfer_kernel,
            dim=(nb, np_),
            inputs=[p_opt.total_mass_transfer],
            device=dev,
        )
        wp.launch(
            _refresh_vapor_pressure_kernel,
            dim=(nb, ng),
            inputs=[
                p_opt.thermodynamics_modes,
                p_opt.thermodynamics_parameters,
                p_opt.refresh_temperature,
                p_opt.gas_vapor_pressure,
            ],
            device=dev,
        )
        wp.launch(
            ck._prepare_environment_properties_kernel,
            dim=nb,
            inputs=[
                p_opt.refresh_temperature,
                p_opt.kernel_pressure,
                p_opt.dynamic_viscosity,
                p_opt.mean_free_path,
            ],
            device=dev,
        )
        for _ in range(4):
            wp.launch(
                cond_opt._prepare_box_gas_factors_kernel,
                dim=(nb, ng),
                inputs=[
                    p_opt.gas_concentration,
                    p_opt.gas_molar_mass,
                    p_opt.diffusion_coefficient_vapor,
                    p_opt.mass_accommodation,
                    p_opt.surface_tension,
                    p_opt.gas_to_particle,
                    p_opt.refresh_temperature,
                    p_opt.substep_time_step,
                    opt.partial_pressure,
                    opt.path_factor,
                    opt.rate_prefactor,
                    opt.fs_a_num,
                    opt.fs_a_lin,
                    opt.sigma_molar,
                ],
                device=dev,
            )
            wp.launch(
                cond_opt._fused_proposal_isothermal_kernel,
                dim=(nb, np_),
                inputs=[
                    p_opt.particle_masses,
                    p_opt.particle_concentration,
                    p_opt.particle_density,
                    opt.inv_density,
                    opt.inv_molar_mass_reference,
                    opt.partial_pressure,
                    opt.rate_prefactor,
                    p_opt.gas_vapor_pressure,
                    p_opt.gas_molar_mass,
                    opt.path_factor,
                    opt.sigma_molar,
                    p_opt.kappas,
                    p_opt.effective_surface_tension,
                    p_opt.activity_enabled,
                    p_opt.activity_mode,
                    p_opt.surface_tension_mode,
                    p_opt.water_species_index,
                    opt.fs_a_num,
                    opt.fs_a_lin,
                    p_opt.diffusion_coefficient_vapor,
                    p_opt.dynamic_viscosity,
                    p_opt.mean_free_path,
                    p_opt.refresh_temperature,
                    p_opt.substep_time_step,
                    p_opt.work_mass_transfer,
                    p_opt.candidate,
                    p_opt.gas_partitioning,
                    p_opt.particle_to_gas,
                    wp.float64(p_opt.kelvin_density),
                    wp.int32(0),
                ],
                device=dev,
            )
            parallel_kernels.candidates(p_opt)
            wp.launch(
                ck._scale_inventory_uptake_kernel,
                dim=(nb, ng),
                inputs=[
                    p_opt.gas_concentration,
                    p_opt.demand,
                    p_opt.release,
                    p_opt.scale,
                ],
                device=dev,
            )
            wp.launch(
                native_kernels.finalize_transfer,
                dim=(nb, np_),
                inputs=[
                    p_opt.particle_masses,
                    p_opt.candidate,
                    p_opt.scale,
                    p_opt.finalized,
                    p_opt.particle_to_gas,
                ],
                device=dev,
            )
            parallel_kernels.finalized(p_opt)
            wp.launch(
                ck.apply_mass_transfer_kernel,
                dim=(nb, np_),
                inputs=[p_opt.particle_masses, p_opt.finalized],
                device=dev,
            )
            wp.launch(
                ck._accumulate_finalized_mass_transfer_kernel,
                dim=(nb, np_),
                inputs=[p_opt.finalized, p_opt.total_mass_transfer],
                device=dev,
            )
            wp.launch(
                ck._couple_finalized_transfer_to_gas_kernel,
                dim=(nb, ng),
                inputs=[p_opt.gas_delta, p_opt.gas_concentration],
                device=dev,
            )

    def fused_red_only():
        wp.launch(
            _refresh_vapor_pressure_kernel,
            dim=(nb, ng),
            inputs=[
                p_ref.thermodynamics_modes,
                p_ref.thermodynamics_parameters,
                p_ref.refresh_temperature,
                p_ref.gas_vapor_pressure,
            ],
            device=dev,
        )
        wp.launch(
            ck._prepare_environment_properties_kernel,
            dim=nb,
            inputs=[
                p_ref.refresh_temperature,
                p_ref.kernel_pressure,
                p_ref.dynamic_viscosity,
                p_ref.mean_free_path,
            ],
            device=dev,
        )
        for sub in range(4):
            ck._mapped_proposal(p_ref, p_ref.kappas, p_ref.work_mass_transfer)
            wp.launch(
                native_kernels.gate_transfer,
                dim=(nb, np_),
                inputs=[
                    p_ref.gas_partitioning,
                    p_ref.particle_concentration,
                    p_ref.work_mass_transfer,
                    p_ref.particle_to_gas,
                ],
                device=dev,
            )
            wp.launch(
                ck._bound_evaporation_candidate_kernel,
                dim=(nb, np_),
                inputs=[
                    p_ref.particle_masses,
                    p_ref.work_mass_transfer,
                    p_ref.candidate,
                ],
                device=dev,
            )
            wp.launch_tiled(
                cond_opt._tiled_scale_finalize_apply_couple,
                dim=[nb, ng],
                inputs=[
                    p_ref.particle_masses,
                    p_ref.candidate,
                    p_ref.particle_concentration,
                    p_ref.gas_concentration,
                    p_ref.gas_to_particle,
                    p_ref.particle_volume,
                    p_ref.demand,
                    p_ref.release,
                    p_ref.scale,
                    p_ref.finalized,
                    p_ref.total_mass_transfer,
                    p_ref.gas_delta,
                    p_ref.failure,
                    wp.int32(sub),
                ],
                block_dim=cond_opt.BLOCK_DIM,
                device=dev,
            )

    arms = {
        "reference": event_ms(
            lambda: ck._enqueue_prepared_condensation_call(p_ref)
        ),
        "fused_proposal_only": event_ms(fused_prop_only),
        "fused_reduction_only": event_ms(fused_red_only),
        "optimized": event_ms(
            lambda: ck._enqueue_prepared_condensation_call(p_opt)
        ),
        "mixed_precision": event_ms(
            lambda: ck._enqueue_prepared_condensation_call(p_mp)
        ),
    }
    return dict(
        kind="gpu_ablation",
        boxes=boxes,
        slots=slots,
        materials=materials,
        volatiles=volatiles,
        median_ms=arms,
        speedup_vs_ref={k: arms["reference"] / v for k, v in arms.items()},
    )


def measure_cpu_staggered(
    boxes, slots, materials, volatiles, batches, theta_mode, shuffle
):
    """Compare CPU CondensationIsothermalStaggered across algorithm modes."""
    initial, iso = initial_state(
        boxes, slots, materials, 2.0, volatiles=volatiles
    )
    times = {}
    snaps = {}
    for mode in MODES:
        strat = par.dynamics.CondensationIsothermalStaggered(
            molar_mass=iso.molar_mass,
            diffusion_coefficient=iso.diffusion_coefficient,
            accommodation_coefficient=iso.accommodation_coefficient,
            activity_strategy=iso.activity_strategy,
            surface_strategy=iso.surface_strategy,
            vapor_pressure_strategy=iso.vapor_pressure_strategy,
            species_map=iso.species_map,
            num_batches=batches,
            theta_mode=theta_mode,
            shuffle_each_step=shuffle,
            random_state=np.random.default_rng(12345),
        )
        proc = par.dynamics.MassCondensation(strat, algorithm_mode=mode)
        state = detached(initial)
        start = perf_counter_ns()
        proc.execute(state, time_step=DT, sub_steps=4)
        times[mode] = (perf_counter_ns() - start) / 1e6
        snaps[mode] = state
    for result in snaps.values():
        validate(initial, result, ratio=2.0, volatiles=volatiles)
    ref = snaps["reference"]
    np.testing.assert_allclose(
        snaps["optimized"].particles.masses,
        ref.particles.masses,
        rtol=1e-13,
        atol=1e-32,
    )
    np.testing.assert_allclose(
        snaps["mixed_precision"].particles.masses,
        ref.particles.masses,
        rtol=2e-5,
        atol=1e-28,
    )
    return dict(
        kind="cpu_staggered",
        boxes=boxes,
        slots=slots,
        materials=materials,
        volatiles=volatiles,
        batches=batches,
        theta_mode=theta_mode,
        shuffle=shuffle,
        ms=times,
        speedup_opt=times["reference"] / times["optimized"],
        speedup_mp=times["reference"] / times["mixed_precision"],
    )


def measure_strategy_matrix():  # noqa: C901
    """Benchmark latent-heat, kappa+weighted, BAT, and 64-step distributions."""
    records = []
    n_slots = 4096
    radii = np.geomspace(60e-9, 240e-9, n_slots)

    def _bench_pair(name, aerosol, strategy, *, dt=1e-4, steps=8):
        # CPU reference vs optimized vs mixed_precision (1 step of 4 substeps)
        cpu_ms = {}
        cpu_snaps = {}
        for mode in MODES:
            w = detached(aerosol)
            par.dynamics.MassCondensation(
                strategy, algorithm_mode=mode
            ).execute(w, time_step=dt, sub_steps=4)
            st = detached(aerosol)
            proc = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
            t0 = perf_counter_ns()
            for _ in range(4):
                proc.execute(st, time_step=dt, sub_steps=4)
            cpu_ms[mode] = (perf_counter_ns() - t0) / 4 / 1e6
            cpu_snaps[mode] = st
        # GPU prepared reference vs optimized vs mixed_precision
        gpu_us = {}
        gpu_snaps = {}
        with ExitStack() as stack:
            sims = {}
            for mode in MODES:
                proc = par.dynamics.MassCondensation(
                    strategy, algorithm_mode=mode
                )
                sim = stack.enter_context(
                    proc.prepare(
                        aerosol,
                        time_step=dt,
                        device="cuda:0",
                        condensation_reduction="chunked",
                    )
                )
                sim.capture()
                sim.run(steps)
                sim.synchronize()
                sims[mode] = sim
            samples = {m: [] for m in MODES}
            for rep in range(8):
                order = MODES[rep % 3 :] + MODES[: rep % 3]
                for mode in order:
                    t0 = perf_counter_ns()
                    sims[mode].run(steps)
                    sims[mode].synchronize()
                    samples[mode].append(
                        (perf_counter_ns() - t0) / steps / 1000.0
                    )
            for mode in MODES:
                gpu_us[mode] = float(np.median(samples[mode]))
                gpu_snaps[mode] = sims[mode].snapshot()

        mr_g = gpu_snaps["reference"].particles.masses
        mo_g = gpu_snaps["optimized"].particles.masses
        mm_g = gpu_snaps["mixed_precision"].particles.masses
        dm_opt = float(np.max(np.abs(mo_g - mr_g) / np.maximum(mr_g, 1e-30)))
        dm_mp = float(np.max(np.abs(mm_g - mr_g) / np.maximum(mr_g, 1e-30)))
        np.testing.assert_allclose(mo_g, mr_g, rtol=1e-12, atol=1e-30)
        np.testing.assert_allclose(mm_g, mr_g, rtol=5e-5, atol=1e-28)
        return dict(
            kind="strategy_matrix",
            scenario=name,
            slots=n_slots,
            cpu_ms=cpu_ms,
            cpu_speedup_opt=cpu_ms["reference"] / cpu_ms["optimized"],
            gpu_us=gpu_us,
            gpu_speedup_opt=gpu_us["reference"] / gpu_us["optimized"],
            gpu_speedup_mp=gpu_us["reference"] / gpu_us["mixed_precision"],
            gpu_max_rel_mass_opt=dm_opt,
            gpu_max_rel_mass_mp=dm_mp,
        )

    # 1. Thermally coupled water: CondensationLatentHeat + WaterBuckStrategy
    water_m = (4.0 * np.pi / 3.0) * radii[:, None] ** 3 * 1000.0
    p_w = par.particles.create_resolved_particle_data(
        masses=water_m[None, :, :].copy(),
        density=[1000.0],
        population=1.0,
        volume=n_slots / 1e9,
    )
    buck = par.gas.WaterBuckStrategy()
    m_h2o = 0.01801528
    g_w = par.gas.GasData(
        name=["H2O"],
        molar_mass=np.array([m_h2o]),
        concentration=np.array(
            [[1.02 * buck.saturation_concentration(m_h2o, 298.15)]]
        ),
        partitioning=np.array([True]),
    )
    e_w = par.gas.EnvironmentData(
        temperature=np.array([298.15]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.array([[1.02]]),
    )
    s_lat = par.dynamics.CondensationLatentHeat(
        molar_mass=m_h2o,
        diffusion_coefficient=2.4e-5,
        accommodation_coefficient=1.0,
        latent_heat=2.44e6,
        activity_strategy=par.particles.ActivityIdealMass(),
        surface_strategy=par.particles.SurfaceStrategyVolume(
            surface_tension=0.072, density=1000.0
        ),
        vapor_pressure_strategy=buck,
        species_map=CondensationSpeciesMap(("H2O",), ((0, 0),)),
    )
    records.append(
        _bench_pair(
            "latent_heat_water_buck",
            par.Aerosol(particles=p_w, gas=g_w, environment=e_w),
            s_lat,
        )
    )

    # 2. Hygroscopic kappa + composition-weighted surface tension + WaterBuck
    rho_k = np.array([1000.0, 1000.0])
    m_k = (4.0 * np.pi / 3.0) * radii[:, None] ** 3 * rho_k / 2.0
    p_k = par.particles.create_resolved_particle_data(
        masses=m_k[None, :, :].copy(),
        density=rho_k,
        population=1.0,
        volume=n_slots / 1e9,
    )
    s_kap = par.dynamics.CondensationIsothermal(
        molar_mass=m_h2o,
        diffusion_coefficient=2.4e-5,
        accommodation_coefficient=1.0,
        activity_strategy=par.particles.ActivityKappaParameter(
            kappa=np.array([0.0, 0.4]),
            density=rho_k,
            molar_mass=np.array([m_h2o, 0.132]),
            water_index=0,
        ),
        surface_strategy=par.particles.SurfaceStrategyVolume(
            surface_tension=np.array([0.072, 0.045]),
            density=1000.0,
            phase_index=np.array([0, 0]),
        ),
        vapor_pressure_strategy=buck,
        species_map=CondensationSpeciesMap(("H2O",), ((0, 0),)),
    )
    records.append(
        _bench_pair(
            "kappa_weighted_surface_buck",
            par.Aerosol(particles=p_k, gas=g_w, environment=e_w),
            s_kap,
        )
    )

    # 3. Binary non-ideal BAT 2-vapor (H2O + organic)
    g_bat = par.gas.GasData(
        name=["H2O", "ORG"],
        molar_mass=np.array([m_h2o, 0.15]),
        concentration=np.array(
            [[1.05 * buck.saturation_concentration(m_h2o, 298.15), 2e-6]]
        ),
        partitioning=np.array([True, True]),
    )
    e_bat = par.gas.EnvironmentData(
        temperature=np.array([298.15]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.array([[1.05, 2.0]]),
    )
    s_bat = par.dynamics.CondensationIsothermal(
        molar_mass=np.array([m_h2o, 0.15]),
        diffusion_coefficient=np.array([2.4e-5, 1.0e-5]),
        accommodation_coefficient=np.array([1.0, 0.8]),
        activity_strategy=par.particles.ActivityBAT(0.15, 0.6, 1000.0),
        surface_strategy=par.particles.SurfaceStrategyVolume(
            surface_tension=0.072, density=1000.0
        ),
        vapor_pressure_strategy=[
            buck,
            par.gas.ConstantVaporPressureStrategy(0.01),
        ],
        species_map=CondensationSpeciesMap(("H2O", "ORG"), ((0, 0), (1, 1))),
    )
    records.append(
        _bench_pair(
            "bat_2vapor_water_organic",
            par.Aerosol(particles=p_k, gas=g_bat, environment=e_bat),
            s_bat,
        )
    )

    # 4. 64-step 4-vapor evolution: signed errors & size quantiles vs ODE oracle
    ev_init, ev_strat = initial_state(1, 256, 4, 1.8, volatiles=4)
    horizon = 64 * DT
    oracle_ode = CondensationODE(
        ev_init, ev_strat, method="ros3", rtol=1e-9, algorithm_mode="optimized"
    )
    while oracle_ode.time < horizon:
        oracle_ode.step(horizon)
    oracle = oracle_ode.snapshot()
    oracle_d = 2e9 * np.cbrt(
        3.0
        * np.sum(oracle.particles.masses[0] / oracle.particles.density, axis=1)
        / (4.0 * np.pi)
    )
    oracle_q = np.percentile(oracle_d, [10, 50, 90])

    dist_summary = {}
    for mode in MODES:
        proc = par.dynamics.MassCondensation(ev_strat, algorithm_mode=mode)
        with proc.prepare(
            ev_init,
            time_step=DT,
            device="cuda:0",
            condensation_reduction="chunked",
        ) as sim:
            sim.capture()
            sim.run(64)
            snap = sim.snapshot()
        diam_nm = 2e9 * np.cbrt(
            3.0
            * np.sum(snap.particles.masses[0] / snap.particles.density, axis=1)
            / (4.0 * np.pi)
        )
        quant_err_nm = (
            np.percentile(diam_nm, [10, 50, 90]) - oracle_q
        ).tolist()
        signed_gas_rel = (
            (snap.gas.concentration[0] - oracle.gas.concentration[0])
            / oracle.gas.concentration[0]
        ).tolist()
        max_mass_rel = float(
            np.max(
                np.abs(snap.particles.masses - oracle.particles.masses)
                / np.maximum(oracle.particles.masses, 1e-30)
            )
        )
        dist_summary[mode] = dict(
            quantile_error_nm_d10_d50_d90=quant_err_nm,
            signed_gas_rel_error=signed_gas_rel,
            max_rel_mass_error_vs_ode=max_mass_rel,
        )
    records.append(
        dict(
            kind="time_evolution_64steps",
            slots=256,
            materials=4,
            volatiles=4,
            horizon_s=horizon,
            modes=dist_summary,
        )
    )
    return records


def main():  # noqa: C901
    """Print one JSON record per workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--staggered", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--matrix", action="store_true")
    args = parser.parse_args()
    wp.config.quiet = True
    device = wp.get_device("cuda:0")
    meta = dict(device=device.name, warp=wp.__version__)

    cases = [
        (1, 128, 1, 2.0, False, 1, "auto"),
        (1, 1024, 4, 2.0, False, 4, "chunked"),
        (1, 10000, 1, 0.5, False, 1, "auto"),
        (1, 10000, 4, 2.0, False, 1, "auto"),
        (1, 10000, 4, 2.0, False, 4, "auto"),
        (8, 10000, 4, 0.5, False, 4, "auto"),
        (8, 10000, 16, 2.0, True, 1, "auto"),
        (8, 10000, 16, 2.0, False, 16, "auto"),
    ]
    if args.large:
        cases.extend(
            [
                (1, 100000, 1, 2.0, False, 1, "auto"),
                (1, 100000, 4, 2.0, False, 4, "auto"),
                (1, 500000, 4, 2.0, False, 1, "auto"),
                (512, 10000, 4, 2.0, False, 1, "auto"),
                (512, 10000, 4, 2.0, False, 4, "auto"),
            ]
        )
    for b, n, m, ratio, sparse, vol, red in cases:
        rec = dict(
            **meta,
            **measure(b, n, m, ratio, sparse, volatiles=vol, reduction=red),
        )
        print(json.dumps(rec, allow_nan=False), flush=True)

    if args.ablation:
        for b, n, m, vol in (
            (1, 10000, 4, 4),
            (8, 10000, 16, 16),
            (512, 10000, 4, 1),
            (512, 10000, 4, 4),
        ):
            rec = dict(**meta, **measure_gpu_ablation(b, n, m, vol))
            print(json.dumps(rec, allow_nan=False), flush=True)

    if args.cpu:
        for b, n, m, vol in (
            (1, 1000, 4, 4),
            (1, 10000, 1, 1),
            (1, 10000, 4, 4),
            (8, 10000, 4, 1),
            (64, 500, 4, 4),
            (256, 100, 4, 4),
            (1, 10000, 16, 16),
        ):
            rec = dict(**meta, **measure_cpu_fixed(b, n, m, 2.0, volatiles=vol))
            print(json.dumps(rec, allow_nan=False), flush=True)

    if args.staggered:
        for batches, theta_mode, shuffle in (
            (10, "half", False),
            (20, "random", True),
            (50, "half", False),
        ):
            rec = dict(
                **meta,
                **measure_cpu_staggered(
                    1, 10000, 4, 4, batches, theta_mode, shuffle
                ),
            )
            print(json.dumps(rec, allow_nan=False), flush=True)

    if args.adaptive:
        adaptive_cases = [
            (1, 1000, 1, 1, 0.05),
            (1, 1000, 4, 4, 0.05),
            (8, 1000, 4, 4, 0.05),
            (1, 10000, 4, 4, 0.05),
        ]
        if args.large:
            adaptive_cases.extend(
                [
                    (1, 50000, 1, 1, 0.02),
                    (1, 50000, 4, 4, 0.02),
                    (1, 100000, 1, 1, 0.02),
                    (1, 100000, 4, 4, 0.02),
                ]
            )
        for method in ("rk23", "ros3"):
            for b, n, m, vol, horizon in adaptive_cases:
                rec = dict(
                    **meta,
                    **measure_adaptive(b, n, m, vol, method, horizon=horizon),
                )
                print(json.dumps(rec, allow_nan=False), flush=True)

    if args.matrix:
        for rec in measure_strategy_matrix():
            print(json.dumps(dict(**meta, **rec), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
