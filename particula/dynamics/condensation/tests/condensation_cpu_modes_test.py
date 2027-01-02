"""Verify CPU fixed-step and adaptive condensation algorithm modes."""

from contextlib import nullcontext
from decimal import Decimal, localcontext

import numpy as np
import particula as par
import pytest
from particula import citations
from particula._cpu_batch import arrays, detached
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.execution import CPUExecutionContext
from particula.execution.condensation_ode import CondensationODE
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.forcing import EnvironmentForcing
from particula.execution.ode import TrialDomainError
from particula.util.constants import GAS_CONSTANT


def _multivapor_fixture(
    boxes=2,
    slots=64,
    n_mat=4,
    n_vol=4,
    *,
    ratio=2.0,
    sparse=False,
    permute=False,
    latent=False,
    phased=False,
    activity_kind="ideal_molar",
    update_gases=True,
):
    """Build a multi-box resolved aerosol with configurable physics."""
    radii = np.geomspace(60e-9, 240e-9, slots)
    density = np.linspace(1000.0, 1500.0, n_mat)
    masses_1 = (4.0 * np.pi / 3.0) * radii[:, None] ** 3 * density / n_mat
    masses = np.broadcast_to(masses_1, (boxes, slots, n_mat)).copy()
    population = np.ones((boxes, slots), dtype=np.float64)
    if sparse:
        population[:, ::3] = 0.0
        masses[:, ::3, :] = 0.0
    volumes = np.linspace(1.0, 2.5, boxes) * (slots / 1e10)
    particles = par.particles.create_resolved_particle_data(
        masses=masses,
        density=density,
        population=population,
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
    acts_mat = moles / moles.sum()
    conc = np.empty((boxes, n_vol), dtype=np.float64)
    for g_idx, p_idx in pairs:
        eq_c = (
            acts_mat[p_idx]
            * vp_vals[g_idx]
            * gas_molar[g_idx]
            / (GAS_CONSTANT * temp)
        )
        conc[:, g_idx] = ratio * eq_c
    names = tuple(f"G{i}" for i in range(n_vol))
    gas = par.gas.GasData(
        name=list(names),
        molar_mass=gas_molar,
        concentration=conc,
        partitioning=np.ones(n_vol, dtype=bool),
    )
    env = par.gas.EnvironmentData(
        temperature=np.linspace(295.0, 300.0, boxes),
        pressure=np.linspace(98000.0, 102000.0, boxes),
        saturation_ratio=np.full((boxes, n_vol), ratio),
    )
    aerosol = par.Aerosol(particles=particles, gas=gas, environment=env)

    if activity_kind == "ideal_molar":
        act = par.particles.ActivityIdealMolar(molar_mass=molar)
    elif activity_kind == "ideal_mass":
        act = par.particles.ActivityIdealMass()
    elif activity_kind == "ideal_volume":
        from particula.particles.activity_strategies import (
            ActivityIdealVolume,
        )

        act = ActivityIdealVolume(density=density)
    elif activity_kind == "kappa":
        kappas = np.linspace(0.0, 0.6, n_mat)
        kappas[0] = 0.0
        act = par.particles.ActivityKappaParameter(
            kappa=kappas,
            density=density,
            molar_mass=molar,
            water_index=0,
        )
    elif activity_kind == "bat":
        act = par.particles.ActivityBAT(
            molar_mass=float(molar[1]),
            oxygen2carbon=0.6,
            density=float(density[1]),
        )
    else:
        raise ValueError(activity_kind)

    surface = par.particles.SurfaceStrategyVolume(
        surface_tension=np.linspace(0.072, 0.04, n_mat),
        density=density if phased else 1000.0,
        phase_index=np.zeros(n_mat, dtype=int) if phased else None,
    )
    vapor = par.gas.ConstantVaporPressureStrategy(vp_vals)
    smap = CondensationSpeciesMap(names, pairs)
    cls = (
        par.dynamics.CondensationLatentHeat
        if latent
        else par.dynamics.CondensationIsothermal
    )
    kwargs = dict(
        molar_mass=gas_molar,
        diffusion_coefficient=np.linspace(2.4e-5, 1.1e-5, n_vol),
        accommodation_coefficient=np.linspace(1.0, 0.7, n_vol),
        update_gases=update_gases,
        activity_strategy=act,
        surface_strategy=surface,
        vapor_pressure_strategy=vapor,
        species_map=smap,
    )
    if latent:
        kwargs["latent_heat"] = 2.26e6
        kwargs["heat_transition_factor"] = (
            np.linspace(0.3, 0.9, n_vol) if latent == "separate" else None
        )
    strategy = cls(**kwargs)
    return aerosol, strategy


@pytest.mark.parametrize(
    "activity_kind,n_mat,n_vol,phased",
    [
        ("ideal_molar", 4, 4, False),
        ("ideal_molar", 4, 2, True),
        ("ideal_mass", 3, 2, False),
        ("ideal_volume", 3, 2, False),
        ("kappa", 3, 1, False),
        ("bat", 2, 2, False),
    ],
)
@pytest.mark.parametrize("latent", [False, True, "separate"])
def test_cpu_fixed_step_modes_match_reference(
    activity_kind, n_mat, n_vol, phased, latent
):
    """CPU optimized matches reference to fp64 and mixed_precision conserves mass."""
    base, strategy = _multivapor_fixture(
        boxes=2,
        slots=300,
        n_mat=n_mat,
        n_vol=n_vol,
        ratio=1.8,
        sparse=True,
        permute=(n_vol > 1 and activity_kind != "bat"),
        latent=latent,
        phased=phased,
        activity_kind=activity_kind,
    )
    results = {}
    energies = {}
    for mode in ("reference", "optimized", "mixed_precision"):
        state = detached(base)
        proc = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
        out = proc.execute(state, time_step=2e-4, sub_steps=4)
        assert out is state
        results[mode] = state
        if latent:
            energies[mode] = proc.last_latent_heat_energy.copy()

    ref = results["reference"]
    opt = results["optimized"]
    mp = results["mixed_precision"]
    np.testing.assert_allclose(
        opt.particles.masses, ref.particles.masses, rtol=1e-13, atol=1e-30
    )
    np.testing.assert_allclose(
        opt.gas.concentration, ref.gas.concentration, rtol=1e-13, atol=1e-28
    )
    np.testing.assert_array_equal(
        opt.particles.population, ref.particles.population
    )
    np.testing.assert_allclose(
        mp.particles.masses, ref.particles.masses, rtol=2e-5, atol=1e-28
    )
    np.testing.assert_allclose(
        mp.gas.concentration, ref.gas.concentration, rtol=2e-5, atol=1e-26
    )
    if latent:
        np.testing.assert_allclose(
            energies["optimized"], energies["reference"], rtol=1e-12, atol=1e-25
        )
        np.testing.assert_allclose(
            energies["mixed_precision"],
            energies["reference"],
            rtol=2e-5,
            atol=1e-23,
        )

    # Verify MassCondensation.rate() parity across modes.
    r_ref = par.dynamics.MassCondensation(
        strategy, algorithm_mode="reference"
    ).rate(base)
    r_opt = par.dynamics.MassCondensation(
        strategy, algorithm_mode="optimized"
    ).rate(base)
    r_mp = par.dynamics.MassCondensation(
        strategy, algorithm_mode="mixed_precision"
    ).rate(base)
    np.testing.assert_allclose(r_opt, r_ref, rtol=1e-13, atol=1e-24)
    np.testing.assert_allclose(r_mp, r_ref, rtol=2e-5, atol=1e-16)

    # Independent mass conservation check across all modes.
    weights = base.particles.population / base.particles.volume[:, None]
    for mode in ("reference", "optimized", "mixed_precision"):
        state = results[mode]
        for g_idx, p_idx in strategy.species_map.gas_to_particle:
            before = (
                np.sum(base.particles.masses[..., p_idx] * weights, axis=1)
                + base.gas.concentration[:, g_idx]
            )
            after = (
                np.sum(state.particles.masses[..., p_idx] * weights, axis=1)
                + state.gas.concentration[:, g_idx]
            )
            np.testing.assert_allclose(after, before, rtol=1e-13, atol=1e-28)


def test_cpu_fixed_step_edge_cases():
    """Verify full evaporation retirement, uptake limiting, zero dt, and errors."""
    # Full evaporation & slot retirement.
    base, strategy = _multivapor_fixture(
        boxes=2, slots=32, n_mat=2, n_vol=2, ratio=0.0, sparse=False
    )
    strategy.vapor_pressure_strategy = par.gas.ConstantVaporPressureStrategy(
        np.array([1e6, 1e6])
    )
    for mode in ("reference", "optimized", "mixed_precision"):
        state = detached(base)
        par.dynamics.MassCondensation(strategy, algorithm_mode=mode).execute(
            state, time_step=1.0, sub_steps=2
        )
        assert np.all(state.particles.masses == 0.0)
        assert np.all(state.particles.population == 0.0)
        assert np.all(state.particles.charge == 0.0)
        weights = base.particles.population / base.particles.volume[:, None]
        for g_idx, p_idx in strategy.species_map.gas_to_particle:
            before = np.sum(base.particles.masses[..., p_idx] * weights, axis=1)
            np.testing.assert_allclose(
                state.gas.concentration[:, g_idx], before, rtol=1e-13
            )

    # Uptake-limited scaling with finite tiny vapor reservoir.
    base_lim, strat_lim = _multivapor_fixture(
        boxes=2, slots=300, n_mat=2, n_vol=2, ratio=100.0
    )
    strat_lim.vapor_pressure_strategy = par.gas.ConstantVaporPressureStrategy(
        np.array([1e-10, 1e-10])
    )
    base_lim.gas.concentration[:] = 1e-11
    ref_lim = detached(base_lim)
    opt_lim = detached(base_lim)
    par.dynamics.MassCondensation(
        strat_lim, algorithm_mode="reference"
    ).execute(ref_lim, time_step=10.0, sub_steps=2)
    par.dynamics.MassCondensation(
        strat_lim, algorithm_mode="optimized"
    ).execute(opt_lim, time_step=10.0, sub_steps=2)
    assert np.all(opt_lim.gas.concentration >= 0.0)
    np.testing.assert_allclose(
        opt_lim.particles.masses,
        ref_lim.particles.masses,
        rtol=1e-12,
        atol=1e-30,
    )

    # Zero timestep is a validated no-op.
    zero_state = detached(base_lim)
    par.dynamics.MassCondensation(
        strat_lim, algorithm_mode="optimized"
    ).execute(zero_state, time_step=0.0, sub_steps=2)
    np.testing.assert_array_equal(
        zero_state.particles.masses, base_lim.particles.masses
    )
    np.testing.assert_array_equal(
        zero_state.gas.concentration, base_lim.gas.concentration
    )

    # Invalid algorithm_mode rejected.
    with pytest.raises(ValueError, match="algorithm_mode"):
        par.dynamics.MassCondensation(strat_lim, algorithm_mode="bogus")


def test_cpu_zero_flux_equilibrium_preserves_state():
    """Exact Kelvin + ideal-activity equilibrium produces zero drift."""
    radii = np.array([150e-9, 150e-9])
    density = np.array([1000.0, 1200.0])
    masses = np.broadcast_to(
        (4.0 * np.pi / 3.0) * radii[:, None] ** 3 * density / 2.0, (1, 2, 2)
    ).copy()
    particles = par.particles.create_resolved_particle_data(
        masses=masses, density=density, population=1.0, volume=1e-6
    )
    molar = np.array([0.018, 0.1])
    temp = 298.15
    vp = np.array([0.02, 0.05])
    surface = par.particles.SurfaceStrategyVolume(
        surface_tension=0.072, density=1000.0
    )
    activity = par.particles.ActivityIdealMolar(molar_mass=molar)
    acts = activity.activity(masses[0])
    eq_conc = np.empty((1, 2), dtype=np.float64)
    for i in range(2):
        kel = float(
            surface.kelvin_term(radii[0], float(molar[i]), masses[0, 0], temp)
        )
        eq_conc[0, i] = (
            acts[0, i] * vp[i] * kel * molar[i] / (GAS_CONSTANT * temp)
        )
    gas = par.gas.GasData(
        name=["A", "B"],
        molar_mass=molar,
        concentration=eq_conc,
        partitioning=np.array([True, True]),
    )
    env = par.gas.EnvironmentData(
        temperature=np.array([temp]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.ones((1, 2)),
    )
    base = par.Aerosol(particles=particles, gas=gas, environment=env)
    strategy = par.dynamics.CondensationIsothermal(
        molar_mass=molar,
        diffusion_coefficient=2.4e-5,
        accommodation_coefficient=1.0,
        activity_strategy=activity,
        surface_strategy=surface,
        vapor_pressure_strategy=par.gas.ConstantVaporPressureStrategy(vp),
        species_map=CondensationSpeciesMap(("A", "B"), ((0, 0), (1, 1))),
    )
    for mode, atol in (
        ("reference", 1e-34),
        ("optimized", 1e-34),
        ("mixed_precision", 1e-26),
    ):
        state = detached(base)
        par.dynamics.MassCondensation(strategy, algorithm_mode=mode).execute(
            state, time_step=1e-3, sub_steps=4
        )
        np.testing.assert_allclose(
            state.particles.masses, base.particles.masses, rtol=1e-7, atol=atol
        )


@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
@pytest.mark.parametrize("forcing_enabled", [False, True])
def test_cpu_adaptive_condensation_ode_modes_match(method, forcing_enabled):
    """CPU CondensationODE optimized matches reference across multi-vapor ODEs."""
    base, strategy = _multivapor_fixture(
        boxes=2,
        slots=40,
        n_mat=4,
        n_vol=4,
        ratio=1.6,
        sparse=True,
        permute=True,
        phased=True,
    )
    forcing = (
        (lambda t: (298.15 - 2.0 * t, 101325.0)) if forcing_enabled else None
    )
    snaps = {}
    for mode in ("reference", "optimized"):
        ode = CondensationODE(
            base,
            strategy,
            method=method,
            rtol=1e-6,
            forcing=forcing,
            algorithm_mode=mode,
        )
        while ode.time < 0.02:
            ode.step(0.02)
        snaps[mode] = ode.snapshot()

    np.testing.assert_allclose(
        snaps["optimized"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=1e-8,
        atol=1e-28,
    )
    np.testing.assert_allclose(
        snaps["optimized"].gas.concentration,
        snaps["reference"].gas.concentration,
        rtol=1e-8,
        atol=1e-26,
    )
    with pytest.raises(ValueError, match="algorithm_mode"):
        CondensationODE(base, strategy, algorithm_mode="invalid")


@pytest.mark.parametrize(
    "theta_mode,shuffle", [("half", False), ("random", True)]
)
def test_cpu_staggered_modes_match_reference_and_rng(theta_mode, shuffle):
    """Staggered CPU fast path preserves exact geometry reuse and RNG stream."""
    base, iso = _multivapor_fixture(
        boxes=1,
        slots=128,
        n_mat=4,
        n_vol=4,
        ratio=1.8,
        sparse=True,
        permute=True,
    )
    results = {}
    for mode in ("reference", "optimized", "mixed_precision"):
        strat = par.dynamics.CondensationIsothermalStaggered(
            molar_mass=iso.molar_mass,
            diffusion_coefficient=iso.diffusion_coefficient,
            accommodation_coefficient=iso.accommodation_coefficient,
            activity_strategy=iso.activity_strategy,
            surface_strategy=iso.surface_strategy,
            vapor_pressure_strategy=iso.vapor_pressure_strategy,
            species_map=iso.species_map,
            num_batches=8,
            theta_mode=theta_mode,
            shuffle_each_step=shuffle,
            random_state=np.random.default_rng(77),
        )
        state = detached(base)
        par.dynamics.MassCondensation(strat, algorithm_mode=mode).execute(
            state, time_step=2e-4, sub_steps=3
        )
        results[mode] = state

    np.testing.assert_allclose(
        results["optimized"].particles.masses,
        results["reference"].particles.masses,
        rtol=1e-13,
        atol=1e-30,
    )
    np.testing.assert_allclose(
        results["optimized"].gas.concentration,
        results["reference"].gas.concentration,
        rtol=1e-13,
        atol=1e-28,
    )
    np.testing.assert_allclose(
        results["mixed_precision"].particles.masses,
        results["reference"].particles.masses,
        rtol=2e-5,
        atol=1e-28,
    )


def test_cpu_adaptive_kappa_and_fixed_gas_arrowhead_solver():
    """Verify analytic CPU arrowhead ROS3 on kappa activity and fixed gas."""
    for update_gases in (True, False):
        base, strategy = _multivapor_fixture(
            boxes=2,
            slots=32,
            n_mat=3,
            n_vol=1,
            ratio=1.5,
            activity_kind="kappa",
            update_gases=update_gases,
        )
        snaps = {}
        for mode in ("reference", "optimized"):
            ode = CondensationODE(
                base, strategy, method="ros3", rtol=1e-6, algorithm_mode=mode
            )
            while ode.time < 0.01:
                ode.step(0.01)
            snaps[mode] = ode.snapshot()
        np.testing.assert_allclose(
            snaps["optimized"].particles.masses,
            snaps["reference"].particles.masses,
            rtol=1e-8,
            atol=1e-28,
        )
        np.testing.assert_allclose(
            snaps["optimized"].gas.concentration,
            snaps["reference"].gas.concentration,
            rtol=1e-8,
            atol=1e-26,
        )


@pytest.mark.parametrize("ratio", [2.0, 0.5, 1.015])
@pytest.mark.parametrize(
    "activity_kind,latent",
    [("ideal_molar", False), ("kappa", True), ("ideal_molar", "separate")],
)
def test_cpu_multibox_batched_3d_matches_reference(
    ratio, activity_kind, latent
):
    """Verify batched 3D (B, N, V) CPU path across ideal, kappa, and latent."""
    n_vol = 1 if activity_kind == "kappa" else 4
    base, strategy = _multivapor_fixture(
        boxes=8,
        slots=64,
        n_mat=4,
        n_vol=n_vol,
        ratio=ratio,
        permute=(n_vol > 1),
        latent=latent,
        activity_kind=activity_kind,
    )
    results = {}
    energies = {}
    for mode in ("reference", "optimized", "mixed_precision"):
        state = detached(base)
        proc = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
        proc.execute(state, time_step=2e-4, sub_steps=4)
        results[mode] = state
        if latent:
            energies[mode] = proc.last_latent_heat_energy.copy()
    np.testing.assert_allclose(
        results["optimized"].particles.masses,
        results["reference"].particles.masses,
        rtol=1e-13,
        atol=1e-30,
    )
    np.testing.assert_allclose(
        results["optimized"].gas.concentration,
        results["reference"].gas.concentration,
        rtol=1e-13,
        atol=1e-28,
    )
    np.testing.assert_allclose(
        results["mixed_precision"].particles.masses,
        results["reference"].particles.masses,
        rtol=2e-5,
        atol=1e-28,
    )
    if latent:
        np.testing.assert_allclose(
            energies["optimized"], energies["reference"], rtol=1e-12, atol=1e-25
        )
        np.testing.assert_allclose(
            energies["mixed_precision"],
            energies["reference"],
            rtol=2e-5,
            atol=1e-22,
        )


@pytest.mark.parametrize(
    "o2c,func_group",
    [
        (0.15, None),
        (0.6, None),
        (1.4, None),
        (0.45, "carboxylic_acid"),
    ],
)
def test_cpu_bat_all_oc_blending_regimes_and_pure_water(o2c, func_group):
    """Verify precomputed BAT fast path across low/mid/high O:C and pure water."""
    base, strategy = _multivapor_fixture(
        boxes=1,
        slots=48,
        n_mat=2,
        n_vol=2,
        ratio=1.5,
        activity_kind="bat",
    )
    # Include a pure-water slot (organic mass = 0) and a vacant slot.
    base.particles.masses[0, 0, 1] = 0.0
    base.particles.population[0, 1] = 0.0
    base.particles.masses[0, 1, :] = 0.0
    strategy.activity_strategy = par.particles.ActivityBAT(
        molar_mass=0.14,
        oxygen2carbon=o2c,
        density=1400.0,
        functional_group=func_group,
    )
    ref = detached(base)
    opt = detached(base)
    par.dynamics.MassCondensation(strategy, algorithm_mode="reference").execute(
        ref, time_step=2e-4, sub_steps=4
    )
    par.dynamics.MassCondensation(strategy, algorithm_mode="optimized").execute(
        opt, time_step=2e-4, sub_steps=4
    )
    np.testing.assert_allclose(
        opt.particles.masses, ref.particles.masses, rtol=1e-13, atol=1e-30
    )
    np.testing.assert_allclose(
        opt.gas.concentration, ref.gas.concentration, rtol=1e-13, atol=1e-28
    )


@pytest.mark.parametrize("permute", [False, True])
def test_cpu_l2_blocked_large_rate_path_matches_reference(permute):
    """Verify L2-cache-blocked rate kernel (N*V >= 100,000) & zero-pop masking."""
    # 7,000 x 16 = 112,000 elements triggers _evaluate_box_rates_blocked.
    base, strategy = _multivapor_fixture(
        boxes=1,
        slots=7000,
        n_mat=16,
        n_vol=16,
        ratio=1.8,
        sparse=True,
        permute=permute,
    )
    r_ref = par.dynamics.MassCondensation(
        strategy, algorithm_mode="reference"
    ).rate(base)
    r_opt = par.dynamics.MassCondensation(
        strategy, algorithm_mode="optimized"
    ).rate(base)
    np.testing.assert_allclose(r_opt, r_ref, rtol=1e-13, atol=1e-28)

    ref = detached(base)
    opt = detached(base)
    par.dynamics.MassCondensation(strategy, algorithm_mode="reference").execute(
        ref, time_step=1e-4, sub_steps=2
    )
    par.dynamics.MassCondensation(strategy, algorithm_mode="optimized").execute(
        opt, time_step=1e-4, sub_steps=2
    )
    np.testing.assert_allclose(
        opt.particles.masses, ref.particles.masses, rtol=1e-13, atol=1e-30
    )
    np.testing.assert_allclose(
        opt.gas.concentration, ref.gas.concentration, rtol=1e-13, atol=1e-28
    )


@pytest.mark.parametrize("method", ["rk23", "ros3"])
@pytest.mark.parametrize("activity_kind", ["ideal_molar", "kappa"])
def test_cpu_multibox_batched_condensation_ode_matches_reference(
    method, activity_kind
):
    """Verify multi-box 3D batched RHS in CondensationODE (B >= 4)."""
    n_vol = 1 if activity_kind == "kappa" else 4
    base, strategy = _multivapor_fixture(
        boxes=6,
        slots=16,
        n_mat=4,
        n_vol=n_vol,
        ratio=1.6,
        sparse=True,
        permute=(n_vol > 1),
        activity_kind=activity_kind,
    )
    snaps = {}
    for mode in ("reference", "optimized"):
        ode = CondensationODE(
            base, strategy, method=method, rtol=1e-6, algorithm_mode=mode
        )
        while ode.time < 0.02:
            ode.step(0.02)
        snaps[mode] = ode.snapshot()
    np.testing.assert_allclose(
        snaps["optimized"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=1e-8,
        atol=1e-28,
    )
    np.testing.assert_allclose(
        snaps["optimized"].gas.concentration,
        snaps["reference"].gas.concentration,
        rtol=1e-8,
        atol=1e-26,
    )


@pytest.mark.parametrize("activity_kind", ["ideal_molar", "kappa"])
@pytest.mark.parametrize("latent", [False, True, "separate"])
def test_cpu_l2_blocked_mixed_precision_kappa_and_latent_heat(
    activity_kind, latent
):
    """Verify blocked rate kernel (N*V >= 100,000) for mp, kappa, and latent."""
    # 25,000 x 4 = 100,000 triggers _evaluate_box_rates_blocked for both
    # ideal_molar and kappa (with water at lane 0 + 3 volatile species).
    base, strategy = _multivapor_fixture(
        boxes=1,
        slots=25_000,
        n_mat=4,
        n_vol=4,
        ratio=1.8,
        sparse=True,
        permute=True,
        latent=latent,
        activity_kind=activity_kind,
    )
    r_ref = par.dynamics.MassCondensation(
        strategy, algorithm_mode="reference"
    ).rate(base)
    r_opt = par.dynamics.MassCondensation(
        strategy, algorithm_mode="optimized"
    ).rate(base)
    r_mp = par.dynamics.MassCondensation(
        strategy, algorithm_mode="mixed_precision"
    ).rate(base)
    np.testing.assert_allclose(r_opt, r_ref, rtol=1e-13, atol=1e-26)
    np.testing.assert_allclose(r_mp, r_ref, rtol=2e-5, atol=1e-18)

    results = {}
    energies = {}
    for mode in ("reference", "optimized", "mixed_precision"):
        state = detached(base)
        proc = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
        proc.execute(state, time_step=1e-4, sub_steps=2)
        results[mode] = state
        if latent:
            energies[mode] = proc.last_latent_heat_energy.copy()

    np.testing.assert_allclose(
        results["optimized"].particles.masses,
        results["reference"].particles.masses,
        rtol=1e-13,
        atol=1e-30,
    )
    np.testing.assert_allclose(
        results["optimized"].gas.concentration,
        results["reference"].gas.concentration,
        rtol=1e-13,
        atol=1e-28,
    )
    np.testing.assert_allclose(
        results["mixed_precision"].particles.masses,
        results["reference"].particles.masses,
        rtol=2e-5,
        atol=1e-28,
    )
    if latent:
        np.testing.assert_allclose(
            energies["optimized"], energies["reference"], rtol=1e-12, atol=1e-24
        )
        np.testing.assert_allclose(
            energies["mixed_precision"],
            energies["reference"],
            rtol=2e-5,
            atol=1e-22,
        )


@pytest.mark.parametrize("method", ["rk23", "ros3"])
@pytest.mark.parametrize("vp_mode", ["constant", "buck_list"])
def test_cpu_multibox_batched_ode_with_forcing_and_viscosity(method, vp_mode):
    """Verify batched multi-box ODE RHS under per-box T/P forcing and viscosity."""
    boxes = 6
    base, strategy = _multivapor_fixture(
        boxes=boxes,
        slots=16,
        n_mat=4,
        n_vol=4,
        ratio=1.6,
        sparse=True,
        permute=True,
        activity_kind="ideal_molar",
    )
    if vp_mode == "buck_list":
        strategy.vapor_pressure_strategy = [
            par.gas.WaterBuckStrategy(),
            par.gas.ConstantVaporPressureStrategy(0.02),
            par.gas.ConstantVaporPressureStrategy(0.04),
            par.gas.ConstantVaporPressureStrategy(0.08),
        ]
        # Scale gas lane 0 near Buck equilibrium for its mapped particle lane.
        p_idx0 = dict(strategy.species_map.gas_to_particle)[0]
        acts0 = strategy.activity_strategy.activity(base.particles.masses[0])[
            1, p_idx0
        ]
        p_sat = float(par.gas.WaterBuckStrategy().pure_vapor_pressure(298.15))
        base.gas.concentration[:, 0] = (
            1.05
            * acts0
            * p_sat
            * base.gas.molar_mass[0]
            / (GAS_CONSTANT * 298.15)
        )
    horizon = 2e-5 if vp_mode == "buck_list" else 0.015
    base_t = np.linspace(296.0, 299.0, boxes)
    base_p = np.linspace(95000.0, 103000.0, boxes)

    def forcing(t):
        return (base_t - 40.0 * t, base_p - 5000.0 * t)

    visc = np.linspace(1.75e-5, 1.90e-5, boxes)
    snaps = {}
    for mode in ("reference", "optimized"):
        ode = CondensationODE(
            base,
            strategy,
            method=method,
            rtol=1e-6,
            first_step=horizon / 10.0,
            forcing=forcing,
            dynamic_viscosity=visc,
            algorithm_mode=mode,
        )
        while ode.time < horizon:
            ode.step(horizon)
        snaps[mode] = ode.snapshot()
    np.testing.assert_allclose(
        snaps["optimized"].particles.masses,
        snaps["reference"].particles.masses,
        rtol=1e-8,
        atol=1e-28,
    )
    np.testing.assert_allclose(
        snaps["optimized"].gas.concentration,
        snaps["reference"].gas.concentration,
        rtol=1e-8,
        atol=1e-26,
    )


def test_cpu_batched_and_blocked_latent_heat_cannot_omit_thermal_resistance():
    """Guard against silently omitting thermal resistance for latent plans."""
    from particula.dynamics.condensation._optimized_cpu import (
        _evaluate_batched_3d_rates,
        _evaluate_box_rates_blocked,
        build_fast_cpu_plan,
    )

    base, strategy = _multivapor_fixture(
        boxes=4, slots=16, n_mat=2, n_vol=2, ratio=1.8, latent=True
    )
    plan = build_fast_cpu_plan(strategy, base)
    bp0 = plan.boxes[0]
    temps = np.array([bp.temperature for bp in plan.boxes], dtype=np.float64)
    mfps = np.array([bp.vapor_paths for bp in plan.boxes], dtype=np.float64)
    pure_vp = np.stack([bp.pure_vp for bp in plan.boxes], axis=0)
    with pytest.raises(ValueError, match="latent_heat"):
        _evaluate_batched_3d_rates(
            plan,
            base.particles.masses,
            base.particles.population,
            base.gas.concentration,
            temps,
            mfps,
            pure_vp,
            None,
            None,
            mixed_precision=False,
        )
    with pytest.raises(ValueError, match="latent_heat"):
        _evaluate_box_rates_blocked(
            plan,
            bp0,
            base.particles.masses[0],
            base.particles.population[0],
            base.gas.concentration[0],
            bp0.temperature,
            bp0.vapor_paths,
            bp0.pure_vp,
            latent_heat=None,
            thermal_k=0.0,
        )


@pytest.mark.parametrize("method", ["ros2", "ros3"])
@pytest.mark.parametrize("n_vol", [1, 3])
def test_empty_box_has_only_diagonal_gas_block(method, n_vol):
    """Empty boxes have zero flux but still own mapped gas coordinates."""
    state, strategy = _multivapor_fixture(boxes=2, slots=4, n_vol=n_vol)
    particles = state.particles
    particles.population[1] = 0
    particles.charge[1] = 0
    particles.masses[1] = 0
    owner = CondensationODE(state, strategy, method=method)
    h, gamma = 1e-3, 0.5
    solve, matvec = owner.problem.linear_solver(0, owner.solver.state, h, gamma)
    vector = np.arange(1, owner.solver.state.size + 1, dtype=np.float64)
    # Exercise the coupled active block as well as the empty gas block.
    np.testing.assert_allclose(matvec(solve(vector)), vector, rtol=1e-12)
    empty = slice(-n_vol, None)
    np.testing.assert_allclose(
        solve(vector)[empty], vector[empty] * (h * gamma)
    )
    np.testing.assert_allclose(
        matvec(vector)[empty], vector[empty] / (h * gamma)
    )
    owner.step(h)
    np.testing.assert_array_equal(
        owner.snapshot().gas.concentration[1], state.gas.concentration[1]
    )


@pytest.mark.parametrize("invalid", [-1e-15, np.nan, np.inf])
@pytest.mark.parametrize("mode", ["optimized", "mixed_precision"])
def test_multibox_gas_preflight_precedes_all_writes(mode, invalid):
    """Every gas lane in every box must pass admission before transfer."""
    state, strategy = _multivapor_fixture(boxes=4, slots=4, n_vol=1)
    state.gas.concentration[-1, 0] = invalid
    masses = state.particles.masses.copy()
    gas = state.gas.concentration.copy()
    process = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
    with pytest.raises(ValueError, match="gas concentration"):
        process.rate(state)
    with pytest.raises(ValueError, match="gas concentration"):
        process.execute(state, 1e-4)
    np.testing.assert_array_equal(state.particles.masses, masses)
    np.testing.assert_array_equal(state.gas.concentration, gas)


_BOUNDARY_CONCENTRATION = 1.552695059059473e303


def _pressure_limit_state(boxes=4, slots=1, *, staggered=False):
    """Five members per slot in 1 m³, with one vapor at 250.65 K."""
    state, iso = _multivapor_fixture(
        boxes=boxes, slots=slots, n_mat=1, n_vol=1, activity_kind="ideal_mass"
    )
    state.particles.masses[:] = 2e-20
    state.particles.population[:] = 5.0
    state.particles.volume[:] = 1.0
    state.gas.concentration[:] = _BOUNDARY_CONCENTRATION
    state.environment.temperature[:] = 250.65
    cls = (
        par.dynamics.CondensationIsothermalStaggered
        if staggered
        else par.dynamics.CondensationIsothermal
    )
    return state, cls(
        molar_mass=iso.molar_mass,
        activity_strategy=iso.activity_strategy,
        surface_strategy=iso.surface_strategy,
        vapor_pressure_strategy=par.gas.ConstantVaporPressureStrategy(0.01),
        species_map=iso.species_map,
    )


def _pressure_limit_flux(concentration):
    """Independent ideal-gas and unit-accommodation flux in kg/member/s."""
    with localcontext() as ctx:
        ctx.prec = 90
        rt = Decimal(float(GAS_CONSTANT)) * Decimal(250.65)
        molar = Decimal(0.018)
        pressure = Decimal(float(concentration)) * rt / molar
        assert pressure < Decimal(float(np.finfo(float).max))
        pi = Decimal(np.pi)
        radius = (3 * Decimal(2e-20) / (4 * pi * 1000)) ** (Decimal(1) / 3)
        speed = (8 * rt / (pi * molar)).sqrt()
        diffusion = Decimal(2e-5)
        kn = 3 * diffusion / (radius * speed)
        correction = (1 + kn) / (1 + 4 * kn * (Decimal("1.283") + kn) / 3)
        equilibrium = (
            Decimal(0.01)
            * (2 * Decimal(0.072) * molar / (rt * 1000 * radius)).exp()
        )
        conductance = 4 * pi * radius * diffusion * correction
        return float(conductance * (pressure - equilibrium) * molar / rt)


# Allow rounding in FP64 transport or a few FP32 ulps in mixed geometry.
@pytest.mark.parametrize(
    "mode,rtol",
    [("reference", 1e-13), ("optimized", 1e-13), ("mixed_precision", 1e-6)],
)
@pytest.mark.parametrize(
    "boxes,slots,staggered",
    [(3, 1, False), (4, 1, False), (1, 100_000, False), (1, 1, True)],
)
def test_finite_pressure_flux(mode, rtol, boxes, slots, staggered):
    """Check both neighbors across per-box, batched, blocked and swept rates."""
    for concentration in (
        np.nextafter(_BOUNDARY_CONCENTRATION, 0.0),
        _BOUNDARY_CONCENTRATION,
    ):
        state, strategy = _pressure_limit_state(
            boxes, slots, staggered=staggered
        )
        state.gas.concentration[:] = concentration
        expected = _pressure_limit_flux(concentration)
        process = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
        with np.errstate(over="raise"):
            rate = process.rate(state)
            process.execute(state, 1e-307)
        gain = state.particles.masses - 2e-20
        for actual, target in ((rate, 5 * expected), (gain, expected * 1e-307)):
            assert np.all(np.isfinite(actual) & (actual > 0))
            np.testing.assert_allclose(actual, target, rtol=rtol, atol=0)


@pytest.mark.parametrize(
    "mode,rtol", [("optimized", 1e-13), ("mixed_precision", 1e-6)]
)
def test_finite_pressure_mapped_box(mode, rtol):
    """Only gas 1 in the last box hits the boundary, feeding material 0."""
    state, strategy = _multivapor_fixture(
        boxes=4, slots=1, n_mat=2, n_vol=2, permute=True
    )
    state.particles.volume[:] = 1.0
    state.gas.concentration[:] = [1e302, 3e302]
    state.environment.temperature[-1] = 250.65
    state.gas.concentration[-1, 1] = _BOUNDARY_CONCENTRATION
    before = state.particles.masses.copy()
    reference = detached(state)
    results = []
    for sample, algorithm in ((reference, "reference"), (state, mode)):
        process = par.dynamics.MassCondensation(
            strategy, algorithm_mode=algorithm
        )
        rate = process.rate(sample)
        process.execute(sample, 1e-307)
        results.append((rate, sample.particles.masses - before))
    for actual, expected in zip(results[1], results[0], strict=True):
        assert np.all(np.isfinite(actual) & (actual > 0))
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=0)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
def test_finite_pressure_upper_neighbor_rejected(mode):
    """The next float up really does exceed the limit in the last box."""
    state, strategy = _pressure_limit_state()
    upper = np.nextafter(_BOUNDARY_CONCENTRATION, np.inf)
    with localcontext() as ctx:
        ctx.prec = 90
        pressure = Decimal(float(upper)) * Decimal(float(GAS_CONSTANT))
        assert pressure * Decimal(250.65) / Decimal(0.018) > Decimal(
            float(np.finfo(float).max)
        )
    state.gas.concentration[-1, 0] = upper
    before = arrays(detached(state))
    process = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
    with np.errstate(over="ignore"):
        with pytest.raises(
            ValueError, match="partial gas pressure must be finite"
        ):
            process.rate(state)
        with pytest.raises(
            ValueError, match="partial gas pressure must be finite"
        ):
            process.execute(state, 1e-307)
        if mode != "mixed_precision":
            strategy.update_gases = False
            for method in ("ros2", "ros3"):
                with pytest.raises(ValueError, match="partial gas pressure"):
                    CondensationODE(
                        state, strategy, method=method, algorithm_mode=mode
                    )
    for name, value in arrays(state).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)


@pytest.mark.parametrize("boxes", [3, 4])
def test_finite_pressure_ode_rate(boxes):
    """Use larger particles so even the scaled mass derivatives fit FP64."""
    state, strategy = _pressure_limit_state(boxes)
    state.particles.masses[:] = 1e-6
    rates = []
    for mode in ("reference", "optimized"):
        ode = CondensationODE(state, strategy, algorithm_mode=mode)
        rates.append(ode.problem.rate(0.0, ode.solver.state))
    assert np.all(np.isfinite(rates[1]) & (rates[1] != 0))
    np.testing.assert_allclose(rates[1], rates[0], rtol=1e-13, atol=0)


@pytest.fixture(
    params=[np.nextafter(_BOUNDARY_CONCENTRATION, 0.0), _BOUNDARY_CONCENTRATION]
)
def fixed_pressure_state(request):
    """Keep gas fixed so numerical mass derivatives stay in pressure range."""
    state, strategy = _pressure_limit_state(1)
    state.gas.concentration[:] = request.param
    strategy.update_gases = False
    return state, strategy


@pytest.mark.parametrize("mass", [1e-6, 1e-10])
def test_finite_pressure_particle_jacobian(fixed_pressure_state, mass):
    """Compare the shared ROS particle block to centered reference rates."""
    state, strategy = fixed_pressure_state
    state.particles.masses[:] = mass
    _check_particle_jacobian(state, strategy)


@pytest.mark.parametrize("method", ["ros2", "ros3"])
@pytest.mark.parametrize(
    "mass,end,divisor",
    [(1e-6, 1e-304, 100), (1e-6, 1e-303, 100), (1e-10, 1e-305, 10)],
)
def test_finite_pressure_fixed_gas_ros(
    fixed_pressure_state, method, mass, end, divisor
):
    """Both Rosenbrock methods must reach the bound with positive growth."""
    state, strategy = fixed_pressure_state
    state.particles.masses[:] = mass
    gains = []
    for mode in ("reference", "optimized"):
        ode = CondensationODE(
            state,
            strategy,
            method=method,
            algorithm_mode=mode,
            first_step=end / divisor,
            min_step=end * 1e-9,
            max_step=end,
        )
        for _ in range(500):
            if ode.time >= end:
                break
            ode.step(end)
        assert ode.time == end
        result = ode.snapshot()
        np.testing.assert_array_equal(
            result.gas.concentration, state.gas.concentration
        )
        gain = result.particles.masses - state.particles.masses
        assert np.all(np.isfinite(gain) & (gain > 0))
        gains.append(gain)
    # Allow finite-difference versus analytic linearization error, well
    # below the controller's default 1e-5 relative tolerance.
    np.testing.assert_allclose(gains[1], gains[0], rtol=1e-9, atol=0)


def _mapped_equilibrium_state():
    """Gas 1 drives a large activity derivative only in material row 0."""
    state, strategy = _multivapor_fixture(
        boxes=1,
        slots=1,
        n_mat=2,
        n_vol=2,
        activity_kind="ideal_mass",
        permute=True,
        update_gases=False,
    )
    state.particles.masses[:] = 1e-9
    state.particles.volume[:] = 1.0
    state.gas.concentration[:] = 0.0
    strategy.diffusion_coefficient = np.full(2, 2e-5)
    strategy.vapor_pressure_strategy = par.gas.ConstantVaporPressureStrategy(
        np.array([0.01, 6e307])
    )
    return state, strategy


def test_finite_pressure_mapped_equilibrium_jacobian():
    """Recover the equilibrium term and preserve the ordinary second row."""
    _check_particle_jacobian(*_mapped_equilibrium_state())


def _check_particle_jacobian(state, strategy):
    """Compare each column of the fixed-gas operator with reference rates."""
    ref = CondensationODE(
        state, strategy, method="ros3", algorithm_mode="reference"
    )
    fast = CondensationODE(state, strategy, method="ros3")
    x = ref.solver.state
    # Balance O(h²) truncation against O(eps/h) subtraction error.
    h = np.cbrt(np.finfo(float).eps)
    with np.errstate(over="raise", invalid="raise"):
        # h_step * gamma = 1 makes the linear operator I - J.
        _, matvec = fast.problem.linear_solver(0, x, 2.0, 0.5)
    for unit in np.eye(x.size):
        slope = (
            ref.problem.rate(0, x + h * unit)
            - ref.problem.rate(0, x - h * unit)
        ) / (2 * h)
        assert np.all(np.isfinite(slope) & (slope != 0))
        if x.size == 1:
            assert slope[0] > 0
        np.testing.assert_allclose(
            unit - matvec(unit), slope, rtol=1e-9, atol=0
        )


@pytest.mark.parametrize("method", ["ros2", "ros3"])
def test_finite_pressure_unrepresentable_jacobian(method):
    """Finite rates can still have a mass derivative outside float64."""
    state, strategy = _mapped_equilibrium_state()
    state.particles.masses[:] = 1e-17
    state.gas.concentration[0, 1] = 3e307 * 0.018 / (GAS_CONSTANT * 295.0)
    ref = CondensationODE(
        state, strategy, method=method, algorithm_mode="reference"
    )
    end = 1e-306
    fast = CondensationODE(
        state,
        strategy,
        method=method,
        first_step=end,
        min_step=end / 8,
        max_step=end,
    )
    x = ref.solver.state
    step = np.array([1e-5, 0.0])
    change = ref.problem.rate(0, x + step) - ref.problem.rate(0, x - step)
    assert np.isfinite(change[0])
    assert abs(change[0]) / np.finfo(float).max > 2 * step[0]
    before = arrays(fast.snapshot())
    with np.errstate(over="raise", invalid="raise"):
        with pytest.raises(TrialDomainError, match="nonfinite analytic"):
            fast.problem.linear_solver(0, x, 2.0, 0.5)
        with pytest.raises(
            RuntimeError, match="below min_step: nonfinite analytic"
        ):
            fast.step(end)
    assert fast.time == 0
    for name, value in arrays(fast.snapshot()).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)


def test_finite_pressure_tiny_transport_jacobian():
    """Applying M/RT to dK/dr first would round it to zero."""
    state, strategy = _pressure_limit_state(1)
    state.particles.masses[:] = 1e-10
    strategy.update_gases = False
    strategy.diffusion_coefficient = 1e-320
    fast = CondensationODE(state, strategy, method="ros3")
    # At this diffusivity Kn is negligible, so dK/dr = 4πD. Multiply the
    # subnormal coefficient by concentration before the radius derivative.
    radius = np.cbrt(3e-10 / (4 * np.pi * 1000))
    expected = (4 * np.pi * 1e-320) * _BOUNDARY_CONCENTRATION * radius / 3e-10
    x = fast.solver.state
    _, matvec = fast.problem.linear_solver(0, x, 2e25, 0.5)
    np.testing.assert_allclose(
        x * 1e-25 - matvec(x), expected, rtol=1e-13, atol=0
    )


def _mapped_limit_state(total, concentration, pressure):
    """Place the first mapped derivative close to the float64 limit."""
    state, strategy = _mapped_equilibrium_state()
    state.particles.masses[:] = [0.3 * total, 0.7 * total]
    state.gas.concentration[0, 1] = concentration
    strategy.vapor_pressure_strategy = par.gas.ConstantVaporPressureStrategy(
        np.array([0.01, pressure])
    )
    return state, strategy


@pytest.mark.parametrize("method", ["ros2", "ros3"])
@pytest.mark.parametrize("lower", [False, True])
def test_finite_pressure_mapped_term_endpoint(method, lower):
    """The derivative fits on both sides of equilibrium term overflow."""
    mass = 5.496776592250203e-17
    state, strategy = _mapped_limit_state(
        np.nextafter(mass, 0.0) if lower else mass,
        2e307 * 0.018 / (GAS_CONSTANT * 295.0),
        5.999999999999999e307,
    )
    end = 1e-306

    def solver(mode):
        return CondensationODE(
            state,
            strategy,
            algorithm_mode=mode,
            method=method,
            rtol=0.25,
            first_step=end,
            min_step=end / 8,
            max_step=end,
        )

    fast = solver("optimized")
    ref = solver("reference")
    with np.errstate(over="raise", invalid="raise"):
        assert ref.step(end) == end
        assert fast.step(end) == end
    result = fast.snapshot()
    np.testing.assert_array_equal(
        result.gas.concentration, state.gas.concentration
    )
    gain = result.particles.masses - state.particles.masses
    assert gain[0, 0, 0] > 0
    # One deliberately coarse step isolates admission. Allow the reference
    # solver's forward-difference error in its near-limit Jacobian.
    np.testing.assert_allclose(
        gain,
        ref.snapshot().particles.masses - state.particles.masses,
        rtol=1e-7,
        atol=0,
    )


def test_finite_pressure_mapped_subtraction():
    """The exact difference is 0.0184 ulp inside the negative limit."""
    state, strategy = _mapped_limit_state(
        5.590150989650144e-17, 1.2842641301172442e302, 5.999999999999972e307
    )
    fast = CondensationODE(state, strategy, method="ros3")
    with np.errstate(over="raise", invalid="raise"):
        _, matvec = fast.problem.linear_solver(0, fast.solver.state, 2.0, 0.5)
        unit = np.array([1.0, 0.0])
        assert (unit - matvec(unit))[0] == -np.finfo(float).max


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_finite_pressure_signed_product_limits(sign):
    """Only the signed difference needs to fit after cancellation."""
    from particula.execution._condensation_cpu_ros3 import (
        _recover_mass_derivative,
    )

    # The first converted product is 0.224 ulp inside the limit but its
    # rounded mantissa overflows. The second is 1.95 ulps outside but its
    # rounded mantissa restores to the largest finite float.
    for factors in (
        (
            3.1932168818458714e-11,
            5.999999999999999e307,
            1.278555511957747e16,
            7.338652172098538e-6,
        ),
        (
            4.550633938636326e-11,
            3.005853428315867e307,
            1.7686005284055006e16,
            7.430980272481027e-6,
        ),
    ):
        k, p, g, conversion = factors
        values = tuple(np.array([x]) for x in (k, sign * p, g, conversion))
        half = (values[0], values[1] / 2, *values[2:])
        with localcontext() as ctx, np.errstate(all="raise"):
            ctx.prec = 400
            exact = (
                Decimal(k)
                * Decimal(sign * p)
                * Decimal(g)
                * Decimal(conversion)
            )
            np.testing.assert_array_equal(
                _recover_mass_derivative(values, half), float(exact / 2)
            )
            zero = (values[0], np.zeros(1), *values[2:])
            if abs(exact) > Decimal(float(np.finfo(float).max)):
                with pytest.raises(
                    TrialDomainError, match="nonfinite analytic"
                ):
                    _recover_mass_derivative(values, zero)
            else:
                np.testing.assert_array_equal(
                    _recover_mass_derivative(values, zero), float(exact)
                )

    # A quarter ulp outside the limit rounds back to a finite float.
    one = np.ones(1)
    limit = (one, np.array([sign * np.finfo(float).max]), one, one)
    small = (one, np.array([-sign * 2.0**969]), one, one)
    with np.errstate(all="raise"):
        with pytest.raises(TrialDomainError, match="nonfinite analytic"):
            _recover_mass_derivative(limit, small)

        # Even two overflowing terms can have a finite difference.
        twice = (*limit[:3], 2 * one)
        other = (*limit[:3], 1.5 * one)
        np.testing.assert_array_equal(
            _recover_mass_derivative(twice, other), limit[1] / 2
        )
        for invalid in (np.nan, sign * np.inf):
            bad = (one, np.array([invalid]), one, one)
            with pytest.raises(TrialDomainError, match="nonfinite analytic"):
                _recover_mass_derivative(bad, bad)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "boxes,box", [(n, i) for n in (3, 4, 5) for i in range(n)]
)
def test_partial_pressure_overflow_rejects_whole_cycle(mode, boxes, box):
    """A finite concentration can give cRT/M above the float64 limit."""
    state, strategy = _multivapor_fixture(
        boxes=boxes, slots=1, n_mat=2, n_vol=2, activity_kind="ideal_mass"
    )
    strategy.vapor_pressure_strategy = par.gas.ConstantVaporPressureStrategy(
        0.01
    )
    state.environment.temperature[:] = 298.15
    state.gas.concentration[:] = [5e-6, 2e-6]
    state.gas.concentration[box, 0] = 1e305
    process = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
    dt = 1e-3
    owner = CPUSimulation(state, process, time_step=dt, root_seed=1)
    initial = arrays(owner.snapshot())
    rng = owner.checkpoint().rng
    with (
        np.errstate(over="ignore"),
        pytest.raises(ValueError, match="partial gas pressure must be finite"),
    ):
        owner.step(dt)
    assert owner.time == owner.completed_steps == 0
    assert owner.checkpoint().rng == rng
    rejected = owner.snapshot()
    for name, value in arrays(rejected).items():
        np.testing.assert_array_equal(value, initial[name], err_msg=name)

    # The owner isolates its state. Restart from a corrected detached copy.
    rejected.gas.concentration[box, 0] = 5e-6
    retry = CPUSimulation(rejected, process, time_step=dt, root_seed=1)
    retry.step(dt)
    assert retry.time == dt and retry.completed_steps == 1
    result = retry.snapshot()
    assert np.all(result.particles.masses > state.particles.masses)
    assert np.all(result.gas.concentration < rejected.gas.concentration)
    reference = par.dynamics.MassCondensation(
        strategy, algorithm_mode="reference"
    )
    reference.execute(rejected, dt)
    np.testing.assert_allclose(
        result.particles.masses, rejected.particles.masses, rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(
        result.gas.concentration, rejected.gas.concentration, rtol=1e-13, atol=0
    )


def _evaporation_pressure_boundary(boxes, mode):
    """Evaporate material 0 into gas 1 in 1 m³ at two temperatures."""
    state, strategy = _multivapor_fixture(
        boxes=boxes,
        slots=1,
        n_mat=2,
        n_vol=2,
        permute=True,
        activity_kind="ideal_mass",
    )
    state.particles.masses[:] = [1e-4, 1e-6]
    state.particles.population[:] = 1e307
    state.particles.volume[:] = 1.0
    state.gas.concentration[:] = [1e-6, 7e302]
    state.environment.temperature[:] = 200.0
    state.environment.temperature[-1] = 300.0
    strategy.vapor_pressure_strategy = par.gas.ConstantVaporPressureStrategy(
        np.array([0.01, 1.7e308])
    )
    return state, par.dynamics.MassCondensation(strategy, algorithm_mode=mode)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("boxes", [1, 4])
def test_partial_pressure_after_evaporation(mode, boxes):
    """Both schedules retain exactly the first substep in every box."""
    state, process = _evaporation_pressure_boundary(boxes, mode)
    split = detached(state)
    retry = detached(state)
    dt = 1e-297
    # Evaporation adds 1e-4 kg/member × 1e307 members/m³. Solve for the
    # limiting concentration without forming the overflowing pressure.
    limit = np.finfo(float).max * 0.018 / GAS_CONSTANT
    assert 7e302 < limit / 300 < 1.7e303 < limit / 200
    process.execute(split, dt)
    np.testing.assert_array_equal(split.particles.masses[..., 0], 0.0)
    np.testing.assert_array_equal(split.gas.concentration[:, 1], 1.7e303)
    accepted = arrays(detached(split))
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="partial gas pressure"):
            process.execute(split, dt)
        with (
            citations.collect() as run,
            pytest.raises(ValueError, match="partial gas pressure"),
        ):
            process.execute(state, 2 * dt, sub_steps=2)
    assert not run.cite().snapshots()
    for result in (state, split):
        for name, value in arrays(result).items():
            np.testing.assert_array_equal(value, accepted[name], err_msg=name)

    # Only the hot box needs a smaller inventory. The second step can now
    # condense the available gas in every box, using the same process.
    retry.particles.population[-1] = 3e306
    with citations.collect() as success:
        process.execute(retry, 2 * dt, sub_steps=2)
    assert success.cite().snapshots()
    expected = 1e-4 + 7e302 / retry.particles.population
    np.testing.assert_allclose(
        retry.particles.masses[..., 0], expected, rtol=1e-14, atol=0
    )
    assert np.all(retry.gas.concentration[:, 1] < 1e-14 * 7e302)


def _staggered_pressure_boundary(boxes, mode):
    """Map only gas 1 to material 0, leaving an inert core after release."""
    state, process = _evaporation_pressure_boundary(boxes, mode)
    iso = process.condensation_strategy
    strategy = par.dynamics.CondensationIsothermalStaggered(
        molar_mass=iso.molar_mass,
        activity_strategy=iso.activity_strategy,
        surface_strategy=iso.surface_strategy,
        vapor_pressure_strategy=iso.vapor_pressure_strategy,
        species_map=CondensationSpeciesMap(("G0", "G1"), ((1, 0),)),
        theta_mode="random",
        shuffle_each_step=False,
        random_state=np.random.default_rng(12),
    )
    return state, par.dynamics.MassCondensation(strategy, algorithm_mode=mode)


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("policy", ["ignore", "warn", "raise"])
def test_staggered_pressure_rejects_later_box_and_retries(mode, policy):
    """A second sweep must see the hot box's newly evaporated gas."""
    state, process = _staggered_pressure_boundary(2, mode)
    clean, control = _staggered_pressure_boundary(2, mode)
    context = CPUExecutionContext(41, ("cold", "hot"))
    fresh = CPUExecutionContext(41, context.box_ids)
    dt = 1e-297
    error = FloatingPointError if policy == "raise" else ValueError
    message = "overflow" if policy == "raise" else "partial gas pressure"
    with (
        np.errstate(all="raise", over=policy),
        pytest.warns(RuntimeWarning, match="overflow")
        if policy == "warn"
        else nullcontext(),
        pytest.raises(error, match=message),
    ):
        process.execute(state, dt, context=context)
    for name, value in arrays(state).items():
        np.testing.assert_array_equal(value, arrays(clean)[name], err_msg=name)
    assert context._checkpoint() == fresh._checkpoint()

    # The same release at 200 K gives a finite pressure in both boxes.
    state.environment.temperature[-1] = clean.environment.temperature[-1] = 200
    with np.errstate(all="raise"):
        process.execute(state, dt, context=context)
        control.execute(clean, dt, context=fresh)
    np.testing.assert_array_equal(state.particles.masses[..., 0], 0.0)
    np.testing.assert_array_equal(state.particles.masses[..., 1], 1e-6)
    np.testing.assert_array_equal(state.gas.concentration[:, 0], 1e-6)
    np.testing.assert_array_equal(state.gas.concentration[:, 1], 1.7e303)
    for name, value in arrays(state).items():
        np.testing.assert_array_equal(value, arrays(clean)[name], err_msg=name)
    assert context._checkpoint() == fresh._checkpoint()


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
def test_staggered_pressure_retains_accepted_substep(mode):
    """Only the second substep's first sweep crosses the pressure limit."""
    state, process = _staggered_pressure_boundary(1, mode)
    split, control = _staggered_pressure_boundary(1, mode)
    # Seed 12 draws theta near 0.251 then 0.947. The shorter first sweep
    # leaves finite pressure throughout the first pair of sweeps.
    dt = 6e-301
    control.execute(split, dt)
    limit = np.finfo(float).max * 0.018 / GAS_CONSTANT / 300
    assert 7e302 < split.gas.concentration[0, 1] < limit
    with (
        np.errstate(over="ignore"),
        citations.collect() as run,
        pytest.raises(ValueError, match="partial gas pressure"),
    ):
        process.execute(state, 2 * dt, sub_steps=2)
    assert not run.cite().snapshots()
    for name, value in arrays(state).items():
        np.testing.assert_array_equal(value, arrays(split)[name], err_msg=name)
    actual = process.condensation_strategy.random_state
    expected = control.condensation_strategy.random_state
    assert actual.bit_generator.state == expected.bit_generator.state


@pytest.mark.parametrize("mode", ["optimized", "mixed_precision"])
@pytest.mark.parametrize("buffer", ["longdouble", "masked_temp", "masked_mass"])
def test_partial_pressure_after_evaporation_uses_solver_inputs(mode, buffer):
    """Raw buffer replacements cannot hide overflow in the hot box."""
    state, process = _evaporation_pressure_boundary(4, mode)
    split = detached(state)
    for sample in (state, split):
        temp = sample.environment.temperature
        if buffer == "longdouble":
            sample.environment.temperature = temp.astype(np.longdouble)
        elif buffer == "masked_temp":
            sample.environment.temperature = np.ma.array(temp, mask=temp == 300)
        else:
            sample.gas.molar_mass = np.ma.array(
                sample.gas.molar_mass, mask=[False, True]
            )

    dt = 1e-297
    process.execute(split, dt)
    accepted = arrays(detached(split))
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="partial gas pressure"):
            process.execute(split, dt)
        with pytest.raises(ValueError, match="partial gas pressure"):
            process.execute(state, 2 * dt, sub_steps=2)
    for name, value in arrays(state).items():
        np.testing.assert_array_equal(
            np.asarray(value), accepted[name], err_msg=name
        )


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
def test_partial_pressure_after_evaporation_rejects_cycle(mode):
    """Two evaluations in one managed cycle publish neither on failure."""
    state, process = _evaporation_pressure_boundary(4, mode)
    dt = 1e-297
    owner = CPUSimulation(
        state, process | process, time_step=dt, capture_citations=True
    )
    initial = arrays(owner.snapshot())
    rng = owner.checkpoint().rng
    with (
        np.errstate(over="ignore"),
        pytest.raises(ValueError, match="partial gas pressure"),
    ):
        owner.step(dt)
    assert owner.time == owner.completed_steps == 0
    assert owner.checkpoint().rng == rng
    assert not owner.cite(mode="observed").snapshots()
    for name, value in arrays(owner.snapshot()).items():
        np.testing.assert_array_equal(value, initial[name], err_msg=name)


def _unmapped_pressure_boundary(boxes=4, row=-1):
    """Build an unmapped gas whose partial pressure overflows at 350 K."""
    state, strategy = _multivapor_fixture(
        boxes=boxes, slots=1, n_mat=2, n_vol=2
    )
    strategy.species_map = CondensationSpeciesMap(("G0", "G1"), ((1, 0),))
    state.environment.temperature[:] = 300
    state.environment.temperature[[0, -1]] = [250, 350]
    state.gas.concentration[row, 0] = 1.2e303
    # Solve cRT/M = max_float for T without overflowing the oracle.
    limit = (
        np.finfo(float).max
        / state.gas.concentration[row, 0]
        * state.gas.molar_mass[0]
        / GAS_CONSTANT
    )
    assert 250 < limit < 350
    return state, strategy


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
def test_partial_pressure_uses_own_temperature_before_mapping(mode):
    """The unmapped gas is validated at its own temperature but never moves."""
    state, strategy = _unmapped_pressure_boundary()
    before = detached(state)
    process = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
    with np.errstate(over="ignore" if mode == "reference" else "raise"):
        with pytest.raises(ValueError, match="partial gas pressure"):
            process.rate(state)
        with (
            citations.collect() as run,
            pytest.raises(ValueError, match="partial gas pressure"),
        ):
            process.execute(state, 1e-3)
        assert not run.cite().snapshots()
    initial = arrays(before)
    for name, value in arrays(state).items():
        np.testing.assert_array_equal(value, initial[name], err_msg=name)

    # Pair that concentration with the cold box and retry the same process.
    state.gas.concentration[:, 0] = before.gas.concentration[::-1, 0]
    process.execute(state, 1e-3)
    np.testing.assert_array_equal(
        state.gas.concentration[:, 0], before.gas.concentration[::-1, 0]
    )
    np.testing.assert_array_equal(
        state.particles.masses[..., 1], before.particles.masses[..., 1]
    )
    assert np.all(
        state.particles.masses[..., 0] < before.particles.masses[..., 0]
    )
    assert np.all(
        state.gas.concentration[:, 1] > before.gas.concentration[:, 1]
    )


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("operation", ["rate", "execute"])
def test_partial_pressure_checks_masked_concentration(mode, operation):
    """A mask cannot hide an overflowing unmapped gas from admission."""
    state, strategy = _unmapped_pressure_boundary()
    before = arrays(detached(state))
    mask = np.zeros_like(state.gas.concentration, dtype=bool)
    mask[-1, 0] = True
    gas = np.ma.array(state.gas.concentration, mask=mask.copy())
    state.gas.concentration = gas
    process = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)

    def evaluate(sample):
        if operation == "rate":
            return process.rate(sample)
        process.execute(sample, 2e-3, sub_steps=2)
        return sample.particles.masses

    with (
        np.errstate(over="ignore" if mode == "reference" else "raise"),
        citations.collect() as run,
        pytest.raises(ValueError, match="partial gas pressure"),
    ):
        evaluate(state)
    assert not run.cite().snapshots()
    for name, value in arrays(state).items():
        np.testing.assert_array_equal(
            np.asarray(value), before[name], err_msg=name
        )
    assert state.gas.concentration is gas
    np.testing.assert_array_equal(gas.mask, mask)

    # The same underlying concentration is admissible in the cold box.
    state.environment.temperature[-1] = 250.0
    plain = detached(state)
    np.testing.assert_array_equal(evaluate(state), evaluate(plain))
    np.testing.assert_array_equal(gas.data, plain.gas.concentration)
    np.testing.assert_array_equal(gas.mask, mask)


@pytest.mark.parametrize("boxes", [3, 4])
@pytest.mark.parametrize("row", [0, -1])
def test_forced_ode_partial_pressure_uses_stage_temperature(boxes, row):
    """Stored temperatures need not be the temperatures used by RK23."""
    state, strategy = _unmapped_pressure_boundary(boxes, row)
    calls = []

    def forcing(time):
        calls.append(time)
        return 250.0, 101325.0

    results = {}
    for mode in ("reference", "optimized"):
        calls.clear()
        ode = CondensationODE(
            state, strategy, method="rk23", forcing=forcing, algorithm_mode=mode
        )
        ode.step(0.001)
        assert ode.time == 0.001
        assert calls == [0.0, 0.0, 0.0005, 0.00075, 0.001]
        result = ode.snapshot()
        assert calls[5:] == [0.001]
        np.testing.assert_array_equal(result.environment.temperature, 250.0)
        np.testing.assert_array_equal(
            result.gas.concentration[:, 0], state.gas.concentration[:, 0]
        )
        assert (
            result.particles.masses[-1, 0, 0] < state.particles.masses[-1, 0, 0]
        )
        results[mode] = result
    for field in ("particles.masses", "gas.concentration"):
        np.testing.assert_allclose(
            arrays(results["optimized"])[field],
            arrays(results["reference"])[field],
            rtol=1e-13,
            atol=0,
        )


@pytest.mark.parametrize("boxes", [3, 4])
@pytest.mark.parametrize("row", [0, -1])
@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_forced_ode_partial_pressure_rejects_at_first_callback(
    boxes, row, mode
):
    """Hot forcing invalidates either row, even if stored cold."""
    state, strategy = _unmapped_pressure_boundary(boxes, row)
    calls = []

    def forcing(time):
        calls.append(time)
        return 350.0, 101325.0

    with pytest.raises(ValueError, match="partial gas pressure"):
        CondensationODE(
            state, strategy, time=2.0, forcing=forcing, algorithm_mode=mode
        )
    assert calls == [2.0]


@pytest.mark.parametrize("row", [0, -1])
def test_unforced_ode_partial_pressure_uses_own_box(row):
    """Check every gas row against only its own stored temperature."""
    state, strategy = _unmapped_pressure_boundary(row=row)
    state.environment.temperature[:] = 350
    state.environment.temperature[row] = 250
    state.gas.concentration[row, 0] = 1e305
    with (
        np.errstate(over="ignore"),
        pytest.raises(ValueError, match="partial gas pressure must be finite"),
    ):
        CondensationODE(state, strategy, algorithm_mode="optimized")

    state.gas.concentration[row, 0] = 1.2e303
    results = []
    for mode in ("reference", "optimized"):
        ode = CondensationODE(state, strategy, algorithm_mode=mode)
        assert ode.step(0.001) == 0.001
        results.append(arrays(ode.snapshot()))
    for field in ("particles.masses", "gas.concentration"):
        np.testing.assert_allclose(
            results[1][field], results[0][field], rtol=1e-13, atol=0
        )


@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
@pytest.mark.parametrize("boxes", [3, 4])
@pytest.mark.parametrize("mode", ["optimized", "reference", "staggered"])
def test_ode_partial_pressure_failure_preserves_state_for_retry(
    method, boxes, mode
):
    """A hot endpoint in one box cannot publish any part of the trial."""
    state, strategy = _unmapped_pressure_boundary(boxes)
    state.environment.temperature[:] = 250
    calls = []
    dt = 1e-4

    def forcing(time):
        calls.append(time)
        temperatures = np.full(boxes, 250.0)
        if time == 2 * dt:
            temperatures[-1] = 350.0
        return temperatures, 101325.0

    if mode == "staggered":
        strategy = par.dynamics.CondensationIsothermalStaggered(
            molar_mass=strategy.molar_mass,
            diffusion_coefficient=strategy.diffusion_coefficient,
            accommodation_coefficient=strategy.accommodation_coefficient,
            activity_strategy=strategy.activity_strategy,
            surface_strategy=strategy.surface_strategy,
            vapor_pressure_strategy=strategy.vapor_pressure_strategy,
            species_map=strategy.species_map,
        )
        mode = "optimized"
    ode = CondensationODE(
        state, strategy, method=method, forcing=forcing, algorithm_mode=mode
    )
    assert ode.step(dt) == dt
    before = arrays(ode.snapshot())
    calls.clear()
    with (
        citations.collect() as run,
        pytest.raises(ValueError, match="partial gas pressure"),
    ):
        ode.step(2 * dt)
    assert not run.cite().snapshots()
    assert calls[-1] == 2 * dt and calls.count(2 * dt) == 1
    if method == "rk23":
        assert calls == [dt, dt + dt / 2, dt + 0.75 * dt, 2 * dt]
    assert ode.time == dt
    assert ode.solver.statistics.accepted == 1
    assert ode.solver.statistics.domain_rejected == 0
    for name, value in arrays(ode.snapshot()).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)
    assert ode.step(1.5 * dt) == 1.5 * dt


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_ode_partial_pressure_uses_trial_gas(mode):
    """Both a rate and the ROS3 endpoint must read changed gas coordinates."""
    state, strategy = _unmapped_pressure_boundary()
    state.gas.concentration[:] = 1.0
    ode = CondensationODE(
        state,
        strategy,
        method="ros3",
        forcing=lambda t: (350.0, 101325.0),
        algorithm_mode=mode,
    )
    # Gas coordinates have unit scale. Only the last mapped gas overflows.
    trial = ode.solver.state
    trial[-1] = 1e305
    with pytest.raises(ValueError, match="partial gas pressure"):
        ode.problem.rate(0.0, trial)
    with pytest.raises(ValueError, match="partial gas pressure"):
        ode.problem.validate_candidate(0.0, trial)


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize(
    "invalid",
    [np.inf, np.nan, FloatingPointError, ZeroDivisionError, OverflowError],
)
def test_ode_partial_pressure_respects_custom_law(mode, invalid):
    """A custom law alone defines the valid range for its gas at the endpoint."""
    hot_calls = []

    class FixedPressure(par.gas.ConstantVaporPressureStrategy):
        def partial_pressure(self, temperature, **kwargs):
            if temperature > 350.0:
                hot_calls.append(temperature)
                if isinstance(invalid, type):
                    raise invalid
                return invalid
            return 1.0

    state, strategy = _unmapped_pressure_boundary()
    strategy.vapor_pressure_strategy = [
        FixedPressure(0.01),
        par.gas.ConstantVaporPressureStrategy(0.08),
    ]
    dt = 1e-4
    ode = CondensationODE(
        state,
        strategy,
        method="ros3",
        algorithm_mode=mode,
        forcing=lambda t: (351.0 if t == 2 * dt else 350.0, 101325.0),
    )
    assert ode.step(dt) == dt
    with pytest.raises(ValueError, match="partial gas pressure"):
        ode.step(2 * dt)
    assert hot_calls == [351.0]
    assert ode.time == dt


def _custom_pressure(pressure, temperature, operation, capped):
    """Exercise intermediate arithmetic in a scalar or vector pressure law."""
    if operation == "invalid":
        # np.where evaluates inf / inf even on the guarded branch.
        ratio = pressure / (1.0 + pressure)
        return np.where(np.isfinite(pressure), ratio, 1.0) if capped else ratio
    if operation == "divide":
        # Put the pole only in the unmapped gas.
        value = np.divide(1.0, 350.0 - temperature)
        if capped:
            value = np.minimum(1.0, value)
        if np.ndim(pressure) == 0:
            return value
        pressure[0] = value
        return pressure
    return np.minimum(1.0, pressure) if capped else pressure


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
@pytest.mark.parametrize("capped", [True, False])
@pytest.mark.parametrize("per_gas", [True, False])
@pytest.mark.parametrize("operation", ["overflow", "invalid", "divide"])
def test_ode_partial_pressure_checks_returned_value(
    mode, method, capped, per_gas, operation
):
    """Use the law's final value at construction, rate stages and endpoints."""
    state, strategy = _unmapped_pressure_boundary()
    state.environment.temperature[:] = 250
    # Keep the mapped gas's temperature jump within the error tolerance.
    dt = 1e-4 if method == "ros3" else 1e-6
    calls = []
    hot_pressures = []

    class PressureLaw(par.gas.ConstantVaporPressureStrategy):
        def partial_pressure(self, temperature, **kwargs):
            pressure = super().partial_pressure(
                temperature=temperature, **kwargs
            )
            pressure = _custom_pressure(
                pressure, temperature, operation, capped
            )
            if temperature == 350:
                hot_pressures.append(pressure if per_gas else pressure[0])
            return pressure

    def forcing(time):
        calls.append(time)
        temperatures = np.full(4, 250.0)
        if time == 2 * dt:
            temperatures[-1] = 350.0
        return temperatures, 101325.0

    strategy.vapor_pressure_strategy = (
        [PressureLaw(0.01), par.gas.ConstantVaporPressureStrategy(0.08)]
        if per_gas
        else PressureLaw(np.array([0.01, 0.08]))
    )
    ode = CondensationODE(
        state, strategy, method=method, algorithm_mode=mode, forcing=forcing
    )
    assert ode.step(dt) == dt
    before = ode.solver.state
    expected = 1.0 if capped else (np.nan if operation == "invalid" else np.inf)
    if capped:
        assert ode.step(2 * dt) == 2 * dt
    else:
        with pytest.raises(ValueError, match="partial gas pressure"):
            ode.step(2 * dt)
        assert ode.time == dt
        np.testing.assert_array_equal(ode.solver.state, before)
    np.testing.assert_array_equal(hot_pressures, [expected])
    assert calls[-1] == 2 * dt and calls.count(2 * dt) == 1
    assert ode.solver.statistics.domain_rejected == 0

    calls.clear()
    hot_pressures.clear()
    with (
        np.errstate(invalid="raise", divide="raise", over="raise"),
        nullcontext()
        if capped
        else pytest.raises(ValueError, match="partial gas pressure"),
    ):
        CondensationODE(
            state, strategy, algorithm_mode=mode, time=2 * dt, forcing=forcing
        )
    np.testing.assert_array_equal(hot_pressures, [expected])
    assert calls == [2 * dt]


@pytest.mark.skipif(
    np.finfo(np.longdouble).maxexp <= np.finfo(np.float64).maxexp,
    reason="longdouble has no wider exponent range on this platform",
)
@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
@pytest.mark.parametrize("per_gas", [True, False])
def test_ode_partial_pressure_requires_finite_float64(mode, method, per_gas):
    """Reject finite wider returns that overflow only on conversion."""
    state, strategy = _unmapped_pressure_boundary()
    state.environment.temperature[:] = 250
    dt = 1e-4
    wide = np.longdouble("1e309")
    assert np.isfinite(wide) and wide > np.finfo(float).max
    calls = []

    class WidePressure(par.gas.ConstantVaporPressureStrategy):
        def partial_pressure(self, temperature, **kwargs):
            value = wide if temperature == 350 else np.longdouble(1.0)
            return value if per_gas else np.array([value, 0.01])

    def forcing(time):
        calls.append(time)
        return (350.0 if time == 2 * dt else 250.0), 101325.0

    strategy.vapor_pressure_strategy = (
        [WidePressure(0.01), par.gas.ConstantVaporPressureStrategy(0.08)]
        if per_gas
        else WidePressure(np.array([0.01, 0.08]))
    )
    ode = CondensationODE(
        state, strategy, method=method, algorithm_mode=mode, forcing=forcing
    )
    assert ode.step(dt) == dt
    before = ode.solver.state
    with pytest.raises(ValueError, match="partial gas pressure"):
        ode.step(2 * dt)
    assert calls.count(2 * dt) == 1
    assert ode.time == dt
    np.testing.assert_array_equal(ode.solver.state, before)
    assert ode.solver.statistics.domain_rejected == 0
    calls.clear()
    with (
        np.errstate(over="raise"),
        pytest.raises(ValueError, match="partial gas pressure"),
    ):
        CondensationODE(
            state, strategy, time=2 * dt, algorithm_mode=mode, forcing=forcing
        )
    assert calls == [2 * dt]


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("method", ["rk23", "ros2"])
@pytest.mark.parametrize("failure", ["ideal", "custom", "shape", "activity"])
def test_ode_partial_pressure_precedes_activity_retry(mode, method, failure):
    """An activity retry declaration cannot reclassify pressure errors."""

    class Activity(par.particles.ActivityIdealMass):
        trial_failure_types = (ValueError,)

        def neutral_activities(self, masses, temperature, targets, active):
            if temperature == 350 and failure == "activity":
                raise ValueError("retry activity")
            return super().neutral_activities(
                masses, temperature, targets, active
            )

    class CustomPressure(par.gas.ConstantVaporPressureStrategy):
        def partial_pressure(self, temperature, **kwargs):
            if temperature == 350:
                if failure == "custom":
                    raise ValueError("custom pressure failure")
                if failure == "shape":
                    return np.ones(3)
            return np.array([1.0, 0.01])

    state, strategy = _unmapped_pressure_boundary()
    state.environment.temperature[:] = 250
    strategy.activity_strategy = Activity()
    if failure != "ideal":
        strategy.vapor_pressure_strategy = CustomPressure(
            np.array([0.01, 0.08])
        )
    dt = 1e-4
    ode = CondensationODE(
        state,
        strategy,
        method=method,
        algorithm_mode=mode,
        forcing=lambda t: (350.0 if t == dt else 250.0, 101325.0),
    )
    if failure == "activity":
        assert ode.step(dt) == dt / 2
        assert ode.solver.statistics.domain_rejected == 1
    else:
        with pytest.raises(ValueError, match="pressure"):
            ode.step(dt)
        assert ode.time == 0
        assert ode.solver.statistics.domain_rejected == 0


class _ReadOnlyContext:
    """Model a provider exception that protects its exception chain."""

    def __setattr__(self, name, value):
        if name == "__context__":
            raise AttributeError("read-only context")
        super().__setattr__(name, value)


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
@pytest.mark.parametrize("per_gas", [True, False])
@pytest.mark.parametrize(
    "failure",
    [
        "subclass",
        "conversion",
        "pressure_retry",
        "guarded_error",
        "guarded_retry",
        "activity",
        "forcing",
    ],
)
def test_ode_partial_pressure_preserves_error_source(
    mode, method, per_gas, failure
):
    """Only activity failures and explicit domain signals request a retry."""

    class LimitError(ValueError):
        pass

    class GuardedLimitError(_ReadOnlyContext, LimitError):
        pass

    class GuardedTrialError(_ReadOnlyContext, TrialDomainError):
        pass

    class Activity(par.particles.ActivityIdealMass):
        # Prepared ROS3 checks its endpoint through the same rate handler.
        prepared_provider_version = 1 if method == "ros3" else None
        trial_failure_types = {
            "conversion": (Exception,),
            "pressure_retry": (ValueError,),
            "guarded_retry": (ValueError,),
        }.get(failure, (LimitError,))

        def neutral_activities(self, masses, temperature, targets, active):
            if temperature == 350 and failure == "activity":
                raise LimitError("activity range")
            return super().neutral_activities(
                masses, temperature, targets, active
            )

    class Pressure(par.gas.ConstantVaporPressureStrategy):
        def partial_pressure(self, temperature, **kwargs):
            if temperature == 350:
                if failure == "conversion":
                    return object()
                error = {
                    "subclass": LimitError,
                    "pressure_retry": TrialDomainError,
                    "guarded_error": GuardedLimitError,
                    "guarded_retry": GuardedTrialError,
                }.get(failure)
                if error:
                    raise error("pressure range")
            return 1.0 if per_gas else np.array([1.0, 0.01])

    dt = 1e-4
    calls = []

    def forcing(time):
        calls.append(time)
        if time == 2 * dt and failure == "forcing":
            raise TrialDomainError("retry forcing")
        return (350.0 if time == 2 * dt else 250.0), 101325.0

    state, strategy = _unmapped_pressure_boundary()
    state.environment.temperature[:] = 250
    strategy.activity_strategy = Activity()
    strategy.vapor_pressure_strategy = (
        [Pressure(0.01), par.gas.ConstantVaporPressureStrategy(0.08)]
        if per_gas
        else Pressure(np.array([0.01, 0.08]))
    )
    ode = CondensationODE(
        state, strategy, method=method, algorithm_mode=mode, forcing=forcing
    )
    assert ode.step(dt) == dt
    before = ode.solver.state
    expected = {
        "subclass": LimitError,
        "conversion": TypeError,
        "guarded_error": GuardedLimitError,
    }.get(failure)
    if expected:
        with pytest.raises(expected):
            ode.step(2 * dt)
        assert ode.time == dt
        np.testing.assert_array_equal(ode.solver.state, before)
        assert ode.solver.statistics.domain_rejected == 0
    else:
        assert ode.step(2 * dt) == 1.5 * dt
        assert ode.solver.statistics.domain_rejected == 1
    assert calls.count(2 * dt) == 1


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
@pytest.mark.parametrize("chain", ["implicit", "explicit", "suppressed"])
@pytest.mark.parametrize("guarded", [False, True], ids=["ordinary", "guarded"])
def test_ode_partial_pressure_preserves_exception_chain(
    mode, method, chain, guarded
):
    """Keep the pressure traceback intact even inside a caller's handler."""

    class LimitError(ValueError):
        pass

    class GuardedLimitError(_ReadOnlyContext, LimitError):
        pass

    class Activity(par.particles.ActivityIdealMass):
        prepared_provider_version = 1 if method == "ros3" else None
        trial_failure_types = (LimitError,)

    caller = RuntimeError("caller")
    missing = KeyError("pressure data")
    cause = LookupError("explicit cause") if chain == "explicit" else None
    error_type = GuardedLimitError if guarded else LimitError
    original = error_type("pressure range")

    class Pressure(par.gas.ConstantVaporPressureStrategy):
        def partial_pressure(self, temperature, **kwargs):
            if temperature == 350:
                try:
                    raise missing
                except KeyError:
                    if chain == "implicit":
                        raise original  # noqa: B904 - test implicit chaining
                    raise original from cause
            return np.array([1.0, 0.01])

    state, strategy = _unmapped_pressure_boundary()
    strategy.activity_strategy = Activity()
    strategy.vapor_pressure_strategy = Pressure(np.array([0.01, 0.08]))
    dt = 1e-4
    ode = CondensationODE(
        state,
        strategy,
        method=method,
        algorithm_mode=mode,
        forcing=lambda t: (350.0 if t == dt else 250.0, 101325.0),
    )
    before = ode.solver.state
    try:
        raise caller
    except RuntimeError:
        with pytest.raises(LimitError) as caught:
            ode.step(dt)
    assert caught.value is original
    assert original.__context__ is missing
    assert missing.__context__ is caller
    assert original.__cause__ is cause
    assert original.__suppress_context__ == (chain != "implicit")
    assert ode.time == 0
    assert ode.solver.statistics.domain_rejected == 0
    np.testing.assert_array_equal(ode.solver.state, before)


def test_ode_partial_pressure_keeps_other_overflow_policies():
    """Activity overflow still retries and a fixed rate honors caller traps."""

    class TrialActivity(par.particles.ActivityIdealMass):
        def neutral_activities(self, masses, temperature, targets, active):
            if temperature == 300.0:
                np.exp(1000.0)
            return super().neutral_activities(
                masses, temperature, targets, active
            )

    state, strategy = _unmapped_pressure_boundary()
    strategy.activity_strategy = TrialActivity()
    dt = 1e-4
    ode = CondensationODE(
        state,
        strategy,
        forcing=lambda t: (300.0 if t == dt else 250.0, 101325.0),
    )
    assert ode.step(dt) == dt / 2
    assert ode.solver.statistics.domain_rejected == 1

    strategy.activity_strategy = par.particles.ActivityIdealMass()
    process = par.dynamics.MassCondensation(
        strategy, algorithm_mode="reference"
    )
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        process.rate(state)


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_ode_partial_pressure_uses_active_forcing_segment(mode):
    """At a step knot the new temperature applies to the next trial."""
    state, strategy = _unmapped_pressure_boundary()
    dt = 1e-4
    ode = CondensationODE(
        state,
        strategy,
        method="ros3",
        algorithm_mode=mode,
        forcing=EnvironmentForcing([0, dt], [250, 350], 101325, mode="step"),
    )
    assert ode.step(2 * dt) == dt
    np.testing.assert_array_equal(ode.snapshot().environment.temperature, 350)
    with pytest.raises(ValueError, match="partial gas pressure"):
        ode.step(2 * dt)
    assert ode.time == dt


@pytest.mark.parametrize(
    "staggered,mode",
    [
        (False, "optimized"),
        (True, "reference"),
        (True, "optimized"),
        (True, "mixed_precision"),
    ],
)
def test_batched_nonfinite_delta_preserves_other_transfers(staggered, mode):
    """Finite input pressures can still overflow after Kelvin correction."""
    state, strategy = _multivapor_fixture(boxes=4, slots=1, n_mat=2, n_vol=2)
    state.particles.masses[..., 1] = 0.0
    strategy.vapor_pressure_strategy = par.gas.ConstantVaporPressureStrategy(
        np.array([np.finfo(float).max, 0.01])
    )
    if staggered:
        strategy = par.dynamics.CondensationIsothermalStaggered(
            molar_mass=strategy.molar_mass,
            activity_strategy=strategy.activity_strategy,
            surface_strategy=strategy.surface_strategy,
            vapor_pressure_strategy=strategy.vapor_pressure_strategy,
            species_map=strategy.species_map,
            shuffle_each_step=False,
        )
    before = state.particles.masses.copy()
    with np.errstate(over="ignore"):
        par.dynamics.MassCondensation(strategy, algorithm_mode=mode).execute(
            state, 1e-3
        )
    np.testing.assert_array_equal(
        state.particles.masses[..., 0], before[..., 0]
    )
    assert np.all(state.particles.masses[..., 1] > 0)


@pytest.mark.parametrize("law", ["custom", "sequence", "row_tension"])
def test_optimized_respects_custom_pressures_and_surface_rows(law):
    """Unsupported laws retain reference flux direction and broadcasting."""

    class LowPressure(par.gas.ConstantVaporPressureStrategy):
        def partial_pressure(self, **kwargs):
            return 0.25 * super().partial_pressure(**kwargs)

    state, strategy = _multivapor_fixture(boxes=4, slots=4, n_vol=1)
    if law == "row_tension":
        surface = strategy.surface_strategy
        surface.surface_tension = surface.surface_tension[None, :]
    else:
        vapor = LowPressure(0.01)
        strategy.vapor_pressure_strategy = (
            [vapor] if law == "sequence" else vapor
        )
    reference = par.dynamics.MassCondensation(
        strategy, algorithm_mode="reference"
    )
    optimized = par.dynamics.MassCondensation(strategy)
    mixed = par.dynamics.MassCondensation(
        strategy, algorithm_mode="mixed_precision"
    )
    with pytest.raises(ValueError, match="mixed_precision"):
        mixed.rate(state)
    with pytest.raises(ValueError, match="mixed_precision"):
        mixed.execute(state, 1e-4)
    expected = reference.rate(state)
    if law != "row_tension":
        assert np.all(expected[..., 0] < 0)
    np.testing.assert_array_equal(optimized.rate(state), expected)
    other = detached(state)
    reference.execute(other, 1e-4)
    optimized.execute(state, 1e-4)
    np.testing.assert_array_equal(
        state.particles.masses, other.particles.masses
    )
    np.testing.assert_array_equal(
        state.gas.concentration, other.gas.concentration
    )


@pytest.mark.parametrize("absent", [0, 1])
def test_kappa_cpu_ros3_endpoint_jacobian(absent):
    """Compare the water row with a one-sided difference of reference rates."""
    base, strategy = _multivapor_fixture(
        boxes=1, slots=3, n_mat=2, n_vol=2, activity_kind="kappa"
    )
    base.particles.masses[..., absent] = 0.0
    owner = CondensationODE(base, strategy, method="ros3")
    ref = CondensationODE(
        base, strategy, method="ros3", algorithm_mode="reference"
    )
    state = ref.solver.state
    direction = np.zeros_like(state)
    direction[absent] = 1.0
    epsilon = np.sqrt(np.finfo(float).eps)
    slope = (
        ref._rate(0, state + epsilon * direction) - ref._rate(0, state)
    ) / epsilon
    # With h * gamma = 1 the operator is I - J.
    _, matvec = owner.problem.linear_solver(0, state, 2.0, 0.5)
    np.testing.assert_allclose(
        (direction - matvec(direction))[0], slope[0], rtol=2e-6, atol=1e-10
    )


def test_singular_gas_block_rejects_trial(monkeypatch):
    """A zero Schur pivot must trigger a retry even with warnings as errors."""
    from particula.execution import _condensation_cpu_ros3 as ros
    from particula.execution.ode import TrialDomainError

    state, strategy = _multivapor_fixture(boxes=1, slots=1, n_vol=2)
    owner = CondensationODE(state, strategy, method="ros3")

    def uncoupled_blocks(*args, **kwargs):
        # With h * gamma = 1 the first gas diagonal cancels exactly.
        return np.zeros((1, 2, 2)), np.zeros((1, 2)), np.array([1.0, 0.0])

    monkeypatch.setattr(ros, "_analytic_box_blocks", uncoupled_blocks)
    with pytest.raises(TrialDomainError, match="singular Schur"):
        owner.problem.linear_solver(0, owner.solver.state, 2.0, 0.5)
    solve, matvec = owner.problem.linear_solver(0, owner.solver.state, 1.0, 0.5)
    rhs = np.ones_like(owner.solver.state)
    np.testing.assert_allclose(matvec(solve(rhs)), rhs)


@pytest.mark.parametrize("slots", [2, 257])
def test_inventory_overflow_raises_value_error(slots):
    """Both direct and BLAS reductions follow the native inventory contract."""
    from particula.dynamics.condensation._optimized_cpu import (
        _fast_weighted_sum,
    )

    with pytest.raises(ValueError, match="inventory"):
        _fast_weighted_sum(
            np.full(slots, np.finfo(float).max), np.full(slots, 2.0)
        )


@pytest.mark.parametrize("boxes", [1, 4])
def test_growth_overflow_rejects_before_commit(boxes, monkeypatch):
    """Finite proposals can still overflow when weighted by number density."""
    from particula.dynamics.condensation import _optimized_cpu as fast

    state, strategy = _multivapor_fixture(
        boxes=boxes, slots=4, n_mat=2, n_vol=2
    )
    before = detached(state)
    rates = np.full_like(state.particles.masses, 1e305)
    monkeypatch.setattr(
        fast, "evaluate_fast_box_rates", lambda *a, **kw: rates[0]
    )
    monkeypatch.setattr(
        fast, "_evaluate_batched_3d_rates", lambda *a, **kw: rates
    )
    with pytest.raises(ValueError, match="inventory"):
        par.dynamics.MassCondensation(strategy).execute(state, 1.0)
    np.testing.assert_array_equal(
        state.particles.masses, before.particles.masses
    )
    np.testing.assert_array_equal(
        state.gas.concentration, before.gas.concentration
    )


def test_zero_volume_trial_uses_clamped_radius_derivative():
    """The derivative of the clamped radius is zero at vanishing volume."""
    state, strategy = _multivapor_fixture(boxes=1, slots=2, n_mat=2, n_vol=2)
    owner = CondensationODE(state, strategy, method="ros3")
    values = owner.solver.state.copy()
    values[:2] = 0.0
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        solve, matvec = owner.problem.linear_solver(0, values, 1e-3, 0.5)
        rhs = np.ones_like(values)
        np.testing.assert_allclose(matvec(solve(rhs)), rhs)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("kappa", [0.0, -0.1], "nonnegative"),
        ("kappa", [np.nan], "finite"),
        ("density", [1000.0, 0.0], "positive"),
        ("molar_mass", [0.018, 0.14, 0.20], "length 2"),
        ("water_index", 2, "out of range"),
    ],
)
def test_invalid_kappa_plan_preserves_multibox_inventory(field, value, message):
    """Reject malformed material properties before transferring any vapor."""
    state, strategy = _multivapor_fixture(
        boxes=4, slots=4, n_mat=2, n_vol=1, activity_kind="kappa"
    )
    setattr(
        strategy.activity_strategy,
        field,
        np.asarray(value) if isinstance(value, list) else value,
    )
    before = detached(state)
    process = par.dynamics.MassCondensation(
        strategy, algorithm_mode="optimized"
    )
    with pytest.raises(ValueError, match=message):
        process.execute(state, 1e-4)
    np.testing.assert_array_equal(
        state.particles.masses, before.particles.masses
    )
    np.testing.assert_array_equal(
        state.particles.population, before.particles.population
    )
    np.testing.assert_array_equal(
        state.gas.concentration, before.gas.concentration
    )


@pytest.mark.parametrize("mode", ["optimized", "mixed_precision"])
@pytest.mark.parametrize("ratio", [1e13, 1e6])
def test_blocked_independent_heat_preserves_small_finite_rates(mode, ratio):
    """Small heat factors must not overflow the blocked intermediate."""
    state, strategy = _multivapor_fixture(
        boxes=1,
        slots=25_000,
        n_vol=4,
        n_mat=4,
        latent=True,
        ratio=ratio,
    )
    strategy.heat_transition_factor = 1e-306
    expected = par.dynamics.MassCondensation(
        strategy, algorithm_mode="reference"
    ).rate(state)
    actual = par.dynamics.MassCondensation(strategy, algorithm_mode=mode).rate(
        state
    )
    # The heat correction rounds per particle, before division by volume.
    # At the lower concentration one subnormal step can exceed 1e-12
    # relative error even when the two inputs differ by only a few ulps.
    volume = state.particles.volume[0]
    assert np.all(np.isfinite(expected) & (expected > 0))
    assert np.all(np.isfinite(actual) & (actual > 0))
    if ratio == 1e6:
        assert np.all(expected * volume < np.finfo(float).tiny)
        if mode == "optimized":
            np.testing.assert_array_max_ulp(
                actual * volume, expected * volume, maxulp=1
            )
            return
    else:
        assert np.all(expected * volume >= np.finfo(float).tiny)
    np.testing.assert_allclose(
        actual,
        expected,
        atol=0,
        rtol=2e-5 if mode == "mixed_precision" else 1e-12,
    )


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
@pytest.mark.parametrize("boxes,slots", [(1, 10), (2, 10), (1, 25_000)])
def test_inactive_particles_do_not_require_a_thermal_balance(
    mode, boxes, slots
):
    """Retained mass in a zero-count slot must not invalidate the rate."""
    state, strategy = _multivapor_fixture(
        boxes=boxes, slots=slots, n_vol=4, n_mat=4, latent=True
    )
    strategy._latent_heat_strategy = par.gas.ConstantLatentHeat(1e5)
    strategy.heat_transition_factor = 1e-12
    state.particles.population.fill(0.0)
    process = par.dynamics.MassCondensation(strategy, algorithm_mode=mode)
    np.testing.assert_array_equal(process.rate(state), 0.0)


@pytest.mark.parametrize("mode", ["optimized", "mixed_precision"])
def test_batched_heat_skips_unrepresented_warm_boxes(mode):
    """Only cold boxes need a valid resistance in this four-box step."""
    state, strategy = _multivapor_fixture(
        boxes=4, slots=16, n_vol=4, n_mat=4, latent=True
    )
    strategy._latent_heat_strategy = par.gas.ConstantLatentHeat(1e5)
    strategy.heat_transition_factor = 1e-12
    state.environment.temperature[:] = [298.15, 200.0, 298.15, 200.0]
    state.particles.population[::2] = 0
    before = state.gas.concentration.copy()
    par.dynamics.MassCondensation(strategy, algorithm_mode=mode).execute(
        state, 1e-4
    )
    np.testing.assert_array_equal(state.gas.concentration[::2], before[::2])
    assert np.all(state.gas.concentration[1::2] != before[1::2])
