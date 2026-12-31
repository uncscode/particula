"""Scientific validation for native NumPy CPU coagulation algorithm modes.

Covers reference-versus-optimized parity, independent physical oracles, all
five charged models and Brownian coagulation, all supported distributions
(discrete, continuous PDF, particle-resolved binned/direct, and statistical),
conservation invariants, common-RNG and multi-seed stochastic equivalence,
extreme/invalid inputs and fallback boundaries, and CPU checkpoint/restart
consistency without any Warp execution.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.testing as npt
import particula as par
import pytest
from particula.dynamics import (
    BrownianCoagulationStrategy,
    ChargedCoagulationStrategy,
    Coagulation,
    CombineCoagulationStrategy,
)
from particula.dynamics.coagulation import (
    brownian_kernel,
    coagulation_rate,
)
from particula.dynamics.coagulation import (
    charged_dimensional_kernel as cdk,
)
from particula.dynamics.coagulation._optimized_cpu import (
    MODEL_CHAHL_2019,
    MODEL_DYACHKOV_2007,
    MODEL_GATTI_2008,
    MODEL_GOPALAKRISHNAN_2012,
    MODEL_HARD_SPHERE,
    _dimensionless_over_kn_zero_phi,
    _dyachkov_attractive_over_kn,
    _gatti_attractive_over_kn,
    build_optimized_charged_pair_evaluator,
    charged_kernel_matrix_optimized,
    is_qualified_charged_particle,
)
from particula.dynamics.coagulation.charged_kernel_strategy import (
    ChargedKernelStrategyABC,
    CoulombDyachkov2007KernelStrategy,
    CoulombGatti2008KernelStrategy,
    CoulombGopalakrishnan2012KernelStrategy,
    CoulumbChahl2019KernelStrategy,
    HardSphereKernelStrategy,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    particle_resolved_method,
)
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.gas import (
    EnvironmentData,
    GasData,
    get_dynamic_viscosity,
    get_molecule_mean_free_path,
)
from particula.particles import (
    ParticleData,
    StatisticalParticleData,
    create_resolved_particle_data,
    get_cunningham_slip_correction,
    get_friction_factor,
    get_knudsen_number,
)
from particula.util.constants import (
    BOLTZMANN_CONSTANT,
    ELECTRIC_PERMITTIVITY,
    ELEMENTARY_CHARGE_VALUE,
)

CHARGED_MODELS = (
    (
        "hard_sphere",
        MODEL_HARD_SPHERE,
        cdk.get_hard_sphere_kernel_via_system_state,
        HardSphereKernelStrategy,
    ),
    (
        "dyachkov2007",
        MODEL_DYACHKOV_2007,
        cdk.get_coulomb_kernel_dyachkov2007_via_system_state,
        CoulombDyachkov2007KernelStrategy,
    ),
    (
        "gatti2008",
        MODEL_GATTI_2008,
        cdk.get_coulomb_kernel_gatti2008_via_system_state,
        CoulombGatti2008KernelStrategy,
    ),
    (
        "gopalakrishnan2012",
        MODEL_GOPALAKRISHNAN_2012,
        cdk.get_coulomb_kernel_gopalakrishnan2012_via_system_state,
        CoulombGopalakrishnan2012KernelStrategy,
    ),
    (
        "chahl2019",
        MODEL_CHAHL_2019,
        cdk.get_coulomb_kernel_chahl2019_via_system_state,
        CoulumbChahl2019KernelStrategy,
    ),
)


def _independent_pair_oracle(  # noqa: C901
    model_name: str,
    r_i: float,
    r_j: float,
    m_i: float,
    m_j: float,
    q_i: float,
    q_j: float,
    temperature: float,
    pressure: float,
) -> float:
    """Independent scalar textbook implementation of each charged kernel."""
    mu = float(get_dynamic_viscosity(temperature=temperature))
    mfp = float(
        get_molecule_mean_free_path(
            temperature=temperature, dynamic_viscosity=mu, pressure=pressure
        )
    )
    kn_i = float(get_knudsen_number(mean_free_path=mfp, particle_radius=r_i))
    kn_j = float(get_knudsen_number(mean_free_path=mfp, particle_radius=r_j))
    cc_i = float(get_cunningham_slip_correction(knudsen_number=kn_i))
    cc_j = float(get_cunningham_slip_correction(knudsen_number=kn_j))
    f_i = float(
        get_friction_factor(
            particle_radius=r_i, dynamic_viscosity=mu, slip_correction=cc_i
        )
    )
    f_j = float(
        get_friction_factor(
            particle_radius=r_j, dynamic_viscosity=mu, slip_correction=cc_j
        )
    )
    sum_r = r_i + r_j
    m_red = (m_i * m_j) / (m_i + m_j)
    f_red = (f_i * f_j) / (f_i + f_j)
    phi = -(q_i * q_j * (ELEMENTARY_CHARGE_VALUE**2)) / (
        4.0
        * math.pi
        * ELECTRIC_PERMITTIVITY
        * sum_r
        * BOLTZMANN_CONSTANT
        * temperature
    )
    phi = max(phi, -200.0)
    gamma_k = 1.0 + phi if phi >= 0.0 else math.exp(phi)
    if gamma_k < 1e-80:
        return 0.0
    gamma_c = 1.0 if phi == 0.0 else phi / (-math.expm1(-phi))
    kn_d = (math.sqrt(BOLTZMANN_CONSTANT * temperature * m_red) / f_red) / (
        sum_r * gamma_k / gamma_c
    )

    def h_hs(kn: float) -> float:
        num = (
            4.0 * math.pi * kn**2
            + 25.836 * kn**3
            + math.sqrt(8.0 * math.pi) * 11.211 * kn**4
        )
        den = 1.0 + 3.502 * kn + 7.211 * kn**2 + 11.211 * kn**3
        return num / den

    if model_name == "hard_sphere":
        h_val = h_hs(kn_d)
    elif model_name == "dyachkov2007":
        p = max(phi, 1e-16)
        kin = 1.0 + p
        cont = p / (-math.expm1(-p))
        rkc = kin / cont
        adj = 1.0 + kn_d * rkc
        t1 = math.sqrt(2.0 * math.pi) * kn_d * kin * math.exp(-p / adj)
        t2 = 1.0 + (2.0 + kn_d * rkc) * kn_d * rkc * (
            -math.expm1(-p / (adj * (2.0 + kn_d * rkc)))
        )
        t3 = -math.expm1(-p / adj)
        t4 = -math.expm1(-p)
        h_val = (4.0 * math.pi * kn_d**2) / (t1 / t2 + t3 / t4)
    elif model_name == "gatti2008":
        if phi < 0.0:
            h_val = h_hs(kn_d)
        else:
            p = max(phi, 1e-16)
            kin = 1.0 + p
            cont = p / (-math.expm1(-p))
            x = (math.sqrt(math.pi) * cont * p * 1.22) / (2.0 * kin * kn_d)
            dec = math.exp(-min(x, 709.0))
            t1 = 4.0 * math.pi * kn_d**2 * (1.0 - (1.0 + x) * dec)
            t2 = (
                math.sqrt(8.0 * math.pi)
                * kn_d
                * (
                    1.0
                    + (2.0 * math.sqrt(math.pi) * (1.22**3) * cont * (p**3))
                    / (9.0 * (kin**2) * kn_d)
                )
                * dec
            )
            h_val = t1 + t2
    elif model_name == "gopalakrishnan2012":
        if phi > 0.5:
            mf = max(min(kn_d, 1.5 * kn_d / phi), 1e-16)
            if mf < 2.5:
                h_val = (4.0 * math.pi * kn_d**2) / (1.0 + 1.598 * mf**1.1709)
            else:
                h_val = h_hs(kn_d)
        else:
            h_val = h_hs(kn_d)
    elif model_name == "chahl2019":
        if phi > 0.0:
            p = max(phi, 1e-12)
            c1 = 4.528 * math.exp(-1.088 * p) + 0.7091 * math.log(
                1.0 + 1.527 * p
            )
            c2 = 11.36 * (p**0.272) - 10.33
            c3 = -0.003533 * p + 0.05971
            base = 1.0 + c3 * (math.log(kn_d) - c1) / 2.5
            mu_corr = (
                (c2 / 2.5)
                * (base ** (-1.0 / c3 - 1.0))
                * math.exp(-(base ** (-1.0 / c3)))
            )
            h_val = math.exp(max(min(mu_corr, 709.0), -709.0)) * h_hs(kn_d)
        else:
            h_val = h_hs(kn_d)
    else:
        raise ValueError(model_name)

    return h_val * f_red * (sum_r**3) * (gamma_k**2) / (m_red * gamma_c)


def _dummy_gas_env(
    temperature: float = 298.15, pressure: float = 101325.0
) -> tuple[GasData, EnvironmentData]:
    gas = GasData(
        name=["air"],
        molar_mass=np.array([0.029]),
        concentration=np.array([[0.0]]),
        partitioning=np.array([False]),
    )
    env = EnvironmentData(
        temperature=np.array([temperature]),
        pressure=np.array([pressure]),
        saturation_ratio=np.array([[0.0]]),
    )
    return gas, env


@pytest.mark.parametrize("bad_mode", ["fast", "approx", "", None, 1, True])
def test_invalid_algorithm_mode_rejected(bad_mode):
    """Invalid algorithm_mode values must fail closed across CPU APIs."""
    r = np.array([50e-9, 100e-9])
    m = (4.0 / 3.0) * np.pi * r**3 * 1000.0
    q = np.array([1.0, -1.0])
    with pytest.raises(ValueError, match="algorithm_mode"):
        Coagulation(
            BrownianCoagulationStrategy("discrete"), algorithm_mode=bad_mode
        )
    with pytest.raises(ValueError, match="algorithm_mode"):
        cdk.get_hard_sphere_kernel_via_system_state(
            r, m, q, 298.15, 101325.0, algorithm_mode=bad_mode
        )
    with pytest.raises(ValueError, match="algorithm_mode"):
        brownian_kernel.get_brownian_kernel_via_system_state(
            r, m, 298.15, 101325.0, algorithm_mode=bad_mode
        )
    with pytest.raises(ValueError, match="algorithm_mode"):
        coagulation_rate.get_coagulation_loss_rate_discrete(
            np.ones(2), np.ones((2, 2)), algorithm_mode=bad_mode
        )
    with pytest.raises(ValueError, match="algorithm_mode"):
        particle_resolved_method.get_particle_resolved_coagulation_step(
            r,
            np.ones((2, 2)),
            r,
            1e-6,
            1.0,
            np.random.default_rng(0),
            algorithm_mode=bad_mode,
        )


@pytest.mark.parametrize(
    "name,model_id,kernel_fn,strat_cls",
    CHARGED_MODELS,
    ids=[m[0] for m in CHARGED_MODELS],
)
@pytest.mark.parametrize(
    "charge_case",
    ["zero", "positive", "negative", "mixed", "strong_repulsion", "high_attr"],
)
def test_charged_models_parity_with_reference_and_oracle(
    name, model_id, kernel_fn, strat_cls, charge_case
):
    """All five charged models match reference and independent scalar oracle."""
    _ = model_id
    radii = np.array([8e-9, 25e-9, 80e-9, 300e-9, 1.5e-6], dtype=np.float64)
    masses = (4.0 / 3.0) * np.pi * (radii**3) * 1200.0
    if charge_case == "zero":
        charge = np.zeros_like(radii)
    elif charge_case == "positive":
        charge = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    elif charge_case == "negative":
        charge = np.array([-1.0, -2.0, -3.0, -4.0, -5.0])
    elif charge_case == "mixed":
        charge = np.array([-3.0, 0.0, 2.0, -1.0, 4.0])
    elif charge_case == "strong_repulsion":
        charge = np.array([-35.0, -35.0, -35.0, -35.0, -35.0])
    else:
        # High opposite charge creates phi > 709 on small pairs; must not overflow.
        charge = np.array([-80.0, 80.0, -40.0, 40.0, 0.0])

    temp, press = 298.15, 101325.0
    # Reference gatti2008/chahl2019 evaluate both np.where branches before
    # masking, emitting divide/log warnings when strong repulsion zeroes Kn_D.
    # The optimized path skips those branches and must stay warning-free.
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = kernel_fn(
            radii, masses, charge, temp, press, algorithm_mode="reference"
        )
    opt = kernel_fn(
        radii, masses, charge, temp, press, algorithm_mode="optimized"
    )
    default = kernel_fn(radii, masses, charge, temp, press)

    npt.assert_array_equal(opt, default)
    assert np.all(np.isfinite(opt))
    assert np.all(opt >= 0.0)
    npt.assert_allclose(opt, opt.T, rtol=1e-14, atol=0.0)
    npt.assert_allclose(opt, ref, rtol=1e-11, atol=1e-30)

    # Compare against the independent scalar textbook oracle.
    oracle = np.empty_like(opt)
    for i in range(radii.size):
        for j in range(radii.size):
            oracle[i, j] = _independent_pair_oracle(
                name,
                float(radii[i]),
                float(radii[j]),
                float(masses[i]),
                float(masses[j]),
                float(charge[i]),
                float(charge[j]),
                temp,
                press,
            )
    npt.assert_allclose(opt, oracle, rtol=1e-11, atol=1e-30)

    # Strategy.kernel parity (default vs optimized vs reference).
    p = ParticleData(
        masses=masses[None, :, None],
        population=np.ones((1, radii.size)),
        charge=charge[None, :],
        density=np.array([1200.0]),
        volume=np.array([1.0]),
        distribution_type="discrete",
    )
    strat = ChargedCoagulationStrategy("discrete", strat_cls())
    with np.errstate(divide="ignore", invalid="ignore"):
        k_ref = strat.kernel(p, temp, press, algorithm_mode="reference")
    k_opt = strat.kernel(p, temp, press, algorithm_mode="optimized")
    k_def = strat.kernel(p, temp, press)
    npt.assert_array_equal(k_opt, k_def)
    npt.assert_allclose(k_opt, k_ref, rtol=1e-11, atol=1e-30)


@pytest.mark.parametrize(
    "name,_,kernel_fn,strat_cls",
    CHARGED_MODELS,
    ids=[m[0] for m in CHARGED_MODELS],
)
def test_tiled_boundary_and_environmental_extremes(
    name, _, kernel_fn, strat_cls
):
    """Exercise tiling across >256 particles and extreme T/P/size conditions."""
    _ = name
    rng = np.random.default_rng(7)
    n = 300  # Crosses DEFAULT_TILE_SIZE=256 boundary (2x2 tiles)
    radii = np.geomspace(2e-9, 50e-6, n, dtype=np.float64)
    masses = (4.0 / 3.0) * np.pi * (radii**3) * 1500.0
    charge = rng.choice([-4.0, -1.0, 0.0, 0.0, 1.0, 4.0], size=n)

    for temp, press in (
        (190.0, 10_000.0),
        (298.15, 101_325.0),
        (650.0, 500_000.0),
    ):
        with np.errstate(divide="ignore", invalid="ignore"):
            ref = kernel_fn(
                radii, masses, charge, temp, press, algorithm_mode="reference"
            )
        opt = kernel_fn(
            radii, masses, charge, temp, press, algorithm_mode="optimized"
        )
        npt.assert_allclose(opt, opt.T, rtol=1e-14, atol=0.0)
        npt.assert_allclose(opt, ref, rtol=1e-10, atol=1e-30)

    # Scalar inputs preserve (1, 1) shape across modes.
    s_ref = kernel_fn(
        50e-9, 5e-19, -2.0, 298.15, 101325.0, algorithm_mode="reference"
    )
    s_opt = kernel_fn(
        50e-9, 5e-19, -2.0, 298.15, 101325.0, algorithm_mode="optimized"
    )
    assert s_opt.shape == s_ref.shape == (1, 1)
    npt.assert_allclose(s_opt, s_ref, rtol=1e-13, atol=0.0)

    # CombineCoagulationStrategy propagates algorithm_mode cleanly.
    p = ParticleData(
        masses=masses[:32][None, :, None],
        population=np.ones((1, 32)),
        charge=charge[:32][None, :],
        density=np.array([1500.0]),
        volume=np.array([1.0]),
        distribution_type="discrete",
    )
    comb = CombineCoagulationStrategy(
        [
            ChargedCoagulationStrategy("discrete", strat_cls()),
            BrownianCoagulationStrategy("discrete"),
        ]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        comb_ref = comb.kernel(p, 298.15, 101325.0, algorithm_mode="reference")
    comb_opt = comb.kernel(p, 298.15, 101325.0, algorithm_mode="optimized")
    npt.assert_allclose(comb_opt, comb_ref, rtol=1e-11, atol=1e-30)


def test_brownian_kernel_tiled_and_alpha_parity():
    """Brownian optimized path matches reference for scalar and matrix alpha."""
    radii = np.geomspace(5e-9, 5e-6, 300)
    masses = (4.0 / 3.0) * np.pi * (radii**3) * 1000.0
    k_ref = brownian_kernel.get_brownian_kernel_via_system_state(
        radii, masses, 298.15, 101325.0, algorithm_mode="reference"
    )
    k_opt = brownian_kernel.get_brownian_kernel_via_system_state(
        radii, masses, 298.15, 101325.0, algorithm_mode="optimized"
    )
    npt.assert_allclose(k_opt, k_ref, rtol=1e-15, atol=0.0)

    # Non-symmetric 2D alpha matrix falls back from symmetric tiling cleanly.
    r_small = radii[:16]
    m_small = masses[:16]
    alpha_mat = np.linspace(0.5, 1.0, 256).reshape(16, 16)
    ka_ref = brownian_kernel.get_brownian_kernel_via_system_state(
        r_small,
        m_small,
        298.15,
        101325.0,
        alpha_collision_efficiency=alpha_mat,
        algorithm_mode="reference",
    )
    ka_opt = brownian_kernel.get_brownian_kernel_via_system_state(
        r_small,
        m_small,
        298.15,
        101325.0,
        alpha_collision_efficiency=alpha_mat,
        algorithm_mode="optimized",
    )
    npt.assert_allclose(ka_opt, ka_ref, rtol=1e-15, atol=0.0)


def test_fallback_for_out_of_range_invalid_and_custom_strategies():
    """Invalid inputs, extreme scales, and custom strategies fall back cleanly."""
    # Sub-qualified extreme radius returns None from fast helper and falls back.
    r_tiny = np.array([1e-20, 2e-20])
    m_tiny = np.array([1e-55, 2e-55])
    q_tiny = np.array([0.0, 0.0])
    assert (
        charged_kernel_matrix_optimized(
            MODEL_HARD_SPHERE, r_tiny, m_tiny, q_tiny, 298.15, 101325.0
        )
        is None
    )
    # Invalid negative/NaN/inf radius raises ValueError just like reference.
    for bad_r in (np.array([-1e-8, 1e-8]), np.array([np.nan, 1e-8])):
        with pytest.raises(ValueError):
            cdk.get_hard_sphere_kernel_via_system_state(
                bad_r,
                np.array([1e-18, 1e-18]),
                np.zeros(2),
                298.15,
                101325.0,
                algorithm_mode="optimized",
            )

    # Custom ChargedKernelStrategyABC subclass stays supported under both modes.
    class ConstantDimensionless(ChargedKernelStrategyABC):
        def dimensionless(self, diffusive_knudsen, coulomb_potential_ratio):
            _ = coulomb_potential_ratio
            return np.full_like(diffusive_knudsen, 2.5, dtype=np.float64)

    r = np.array([20e-9, 50e-9, 100e-9])
    m = (4.0 / 3.0) * np.pi * r**3 * 1000.0
    p = ParticleData(
        masses=m[None, :, None],
        population=np.ones((1, 3)),
        charge=np.array([[1.0, 0.0, -1.0]]),
        density=np.array([1000.0]),
        volume=np.array([1.0]),
        distribution_type="discrete",
    )
    strat = ChargedCoagulationStrategy("discrete", ConstantDimensionless())
    npt.assert_allclose(
        strat.kernel(p, 298.15, 101325.0, algorithm_mode="optimized"),
        strat.kernel(p, 298.15, 101325.0, algorithm_mode="reference"),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
@pytest.mark.parametrize(
    "name,_,__,strat_cls",
    CHARGED_MODELS,
    ids=[m[0] for m in CHARGED_MODELS],
)
def test_density_distributions_process_parity(kind, name, _, __, strat_cls):
    """Discrete and continuous_pdf Coagulation.rate/execute match reference."""
    _ = name
    radii = np.geomspace(20e-9, 600e-9, 48)
    masses = (4.0 / 3.0) * np.pi * (radii**3) * 1000.0
    profile = np.exp(-0.5 * ((np.log(radii) - np.log(90e-9)) / 0.4) ** 2)
    pop = profile * (1e8 if kind == "discrete" else 1e14)
    charge = np.where(
        np.arange(48) % 3 == 0, 2.0, np.where(np.arange(48) % 3 == 1, -2.0, 0.0)
    )
    p = ParticleData(
        masses=masses[None, :, None],
        population=pop[None, :],
        charge=charge[None, :],
        density=np.array([1000.0]),
        volume=np.array([1.0]),
        distribution_type=kind,
        radius_grid=radii.copy() if kind == "continuous_pdf" else None,
    )
    gas, env = _dummy_gas_env()
    strat = ChargedCoagulationStrategy(kind, strat_cls())
    proc_ref = Coagulation(strat, algorithm_mode="reference")
    proc_opt = Coagulation(strat, algorithm_mode="optimized")

    aero_ref = par.Aerosol(
        particles=p.copy(), gas=gas.copy(), environment=env.copy()
    )
    aero_opt = par.Aerosol(
        particles=p.copy(), gas=gas.copy(), environment=env.copy()
    )

    rate_ref = proc_ref.rate(aero_ref)
    rate_opt = proc_opt.rate(aero_opt)
    npt.assert_allclose(rate_opt, rate_ref, rtol=1e-11, atol=1e-20)

    proc_ref.execute(aero_ref, time_step=0.5, sub_steps=2)
    proc_opt.execute(aero_opt, time_step=0.5, sub_steps=2)
    npt.assert_allclose(
        aero_opt.particles.population,
        aero_ref.particles.population,
        rtol=1e-11,
        atol=1e-20,
    )


@pytest.mark.parametrize("use_direct", [False, True])
@pytest.mark.parametrize(
    "name,_,__,strat_cls",
    CHARGED_MODELS,
    ids=[m[0] for m in CHARGED_MODELS],
)
def test_particle_resolved_common_rng_parity_and_conservation(
    use_direct, name, _, __, strat_cls, monkeypatch
):
    """Resolved CPU coagulation preserves common-RNG trajectories and invariants."""
    _ = name
    try:
        import warp as wp

        monkeypatch.setattr(
            wp,
            "launch",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("Native NumPy CPU must not launch Warp")
            ),
        )
    except ImportError:
        pass

    rng = np.random.default_rng(19)
    n = 120
    radii = np.clip(rng.lognormal(np.log(40e-9), 0.45, size=n), 8e-9, 500e-9)
    total_mass = (4.0 / 3.0) * np.pi * (radii**3) * 1200.0
    frac = rng.uniform(0.2, 0.8, size=n)
    masses = np.stack([total_mass * frac, total_mass * (1.0 - frac)], axis=1)
    charge = rng.choice([-3.0, -1.0, 0.0, 0.0, 1.0, 3.0], size=n)
    p = ParticleData(
        masses=masses[None, :, :],
        population=np.full((1, n), 2.0, dtype=np.float64),
        charge=charge[None, :],
        density=np.array([1200.0, 1200.0]),
        volume=np.array([2e-11]),
        distribution_type="particle_resolved",
    )
    gas, env = _dummy_gas_env()

    def run(mode: str) -> par.Aerosol:
        strat = ChargedCoagulationStrategy(
            "particle_resolved", strat_cls(), use_direct_kernel=use_direct
        )
        strat.random_generator = np.random.default_rng(777)
        aero = par.Aerosol(
            particles=p.copy(), gas=gas.copy(), environment=env.copy()
        )
        return Coagulation(strat, algorithm_mode=mode).execute(
            aero, time_step=2.0, sub_steps=2
        )

    a_ref = run("reference")
    a_opt = run("optimized")

    # Active merges occurred and common-RNG trajectories agree exactly.
    n_init = int(np.sum(p.population > 0))
    n_opt = int(np.sum(a_opt.particles.population > 0))
    assert n_opt < n_init
    npt.assert_array_equal(
        a_opt.particles.population, a_ref.particles.population
    )
    npt.assert_allclose(
        a_opt.particles.masses, a_ref.particles.masses, rtol=1e-14
    )
    npt.assert_allclose(
        a_opt.particles.charge, a_ref.particles.charge, rtol=0, atol=0
    )

    # Exact per-species mass and total charge conservation.
    init_species = np.sum(p.masses[0] * p.population[0, :, None], axis=0)
    opt_species = np.sum(
        a_opt.particles.masses[0] * a_opt.particles.population[0, :, None],
        axis=0,
    )
    npt.assert_allclose(opt_species, init_species, rtol=1e-14, atol=0.0)
    init_charge = float(np.sum(p.charge[0] * p.population[0]))
    opt_charge = float(
        np.sum(a_opt.particles.charge[0] * a_opt.particles.population[0])
    )
    npt.assert_allclose(opt_charge, init_charge, rtol=1e-14, atol=1e-12)


def test_particle_resolved_independent_seed_stochastic_equivalence():
    """Reference and optimized agree statistically across independent seeds."""
    rng_init = np.random.default_rng(314)
    n = 150
    radii = np.clip(
        rng_init.lognormal(np.log(35e-9), 0.4, size=n), 8e-9, 400e-9
    )
    masses = (4.0 / 3.0) * np.pi * (radii**3) * 1000.0
    charge = rng_init.choice([-2.0, 0.0, 2.0], size=n)
    base_p = ParticleData(
        masses=masses[None, :, None],
        population=np.ones((1, n), dtype=np.float64),
        charge=charge[None, :],
        density=np.array([1000.0]),
        volume=np.array([2e-11]),
        distribution_type="particle_resolved",
    )
    gas, env = _dummy_gas_env()

    def sample_counts(mode: str, seeds: range) -> np.ndarray:
        remaining = []
        for seed in seeds:
            strat = ChargedCoagulationStrategy(
                "particle_resolved",
                CoulombDyachkov2007KernelStrategy(),
                use_direct_kernel=True,
            )
            strat.random_generator = np.random.default_rng(seed)
            aero = par.Aerosol(
                particles=base_p.copy(), gas=gas.copy(), environment=env.copy()
            )
            Coagulation(strat, algorithm_mode=mode).execute(aero, time_step=2.0)
            remaining.append(int(np.sum(aero.particles.population > 0)))
        return np.asarray(remaining, dtype=np.float64)

    ref_samples = sample_counts("reference", range(100, 125))
    opt_samples = sample_counts("optimized", range(200, 225))
    # Identical no-op trajectories would also agree on the mean.
    assert np.any(ref_samples < n) and np.any(opt_samples < n)
    mean_diff = abs(float(np.mean(opt_samples) - np.mean(ref_samples)))
    se_diff = math.sqrt(
        float(np.var(ref_samples, ddof=1)) / ref_samples.size
        + float(np.var(opt_samples, ddof=1)) / opt_samples.size
    )
    assert mean_diff < 3.5 * max(se_diff, 1.0)


@pytest.mark.parametrize(
    "label,strat_factory",
    [
        ("brownian", lambda: BrownianCoagulationStrategy("particle_resolved")),
        (
            "hard_sphere",
            lambda: ChargedCoagulationStrategy(
                "particle_resolved", HardSphereKernelStrategy()
            ),
        ),
        (
            "chahl2019",
            lambda: ChargedCoagulationStrategy(
                "particle_resolved", CoulumbChahl2019KernelStrategy()
            ),
        ),
        (
            "combined",
            lambda: CombineCoagulationStrategy(
                [
                    BrownianCoagulationStrategy("particle_resolved"),
                    ChargedCoagulationStrategy(
                        "particle_resolved",
                        CoulombGopalakrishnan2012KernelStrategy(),
                    ),
                ]
            ),
        ),
    ],
)
def test_statistical_coagulation_parity_and_conservation(label, strat_factory):
    """Statistical CPU coagulation matches reference with exact conservation."""
    _ = label
    rng = np.random.default_rng(42)
    radii = np.clip(rng.lognormal(np.log(40e-9), 0.4, size=60), 10e-9, 400e-9)
    total_mass = (4.0 / 3.0) * np.pi * (radii**3) * 1100.0
    masses = np.stack([0.6 * total_mass, 0.4 * total_mass], axis=1)
    charge = rng.choice([-2.0, 0.0, 2.0], size=60)
    resolved = create_resolved_particle_data(
        masses=masses,
        density=[1100.0, 1100.0],
        population=np.full(60, 8.0),
        charge=charge,
        volume=5e-11,
    )
    stat_init = StatisticalParticleData.from_resolved(
        resolved,
        species=("sulfate", "organic"),
        capacity=24,
        buffer_capacity=24,
    )
    gas, env = _dummy_gas_env()

    aero_ref = par.Aerosol(
        particles=stat_init.copy(), gas=gas.copy(), environment=env.copy()
    )
    aero_opt = par.Aerosol(
        particles=stat_init.copy(), gas=gas.copy(), environment=env.copy()
    )
    proc_ref = Coagulation(
        strat_factory(),
        algorithm_mode="reference",
        statistical_flank_intervals=1,
        statistical_max_events=200,
    )
    proc_opt = Coagulation(
        strat_factory(),
        algorithm_mode="optimized",
        statistical_flank_intervals=1,
        statistical_max_events=200,
    )

    npt.assert_allclose(
        proc_opt.rate(aero_opt), proc_ref.rate(aero_ref), rtol=1e-11, atol=0.0
    )
    proc_ref.execute(aero_ref, time_step=0.25)
    proc_opt.execute(aero_opt, time_step=0.25)

    # Number decreased (active collisions) and matches reference.
    assert aero_opt.particles.number_density[0] < stat_init.number_density[0]
    npt.assert_allclose(
        aero_opt.particles.number_density,
        aero_ref.particles.number_density,
        rtol=1e-12,
        atol=0.0,
    )
    # Species mass inventory and net charge conserved.
    npt.assert_allclose(
        aero_opt.particles.species_mass_inventory,
        stat_init.species_mass_inventory,
        rtol=1e-13,
        atol=0.0,
    )
    npt.assert_allclose(
        aero_opt.particles.species_mass_inventory,
        aero_ref.particles.species_mass_inventory,
        rtol=1e-13,
        atol=0.0,
    )
    npt.assert_allclose(
        aero_opt.particles.charge_inventory,
        stat_init.charge_inventory,
        rtol=1e-13,
        atol=1e-12,
    )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_cpu_checkpoint_restart_consistency_and_mode_enforcement(
    tmp_path, mode
):
    """CPUSimulation preserves exact continuation and rejects cross-mode resume."""
    rng = np.random.default_rng(99)
    radii = np.clip(rng.lognormal(np.log(45e-9), 0.4, size=60), 10e-9, 400e-9)
    masses = (4.0 / 3.0) * np.pi * (radii**3) * 1000.0
    charge = rng.choice([-2.0, 0.0, 2.0], size=60)
    p = ParticleData(
        masses=masses[None, :, None],
        population=np.ones((1, 60), dtype=np.float64),
        charge=charge[None, :],
        density=np.array([1000.0]),
        volume=np.array([5e-11]),
        distribution_type="particle_resolved",
    )
    gas, env = _dummy_gas_env()
    aerosol = par.Aerosol(particles=p, gas=gas, environment=env)

    strategy = ChargedCoagulationStrategy(
        "particle_resolved",
        CoulumbChahl2019KernelStrategy(),
        use_direct_kernel=True,
    )
    process = Coagulation(strategy, algorithm_mode=mode)
    other_mode = "reference" if mode == "optimized" else "optimized"
    other_process = Coagulation(strategy, algorithm_mode=other_mode)

    sim = CPUSimulation(aerosol, process, time_step=0.5, root_seed=2026)
    sim.step(0.5)
    sim.step(1.0)
    saved = sim.checkpoint()

    path = tmp_path / f"charged_{mode}.pcr"
    save_cpu_checkpoint(saved, path)
    loaded = load_cpu_checkpoint(path)

    # Cross-mode resume must fail closed.
    with pytest.raises(ValueError, match="configuration"):
        CPUSimulation.resume(loaded, other_process)

    # Matching-mode resume reproduces exact continuation.
    resumed = CPUSimulation.resume(loaded, process)
    sim.step(1.5)
    resumed.step(1.5)
    npt.assert_array_equal(
        sim.snapshot().particles.population,
        resumed.snapshot().particles.population,
    )
    npt.assert_array_equal(
        sim.snapshot().particles.masses, resumed.snapshot().particles.masses
    )
    npt.assert_array_equal(
        sim.snapshot().particles.charge, resumed.snapshot().particles.charge
    )
    assert sim.checkpoint().rng == resumed.checkpoint().rng


def test_charged_subclass_physics_override_honored_in_optimized_and_statistical():
    """Class-level overrides on ChargedCoagulationStrategy must not be bypassed."""

    class StickyChargedStrategy(ChargedCoagulationStrategy):
        def dimensionless_kernel(
            self, diffusive_knudsen, coulomb_potential_ratio
        ):
            return 0.25 * super().dimensionless_kernel(
                diffusive_knudsen, coulomb_potential_ratio
            )

    class ScaledFrictionStrategy(ChargedCoagulationStrategy):
        def friction_factor(self, particle, temperature, pressure):
            return 2.0 * super().friction_factor(
                particle, temperature, pressure
            )

    radii = np.array([20e-9, 50e-9, 100e-9], dtype=np.float64)
    masses = (4.0 / 3.0) * np.pi * (radii**3) * 1000.0
    charge = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
    p = ParticleData(
        masses=masses[None, :, None],
        population=np.ones((1, 3), dtype=np.float64),
        charge=charge[None, :],
        density=np.array([1000.0]),
        volume=np.array([1.0]),
        distribution_type="discrete",
    )

    base = ChargedCoagulationStrategy("discrete", HardSphereKernelStrategy())
    sticky = StickyChargedStrategy("discrete", HardSphereKernelStrategy())
    scaled = ScaledFrictionStrategy("discrete", HardSphereKernelStrategy())

    k_base = base.kernel(p, 298.15, 101325.0, algorithm_mode="reference")
    k_sticky_opt = sticky.kernel(
        p, 298.15, 101325.0, algorithm_mode="optimized"
    )
    k_sticky_ref = sticky.kernel(
        p, 298.15, 101325.0, algorithm_mode="reference"
    )
    npt.assert_allclose(k_sticky_opt, k_sticky_ref, rtol=0.0, atol=0.0)
    npt.assert_allclose(k_sticky_opt, 0.25 * k_base, rtol=1e-14, atol=0.0)

    k_scaled_opt = scaled.kernel(
        p, 298.15, 101325.0, algorithm_mode="optimized"
    )
    k_scaled_ref = scaled.kernel(
        p, 298.15, 101325.0, algorithm_mode="reference"
    )
    npt.assert_allclose(k_scaled_opt, k_scaled_ref, rtol=0.0, atol=0.0)
    assert not np.allclose(k_scaled_opt, k_base, rtol=1e-3, atol=0.0)

    # Statistical caching must also bypass incremental cache for subclasses.
    resolved = create_resolved_particle_data(
        masses=masses,
        density=[1000.0],
        population=np.full(3, 20.0),
        charge=charge,
        volume=1e-11,
    )
    stat_init = StatisticalParticleData.from_resolved(
        resolved, species=("aerosol",), capacity=6, buffer_capacity=6
    )
    gas, env = _dummy_gas_env()
    sticky_res = StickyChargedStrategy(
        "particle_resolved", HardSphereKernelStrategy()
    )
    aero_opt = par.Aerosol(
        particles=stat_init.copy(), gas=gas.copy(), environment=env.copy()
    )
    aero_ref = par.Aerosol(
        particles=stat_init.copy(), gas=gas.copy(), environment=env.copy()
    )
    proc_opt = Coagulation(sticky_res, algorithm_mode="optimized")
    proc_ref = Coagulation(sticky_res, algorithm_mode="reference")
    npt.assert_allclose(
        proc_opt.rate(aero_opt), proc_ref.rate(aero_ref), rtol=0.0, atol=0.0
    )
    proc_opt.execute(aero_opt, time_step=0.5)
    proc_ref.execute(aero_ref, time_step=0.5)
    npt.assert_allclose(
        aero_opt.particles.number_density,
        aero_ref.particles.number_density,
        rtol=0.0,
        atol=0.0,
    )


def test_direct_kernel_reference_mode_uses_reference_implementation(
    monkeypatch,
):
    """Direct kernel in reference mode must never invoke optimized kernels."""

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "reference mode must not invoke optimized charged kernel"
        )

    monkeypatch.setattr(cdk, "charged_kernel_matrix_optimized", forbidden)
    rng = np.random.default_rng(11)
    radii = np.clip(rng.lognormal(np.log(40e-9), 0.4, size=40), 10e-9, 300e-9)
    masses = (4.0 / 3.0) * np.pi * (radii**3) * 1000.0
    charge = rng.choice([-2.0, 0.0, 2.0], size=40)
    p = ParticleData(
        masses=masses[None, :, None],
        population=np.ones((1, 40), dtype=np.float64),
        charge=charge[None, :],
        density=np.array([1000.0]),
        volume=np.array([1e-11]),
        distribution_type="particle_resolved",
    )
    gas, env = _dummy_gas_env()
    aero = par.Aerosol(particles=p, gas=gas, environment=env)
    strategy = ChargedCoagulationStrategy(
        "particle_resolved", HardSphereKernelStrategy(), use_direct_kernel=True
    )
    strategy.random_generator = np.random.default_rng(5)
    Coagulation(strategy, algorithm_mode="reference").execute(
        aero, time_step=2.0
    )
    assert int(np.sum(aero.particles.population > 0)) < 40


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("charge", [0.0, 2.0**-55, -(2.0**-54)])
def test_resolved_pair_rate_approaches_neutral_limit(mode, charge):
    """A residual charge changes the 25 and 45 nm pair rate only by roundoff."""
    radii = np.array([25.0, 45.0]) * 1e-9
    masses = (4000.0 * np.pi / 3.0) * radii**3
    particles = create_resolved_particle_data(
        masses=masses,
        density=1000.0,
        charge=np.array([-3.0, charge]),
        population=[2.0**34, 2.0**34],
        volume=0.25,
    )
    strategy = ChargedCoagulationStrategy(
        "particle_resolved",
        CoulombGopalakrishnan2012KernelStrategy(),
        use_direct_kernel=True,
    )
    neutral = _independent_pair_oracle(
        "gopalakrishnan2012", *radii, *masses, -3.0, 0.0, 298.15, 101325.0
    )
    rates = strategy.kernel(particles, 298.15, 101325.0, algorithm_mode=mode)
    npt.assert_allclose(rates[0, 1], neutral, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("model", CHARGED_MODELS, ids=lambda m: m[0])
def test_near_neutral_charged_pairs_use_reference_continuum(model):
    """Preserve reference fallback for mixed and single-sign batches."""
    _, model_id, kernel, _ = model
    radii = np.full(2, 50e-9)
    masses = (4.0 / 3.0) * np.pi * radii**3 * 1200.0
    state = (radii, masses, np.array([-3e-8, 3e-8]), 300.0, 101325.0)
    ref = kernel(*state, algorithm_mode="reference")
    npt.assert_array_equal(kernel(*state), ref)

    evaluate = build_optimized_charged_pair_evaluator(
        model_id, *state, lambda i, j: ref[i, j]
    )
    assert evaluate is not None
    for j in (0, 1):
        npt.assert_array_equal(
            evaluate(np.array([0]), np.array([j])), ref[0, j]
        )


def test_dyachkov_preserves_small_decay_at_high_knudsen():
    """Strong attraction amplifies even a decay smaller than one ulp at 1."""
    kn = np.array([1e16])
    phi = np.array([4e17])
    actual = _dyachkov_attractive_over_kn(
        kn, phi, 1.0 + phi, phi, np.ones_like(phi)
    )
    expected = CoulombDyachkov2007KernelStrategy().dimensionless(kn, phi) / kn
    assert actual is not None
    npt.assert_allclose(actual, expected, rtol=1e-14, atol=0.0)


def test_gatti_neutral_low_knudsen_preserves_clamped_continuum():
    """Out-of-domain tiny mass and direct low-Kn guard both delegate cleanly."""
    state = (np.full(2, 80e-9), np.full(2, 1e-50), np.zeros(2), 300.0, 101325.0)
    _assert_gatti_reference_fallback(state, expect_pair_evaluator=False)
    assert (
        _dimensionless_over_kn_zero_phi(MODEL_GATTI_2008, np.array([1e-8]))
        is None
    )


def test_gatti_high_knudsen_cancellation_uses_reference():
    """Out-of-domain ultra-low pressure and in-domain high-Kn guard fall back."""
    radii = np.full(2, 1e-9)
    masses = (4.0 / 3.0) * np.pi * radii**3 * 1200.0
    state = (
        radii,
        masses,
        np.array([-1.0, 1.0]),
        300.0,
        1.2169062857042235e-11,
    )
    _assert_gatti_reference_fallback(state, expect_pair_evaluator=False)
    kn_high = np.array([1e10])
    phi = np.array([50.0])
    assert (
        _gatti_attractive_over_kn(
            kn_high, phi, 1.0 + phi, phi / (-np.expm1(-phi))
        )
        is None
    )


def _assert_gatti_reference_fallback(state, *, expect_pair_evaluator=True):
    """Check matrix and direct-pair fallback against the textbook rate."""
    kernel = cdk.get_coulomb_kernel_gatti2008_via_system_state
    ref = kernel(*state, algorithm_mode="reference")
    assert charged_kernel_matrix_optimized(MODEL_GATTI_2008, *state) is None
    npt.assert_array_equal(kernel(*state), ref)
    evaluate = build_optimized_charged_pair_evaluator(
        MODEL_GATTI_2008, *state, lambda i, j: ref[i, j]
    )
    if expect_pair_evaluator:
        assert evaluate is not None
        npt.assert_array_equal(
            evaluate(np.array([0]), np.array([1])), ref[0, 1]
        )
    else:
        assert evaluate is None


@pytest.mark.parametrize(
    "state",
    [
        (np.full(2, 1e-12), np.full(2, 1e-20), np.zeros(2), 300.0, 101325.0),
        (np.full(2, 5.0), np.full(2, 1.0), np.zeros(2), 300.0, 101325.0),
        (np.full(2, 50e-9), np.full(2, 1e-30), np.zeros(2), 300.0, 101325.0),
        (np.full(2, 50e-9), np.full(2, 1e8), np.zeros(2), 300.0, 101325.0),
        (np.full(2, 50e-9), np.full(2, 1e-18), np.full(2, 1e10), 300.0, 1e5),
        (np.full(2, 50e-9), np.full(2, 1e-18), np.zeros(2), 10.0, 101325.0),
        (np.full(2, 50e-9), np.full(2, 1e-18), np.zeros(2), 1e6, 101325.0),
        (np.full(2, 50e-9), np.full(2, 1e-18), np.zeros(2), 300.0, 1e-4),
        (np.full(2, 50e-9), np.full(2, 1e-18), np.zeros(2), 300.0, 1e10),
    ],
)
def test_outside_physical_qualification_bounds_falls_back_to_reference(state):
    """Inputs outside documented physical bounds delegate to reference."""
    assert charged_kernel_matrix_optimized(MODEL_HARD_SPHERE, *state) is None
    ref = cdk.get_hard_sphere_kernel_via_system_state(
        *state, algorithm_mode="reference"
    )
    opt = cdk.get_hard_sphere_kernel_via_system_state(
        *state, algorithm_mode="optimized"
    )
    npt.assert_array_equal(opt, ref)
    assert is_qualified_charged_particle(50e-9, 1e-18, 2.0)
    assert not is_qualified_charged_particle(1e-12, 1e-18, 0.0)
    assert not is_qualified_charged_particle(50e-9, 1e-30, 0.0)
    assert not is_qualified_charged_particle(50e-9, 1e-18, 1e10)


def test_gopalakrishnan_discontinuous_cutoff_preserves_reference_branch():
    """Inputs within rounding distance of phi=0.5 fall back to reference."""
    radii = np.array(
        [5.585696830012316e-8, 5.585696830012316e-8], dtype=np.float64
    )
    masses = (4.0 / 3.0) * np.pi * (radii**3) * 1200.0
    charge = np.array([-1.0, 1.0], dtype=np.float64)
    temp, press = 299.0, 101325.0

    assert (
        charged_kernel_matrix_optimized(
            MODEL_GOPALAKRISHNAN_2012, radii, masses, charge, temp, press
        )
        is None
    )
    ref = cdk.get_coulomb_kernel_gopalakrishnan2012_via_system_state(
        radii, masses, charge, temp, press, algorithm_mode="reference"
    )
    opt = cdk.get_coulomb_kernel_gopalakrishnan2012_via_system_state(
        radii, masses, charge, temp, press, algorithm_mode="optimized"
    )
    npt.assert_array_equal(opt, ref)


def test_chahl_near_zero_gev_coefficient_uses_reference():
    """Both mixed matrices and attractive-only pairs need the GEV guard."""
    radii = np.full(2, 1.647001005789802e-9)
    masses = (4.0 / 3.0) * np.pi * radii**3 * 1200.0
    state = (radii, masses, np.array([-1.0, 1.0]), 300.0, 101325.0)
    kernel = cdk.get_coulomb_kernel_chahl2019_via_system_state
    ref = kernel(*state, algorithm_mode="reference")
    assert charged_kernel_matrix_optimized(MODEL_CHAHL_2019, *state) is None
    npt.assert_array_equal(kernel(*state), ref)
    evaluate = build_optimized_charged_pair_evaluator(
        MODEL_CHAHL_2019, *state, lambda i, j: ref[i, j]
    )
    assert evaluate is not None
    npt.assert_array_equal(evaluate(np.array([0]), np.array([1])), ref[0, 1])


@pytest.mark.parametrize("offset", [-2e-8, 2e-8])
def test_chahl_preserves_reference_potential_outside_guard(offset):
    """Check fast-path accuracy on both sides of the GEV singularity."""
    radii = np.full(2, 1.647001005789802e-9 * (1 + offset / 0.05971))
    masses = (4.0 / 3.0) * np.pi * radii**3 * 1200.0
    state = (radii, masses, np.array([-1.0, 1.0]), 300.0, 101325.0)
    ref = cdk.get_coulomb_kernel_chahl2019_via_system_state(
        *state, algorithm_mode="reference"
    )
    opt = charged_kernel_matrix_optimized(MODEL_CHAHL_2019, *state)
    assert opt is not None
    npt.assert_allclose(opt, ref, rtol=1e-11, atol=0.0)


@pytest.mark.parametrize("shape", [(3, 3), (2, 1), (2,), (2, 2, 1)])
def test_bilinear_sampler_rejects_mismatched_kernel_before_rng(shape):
    """Interpolation requires one scalar rate per radius-grid pair."""
    grid = np.array([1e-8, 2e-7])
    rng = np.random.default_rng(123)
    initial = rng.bit_generator.state
    with pytest.raises(ValueError, match="kernel shape"):
        particle_resolved_method.get_particle_resolved_coagulation_step(
            particle_radius=grid,
            kernel=np.ones(shape),
            kernel_radius=grid,
            volume=1.0,
            time_step=1.0,
            random_generator=rng,
        )
    assert rng.bit_generator.state == initial


def test_bilinear_interpolator_preserves_exact_grid_endpoints_and_rng_state():
    """Exact grid-node zeros must not leak rounding trials or advance RNG."""
    radii = np.array([1e-8, 2e-7], dtype=np.float64)
    kernel = np.array([[1e-15, 0.0], [0.0, 0.0]], dtype=np.float64)

    eval_scalar, eval_array = (
        particle_resolved_method._make_bilinear_interpolator(kernel, radii)
    )
    assert eval_scalar(1e-8, 2e-7) == 0.0
    assert eval_scalar(2e-7, 1e-8) == 0.0
    assert eval_scalar(2e-7, 2e-7) == 0.0
    assert eval_scalar(1e-8, 1e-8) == 1e-15
    npt.assert_array_equal(
        eval_array(
            np.array([1e-8, 2e-7, 2e-7, 1e-8]),
            np.array([2e-7, 1e-8, 2e-7, 1e-8]),
        ),
        np.array([0.0, 0.0, 0.0, 1e-15]),
    )

    rng_ref = np.random.default_rng(12345)
    rng_opt = np.random.default_rng(12345)
    pairs_ref = particle_resolved_method.get_particle_resolved_coagulation_step(
        particle_radius=radii,
        kernel=kernel,
        kernel_radius=radii,
        volume=1e-12,
        time_step=1.0,
        random_generator=rng_ref,
        algorithm_mode="reference",
    )
    pairs_opt = particle_resolved_method.get_particle_resolved_coagulation_step(
        particle_radius=radii,
        kernel=kernel,
        kernel_radius=radii,
        volume=1e-12,
        time_step=1.0,
        random_generator=rng_opt,
        algorithm_mode="optimized",
    )
    npt.assert_array_equal(pairs_opt, pairs_ref)
    assert rng_opt.bit_generator.state == rng_ref.bit_generator.state
