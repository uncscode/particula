r"""Reproducible interleaved A/B benchmark for native NumPy CPU coagulation.

Compares ``algorithm_mode="reference"`` against ``algorithm_mode="optimized"``
across individual kernels, all five charged models, Brownian coagulation,
particle counts up to N=10000, charge regimes, thermodynamic states, and
complete ``Coagulation`` process workloads (discrete, continuous PDF,
particle-resolved binned/direct, and statistical).

Primary timing metric is minimum elapsed wall time across interleaved repeats
using ``time.perf_counter_ns()`` to minimize shared-host interference.

Example:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    NUMEXPR_NUM_THREADS=1 python scripts/assess_cpu_coagulation.py
"""

import argparse
import gc
import json
import os
import platform
import time
import tracemalloc
from typing import Any, Callable

import numpy as np
import particula as par
import scipy
from particula.dynamics.coagulation import (
    charged_dimensional_kernel as cdk,
)
from particula.dynamics.coagulation import (
    coagulation_rate,
)
from particula.dynamics.coagulation.charged_kernel_strategy import (
    CoulombDyachkov2007KernelStrategy,
    CoulombGatti2008KernelStrategy,
    CoulombGopalakrishnan2012KernelStrategy,
    CoulumbChahl2019KernelStrategy,
    HardSphereKernelStrategy,
)
from particula.dynamics.coagulation.coagulation_strategy.brownian_coagulation_strategy import (  # noqa: E501
    BrownianCoagulationStrategy,
)
from particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy import (  # noqa: E501
    ChargedCoagulationStrategy,
)
from particula.dynamics.particle_process import Coagulation

CHARGED_MODELS = (
    (
        "hard_sphere",
        cdk.get_hard_sphere_kernel_via_system_state,
        HardSphereKernelStrategy,
    ),
    (
        "dyachkov2007",
        cdk.get_coulomb_kernel_dyachkov2007_via_system_state,
        CoulombDyachkov2007KernelStrategy,
    ),
    (
        "gatti2008",
        cdk.get_coulomb_kernel_gatti2008_via_system_state,
        CoulombGatti2008KernelStrategy,
    ),
    (
        "gopalakrishnan2012",
        cdk.get_coulomb_kernel_gopalakrishnan2012_via_system_state,
        CoulombGopalakrishnan2012KernelStrategy,
    ),
    (
        "chahl2019",
        cdk.get_coulomb_kernel_chahl2019_via_system_state,
        CoulumbChahl2019KernelStrategy,
    ),
)


def make_population(
    n: int,
    charge_mode: str = "mixed",
    seed: int = 42,
    sorted_radii: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic lognormal radii, masses, and elementary charges."""
    rng = np.random.default_rng(seed)
    if sorted_radii:
        radii = np.geomspace(10e-9, 1.0e-6, n, dtype=np.float64)
    else:
        radii = np.clip(
            rng.lognormal(mean=np.log(50e-9), sigma=0.5, size=n),
            5e-9,
            5e-6,
        ).astype(np.float64)
    masses = (4.0 / 3.0) * np.pi * (radii**3) * 1000.0
    if charge_mode == "neutral":
        charge = np.zeros(n, dtype=np.float64)
    elif charge_mode == "mixed":
        u = rng.random(n)
        charge = np.zeros(n, dtype=np.float64)
        pos = u > 0.75
        neg = (u > 0.50) & (u <= 0.75)
        charge[pos] = rng.integers(1, 6, size=int(np.count_nonzero(pos)))
        charge[neg] = -rng.integers(1, 6, size=int(np.count_nonzero(neg)))
    elif charge_mode == "charged":
        signs = rng.choice([-1.0, 1.0], size=n)
        mags = rng.integers(1, 8, size=n)
        charge = (signs * mags).astype(np.float64)
    else:
        raise ValueError(f"Unknown charge_mode: {charge_mode}")
    return radii, masses, charge


def max_rel_error(ref: np.ndarray, opt: np.ndarray) -> float:
    """Return max relative error guarded against exact zero reference."""
    ref_arr = np.asarray(ref, dtype=np.float64)
    opt_arr = np.asarray(opt, dtype=np.float64)
    diff = np.abs(opt_arr - ref_arr)
    denom = np.maximum(np.abs(ref_arr), 1.0e-300)
    return float(np.max(diff / denom)) if ref_arr.size else 0.0


def measure_interleaved(
    fn_ref: Callable[[], Any],
    fn_opt: Callable[[], Any],
    *,
    warmup: int = 2,
    repeats: int = 5,
    measure_memory: bool = True,
    compare_fn: Callable[[Any, Any], str] | None = None,
) -> dict[str, Any]:
    """Run interleaved reference/optimized timings and return min metrics."""
    for _ in range(warmup):
        fn_ref()
        fn_opt()

    ref_times_ms: list[float] = []
    opt_times_ms: list[float] = []
    last_ref = None
    last_opt = None
    for idx in range(repeats):
        if idx % 2 == 0:
            t0 = time.perf_counter_ns()
            last_ref = fn_ref()
            ref_times_ms.append((time.perf_counter_ns() - t0) / 1e6)
            t0 = time.perf_counter_ns()
            last_opt = fn_opt()
            opt_times_ms.append((time.perf_counter_ns() - t0) / 1e6)
        else:
            t0 = time.perf_counter_ns()
            last_opt = fn_opt()
            opt_times_ms.append((time.perf_counter_ns() - t0) / 1e6)
            t0 = time.perf_counter_ns()
            last_ref = fn_ref()
            ref_times_ms.append((time.perf_counter_ns() - t0) / 1e6)

    if compare_fn is not None:
        err_str = compare_fn(last_ref, last_opt)
    else:
        err_str = f"{max_rel_error(last_ref, last_opt):.2e}"
    del last_ref, last_opt

    ref_peak_mb = None
    opt_peak_mb = None
    if measure_memory:
        gc.collect()
        tracemalloc.start()
        _ = fn_ref()
        _, pk = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ref_peak_mb = pk / (1024 * 1024)
        del _
        gc.collect()
        tracemalloc.start()
        _ = fn_opt()
        _, pk = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        opt_peak_mb = pk / (1024 * 1024)
        del _
        gc.collect()

    ref_min = min(ref_times_ms)
    opt_min = min(opt_times_ms)
    return {
        "ref_min_ms": ref_min,
        "opt_min_ms": opt_min,
        "speedup": ref_min / opt_min if opt_min > 0 else float("inf"),
        "ref_peak_mb": ref_peak_mb,
        "opt_peak_mb": opt_peak_mb,
        "error": err_str,
    }


def _fmt_mem(ref_mb: float | None, opt_mb: float | None) -> str:
    if ref_mb is None or opt_mb is None:
        return "n/a"
    return f"{ref_mb:.1f} -> {opt_mb:.1f} MB"


def print_table(title: str, rows: list[dict[str, Any]]) -> None:
    """Print a Markdown benchmark table."""
    print(f"\n### {title}\n")
    print(
        "| Workload | Reference min | Optimized min | Speedup | "
        "Peak memory | Numerical error |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {row['workload']} | {row['ref_min_ms']:.3f} ms | "
            f"{row['opt_min_ms']:.3f} ms | {row['speedup']:.2f}x | "
            f"{_fmt_mem(row['ref_peak_mb'], row['opt_peak_mb'])} | "
            f"{row['error']} |"
        )


def run_benchmarks(include_n10k_matrix: bool = False) -> dict[str, Any]:  # noqa: C901
    """Execute the complete CPU coagulation benchmark suite."""
    env_info = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "unset"),
        "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS", "unset"),
    }
    print("## Environment")
    for k, v in env_info.items():
        print(f"- `{k}`: `{v}`")

    results: dict[str, Any] = {"environment": env_info, "tables": {}}
    temp_std, press_std = 298.15, 101325.0
    gas = par.gas.GasData(
        name=["air"],
        molar_mass=[0.029],
        concentration=[[0.0]],
        partitioning=[False],
    )
    env_std = par.gas.EnvironmentData(
        temperature=[temp_std],
        pressure=[press_std],
        saturation_ratio=[[0.0]],
    )

    # 1. All 5 charged models + Brownian across charge regimes at N=1000
    rows_models: list[dict[str, Any]] = []
    for charge_mode in ("neutral", "mixed", "charged"):
        r, m, q = make_population(1000, charge_mode)
        p = par.particles.ParticleData(
            masses=m[None, :, None],
            population=np.ones((1, 1000), dtype=np.float64),
            charge=q[None, :],
            density=np.array([1000.0]),
            volume=np.array([1.0]),
            distribution_type="discrete",
        )
        if charge_mode == "neutral":
            b_strat = BrownianCoagulationStrategy("discrete")
            res = measure_interleaved(
                lambda s=b_strat, pt=p: s.kernel(
                    pt, temp_std, press_std, algorithm_mode="reference"
                ),
                lambda s=b_strat, pt=p: s.kernel(
                    pt, temp_std, press_std, algorithm_mode="optimized"
                ),
            )
            res["workload"] = "brownian (N=1000, neutral)"
            rows_models.append(res)
        for name, _, strat_cls in CHARGED_MODELS:
            strat = ChargedCoagulationStrategy("discrete", strat_cls())
            res = measure_interleaved(
                lambda s=strat, pt=p: s.kernel(
                    pt, temp_std, press_std, algorithm_mode="reference"
                ),
                lambda s=strat, pt=p: s.kernel(
                    pt, temp_std, press_std, algorithm_mode="optimized"
                ),
            )
            res["workload"] = f"{name} (N=1000, {charge_mode})"
            rows_models.append(res)
    print_table(
        "1. Individual Strategy Kernels by Model & Charge Regime (N=1000)",
        rows_models,
    )
    results["tables"]["models_n1000"] = rows_models

    # 2. Scaling across N = 10..5000 (and optionally 10000)
    sizes = [10, 100, 256, 512, 1000, 2500, 5000]
    if include_n10k_matrix:
        sizes.append(10000)
    rows_scaling: list[dict[str, Any]] = []
    for n in sizes:
        r, m, q = make_population(n, "mixed")
        p = par.particles.ParticleData(
            masses=m[None, :, None],
            population=np.ones((1, n), dtype=np.float64),
            charge=q[None, :],
            density=np.array([1000.0]),
            volume=np.array([1.0]),
            distribution_type="discrete",
        )
        warm = 2 if n <= 2500 else 1
        reps = 5
        mem = n <= 5000
        for label, strat in (
            ("brownian", BrownianCoagulationStrategy("discrete")),
            (
                "hard_sphere",
                ChargedCoagulationStrategy(
                    "discrete", HardSphereKernelStrategy()
                ),
            ),
            (
                "chahl2019",
                ChargedCoagulationStrategy(
                    "discrete", CoulumbChahl2019KernelStrategy()
                ),
            ),
        ):
            res = measure_interleaved(
                lambda s=strat, pt=p: s.kernel(
                    pt, temp_std, press_std, algorithm_mode="reference"
                ),
                lambda s=strat, pt=p: s.kernel(
                    pt, temp_std, press_std, algorithm_mode="optimized"
                ),
                warmup=warm,
                repeats=reps,
                measure_memory=mem,
            )
            res["workload"] = f"{label} mixed N={n}"
            rows_scaling.append(res)
            gc.collect()
    print_table(
        "2. Kernel Scaling Across Particle Counts (mixed)", rows_scaling
    )
    results["tables"]["scaling"] = rows_scaling

    # 3. Multiple temperatures and pressures (N=1000, mixed)
    rows_env: list[dict[str, Any]] = []
    r1k, m1k, q1k = make_population(1000, "mixed")
    p1k = par.particles.ParticleData(
        masses=m1k[None, :, None],
        population=np.ones((1, 1000), dtype=np.float64),
        charge=q1k[None, :],
        density=np.array([1000.0]),
        volume=np.array([1.0]),
        distribution_type="discrete",
    )
    strat_dy = ChargedCoagulationStrategy(
        "discrete", CoulombDyachkov2007KernelStrategy()
    )
    for label, temp, press in (
        ("stratospheric 220K/20kPa", 220.0, 20000.0),
        ("ambient 298.15K/101.3kPa", 298.15, 101325.0),
        ("hot 450K/200kPa", 450.0, 200000.0),
    ):
        res = measure_interleaved(
            lambda t=temp, pr=press: strat_dy.kernel(
                p1k, t, pr, algorithm_mode="reference"
            ),
            lambda t=temp, pr=press: strat_dy.kernel(
                p1k, t, pr, algorithm_mode="optimized"
            ),
        )
        res["workload"] = f"dyachkov2007 N=1000 ({label})"
        rows_env.append(res)
    print_table("3. Temperature and Pressure Regimes", rows_env)
    results["tables"]["environment_regimes"] = rows_env

    # 4. Complete process workloads (discrete, PDF, resolved, statistical)
    rows_proc: list[dict[str, Any]] = []

    # 4a. Discrete & continuous_pdf (N=256)
    r256, m256, q256 = make_population(256, "mixed", sorted_radii=True)
    p_disc = par.particles.ParticleData(
        masses=m256[None, :, None],
        population=(
            np.exp(-0.5 * ((np.log(r256) - np.log(80e-9)) / 0.4) ** 2)[None, :]
            * 1e8
        ),
        charge=q256[None, :],
        density=np.array([1000.0]),
        volume=np.array([1.0]),
        distribution_type="discrete",
    )
    p_pdf = par.particles.ParticleData(
        masses=m256[None, :, None],
        population=(
            np.exp(-0.5 * ((np.log(r256) - np.log(80e-9)) / 0.4) ** 2)[None, :]
            * 1e14
        ),
        charge=q256[None, :],
        density=np.array([1000.0]),
        volume=np.array([1.0]),
        distribution_type="continuous_pdf",
        radius_grid=r256.copy(),
    )
    for kind, p_init in (("discrete", p_disc), ("continuous_pdf", p_pdf)):
        strat_c = ChargedCoagulationStrategy(
            kind, CoulumbChahl2019KernelStrategy()
        )
        proc_ref = Coagulation(strat_c, algorithm_mode="reference")
        proc_opt = Coagulation(strat_c, algorithm_mode="optimized")
        res = measure_interleaved(
            lambda pr=proc_ref, pi=p_init: pr.execute(
                par.Aerosol(
                    particles=pi.copy(),
                    gas=gas.copy(),
                    environment=env_std.copy(),
                ),
                time_step=1.0,
            ).particles.population[0],
            lambda po=proc_opt, pi=p_init: po.execute(
                par.Aerosol(
                    particles=pi.copy(),
                    gas=gas.copy(),
                    environment=env_std.copy(),
                ),
                time_step=1.0,
            ).particles.population[0],
        )
        res["workload"] = f"Coagulation.execute {kind} N=256 (chahl)"
        rows_proc.append(res)

    # Loss rate microbenchmarks (N=1000)
    k1k = cdk.get_hard_sphere_kernel_via_system_state(
        r1k, m1k, q1k, temp_std, press_std
    )
    c1k = np.full(1000, 1e6, dtype=np.float64)
    r1k_s = np.geomspace(10e-9, 1e-6, 1000)
    res_ld = measure_interleaved(
        lambda: coagulation_rate.get_coagulation_loss_rate_discrete(
            c1k, k1k, algorithm_mode="reference"
        ),
        lambda: coagulation_rate.get_coagulation_loss_rate_discrete(
            c1k, k1k, algorithm_mode="optimized"
        ),
    )
    res_ld["workload"] = "loss_rate_discrete N=1000"
    rows_proc.append(res_ld)
    res_lc = measure_interleaved(
        lambda: coagulation_rate.get_coagulation_loss_rate_continuous(
            r1k_s, c1k, k1k, algorithm_mode="reference"
        ),
        lambda: coagulation_rate.get_coagulation_loss_rate_continuous(
            r1k_s, c1k, k1k, algorithm_mode="optimized"
        ),
    )
    res_lc["workload"] = "loss_rate_continuous N=1000"
    rows_proc.append(res_lc)

    # 4b. Particle-resolved (low/high conc, binned & direct, up to N=10000)
    def compare_resolved(a_ref, a_opt):
        same_pop = np.array_equal(
            a_ref.particles.population, a_opt.particles.population
        )
        same_mass = np.array_equal(
            a_ref.particles.masses, a_opt.particles.masses
        )
        same_q = np.array_equal(a_ref.particles.charge, a_opt.particles.charge)
        n_ref = int(np.sum(a_ref.particles.population > 0))
        n_opt = int(np.sum(a_opt.particles.population > 0))
        return (
            f"exact={same_pop and same_mass and same_q} (N_rem={n_ref}/{n_opt})"
        )

    for label, n, vol, use_direct in (
        ("resolved binned N=1000 low-conc", 1000, 1e-8, False),
        ("resolved binned N=1000 high-conc", 1000, 1e-10, False),
        ("resolved binned N=10000 active", 10000, 1e-9, False),
        ("resolved direct N=1000 active", 1000, 1e-10, True),
        ("resolved direct N=5000 active", 5000, 5e-10, True),
    ):
        rn, mn, qn = make_population(n, "mixed")
        p_res = par.particles.ParticleData(
            masses=mn[None, :, None],
            population=np.ones((1, n), dtype=np.float64),
            charge=qn[None, :],
            density=np.array([1000.0]),
            volume=np.array([vol]),
            distribution_type="particle_resolved",
        )

        def run_pr(mode, p_init=p_res, direct=use_direct):
            s = ChargedCoagulationStrategy(
                "particle_resolved",
                CoulumbChahl2019KernelStrategy(),
                use_direct_kernel=direct,
            )
            s.random_generator = np.random.default_rng(123)
            a = par.Aerosol(
                particles=p_init.copy(),
                gas=gas.copy(),
                environment=env_std.copy(),
            )
            return Coagulation(s, algorithm_mode=mode).execute(a, time_step=1.0)

        res = measure_interleaved(
            lambda: run_pr("reference"),
            lambda: run_pr("optimized"),
            warmup=1,
            repeats=5,
            compare_fn=compare_resolved,
        )
        res["workload"] = f"{label} (chahl)"
        rows_proc.append(res)

    # 4c. Statistical coagulation (Brownian & Charged, active events)
    p_stat_src = par.particles.create_resolved_particle_data(
        masses=m1k[:200],
        density=1000.0,
        population=np.full(200, 10.0),
        charge=q1k[:200],
        volume=1e-10,
    )
    p_stat = par.particles.StatisticalParticleData.from_resolved(
        p_stat_src, species=("aerosol",), capacity=64, buffer_capacity=64
    )

    def compare_stat(a_ref, a_opt):
        n_ref = float(a_ref.particles.number_density[0])
        n_opt = float(a_opt.particles.number_density[0])
        rel = abs(n_opt - n_ref) / max(abs(n_ref), 1e-300)
        return f"n_rel={rel:.2e}"

    for s_label, strat_fn in (
        (
            "statistical cap=64 brownian active",
            lambda: BrownianCoagulationStrategy("particle_resolved"),
        ),
        (
            "statistical cap=64 chahl active",
            lambda: ChargedCoagulationStrategy(
                "particle_resolved", CoulumbChahl2019KernelStrategy()
            ),
        ),
    ):

        def run_stat(mode, mk_s=strat_fn):
            a = par.Aerosol(
                particles=p_stat.copy(),
                gas=gas.copy(),
                environment=env_std.copy(),
            )
            return Coagulation(
                mk_s(),
                algorithm_mode=mode,
                statistical_flank_intervals=1,
                statistical_max_events=500,
            ).execute(a, time_step=0.25)

        res = measure_interleaved(
            lambda: run_stat("reference"),
            lambda: run_stat("optimized"),
            warmup=1,
            repeats=5,
            compare_fn=compare_stat,
        )
        res["workload"] = s_label
        rows_proc.append(res)

    print_table("4. Complete Process & Sampling Workloads", rows_proc)
    results["tables"]["processes"] = rows_proc

    return results


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Benchmark native NumPy CPU coagulation modes."
    )
    parser.add_argument(
        "--include-n10k-matrix",
        action="store_true",
        help="Also benchmark dense N=10000 kernel matrices (high RAM).",
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Optional path to save JSON benchmark results.",
    )
    args = parser.parse_args()
    data = run_benchmarks(include_n10k_matrix=args.include_n10k_matrix)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        print(f"\nSaved JSON results to {args.json}")


if __name__ == "__main__":
    main()
