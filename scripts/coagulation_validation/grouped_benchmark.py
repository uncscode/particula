"""Fixed-state grouped full-pair benchmark. See grouped_benchmark.md."""

import argparse
import json
import platform
import subprocess
import tracemalloc
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from particula import AerosolBuilder
from particula.dynamics import Coagulation
from particula.dynamics.coagulation import statistical_coagulation as sc
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData, StatisticalParticleData
from scripts.coagulation_validation.kernel_matrix import (
    LAWS,
    gpu,
    routes,
    strategy,
)

CAP = 8
DT = 1.0
EVENTS = 32
PAIRS = 65536
SEED = 1729
MODES = ("reference", "optimized")
DIAMETERS = np.geomspace(5e-8, 5e-7, 65)
TAIL = 2e-7
RTOL = 2e-12


def fixture(slots, dense):
    """Fit wet, charged singleton cohorts and a second, empty parcel."""
    masses = np.zeros((2, slots, 3))
    masses[0] = np.geomspace(0.5, 5, slots)[:, None] * [1e-18, 2e-18, 1e-18]
    counts = np.zeros((2, slots))
    counts[0] = 128.25
    charges = np.zeros_like(counts)
    charges[0] = np.arange(slots) % 3 - 1
    volume = counts.sum() ** 2 * 1e-15 / (16 * (5 if dense else 0.1))
    source = ParticleData(
        masses=masses,
        population=counts,
        charge=charges,
        density=np.array([1400.0, 1800.0, 1000.0]),
        volume=np.array([volume, volume]),
        distribution_type="particle_resolved",
    )
    data = StatisticalParticleData.from_resolved(
        source,
        species=("carbon", "sulfate"),
        water_index=2,
        capacity=slots,
        buffer_capacity=EVENTS,
    )
    for i, box in enumerate(data.boxes):
        box.rng[:] = [SEED + i, 0]
    return data


def _numpy(data, route, mode):
    aerosol = (
        AerosolBuilder()
        .set_particles(data.copy())
        .set_gas(
            GasData(
                name=["vapor"],
                molar_mass=np.array([0.1]),
                concentration=np.zeros((2, 1)),
                partitioning=np.ones(1, bool),
            )
        )
        .set_environment(
            EnvironmentData(
                temperature=np.full(2, 290.0),
                pressure=np.full(2, 1e5),
                saturation_ratio=np.ones((2, 1)),
            )
        )
        .build()
    )
    process = Coagulation(
        strategy(route),
        algorithm_mode=mode,
        statistical_max_batch_size=CAP,
        statistical_max_events=EVENTS,
        statistical_max_pair_evaluations=PAIRS,
    )

    def rate():
        layout = sc.StatisticalCoagulationLayout.from_particles(data)
        return sc._get_pair_race(
            process.coagulation_strategy,
            layout.box_arrays(0),
            np.r_[data.density, 1000.0],
            290.0,
            1e5,
            data.volume[0],
            PAIRS,
            algorithm_mode=mode,
            max_batch_size=CAP,
        )[-1].sum()

    def advance():
        process.execute(aerosol, time_step=DT)

    return rate, advance, lambda: aerosol.particles, None


def _warp(data, route, mode, device):
    from particula.gpu.statistical_coagulation import WarpStatisticalCoagulation

    config = gpu.CoagulationMechanismConfig(
        mechanisms=tuple(k for k, v in LAWS.items() if v in route.terms),
        charged_model=route.fit,
        algorithm_mode=mode,
    )
    owner = WarpStatisticalCoagulation(
        data,
        device=device,
        algorithm_mode=mode,
        max_batch_size=CAP,
        max_events=EVENTS,
        max_pair_evaluations=PAIRS,
    )
    if owner.device != device:
        raise RuntimeError("unexpected Warp device")

    def rate():
        rates = owner.total_propensity(290.0, 1e5, mechanism_config=config)
        np.testing.assert_equal(rates[1], 0)
        return rates[0]

    def advance():
        owner.step(290.0, 1e5, DT, mechanism_config=config)

    return rate, advance, owner.to_cpu, (owner, config)


def _measure(call, sync):
    sync()
    start = perf_counter_ns()
    value = call()
    submitted = perf_counter_ns()
    sync()
    end = perf_counter_ns()
    return value, (end - start) / 1e6, (end - submitted) / 1e6


def observe(initial, result, events):
    """Validate extensive inventories and collect per-box replay evidence."""
    result.validate_representation()
    for name in (
        "species_mass_inventory",
        "water_mass_inventory",
        "charge_inventory",
    ):
        np.testing.assert_allclose(
            getattr(result, name),
            getattr(initial, name),
            rtol=RTOL,
            atol=1e-10 if name == "charge_inventory" else 0,
        )
    loss = initial.population.sum(1) - result.population.sum(1)
    for old, new in zip(initial.boxes, result.boxes, strict=True):
        np.testing.assert_equal(new.clock, old.clock + DT)
        np.testing.assert_equal(new.rng[0], old.rng[0])
    counters = [int(b.rng[1]) for b in result.boxes]
    np.testing.assert_equal(counters, [2 * events + 1, 0])
    np.testing.assert_equal(loss[1], 0)
    if loss[0] != events * CAP or np.any(result.population < 0):
        raise AssertionError("invalid grouped number loss")
    spectra = result.get_distributions(0, DIAMETERS, np.linspace(0, 1, 11))
    tail = result.get_distributions(0, [TAIL, 1.0], [1.0])
    return dict(
        events=events,
        counters=counters,
        loss=float(loss[0]),
        tail_number=float(np.diff(tail["number"])[0]),
        tail_kg=float(np.diff(tail["dry_mass"])[0]),
        **{k: v.tolist() for k, v in spectra.items()},
    )


def compare(expected, actual):
    """Require identical tickets and jumps, with bounded spectrum error."""
    errors = {}
    for key, value in expected.items():
        if key in ("events", "counters", "loss"):
            np.testing.assert_equal(actual[key], value)
        else:
            np.testing.assert_allclose(actual[key], value, rtol=RTOL, atol=0)
            errors[key] = float(np.max(np.abs(np.subtract(actual[key], value))))
    return errors


def trial(data, route, mode, backend, *, probe=False):
    """Reset outside the step timer and check every downloaded result."""
    if backend == "numpy":

        def sync():
            pass

        def setup():
            return _numpy(data, route, mode)
    else:
        import warp as wp

        wp.init()

        def sync():
            wp.synchronize_device(backend)

        def setup():
            return _warp(data, route, mode, backend)

    times = {}
    runner, times["setup"], _ = _measure(setup, sync)
    rate, advance, read, binding = runner
    owner, config = binding or (None, None)
    meta = {}
    if probe:
        value, times["initial_race"], _ = _measure(rate, sync)
        if not np.isfinite(value) or value <= 0:
            raise AssertionError("invalid initial event rate")
        meta["rate_s_inv"] = float(value)
        if owner is not None:
            meta["planned_workspace_bytes"] = owner.get_workspace_bytes(config)
            meta["ledger_bytes_each_way"] = (
                sum(
                    getattr(owner._state, k).size * size
                    for k, size in (
                        ("mass", 8),
                        ("count", 8),
                        ("charge", 8),
                        ("origin", 4),
                        ("subgroup", 4),
                    )
                )
                + owner.n_boxes * 8
            )
    _, times["step"], times["final_sync"] = _measure(advance, sync)
    result, times["restore"], _ = _measure(read, sync)
    times["total"] = times["setup"] + times["step"] + times["restore"]
    if owner is None:
        events = int(result.boxes[0].rng[1]) // 2
    else:
        events = int(owner.last_events[0])
        np.testing.assert_equal(owner.last_events[1], 0)
    return observe(data, result, events), times, meta


def _profile_numpy(data, route, mode, expected):
    """Profile logical pairs and host calls outside timing repetitions."""
    from contextlib import ExitStack

    from particula.dynamics.coagulation import statistical_kernel

    widths = []
    totals = {}

    def instrument(func, label):
        def measured(*args, **kwargs):
            start = perf_counter_ns()
            value = func(*args, **kwargs)
            totals[label] = (
                totals.get(label, 0.0) + (perf_counter_ns() - start) / 1e6
            )
            if label == "pair_extraction":
                widths.append(len(value[0]))
            return value

        return measured

    with ExitStack() as stack:
        for module, name, label in (
            (statistical_kernel, "get_statistical_kernel", "matrix"),
            (sc, "_pair_kernel_from_matrix", "pair_extraction"),
            (sc, "_get_pair_race_from_kernel", "hazards"),
            (sc, "_collide_cohorts_with_delta", "collision"),
            (sc._IncrementalPairCache, "create", "cache_build"),
            (sc._IncrementalPairCache, "update", "cache_update"),
        ):
            stack.enter_context(
                patch.object(
                    module, name, instrument(getattr(module, name), label)
                )
            )
        output, _, _ = trial(data, route, mode, "numpy")
    compare(expected, output)
    np.testing.assert_equal(len(widths), expected["events"] + 1)
    return {
        "logical_pair_evaluations": sum(widths),
        "pairs_per_race": widths,
        "host_calls_ms": totals,
    }


def _summary(samples):
    values = np.asarray(samples)
    return dict(
        median=float(np.median(values)),
        p10=float(np.percentile(values, 10)),
        p90=float(np.percentile(values, 90)),
    )


def benchmark(
    data, route, backend, repeats, expected=None, reference_rate=None
):
    """Qualify independent starts before reporting paired step ratios."""
    results = {}
    for mode in MODES:
        output, first, _ = trial(data, route, mode, backend)
        if expected is None:
            if backend != "numpy":
                raise ValueError("NumPy reference required")
            expected = output
        errors = compare(expected, output)
        replay, probe, meta = trial(data, route, mode, backend, probe=True)
        np.testing.assert_equal(replay, output)
        if reference_rate is None:
            reference_rate = meta["rate_s_inv"]
        np.testing.assert_allclose(
            meta["rate_s_inv"], reference_rate, rtol=RTOL, atol=0
        )
        tracemalloc.start()
        try:
            check, _, _ = trial(data, route, mode, backend)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        compare(expected, check)
        results[mode] = dict(
            **meta,
            first_call_ms=first,
            probe_ms=probe,
            traced_host_peak_bytes=peak,
            max_abs_error=errors,
            warm_ms=[],
        )
        if backend == "numpy":
            results[mode].update(_profile_numpy(data, route, mode, expected))

    ratios = []
    for index in range(repeats):
        for mode in MODES[:: 1 if index % 2 == 0 else -1]:
            output, times, _ = trial(data, route, mode, backend)
            compare(expected, output)
            results[mode]["warm_ms"].append(times)
        ref, opt = (results[m]["warm_ms"][-1]["step"] for m in MODES)
        ratios.append(ref / opt)
    for mode in MODES:
        runs = results[mode]["warm_ms"]
        results[mode]["summary_ms"] = {
            k: _summary([run[k] for run in runs]) for k in runs[0]
        }
    results["paired_step_ratio"] = _summary(ratios)
    return results, expected, reference_rate


def _load_warp(report):
    import warp as wp

    wp.init()

    from particula.gpu.kernels import (
        _statistical_coagulation,
        _statistical_coagulation_opt,
        _statistical_coagulation_v3,
    )

    report["warp"] = wp.__version__
    report["module_load_ms"] = {}
    for backend in ("cpu", "cuda:0"):
        device = wp.get_device(backend)
        if backend == "cuda:0" and not device.is_cuda:
            raise RuntimeError("physical CUDA required")
        report["devices"][backend] = device.name
        if device.is_cuda:
            report["cuda_driver"] = device.runtime.driver_version
            report["cuda_toolkit"] = device.runtime.toolkit_version
        loads = {}
        for module in (
            _statistical_coagulation,
            _statistical_coagulation_opt,
            _statistical_coagulation_v3,
        ):
            start = perf_counter_ns()
            # CPU launches use one thread. The default block size would
            # preload a different binary and charge loading to the first step.
            wp.load_module(
                module=module,
                device=device,
                block_dim=1 if device.is_cpu else 256,
            )
            wp.synchronize_device(device)
            loads[module.__name__] = (perf_counter_ns() - start) / 1e6
        report["module_load_ms"][backend] = loads


def main():
    """Write one JSON document only after all requested cases qualify."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--numpy-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("use at least three paired repetitions")
    devices = {"numpy": platform.processor() or platform.machine()}
    report = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            text=True,
        ).strip(),
        devices=devices,
        seed=SEED,
        cap=CAP,
        time_step_s=DT,
        max_events=EVENTS,
        max_pairs=PAIRS,
        diameters_m=DIAMETERS.tolist(),
        tail_above_m=TAIL,
        rtol=RTOL,
        cases=[],
    )
    if not args.numpy_only:
        _load_warp(report)
    selected = {
        r.name: r for r in routes() if r.name in ("Brownian", "hard_sphere")
    }
    for name in ("Brownian", "hard_sphere"):
        for dense in (False, True):
            for slots in (7, 257):
                data = fixture(slots, dense)
                case = dict(
                    route=name,
                    dense=dense,
                    slots=slots,
                    volume_m3=float(data.volume[0]),
                )
                expected = rate = None
                for backend in devices:
                    case[backend], expected, rate = benchmark(
                        data,
                        selected[name],
                        backend,
                        args.repeats,
                        expected,
                        rate,
                    )
                    if expected["events"] != (3 if dense else 0):
                        raise AssertionError("fixture missed target activity")
                case["reference_output"] = expected
                report["cases"].append(case)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
