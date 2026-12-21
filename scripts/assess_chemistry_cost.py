"""Measure closed gas chemistry on NumPy and resident CUDA.

Run python -m scripts.assess_chemistry_cost on a CUDA host. Each timed run
constructs and binds the state, prepares the owner, integrates, snapshots,
checkpoints and closes it. The independent references and comparison run
outside the timing window. Results include the range of per-box trial work.

For a bounded pilot use --pilot waccm3 --boxes 1 --output result.json in
a fresh process. This mode checks trajectories and restart before timing
preparation, steps, snapshots and checkpoints separately.
"""

import argparse
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from particula import Aerosol, ProcessRegistry
from particula.dynamics.chemistry.adapter import GasChemistryAdapter
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from scipy.integrate import solve_ivp
from scripts import chemistry_capacity as capacity
from scripts.assess_gas_chemistry import assess, benchmark
from scripts.assess_numerical_methods import cases
from scripts.gas_chemistry_checks import align

DURATION = 0.01
CUDA = "cuda:0"
SCRATCH_LIMIT = 8192


def ensemble(initial):
    """Make boxes with unequal initial molar inventories for variable work."""
    _, prototype = benchmark()
    n = len(initial)
    p = ParticleData(
        masses=np.full((n, 1, 1), 1e-18),
        concentration=np.ones((n, 1)),
        density=np.array([1000.0]),
        charge=np.zeros((n, 1)),
        volume=np.ones(n),
        distribution_type="particle_resolved",
    )
    gas = GasData(
        ["A", "B", "C"],
        np.full(3, 0.1),
        np.column_stack((initial, np.zeros((n, 2)))) * 0.1,
        np.zeros(3, bool),
    )
    state = Aerosol(
        particles=p,
        gas=gas,
        environment=EnvironmentData(
            temperature=np.full(n, 298.0),
            pressure=np.full(n, 101325.0),
            saturation_ratio=np.zeros((n, 3)),
        ),
    )
    return state, GasChemistry(
        prototype.mechanism.bind(gas),
        ChemistrySolver(method="ros3", rtol=1e-6, atol=1e-13),
    )


def measure(initial, device):
    """Time the full workflow and read checkpoint work counts."""
    start = perf_counter()
    state, process = ensemble(initial)
    if device == "numpy":
        owner = nullcontext(CPUSimulation(state, process, time_step=DURATION))
    else:
        registry = ProcessRegistry()
        registry.register(GasChemistry, GasChemistryAdapter())
        owner = process.prepare(
            state, device=device, time_step=DURATION, process_registry=registry
        )
    with owner as sim:
        if device == "numpy":
            sim.step(DURATION)
        else:
            sim.step()
        result = sim.snapshot().gas.concentration / 0.1
        checkpoint = sim.checkpoint()
    elapsed = perf_counter() - start
    work = None
    if device != "numpy":
        field = next(
            p for p in checkpoint.extension_state if p.role == "work_counts"
        )
        counts = np.frombuffer(field.data, dtype=field.dtype).reshape(
            field.shape
        )
        work = dict(
            zip(
                ("accepted", "rejected", "factorizations", "solves"),
                [[int(c.min()), int(c.max())] for c in counts.T],
                strict=True,
            )
        )
    return elapsed, result, work


def stiff_ensemble():
    """Compare to Radau and report warm median wall time."""
    rhs = next(c["rate"] for c in cases() if c["name"] == "robertson")
    rows = []
    for n in (1, 8, 32, 128):
        initial = np.geomspace(0.1, 2.0, n) if n > 1 else np.array([1.0])
        refs = []
        for amount in initial:
            sol = solve_ivp(
                rhs,
                (0, DURATION),
                [amount, 0.0, 0.0],
                method="Radau",
                rtol=1e-11,
                atol=[1e-14, 1e-17, 1e-14],
            )
            if not sol.success:
                raise RuntimeError(sol.message)
            refs.append(sol.y[:, -1])
        for device in ("numpy", "cuda:0"):
            times = []
            for repeat in range(4):
                elapsed, result, work = measure(initial, device)
                np.testing.assert_allclose(result, refs, rtol=2e-6, atol=1e-12)
                np.testing.assert_allclose(
                    result.sum(axis=1), initial, rtol=1e-12
                )
                if repeat:
                    times.append(elapsed)
            rows.append(
                {
                    "boxes": n,
                    "device": device,
                    "median_s": median(times),
                    "trials_per_box": work,
                }
            )
    print(json.dumps(rows, indent=2))


def scratch_bytes(case):
    """Check the adapter's exact boundary without allocating device arrays."""
    process = case.process
    n, channels = len(process.bound.indices), len(process.bound.orders)
    width = n if process.solver.method == "ros3" else 1
    size = len(case.initial) * (
        8 * (9 * n + channels + 2 * width**2) + 4 * width
    )
    if size > SCRATCH_LIMIT:
        raise ValueError("pilot scratch limit exceeded")
    GasChemistryAdapter(size).plan(process, case.state)
    try:
        GasChemistryAdapter(size - 1).plan(process, case.state)
    except ValueError as exc:
        if f"requires {size} scratch bytes" not in str(exc):
            raise
        return size
    raise RuntimeError("undersized workspace accepted")


def _memory(device):
    """Separate process pool peak from sampled whole-device use in bytes."""
    import warp as wp

    wp.synchronize_device(device)
    peak = wp.get_mempool_used_mem_high(device)
    used = device.total_memory - device.free_memory
    if peak > 16 * 1024**2 or used > 2 * 1024**3:
        raise MemoryError("pilot memory limit exceeded")
    return dict(pool_high=peak, device_used=used)


def _owner(case, device):
    if device == "numpy":
        return nullcontext(
            CPUSimulation(case.state, case.process, time_step=case.step)
        )
    registry = ProcessRegistry()
    registry.register(GasChemistry, GasChemistryAdapter(SCRATCH_LIMIT))
    return case.process.prepare(
        case.state,
        device=device,
        time_step=case.step,
        process_registry=registry,
    )


def _sample(case, backend, expected):
    """Time matched stages on a fresh owner and verify every downloaded lane."""
    import warp as wp

    cpu = backend == "numpy"
    durations: dict[str, float] = {}
    memory = []

    begin = perf_counter()

    def checked_time():
        now = perf_counter()
        if now - begin > 10:
            raise TimeoutError("pilot workflow exceeded 10 s")
        return now

    def finish(key, start):
        stop = checked_time()
        if not cpu:
            wp.synchronize_device(backend)
            stop = checked_time()
            memory.append(_memory(wp.get_device(backend)))
            checked_time()
        durations[key] = durations.get(key, 0.0) + (stop - start)

    def timed(key, action, *args):
        start = checked_time()
        result = action(*args)
        finish(key, start)
        return result

    # Install cleanup before any post-allocation check can fail.
    with _owner(case, backend) as owner:
        finish("prepare", begin)
        if not cpu and owner.device.native != CUDA:
            raise RuntimeError("expected CUDA owner")
        for i, stop in enumerate(expected["time_s"]):
            if cpu:
                timed("step", owner.step, stop)
            else:
                timed("step", owner.step)
            np.testing.assert_equal(
                owner.time if cpu else owner.current_time, stop
            )
            state = timed("snapshot", owner.snapshot)
            timed("checkpoint", owner.checkpoint)
            align(case, state)
            np.testing.assert_array_equal(
                state.gas.concentration, expected["kg_m3"][i]
            )
    total = checked_time() - begin
    return dict(
        seconds=durations,
        checked_workflow_s=total,
        memory_bytes=memory,
        box_steps_per_s=len(expected["time_s"])
        * len(case.initial)
        / durations["step"],
    )


def _load():
    """Isolate module compilation and loading from all warm samples."""
    import warp as wp
    from particula.dynamics.chemistry import device as kernels
    from particula.execution import extension_guards, prepared_guards

    device = wp.get_device(CUDA)
    if not wp.is_mempool_enabled(device):
        raise RuntimeError("CUDA pool accounting required")
    baseline = _memory(device)
    # Warp may allocate one byte while initializing an empty pool.
    if baseline["pool_high"] > 1:
        raise RuntimeError("run each pilot in a fresh process")
    start = perf_counter()
    for module in (kernels, extension_guards, prepared_guards):
        wp.load_module(module=module, device=device)
    wp.synchronize_device(device)
    load = perf_counter() - start
    loaded = _memory(device)
    return device, dict(
        device=device.name,
        warp=wp.__version__,
        module_load_s=load,
        baseline_bytes=baseline,
        loaded_bytes=loaded,
    )


def _verify(fixture, device):
    """Sample both live CUDA owners separately from the scientific record."""
    memory = []

    def check(stage):
        memory.append(dict(stage=stage, **_memory(device)))

    row = assess(
        fixture,
        adapter=GasChemistryAdapter(SCRATCH_LIMIT),
        device_check=check,
    )
    if fixture.name in capacity.LOCKS:
        for backend in ("numpy", CUDA):
            capacity.check_elements(fixture, row[backend])
    return row, memory


def pilot(name, boxes):
    """Qualify one fixed batch before comparing warm two-step costs."""
    if boxes not in capacity.BOXES or name not in (
        *capacity.LOCKS,
        "robertson",
    ):
        raise ValueError("unsupported pilot")
    device, result = _load()
    start = perf_counter()
    if name == "robertson":
        amounts = np.geomspace(0.1, 2, boxes) if boxes > 1 else np.ones(1)
        state, process = ensemble(amounts)
        fine = capacity.robertson(state, process, amounts)
    else:
        fine = capacity.network(name, boxes)
    case = replace(
        fine,
        step=2 * fine.step,
        expected={k: v[1::2] for k, v in fine.expected.items()},
    )
    scratch = scratch_bytes(case)
    setup = perf_counter() - start
    result.update(
        boxes=boxes,
        lock_sha256=capacity.LOCKS.get(name),
        scratch_bytes=scratch,
        inputs_and_references_s=setup,
    )
    for key, fixture in (("primary", case), ("refined", fine)):
        result[key], result[key + "_live_bytes"] = _verify(fixture, device)
        result[key + "_bytes"] = _memory(device)
    if result["refined_bytes"]["pool_high"] < scratch:
        raise RuntimeError("missing CUDA allocation evidence")
    for backend in ("numpy", CUDA):
        samples = [
            _sample(case, backend, result["primary"][backend]) for _ in range(3)
        ]
        rates = [s["box_steps_per_s"] for s in samples]
        result[backend] = dict(
            samples=samples,
            median_box_steps_per_s=median(rates),
            range_box_steps_per_s=[min(rates), max(rates)],
        )
    result["final_bytes"] = _memory(device)
    return result


def main():
    """Keep the original ensemble or run one isolated capacity measurement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", choices=(*capacity.LOCKS, "robertson"))
    parser.add_argument("--boxes", type=int, choices=capacity.BOXES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not any(vars(args).values()):
        stiff_ensemble()
    elif not all(vars(args).values()):
        parser.error("supply --pilot, --boxes and --output together")
    else:
        result = pilot(args.pilot, args.boxes)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
