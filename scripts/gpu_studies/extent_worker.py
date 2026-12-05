"""Measure one particle layout in a fresh Linux process for the extent sweep."""

import json
import resource
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import numpy as np
import warp as wp
from particula.dynamics import BrownianCoagulationStrategy, Coagulation
from particula.gpu.kernels.coagulation import CoagulationWorkConfig
from scripts.gpu_studies.coagulation_work_splits import (
    ACCOMMODATION,
    DT,
    NUMBER_DENSITY,
    ROOT_SEED,
)
from scripts.gpu_studies.condensation_reductions import initial_state
from scripts.gpu_studies.worker import cpu_model, executable_hash


def available_ram():
    """Available Linux host memory in bytes."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Linux MemAvailable is required")


def peak_rss():
    """Peak resident host memory in bytes on Linux."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def timing(samples):
    """Summarize equal numbers of completed trials, excluding warm-up."""
    return dict(
        samples_s=samples,
        minimum_s=min(samples),
        median_s=median(samples),
        mean_s=fmean(samples),
    )


def build(workload, boxes, slots):
    """Hold droplet distribution, density and per-step physics fixed."""
    initial, condensation = initial_state(slots, boxes)
    initial.particles.volume[:] = slots / NUMBER_DENSITY
    condensation.condensation_strategy.accommodation_coefficient = ACCOMMODATION
    coagulation = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    if workload == "condensation":
        process = condensation
    elif workload == "coagulation":
        process = coagulation
    else:
        process = condensation | coagulation
    return initial, process


def check(initial_water, initial_gas, final):
    """Check closed water and finite nonnegative component inventories."""
    particles = final.particles
    gas = final.gas.concentration
    for field in (particles.masses, particles.population, gas):
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ArithmeticError("invalid terminal inventory")
    residual = float(
        np.max(
            np.abs((particles.species_mass_density + gas) / initial_water - 1)
        )
    )
    if residual > 1e-12:
        raise ArithmeticError(f"relative water residual {residual}")
    return dict(
        relative_water_residual=residual,
        occupied_slots=int(np.count_nonzero(particles.population)),
        max_abs_vapor_change_kg_m3=float(np.max(abs(gas - initial_gas))),
    )


def trial(config, target, observe):
    """Time one fresh complete run and the synchronized advance within it."""
    start = perf_counter()
    initial, process = build(
        config["workload"], config["boxes"], config["slots"]
    )
    # The NumPy integrator can mutate its argument.
    initial_gas = initial.gas.concentration.copy()
    water = initial.particles.species_mass_density + initial_gas
    if config["backend"] == "numpy":
        tick = perf_counter()
        final = initial
        for _ in range(4):
            final = process.execute(final, time_step=DT / 4)
        advance = perf_counter() - tick
    else:
        options = dict(
            root_seed=ROOT_SEED,
            condensation_reduction="chunked"
            if config["workload"] != "coagulation"
            else "auto",
            coagulation_work_config=CoagulationWorkConfig(max_pair_lanes=16384),
        )
        with process.prepare(
            initial, device=str(target), time_step=DT, **options
        ) as sim:
            if target.is_cuda:
                sim.capture()
            sim.synchronize()
            tick = perf_counter()
            sim.step()
            sim.synchronize()
            advance = perf_counter() - tick
            final = sim.snapshot()
            # Observe while device allocations are still live.
            observe()
    elapsed = perf_counter() - start
    science = check(water, initial_gas, final)
    if (
        config["workload"] != "coagulation"
        and science["max_abs_vapor_change_kg_m3"] == 0
    ):
        raise ArithmeticError("condensation did not exchange water")
    return elapsed, advance, science


def board_bytes(target):
    """Read board capacity by CUDA UUID even with CUDA_VISIBLE_DEVICES set."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        raise RuntimeError("physical VRAM measurement requires nvidia-smi")
    result = subprocess.check_output(  # noqa: S603 -- fixed query and device UUID
        [
            smi,
            "-i",
            target.uuid,
            "--query-gpu=memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    )
    return int(result.strip()) * 1024**2


@contextmanager
def sample_memory(observe):
    """Sample whole-device free memory throughout preparation and execution."""
    done = threading.Event()

    def poll():
        while not done.wait(0.05):
            observe()

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


class VramTargetExceededError(Exception):
    """Stop subsequent trials once a completed trial exceeds the VRAM target."""


def repeated_trials(config, target, observe, memory):
    """Discard warm-up, then require repeatable terminal diagnostics."""
    complete, advances = [], []
    with sample_memory(observe) if memory else nullcontext():
        for index in range(config["repetitions"] + 1):
            elapsed, advance, science = trial(config, target, observe)
            if (
                memory
                and memory["observed_used_bytes"]
                > config["fraction"] * memory["total_bytes"]
            ):
                raise VramTargetExceededError
            if index == 0:
                reference = science
            elif reference != science:
                raise ArithmeticError(
                    "repeated fresh runs changed terminal diagnostics"
                )
            if index:
                complete.append(elapsed)
                advances.append(advance)
    return complete, advances, reference


def measure(config):
    """Recheck live headroom before constructing any candidate arrays."""
    total = config["boxes"] * config["slots"]
    available = available_ram()
    if config["host_estimate"] > available * 0.7:
        return dict(stop="host RAM admission", available_ram_bytes=available)
    target = None
    memory = {}
    if config["backend"] != "numpy":
        target = wp.get_device(
            config["device"] if config["backend"] == "cuda" else "cpu"
        )
    if config["backend"] == "cuda":
        if not target.is_cuda or not target.is_mempool_enabled:
            raise RuntimeError(
                "CUDA with Warp memory pool accounting is required"
            )
        capacity = board_bytes(target)
        used = capacity - target.free_memory
        memory = dict(
            total_bytes=capacity,
            cuda_total_bytes=target.total_memory,
            baseline_used_bytes=used,
            observed_used_bytes=used,
        )
        if used + config["device_estimate"] > config["fraction"] * capacity:
            return dict(stop="live VRAM admission", **memory)

    def observe():
        if target is not None and target.is_cuda:
            occupied = memory["total_bytes"] - target.free_memory
            memory["observed_used_bytes"] = max(
                memory["observed_used_bytes"], occupied
            )

    rss_before = peak_rss()
    try:
        complete, advances, reference = repeated_trials(
            config, target, observe, memory
        )
    except VramTargetExceededError:
        return dict(stop="measured VRAM target exceeded", **memory)

    if memory:
        memory["pool_peak_bytes"] = wp.get_mempool_used_mem_high(target)
        memory["gpu"] = target.name
        memory["cuda_driver"] = target.runtime.driver_version
    return dict(
        particles=total,
        complete=timing(complete),
        advance=timing(advances),
        memory=memory,
        rss_before_bytes=rss_before,
        rss_peak_bytes=peak_rss(),
        science=reference,
        cpu=cpu_model(),
        warp=wp.__version__,
        source_sha256=executable_hash(),
    )


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(measure(json.loads(sys.argv[1]))))
