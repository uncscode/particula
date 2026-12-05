"""Time matched NumPy and CUDA condensation or profile one warmed run."""

import argparse
import cProfile
import ctypes
import json
import os
import platform
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import fmean, median
from time import perf_counter_ns

import numpy as np
import particula as par
import warp as wp
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.execution.gpu_timing import time_gpu_configurations
from scipy.special import ndtr, ndtri

STEPS = 32
DURATION = 0.2
MODES = ("serial", "chunked")


def initial_state(slots, boxes):
    """Rebuild the truncated 140 nm lognormal water population in every box."""
    width = np.log(1.42)
    lo, hi = ndtr(np.log(np.array([40, 500]) / 140) / width)
    quantiles = lo + (hi - lo) * (np.arange(slots) + 0.5) / slots
    radius = 140e-9 * np.exp(width * ndtri(quantiles))
    mass = 4 * np.pi / 3 * 1000 * radius**3
    particles = par.particles.create_resolved_particle_data(
        masses=np.broadcast_to(mass[None, :, None], (boxes, slots, 1)),
        density=[1000.0],
        population=1.0,
        volume=slots / 1e9,
    )
    vapor = par.gas.WaterBuckStrategy()
    molar = 0.018015
    gas = par.gas.GasData(
        name=["H2O"],
        molar_mass=np.array([molar]),
        concentration=np.full(
            (boxes, 1), 1.018 * vapor.saturation_concentration(molar, 298.15)
        ),
        partitioning=np.array([True]),
    )
    env = par.gas.EnvironmentData(
        temperature=np.full(boxes, 298.15),
        pressure=np.full(boxes, 101325.0),
        saturation_ratio=np.full((boxes, 1), 1.018),
    )
    process = par.dynamics.MassCondensation(
        condensation_strategy=par.dynamics.CondensationLatentHeat(
            molar_mass=molar,
            diffusion_coefficient=2.4e-5,
            accommodation_coefficient=1.0,
            latent_heat=2.44e6,
            activity_strategy=par.particles.ActivityIdealMass(),
            surface_strategy=par.particles.SurfaceStrategyVolume(
                surface_tension=0.072, density=1000.0
            ),
            vapor_pressure_strategy=vapor,
            species_map=CondensationSpeciesMap(("H2O",), ((0, 0),)),
        )
    )
    return par.Aerosol(particles=particles, gas=gas, environment=env), process


@dataclass
class Observation:
    """Terminal box and particle outputs used for every parity check."""

    diameter_um: np.ndarray
    gas: np.ndarray
    wet_fraction: np.ndarray
    water_residual: np.ndarray
    population: np.ndarray


def run(slots, boxes, mode, device, profiler=None):
    """Run a fresh 0.2 s closed-box workload and observe its terminal state."""
    aerosol, process = initial_state(slots, boxes)
    initial = aerosol.particles.species_mass_density + aerosol.gas.concentration
    if mode == "cpu":
        for _ in range(4 * STEPS):
            aerosol = process.execute(aerosol, time_step=DURATION / (4 * STEPS))
    else:
        with process.prepare(
            aerosol,
            time_step=DURATION / STEPS,
            device=device,
            condensation_reduction=mode,
        ) as simulation:
            simulation.capture()
            simulation.synchronize()
            if profiler and profiler.cudaProfilerStart():
                raise RuntimeError("CUDA profiler start failed")
            simulation.run(STEPS)
            simulation.synchronize()
            if profiler and profiler.cudaProfilerStop():
                raise RuntimeError("CUDA profiler stop failed")
            aerosol = simulation.snapshot()
    particles = aerosol.particles
    diameter = 2e6 * np.cbrt(3 * particles.masses[..., 0] / (4 * np.pi * 1000))
    gas = aerosol.gas.concentration
    return Observation(
        diameter,
        gas,
        ndtr((diameter - 1.0) / 0.05).mean(axis=1),
        (particles.species_mass_density + gas) / initial - 1,
        particles.population,
    )


def measure(slots, boxes, args):
    """Validate and time both candidates at one fixed scientific workload."""
    reference = run(slots, boxes, "cpu", args.device)
    errors = {"max_diameter_error_um": 0.0, "max_relative_water_residual": 0.0}

    def validate(value):
        for actual, expected in (
            (value.diameter_um, reference.diameter_um),
            (value.gas, reference.gas),
            (value.wet_fraction, reference.wet_fraction),
        ):
            np.testing.assert_allclose(
                actual, expected, rtol=2e-7, atol=1e-15, equal_nan=False
            )
            if not np.all(np.isfinite(actual) & (actual >= 0)):
                raise ValueError("nonphysical terminal output")
        np.testing.assert_array_equal(value.population, reference.population)
        np.testing.assert_allclose(
            value.water_residual, 0, atol=1e-10, equal_nan=False
        )
        errors["max_diameter_error_um"] = max(
            errors["max_diameter_error_um"],
            float(np.max(abs(value.diameter_um - reference.diameter_um))),
        )
        errors["max_relative_water_residual"] = max(
            errors["max_relative_water_residual"],
            float(np.max(abs(value.water_residual))),
        )

    if args.trace:
        validate(run(slots, boxes, args.trace, args.device))
        validate(
            run(
                slots,
                boxes,
                args.trace,
                args.device,
                ctypes.CDLL("libcudart.so"),
            )
        )
        return None
    cases = {
        mode: partial(run, slots, boxes, mode, args.device) for mode in MODES
    }
    results = time_gpu_configurations(
        cases,
        validate=validate,
        device=args.device,
        repetitions=args.repetitions,
        seed=args.seed,
    )
    return dict(
        boxes=boxes,
        slots_per_box=slots,
        fastest=results[0].configuration,
        timings=[
            dict(
                mode=r.configuration,
                minimum_s=r.minimum_s,
                median_s=r.median_s,
                mean_s=r.mean_s,
                samples_s=r.samples_s,
            )
            for r in results
        ],
        **errors,
    )


def measure_cpu(args):
    """Time fresh NumPy workloads in shuffled rounds, excluding warm-up."""
    shapes = list(product(args.boxes, args.slots))
    samples = {shape: [] for shape in shapes}
    populations = {}
    order = Random(args.seed)  # noqa: S311 -- measurement order only
    for trial in range(args.repetitions + 1):
        order.shuffle(shapes)
        for boxes, slots in shapes:
            start = perf_counter_ns()
            result = run(slots, boxes, "cpu", "cpu")
            elapsed = (perf_counter_ns() - start) * 1e-9
            for values in (result.diameter_um, result.gas, result.wet_fraction):
                if not np.all(np.isfinite(values) & (values >= 0)):
                    raise ValueError("nonphysical NumPy output")
            # Fully evaporated slots can be empty at the terminal observation.
            if trial == 0:
                if not np.isin(result.population, (0, 1)).all():
                    raise ValueError("invalid resolved population")
                populations[boxes, slots] = result.population.copy()
            else:
                np.testing.assert_array_equal(
                    result.population, populations[boxes, slots]
                )
            np.testing.assert_allclose(
                result.water_residual, 0, atol=1e-10, equal_nan=False
            )
            del result
            if trial:
                samples[boxes, slots].append(elapsed)
    rows = []
    for (boxes, slots), times in samples.items():
        row = dict(
            boxes=boxes,
            slots=slots,
            samples_s=times,
            minimum_s=min(times),
            median_s=median(times),
            mean_s=fmean(times),
        )
        rows.append(row)
        print(f"{boxes} box(es), {slots} slots per box", flush=True)
        print_timing("NumPy", row)
    return dict(timer="perf_counter_ns", results=rows)


def print_timing(label, timing):
    """Display complete elapsed times in milliseconds."""
    print(
        f"  {label:7s}  min {1000 * timing['minimum_s']:.2f} ms"
        f"  median {1000 * timing['median_s']:.2f} ms"
        f"  mean {1000 * timing['mean_s']:.2f} ms",
        flush=True,
    )


def parse_args():
    """Select timing backends or one warmed CPU or CUDA profiling range."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--slots",
        type=int,
        nargs="+",
        default=[32, 256, 511, 512, 513, 640, 2048, 4095, 4096, 16384],
    )
    parser.add_argument("--boxes", type=int, nargs="+", default=[1, 8])
    parser.add_argument(
        "--backend",
        choices=("cpu", "cuda", "both"),
        default="cuda",
        help="Time native NumPy, prepared CUDA, or both (default: cuda)",
    )
    parser.add_argument(
        "--device", default="cuda:0", help="Device for CUDA runs"
    )
    parser.add_argument("--repetitions", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1828)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--trace",
        choices=MODES,
        help="Profile one warmed advance with cudaProfilerApi",
    )
    parser.add_argument(
        "--cpu-profile",
        type=Path,
        metavar="PATH",
        help="Write cProfile data for one warm NumPy run",
    )
    args = parser.parse_args()
    if min(args.slots + args.boxes + [args.repetitions]) < 1:
        parser.error("slots, boxes and repetitions must be positive")
    if len(set(args.slots)) != len(args.slots) or len(set(args.boxes)) != len(
        args.boxes
    ):
        parser.error("use distinct slot counts and box counts")
    if args.cpu_profile or args.trace:
        if len(args.slots) * len(args.boxes) != 1 or args.output:
            parser.error("profiling requires one shape and no timing --output")
        if args.cpu_profile and args.backend != "cpu":
            parser.error("--cpu-profile requires --backend cpu")
        if args.trace and args.backend != "cuda":
            parser.error("--trace requires --backend cuda")
    return args


def main():
    """Write a local timing report or collect one separate profile."""
    args = parse_args()
    if args.cpu_profile:
        case = (args.slots[0], args.boxes[0], "cpu", "cpu")
        run(*case)
        profile = cProfile.Profile()
        profile.runcall(run, *case)
        profile.dump_stats(str(args.cpu_profile))
        return
    from scripts.gpu_studies.worker import cpu_model, executable_hash

    report = dict(
        executable_sha256=executable_hash(),
        backend=args.backend,
        cpu=cpu_model(),
        platform=platform.platform(),
        openblas_num_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
        warp=wp.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        seed=args.seed,
        repetitions=args.repetitions,
        steps=STEPS,
        duration_s=DURATION,
        results=[],
    )
    if args.backend in ("both", "cuda"):
        if not wp.is_cuda_available():
            raise SystemExit(
                "CUDA unavailable. Use --backend cpu for NumPy timing."
            )
        target = wp.get_device(args.device)
        if not target.is_cuda:
            raise SystemExit("Select a CUDA device for GPU timing.")
        if args.trace:
            measure(args.slots[0], args.boxes[0], args)
            return
        report.update(
            cuda_driver=target.runtime.driver_version,
            cuda_toolkit=target.runtime.toolkit_version,
            gpu=target.name,
            device=target.alias,
        )
        for boxes, slots in product(args.boxes, args.slots):
            row = measure(slots, boxes, args)
            report["results"].append(row)
            print(f"{boxes} box(es), {slots} slots per box", flush=True)
            for timing in row["timings"]:
                print_timing(timing["mode"], timing)
    if args.backend in ("both", "cpu"):
        report["native_cpu_reference_timing"] = measure_cpu(args)
    if args.output:
        args.output.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
