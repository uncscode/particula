"""Benchmark fixed-work CUDA condensation modes for Particula issue 1828."""

import argparse
import ctypes
import json
import platform
from dataclasses import dataclass
from functools import partial
from pathlib import Path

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


def main():
    """Run the selected CUDA comparison or isolated profiler range."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--slots",
        type=int,
        nargs="+",
        default=[32, 256, 511, 512, 513, 640, 2048, 4095, 4096, 16384],
    )
    parser.add_argument("--boxes", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repetitions", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1828)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--trace",
        choices=MODES,
        help="Profile one warmed advance with cudaProfilerApi",
    )
    args = parser.parse_args()
    if min(args.slots + args.boxes + [args.repetitions]) < 1:
        parser.error("slots, boxes and repetitions must be positive")
    if args.trace and len(args.slots) * len(args.boxes) != 1:
        parser.error("--trace requires one box count and one slot count")
    target = wp.get_device(args.device)
    if not target.is_cuda:
        parser.error("select a CUDA device")
    from scripts.gpu_studies.worker import executable_hash

    report = dict(
        executable_sha256=executable_hash(),
        cuda_driver=target.runtime.driver_version,
        cuda_toolkit=target.runtime.toolkit_version,
        gpu=target.name,
        device=target.alias,
        warp=wp.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        seed=args.seed,
        repetitions=args.repetitions,
        steps=STEPS,
        duration_s=DURATION,
        results=[],
    )
    for boxes in args.boxes:
        for slots in args.slots:
            row = measure(slots, boxes, args)
            if row:
                report["results"].append(row)
                print(f"{boxes} box(es), {slots} slots per box", flush=True)
                for t in row["timings"]:
                    print(
                        f"  {t['mode']:7s}  min {1000 * t['minimum_s']:.2f} ms"
                        f"  median {1000 * t['median_s']:.2f} ms"
                        f"  mean {1000 * t['mean_s']:.2f} ms",
                        flush=True,
                    )
    if args.output:
        args.output.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
