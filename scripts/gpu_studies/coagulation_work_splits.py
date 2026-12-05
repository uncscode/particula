"""Measure fixed-work Brownian and condensation–Brownian CUDA schedules."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import warp as wp
from particula.dynamics import BrownianCoagulationStrategy, Coagulation
from particula.execution.gpu_timing import tune_coagulation_work
from particula.gpu.kernels._coagulation_budget import pair_reduction_lanes
from scripts.gpu_studies.condensation_reductions import initial_state
from scripts.gpu_studies.worker import executable_hash

NUMBER_DENSITY = 5e14
ACCOMMODATION = 0.001
STEPS = 8
DT = 0.01
ROOT_SEED = 41
LANE_CAPS = (4096, 1024, 16384, 65536)


def measure(boxes, slots, coupled, device, repetitions):
    """Check reference collisions and per-box water, then time fresh owners."""
    aerosol, condensation = initial_state(slots, boxes)
    aerosol.particles.volume[:] = slots / NUMBER_DENSITY
    condensation.condensation_strategy.accommodation_coefficient = ACCOMMODATION
    coagulation = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    process = condensation | coagulation if coupled else coagulation
    water = aerosol.particles.species_mass_density + aerosol.gas.concentration
    accepted = np.zeros(boxes, dtype=np.int64)
    with process.prepare(
        aerosol, device=device, time_step=DT, root_seed=ROOT_SEED
    ) as sim:
        sim.capture()
        for _ in range(STEPS):
            sim.step()
            accepted += sim.coagulation_diagnostics()["accepted_collisions"]
        reference = sim.snapshot()
    if np.any(accepted == 0):
        raise RuntimeError(f"reference had no collisions in a box: {accepted}")
    gas_change = reference.gas.concentration - aerosol.gas.concentration
    if coupled and np.any(gas_change == 0):
        raise RuntimeError("coupled reference had no net vapor exchange")
    max_residual = 0.0

    def validate(result):
        nonlocal max_residual
        np.testing.assert_array_equal(
            result.particles.population, reference.particles.population
        )
        np.testing.assert_array_equal(
            result.particles.charge, reference.particles.charge
        )
        for actual, expected in (
            (result.particles.masses, reference.particles.masses),
            (result.gas.concentration, reference.gas.concentration),
        ):
            if not np.all(np.isfinite(actual) & (actual >= 0)):
                raise ArithmeticError("invalid final inventory")
            if coupled:
                np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=0)
            else:
                np.testing.assert_array_equal(actual, expected)
        inventory = (
            result.particles.species_mass_density + result.gas.concentration
        )
        residual = float(np.max(np.abs(inventory / water - 1)))
        if not np.isfinite(residual) or residual > 1e-12:
            raise ArithmeticError("closed-box water balance failed")
        max_residual = max(residual, max_residual)

    rankings = tune_coagulation_work(
        process,
        aerosol,
        time_step=DT,
        steps=STEPS,
        validate=validate,
        device=device,
        root_seed=ROOT_SEED,
        lane_caps=LANE_CAPS,
        repetitions=repetitions,
    )
    return dict(
        process="condensation_then_coagulation" if coupled else "coagulation",
        boxes=boxes,
        slots_per_box=slots,
        reference_accepted_by_box=accepted.tolist(),
        reference_gas_change_kg_m3=gas_change.ravel().tolist(),
        max_relative_water_residual=max_residual,
        timings=[
            dict(
                max_pair_lanes=r.coagulation_work_config.max_pair_lanes,
                actual_lanes=pair_reduction_lanes(
                    slots, r.coagulation_work_config.max_pair_lanes
                ),
                condensation_reduction=r.condensation_reduction,
                minimum_s=r.minimum_s,
                median_s=r.median_s,
                mean_s=r.mean_s,
                samples_s=r.samples_s,
            )
            for r in rankings
        ],
    )


def main():
    """Run the measured shape matrix on one CUDA device."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repetitions", type=int, default=32)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    device = wp.get_device(args.device)
    if not device.is_cuda:
        parser.error("select a CUDA device")
    report = dict(
        gpu=device.name,
        warp=wp.__version__,
        cuda_driver=device.runtime.driver_version,
        numpy=np.__version__,
        python=platform.python_version(),
        executable_sha256=executable_hash(),
        steps=STEPS,
        time_step_s=DT,
        number_density_m3=NUMBER_DENSITY,
        accommodation_coefficient=ACCOMMODATION,
        root_seed=ROOT_SEED,
        order_seed=1828,
        repetitions=args.repetitions,
        lane_caps=LANE_CAPS,
        results=[],
    )
    for boxes, slots in (
        (1, 256),
        (1, 512),
        (1, 2048),
        (1, 4096),
        (4, 1024),
        (4, 2048),
    ):
        for coupled in (False, True):
            row = measure(boxes, slots, coupled, args.device, args.repetitions)
            report["results"].append(row)
            print(
                row["process"],
                boxes,
                slots,
                row["reference_accepted_by_box"],
                [
                    (
                        t["max_pair_lanes"],
                        t["condensation_reduction"],
                        round(1000 * t["minimum_s"], 2),
                    )
                    for t in row["timings"]
                ],
                flush=True,
            )
    args.output.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
