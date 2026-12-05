"""Time serial, warmed pulse-and-purge network fits and explicit array traffic.

Run from the checkout with python -m studies.experimental_design.chemistry_scaling.
The command runs Warp CPU followed by CUDA and emits compact JSON on stdout.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from importlib import import_module
from time import perf_counter

import numpy as np
import warp as wp

from particula.dynamics.chemistry.inference import fit_experiments
from particula.execution.chamber_fitting import ChamberFitExperiment


def benchmark():
    # The downloadable bundle stores the same maintained source at its root.
    module = (
        "example"
        if Path("example.py").is_file()
        else "docs.studies.examples.experimental-design.chemistry"
    )
    case = import_module(module)
    rows = []
    for device in ("cpu", "cuda:0"):
        settings = case.setup(device)
        readings = case.predict(case.PATHS[0], **settings)
        for n_experiments, n_starts in ((1, 1), (1, 2), (2, 2)):
            experiments = []
            for i in range(n_experiments):
                native = case.bind(case.PATHS[0], readings, settings)
                experiments.append(
                    ChamberFitExperiment(
                        native.replay, native.controls, (0, 1 + i)
                    )
                )
            starts = [
                [0.7] + [0.9] * n_experiments,
                [1.2] + [1.12] * n_experiments,
            ][:n_starts]
            bounds = [(0.25, 1.5)] + [(0.8, 1.2)] * n_experiments

            def traffic():
                return np.sum(
                    [
                        [
                            e.replay.traffic["host_to_device"],
                            e.replay.traffic["device_to_host"],
                        ]
                        for e in experiments
                    ],
                    axis=0,
                )

            bind_bytes = traffic()
            timings = []
            moved = []
            for repeat in range(4):
                before = traffic()
                wp.synchronize_device(device)
                begin = perf_counter()
                fitted = fit_experiments(
                    experiments, bounds, starts, max_iterations=160
                )
                wp.synchronize_device(device)
                elapsed = perf_counter() - begin
                if repeat:
                    timings.append(elapsed)
                    moved.append(traffic() - before)
            if not np.allclose(
                fitted.parameters,
                [case.TRUE_RATE] + [case.TRUE_GAIN] * n_experiments,
                rtol=1e-5,
            ):
                raise ValueError(
                    "Batch timing failed its parameter-recovery test"
                )
            i = int(np.argmin(timings))
            rows.append(
                dict(
                    device=device,
                    hardware=wp.get_device(device).name,
                    experiments=n_experiments,
                    starts=n_starts,
                    budget=160,
                    repeats=len(timings),
                    min_seconds=timings[i],
                    elapsed_s=timings,
                    setup_upload_bytes=int(bind_bytes[0]),
                    fit_upload_bytes=int(moved[i][0]),
                    fit_download_bytes=int(moved[i][1]),
                    evaluations=list(fitted.evaluations),
                )
            )
    modules = [
        case,
        import_module(__name__) if __name__ != "__main__" else None,
        *[
            import_module(name)
            for name in (
                "studies.experimental_design.chemistry_response",
                "particula.execution.chamber_observation",
                "particula.execution.chamber_fitting",
                "particula.execution.inverse_chemistry",
                "particula.execution._discovery_trajectory",
                "particula.dynamics.chemistry.inference",
            )
        ],
    ]
    paths = [Path(m.__file__) for m in modules if m is not None] + [
        Path(__file__)
    ]
    return {
        "recorded_utc": datetime.now(UTC).isoformat(),
        "warp": wp.__version__,
        "warmup_fits": 1,
        "timed_fits_per_cell": 3,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    result = json.dumps(benchmark(), indent=2) + "\n"
    if options.output:
        options.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")
