"""Bounded maximum-extent scaling sweep for a Linux CUDA workstation."""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic

from scripts.gpu_studies.coagulation_work_splits import (
    ACCOMMODATION,
    DT,
    NUMBER_DENSITY,
    ROOT_SEED,
)


def estimate(history, size, key, default):
    """Predict incremental bytes from the latest two measured footprints."""
    if not history:
        return default * size
    n, used = history[-1]["particles"], history[-1][key]
    slope = max(default / 16, used / n)
    if len(history) >= 2:
        prev = history[-2]
        slope = max(default / 16, (used - prev[key]) / (n - prev["particles"]))
    return math.ceil(used + max(0, size - n) * slope)


def next_size(history, config, quantum, multiple):
    """Clip geometric growth to the measured device headroom."""
    if not history:
        return quantum, ""
    last = history[-1]
    memory = last["memory"]
    capacity = memory["total_bytes"]
    ceiling = config["fraction"] * capacity
    if memory["observed_used_bytes"] >= ceiling - 0.015 * capacity:
        return 0, "within 1.5 percentage points of VRAM target"
    n = last["particles"]
    high = min(n * multiple // quantum, (2**31 - 1) // quantum)
    low = n // quantum
    while low < high:
        mid = (low + high + 1) // 2
        delta = estimate(history, mid * quantum, "device_delta_bytes", 512)
        # Reserve extra room on a large extrapolation; shrink the margin
        # as smaller increments approach the target measured on this board.
        headroom = (
            0.06 * max(0, delta - last["device_delta_bytes"]) + 0.005 * capacity
        )
        if memory["baseline_used_bytes"] + delta + headroom <= ceiling:
            low = mid
        else:
            high = mid - 1
    if low * quantum <= n:
        return 0, "next increment exceeds predicted VRAM headroom"
    return low * quantum, ""


def execute(config, timeout, folder):
    """Enforce the deadline outside the worker, including compilation."""
    output = folder / "result.json"
    output.unlink(missing_ok=True)
    start = monotonic()
    try:
        finished = subprocess.run(  # noqa: S603 -- fixed child module
            [
                sys.executable,
                "-m",
                "scripts.gpu_studies.extent_worker",
                json.dumps(config),
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
        )
    except subprocess.TimeoutExpired:
        return dict(stop="wall-time limit", elapsed_s=monotonic() - start)
    if finished.returncode:
        error = (finished.stderr or finished.stdout)[-2000:]
        if "CoagulationBudgetError" in error:
            return dict(stop="coagulation trial admission", error=error)
        if "out of memory" in error.lower() or "MemoryError" in error:
            return dict(stop="allocation failed", error=error)
        raise RuntimeError(error)
    result = json.loads(output.read_text())
    result["elapsed_s"] = monotonic() - start
    return result


def candidate(settings, config, rows, quantum, gpu_sizes, timeout):
    """Select a matched CPU shape or a memory- and time-admitted GPU shape."""
    if config["backend"] != "cuda":
        if len(rows) >= len(gpu_sizes):
            return 0, "all completed GPU sizes matched"
        size = gpu_sizes[len(rows)]
        if (
            settings.cpu_max_particles is not None
            and size > settings.cpu_max_particles
        ):
            return size, "CPU particle cap"
        return size, ""
    if not rows:
        return settings.slots_per_box * settings.start_boxes, ""
    size, reason = next_size(rows, config, quantum, settings.growth)
    if (
        reason
        or settings.layout != "slots"
        or config["workload"] == "condensation"
    ):
        return size, reason
    # Exact pair search grows quadratically in one physical box.
    last = rows[-1]
    per_trial = timeout / (settings.repetitions + 1)
    feasible = int(
        last["particles"]
        * math.sqrt(0.75 * per_trial / last["advance"]["median_s"])
    )
    if feasible <= last["particles"]:
        return size, "predicted pair-search time exceeds remaining budget"
    return min(size, feasible), ""


def track(settings, workload, backend, deadline, folder, gpu_sizes):
    """Advance one series, retaining all completed points and the stop cause."""
    rows = []
    layout = settings.layout
    quantum = settings.slots_per_box if layout == "boxes" else 1
    config = dict(
        fraction=settings.fraction,
        device=settings.device,
        repetitions=settings.repetitions,
        workload=workload,
        backend=backend,
    )
    reason = ""
    limit = {}
    while True:
        timeout = min(settings.point_seconds, deadline - monotonic())
        if timeout <= 0.1:
            reason = "series wall-time budget"
            break
        size, reason = candidate(
            settings, config, rows, quantum, gpu_sizes, timeout
        )
        if reason:
            limit = {"particles": size} if size else {}
            break
        boxes, slots = (
            (size // quantum, quantum) if layout == "boxes" else (1, size)
        )
        config.update(
            boxes=boxes,
            slots=slots,
            device_estimate=estimate(rows, size, "device_delta_bytes", 512),
            host_estimate=estimate(rows, size, "host_delta_bytes", 512),
        )
        print(f"{workload} {backend} {boxes} x {slots}", flush=True)
        point = execute(config, timeout, folder)
        if "stop" in point:
            reason = point.pop("stop")
            limit = dict(boxes=boxes, slots=slots, **point)
            break
        point.update(
            boxes=boxes,
            slots=slots,
            host_delta_bytes=max(
                0, point["rss_peak_bytes"] - point["rss_before_bytes"]
            ),
        )
        mem = point["memory"]
        point["device_delta_bytes"] = (
            max(
                mem["pool_peak_bytes"],
                mem["observed_used_bytes"] - mem["baseline_used_bytes"],
            )
            if mem
            else 0
        )
        rows.append(point)
        occupied = (
            f", {mem['observed_used_bytes'] / 2**30:.2f} GiB board occupied"
            if mem
            else ""
        )
        print(f"  {point['complete']['minimum_s']:.4f} s{occupied}", flush=True)
        if (
            mem
            and mem["observed_used_bytes"]
            > config["fraction"] * mem["total_bytes"]
        ):
            reason = "measured VRAM target exceeded"
            break
    print(f"  stopped: {reason}", flush=True)
    return dict(
        workload=workload,
        backend=backend,
        layout=layout,
        points=rows,
        stop=reason,
        stopped_candidate=limit,
    )


def main():
    """Run the selected workloads serially and save completed series."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", choices=["boxes", "slots"], default="boxes")
    parser.add_argument(
        "--workloads",
        nargs="+",
        choices=["condensation", "coagulation", "coupled"],
        default=["condensation", "coagulation", "coupled"],
    )
    parser.add_argument(
        "--slots-per-box",
        type=int,
        default=1024,
        help="Fixed slots per box, or starting slots for one-box growth",
    )
    parser.add_argument(
        "--start-boxes",
        type=int,
        default=1,
        help="Starting box count for batched scaling",
    )
    parser.add_argument(
        "--cpu-max-particles",
        type=int,
        help="Optional cap on total particles in matched CPU runs",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fraction", type=float, default=0.90)
    parser.add_argument(
        "--seconds", type=int, default=480, help="Total sweep deadline"
    )
    parser.add_argument(
        "--point-seconds",
        type=int,
        default=45,
        help="Wall limit for one worker",
    )
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--growth", type=int, default=8)
    args = parser.parse_args()
    if args.layout == "slots" and args.start_boxes != 1:
        parser.error("single-box scaling requires --start-boxes 1")
    if args.cpu_max_particles is not None and args.cpu_max_particles < 0:
        parser.error("--cpu-max-particles must be nonnegative")
    if (
        not 0 < args.fraction <= 0.95
        or args.growth < 2
        or min(
            args.start_boxes,
            args.slots_per_box,
            args.repetitions,
            args.point_seconds,
            args.seconds,
        )
        < 1
    ):
        parser.error(
            "require 0 < fraction <= 0.95, growth >= 2 and positive sizes/times"
        )
    started = monotonic()
    end = started + args.seconds
    report = dict(
        settings={**vars(args), "output": str(args.output)},
        python=platform.python_version(),
        platform=platform.platform(),
        openblas_num_threads=1,
        time_step_s=DT,
        root_seed=ROOT_SEED,
        number_density_m3=NUMBER_DENSITY,
        accommodation=ACCOMMODATION,
        series=[],
    )
    include_cpu = args.cpu_max_particles != 0
    remaining = (1 + int(include_cpu)) * len(args.workloads)
    with tempfile.TemporaryDirectory() as folder:
        for workload in args.workloads:
            sizes = []
            backends = ["cuda"]
            if include_cpu:
                backends.append(
                    "numpy" if workload == "condensation" else "warp_cpu"
                )
            for backend in backends:
                now = monotonic()
                deadline = now + (end - now) / remaining
                series = track(
                    args, workload, backend, deadline, Path(folder), sizes
                )
                sizes = [p["particles"] for p in series["points"]]
                report["series"].append(series)
                report["wall_s"] = monotonic() - started
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                remaining -= 1


if __name__ == "__main__":
    main()
