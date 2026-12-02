"""Run native CASS tracers separately for each initially occupied column."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def run_tag(args):
    """Launch one independent two-rank native tracer with its own inputs."""
    root, col, seed_file = args
    name = f"column-{col:02d}"
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(Path(__file__).with_name("run_case.py")),
            "dp",
            "plane",
            str(root / name),
            "--exchange",
            str(root / f"state-{name}"),
            "--steps",
            "31",
            "--rate",
            "0",
            "--pulse",
            "--transport-probes",
            "--grid-mean-cloud",
            "--split-reference",
            str(seed_file),
        ],
        check=True,
    )
    return name


def main():
    """Split the original release by column, preserving its layers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    tasks = []
    with np.load(args.release) as f:
        air = f["air"]
        cells = f["cells"]
        origins = cells // air.shape[-1]
        for col in np.unique(origins):
            mask = origins == col
            path = root / f"release-{col:02d}.npz"
            np.savez(
                path,
                air=air,
                timestamp=f["timestamp"],
                gain=f["gain"],
                gas_in=f["gas_in"],
                cells=cells[mask],
                count=f["count"][mask],
                mass=f["mass"][mask],
            )
            tasks.append((root, col, path))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(run_tag, tasks):
            print(name, flush=True)


if __name__ == "__main__":
    main()
