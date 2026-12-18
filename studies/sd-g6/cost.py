"""Measure or reduce the fixed G6b dry comparison outside CI."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from time_paths import ARMS, G2, ROOT, check_pair, schedule

HERE = Path(__file__).resolve().parent
TREE = "11af9bdeabb26a95dcfeb1dae0b117e74cc3cfc8"
# Only this recorded run predates worker failure receipts.
RECORDED_RUN = (
    "16ff152d685dca8245622e558b98382293dce49d49b341d7594b424aa6642ff8"
)
RECORDED_LAUNCHER = (
    "995369809817d3466a13cecd40e8108aa3b2c4c5b7007a2e19bc877ac4f125c8"
)
MODES = ("individual", "numpy", "cuda:0", "warm")
INPUTS = {
    "finite_box.py": (
        "1ed5a51c4c00a5a630ddfe723f3f3a2aa63334747735f530be16d7b6aad4ff34"
    ),
    "observables.py": (
        "5c97445d482b8c25e381ca1e8b1248b2837b71a28322880e7013bd661a19badf"
    ),
    "metrics.csv": (
        "2e0de7c4ad058dbf491076fee32b74fb1f5b74eb59f47608a838428fc8ba2ec9"
    ),
}


def sources():
    """Bind the worker and analysis to the frozen inputs."""

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    if {name: sha(G2 / name) for name in INPUTS} != INPUTS:
        raise ValueError("changed G2 inputs")
    return {
        name: sha(HERE / name)
        for name in ("time_paths.py", "cost.py", "timing.md")
    }


def host():
    """Check the complete tracked package before launching any paths."""

    def read(*cmd):
        # Fixed git and nvidia-smi queries below. No shell.
        return subprocess.check_output(  # noqa: S603
            cmd, cwd=ROOT, text=True
        ).strip()

    tree = read("git", "rev-parse", "HEAD:particula")
    if tree != TREE or read(
        "git",
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        "particula",
    ):
        raise RuntimeError("use the clean G7 package")
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    return dict(
        package=tree,
        sources=sources(),
        python=platform.python_version(),
        os=platform.freedesktop_os_release()["PRETTY_NAME"],
        kernel=platform.release(),
        cpu=cpu,
        driver=read(
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ),
    )


def file_for(folder, mode):
    """Use one journal per worker."""
    return folder / (mode.replace(":0", "") + ".jsonl")


def check_runtime(mode, header, footer):
    """Check the pinned stack and require a complete resource record."""
    if (
        header["mode"] != mode
        or header["numpy"] != "2.3.4"
        or not footer["peak_rss_kib"] > 0
        or not 0 < header["imports_s"] < math.inf
        or not 0 < header["init_s"] < math.inf
    ):
        raise ValueError("invalid run")
    if mode in ("cuda:0", "warm") and (
        header["warp"] != "1.11.1"
        or header["gpu"] != "NVIDIA GeForce RTX 5060"
        or header["free_bytes"] <= 2 * 514 * 2**20
    ):
        raise ValueError("invalid device")


def read_run(folder, mode):
    """Reject missing paths, reordered IDs, invalid numbers or mismatches."""
    header, *rows, footer = [
        json.loads(line)
        for line in file_for(folder, mode).read_text().splitlines()
    ]
    check_runtime(mode, header, footer)
    for row, key in zip(rows, schedule(mode), strict=True):
        method = key[1]
        if (
            (row["index"], row["method"], row["weight"], row["passes"]) != key
            or not 0 < row["seconds"] < math.inf
            or not 10 <= row["events"] <= row["loss"] < 8192
            or row["loss"] < 81.92
            or len(bytes.fromhex(row["observations"])) != 32
        ):
            raise ValueError("invalid path")
        if method == "individual":
            if row["trajectory"] is not None or row["events"] != row["loss"]:
                raise ValueError("invalid reference")
        elif len(bytes.fromhex(row["trajectory"])) != 32:
            raise ValueError("invalid window")
    if mode == "warm":
        for offset in range(0, len(rows), len(ARMS)):
            windows = [
                r for r in rows[offset : offset + len(ARMS)] if r["weight"]
            ]
            for a, b in zip(windows[::2], windows[1::2], strict=True):
                check_pair(a, b)
    return rows


def run(folder):
    """Run four isolated processes, preserving failures and partial journals."""
    info = host()
    folder.mkdir()
    start = perf_counter()
    with (folder / "run.jsonl").open("x") as log:
        print(json.dumps(info), file=log, flush=True)
        for mode in MODES:
            with tempfile.TemporaryDirectory() as cache:
                env = dict(
                    os.environ,
                    PYTHONPATH=f"{ROOT}:{G2}",
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    WARP_CACHE_PATH=cache,
                    CUDA_CACHE_DISABLE="1",
                )
                begin = perf_counter()
                try:
                    # This interpreter and the adjacent worker, no shell.
                    subprocess.run(  # noqa: S603
                        [
                            sys.executable,
                            "-B",
                            "-Werror",
                            HERE / "time_paths.py",
                            mode,
                            file_for(folder, mode),
                        ],
                        cwd=ROOT,
                        check=True,
                        stdout=sys.stderr,
                        env=env,
                    )
                    elapsed = perf_counter() - begin
                    rows = read_run(folder, mode)
                    if mode == "cuda:0":
                        check_pair(read_run(folder, "numpy")[0], rows[0])
                except BaseException as error:
                    end = perf_counter()
                    failure = dict(
                        failed=True,
                        mode=mode,
                        error=type(error).__name__,
                        returncode=getattr(error, "returncode", None),
                        process_s=end - begin,
                        total_s=end - start,
                    )
                    print(json.dumps(failure), file=log, flush=True)
                    raise
                print(
                    json.dumps(dict(mode=mode, process_s=elapsed)),
                    file=log,
                    flush=True,
                )
        print(json.dumps(dict(total_s=perf_counter() - start)), file=log)


def reduce_cost(folder):
    """Reduce exactly six repeats per arm using historical number scatter."""
    journal = (folder / "run.jsonl").read_bytes()
    info, *jobs, final = [json.loads(line) for line in journal.splitlines()]
    if final.get("failed") or len(jobs) != len(MODES):
        raise ValueError("incomplete or failed run")
    expected = sources()
    if hashlib.sha256(journal).hexdigest() == RECORDED_RUN:
        expected["cost.py"] = RECORDED_LAUNCHER
    if (
        info["sources"] != expected
        or info["package"] != TREE
        or info["python"] != "3.12.12"
    ):
        raise ValueError("unrecognized sources")
    runs = {}
    for mode, job in zip(MODES, jobs, strict=True):
        rows = read_run(folder, mode)
        if (
            job["mode"] != mode
            or not sum(r["seconds"] for r in rows) < job["process_s"] < math.inf
        ):
            raise ValueError("invalid process duration")
        runs[mode] = rows
    if not sum(job["process_s"] for job in jobs) <= final["total_s"] < math.inf:
        raise ValueError("invalid run duration")
    check_pair(runs["numpy"][0], runs["cuda:0"][0])
    with (G2 / "metrics.csv").open() as stream:
        se = {
            (int(row["weight"]), int(row["passes"])): float(row["se"])
            for row in csv.DictReader(stream)
            if row["t_s"] == "40" and row["field"] == "number"
        }
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "method",
            "weight",
            "passes",
            "min_s",
            "median_s",
            "max_s",
            "sum_s",
            "paths",
            "estimate_s",
        ]
    )
    for method, w, p in ARMS:
        times = [
            r["seconds"]
            for r in runs["warm"]
            if r["index"] >= 1100
            and (r["method"], r["weight"], r["passes"]) == (method, w, p)
        ]
        if len(times) != 6:
            raise ValueError("incomplete repeats")
        paths = math.ceil((256 if w else 1024) * (se[w, p] / 2) ** 2)
        median = statistics.median(times)
        writer.writerow(
            [
                method,
                w,
                p,
                min(times),
                median,
                max(times),
                sum(times),
                paths,
                paths * median,
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.measure:
        run(args.directory.resolve())
    reduce_cost(args.directory)
