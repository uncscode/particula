"""Collect one unscored smoke or replay the fixed dry cohort via collect.sh."""

import argparse
import hashlib
import json
import platform
import subprocess  # noqa: S404
import sys
from pathlib import Path

import dry_checks
import dry_score
import numpy as np
import time_paths
from dry_checks import CLOCKS, MEMBERS, fingerprint, require, resident_path

ROOT = Path(__file__).resolve().parents[2]
DEVICE = "cuda:0"
SCORE = "studies/sd-resident/dry_score.py"
REFERENCE = "studies/sd-g6/time_paths.py"
COLLECTORS = ("collect.sh", "dry_collect.py", "dry_checks.py")
INPUTS = {
    "particula": "0c72e5114e1800bd8ff2e5e6800774ab1f33205b",
    "studies/sd-g2": "809f38a24d44263195d5fc6bda9e61bff7a2b7d2",
    REFERENCE: "29977051998691c77ec97ec8a6997fea8fcd0f65",
    SCORE: "ea6be0a51cd1a291130be504e5d36070fe4efa23",
}


def _git(*args):
    return subprocess.check_output(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=ROOT,
        text=True,
    ).strip()


def _collector_objects():
    """Require committed, unchanged launcher and worker sources for replay."""
    paths = [f"studies/sd-resident/{name}" for name in COLLECTORS]
    require(
        not _git("status", "--porcelain", "-uall", "--", *paths),
        "modified or untracked replay collector",
    )
    objects = _git("rev-parse", *(f"HEAD:{path}" for path in paths))
    require(
        objects == _git("hash-object", "--no-filters", "--", *paths),
        "replay collector differs from HEAD",
    )
    return dict(zip(COLLECTORS, objects.splitlines(), strict=True))


def _sources(mode):
    """Pin the physical inputs independently of the collector revision."""
    require(
        Path(time_paths.__file__).resolve() == ROOT / REFERENCE
        and Path(dry_score.__file__).resolve() == ROOT / SCORE
        and Path(dry_checks.__file__).resolve()
        == Path(__file__).with_name("dry_checks.py").resolve(),
        "foreign study module",
    )
    objects = _git("rev-parse", *(f"HEAD:{name}" for name in INPUTS))
    require(
        objects.splitlines() == list(INPUTS.values())
        and not _git("status", "--porcelain", "-uall", "--", *INPUTS),
        "missing or modified pinned inputs",
    )
    for name, module in tuple(sys.modules.items()):
        if name == "particula" or name.startswith("particula."):
            require(
                Path(module.__file__)
                .resolve()
                .is_relative_to(ROOT / "particula"),
                f"foreign module {name}",
            )
    directory = Path(__file__).resolve().parent
    return dict(
        revision=_git("rev-parse", "HEAD"),
        inputs=INPUTS,
        collector_objects=_collector_objects() if mode == "replay" else None,
        collector_sha256={
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in COLLECTORS
        },
    )


def _check_device(device, requested):
    require(
        device == requested
        and device.is_cuda
        and device.ordinal == 0
        and device.name == "NVIDIA GeForce RTX 5060"
        and device.arch == 120,
        "wrong resident device",
    )


def _initialize():
    """Apply the frozen runtime guards, including kernel options and device."""
    time_paths.initialize("individual")
    details = time_paths.initialize(DEVICE)
    import particula
    import warp as wp
    from particula.gpu.kernels import _super_droplet_resident as kernel
    from warp._src.context import runtime

    core = runtime.core
    versions = core.wp_cuda_toolkit_version(), core.wp_cuda_driver_version()
    _check_device(kernel._device(), wp.get_device(DEVICE))
    require(
        sys.implementation.name == "cpython"
        and type(np.random.default_rng(0).bit_generator) is np.random.PCG64
        and particula.__version__ == "0.5.0"
        and versions == (12090, 13050),
        "unexpected runtime or device",
    )
    return dict(
        python=platform.python_version(),
        particula=particula.__version__,
        numpy=np.__version__,
        warp=wp.__version__,
        toolkit_driver=versions,
        device=DEVICE,
        gpu=details["gpu"],
        reference="CPU",
    )


def _design(mode):
    if mode == "smoke":
        return {
            (0, 0): range(24000000, 24000001),
            (1, 64): range(24000001, 24000009),
        }
    require(mode == "replay", "expected smoke or replay")
    return dry_score._cohorts(historical=False)


def _reference(path):
    values, jumps, _, _ = time_paths.individual(path)
    first, last = (row[0] for row in values)
    require(
        MEMBERS > first > last > 0
        and first == int(first)
        and jumps == MEMBERS - last >= 0.01 * MEMBERS
        and jumps >= 10,
        "invalid direct activity or event debit",
    )
    return values, dict(events=jumps)


def _backend():
    import warp as wp
    from particula.dynamics.coagulation.particle_resolved_step import (
        _brownian_resident_window as resident,
    )

    return wp, resident


def _batch(arm, ids):
    wp, resident = _backend()
    weight, passes = arm
    require(len(ids) == 8, "incomplete batch")
    boxes, masses = zip(*(time_paths.fresh(weight) for _ in ids), strict=True)
    before = [fingerprint(box) for box in boxes]
    runs = resident.run_resident_batch(
        boxes, box_ids=ids, time_step=40.0 / passes, algorithm_mode="optimized"
    )
    wp.synchronize_device(DEVICE)
    require(
        before == [fingerprint(box) for box in boxes], "caller input changed"
    )
    identity = resident._resident_identity(4096, "optimized")
    for path, run, mass, digest in zip(ids, runs, masses, before, strict=True):
        try:
            values, checks = resident_path(run, arm, path, mass, identity)
        except ValueError as error:
            raise ValueError(f"resident path {path}: {error}") from error
        yield values, dict(input_sha256=digest, snapshots=checks)


def _write(stream, **record):
    print(json.dumps(record, allow_nan=False), file=stream, flush=True)


def _collect(mode, audit):
    rows = []
    for arm, paths in _design(mode).items():
        size = 1 if arm == (0, 0) else 8
        for start in range(0, len(paths), size):
            ids = tuple(paths[start : start + size])
            _write(audit, attempt=ids, arm=arm)
            results = [_reference(ids[0])] if size == 1 else _batch(arm, ids)
            for path, (values, checks) in zip(ids, results, strict=True):
                x = np.asarray(values)
                dry_score.g2.fields(x[None], check_spread=False)
                row = dict(
                    arm=list(arm), id=path, times=list(CLOCKS), x=x.tolist()
                )
                _write(audit, observation=row, checks=checks)
                rows.append(json.dumps(row, allow_nan=False) + "\n")
    if mode == "replay":
        dry_score._samples(rows, historical=False)
    return "".join(rows).encode()


def collect(mode, directory):
    """Keep flushed attempts on failure. Only the launcher publishes output."""
    with (directory / "audit.jsonl").open("x", encoding="utf-8") as audit:
        try:
            sources = _sources(mode)
            _write(audit, mode=mode, sources=sources)
            _write(audit, runtime=_initialize())
            require(_sources(mode) == sources, "inputs changed during startup")
            journal = _collect(mode, audit)
            require(
                _sources(mode) == sources, "sources changed during collection"
            )
            with (directory / "pending").open("xb") as stream:
                stream.write(journal)
            require(
                (directory / "pending").read_bytes() == journal,
                "journal write failed",
            )
            digest = hashlib.sha256(journal).hexdigest()
            _write(audit, rows=journal.count(b"\n"), sha256=digest)
        except BaseException as error:
            _write(audit, error=repr(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "replay"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    collect(args.mode, args.directory)
