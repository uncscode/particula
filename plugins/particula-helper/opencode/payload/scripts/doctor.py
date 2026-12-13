#!/usr/bin/env python3
"""Inspect the selected Python environment without installing anything.

The default check does not initialize a GPU. Use --preinstall to inspect
driver visibility or --verify-cuda to execute a synchronized device reduction.
"""

import argparse
import ctypes
import importlib
import json
import platform
import sys
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError, metadata, version


def driver_visibility():
    """Check the NVIDIA driver in this process, respecting device masks."""
    try:
        driver = ctypes.CDLL(
            "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        )
        count = ctypes.c_int()
        status = driver.cuInit(0) or driver.cuDeviceGetCount(
            ctypes.byref(count)
        )
    except (OSError, AttributeError) as exc:
        return {"status": "unknown", "detail": str(exc)}
    if status == 100 or (status == 0 and not count.value):
        return {"status": "not_visible", "count": 0}
    if status:
        return {"status": "unknown", "driver_error": status}
    return {"status": "visible", "count": count.value}


def verify_cuda():
    """Run only on CUDA and verify the exact reduction after synchronization."""
    import warp as wp

    device = wp.get_device("cuda:0")
    if not device.is_cuda:
        raise RuntimeError("A CUDA device is required")
    values = wp.ones(256, dtype=wp.float32, device=device)
    total = wp.utils.array_sum(values)
    wp.synchronize_device(device)
    if total != 256:
        raise RuntimeError(f"Unexpected CUDA sum {total}")
    return {"status": "verified", "device": device.name, "sum": float(total)}


def selection(driver, cuda, *, cpu_only):
    """Recommend a candidate profile for a fresh install, never change it."""
    if cuda["status"] == "failed":
        return None
    if cpu_only:
        return "standard"
    if cuda["status"] == "verified" or driver["status"] == "visible":
        return "standard,gpu"
    return "standard"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preinstall",
        action="store_true",
        help="check driver visibility before a fresh install",
    )
    mode.add_argument(
        "--verify-cuda",
        action="store_true",
        help="run a synchronized Warp CUDA test",
    )
    mode.add_argument(
        "--cpu-only",
        action="store_true",
        help="skip device checks even for a fresh install",
    )
    args = parser.parse_args(argv)
    report = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "packages": {},
        "api": {},
    }
    for name in ("particula", "numpy", "matplotlib", "scipy", "warp-lang"):
        try:
            report["packages"][name] = version(name)
        except PackageNotFoundError:
            report["packages"][name] = None
    # Source checkouts and released builds can share a version during staging.
    extras = []
    if report["packages"]["particula"]:
        extras = metadata("particula").get_all("Provides-Extra", [])
    report["profile_extras"] = sorted(extras)
    report["supports_profiles"] = {"standard", "gpu", "thermo", "full"}.issubset(
        extras
    )
    try:
        par = importlib.import_module("particula")
        report["particula_source"] = str(par.__file__)
        report["particula_source_version"] = getattr(par, "__version__", None)
        for name in (
            "Aerosol",
            "gas.GasData",
            "gas.EnvironmentData",
            "particles.create_particle_data_from_radii",
            "particles.ActivityIdealMass",
            "particles.SurfaceStrategyVolume",
            "dynamics.MassCondensation",
            "dynamics.CondensationIsothermal",
            "dynamics.BrownianCoagulationStrategy",
            "dynamics.Coagulation",
        ):
            obj = par
            for part in name.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            report["api"][name] = obj is not None
        mapping = importlib.import_module(
            "particula.dynamics.condensation.species_mapping"
        )
        report["api"]["CondensationSpeciesMap"] = hasattr(
            mapping, "CondensationSpeciesMap"
        )
    except Exception as exc:
        report["import_error"] = f"{type(exc).__name__}: {exc}"
    report["starter_ready"] = (
        "import_error" not in report
        and bool(report["api"])
        and all(report["api"].values())
        and all(
            report["packages"][p] for p in ("particula", "numpy", "matplotlib")
        )
    )
    report["driver"] = {"status": "not_tested"}
    report["cuda"] = {"status": "not_tested"}
    if args.preinstall or args.verify_cuda:
        report["driver"] = driver_visibility()
    if args.verify_cuda:
        try:
            with redirect_stdout(sys.stderr):
                report["cuda"] = verify_cuda()
        except Exception as exc:
            report["cuda"] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
    report["gpu_tested"] = args.verify_cuda
    if args.preinstall or args.cpu_only or args.verify_cuda:
        report["candidate_profile"] = selection(
            report["driver"], report["cuda"], cpu_only=args.cpu_only
        )
    print(json.dumps(report, indent=2))
    if args.verify_cuda:
        return 0 if report["cuda"]["status"] == "verified" else 1
    if args.preinstall or args.cpu_only:
        return 0
    return 0 if report["starter_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
