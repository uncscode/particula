"""Read-only environment diagnostics for the Particula command line."""

import importlib
import json
import platform
import sys
from contextlib import redirect_stdout
from importlib import metadata
from io import StringIO

import particula

# Use only currently published installation choices. An import is evidence of
# Python support, never of a working device, provider account or credentials.
_OPTIONAL = {
    "plot": ("matplotlib", "matplotlib", "particula[plot]"),
    "units": ("pint", "pint", "particula[data]"),
    "tables": ("polars", "polars", "particula[data]"),
    "aiomfac": ("particula_aiomfac", "particula-aiomfac", "particula[aiomfac]"),
    "thermo": ("thermo", "thermo", "thermo"),
    "ebas": ("netCDF4", "netCDF4", "particula[ebas]"),
    "hrrr": ("eccodes", "eccodes", "particula[hrrr]"),
    "terrain": ("rasterio", "rasterio", "particula[terrain]"),
    "auth": ("keyring", "keyring", "particula[auth]"),
    "warp": ("warp", "warp-lang", "warp-lang"),
}


def _version(distribution):
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _check(module, distribution, install):
    version = _version(distribution)
    try:
        # Keep third-party import banners out of machine-readable stdout.
        with redirect_stdout(StringIO()):
            imported = importlib.import_module(module)
        if module == "warp" and not hasattr(imported, "get_device"):
            raise ImportError("The imported warp module is not NVIDIA Warp")
    except Exception as exc:
        absent = (
            isinstance(exc, ModuleNotFoundError)
            and exc.name == module
            and version is None
        )
        return {
            "status": "missing" if absent else "broken",
            "version": version,
            "error": None if absent else f"{type(exc).__name__}: {exc}",
            "suggestion": (
                f'python -m pip install "{install}"'
                if absent
                else f"Check {distribution} with python -m pip check"
            ),
        }
    return {"status": "available", "version": version}


def report():
    """Inspect imports without initializing a GPU or installing."""
    installed = _version("particula")
    checks = {name: _check(*spec) for name, spec in _OPTIONAL.items()}
    problems = []
    if installed != particula.__version__:
        problems.append(
            "Source and distribution versions differ. Check the selected "
            "interpreter with python -m pip show particula."
        )
    return {
        "schema_version": 1,
        "executable": sys.executable,
        "python": platform.python_version(),
        "source": particula.__file__,
        "source_version": particula.__version__,
        "distribution_version": installed,
        "capabilities": checks,
        "cuda": "not_tested",
        "problems": problems,
    }


def run(*, as_json):
    """Return 1 for broken imports or inconsistent versions, 0 otherwise."""
    info = report()
    checks = info["capabilities"]
    if as_json:
        print(json.dumps(info, sort_keys=True))
    else:
        print(f"Python {info['python']} ({info['executable']})")
        print(f"Particula {info['source_version']} ({info['source']})")
        print(f"Distribution version: {info['distribution_version']}")
        for problem in info["problems"]:
            print(problem)
        for name, result in checks.items():
            detail = result.get("error") or result.get("version") or ""
            print(f"{name}: {result['status']} {detail}".rstrip())
            if "suggestion" in result:
                print(f"  {result['suggestion']}")
        print("CUDA execution was not tested.")
    broken = any(item["status"] == "broken" for item in checks.values())
    return int(bool(info["problems"]) or broken)
