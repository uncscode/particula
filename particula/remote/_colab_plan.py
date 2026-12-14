"""Bind a private Colab session, environment and spending terms offline."""

import re
from pathlib import Path

from particula.remote import _plan
from particula.remote._records import (
    VERSION,
    digest,
    directory,
    exact,
    fingerprint,
    name,
    read,
    require,
)

CLI_VERSION = "0.8.1"
BOOTSTRAP = Path(__file__).with_name("_colab_bootstrap.py")
TARGET = "colab"


def _check_extras(packages: dict[str, str]) -> None:
    """Accept unambiguous stable releases of both required L4 packages."""
    for package, minimum in (("warp_lang", (1, 11)), ("matplotlib", (3, 8))):
        version = packages.get(package, "")
        require(
            bool(
                re.fullmatch(
                    r"[0-9]+\.[0-9]+(?:\.[0-9]+)*(?:\.post[0-9]+)?", version
                )
            )
            and tuple(map(int, version.split(".")[:2])) >= minimum,
            f"Missing or unsupported {package} wheel",
            "environment",
        )


def _lock(profile: dict, wheels: Path) -> int:
    """Require a complete, flat wheelhouse with one version per package."""
    pins = profile["versions"]
    exact(pins, "python", "particula", "numpy", "scipy")
    require(
        all(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", v) for v in pins.values())
        and tuple(map(int, pins["python"].split("."))) >= (3, 12, 0)
        and pins["particula"] == _plan.pins()["particula"],
        "Expected Python 3.12+ and matching Particula release",
        "environment",
    )
    lock = profile["wheels"]
    require(
        isinstance(lock, dict) and 1 <= len(lock) <= 128,
        "Expected a wheel lock",
    )
    require(
        set(lock) == {p.name for p in directory(wheels).iterdir()},
        "Wheelhouse differs from lock",
    )
    packages: dict[str, str] = {}
    total = 0
    for filename, spec in lock.items():
        _plan._public(name(filename))
        parts = filename.split("-")
        require(
            filename.endswith(".whl")
            and len(parts) in (5, 6)
            and parts[0].lower() not in packages,
            "Expected unique wheels",
        )
        packages[parts[0].lower()] = parts[1]
        require(
            digest(fingerprint(wheels / filename)) == digest(spec),
            "Wheel changed",
            "input_changed",
        )
        total += spec["bytes"]
    require(
        total <= 1024**3
        and {"pyyaml", "typing_extensions"} <= packages.keys()
        and all(packages.get(k) == v for k, v in pins.items() if k != "python"),
        "Incomplete or oversized wheel lock",
        "environment",
    )
    if profile["device"] == "L4":
        _check_extras(packages)
    return total


def profile_terms(path: Path) -> dict:
    """Read explicit personal terms without invoking any provider tools."""
    profile = read(path)
    exact(
        profile,
        "schema_version",
        "owner_sha256",
        "paid_entitlement",
        "device",
        "versions",
        "wheels",
        "rate_per_hour",
        "budget_units",
        "duration_s",
        "deadline_unix",
        "export_s",
        "cleanup_s",
        "free_mib",
        "attach",
    )
    require(
        bool(re.fullmatch("[a-f0-9]{64}", profile["owner_sha256"]))
        and profile["paid_entitlement"] is True,
        "Confirm paid entitlement and owner fingerprint",
    )
    require(
        profile["device"] in ("CPU", "L4"), "Expected CPU or L4", "unsupported"
    )
    for key in (
        "duration_s",
        "deadline_unix",
        "export_s",
        "cleanup_s",
        "free_mib",
    ):
        require(
            type(profile[key]) is int and 0 < profile[key] <= 2**53,
            f"Invalid {key}",
        )
    for key in ("rate_per_hour", "budget_units"):
        require(
            type(profile[key]) in (float, int) and 0 < profile[key] <= 1e6,
            f"Invalid {key}",
        )
    require(
        profile["duration_s"] <= 86400
        and profile["cleanup_s"] >= 60
        and profile["export_s"] >= 60
        and profile["rate_per_hour"] * profile["duration_s"] / 3600
        <= profile["budget_units"],
        "Insufficient reserves or budget",
        "budget",
    )
    attach = profile["attach"]
    if attach is not None:
        exact(attach, "name", "endpoint")
        for value in attach.values():
            _plan._public(name(value))
    return profile


def plan(root: Path, job_path: Path, profile_path: Path, keep: bool) -> dict:
    """Resolve the same science as local Compute under remote approval terms."""
    profile = profile_terms(profile_path)
    require(
        type(keep) is bool and not (keep and profile["attach"]),
        "Only an owned runtime can be kept",
    )
    job = read(job_path)
    files = job_path.parent / "files"
    specs = _plan.bundle(job, files, root)
    if job["kind"] == "recipe":
        require(
            profile["device"] == "CPU",
            "CPU recipe requires a CPU target",
            "unsupported",
        )
        workload = _plan._recipe(job, files)
    else:
        workload = _plan._script(job, profile["versions"])
    require(
        job["resources"]["walltime_s"]
        + profile["export_s"]
        + profile["cleanup_s"]
        < profile["duration_s"],
        "Reserve setup, export and teardown time",
        "budget",
    )
    wheels = profile_path.parent / "wheels"
    _plan.check_store(root, wheels)
    total = _lock(profile, wheels)
    terms = {
        "schema_version": VERSION,
        "target": TARGET,
        "cli_version": CLI_VERSION,
        "identity": _plan.identity(root),
        "profile": profile,
        "job": job,
        "request_sha256": digest(job),
        "environment": {
            "versions": profile["versions"],
            "architecture": "x86_64",
            "system": "Linux",
            "bootstrap_sha256": fingerprint(BOOTSTRAP)["sha256"],
        },
        "staged_bytes": sum(s["bytes"] for s in specs) + total,
        "export": "<run_id>/attempts/<attempt>/work",
        "retention": "local until removed",
        "keep_session": keep,
        "cleanup": "operator"
        if profile["attach"]
        else "deadline"
        if keep
        else "after export",
        **workload,
    }
    return {**terms, "plan_sha256": digest(terms)}
