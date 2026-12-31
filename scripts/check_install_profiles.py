"""Test the candidate wheel outside the checkout in fresh environments."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "docs/studies"
HELPER = ROOT / "plugins/particula-helper/scripts/doctor.py"


def run(*command, cwd, capture=False, timeout=None):
    """Run a local candidate check without inheriting checkout imports."""
    # Isolated Python ignores PYTHONUTF8. Keep scientific units readable on
    # Windows runners even when stdout is a pipe.
    if command[1:2] == ("-I",):
        command = (command[0], "-X", "utf8", *command[1:])
    result = subprocess.run(  # noqa: S603 - fixed tools and local test scripts
        command,
        env={
            **os.environ,
            "MPLBACKEND": "Agg",
            "PYTHONUTF8": "1",
            "PYTHONPATH": "",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        },
        cwd=cwd,
        check=True,
        timeout=timeout,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE if capture else None,
    )
    if capture:
        return json.loads(result.stdout)
    return None


def check_install(work, wheel, profiles):
    """Resolve every step against the candidate, including additive upgrades."""
    env = work / "env"
    venv.EnvBuilder().create(env)
    scripts = env / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    pip = [sys.executable, "-m", "pip", "--python", python, "--quiet"]
    constraint = work / "candidate.txt"
    constraint.write_text(f"particula @ {wheel.as_uri()}\n")
    for index, profile in enumerate(profiles):
        print(f"Checking {profile}", flush=True)
        if profile == "previous":
            run(
                *pip,
                "install",
                "particula[data,aiomfac]==0.4.1",
                "tqdm",
                cwd=work,
            )
            info = run(python, "-I", HELPER, cwd=work, capture=True)
            if info["supports_profiles"] or not info["starter_ready"]:
                raise RuntimeError("Legacy starter detection failed")
            run(*pip, "check", cwd=work)
            continue
        extra = "" if profile == "core" else f"[{profile}]"
        flags = (
            ["--force-reinstall"]
            if index and profiles[index - 1] == "previous"
            else []
        )
        run(
            *pip,
            "install",
            *flags,
            "-c",
            constraint,
            f"particula{extra} @ {wheel.as_uri()}",
            cwd=work,
        )
        run(*pip, "check", cwd=work)
        run(
            python,
            "-I",
            Path(__file__).resolve(),
            wheel,
            "--probe",
            profile,
            cwd=work,
        )
        for name, args in (
            ("particula", ("doctor", "--json")),
            ("particula", ("chem", "--help")),
            ("particula-docs", ("--json",)),
            ("particula-data", ("--help",)),
        ):
            run(
                scripts / (name + (".exe" if os.name == "nt" else "")),
                *args,
                cwd=work,
            )
        if profile in ("core", "gpu"):
            flags = ["--without-warp"] if profile == "core" else []
            run(
                python,
                "-I",
                ROOT / "scripts/check_cpu_install.py",
                work.parent / "comparison",
                *flags,
                cwd=work,
            )
        if profile == "full":
            # The environment has already passed the research-only checks.
            run(*pip, "install", "pytest", cwd=work)
            package = run(
                python,
                "-I",
                "-c",
                "import json,particula; print(json.dumps(particula.__file__))",
                cwd=work,
                capture=True,
            )
            tests = Path(package).parent / "data/sources/tests"
            run(
                python,
                "-I",
                "-m",
                "pytest",
                "-q",
                f"{tests / 'earthcare_test.py'}::test_regional_profiles",
                f"{tests / 'ebas_test.py'}"
                "::test_source_grid_flags_and_integral",
                f"{tests / 'hrrr_test.py'}::test_decode_and_replay",
                f"{tests / 'usgs_3dep_test.py'}"
                "::test_terrain_geometry_and_masks",
                cwd=work,
            )


def check_research():
    """Run local studies and check the instrument and model results."""
    import runpy

    import numpy as np
    import particula as par

    np.testing.assert_allclose(par.util.get_unit_conversion("cm", "m"), 0.01)
    report = runpy.run_path(str(STUDIES / "examples/measurement_import.py"))[
        "run_example"
    ]()
    np.testing.assert_allclose(
        report["spectrum"]["integral_cm3"], 2168.99816, rtol=1e-8
    )
    run(
        sys.executable,
        "-I",
        ROOT / "packages/particula-aiomfac/tools/public_probe.py",
        "--measure",
        cwd=Path.cwd(),
    )
    run(
        sys.executable,
        "-I",
        STUDIES / "tutorials/first_cpu_workflow.py",
        cwd=Path.cwd(),
    )
    from matplotlib.image import imread

    image = imread("first-cpu-results/growth.png")
    if image.size == 0 or np.ptp(image[..., :3]) == 0:
        raise ValueError("Empty tutorial figure")
    run(
        sys.executable,
        "-I",
        STUDIES / "literature/bai-limonene/reflected_energy.py",
        cwd=Path.cwd(),
    )


def _compute_failure(operation, stdout):
    """Report only the v1 diagnostic, never raw CLI output or run data."""
    try:
        reply = json.loads(stdout)
    except (TypeError, ValueError, RecursionError):
        reply = None
    detail = "invalid response"
    if (
        isinstance(reply, dict)
        and reply.get("schema_version") == "1"
        and reply.get("operation") == operation
        and reply.get("ok") is False
        and isinstance(error := reply.get("error"), dict)
        and isinstance(error.get("code"), str)
        and isinstance(error.get("message"), str)
    ):
        detail = f"{error['code']}: {error['message']}"
    return RuntimeError(f"Compute {operation} failed ({detail})")


def _extended_drive(path):
    """Keep one literal Windows drive prefix for native recovery checks."""
    prefix = "\\\\?\\"
    return Path(prefix + str(path).removeprefix(prefix))


def _check_store_case(store, ref):
    """Recover a completed run after changing only its store's spelling."""
    from particula.remote import _local

    # An intermediate name forces the on-disk case change on Windows.
    current = store.with_name(store.name.upper())
    store.rename(store.with_name("staging")).rename(current)
    same = store.exists() and store.samefile(current)
    if (
        _local._legacy_windows_store(
            {"endpoint": str(store)}, {"endpoint": str(current)}
        )
        != same
    ):
        raise RuntimeError("Incorrect Windows directory identity")

    for spelling in (current, _extended_drive(current)):
        _check_store_reference(spelling, ref, same)


def _check_store_reference(spelling, ref, same):
    """Check public lookup and status with the selected drive spelling."""
    from particula.remote import ComputeClient

    client = ComputeClient(spelling)
    ids = {key: ref[key] for key in ("run_id", "attempt")}
    lookup = client.request("lookup", submission_id=ref["submission_id"])
    status = client.request("status", **ids)
    for reply in (lookup, status):
        if same:
            if not reply["ok"] or any(
                reply["result"][key] != value for key, value in ids.items()
            ):
                raise RuntimeError(
                    "Changed Compute reference after case change"
                )
        elif reply["ok"] or reply["error"]["code"] != "identity":
            raise RuntimeError("Accepted a different case-sensitive store")
    if same and status["result"]["state"] != "succeeded":
        raise RuntimeError("Lost completed attempt after case change")


def _check_unicode_store(work):
    """Use the temp volume's directory identity as the Unicode case oracle."""
    from particula.remote import _local, _plan

    current = work / "ςRuns"
    recorded = work / "ΣRuns"
    current.mkdir()
    # A case-sensitive volume can hold both names as distinct directories.
    recorded.mkdir(exist_ok=True)
    same = recorded.samefile(current)
    for bound in (current, _extended_drive(current)):
        if (
            _local._legacy_windows_store(
                _plan.identity(recorded), _plan.identity(bound)
            )
            != same
        ):
            raise RuntimeError("Incorrect Windows Unicode directory identity")
    print(f"Windows Compute Unicode case check passed (samefile={same})")


def _check_short_store(work):
    """Exercise real DOS aliases when the temp volume creates them."""
    from particula.remote import _local, _plan

    target = work / "Compute Long Directory" / "Runs"
    target.mkdir(parents=True)
    short = _local._windows_short_path(str(target))
    if not short:
        raise RuntimeError("Could not query the Windows short path")
    alias = Path(short).parent.name
    if alias.lower() == target.parent.name.lower():
        print("Windows Compute 8.3 check skipped (no short alias)")
        return
    mixed = work / alias / target.name
    for prior, bound in (
        (mixed, target),
        (_extended_drive(mixed), _extended_drive(target)),
    ):
        if not prior.samefile(bound) or not _local._legacy_windows_store(
            _plan.identity(prior), _plan.identity(bound)
        ):
            raise RuntimeError("Lost the Windows short directory spelling")
    print("Windows Compute 8.3 recovery check passed")


def _check_junction_parent(link, store, ref):
    """Keep the same junction parent across Python patch versions."""
    from unittest.mock import patch

    from particula.remote import ComputeClient, _plan

    selected = link / ".." / store.name
    old = link.parent / "previous"
    (old / ref["run_id"] / "attempts").mkdir(parents=True)
    for mode in dict.fromkeys((_plan._ALLOW_MISSING, None)):
        with patch.object(_plan, "_ALLOW_MISSING", mode):
            if _plan.resolve_store(selected) != store.resolve(strict=True):
                raise RuntimeError("Lost Windows junction parent")
            _check_store_reference(selected, ref, True)
            try:
                ComputeClient(link / ".." / old.name)
            except _plan.AmbiguousStoreError:
                resolver = "native" if mode is not None else "fallback"
                print(f"Windows Compute {resolver} junction checks passed")
            else:
                raise RuntimeError("Bypassed a previous Windows store")


def _check_subst_store(store, ref):
    """Exercise a temporary SUBST only in an isolated hosted Windows job."""
    if (
        os.name != "nt"
        or os.environ.get("GITHUB_ACTIONS") != "true"
        or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted"
    ):
        return

    from particula.remote import _local, _plan

    subst = Path(os.environ["SystemRoot"]) / "System32/subst.exe"
    used = {path[:2].upper() for path in os.listdrives()}
    drive = next(d for d in ("R:", "S:", "T:", "U:", "V:") if d not in used)
    bound = store.resolve(strict=True)
    alias = Path(drive + "\\") / bound.name
    run(subst, drive, bound.parent, cwd=bound.parent, timeout=30)
    try:
        if not alias.samefile(bound) or not _local._legacy_windows_store(
            _plan.identity(alias),
            _plan.identity(bound),
            _local.configured_alias(alias, bound),
        ):
            raise RuntimeError("Lost the configured local SUBST drive")
        _check_store_reference(alias, ref, True)
    finally:
        run(subst, drive, "/D", cwd=bound.parent, timeout=30)
    if _local._dos_device(drive) is not None:
        raise RuntimeError("Temporary SUBST mapping still present")
    print("Windows Compute local SUBST recovery and cleanup passed")


def _check_windows_compute(work, store, ref):
    """Test native case recovery and junction rejection in the core wheel."""
    if os.name != "nt":
        return

    from particula.remote import _local, _plan
    from particula.remote._records import ComputeError, directory

    # Avoid introducing a second alias from a short TEMP directory name.
    work = work.resolve(strict=True)
    _check_unicode_store(work)
    _check_short_store(work)
    _check_subst_store(store, ref)
    target = work / ".artifacts" / "child"
    target.mkdir()
    link = work / "alias"
    cmd = Path(os.environ["SystemRoot"]) / "System32/cmd.exe"
    run(
        cmd,
        "/d",
        "/c",
        "mklink",
        "/J",
        "alias",
        r".artifacts\child",
        cwd=work,
        timeout=30,
    )
    if not link.is_junction() or not link.samefile(target):
        raise RuntimeError("Could not create Windows junction")
    if not _local._legacy_windows_store(
        _plan.identity(link.readlink()),
        _plan.identity(_plan.resolve_store(link)),
    ):
        raise RuntimeError("Lost the Windows junction target spelling")
    _check_junction_parent(link, store, ref)
    try:
        directory(link)
    except ComputeError:
        print("Windows Compute recovery and junction checks passed")
    else:
        raise RuntimeError("Compute accepted a junction")
    finally:
        link.rmdir()
    _check_store_case(store, ref)


def _check_provider(cli, work, fixtures, target):
    """Compare installed discovery with each offline provider fixture."""
    response = run(
        cli,
        "capabilities",
        "--target",
        target,
        cwd=work,
        capture=True,
        timeout=60,
    )
    expected = json.loads((fixtures / f"{target}.json").read_bytes())
    if response != expected["capabilities"]:
        raise RuntimeError(f"Unexpected installed {target} capabilities")


def check_compute(package, profile):
    """Check the installed CLI and run its reviewed fixture in core only."""
    name = "particula-compute" + (".exe" if os.name == "nt" else "")
    cli = Path(sys.executable).with_name(name)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        run(cli, "--help", cwd=work, timeout=60)

        def request(operation, *args):
            try:
                reply = run(
                    cli,
                    operation,
                    *args,
                    "--target",
                    "local",
                    cwd=work,
                    capture=True,
                    timeout=180,
                )
            except subprocess.CalledProcessError as exc:
                raise _compute_failure(operation, exc.stdout) from None
            except (ValueError, RecursionError):
                reply = None
            if (
                not isinstance(reply, dict)
                or reply.get("schema_version") != "1"
                or reply.get("operation") != operation
                or reply.get("ok") is not True
                or not isinstance(reply.get("result"), dict)
            ):
                raise RuntimeError(f"Invalid Compute {operation} response")
            return reply["result"]

        capabilities = request("capabilities")
        if (
            capabilities["target"] != "local"
            or capabilities["network_transfer"]
        ):
            raise RuntimeError("Expected offline local Compute")
        if profile != "core":
            return

        fixtures = package / "remote/tests/fixtures/v1"
        _check_provider(cli, work, fixtures, "colab")
        _check_provider(cli, work, fixtures, "ssh")
        responses = json.loads((fixtures / "responses.json").read_bytes())
        errors = json.loads((fixtures / "errors.json").read_bytes())
        if errors["unknown"]["result"]["state"] != "unknown":
            raise RuntimeError("Missing Compute recovery fixture")
        job = responses["plan"]["result"]["job"]
        job["environment"] = capabilities["script_environment"]
        files = work / "files"
        files.mkdir()
        source = (fixtures / "scale.py").read_text(encoding="utf-8")
        (files / "scale.py").write_bytes(source.encode("utf-8"))
        (files / "value.txt").write_bytes(b"4")
        (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
        plan = request("plan", "job.json")
        ref = request(
            "submit",
            "job.json",
            "--plan-sha256",
            plan["plan_sha256"],
            "--trust-script",
        )
        if ref["state"] != "succeeded":
            raise RuntimeError("Trusted Compute script failed")
        request("fetch", "--run-id", ref["run_id"], "--attempt", ref["attempt"])
        root = work / ".artifacts/remote-compute" / ref["run_id"]
        output = root / "copies" / ref["attempt"] / "result.txt"
        if output.read_bytes() != b"10.0":
            raise RuntimeError("Unexpected Compute output")
        _check_windows_compute(work, root.parent, ref)


def probe(wheel, profile):
    """Check wheel provenance, dependencies and numerical results."""
    from importlib import metadata, util

    import numpy as np
    import particula as par

    dist = metadata.distribution("particula")
    source = json.loads(dist.read_text("direct_url.json"))
    np.testing.assert_equal(source["url"], wheel.as_uri())
    np.testing.assert_equal(Path(par.__file__).is_relative_to(sys.prefix), True)
    info = run(
        sys.executable, "-I", HELPER, "--cpu-only", cwd=Path.cwd(), capture=True
    )
    np.testing.assert_equal(info["supports_profiles"], True)
    selected = set(profile.split(","))
    research = bool(selected & {"standard", "full"})
    expected = {
        "warp-lang": "gpu" in selected,
        "thermo": "thermo" in selected,
        "chemicals": "thermo" in selected,
        "pandas": "thermo" in selected,
        "particula-aiomfac": research,
        "pint": research,
        "matplotlib": research or "plot" in selected,
        "polars": research,
        "tqdm": research,
        "h5py": "full" in selected,
        "netCDF4": "full" in selected,
        "eccodes": "full" in selected,
        "rasterio": "full" in selected,
        "keyring": "full" in selected,
    }
    if selected & {"extra", "all"}:
        expected = {"thermo": True, "polars": True, "warp-lang": True}
    if "all" not in selected:
        for name in (
            "ipykernel",
            "nbclient",
            "nbconvert",
            "nbformat",
            "jupyterlab",
            "pytest",
            "ruff",
            "mypy",
            "build",
        ):
            expected[name] = False
    installed = {
        d.name.lower().replace("_", "-") for d in metadata.distributions()
    }
    for name, required in expected.items():
        module = "warp" if name == "warp-lang" else name.replace("-", "_")
        np.testing.assert_equal(
            name.lower() in installed, required, err_msg=name
        )
        np.testing.assert_equal(
            util.find_spec(module) is not None, required, err_msg=module
        )
    check_compute(Path(par.__file__).parent, profile)
    if profile == "core":
        from particula.recipes import (
            analysis_catalog,
            operation_catalog,
            simulation_schema,
            sweep_schema,
        )

        (histogram,) = analysis_catalog()
        np.testing.assert_equal(histogram["operation"], "size.histogram")
        np.testing.assert_equal(
            sweep_schema()["properties"]["kind"]["const"], "sweep"
        )
        schema = simulation_schema("coagulation.brownian")
        np.testing.assert_equal(
            schema["properties"]["schema_version"]["const"], "1"
        )
        operation, water = operation_catalog("cpu_native")
        np.testing.assert_equal(water["operation"], "condensation.isothermal")
        np.testing.assert_equal(operation["operation"], "coagulation.brownian")
    if research:
        check_research()
    if profile == "gpu,plot":
        from particula_docs import documentation_path

        run(
            sys.executable,
            "-I",
            documentation_path()
            / "studies/examples/thermodynamics/parcel-experiments"
            / "cluster_lofting.py",
            cwd=Path.cwd(),
            timeout=180,
        )
    if "thermo" in selected:
        water = par.util.get_chemical_stp_properties("water")
        np.testing.assert_allclose(water["molar_mass"], 0.01801528, rtol=1e-5)
        if research:
            # Installation guide example, combining Pint with property lookup.
            temp = par.util.get_unit_conversion(
                "degC", "K", np.array([20.0, 25.0])
            )
            pressure = par.util.get_chemical_vapor_pressure("water", temp)
            np.testing.assert_allclose(pressure, [2339, 3170], rtol=0.002)


def main():
    """Run a cross-platform smoke test or the extended Linux matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--probe", help=argparse.SUPPRESS)
    args = parser.parse_args()
    wheel = args.wheel.resolve(strict=True)
    if args.probe:
        probe(wheel, args.probe)
        return
    scenarios = [("gpu",), ("core",), ("standard",)]
    if args.extended:
        scenarios = [
            ("gpu", "gpu,plot"),
            ("core", "gpu"),
            ("standard", "standard,thermo"),
            ("standard,gpu",),
            ("full",),
            ("full,gpu",),
            ("thermo",),
            ("extra",),
            ("all",),
            ("previous", "standard,gpu"),
        ]
    with tempfile.TemporaryDirectory() as directory:
        # Only the CPU/GPU comparison files outlive a scenario. Keep upgrades
        # in the same environment, then reclaim it before the next install.
        for profiles in scenarios:
            with tempfile.TemporaryDirectory(dir=directory) as work:
                check_install(Path(work), wheel, profiles)
    print("Verified all requested installation profiles.")


if __name__ == "__main__":
    main()
