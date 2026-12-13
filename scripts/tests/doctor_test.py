"""CLI and standalone Helper diagnostics without a real driver or network."""

import importlib.util
import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace

import particula
import pytest
from particula import _doctor
from particula.dynamics.chemistry.catalog.cli import main


@pytest.fixture
def helper():
    """Load the canonical standalone script as an independent module."""
    path = (
        Path(__file__).resolve().parents[2]
        / "plugins/particula-helper/scripts/doctor.py"
    )
    spec = importlib.util.spec_from_file_location("helper_doctor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def missing(name):
    """Simulate a missing top-level module."""
    raise ModuleNotFoundError(name, name=name)


def test_missing_optional_is_valid(monkeypatch, capsys):
    """A core install needs no optional imports or CUDA runtime."""
    monkeypatch.setattr(
        _doctor,
        "_version",
        lambda n: particula.__version__ if n == "particula" else None,
    )
    monkeypatch.setattr(
        _doctor, "importlib", SimpleNamespace(import_module=missing)
    )
    assert main(["doctor", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == 1
    assert report["source"] == particula.__file__
    assert report["distribution_version"] == particula.__version__
    assert report["cuda"] == "not_tested"
    checks = report["capabilities"]
    assert all(item["status"] == "missing" for item in checks.values())
    assert "particula[gpu]" in checks["warp"]["suggestion"]
    assert "particula[thermo]" in checks["thermo"]["suggestion"]
    assert "particula[plot]" in checks["plot"]["suggestion"]
    assert main(["doctor"]) == 0
    assert "warp: missing" in capsys.readouterr().out


@pytest.mark.parametrize(
    "error",
    [ModuleNotFoundError(name="nested"), OSError("missing binary"), None],
)
def test_broken_install(monkeypatch, capsys, error):
    """Nested failures, missing binaries and wrong packages are actionable."""

    def broken(name):
        print("third party banner")
        if error:
            raise error
        return object()

    monkeypatch.setattr(_doctor, "_version", lambda n: particula.__version__)
    monkeypatch.setattr(
        _doctor, "importlib", SimpleNamespace(import_module=broken)
    )
    assert main(["doctor", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    warp = report["capabilities"]["warp"]
    assert warp["status"] == "broken"
    assert warp["error"] and "pip check" in warp["suggestion"]


def test_version_mismatch_and_usage(monkeypatch, capsys):
    """Distinguish a stale install from invalid arguments."""
    monkeypatch.setattr(_doctor, "_version", lambda n: "0.0.0")
    monkeypatch.setattr(_doctor, "_OPTIONAL", {})
    assert main(["doctor", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["problems"]
    with pytest.raises(SystemExit) as exc:
        main(["doctor", "--invalid"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("status", "count", "visibility", "profile"),
    [
        (0, 1, "visible", "standard,gpu"),
        (0, 0, "not_visible", "standard"),
        (100, 0, "not_visible", "standard"),
        (999, 0, "unknown", "standard"),
        (None, 0, "unknown", "standard"),
    ],
)
def test_preinstall(
    helper, monkeypatch, capsys, status, count, visibility, profile
):
    """Select a candidate before Particula or Warp is installed."""

    def driver(name):
        if status is None:
            raise OSError("driver unavailable")

        def count_devices(output):
            output._obj.value = count
            return 0

        return SimpleNamespace(
            cuInit=lambda _: status, cuDeviceGetCount=count_devices
        )

    def absent(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(helper.ctypes, "CDLL", driver)
    monkeypatch.setattr(helper, "version", absent)
    monkeypatch.setattr(
        helper, "importlib", SimpleNamespace(import_module=missing)
    )
    assert helper.main(["--preinstall"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["packages"]["warp-lang"] is None
    assert not info["starter_ready"] and not info["gpu_tested"]
    assert info["driver"]["status"] == visibility
    assert info["candidate_profile"] == profile


def test_no_probe(helper, monkeypatch, capsys):
    """Default and explicitly CPU-only checks leave devices alone."""
    monkeypatch.setattr(
        helper, "driver_visibility", lambda: pytest.fail("probe")
    )
    monkeypatch.setattr(
        helper, "importlib", SimpleNamespace(import_module=missing)
    )
    assert helper.main([]) == 1
    default = json.loads(capsys.readouterr().out)
    assert default["driver"]["status"] == "not_tested"
    assert "candidate_profile" not in default
    assert helper.main(["--cpu-only"]) == 0
    assert (
        json.loads(capsys.readouterr().out)["candidate_profile"] == "standard"
    )


@pytest.mark.parametrize("success", [True, False])
def test_explicit_cuda(helper, monkeypatch, capsys, success):
    """A visible device cannot substitute for a verified result."""

    def verify():
        print("driver output")
        if not success:
            raise RuntimeError("kernel failed")
        return {"status": "verified", "sum": 256.0}

    monkeypatch.setattr(
        helper, "driver_visibility", lambda: {"status": "visible"}
    )
    monkeypatch.setattr(helper, "verify_cuda", verify)
    assert helper.main(["--verify-cuda"]) == (0 if success else 1)
    report = json.loads(capsys.readouterr().out)
    assert report["gpu_tested"]
    assert report["cuda"]["status"] == ("verified" if success else "failed")
    assert report["candidate_profile"] == ("standard,gpu" if success else None)


def test_broken_optional_startup(tmp_path):
    """A damaged optional backend must not prevent the CLI from starting."""
    for module in ("pint", "thermo", "chemicals"):
        (tmp_path / f"{module}.py").write_text(
            'raise OSError("binary failure")'
        )
    result = subprocess.run(  # noqa: S603 - current interpreter, local fixtures
        [
            sys.executable,
            "-c",
            "from particula.dynamics.chemistry.catalog.cli import main; "
            "raise SystemExit(main(['doctor', '--json']))",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    capabilities = json.loads(result.stdout)["capabilities"]
    for name in ("units", "thermo"):
        assert capabilities[name]["status"] == "broken"
        assert "binary failure" in capabilities[name]["error"]


@pytest.mark.parametrize("profiles", [False, True])
def test_helper_detects_extras_at_same_version(
    helper, monkeypatch, capsys, profiles
):
    """A staged build and the last release can share a version number."""
    provided = ["data", "aiomfac"]
    if profiles:
        provided.extend(["standard", "full", "gpu", "thermo"])
    monkeypatch.setattr(helper, "version", lambda _: "0.4.1")
    monkeypatch.setattr(
        helper,
        "metadata",
        lambda _: SimpleNamespace(
            get_all=lambda key, default: provided
            if key == "Provides-Extra"
            else default
        ),
    )
    helper.main(["--cpu-only"])
    report = json.loads(capsys.readouterr().out)
    assert report["supports_profiles"] is profiles
    assert report["profile_extras"] == sorted(provided)
