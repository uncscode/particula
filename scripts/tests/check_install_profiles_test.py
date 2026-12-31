"""Check installed Compute diagnostics without installing a candidate."""

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from scripts import check_install_profiles as profiles


def test_extended_install_lifetime(monkeypatch, tmp_path):
    """Retain comparison data but only one disposable environment at a time."""
    wheel = tmp_path / "candidate.whl"
    wheel.touch()
    scenarios = []
    workspaces = []

    def check(work, candidate, steps):
        assert candidate == wheel
        assert not any(old.exists() for old in workspaces)
        comparison = work.parent / "comparison"
        if not scenarios:
            comparison.mkdir()
        assert comparison.is_dir()
        (work / "env").mkdir()
        workspaces.append(work)
        scenarios.append(steps)

    monkeypatch.setattr(sys, "argv", ["check", str(wheel), "--extended"])
    monkeypatch.setattr(profiles, "check_install", check)
    profiles.main()
    assert scenarios == [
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
    assert not workspaces[-1].parent.exists()


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        (
            json.dumps(
                {
                    "schema_version": "1",
                    "operation": "capabilities",
                    "ok": False,
                    "error": {"code": "environment", "message": "Check pins"},
                    "result": "private",
                }
            ),
            "environment: Check pins",
        ),
        ("private", "invalid response"),
        ('{"error": "private"}', "invalid response"),
        ("null", "invalid response"),
    ],
)
def test_compute_cli_error(monkeypatch, tmp_path, stdout, message):
    """Show a CLI failure without printing unrelated or malformed data."""
    failure = subprocess.CalledProcessError(1, ["cli"], output=stdout)
    monkeypatch.setattr(profiles, "run", Mock(side_effect=[None, failure]))
    with pytest.raises(RuntimeError) as exc:
        profiles.check_compute(tmp_path, "core")
    assert str(exc.value) == f"Compute capabilities failed ({message})"
    assert exc.value.__suppress_context__


def test_subst_probe_cleanup(monkeypatch, tmp_path):
    """Skip private hosts and always remove our own temporary CI mapping."""
    from particula.remote import _local

    command = Mock()
    env = {"GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "self-hosted"}
    windows = SimpleNamespace(
        name="nt", environ=env, listdrives=lambda: ["R:\\"]
    )
    monkeypatch.setattr(profiles, "os", windows)
    monkeypatch.setattr(profiles, "run", command)
    profiles._check_subst_store(tmp_path, {})
    command.assert_not_called()
    env.update(RUNNER_ENVIRONMENT="github-hosted", SystemRoot=str(tmp_path))
    monkeypatch.setattr(_local, "_legacy_windows_store", lambda *_: False)
    monkeypatch.setattr(profiles.Path, "samefile", lambda *_: True)
    with pytest.raises(RuntimeError, match="SUBST"):
        profiles._check_subst_store(tmp_path, {})
    assert [call.args[1:] for call in command.call_args_list] == [
        ("S:", tmp_path.parent),
        ("S:", "/D"),
    ]
