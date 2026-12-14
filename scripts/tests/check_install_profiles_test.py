"""Check installed Compute diagnostics without installing a candidate."""

import json
import subprocess
from unittest.mock import Mock

import pytest
from scripts import check_install_profiles as profiles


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
