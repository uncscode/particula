"""Require one audited input pair and three exact verification results."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime

import pytest
from scripts import development_matrix as matrix
from scripts.development_release import plan

SHA = "1" * 40
DAY = "2026-12-22"
BUILD = plan(
    stable_version="0.5.0", commit=SHA, utc_day=DAY, successful=[]
).build
RUNNERS = ["3.12", "3.13", "3.14"]
WHEEL = b"the original wheel"
DIGEST = hashlib.sha256(WHEEL).hexdigest()


class Clock(datetime):
    """Freeze the build day independently of the host timezone."""

    @classmethod
    def now(cls, tz=None):
        """Return a fixed aware time."""
        return cls(2026, 12, 22, 8, 37, tzinfo=UTC).astimezone(tz)


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    """Emulate only the external packaging CLI, retaining real file checks."""
    pair = tmp_path / "candidate"
    calls: list[str] = []
    checkout = {"commit": SHA, "clean": True}
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_SHA", SHA)
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1")
    monkeypatch.setattr(sys, "argv", ["matrix", *RUNNERS])
    monkeypatch.setattr(matrix, "datetime", Clock)
    monkeypatch.setattr(matrix, "_git", lambda *args: "1800000000")
    monkeypatch.setattr(matrix, "_stable", lambda sha: "0.5.0")

    def checked(sha):
        calls.append("check:" + sha)
        return checkout

    monkeypatch.setattr(matrix, "checkout", checked)
    (tmp_path / "selection.json").write_text(
        json.dumps({"commit": SHA, "day": DAY, "ci": {"lint.yml": 34}})
    )
    wheel = f"particula-{BUILD.version}-py3-none-any.whl"
    manifest = json.dumps(
        {
            "build": asdict(BUILD),
            "wheel": wheel,
            "wheel_sha256": DIGEST,
            "wheel_size_bytes": len(WHEEL),
        }
    ).encode()
    pin = hashlib.sha256(manifest).hexdigest()
    changes: dict = {}

    def run(cmd, **kwargs):
        python, *_, action = cmd[:5]
        calls.append(action)
        assert os.environ["SOURCE_DATE_EPOCH"] == "1800000000"
        assert cmd[5:11] == [
            "--commit",
            SHA,
            "--utc-day",
            DAY,
            "--candidate",
            str(pair),
        ]
        if action == "build":
            pair.mkdir()
            (pair / wheel).write_bytes(WHEEL)
            (pair / "manifest.json").write_bytes(manifest)
            return subprocess.CompletedProcess(cmd, 0, pin + "\n")
        assert cmd[11:] == ["--manifest-sha256", pin]
        result = {
            "python": python + ".10",
            "profile_pip": "26.3",
            "wheel_sha256": DIGEST,
            "manifest_sha256": pin,
            "build": asdict(BUILD),
            "smoke": "passed",
            "citations": "passed",
            "profiles": "passed",
        }
        if python == "3.13":
            result.update(changes.get("result", {}))
            if changes.get("edit"):
                (pair / changes["edit"]).write_bytes(b"modified")
            return subprocess.CompletedProcess(
                cmd,
                changes.get("exit", 0),
                json.dumps(result) + "\n" + changes.get("tail", ""),
            )
        return subprocess.CompletedProcess(
            cmd, 0, "logs\n" + json.dumps(result) + "\n"
        )

    monkeypatch.setattr(matrix.subprocess, "run", run)
    return pair, calls, output, changes, pin


def test_matrix(candidate):
    """Verify three distinct interpreters on the same original bytes."""
    pair, calls, output, _, pin = candidate
    matrix.main()
    assert calls == ["check:" + SHA, "build"] + ["check:" + SHA, "verify"] * 3
    assert (
        output.read_text().strip() == f"artifact=preview-{BUILD.version}-{pin}"
    )
    report = json.loads((pair / "verification.json").read_text())
    assert report["source_date_epoch"] == 1800000000
    assert report["checkout"] == {"commit": SHA, "clean": True}
    assert [v["python"] for v in report["verification"]] == [
        v + ".10" for v in RUNNERS
    ]
    for result in report["verification"]:
        assert result["checkout"] == report["checkout"]
        assert result["manifest_sha256"] == pin
        assert result["wheel_sha256"] == DIGEST


@pytest.mark.parametrize(
    "fault",
    [
        {"result": {"build": {**asdict(BUILD), "commit": "b" * 40}}},
        {"result": {"manifest_sha256": "b" * 64}},
        {"result": {"wheel_sha256": "b" * 64}},
        {"result": {"profiles": "skipped"}},
        {"result": {"python": "3.12.12"}},
        {"result": {"profile_pip": "25.3"}},
        {"exit": 1},
        {"tail": "trailing junk\n"},
        {"edit": "manifest.json"},
        {"edit": f"particula-{BUILD.version}-py3-none-any.whl"},
    ],
)
def test_failure_never_prepares_upload(candidate, fault):
    """Even valid-looking JSON cannot override a failed or incomplete run."""
    pair, calls, output, changes, _ = candidate
    changes.update(fault)
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        matrix.main()
    assert calls.count("build") == 1
    assert not (pair / "verification.json").exists()
    assert not output.exists()


def test_retry_original_or_fail(candidate):
    """No rebuild on verification retry or after an expired handoff."""
    pair, calls, output, changes, pin = candidate
    changes["exit"] = 2
    with pytest.raises(subprocess.CalledProcessError):
        matrix.main()
    changes.clear()
    assert len(matrix.verify(BUILD, pair, pin, RUNNERS)) == 3
    with pytest.raises(ValueError, match="Manifest"):
        matrix.verify(BUILD, pair, "f" * 64, RUNNERS)
    (pair / "manifest.json").unlink()
    with pytest.raises(ValueError, match="inventory"):
        matrix.verify(BUILD, pair, pin, RUNNERS)
    assert calls.count("build") == 1
    assert not output.exists()
