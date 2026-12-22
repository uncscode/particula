"""Keep a single candidate on one runner until every interpreter passes."""

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from scripts.development_nightly import PYTHONS, _git, _stable, checkout
from scripts.development_release import DevelopmentBuild, plan


def _package(python: str, action: str, *args: str) -> str:
    """Accept the last line only after the process exits successfully."""
    result = subprocess.run(  # noqa: S603 - runner Python and fixed module
        [python, "-B", "-m", "scripts.development_package", action, *args],
        text=True,
        stdout=subprocess.PIPE,
    )
    print(result.stdout, flush=True)
    result.check_returncode()
    return result.stdout.splitlines()[-1]


def _audit(candidate: Path, identity: DevelopmentBuild, digest: str) -> str:
    """Check the original pair against the independent build output."""
    manifest = candidate / "manifest.json"
    wheel = candidate / f"particula-{identity.version}-py3-none-any.whl"
    if set(candidate.iterdir()) != {manifest, wheel}:
        raise ValueError("Unexpected candidate inventory")
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Manifest changed after build")
    record = json.loads(data)
    with wheel.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        record["build"] != asdict(identity)
        or record["wheel"] != wheel.name
        or record["wheel_sha256"] != actual
        or record["wheel_size_bytes"] != wheel.stat().st_size
    ):
        raise ValueError("Wrong build identity or wheel")
    return actual


def verify(
    build: DevelopmentBuild, candidate: Path, digest: str, runners: list[str]
) -> list[dict]:
    """Verify the pinned pair without a build fallback on any failure."""
    wheel = _audit(candidate, build, digest)
    results = []
    for version, python in zip(PYTHONS, runners, strict=True):
        tools = checkout(build.commit)
        result = json.loads(
            _package(
                python,
                "verify",
                "--commit",
                build.commit,
                "--utc-day",
                build.utc_day,
                "--candidate",
                str(candidate),
                "--manifest-sha256",
                digest,
            )
        )
        if not re.fullmatch(
            re.escape(version) + r"\.[0-9]+", result["python"]
        ) or result != {
            "python": result["python"],
            "profile_pip": "26.3",
            "build": asdict(build),
            "wheel_sha256": wheel,
            "manifest_sha256": digest,
            "profiles": "passed",
            "smoke": "passed",
            "citations": "passed",
        }:
            raise ValueError(f"Inconsistent Python {version} verification")
        results.append({"checkout": tools, **result})
    _audit(candidate, build, digest)
    return results


def main() -> None:
    """Build exactly once and prepare a compact, verified upload directory."""
    work = Path(os.environ["RUNNER_TEMP"])
    selection = json.loads((work / "selection.json").read_text())
    commit = os.environ["GITHUB_SHA"]
    day = datetime.now(UTC).date().isoformat()
    if selection["commit"] != commit or selection["day"] != day:
        raise ValueError("Stale selection or UTC day")
    build = plan(
        stable_version=_stable(commit),
        utc_day=day,
        commit=commit,
        successful=[],
    ).build
    epoch = _git("show", "-s", "--format=%ct", commit)
    os.environ["SOURCE_DATE_EPOCH"] = epoch
    candidate = work / "candidate"
    tools = checkout(commit)
    digest = _package(
        sys.executable,
        "build",
        "--commit",
        commit,
        "--utc-day",
        day,
        "--candidate",
        str(candidate),
    )
    results = verify(build, candidate, digest, sys.argv[1:])
    report = {
        "run_id": os.environ["GITHUB_RUN_ID"],
        "ci": selection["ci"],
        "source_date_epoch": int(epoch),
        "checkout": tools,
        "manifest_sha256": digest,
        "verification": results,
    }
    (candidate / "verification.json").write_text(json.dumps(report, indent=2))
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print(f"artifact=preview-{build.version}-{digest}", file=output)


if __name__ == "__main__":
    main()
