"""Check a saved, independently sourced GitHub preview without running it."""

import hashlib
import io
import json
import re
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import datetime
from email.parser import BytesParser
from functools import cached_property
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from packaging.requirements import Requirement
from packaging.version import Version
from scripts import development_nightly as nightly
from scripts import queue_ci, release
from scripts.development_release import DevelopmentBuild, plan

FLOW = f".github/workflows/{nightly.WORKFLOW}"
SUCCESS = {"status": "completed", "conclusion": "success"}
SELECT = "Select a tested main commit"
STEPS = (
    "Run actions/checkout@v7",
    "Run actions/setup-python@v7",
    SELECT,
    nightly.SKIP,
    "Run actions/setup-python@v7",
    "Run actions/setup-python@v7",
    "Prepare the selected backend and profile runners",
    nightly.BUILD,
    nightly.CONFIRM,
    nightly.UPLOAD,
)


@dataclass(frozen=True)
class Candidate:
    """Only the immutable wheel bytes may cross into a future publish job."""

    build: DevelopmentBuild
    run_id: int
    artifact_id: int
    manifest_sha256: str
    completed: datetime
    expires: datetime
    wheel: bytes = field(repr=False)

    def __post_init__(self) -> None:
        """Enforce the same version policy for all offline decisions."""
        build = self.build
        expected = plan(
            stable_version=build.stable_version,
            utc_day=build.utc_day,
            commit=build.commit,
            successful=[],
        ).build
        if build != expected:
            raise ValueError("Noncanonical development release")

    @cached_property
    def sha256(self) -> str:
        """Measure immutable bytes once, independent of the manifest."""
        return hashlib.sha256(self.wheel).hexdigest()

    @property
    def filename(self) -> str:
        """Return a constructed basename, never an input path."""
        return f"particula-{self.build.version}-py3-none-any.whl"

    @property
    def identity(self) -> dict:
        """Bind a journal entry to the preview and measured distribution."""
        return {
            "project": "particula",
            "build": asdict(self.build),
            "preview_run_id": self.run_id,
            "artifact_id": self.artifact_id,
            "manifest_sha256": self.manifest_sha256,
            "filename": self.filename,
            "size": len(self.wheel),
            "sha256": self.sha256,
        }


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def read_json(data: bytes) -> dict:
    """Reject ambiguous objects including duplicate nested evidence."""
    value = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def utc(value: str) -> datetime:
    """Require an explicit UTC instant with at most microsecond precision."""
    if not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
        r"(?:\.[0-9]{1,6})?(?:Z|\+00:00)",
        value,
    ):
        raise ValueError("Expected UTC timestamp")
    return datetime.fromisoformat(value)


def require(record: dict, **expected: object) -> None:
    """Compare JSON fields strictly, including integer vs boolean types."""
    for key, value in expected.items():
        if key not in record or json.dumps(
            record[key], sort_keys=True, allow_nan=False
        ) != json.dumps(value, sort_keys=True):
            raise ValueError(f"Missing or inconsistent {key}")


def positive(value: int) -> int:
    """Check a measured size or numeric identifier."""
    if type(value) is not int or value <= 0:
        raise ValueError("Expected a positive integer")
    return value


def _rows(root: Path, name: str, key: str) -> list[dict]:
    data = read_json((root / name).read_bytes())
    rows = data[key]
    if not isinstance(rows, list) or len(rows) != positive(data["total_count"]):
        raise ValueError(f"Incomplete {key}")
    return rows


def _run(run: dict, commit: str, repo_id: int, event: str, path: str) -> None:
    require(
        run,
        head_sha=commit,
        head_branch="main",
        run_attempt=1,
        path=path,
        event=event,
        **SUCCESS,
    )
    require(run["head_commit"], id=commit)
    for key in ("repository", "head_repository"):
        require(run[key], full_name=release.REPOSITORY, id=repo_id)


def _jobs(root: Path, run: dict, name: str) -> dict[str, dict]:
    jobs = {}
    for job in _rows(root, name, "jobs"):
        require(
            job,
            run_id=positive(run["id"]),
            run_attempt=1,
            head_sha=run["head_sha"],
            head_branch="main",
            status="completed",
        )
        if job["name"] in jobs:
            raise ValueError("Duplicate job")
        jobs[job["name"]] = job
    return jobs


def _ci(root: Path, commit: str, repo_id: int, cutoff: datetime) -> dict:
    ci: dict[str, int] = {}
    reused = False
    for run in _rows(root, "push.json", "workflow_runs"):
        workflow = run["path"].split("/")[-1]
        _run(run, commit, repo_id, "push", f".github/workflows/{workflow}")
        run_id = positive(run["id"])
        created, updated = utc(run["created_at"]), utc(run["updated_at"])
        if (
            workflow in ci
            or run_id in ci.values()
            or not created <= updated <= cutoff
        ):
            raise ValueError("Ambiguous or late push run")
        ci[workflow] = run_id
        if workflow in nightly.REQUIRED:
            jobs = _jobs(root, run, f"push-{run_id}-jobs.json")
            required, marker = queue_ci.push_requirements(
                workflow, list(jobs.values())
            )
            reused |= marker
            for name in required:
                require(jobs[name], **SUCCESS)
                if not (
                    created
                    <= utc(jobs[name]["started_at"])
                    <= utc(jobs[name]["completed_at"])
                    <= updated
                ):
                    raise ValueError("Inconsistent CI job timing")
    if nightly.REQUIRED.keys() - ci.keys():
        raise ValueError("Incomplete push CI")
    if reused:
        queue = queue_ci.verified_queue(
            commit,
            read_json((root / "queue.json").read_bytes()),
            lambda run_id: read_json(
                (root / f"queue-{run_id}-jobs.json").read_bytes()
            ),
            repo_id=repo_id,
            cutoff=cutoff,
        )
        if set(queue.values()) & set(ci.values()):
            raise ValueError("Duplicate CI run ID")
        ci.update(queue)
    return ci


def _selection_start(run: dict, job: dict, steps: list[dict]) -> datetime:
    """Require CI to finish before the producer queries GitHub."""
    created = utc(run["created_at"])
    previous = utc(job["started_at"])
    if previous < created:
        raise ValueError("Preview job predates run")
    for step in steps:
        start, end = utc(step["started_at"]), utc(step["completed_at"])
        if not previous <= start <= end:
            raise ValueError("Inconsistent preview step timing")
        previous = end
    selection = next(step for step in steps if step["name"] == SELECT)
    cutoff = utc(selection["started_at"])
    if cutoff.date() != created.date():
        raise ValueError("Selection crossed the UTC day")
    return cutoff


def _preview(
    root: Path, run_id: int, commit: str
) -> tuple[dict, dict, dict, datetime]:
    workflow = read_json((root / "workflow.json").read_bytes())
    require(workflow, path=FLOW, state="active")
    (run,) = _rows(root, "runs.json", "workflow_runs")
    repo_id = positive(run["repository"]["id"])
    attempt = read_json((root / "attempt.json").read_bytes())
    for record in (run, attempt):
        _run(record, commit, repo_id, "schedule", FLOW)
        require(
            record,
            id=positive(run_id),
            workflow_id=positive(workflow["id"]),
            created_at=run["created_at"],
            run_number=positive(run["run_number"]),
        )
    jobs = _jobs(root, run, "jobs.json")
    (job,) = jobs.values()
    require(job, name="preview", **SUCCESS)
    steps = []
    for step in job["steps"]:
        name = step["name"]
        require(
            step,
            status="completed",
            conclusion="skipped" if name == nightly.SKIP else "success",
        )
        if name in STEPS:
            steps.append(step)
    if tuple(step["name"] for step in steps) != STEPS:
        raise ValueError("Incomplete or reordered preview")
    return run, job, steps[-1], _selection_start(run, job, steps)


def _git(*args: str) -> str:
    return release.command(
        "git", "--no-lazy-fetch", "--no-replace-objects", *args
    )


def _source(commit: str, start: datetime) -> tuple[DevelopmentBuild, int, dict]:
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Expected a full source SHA")
    _git("merge-base", "--is-ancestor", commit, "HEAD")
    if _git("show", f"{commit}:{FLOW}") != _git("show", f"HEAD:{FLOW}"):
        raise ValueError("Producer workflow differs from reviewed revision")
    stable = release.read_version(
        _git("show", f"{commit}:{release.VERSION_PATH}")
    )
    build = plan(
        stable_version=stable,
        commit=commit,
        utc_day=start.date().isoformat(),
        successful=[],
    ).build
    epoch = int(_git("show", "-s", "--format=%ct", commit))
    project = tomllib.loads(_git("show", f"{commit}:pyproject.toml"))
    return build, epoch, project


def _artifact(root: Path, run: dict, job: dict, upload: dict) -> dict:
    (artifact,) = _rows(root, "artifacts.json", "artifacts")
    require(artifact, expired=False)
    repo_id = run["repository"]["id"]
    require(
        artifact["workflow_run"],
        id=run["id"],
        head_sha=run["head_sha"],
        head_branch="main",
        repository_id=repo_id,
        head_repository_id=repo_id,
    )
    start, end = utc(upload["started_at"]), utc(upload["completed_at"])
    origin = utc(artifact["expires_at"]) - nightly.RETENTION
    if not (
        utc(run["created_at"])
        <= start
        <= utc(artifact["created_at"])
        <= end
        <= utc(job["completed_at"])
        <= utc(run["updated_at"])
        and start - nightly.TIMESTAMP_ROUNDING
        <= origin
        <= end + nightly.TIMESTAMP_ROUNDING
    ):
        raise ValueError("Inconsistent artifact lifetime")
    return artifact


def _wheel(candidate: Candidate, manifest: dict, project: dict) -> None:
    version = candidate.build.version
    require(
        manifest,
        build=asdict(candidate.build),
        version=version,
        wheel=candidate.filename,
        wheel_size_bytes=len(candidate.wheel),
        wheel_sha256=candidate.sha256,
        sdist=f"particula-{version}.tar.gz",
        isolated_installations="passed",
        offline_sdist_rebuild="passed",
        wheel_content_match="passed",
    )
    for key in (
        "file_count",
        "documentation_size_bytes",
        "sdist_size_bytes",
        "study_download_zips",
    ):
        positive(manifest[key])
    if not re.fullmatch("[0-9a-f]{64}", manifest["sdist_sha256"]):
        raise ValueError("Invalid source archive digest")
    tools = manifest["toolchain"]
    require(tools, pip="26.3")
    Version(tools["build"])
    for entry in project["build-system"]["requires"]:
        req = Requirement(entry)
        if Version(tools[req.name]) not in req.specifier:
            raise ValueError("Unexpected build backend")
    prefix = f"particula-{version}.dist-info/"
    with ZipFile(io.BytesIO(candidate.wheel)) as wheel:
        names = wheel.namelist()
        if len(names) != len(set(names)) or any(
            ".dist-info/" in name and not name.startswith(prefix)
            for name in names
        ):
            raise ValueError("Ambiguous distribution metadata")
        for file, expected in (
            ("METADATA", {"Name": "particula", "Version": version}),
            ("WHEEL", {"Tag": "py3-none-any", "Root-Is-Purelib": "true"}),
        ):
            content = wheel.read(prefix + file)
            headers = BytesParser().parsebytes(content, headersonly=True)
            if headers.defects or any(
                headers.get_all(k) != [v] for k, v in expected.items()
            ):
                raise ValueError("Unexpected wheel metadata")


def _results(
    candidate: Candidate, report: dict, ci: dict, epoch: int, builder: str
) -> None:
    clean = {"clean": True, "commit": candidate.build.commit}
    require(
        report,
        run_id=str(candidate.run_id),
        source_date_epoch=epoch,
        ci=ci,
        checkout=clean,
        manifest_sha256=candidate.manifest_sha256,
    )
    results = report["verification"]
    if (
        not isinstance(results, list)
        or not results
        or results[0]["python"] != builder
    ):
        raise ValueError("Inconsistent build interpreter")
    for minor, result in zip(nightly.PYTHONS, results, strict=True):
        if not re.fullmatch(re.escape(minor) + r"\.[0-9]+", result["python"]):
            raise ValueError("Wrong installed interpreter")
        require(
            result,
            checkout=clean,
            build=asdict(candidate.build),
            manifest_sha256=candidate.manifest_sha256,
            wheel_sha256=candidate.sha256,
            profile_pip="26.3",
            smoke="passed",
            citations="passed",
            profiles="passed",
        )


def verify_preview(root: Path, run_id: int, commit: str) -> Candidate:
    """Cross-check trusted API snapshots, local Git history and original ZIP.

    Run from a reviewed main checkout with an independently pinned run and
    SHA. This offline audit cannot authenticate the origin of its inputs.
    """
    run, job, upload, cutoff = _preview(root, run_id, commit)
    build, epoch, project = _source(commit, utc(run["created_at"]))
    ci = _ci(root, commit, run["repository"]["id"], cutoff)
    artifact = _artifact(root, run, job, upload)
    data = (root / "preview.zip").read_bytes()
    require(
        artifact,
        size_in_bytes=len(data),
        digest="sha256:" + hashlib.sha256(data).hexdigest(),
    )
    filename = f"particula-{build.version}-py3-none-any.whl"
    with ZipFile(io.BytesIO(data)) as archive:
        if sorted(archive.namelist()) != [
            "manifest.json",
            filename,
            "verification.json",
        ] or any(
            item.compress_type != ZIP_STORED
            or item.orig_filename != item.filename
            for item in archive.infolist()
        ):
            raise ValueError("Unexpected preview inventory")
        raw = archive.read("manifest.json")
        digest = hashlib.sha256(raw).hexdigest()
        require(artifact, name=f"preview-{build.version}-{digest}")
        manifest = read_json(raw)
        candidate = Candidate(
            build,
            run_id,
            positive(artifact["id"]),
            digest,
            utc(job["completed_at"]),
            utc(artifact["expires_at"]),
            archive.read(filename),
        )
        _wheel(candidate, manifest, project)
        _results(
            candidate,
            read_json(archive.read("verification.json")),
            ci,
            epoch,
            manifest["toolchain"]["python"],
        )
        return candidate
