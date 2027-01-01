"""Exercise release gates and retry behavior without external publication."""

import shutil
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError

import pytest
import yaml
from scripts import release, warp_cache

SHA = "b" * 40


@pytest.fixture
def source(tmp_path, monkeypatch):
    """Supply package metadata without requiring package imports."""
    (tmp_path / "particula").mkdir()
    (tmp_path / release.VERSION_PATH).write_text('__version__ = "0.3.2"\n')
    monkeypatch.setattr(release, "ROOT", tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    "source",
    [
        '__version__ = "0.3.2"\nraise RuntimeError("do not import")',
        '__version__ = "0.3.2"\n# unrelated change',
    ],
)
def test_literal_version_never_imports_package(source):
    """Version discovery must not run package initialization."""
    assert release.read_version(source) == "0.3.2"


@pytest.mark.parametrize(
    "source",
    [
        '__version__ = "0.3.2rc1"',
        '__version__ = "0.6.0.dev20261221"',
        '__version__ = "03.2.0"',
        "__version__ = 3",
        "__version__ = get_version()",
        '__version__ = "0.3.1"\n__version__ = "0.3.2"',
        'other = "0.3.2"',
    ],
)
def test_invalid_versions_rejected(source):
    """Ambiguous or nonstable release metadata cannot produce tags."""
    with pytest.raises((ValueError, TypeError)):
        release.read_version(source)


@pytest.mark.parametrize(
    "previous,current,publish",
    [
        ("0.3.1", "0.3.2", "true"),
        ("0.3.2", "0.3.2", "false"),
        ("0.3.9", "0.3.10", "true"),
        ("0.3.2", "0.4.0", "true"),
        ("0.3.2", "1.0.0", "true"),
    ],
)
def test_upstream_version_increase(
    source, monkeypatch, previous, current, publish
):
    """Compare numeric versions at the push boundary, not lexically."""
    (source / release.VERSION_PATH).write_text(f'__version__ = "{current}"\n')
    calls = []

    def git(*args):
        calls.append(args)
        return f'__version__ = "{current if args[-1].startswith(SHA) else previous}"\n'

    monkeypatch.setattr(release, "command", git)
    result = release.plan(
        "push", {"before": "a" * 40}, release.REPOSITORY, "refs/heads/main", SHA
    )
    assert result == {
        "version": current,
        "tag": f"v{current}",
        "build": publish,
        "publish": publish,
    }
    assert calls == [
        ("git", "show", f"{SHA}:{release.VERSION_PATH}"),
        ("git", "show", f"{'a' * 40}:{release.VERSION_PATH}"),
    ]


@pytest.mark.parametrize(
    "event,repo,ref,build",
    [
        ("push", "someone/particula", "refs/heads/main", "true"),
        ("push", release.REPOSITORY, "refs/heads/feature", "false"),
        ("pull_request", release.REPOSITORY, "refs/pull/1/merge", "true"),
        ("merge_group", release.REPOSITORY, "refs/heads/queue", "true"),
        ("workflow_dispatch", release.REPOSITORY, "refs/heads/main", "true"),
        ("release", "someone/particula", "refs/tags/v0.3.2", "false"),
    ],
)
def test_nonpublication_events(source, monkeypatch, event, repo, ref, build):
    """PRs build, but forks, branches and unrelated events never publish."""

    def git(*args):
        assert args == ("git", "show", f"{SHA}:{release.VERSION_PATH}")
        return '__version__ = "0.3.2"'

    monkeypatch.setattr(release, "command", git)
    result = release.plan(event, {}, repo, ref, SHA)
    assert result["build"] == build
    assert result["publish"] == "false"


def test_unknown_before_and_downgrades_fail(source, monkeypatch):
    """A missing comparison or downgrade cannot silently ship."""

    def git(*args):
        if args[-1].startswith(SHA):
            return '__version__ = "0.3.2"'
        return '__version__ = "0.4.0"'

    monkeypatch.setattr(release, "command", git)
    for before in ("", "0" * 40, "not-a-sha"):
        with pytest.raises(ValueError, match="previous main"):
            release.plan(
                "push",
                {"before": before},
                release.REPOSITORY,
                "refs/heads/main",
                SHA,
            )
    with pytest.raises(ValueError, match="must not decrease"):
        release.plan(
            "push",
            {"before": "a" * 40},
            release.REPOSITORY,
            "refs/heads/main",
            SHA,
        )


@pytest.mark.parametrize(
    "tag,sha,prerelease,expected",
    [
        ("v0.3.2", SHA, False, "true"),
        ("particula-helper-v0.3.4", SHA, False, "false"),
        ("v0.3.1", SHA, False, None),
        ("v0.3.2", "c" * 40, False, None),
        ("v0.3.2", SHA, True, None),
    ],
)
def test_manual_release_must_match_source(
    source, monkeypatch, tag, sha, prerelease, expected
):
    """Keep manual library publication, excluding plugins and mismatched tags."""
    monkeypatch.setattr(
        release,
        "command",
        lambda *args: '__version__ = "0.3.2"' if args[1] == "show" else sha,
    )
    event = {
        "release": {"tag_name": tag, "prerelease": prerelease, "draft": False}
    }
    if expected is None:
        with pytest.raises(ValueError):
            release.plan(
                "release", event, release.REPOSITORY, f"refs/tags/{tag}", SHA
            )
    else:
        assert (
            release.plan(
                "release", event, release.REPOSITORY, f"refs/tags/{tag}", SHA
            )["publish"]
            == expected
        )


@pytest.fixture
def repository(source, tmp_path, monkeypatch):
    """Use a real local Git remote; stub only GitHub API and CLI operations."""
    git = shutil.which("git")
    assert git

    def run(*args):
        return subprocess.run(  # noqa: S603 - local disposable repositories
            [git, *args], cwd=source, check=True, capture_output=True, text=True
        ).stdout.strip()

    remote = tmp_path / "remote.git"
    run("init", "--bare", str(remote))
    run("init", "-b", "main")
    run("config", "user.name", "Release test")
    run("config", "user.email", "test@example.invalid")
    run("add", "particula")
    run("commit", "-m", "Test source")
    run("remote", "add", "origin", str(remote))
    run("push", "origin", "main")
    sha = run("rev-parse", "HEAD")
    directory = tmp_path / "assets"
    directory.mkdir()
    for name in ("particula-0.3.2-py3-none-any.whl", "particula-0.3.2.tar.gz"):
        (directory / name).write_bytes(name.encode())
    monkeypatch.setenv("GITHUB_REPOSITORY", release.REPOSITORY)
    actual_command = release.command
    calls = []

    def command(*args):
        if args[0] == "gh":
            calls.append(args)
            return "https://example.invalid/release"
        return actual_command(*args)

    monkeypatch.setattr(release, "command", command)
    monkeypatch.setattr(release, "fetch_json", lambda *args, **kwargs: None)
    return directory, sha, calls, run


def test_exact_annotated_tag_and_published_assets(repository, monkeypatch):
    """Create a real annotated tag, push that tag only and attach artifacts."""
    directory, sha, calls, git = repository
    git("tag", "v0.3.1", sha)
    git("tag", "particula-helper-v0.3.4", sha)
    release.publish_github(directory, "0.3.2", sha)
    assert git("cat-file", "-t", "refs/tags/v0.3.2") == "tag"
    assert git("rev-parse", "refs/tags/v0.3.2^{commit}") == sha
    assert sha in git("ls-remote", "origin", "refs/tags/v0.3.2^{}")
    assert calls[0][:4] == ("gh", "release", "create", "v0.3.2")
    assert "--verify-tag" in calls[0]
    assert "--draft" not in calls[0]
    assert calls[0][calls[0].index("--notes-start-tag") + 1] == "v0.3.1"
    assert str(directory / "PYTHON-SHA256SUMS") in calls[0]
    existing = {
        "draft": False,
        "prerelease": False,
        "assets": [
            {"name": p.name, "digest": f"sha256:{release.digest(p)}"}
            for p in directory.iterdir()
        ],
    }
    monkeypatch.setattr(release, "fetch_json", lambda *args, **kwargs: existing)
    calls.clear()
    release.publish_github(directory, "0.3.2", sha)
    assert calls == []
    existing["assets"].pop()
    release.publish_github(directory, "0.3.2", sha)
    assert calls[0][:4] == ("gh", "release", "upload", "v0.3.2")
    assert "--clobber" not in calls[0]


def test_library_release_notes_use_numeric_stable_tag_order(monkeypatch):
    """Do not derive library notes from plugins, prereleases or lexical order."""
    monkeypatch.setattr(
        release,
        "command",
        lambda *args: "v0.3.9\nv0.3.10\nv0.3.11rc1\nv0.4.0\nvbad",
    )
    assert release.previous_library_tag("0.3.11") == "v0.3.10"
    assert release.previous_library_tag("0.3.1") is None


def test_tag_collision_does_not_move_tag(repository, source):
    """An older same-named tag is never replaced by a different commit."""
    directory, sha, calls, git = repository
    git("tag", "v0.3.2", sha)
    (source / "note").write_text("new commit")
    git("add", "note")
    git("commit", "-m", "Later source")
    with pytest.raises(ValueError, match="Refusing to move"):
        release.publish_github(directory, "0.3.2", git("rev-parse", "HEAD"))
    assert git("rev-parse", "refs/tags/v0.3.2") == sha
    assert not calls


@pytest.mark.parametrize("draft,wrong_digest", [(True, False), (False, True)])
def test_release_conflicts_fail_without_asset_writes(
    repository, monkeypatch, draft, wrong_digest
):
    """Preserve pre-existing drafts and differing files even on retries."""
    directory, sha, calls, _ = repository
    existing = {
        "draft": draft,
        "prerelease": False,
        "assets": [
            {
                "name": "particula-0.3.2.tar.gz",
                "digest": "sha256:wrong" if wrong_digest else None,
            }
        ],
    }
    monkeypatch.setattr(release, "fetch_json", lambda *args, **kwargs: existing)
    with pytest.raises(ValueError, match="draft|differs"):
        release.publish_github(directory, "0.3.2", sha)
    assert not calls


def test_publish_rejects_fork_and_wrong_checkout(repository, monkeypatch):
    """Publication preflight rejects unrelated repositories and source SHAs."""
    directory, sha, calls, _ = repository
    monkeypatch.setenv("GITHUB_REPOSITORY", "someone/particula")
    with pytest.raises(ValueError, match="upstream"):
        release.publish_github(directory, "0.3.2", sha)
    monkeypatch.setenv("GITHUB_REPOSITORY", release.REPOSITORY)
    with pytest.raises(ValueError, match="tested source"):
        release.publish_github(directory, "0.3.2", "a" * 40)
    assert not calls


def test_pypi_retry_checks_digests(repository, monkeypatch):
    """Skip-existing publication is safe only for the same distribution bytes."""
    directory, _, _, _ = repository
    release.check_pypi(directory, "0.3.2")  # No existing release.
    path = directory / "particula-0.3.2.tar.gz"
    existing = {
        "urls": [
            {"filename": path.name, "digests": {"sha256": release.digest(path)}}
        ]
    }
    monkeypatch.setattr(release, "fetch_json", lambda *args, **kwargs: existing)
    release.check_pypi(directory, "0.3.2")
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="different bytes"):
        release.check_pypi(directory, "0.3.2")


@pytest.mark.parametrize(
    "status,absent", [(404, True), (403, False), (500, False)]
)
def test_only_http_404_means_absence(monkeypatch, status, absent):
    """Authentication/server errors must not masquerade as missing releases."""
    error = HTTPError(
        "https://pypi.org/pypi/particula/0.3.2/json", status, "test", {}, None
    )

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(release, "urlopen", fail)
    if absent:
        assert (
            release.fetch_json("https://pypi.org/pypi/particula/0.3.2/json")
            is None
        )
    else:
        with pytest.raises(HTTPError) as caught:
            release.fetch_json("https://pypi.org/pypi/particula/0.3.2/json")
        assert caught.value is error
    assert error.closed


def test_remote_suite_uses_core_install_and_contributes_coverage():
    """Check the workflow selects base dependencies and combines coverage."""
    jobs = yaml.safe_load(
        (release.ROOT / ".github/workflows/pypi.yml").read_text()
    )["jobs"]
    steps = {
        step["name"]: step
        for step in jobs["source-tests"]["steps"]
        if "name" in step
    }
    install = steps["Install Compute test dependencies"]
    assert install["if"] == "matrix.suite == 'remote'"
    assert install["run"] == (
        "python -m pip install -c .github/ci-constraints.txt -e . pytest pytest-xdist"
    )
    for name in (
        "Install dependencies",
        "Identify Warp CPU compiler and target",
        "Cache compiled Warp CPU kernels",
    ):
        assert steps[name]["if"] == "matrix.suite != 'remote'"
    assert any(
        "coverage-data.{package,execution,examples-and-scripts,remote}"
        in step.get("run", "")
        for step in jobs["ci-tests"]["steps"]
    )


def test_workflow_requires_same_run_tests_and_verified_artifacts():
    """Validate before any writes; run existing PyPI action in the same run."""
    workflow = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2] / ".github/workflows/pypi.yml"
        ).read_text()
    )
    triggers = workflow.get("on", workflow.get(True))
    assert triggers["push"]["branches"] == ["main"]
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert "pyping" not in jobs and "testing" not in jobs
    assert jobs["qualify-candidates"]["needs"] == "release-plan"
    assert jobs["qualify-candidates"]["if"] == (
        "needs.release-plan.outputs.archives == 'success'"
    )
    gate = jobs["ci-tests"]
    shards = jobs["source-tests"]
    assert gate["needs"] == ["source-tests"]
    assert "strategy" not in gate
    assert all(
        "if" not in step and not step.get("continue-on-error")
        for step in gate["steps"]
        if not step.get("uses", "").startswith("actions/checkout@")
    )
    assert gate["steps"][0]["run"] == (
        'test "${{ needs.source-tests.result }}" = success'
    )
    _, checkout, retry, setup, download, report = gate["steps"]
    assert checkout["uses"] == retry["uses"] == "actions/checkout@v7"
    assert retry["if"] == "steps.checkout.outcome == 'failure'"
    assert not retry.get("continue-on-error")
    assert setup["with"]["python-version"] == "3.14"
    assert download["with"]["pattern"] == "coverage-*"
    assert "coverage combine" in report["run"]
    matrix = shards["strategy"]["matrix"]
    assert matrix["python-version"] == ["3.12", "3.13", "3.14"]
    assert not shards["strategy"]["fail-fast"]
    assert set(matrix["suite"]) == {
        "package",
        "execution",
        "examples-and-scripts",
        "remote",
    }
    steps = {step["name"]: step for step in shards["steps"] if "name" in step}
    install = steps["Install dependencies"]["run"]
    assert "ipykernel pytest-xdist" in install
    assert "install_args+=(pytest-xdist)" in install
    assert steps["Test remaining package"]["env"] == {
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    common = '-Werror -m "not slow and not performance"'
    for name, suite, report, command in (
        (
            "Test remaining package",
            "package",
            "package",
            "-n 2 --dist=loadfile --max-worker-restart=0 "
            f"{common} --ignore=particula/execution --ignore=particula/optics "
            "--ignore=particula/dynamics/tests/parcel_rk23_test.py "
            "--ignore=particula/gpu/kernels/tests/charged_fast_path_test.py "
            "--ignore=particula/remote/tests "
            "--ignore=particula/integration_tests",
        ),
        (
            "Test execution, optics and wall loss",
            "execution",
            "execution",
            "particula/execution particula/optics "
            "particula/dynamics/wall_loss/tests/*_test.py "
            "particula/dynamics/tests/parcel_rk23_test.py "
            f"particula/gpu/kernels/tests/charged_fast_path_test.py {common}",
        ),
        (
            "Test examples and integration",
            "examples-and-scripts",
            "examples",
            "-n 2 --dist=loadfile --max-worker-restart=0 "
            f"examples_tests particula/integration_tests {common}",
        ),
        (
            "Test repository scripts",
            "examples-and-scripts",
            "scripts",
            "-n 2 --dist=loadfile --max-worker-restart=0 "
            "scripts/tests --ignore=scripts/tests/remote_skill_test.py -Werror "
            '-k "not (slow and (catalog_uptake_test or test_all_peroxy_boxes))"',
        ),
        (
            "Test remote Compute interface",
            "remote",
            "remote",
            "-n 2 --max-worker-restart=0 "
            "particula/remote/tests scripts/tests/remote_skill_test.py "
            '-Werror -m "not slow and not performance and not remote_integration"',
        ),
    ):
        assert steps[name]["if"] == f"matrix.suite == '{suite}'"
        coverage = (
            " ${COVERAGE_ARGS:+--cov-config=scripts/tests/coverage.ini}"
            if report == "scripts"
            else ""
        )
        assert steps[name]["run"] == (
            f"python -m pytest -p scripts.ci_test_timings {command} "
            f'--durations=20 --ci-timings="$RUNNER_TEMP/timings/{report}.json" $COVERAGE_ARGS{coverage}'
        )
    slow = jobs["slow-examples"]
    assert slow["needs"] == "release-plan"
    assert slow["if"] == "needs.release-plan.outputs.publish == 'true'"
    assert any(
        'pytest examples_tests -Werror -m "slow and not performance"'
        in step.get("run", "")
        for step in slow["steps"]
    )
    assert any(
        "pytest scripts/tests/catalog_uptake_test.py -Werror -m slow"
        in step.get("run", "")
        for step in slow["steps"]
    )
    assert any(
        "pytest scripts/tests/catalog_peroxy_test.py::test_all_peroxy_boxes "
        "-Werror -m slow" in step.get("run", "")
        for step in slow["steps"]
    )
    # GitHub's default success() gate requires every dependency to succeed;
    # failed, cancelled and skipped prerequisites must all block publication.
    prerequisites = {
        "release-plan",
        "ci-tests",
        "slow-examples",
        "qualify-candidates",
        "backend-visible",
        "validate",
    }
    assert set(jobs["publish"]["needs"]) == prerequisites
    assert all(not jobs[job].get("continue-on-error") for job in prerequisites)
    condition = jobs["publish"]["if"]
    assert "github.repository == 'uncscode/particula'" in condition
    assert "needs.release-plan.outputs.publish == 'true'" in condition
    for job in prerequisites - {"backend-visible"}:
        assert f"needs.{job}.result == 'success'" in condition
    assert (
        "(needs.release-plan.outputs.backend-publish != 'true' || needs.backend-visible.result == 'success')"
        in condition
    )
    assert jobs["publish"]["permissions"] == {"contents": "write"}
    backend = jobs["backend-stage"]
    for name in ("release-plan", "ci-tests", "qualify-candidates"):
        assert name in backend["needs"]
        assert f"needs.{name}.result == 'success'" in backend["if"]
    publish = jobs["publish"]["steps"]
    names = [s.get("name") for s in publish]
    assert (
        names.index("Verify any previously uploaded PyPI files")
        < names.index("Tag the tested commit and publish the GitHub release")
        < names.index("Publish package")
    )
    producer = jobs["validate"]
    assert any(
        step.get("with", {}).get("name")
        == "${{ steps.package.outputs.artifact }}"
        for step in producer["steps"]
    )
    for job in (jobs["publish"], jobs["plugin-release"]):
        assert any(
            step.get("with", {}).get("name")
            == "${{ needs.validate.outputs.artifact }}"
            for step in job["steps"]
        )
    verify = names.index("Verify downloaded release files")
    assert verify < names.index("Verify any previously uploaded PyPI files")
    assert "check PYTHON-SHA256SUMS" in publish[verify]["run"]
    assert "check SHA256SUMS" in publish[verify]["run"]
    action = next(s for s in publish if "pypi-publish" in s.get("uses", ""))
    assert action["with"]["skip-existing"] is True
    assert action["with"]["password"] == "${{ secrets.PYPI_API_TOKEN }}"  # noqa: S105 - workflow secret reference, not a credential


@pytest.mark.parametrize("asset", ["particula-1.2.3.tar.gz", "helper.zip"])
def test_downloaded_assets_are_verified_before_publication(tmp_path, asset):
    """The publisher accepts both producers' bytes and rejects a changed file."""
    import hashlib

    workflow = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2] / ".github/workflows/pypi.yml"
        ).read_text()
    )
    verify = next(
        step["run"]
        for step in workflow["jobs"]["publish"]["steps"]
        if step.get("name") == "Verify downloaded release files"
    )
    for filename, manifest in (
        ("particula-1.2.3.tar.gz", "PYTHON-SHA256SUMS"),
        ("helper.zip", "SHA256SUMS"),
    ):
        data = filename.encode()
        (tmp_path / filename).write_bytes(data)
        (tmp_path / manifest).write_text(
            f"{hashlib.sha256(data).hexdigest()}  {filename}\n"
        )
    bash = shutil.which("bash")
    assert bash
    command = [bash, "-e", "-c", verify]
    subprocess.run(command, cwd=tmp_path, check=True)  # noqa: S603
    (tmp_path / asset).write_bytes(b"changed")
    result = subprocess.run(command, cwd=tmp_path, check=False)  # noqa: S603
    assert result.returncode != 0


def test_joint_and_independent_versions(repository, source):
    """A missing backend path in a valid previous commit bootstraps its release."""
    _, base_sha, _, git = repository
    backend = source / release.VERSION_PATHS[release.BACKEND]
    backend.parent.mkdir(parents=True)
    backend.write_text('__version__ = "0.1.4"')

    def decisions(before):
        git("add", ".")
        git("commit", "--allow-empty", "-m", "Release candidate")
        after = git("rev-parse", "HEAD")
        return tuple(
            release.plan(
                "push",
                {"before": before},
                release.REPOSITORY,
                "refs/heads/main",
                after,
                project,
            )["publish"]
            for project in release.VERSION_PATHS
        )

    assert decisions(base_sha) == ("false", "true")
    (source / release.VERSION_PATH).write_text('__version__ = "0.3.5"')
    assert decisions(base_sha) == ("true", "true")
    joint = git("rev-parse", "HEAD")
    assert decisions(joint) == ("false", "false")
    (source / release.VERSION_PATH).write_text('__version__ = "0.3.6"')
    assert decisions(joint) == ("true", "false")
    backend.write_text('__version__ = "0.1.3"')
    with pytest.raises(ValueError, match="must not decrease"):
        decisions(joint)
    with pytest.raises(subprocess.CalledProcessError):
        release.plan(
            "push",
            {"before": "e" * 40},
            release.REPOSITORY,
            "refs/heads/main",
            git("rev-parse", "HEAD"),
            release.BACKEND,
        )


def test_backend_tag_and_interrupted_upload(tmp_path, monkeypatch):
    """Backend retry accepts a partial matching upload and rejects conflicting bytes."""
    version = "0.1.4"
    tag = release.release_tag(release.BACKEND, version)
    assert tag == "particula-aiomfac-v0.1.4"
    files = [
        "particula_aiomfac-0.1.4.tar.gz",
        "particula_aiomfac-0.1.4-py3-none-any.whl",
    ]
    for name in files:
        (tmp_path / name).write_bytes(name.encode())
    records = []

    def registry(url):
        assert url == "https://pypi.org/pypi/particula-aiomfac/0.1.4/json"
        return {"urls": records}

    monkeypatch.setattr(release, "fetch_json", registry)
    for name in files:
        assert not release.check_pypi(tmp_path, version, release.BACKEND)
        records.append(
            {
                "filename": name,
                "digests": {"sha256": release.digest(tmp_path / name)},
            }
        )
    assert release.check_pypi(tmp_path, version, release.BACKEND)
    records[0]["digests"]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="different bytes"):
        release.check_pypi(tmp_path, version, release.BACKEND)


def test_backend_upload_permissions():
    """Only the hosted backend publisher receives OIDC, and uses the original artifact."""
    jobs = yaml.safe_load(
        (release.ROOT / ".github/workflows/pypi.yml").read_text()
    )["jobs"]
    assert [
        k
        for k, v in jobs.items()
        if v.get("permissions", {}).get("id-token") == "write"
    ] == ["backend-upload"]
    upload = jobs["backend-upload"]
    assert upload["environment"] == "pypi-aiomfac"
    assert upload["runs-on"] == "ubuntu-latest"
    download, publish = upload["steps"]
    assert "download-artifact" in download["uses"]
    assert download["with"]["name"] == "python-release-${{ github.sha }}"
    assert publish["with"] == {
        "packages-dir": "candidates/backend/",
        "attestations": True,
        "skip-existing": True,
    }
    assert "backend-stage" in upload["needs"]


def test_warp_cache_build_identity(tmp_path):
    """Only matching native builds can share kernels across Python versions."""
    from importlib.metadata import Distribution

    info = tmp_path / "warp_lang.dist-info"
    info.mkdir()
    wheel = info / "WHEEL"
    wheel.write_text("Tag: py3-none-manylinux_2_28_x86_64\n")
    record = info / "RECORD"
    binaries = tmp_path / "warp/bin"
    binaries.mkdir(parents=True)
    (binaries / "warp.so").touch()
    (binaries / "warp-clang.so").touch()
    package = Distribution.at(info)
    runtime = "warp/bin/warp.so,sha256=runtime,123\n"
    compiler = "warp/bin/warp-clang.so,sha256=compiler,456\n"
    record.write_text(runtime + compiler)
    identity = warp_cache.build_id(package)
    record.write_text(compiler + runtime + "warp/__pycache__/test.pyc,,\n")
    assert warp_cache.build_id(package) == identity
    record.write_text(runtime + compiler.replace("compiler", "changed"))
    assert warp_cache.build_id(package) != identity
    record.write_text(runtime)
    assert warp_cache.build_id(package) == sys.implementation.cache_tag
    record.write_text(runtime + compiler)
    wheel.write_text("Tag: cp313-cp313-manylinux_2_28_x86_64\n")
    assert warp_cache.build_id(package) == sys.implementation.cache_tag


def test_warp_cache_prefers_compatible_scheduled_run_then_suite():
    """Keep the target and build in every cross-interpreter restore prefix."""
    jobs = yaml.safe_load(
        (release.ROOT / ".github/workflows/pypi.yml").read_text()
    )["jobs"]
    steps = jobs["source-tests"]["steps"]
    cache = next(
        s["with"] for s in steps if s.get("uses") == "actions/cache@v6"
    )
    target = "warp-cpu-v2-${{ steps.warp.outputs.target }}-${{ steps.warp.outputs.build }}-"
    suite = target + "${{ matrix.suite }}-"
    exact = suite + "${{ matrix.python-version }}-"
    assert cache["key"].startswith(exact + "${{ hashFiles(")
    prefixes = cache["restore-keys"].splitlines()
    assert prefixes[:3] == [target + "scheduled-", exact, suite]
    assert target in prefixes
    for prefix in prefixes:
        if not prefix.startswith(target):
            assert prefix.startswith(
                "warp-cpu-v1-${{ steps.warp.outputs.target }}-${{ matrix.python-version }}-"
            )


def test_scheduled_warp_cache_is_save_only_after_tests():
    """Refresh compatible main caches without warming dependency checks."""
    workflows = release.ROOT / ".github/workflows"

    def steps(workflow, job):
        return yaml.safe_load((workflows / workflow).read_text())["jobs"][job][
            "steps"
        ]

    source = steps("pypi.yml", "source-tests")
    latest = steps("latest-dependencies.yml", "tests")
    (save,) = [s for s in latest if "actions/cache" in s.get("uses", "")]
    assert save["uses"] == "actions/cache/save@v6"
    assert save["continue-on-error"] is True
    identify = next(s for s in latest if s.get("id") == "warp")
    routine = next(s for s in source if s.get("id") == "warp")
    assert (
        identify["run"]
        == routine["run"]
        == "bash scripts/warp_cache_identity.sh"
    )
    assert (
        identify["if"]
        == save["if"]
        == (
            "github.event_name == 'schedule' && "
            "github.repository == 'uncscode/particula' && "
            "github.ref == 'refs/heads/main'"
        )
    )
    for name in ("Test package", "Test wall loss and examples"):
        test = next(s for s in latest if s.get("name") == name)
        assert latest.index(identify) < latest.index(test) < latest.index(save)
    restore = next(
        s["with"] for s in source if s.get("uses") == "actions/cache@v6"
    )
    assert save["with"]["path"] == restore["path"]
    prefix = restore["restore-keys"].splitlines()[0]
    assert save["with"]["key"] == (
        prefix + "${{ github.sha }}-${{ matrix.python-version }}"
    )
