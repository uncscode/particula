"""Exercise the PR and merge queue checks using the actual workflow steps."""

import http.client
import io
import json
import re
import runpy
import shutil
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"
RECHECK = (
    "needs.queue.result != 'success' || needs.queue.outputs.reuse != 'true'"
)
CHECKS = {
    "ci-tests": ("pypi", {"source-tests"}),
    "ci-packaging": (
        "pypi",
        {"release-plan", "qualify-candidates", "cpu-wheel"},
    ),
    "ci-plugins": ("pypi", {"validate"}),
    "ci-lint": ("lint", {"lint"}),
    "ci-docs": ("documentation", {"build", "study-tables"}),
}


@pytest.fixture(scope="module")
def workflows():
    """Load all workflows to catch duplicate check names across files."""
    return {
        path.stem: yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in WORKFLOWS.glob("*.y*ml")
    }


def _checkout(job):
    """Find the repository checkout, excluding external recipes."""
    return next(
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
        and "repository" not in step.get("with", {})
    )


def test_source_checkout_keeps_test_and_cache_inputs(workflows):
    """Run in the full examples shard so omitted source files are visible."""
    job = workflows["pypi"]["jobs"]["source-tests"]
    checkout = _checkout(job)["with"]
    assert checkout["sparse-checkout"] == (
        "${{ (github.event_name == 'pull_request' || github.event_name == 'merge_group') "
        '&& contains(fromJSON(\'["package","execution","remote"]\'), matrix.suite) '
        "&& env.SOURCE_PATHS || '' }}"
    )
    paths = set(job["env"]["SOURCE_PATHS"].splitlines())
    assert {
        ".github",
        "particula",
        "scripts",
        "docs/guide",
        "docs/data",
        "plugins/particula-helper",
    } <= paths
    root = WORKFLOWS.parents[1]
    for folder in ("docs", "examples_tests", "particula"):
        for path in (root / folder).rglob("*.py"):
            assert any(path.is_relative_to(root / p) for p in paths), path


def test_checkout_boundaries(workflows):
    """Keep release inputs, whole-tree checks and nightly jobs complete."""
    jobs = workflows["pypi"]["jobs"]
    for name in ("cpu-wheel", "release-plan", "validate", "slow-examples"):
        assert "sparse-checkout" not in _checkout(jobs[name]).get("with", {})
    for name in ("study-tables", "build"):
        step = _checkout(workflows["documentation"]["jobs"][name])
        assert "sparse-checkout" not in step["with"]
    for name, paths in (
        ("qualify-candidates", "'packages/particula-aiomfac'"),
        ("ci-tests", "env.COVERAGE_PATHS"),
    ):
        assert _checkout(jobs[name])["with"]["sparse-checkout"] == (
            "${{ (github.event_name == 'pull_request' || github.event_name == 'merge_group') "
            "&& " + paths + " || '' }}"
        )
    discovery = workflows["plugin-discovery"]["jobs"]["discovery"]
    assert _checkout(discovery)["with"]["sparse-checkout"] == (
        "${{ github.event_name == 'pull_request' && env.DISCOVERY_PATHS || '' }}"
    )


def test_checkout_transfer_limits(workflows):
    """Detect slow fetches without affecting later Git commands."""
    for name in (
        "pypi",
        "lint",
        "documentation",
        "queue-check",
        "plugin-discovery",
        "conda-feedstock",
        "aiomfac-reference",
    ):
        for job in workflows[name]["jobs"].values():
            steps = job.get("steps", [])
            for i, step in enumerate(steps):
                if not step.get("uses", "").startswith("actions/checkout@"):
                    continue
                assert step["env"]["GIT_HTTP_LOW_SPEED_LIMIT"] == "1024"
                assert step["env"]["GIT_HTTP_LOW_SPEED_TIME"] == (
                    "30" if name == "queue-check" else "90"
                )
                options = step.get("with", {})
                if "sparse-checkout" not in options and "filter" not in options:
                    continue
                if step.get("name") == "Retry checkout":
                    continue
                # Lazy blob downloads happen after checkout's fetch retry loop.
                assert step["id"] == "checkout" and "if" not in step
                assert step["continue-on-error"] is True
                retry = steps[i + 1]
                assert retry["if"] == "steps.checkout.outcome == 'failure'"
                assert retry["uses"] == step["uses"]
                assert retry["with"] == options
                assert not retry.get("continue-on-error")


def test_pip_cache_inputs_match_in_full_and_sparse_jobs(workflows):
    """Use the same dependency files even if website requirements are absent."""
    for workflow in ("pypi", "lint"):
        for job in workflows[workflow]["jobs"].values():
            for step in job.get("steps", []):
                options = step.get("with", {})
                if options.get("cache") == "pip":
                    assert options["cache-dependency-path"].splitlines() == [
                        ".github/ci-constraints.txt",
                        "pyproject.toml",
                    ]


@pytest.mark.parametrize("check", CHECKS)
def test_stable_check_on_every_change(workflows, check):
    """Even a docs-only PR must report the same checks as a merge group."""
    owner, dependencies = CHECKS[check]
    matches = [
        (filename, job)
        for filename, workflow in workflows.items()
        for key, job in workflow["jobs"].items()
        if job.get("name", key) == check
    ]
    assert len(matches) == 1
    filename, job = matches[0]
    assert filename == owner
    workflow = workflows[owner]
    triggers = workflow.get("on", workflow.get(True))
    for event in ("pull_request", "merge_group"):
        assert set(triggers[event]) == {"branches"}
        assert "main" in triggers[event]["branches"]
    assert "strategy" not in job
    condition = (
        "always() && (github.event_name == 'pull_request' || "
        "github.event_name == 'merge_group'"
    )
    if check == "ci-tests":
        condition += " || needs.source-tests.result != 'skipped'"
    else:
        assert len(job["steps"]) == 1
    assert job["if"] == condition + ")"
    assert set(job["needs"]) == dependencies
    assert not job.get("continue-on-error")
    for dependency in dependencies:
        assert not workflow["jobs"][dependency].get("continue-on-error")


def passes(job, **overrides):
    """Run the dependency check with GitHub job results substituted locally."""
    step = job["steps"][0]
    assert "if" not in step and not step.get("continue-on-error")
    assert step["shell"] == "bash"
    script = step["run"]
    for key in job["needs"]:
        script = script.replace(
            "${{ needs." + key + ".result }}", overrides.get(key, "success")
        )
    bash = shutil.which("bash")
    assert bash is not None
    result = subprocess.run(  # noqa: S603 - local check with synthetic job results
        [bash, "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        check=False,
    )
    return result.returncode == 0


@pytest.mark.parametrize("check", CHECKS)
def test_only_success_passes(workflows, check):
    """A failed matrix leg, cancellation or skip must block its check."""
    owner, dependencies = CHECKS[check]
    jobs = workflows[owner]["jobs"]
    gate = jobs[check]
    assert passes(gate)
    for dependency in dependencies:
        for outcome in ("failure", "cancelled", "skipped", ""):
            assert not passes(gate, **{dependency: outcome}), (
                dependency,
                outcome,
            )


def test_failed_plan_skips_build_and_qualification(workflows):
    """Check the cascade even when Linux wheel installation succeeds."""
    gate = workflows["pypi"]["jobs"]["ci-packaging"]
    assert not passes(
        gate,
        **{
            "release-plan": "failure",
            "qualify-candidates": "skipped",
        },
    )


def test_ci_constraints_cover_test_dependencies():
    """Keep exact pins compatible with the public requirements."""
    root = WORKFLOWS.parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    ci = root / ".github"
    pins = {}
    for line in (ci / "ci-constraints.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        pin = Requirement(line)
        name = canonicalize_name(pin.name)
        assert name not in pins and name != "particula"
        (spec,) = pin.specifier
        assert spec.operator == "==" and "*" not in spec.version
        pins[name] = spec.version

    requirements = list(project["dependencies"])
    for extra in (
        "dev",
        "data",
        "terrain",
        "gpu",
        "thermo",
        "hrrr",
        "ebas",
        "earthcare",
        "mcp",
    ):
        requirements.extend(project["optional-dependencies"][extra])
    requirements.extend((ci / "ci.in").read_text().splitlines())
    for line in requirements:
        if line and not line.startswith("#"):
            req = Requirement(line)
            assert pins[canonicalize_name(req.name)] in req.specifier, line


@pytest.mark.parametrize(
    ("workflow", "job"),
    [
        ("pypi", "source-tests"),
        ("pypi", "ci-tests"),
        ("lint", "lint"),
        ("documentation", "study-tables"),
    ],
)
def test_routine_installs_use_shared_constraints(workflows, workflow, job):
    """Use the same file on PRs, merge groups and main pushes."""
    config = workflows[workflow]
    triggers = config.get("on", config.get(True))
    for event in ("pull_request", "merge_group", "push"):
        assert "main" in triggers[event]["branches"]
    installs = [
        line
        for step in config["jobs"][job]["steps"]
        for line in step.get("run", "").splitlines()
        if "pip install" in line
    ]
    assert installs
    for line in installs:
        assert "pip install -c .github/ci-constraints.txt " in line


def test_latest_dependencies_are_independent(workflows):
    """A new dependency should surface failures outside the merge queue."""
    latest = workflows["latest-dependencies"]
    triggers = latest.get("on", latest.get(True))
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert triggers["schedule"][0]["cron"]
    assert latest["permissions"] == {"contents": "read"}
    assert "PIP_CONSTRAINT" not in str(latest)
    jobs = latest["jobs"]
    resolver = jobs["resolve"]["steps"][-1]["run"]
    assert "--upgrade" in resolver and "--no-build" in resolver
    assert "--extra mcp" in resolver
    assert ".github/ci-constraints.txt" not in resolver.split("diff -u")[0]
    propose = jobs["propose"]
    assert set(propose["needs"]) == {"resolve", "tests", "mypy"}
    for guard in (
        "!cancelled()",
        "github.event_name == 'schedule'",
        "github.repository == 'uncscode/particula'",
        "github.ref == 'refs/heads/main'",
        "needs.resolve.result == 'success'",
    ):
        assert guard in propose["if"]
    assert "pip install" not in str(propose)
    for key in ("resolve", "mypy", "tests"):
        assert "permissions" not in jobs[key]
        assert "secrets." not in str(jobs[key])
    for key in ("mypy", "tests", "propose"):
        assert "fromJSON(needs.resolve.outputs.pins)" in str(jobs[key])
    matrix = workflows["pypi"]["jobs"]["source-tests"]["strategy"]["matrix"]
    assert (
        jobs["tests"]["strategy"]["matrix"]["python-version"]
        == matrix["python-version"]
    )
    for key, command in (
        ("tests", "pytest particula -Werror"),
        ("mypy", "mypy particula/ --ignore-missing-imports"),
    ):
        job = jobs[key]
        assert job["needs"] == "resolve" and not job.get("continue-on-error")
        script = "\n".join(step.get("run", "") for step in job["steps"])
        assert 'pip install -c "$RUNNER_TEMP/latest.txt"' in script
        assert "pip check" in script
        assert command in script
        if key == "tests":
            assert re.search(r"\.\[[^\]]*\bmcp\b[^\]]*\]", script)


def test_queue_runs_on_trusted_code_after_checks_or_review(workflows):
    """A late approval must trigger a fresh lookup after the check ends."""
    review = workflows["ci-pins-review"]
    assert review["permissions"] == {}
    assert "pull_request_review" in review.get("on", review.get(True))
    assert "approved" in review["jobs"]["approved"]["if"]
    workflow = workflows["queue-ci-pins"]
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_run", "schedule"}
    assert triggers["schedule"] == [{"cron": "23 * * * *"}]
    completed = triggers["workflow_run"]
    assert completed["types"] == ["completed"]
    assert completed["branches"] == ["automation/ci-pins-update-*"]
    assert set(completed["workflows"]) == {
        workflows[key]["name"]
        for key in (
            "pypi",
            "lint",
            "documentation",
            "plugin-discovery",
            "ci-pins-review",
        )
    }
    queue = workflow["jobs"]["queue"]
    assert "github.event_name == 'schedule'" in queue["if"]
    assert "github.ref == 'refs/heads/main'" in queue["if"]
    assert queue["steps"][0]["with"]["ref"] == "refs/heads/main"
    assert "head_repository.full_name == github.repository" in queue["if"]
    assert "download-artifact" not in str(queue)


def test_automatic_wheels_only_run_on_ubuntu(workflows):
    """Keep all supported Python versions on PRs and merge groups."""
    jobs = workflows["pypi"]["jobs"]
    assert "cpu-wheel-optional" not in jobs
    linux = jobs["cpu-wheel"]
    assert linux["if"] == (
        "github.event_name == 'pull_request' || github.event_name == 'merge_group'"
    )
    assert linux["runs-on"] == "${{ matrix.os }}"
    assert linux["strategy"]["matrix"] == {
        "os": ["ubuntu-latest"],
        "python-version": jobs["source-tests"]["strategy"]["matrix"][
            "python-version"
        ],
    }


def test_cross_platform_wheels_are_manual_only(workflows):
    """Each platform can run independently or together on manual dispatch."""
    workflow = workflows["wheel-checks"]
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_dispatch"}
    platform = triggers["workflow_dispatch"]["inputs"]["platform"]
    assert platform["type"] == "choice"
    assert set(platform["options"]) == {"both", "macOS", "Windows"}
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert set(jobs) == {"macos", "windows"}
    for name in ("macOS", "Windows"):
        job = jobs[name.lower()]
        assert job["runs-on"] == f"{name.lower()}-latest"
        assert job["if"] == (
            f"inputs.platform == 'both' || inputs.platform == '{name}'"
        )
        assert "needs" not in job
        _, setup, check = job["steps"]
        assert setup["with"]["python-version"] == "3.12"
        assert check["shell"] == "bash"
        assert check["run"].splitlines() == [
            "python -m pip wheel --no-deps -w wheel .",
            "python scripts/check_install_profiles.py wheel/*.whl",
        ]


def test_theory_browser_runs_after_full_build(workflows):
    """Exercise both PR bases and keep full nightly and release coverage."""
    workflow = workflows["documentation"]
    triggers = workflow.get("on", workflow.get(True))
    assert triggers["schedule"] and "workflow_dispatch" in triggers
    assert "published" in triggers["release"]["types"]
    assert "schedule" in workflow["concurrency"]["group"]
    steps = workflow["jobs"]["build"]["steps"]
    (browser,) = [s for s in steps if "run test:theory" in s.get("run", "")]
    assert not browser.get("continue-on-error")
    assert browser["if"] == RECHECK
    assert any(
        "npm --prefix website run build" in step.get("run", "")
        for step in steps[: steps.index(browser)]
    )
    assert browser["env"]["THEORY_BASE_SHA"] == (
        "${{ github.event.pull_request.base.sha || "
        "github.event.merge_group.base_sha || github.event.before }}"
    )
    deploy = workflow["jobs"]["deploy"]["if"]
    assert "schedule" not in deploy and "release" not in deploy


@pytest.mark.parametrize(
    "name",
    ["development-preview", "documentation", "plugin-discovery", "stale"],
)
def test_local_nightly_schedules(workflows, name):
    """Keep these four daily workflows at 11 PM Denver time across DST."""
    workflow = workflows[name]
    triggers = workflow.get("on", workflow.get(True))
    assert triggers["schedule"] == [
        {"cron": "0 23 * * *", "timezone": "America/Denver"}
    ]


def test_only_verified_main_pushes_skip_duplicate_jobs(workflows):
    """No path exclusions on PRs and no skipped production build or release."""
    for filename, job in (
        ("lint", "lint"),
        ("pypi", "source-tests"),
        ("documentation", "study-tables"),
    ):
        jobs = workflows[filename]["jobs"]
        check = jobs["queue"]
        assert check["uses"] == "./.github/workflows/queue-check.yml"
        assert check["permissions"] == {"contents": "read", "actions": "read"}
        assert check["if"] == (
            "github.event_name == 'push' && github.repository == 'uncscode/particula' "
            "&& github.ref == 'refs/heads/main'"
        )
        expected = ["queue", "priority"] if job == "source-tests" else "queue"
        assert jobs[job]["needs"] == expected
        assert f"!cancelled() && ({RECHECK})" in jobs[job]["if"]
    build = workflows["documentation"]["jobs"]["build"]
    assert build["needs"] == "queue" and build["if"] == "${{ !cancelled() }}"
    assert {
        step["name"] for step in build["steps"] if step.get("if") == RECHECK
    } == {
        "Test publishing infrastructure",
        "Check saved results and changed examples",
        "Check Theory sections in Chrome",
    }
    assert all(
        "if" not in step
        for step in build["steps"]
        if "run build" in step.get("run", "")
    )
    for job in ("release-plan", "validate"):
        assert "queue" not in workflows["pypi"]["jobs"][job]["if"]


def _condition(
    expression,
    event="pull_request",
    mode="trial",
    *,
    repo="uncscode/particula",
    head="uncscode/particula",
    **context,
):
    """Evaluate the trusted workflow's boolean and numeric guard subset."""
    pr = SimpleNamespace(
        head=SimpleNamespace(repo=SimpleNamespace(full_name=head))
    )
    expression = expression.removeprefix("${{").removesuffix("}}").strip()
    expression = expression.replace("&&", " and ").replace("||", " or ")
    return eval(  # noqa: S307 - static workflow expression, no builtins
        re.sub(r"!(?!=)", "not ", expression),
        {"__builtins__": {}},
        {
            "github": SimpleNamespace(
                event_name=event,
                repository=repo,
                event=SimpleNamespace(pull_request=pr),
            ),
            "vars": SimpleNamespace(CI_QUEUE_PRIORITY=mode),
            **context,
        },
    )


@pytest.mark.parametrize(
    ("event", "mode", "enabled"),
    [
        ("pull_request", "", False),
        ("pull_request", "other", False),
        ("pull_request", "observe", True),
        ("pull_request", "trial", True),
        ("merge_group", "trial", False),
        ("push", "trial", False),
        ("release", "trial", False),
        ("workflow_dispatch", "trial", False),
    ],
)
def test_priority_is_optional_and_pr_only(workflows, event, mode, enabled):
    """Keep all other jobs independent and never check out PR code here."""
    jobs = workflows["pypi"]["jobs"]
    priority = jobs["priority"]
    assert _condition(priority["if"], event, mode) is enabled
    assert priority["permissions"] == {"actions": "read"}
    assert priority["continue-on-error"] is True
    assert priority["timeout-minutes"] == 1
    assert [
        key for key, job in jobs.items() if "priority" in job.get("needs", [])
    ] == ["source-tests"]
    for step in priority["steps"]:
        assert "uses" not in step and "${{" not in step["run"]
    env = priority["steps"][0]["env"]
    assert env["GH_TOKEN"] == "${{ github.token }}"  # noqa: S105 - expression
    assert _condition(env["MODE"], event, mode) == mode


@pytest.mark.parametrize("mode", ["", "observe", "trial"])
def test_upstream_fork_only_observes(workflows, mode):
    """Even a hidden base variable must allow the read-only fork probe."""
    jobs = workflows["pypi"]["jobs"]
    priority = jobs["priority"]
    fork = "contributor/particula"
    assert _condition(priority["if"], mode=mode, head=fork)
    env = priority["steps"][0]["env"]
    assert _condition(env["MODE"], mode=mode, head=fork) == "observe"
    assert _limit(jobs, "trial-active", head=fork) == 12
    for event in ("merge_group", "push", "release", "workflow_dispatch"):
        assert not _condition(priority["if"], event, mode, head=fork)
    assert not _condition(
        priority["if"], mode="", head=fork, repo="other/particula"
    )
    assert not _condition(priority["if"], mode="", head="")


def _limit(
    jobs,
    decision,
    result="success",
    event="pull_request",
    outcome="success",
    head="uncscode/particula",
):
    """Follow the real step output through both workflow expressions."""
    probe = SimpleNamespace(
        outcome=outcome, outputs=SimpleNamespace(decision=decision)
    )
    output = _condition(
        jobs["priority"]["outputs"]["decision"],
        steps=SimpleNamespace(probe=probe),
    )
    priority = SimpleNamespace(
        result=result, outputs=SimpleNamespace(decision=output)
    )
    return _condition(
        jobs["source-tests"]["strategy"]["max-parallel"],
        event,
        head=head,
        needs=SimpleNamespace(priority=priority),
    )


def test_priority_fallbacks(workflows):
    """A failed, missing or skipped probe cannot restrict the matrix."""
    jobs = workflows["pypi"]["jobs"]
    for result in ("skipped", "failure", "cancelled", ""):
        assert _limit(jobs, "trial-active", result=result) == 12
        assert _limit(jobs, "trial-active", outcome=result) == 12
    for output in ("", "6", "unknown"):
        assert _limit(jobs, output) == 12
    for event in ("merge_group", "push", "release"):
        assert _limit(jobs, "trial-active", event=event) == 12


@pytest.mark.parametrize(
    ("event", "result", "reuse", "cancelled", "expected"),
    [
        ("pull_request", "skipped", "", False, True),
        ("merge_group", "skipped", "", False, True),
        ("pull_request", "skipped", "", True, False),
        ("push", "success", "true", False, False),
        ("push", "success", "", False, True),
        ("push", "failure", "true", False, True),
    ],
)
def test_source_guard(workflows, event, result, reuse, cancelled, expected):
    """Test the source condition without relying on any priority result."""
    queue = SimpleNamespace(result=result, outputs=SimpleNamespace(reuse=reuse))
    assert (
        _condition(
            workflows["pypi"]["jobs"]["source-tests"]["if"],
            event,
            needs=SimpleNamespace(queue=queue),
            cancelled=lambda: cancelled,
        )
        is expected
    )


def _run(**fields):
    return {
        "event": "merge_group",
        "repository": {"full_name": "uncscode/particula"},
        "head_branch": "gh-readonly-queue/main/pr-123-" + "a" * 40,
        "head_sha": "b" * 40,
        "path": ".github/workflows/pypi.yml",
        "status": "queued",
        "conclusion": None,
        **fields,
    }


@pytest.mark.parametrize(
    ("runs", "mode", "reason", "proposed", "selected"),
    [
        ([], "trial", "idle", 12, 12),
        ([_run()], "trial", "active", 6, 6),
        (
            [
                _run(
                    status="in_progress",
                    path=".github/workflows/documentation.yml",
                )
            ],
            "trial",
            "active",
            6,
            6,
        ),
        (
            [_run(), _run(path=".github/workflows/lint.yml")],
            "trial",
            "active",
            6,
            6,
        ),
        (
            [_run(status="completed", conclusion="success")],
            "trial",
            "idle",
            12,
            12,
        ),
        (
            [
                _run(path=".github/workflows/other.yml"),
                _run(head_branch="gh-readonly-queue/staging/pr-12-" + "a" * 40),
            ],
            "trial",
            "idle",
            12,
            12,
        ),
        ([_run()], "observe", "active", 6, 12),
        ([_run()], "disabled", "disabled", 12, 12),
        ([_run(), {}], "trial", "unknown", 12, 12),
        ([_run(head_sha="bad")], "trial", "unknown", 12, 12),
        ([_run(), _run(head_branch="main")], "trial", "unknown", 12, 12),
        ([_run(status="completed")], "trial", "unknown", 12, 12),
        *[
            (
                [_run(), _run(status="completed", conclusion=conclusion)],
                "trial",
                "unknown",
                12,
                12,
            )
            for conclusion in ("", "unexpected")
        ],
        (
            [_run(status="completed", conclusion="cancelled"), _run()],
            "trial",
            "active",
            6,
            6,
        ),
        ([_run(conclusion="success")], "trial", "unknown", 12, 12),
        ([_run(path=".github/workflows/lint.yml")], "trial", "active", 6, 6),
        (
            [_run(repository={"full_name": "other/repo"})],
            "trial",
            "unknown",
            12,
            12,
        ),
        ([_run(event="pull_request")], "trial", "unknown", 12, 12),
        ([_run(status="unexpected")], "trial", "unknown", 12, 12),
        *[
            (rows, "trial", reason, slots, slots)
            for status in ("requested", "pending", "waiting")
            for rows, reason, slots in (
                ([_run(status=status)], "idle", 12),
                ([_run(), _run(status=status)], "active", 6),
                (
                    [_run(), _run(status=status, conclusion="success")],
                    "unknown",
                    12,
                ),
            )
        ],
        ("mismatch", "trial", "unknown", 12, 12),
        ("pagination", "trial", "unknown", 12, 12),
        ("malformed", "trial", "unknown", 12, 12),
        ("denied", "trial", "unknown", 12, 12),
        ("timeout", "trial", "unknown", 12, 12),
    ],
)
def test_priority_snapshot(
    workflows, tmp_path, monkeypatch, runs, mode, reason, proposed, selected
):
    """Run the inline script with a single stubbed Actions request."""
    jobs = workflows["pypi"]["jobs"]
    step = jobs["priority"]["steps"][0]
    script = tmp_path / "probe.py"
    script.write_text(step["run"])
    summary, output = tmp_path / "summary", tmp_path / "output"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_REPOSITORY", "uncscode/particula")
    monkeypatch.setenv("MODE", mode)
    monkeypatch.setenv("GH_TOKEN", "fixture")

    rows = runs if isinstance(runs, list) else [_run()]
    data = {"workflow_runs": rows, "total_count": len(rows)}
    if runs == "mismatch":
        data["workflow_runs"] = []
    response = io.BytesIO(
        b"{" if runs == "malformed" else json.dumps(data).encode()
    )
    response.status = 403 if runs == "denied" else 200
    response.getheader = Mock(
        return_value='rel="next"' if runs == "pagination" else ""
    )
    connection = Mock()
    monkeypatch.setattr(http.client, "HTTPSConnection", connection)
    client = connection.return_value
    client.getresponse.return_value = response
    if runs == "timeout":
        client.getresponse.side_effect = TimeoutError

    runpy.run_path(str(script))
    if reason == "disabled":
        connection.assert_not_called()
    else:
        connection.assert_called_once_with("api.github.com", timeout=5)
        client.request.assert_called_once()
        method, path = client.request.call_args.args
        assert method == "GET"
        url = urlsplit(path)
        assert url.path == "/repos/uncscode/particula/actions/runs"
        query = parse_qs(url.query)
        assert query["event"] == ["merge_group"]
        assert query["created"][0].startswith(">=")
        assert query["per_page"] == ["100"] and "status" not in query
    outputs = dict(
        line.split("=", 1) for line in output.read_text().splitlines()
    )
    assert _limit(jobs, outputs["decision"]) == selected
    steps = SimpleNamespace(
        probe=SimpleNamespace(outputs=SimpleNamespace(**outputs))
    )
    markers = [
        s["name"]
        for s in jobs["priority"]["steps"][1:]
        if _condition(s["if"], steps=steps)
    ]
    assert (
        markers == [f"Queue snapshot {reason}"]
        if reason != "disabled"
        else not markers
    )
    assert re.fullmatch(
        rf"Proposed {proposed}, selected {selected} \({reason}, [0-9]+\.[0-9]{{2}} s\)\n",
        summary.read_text(),
    )
