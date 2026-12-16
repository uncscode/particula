"""Regressions for version gating and isolated release-test staging."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tomllib
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner(monkeypatch):
    """Load the standalone runner without changing package import paths."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "conda_feedstock_runner", SCRIPTS / "conda_feedstock.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("base", "head", "changed"),
    [
        ('__version__ = "0.2.13"', '__version__ = "0.2.14"', True),
        ('__version__ = "0.2.13"', '__version__ = "0.3.0"', True),
        ('__version__ = "0.2.13"', "__version__ = '0.2.13'", False),
        (
            '__version__ = "0.2.13"',
            'import nonexistent\n__version__ = "0.2.13"\nraise RuntimeError()',
            False,
        ),
    ],
)
def test_only_version_value_changes_enable_build(runner, base, head, changed):
    """Other initializer edits do not run the expensive conda job."""
    assert runner.version_changed(base, head) is changed


@pytest.mark.parametrize(
    "source",
    [
        "",
        "__version__ = make_version()",
        "__version__ = 3",
        '__version__ = ""',
        '__version__ = "1"\n__version__ = "2"',
    ],
)
def test_version_gate_rejects_ambiguous_or_nonliteral_versions(runner, source):
    """Unknown version forms fail rather than silently skipping validation."""
    with pytest.raises(ValueError):
        runner.read_version(source)


def test_version_gate_writes_action_output(runner, monkeypatch, tmp_path):
    """The PR comparison forwards the exact changed result to the build job."""
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(runner.shutil, "which", lambda _: "/mock/git")
    responses = iter(
        ["ancestor-sha\n", '__version__ = "0.2.13"', '__version__ = "0.2.14"']
    )
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=next(responses))

    monkeypatch.setattr(runner.subprocess, "run", run)
    assert runner.check_version("base-sha", "head-sha")
    assert output.read_text() == "changed=true\n"
    assert commands == [
        ["/mock/git", "merge-base", "base-sha", "head-sha"],
        ["/mock/git", "show", "ancestor-sha:particula/__init__.py"],
        ["/mock/git", "show", "head-sha:particula/__init__.py"],
    ]


@pytest.mark.parametrize(
    "path",
    [
        "particula/execution/tests/gpu_coupled_test.py",
        "particula/example/tests/future_fixture.py",
        "particula/integration_tests/future_test.py",
        "scripts/check_feedstock_contract.py",
        "scripts/tests/new_test.py",
        ".github/workflows/pypi.yml",
        "docs/guide/data-model/index.md",
        "conda/README.md",
        "conda/full-test.yaml",
        "examples_tests/new_example_test.py",
        "docs/studies/examples/particle-processes/sources-and-dilution/cpu_dilution.py",
    ],
)
def test_contract_without_build(runner, path):
    """Scientific and infrastructure tests keep the inexpensive contract."""
    assert runner.change_gates([path]) == (True, False)


def test_build_always_includes_contract(runner):
    """Cover both known resources and future archives before registration."""
    for path in (
        *runner.BUILD_PATHS,
        *runner.study_inputs(SCRIPTS.parent),
        "conda/recipe/meta.yaml",
        "conda/recipe/conda_build_config.yaml",
        "particula/_pytest_support.py",
        "particula/recipes/conftest.py",
        "particula/recipes/tests/conftest.py",
        "scripts/gpu_studies/cases.py",
        "particula/recipes/tests/isothermal_test.py",
        "particula/flow/kinematic/data/column_profile.csv",
        "website/public/study-data/rosati-salt/figure-data.zip",
        "website/public/study-data/future/nested/input.zip",
    ):
        assert runner.change_gates([path]) == (True, True), path
    assert runner.change_gates(["scripts/tests/a.py", "license"]) == (
        True,
        True,
    )


def test_unrelated_changes_need_neither_job(runner):
    """Non-version initializer edits and unrelated prose remain cheap."""
    assert runner.change_gates(
        ["readme.md", "particula/__init__.py", "todo_fix.md"]
    ) == (False, False)


@pytest.mark.parametrize(
    ("path", "version", "outputs"),
    [
        ("conda/recipe/meta.yaml", "0.2.14", ("true", "true")),
        ("particula/tests/test.py", "0.2.14", ("true", "false")),
        ("particula/__init__.py", "0.2.15", ("true", "true")),
        ("particula/__init__.py", "0.2.14", ("false", "false")),
    ],
)
def test_three_dot_outputs(
    runner, monkeypatch, tmp_path, path, version, outputs
):
    """Workflow outputs keep build and contract decisions independent."""
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(runner.shutil, "which", lambda _: "/mock/git")
    responses = iter(
        [
            "ancestor-sha\n",
            '__version__ = "0.2.14"',
            f'__version__ = "{version}"',
            f"{path}\0",
        ]
    )
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=next(responses)),
    )
    runner.check_version("base", "head", include_release_inputs=True)
    assert output.read_text() == f"changed={outputs[0]}\nbuild={outputs[1]}\n"


def test_workflow_triggers_cover_release_gate_inputs(runner):
    """Inputs recognized by the gate must first trigger the Actions workflow."""
    workflow = yaml.safe_load(
        (SCRIPTS.parent / ".github/workflows/conda-feedstock.yml").read_text(),
    )
    # PyYAML's YAML 1.1 resolver reads the unquoted Actions `on` key as True.
    events = workflow.get("on", workflow.get(True))
    patterns = events["pull_request"]["paths"]
    for path in (
        *runner.RELEASE_PATHS,
        *runner.study_inputs(SCRIPTS.parent),
        runner.VERSION_PATH,
        "website/public/study-data/future/new.zip",
        "particula/execution/tests/fixture.npy",
        "examples_tests/future_test.py",
        "particula/flow/kinematic/data/new_profile.csv",
        "conda/recipe/meta.yaml",
        "scripts/tests/new_test.py",
        "docs/guide/data-model/index.md",
    ):
        assert any(fnmatchcase(path, pattern) for pattern in patterns), path

    jobs = workflow["jobs"]
    for name, output in (
        ("feedstock-contract", "contract"),
        ("conda-build", "build"),
    ):
        assert jobs[name]["needs"] == "version-change"
        assert jobs[name]["if"] == (
            f"github.event_name == 'workflow_dispatch' || needs.version-change.outputs.{output} == 'true'"
        )
    assert jobs["version-change"]["outputs"] == {
        "contract": "${{ steps.version.outputs.changed }}",
        "build": "${{ steps.version.outputs.build }}",
    }


def test_sparse_gate_can_classify_registered_inputs(tmp_path):
    """Exercise the gate with only the files requested by Actions."""
    workflow = yaml.safe_load(
        (SCRIPTS.parent / ".github/workflows/conda-feedstock.yml").read_text()
    )
    checkout = workflow["jobs"]["version-change"]["steps"][0]["with"]
    assert checkout["fetch-depth"] == 0
    assert checkout["sparse-checkout-cone-mode"] is False
    for pattern in checkout["sparse-checkout"].splitlines():
        relative = pattern.removeprefix("/")
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SCRIPTS.parent / relative, target)
    # No site packages or ambient PYTHONPATH can supply missing gate inputs.
    result = subprocess.run(  # noqa: S603 - local release helper
        [
            sys.executable,
            "-ES",
            "-c",
            "import conda_feedstock as gate; "
            "print(gate.change_gates(['scripts/gpu_studies/cases.py']))",
        ],
        cwd=tmp_path / "scripts",
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "(True, True)"


@pytest.mark.parametrize("dispatch", [False, True])
def test_build_workflow_command(tmp_path, dispatch):
    """Exercise the real shell switch and ensure tee propagates a build failure."""
    workflow = yaml.safe_load(
        (SCRIPTS.parent / ".github/workflows/conda-feedstock.yml").read_text()
    )
    steps = workflow["jobs"]["conda-build"]["steps"]
    (step,) = [
        step
        for step in steps
        if "scripts/conda_feedstock.py" in step.get("run", "")
    ]
    assert (
        step["env"]["FULL"] == "${{ github.event_name == 'workflow_dispatch' }}"
    )
    # Stand in for the expensive command and record exactly what CI supplied.
    shell = shutil.which("bash")
    assert shell
    result = subprocess.run(  # noqa: S603 - repository workflow step
        [shell, "-ec", 'python() { echo "$@"; return 7; }\n' + step["run"]],
        env={
            **os.environ,
            "FULL": str(dispatch).lower(),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            "RUNNER_TEMP": str(tmp_path),
            "SETUP_START": "0",
        },
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 7
    assert (tmp_path / "conda.log").read_text().strip() == (
        "scripts/conda_feedstock.py" + (" --full" if dispatch else "")
    )


def test_local_recipe_matches_base_and_console_scripts(runner):
    """Require exact CPU dependencies and noarch launchers independent of drift."""
    import check_feedstock_contract as contract

    root = SCRIPTS.parent
    metadata = tomllib.loads((root / "pyproject.toml").read_text())
    project = metadata["project"]
    recipe = (root / "conda/recipe/meta.yaml").read_text()
    config = yaml.safe_load(
        (root / "conda/recipe/conda_build_config.yaml").read_text()
    )
    (minimum,) = config["python_min"]
    assert project["requires-python"] == f">={minimum}"
    requirements = contract._literal_mapping(recipe, "requirements")
    (backend,) = metadata["build-system"]["requires"]
    assert sorted(requirements["host"]) == sorted(
        ["python {{ python_min }}", "pip", backend.replace("_", "-")]
    )
    assert (
        "  script: {{ PYTHON }} -m pip install . -vv --no-deps --no-build-isolation"
        in recipe.splitlines()
    )
    assert sorted(requirements["run"]) == sorted(
        [
            "python >={{ python_min }}",
            *(
                dep.lower().replace(">=", " >=")
                for dep in project["dependencies"]
            ),
        ]
    )
    entries = contract._literal_mapping(recipe, "build")["entry_points"]
    assert sorted(entries) == sorted(
        f"{name} = {target}" for name, target in project["scripts"].items()
    )
    assert set(project["scripts"]) == {
        "particula",
        "particula-data",
        "particula-docs",
        "particula-compute",
    }


@pytest.mark.parametrize("full", [False, True])
def test_staged_recipe_commands(runner, tmp_path, full):
    """Manual tests change only the literal test mapping in the staged copy."""
    import check_feedstock_contract as contract

    recipe = tmp_path / "recipe"
    runner.stage_recipe(recipe, full=full)
    staged = (recipe / "meta.yaml").read_text()
    original = (SCRIPTS.parent / "conda/recipe/meta.yaml").read_text()
    assert (
        staged.split("test:")[0].strip() == original.split("test:")[0].strip()
    )
    assert staged.split("about:")[1] == original.split("about:")[1]
    base = "python scripts/run_release_tests.py --installed"
    requires = ["python {{ python_min }}", "pytest", "pip"]
    inputs = ["pyproject.toml", "conftest.py", "scripts/run_release_tests.py"]
    commands = [base + " --suite smoke"]
    if full:
        requires.append("warp-lang >=1.11")
        inputs.extend(
            ["particula", *runner.CPU_EXAMPLES, *runner.CPU_EXAMPLE_TESTS]
        )
        commands = [base, base + " --suite examples"]
    assert contract.test_contract(staged) == {
        "requires": sorted(requires),
        "source_files": sorted(inputs),
        "commands": commands,
    }
    for path in inputs:
        assert (SCRIPTS.parent / path).exists(), path


def test_recipe_declared_inputs_exist_in_staged_source(runner, tmp_path):
    """Exercise the larger manual recipe against a staged source tree."""
    import check_feedstock_contract as contract

    source = tmp_path / "source"
    required = (
        "particula/__init__.py",
        "particula/conftest.py",
        "particula/tests/example_test.py",
        "pyproject.toml",
        "conftest.py",
        "readme.md",
        "license",
        "_particula_build.py",
        "particula_docs.py",
        "docs/guide/index.md",
        "docs/studies/unlisted.py",
        "docs/data/reference.csv",
        "scripts/fixture.py",
        "scripts/study_downloads.py",
        "website/examples.json",
        "scripts/run_release_tests.py",
        *runner.CPU_EXAMPLES,
        *runner.CPU_EXAMPLE_TESTS,
    )
    for relative in required:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    (source / "website/examples.json").write_text(
        '{"demo": {"inputs": ["scripts/fixture.py", "docs/data/reference.csv"]}}'
    )
    excluded = (
        "docs/Features/planning.md",
        "docs/guide/__pycache__/cache.pyc",
        "examples_tests/unlisted_test.py",
        ".opencode/plan.md",
    )
    for relative in excluded:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("not a release input")
    staged = tmp_path / "staged"
    runner.stage_source(source, staged)
    recipe = (SCRIPTS.parent / "conda/full-test.yaml").read_text()
    for relative in contract.test_contract(recipe)["source_files"]:
        assert (staged / relative).exists(), relative
    assert not any((staged / relative).exists() for relative in excluded)
    assert all((staged / relative).is_file() for relative in required)


def test_installed_suite_requires_all_package_test_inputs(tmp_path):
    """A missing fixture fails even if all of its test modules were shipped."""
    import run_release_tests as release

    source = tmp_path / "source"
    installed = tmp_path / "installed"
    inputs = (
        "conftest.py",
        "integration_tests/process_test.py",
        "gas/tests/gas_test.py",
        "gas/tests/fixtures/reference.csv",
    )
    for relative in inputs:
        for folder in (source, installed):
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    release.check_installed_test_inputs(source, installed)
    for relative in inputs:
        path = installed / relative
        path.unlink()
        with pytest.raises(FileNotFoundError, match=relative):
            release.check_installed_test_inputs(source, installed)
        path.touch()


def test_missing_package_is_an_error_instead_of_silent_skip(tmp_path):
    """A missing package test tree must not produce an empty release suite."""
    import run_release_tests as release

    with pytest.raises(FileNotFoundError):
        release.check_installed_test_inputs(tmp_path / "absent", tmp_path)


def test_release_counts_match_pytest_final_categories(runner, capsys):
    """Only terminal results count; successful calls may later be skipped."""
    import run_release_tests as release

    stats = {
        "passed": [object()] * 2,
        "skipped": [object()] * 3,
        "error": [object()],
    }
    session = SimpleNamespace(
        config=SimpleNamespace(
            pluginmanager=SimpleNamespace(
                getplugin=lambda _: SimpleNamespace(stats=stats)
            )
        )
    )
    report = release.Report()
    report.pytest_deselected([object()] * 4)
    report.pytest_sessionfinish(session, 1)
    assert report.counts == dict(
        collected=0, deselected=4, passed=2, skipped=3, failed=0, errors=1
    )
    assert '"passed": 2' in capsys.readouterr().out
