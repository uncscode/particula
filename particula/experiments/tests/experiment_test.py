"""Scientific and admission checks for the local experiment boundary."""

import hashlib
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import particula as par
from particula.execution.analysis_io import load_analysis
from particula.experiments import ExperimentError, ExperimentPlan, local
from particula.recipes import load_aerosol, resolve_simulation, save_aerosol
from particula.recipes.tests.brownian_test import (
    check_tutorial_history,
    direct_history,
)
from particula.remote import ComputeClient

DOCUMENT = Path(__file__).parents[1] / "examples" / "brownian.json"


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    """Keep every test in its own caller directory."""
    monkeypatch.chdir(tmp_path)


def _experiment(duration="10 s", **parameters):
    experiment = par.Experiment(
        name="brownian_tutorial",
        profile="tutorial-v1",
        duration=duration,
        aerosol=par.Lognormal(
            **{
                "geometric_std": 1.5,
                "number_density": "10000 /cm^3",
                **parameters,
            }
        ),
    )
    experiment.add_case("coagulation_only", [par.BrownianCoagulation()])
    return experiment


def _tutorial():
    return _experiment(median_diameter="160 nm")


def test_plan_equivalence(monkeypatch):
    """Unit aliases keep one resolved identity and independent submissions."""

    def forbid(*args, **kwargs):
        pytest.fail("planning must not construct a scientific strategy")

    monkeypatch.setattr(par.dynamics.CoagulationFactory, "get_strategy", forbid)
    monkeypatch.setattr(
        par.dynamics.BrownianCoagulationStrategy, "__init__", forbid
    )
    experiment = _tutorial()
    assert json.loads(experiment.to_json()) == json.loads(DOCUMENT.read_bytes())
    plans = [
        e.plan()
        for e in (
            experiment,
            par.Experiment.from_json(experiment.to_json()),
            _experiment(median_diameter="1.6e-7 m", number_density="1e10 /m^3"),
            _experiment(median_radius="80 nm"),
        )
    ]
    assert len({p.handle for p in plans}) == len(plans)
    baseline = plans[0].summary
    assert baseline["estimates"]["slot_pair_steps"] == 2_250_000
    assert baseline["estimates"]["output_bytes"] == 26752
    assert baseline["records"] == 11
    assert baseline["assumptions"]["tutorial-v1"]["radius_bounds_m"] == [
        1e-8,
        1e-5,
    ]
    assert baseline["assumptions"]["user_si"] == {
        "median_radius_m": 80e-9,
        "number_density_m3": 1e10,
        "geometric_std": 1.5,
        "duration_s": 10.0,
    }
    assert baseline["assumptions"]["tutorial-v1"]["volume_m3"] == 0.25
    assert baseline["runnable"]
    for plan in plans:
        assert not (plan.directory / "runs").exists()
        for key in ("assumptions", "aerosol_sha256", "scientific_sha256"):
            assert plan.summary[key] == baseline[key]
        files = plan.directory / "files"
        assert (files / "simulation.json").read_bytes() == (
            plans[0].directory / "files" / "simulation.json"
        ).read_bytes()
        initial = load_aerosol(files / "initial.aerosol")
        particles = initial.particles
        np.testing.assert_allclose(
            particles.radii[0], np.logspace(-8, -5, 150), rtol=1e-14, atol=0
        )
        np.testing.assert_allclose(
            particles.population.sum(), 2.5e9, rtol=1e-14, atol=0
        )
        moment = (
            4
            * math.pi
            / 3
            * 1000
            * 1e10
            * (80e-9) ** 3
            * math.exp(4.5 * math.log(1.5) ** 2)
        )
        inventory = (particles.population * particles.masses[..., 0]).sum()
        assert inventory / 0.25 == pytest.approx(moment, rel=2e-7, abs=0)


def test_grid_moment_and_legacy_counts():
    """Quantify clipping despite renormalization and compare both count orders."""
    target = (
        4
        * math.pi
        / 3
        * 1000
        * 1e10
        * (80e-9) ** 3
        * math.exp(4.5 * math.log(1.5) ** 2)
    )
    for bins, high in ((150, 1e-5), (299, 1e-5), (597, 1e-5), (150, 160e-9)):
        radii = np.logspace(-8, math.log10(high), bins)
        # Original tutorial distributes density first, then applies volume.
        density = par.particles.get_lognormal_pmf_distribution(
            x_values=radii,
            mode=np.array([80e-9]),
            geometric_standard_deviation=np.array([1.5]),
            number_of_particles=np.array([1e10]),
        )
        assert density.sum() == pytest.approx(1e10, rel=1e-14)
        mass = 4 * math.pi / 3 * 1000 * np.dot(density, radii**3)
        if high == 160e-9:
            assert mass < 0.75 * target
            continue
        assert mass == pytest.approx(target, rel=2e-7, abs=0)
        if bins == 150:
            plan = _tutorial().plan()
            state = load_aerosol(plan.directory / "files/initial.aerosol")
            np.testing.assert_allclose(
                state.particles.population[0],
                density * 0.25,
                rtol=2e-14,
                atol=0,
            )


@pytest.mark.parametrize("duration", ["27592.1 s", "27593 s"])
def test_last_history_record(duration):
    """A partial or full last second occupies the final available row."""
    experiment = _experiment(duration, median_radius="80 nm")
    assert experiment.validate() == []
    review = experiment.plan().summary
    assert review["records"] == 27_594
    assert review["estimates"]["output_bytes"] == 27_594 * 2432
    assert not review["runnable"]


@pytest.mark.parametrize(
    ("duration", "reason"),
    [
        ("27593.1 s", "64 MiB"),
        ("99999 s", "64 MiB"),
        ("99999.1 s", "record limit"),
        ("100000 s", "record limit"),
    ],
)
def test_history_rejected_before_staging(duration, reason):
    """Count the final step even when it falls between observations."""
    experiment = _experiment(duration, median_radius="80 nm")
    assert reason in experiment.validate()[0]
    with pytest.raises(ValueError, match=reason):
        experiment.plan()
    assert not Path(".artifacts").exists()


def test_resource_admission_warning():
    """A dense mode can fit the budget without a suitable integration step."""
    plan = _experiment(median_radius="80 nm", number_density="1e15 /m^3").plan()
    assert plan.summary["runnable"]
    assert any(
        "0.1 s" in w and "smaller" in w for w in plan.summary["warnings"]
    )


def test_planning_only():
    """Six hours is accepted for identity comparison only."""
    plans = [
        _experiment(time, median_radius="80 nm").plan()
        for time in ("6 hours", "360 min", "21600 s")
    ]
    assert len({p.summary["scientific_sha256"] for p in plans}) == 1
    for plan in plans:
        assert plan.summary["estimates"]["total_substeps"] == 216000
        assert not plan.summary["runnable"]
        with pytest.raises(ExperimentError, match="limit"):
            plan.run()
        assert not (plan.directory / "runs").exists()


@pytest.mark.parametrize("key", ["slot_pair_steps", "output_bytes"])
def test_independent_admission_bounds(monkeypatch, key):
    """A small history cannot substitute for a bounded pair count."""
    plan = _tutorial().plan()
    monkeypatch.setitem(local._LIMITS, key, local._LIMITS[key] - 1)
    with pytest.raises(ExperimentError, match="limit"):
        plan.run()
    assert not (plan.directory / "submitted").exists()


@pytest.mark.parametrize(
    "values",
    [
        {"geometric_std": 1},
        {"geometric_std": True},
        {"geometric_std": math.nan},
        {"geometric_std": math.inf},
        {"geometric_std": 1.01},
        {"geometric_std": 2},
        {"median_radius": "5e-6 m"},
        {"median_radius": "0 nm"},
        {"number_density": "1 kg"},
        {"number_density": "1e999 /m^3"},
        {"number_density": "1e308 /m^3"},
        {"number_density": False},
        {"median_radius": "NaN m"},
        {"median_radius": "80 s"},
        {"median_diameter": "160 nm"},
        {"duration": "0.15 s"},
        {"duration": "10.00000000000000000000000000001 s"},
        {"duration": "1 day"},
        {"duration": True},
        {"duration": "0 s"},
    ],
)
def test_invalid(values):
    """Refuse invalid dimensions, tails, unresolved peaks and fractional steps."""
    experiment = _experiment(**{"median_radius": "80 nm", **values})
    assert experiment.validate()
    with pytest.raises(ValueError):
        experiment.plan()
    assert not Path(".artifacts").exists()


def test_clarify():
    """Missing size convention and width must be reported together."""
    experiment = _experiment(geometric_std=None)
    issues = experiment.validate()
    assert len(issues) == 2
    assert "median_radius" in issues[0] and "median_diameter" in issues[0]
    assert "geometric_std" in issues[1]
    assert par.Experiment.from_json(experiment.to_json()).validate() == issues
    with pytest.raises(ValueError, match="median_diameter.*geometric_std"):
        experiment.plan()
    assert not Path(".artifacts").exists()


def test_closed_description():
    """Reject extra physics, path-like names and duplicate JSON keys."""
    for changes in (
        {"script": "evil.py"},
        {"name": "../case"},
        {"profile": "other"},
        {"processes": {"coagulation": {"type": "wall_loss", "parameters": {}}}},
        {"cases": {"a": ["coagulation"], "b": ["coagulation"]}},
        {"integration": {"duration": "1 s", "target": "remote"}},
    ):
        with pytest.raises(ValueError):
            par.Experiment.from_json(
                json.dumps({**json.loads(DOCUMENT.read_bytes()), **changes})
            ).plan()
    with pytest.raises(ValueError, match="duplicate"):
        par.Experiment.from_json('{"name":"a","name":"b"}')
    with pytest.raises(ValueError):
        _tutorial().add_case("b", [par.BrownianCoagulation()])
    with pytest.raises(ValueError):
        ExperimentPlan("../case", "0" * 64).run()
    assert not Path(".artifacts").exists()


@pytest.mark.parametrize(
    "path",
    [
        "experiment.json",
        "review.json",
        "job.json",
        "files/initial.aerosol",
        "files/simulation.json",
    ],
)
def test_stale(path):
    """Approval covers the request and assumptions as well as both inputs."""
    plan = _tutorial().plan()
    (plan.directory / path).write_bytes(b"changed")
    with pytest.raises(ExperimentError) as exc:
        plan.run()
    assert exc.value.code == "stale_plan"
    assert not (plan.directory / "runs").exists()


def test_reject_different_compute_plan(monkeypatch):
    """A retained run with identical science can have different resources."""
    plan = _tutorial().plan()
    client = ComputeClient(plan.directory / "runs")
    job = plan.summary["job"]
    job["resources"]["walltime_s"] = 45
    path = plan.directory / "other.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    other = client.request("plan", job=path)["result"]
    assert other["scientific_sha256"] == plan.summary["scientific_sha256"]
    assert other["plan_sha256"] != plan.summary["compute_plan_sha256"]
    response = client.request(
        "submit", job=path, plan_sha256=other["plan_sha256"]
    )
    assert response["ok"], response
    ref = response["result"]
    assert ref["submission_id"] == plan.handle

    original = ComputeClient.request

    def lookup_only(client, action, **kwargs):
        assert action == "lookup"
        return original(client, action, **kwargs)

    monkeypatch.setattr(ComputeClient, "request", lookup_only)
    with pytest.raises(ExperimentError) as exc:
        plan.inspect()
    assert exc.value.code == "integrity"
    assert exc.value.ids == {k: ref[k] for k in ("run_id", "attempt")}


@pytest.mark.parametrize(
    "field", ["submission_id", "plan_sha256", "scientific_sha256"]
)
def test_reject_mismatched_submit_reference(monkeypatch, field):
    """Stop before status or fetch and preserve the returned attempt IDs."""
    plan = _tutorial().plan()
    ref = {
        "run_id": "run",
        "attempt": "attempt",
        "submission_id": plan.handle,
        "plan_sha256": plan.summary["compute_plan_sha256"],
        "scientific_sha256": plan.summary["scientific_sha256"],
    }
    ref[field] = "changed"

    def submit_only(client, action, **kwargs):
        assert action == "submit"
        return {"ok": True, "result": ref}

    monkeypatch.setattr(ComputeClient, "request", submit_only)
    with pytest.raises(ExperimentError) as exc:
        plan.run()
    assert exc.value.code == "integrity"
    assert exc.value.ids == {"run_id": "run", "attempt": "attempt"}


def test_timeout(monkeypatch):
    """Compute's foreground deadline error retains attempt identity."""
    from particula.remote import _local

    def timeout(run, *args):
        raise subprocess.TimeoutExpired(
            "runner", run["job"]["resources"]["walltime_s"]
        )

    monkeypatch.setattr(_local, "_launch", timeout)
    plan = _tutorial().plan()
    with pytest.raises(ExperimentError) as exc:
        plan.run()
    assert exc.value.code == "timeout"
    assert exc.value.ids.keys() == {"run_id", "attempt"}
    with pytest.raises(ExperimentError) as recovered:
        plan.inspect()
    assert recovered.value.code == "timeout"
    assert exc.value.ids == recovered.value.ids


def test_unknown_without_reservation(monkeypatch):
    """A missing reservation after interruption never triggers another submit."""
    original = ComputeClient.request
    actions = []

    def interrupt(client, action, **kwargs):
        actions.append(action)
        if action == "submit":
            raise ConnectionError("unavailable")
        return original(client, action, **kwargs)

    plan = _tutorial().plan()
    monkeypatch.setattr(ComputeClient, "request", interrupt)
    with pytest.raises(ConnectionError):
        plan.run()
    with pytest.raises(ExperimentError) as exc:
        plan.run()
    assert exc.value.code == "not_found"
    assert "outcome is unknown" in str(exc.value)
    assert "do not resubmit" in str(exc.value)
    assert actions == ["submit", "lookup"]


def _check_reopened_history(plan, ids, monkeypatch):
    """Reject unreadable or misattributed history after a successful fetch."""

    def unreadable(path):
        raise OSError("read failed")

    def wrong_source(path):
        history = load_analysis(path)
        history.metadata["source_identity"]["aerosol_sha256"] = "0" * 64
        return history

    for reader, message in (
        (unreadable, "Cannot reopen verified history"),
        (wrong_source, "History identity mismatch"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(local, "load_analysis", reader)
            with pytest.raises(ExperimentError, match=message) as exc:
                plan.inspect()
        assert exc.value.code == "integrity"
        assert exc.value.ids == ids


def test_lost_response(monkeypatch):
    """Recover once, independently reconstruct densities and verify export."""
    request = ComputeClient.request
    operations = []

    def lose(client, operation, **kwargs):
        operations.append(operation)
        response = request(client, operation, **kwargs)
        if operation == "submit":
            assert response["ok"], response
            raise ConnectionError("lost response")
        return response

    monkeypatch.setattr(ComputeClient, "request", lose)
    plan = _tutorial().plan()
    with pytest.raises(ConnectionError):
        plan.run()
    recovered = ExperimentPlan(plan.handle, plan.plan_sha256)
    result = recovered.inspect()
    assert recovered.run().ids == result.ids
    assert operations.count("submit") == 1
    expected = direct_history(
        load_aerosol(plan.directory / "files/initial.aerosol")
    )
    check_tutorial_history(result.history, expected)
    _check_reopened_history(recovered, result.ids, monkeypatch)
    bundle = result.save("bundle")
    check_tutorial_history(load_analysis(bundle / "history.analysis"), expected)
    review = (bundle / "review.json").read_bytes()
    assert review == (plan.directory / "review.json").read_bytes()
    assert hashlib.sha256(review).hexdigest() == plan.plan_sha256
    with pytest.raises(FileExistsError):
        result.save(bundle)
    resolved = resolve_simulation(
        (bundle / "simulation.json").read_bytes(),
        aerosol=bundle / "initial.aerosol",
    )
    assert resolved.sha256 == result.summary()["scientific_sha256"]
    # Reopening an admitted attempt needs only the original review and store.
    # Export still needs the reviewed source files.
    (plan.directory / "files/simulation.json").write_bytes(b"changed")
    assert recovered.run().ids == result.ids
    assert operations.count("submit") == 1
    with pytest.raises(ExperimentError, match="simulation.json changed"):
        result.save("stale-bundle")
    assert not Path("stale-bundle").exists()
    result._path.write_bytes(b"changed")
    with pytest.raises(ExperimentError) as exc:
        recovered.inspect()
    assert exc.value.ids == result.ids


def test_incomplete_export(monkeypatch):
    """A failed last write cannot publish a runnable or overwrite a bundle."""
    result = _tutorial().plan().run()
    bundle = Path("partial")
    original = Path.open

    def fail(path, *args, **kwargs):
        if path == bundle / ".replay.tmp":
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail)
    with pytest.raises(OSError, match="disk full"):
        result.save(bundle)
    assert not (bundle / "replay.py").exists()
    with pytest.raises(FileExistsError):
        result.save(bundle)


def _replay(directory, script, digest):
    """Send the exported program on stdin so only the two inputs are present."""
    return subprocess.run(  # noqa: S603 - fixed local example, no shell
        [sys.executable, "-P", "-", digest],
        cwd=directory,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
        },
        input=script,
        capture_output=True,
        timeout=60,
        check=False,
    )


def _checked_replay(directory, script, digest, aerosol_digest):
    assert {p.name for p in directory.iterdir()} == {
        "simulation.json",
        "initial.aerosol",
    }
    expected = direct_history(load_aerosol(directory / "initial.aerosol"))
    replay = _replay(directory, script, digest)
    assert replay.returncode == 0, replay.stderr
    observed = load_analysis(directory / "replay/history.analysis")
    assert observed.metadata["source_identity"] == {
        "simulation_sha256": digest,
        "aerosol_sha256": aerosol_digest,
    }
    check_tutorial_history(observed, expected)
    return observed.arrays


def test_independent_replay(tmp_path):
    """Pin each volume independently and reject a mismatched approved digest."""
    plan = _tutorial().plan()
    review = plan.summary
    bundle = plan.run().save("bundle")
    script = (bundle / "replay.py").read_bytes()
    recipe = (bundle / "simulation.json").read_bytes()
    aerosol = bundle / "initial.aerosol"
    quarter = tmp_path / "quarter"
    half = tmp_path / "half"
    for directory in (quarter, half):
        directory.mkdir()
        (directory / "simulation.json").write_bytes(recipe)
    (quarter / "initial.aerosol").write_bytes(aerosol.read_bytes())
    digest = review["scientific_sha256"]
    # Scale only this recipe fixture. The public profile stays fixed.
    state = load_aerosol(aerosol)
    state.particles.volume[:] *= 2
    state.particles.population[:] *= 2
    binding = half / "initial.aerosol"
    save_aerosol(state, binding)
    resolved = resolve_simulation(recipe, aerosol=binding)
    config = json.loads(resolved.canonical_json)
    aerosol_digest = config["inputs"]["aerosol"]["sha256"]
    assert resolved.sha256 != digest
    assert aerosol_digest != review["aerosol_sha256"]
    # The first digest must reject the second, otherwise valid, input.
    mismatch = tmp_path / "mismatch"
    mismatch.mkdir()
    (mismatch / "simulation.json").write_bytes(recipe)
    (mismatch / "initial.aerosol").write_bytes(binding.read_bytes())

    # Each volume has its own directory and independent history oracle.
    # Finish both valid replays before testing either failure mode.
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(
            _checked_replay, quarter, script, digest, review["aerosol_sha256"]
        )
        large = _checked_replay(half, script, resolved.sha256, aerosol_digest)
        small = first.result()
        np.testing.assert_array_equal(small["volume"], 0.25)
        # Never replace a previous replay, even with the correct digest.
        output = quarter / "replay/history.analysis"
        original = output.read_bytes()
        retry = pool.submit(_replay, quarter, script, digest)
        rejected = _replay(mismatch, script, digest)
        repeated = retry.result()

    for field in small:
        scale = 2 if field in ("particle_population", "volume") else 1
        np.testing.assert_array_equal(large[field], scale * small[field])

    assert repeated.returncode != 0 and b"FileExistsError" in repeated.stderr
    assert output.read_bytes() == original
    assert rejected.returncode != 0 and b"expected_sha256" in rejected.stderr
    assert not (mismatch / "replay/history.analysis").exists()
