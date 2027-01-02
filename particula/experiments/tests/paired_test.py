"""Admission, identity, recovery and independent dry chamber replay."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import particula as par
from particula.execution.analysis_io import load_analysis
from particula.experiments import ExperimentError, ExperimentPlan, paired
from particula.experiments.examples.chamber import chamber
from particula.experiments.tests.experiment_test import _replay
from particula.recipes import resolve_simulation, save_aerosol
from particula.recipes.tests.chamber_convergence_test import SOURCE, initial
from particula.remote import ComputeClient, _local, _plan
from particula.remote._records import ComputeError

DOCUMENT = Path(__file__).parents[1] / "examples" / "chamber.json"
CONTROL = "coagulation_only"
WALL = "with_wall_loss"


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    """Keep the private submission store inside this test."""
    monkeypatch.chdir(tmp_path)


def _short():
    experiment = chamber()
    experiment.duration = "130 s"
    return experiment


def test_profile():
    """Resolve the qualified source independently without constructing strategies."""
    experiment = chamber()
    assert json.loads(experiment.to_json()) == json.loads(DOCUMENT.read_bytes())
    save_aerosol(initial(), "fixture.aerosol")
    control = json.loads(SOURCE)
    control["schema_version"] = "1"
    control["processes"].pop()
    with (
        patch.object(
            par.dynamics.CoagulationFactory, "get_strategy"
        ) as brownian,
        patch.object(par.dynamics.WallLossFactory, "get_strategy") as spherical,
    ):
        plan = experiment.plan()
        data = plan.summary
        assert data["runnable"]
        assert data["estimates"] == {
            "slot_pair_steps": 97_200_000,
            "wall_slot_steps": 324_000,
            "total_substeps": 6480,
            "output_bytes": 1_764_568,
            "walltime_s": 240,
        }
        assert data["assumptions"]["user_si"]["median_radius_m"] == 50e-9
        assert data["assumptions"]["user_si"]["number_density_m3"] == 1e10
        assert (
            data["assumptions"]["dry_chamber_v1"]["material_density_kg_m3"]
            == 1770
        )
        for name, source in ((CONTROL, json.dumps(control)), (WALL, SOURCE)):
            expected = resolve_simulation(source, aerosol="fixture.aerosol")
            case = data["cases"][name]
            assert case["scientific_sha256"] == expected.sha256
            assert case["aerosol_sha256"] == data["aerosol_sha256"]
            assert case["records"] == 361
            assert case["time_s"] == [0, 21600]
            assert ("wall_slot_steps" in case["estimates"]) == (name == WALL)
            assert case["warnings"]
        alias = json.loads(DOCUMENT.read_bytes())
        alias["environment"]["pressure"] = "101325 Pa"
        alias["integration"].update(duration="21600 s", record_every="60 s")
        params = alias["aerosol"]["parameters"]
        del params["median_diameter"]
        params.update(median_radius="50 nm", number_density="1e10 /m^3")
        other = par.Experiment.from_json(json.dumps(alias)).plan().summary
        assert other["assumptions"] == data["assumptions"]
        assert other["scientific_sha256"] == data["scientific_sha256"]
        assert other["experiment_sha256"] != data["experiment_sha256"]
        assert other["plan_sha256"] != data["plan_sha256"]
        brownian.assert_not_called()
        spherical.assert_not_called()
    assert not (plan.directory / "runs").exists()
    factory = par.dynamics.WallLossFactory()
    entry = json.loads(SOURCE)["processes"][1]
    with patch.object(factory, "get_strategy") as build:
        factory.from_json(
            json.dumps({"type": "spherical", "parameters": entry["parameters"]})
        )
    assert (
        build.call_args.args[1]
        == data["cases"][WALL]["processes"][1]["parameters"]
    )
    for operation in (None, "coagulation.brownian"):
        with pytest.raises(ComputeError, match="schema_version"):
            _plan._recipe(
                data["cases"][WALL]["job"],
                plan.directory / "cases" / WALL / "files",
                operation=operation,
            )


def test_chamber_process_aliases():
    """Resolve input references before assigning canonical export names."""
    data = json.loads(DOCUMENT.read_bytes())
    entries = data["processes"]
    entries["collisions"] = entries.pop("coagulation")
    wall = entries.pop("wall_loss")
    data["cases"] = {}
    for index, radius in enumerate(("2 m", "10 m"), 1):
        key = f"wall_loss_{index}"
        entries[key] = {
            "type": wall["type"],
            "parameters": {**wall["parameters"], "chamber_radius": radius},
        }
        data["cases"][f"case_{index}"] = ["collisions", key]
    experiment = par.Experiment.from_json(json.dumps(data))
    assert experiment.validate() == []
    canonical = experiment.to_json()
    assert json.loads(canonical)["cases"] == {
        "case_1": ["coagulation", "wall_loss_2"],
        "case_2": ["coagulation", "wall_loss_1"],
    }
    restored = par.Experiment.from_json(canonical)
    assert restored.to_json() == canonical
    before, after = experiment.plan().summary, restored.plan().summary
    assert before["scientific_sha256"] == after["scientific_sha256"]
    for name, radius in (("case_1", 2), ("case_2", 10)):
        case = before["cases"][name]
        assert case["processes"][1]["parameters"]["chamber_radius"] == radius
        assert (
            case["scientific_sha256"]
            == after["cases"][name]["scientific_sha256"]
        )


def invalid_walls(reverse):
    """Build equivalent Python and JSON pairs with two distinct wall errors."""
    experiment = replace(chamber())
    data = json.loads(DOCUMENT.read_bytes())
    entries = data["processes"]
    wall = entries.pop("wall_loss")
    data["cases"] = {}
    rows = [
        ("small", "loss_a", "50 cm", "0.001 1/s"),
        ("large", "loss_b", "1 m", "bad"),
    ]
    for name, alias, radius, rate in reversed(rows) if reverse else rows:
        params = {"chamber_radius": radius, "wall_eddy_diffusivity": rate}
        entries[alias] = {**wall, "parameters": params}
        data["cases"][name] = ["coagulation", alias]
        experiment.add_case(
            name, [par.BrownianCoagulation(), par.SphericalWallLoss(**params)]
        )
    return experiment, json.dumps(data)


@pytest.mark.parametrize("reverse", [False, True])
def test_both_wall_issues(reverse):
    """Report both case names and fields in the same order before staging."""
    experiment, document = invalid_walls(reverse)
    for definition in (experiment, par.Experiment.from_json(document)):
        issues = definition.validate()
        assert len(issues) == 2
        assert (
            "cases.large.wall_loss.parameters.wall_eddy_diffusivity"
            in issues[0]
        )
        assert "cases.small.wall_loss.parameters.chamber_radius" in issues[1]
        for action in (definition.plan, definition.to_json):
            with pytest.raises(ValueError) as caught:
                action()
            assert str(caught.value).split("; ") == issues
    assert not Path(".artifacts").exists()


def test_two_radii():
    """Reference names depend on normalized parameters and preserve case order."""

    def pair(rows):
        description = replace(chamber())
        for name, radius in rows:
            description.add_case(
                name,
                [
                    par.BrownianCoagulation(),
                    par.SphericalWallLoss(
                        chamber_radius=radius, wall_eddy_diffusivity="1e-3 1/s"
                    ),
                ],
            )
        return description.to_json()

    aliases = [("one", "1 m"), ("two", "1.0 m")]
    assert pair(aliases) == pair(reversed(aliases))
    assert list(json.loads(pair(aliases))["processes"]) == [
        "coagulation",
        "wall_loss",
    ]
    same = par.Experiment.from_json(pair(aliases)).plan().summary["cases"]
    assert same["one"]["scientific_sha256"] == same["two"]["scientific_sha256"]
    rows = [("large", "1 m"), ("small", "0.5 m")]
    original = pair(rows)
    assert original == pair(reversed(rows))
    assert json.loads(original)["cases"] == {
        "small": ["coagulation", "wall_loss_1"],
        "large": ["coagulation", "wall_loss_2"],
    }
    restored = par.Experiment.from_json(original.encode())
    assert restored.to_json() == original
    review = restored.plan().summary
    assert review["runnable"]
    assert review["estimates"]["wall_slot_steps"] == 648000
    renamed = (
        par.Experiment.from_json(pair([("z", "1 m"), ("a", "0.5 m")]))
        .plan()
        .summary
    )
    assert renamed["scientific_sha256"] == review["scientific_sha256"]
    for name, expected in (("large", 1.0), ("small", 0.5)):
        first, second = review["cases"][name]["processes"]
        assert first["operation"] == "coagulation.brownian"
        assert second["parameters"]["chamber_radius"] == expected


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        ("environment.relative_humidity", 0.5, "relative_humidity"),
        ("environment.relative_humidity", "50 %", "relative_humidity"),
        ("environment.relative_humidity", "0", "relative_humidity"),
        ("environment.pressure", "1", "pressure"),
        ("environment.temperature", "25 C", "temperature"),
        ("execution.backend", "cuda", "backend"),
        ("aerosol.parameters.material", "other", "material"),
        ("aerosol.parameters.median_radius", "50 nm", "median"),
        ("integration.duration", "10.00000000000000000000000001 s", "whole"),
        ("integration.record_every", "25 s", "whole"),
        ("integration.duration", "27400 min", "64 MiB"),
        ("processes.wall_loss.parameters.chamber_radius", "0.01 m", "smaller"),
        (
            "processes.wall_loss.parameters.wall_eddy_diffusivity",
            0.001,
            "diffusivity",
        ),
        ("processes.wall_loss.type", "wall_loss", "spherical"),
        ("cases.with_wall_loss", ["coagulation", "missing"], "dangling"),
        ("cases.with_wall_loss", ["wall_loss", "coagulation"], "Brownian"),
        ("cases.with_wall_loss", ["coagulation"], "unused"),
        ("cases.with_wall_loss", ["coagulation", "coagulation"], "Spherical"),
        ("execution.target", "local", "unknown"),
    ],
)
def test_reject_before_staging(path, value, match):
    """Never infer units, missing physics, order or target."""
    document = json.loads(DOCUMENT.read_bytes())
    *keys, leaf = path.split(".")
    item = document
    for key in keys:
        item = item[key]
    item[leaf] = value
    with pytest.raises(ValueError, match=match):
        par.Experiment.from_json(json.dumps(document)).plan()
    assert not Path(".artifacts").exists()


def test_closed_profiles():
    """Python and raw JSON reject collisions and tutorial overrides."""
    with pytest.raises(ValueError, match="duplicate"):
        chamber().add_case("COAGULATION_ONLY", [par.BrownianCoagulation()])
    with pytest.raises(ValueError, match="duplicate"):
        par.Experiment.from_json(chamber().to_json().replace(WALL, CONTROL))
    with pytest.raises(ValueError, match="duplicate"):
        par.Experiment.from_json(
            chamber().to_json().replace('"wall_loss"', '"coagulation"')
        )
    with pytest.raises(
        ValueError, match="process requires a short alphanumeric label"
    ):
        par.Experiment.from_json(
            chamber().to_json().replace('"wall_loss"', '"../loss"')
        )
    with pytest.raises(ValueError, match="invalid processes or case count"):
        par.Experiment.from_json(
            DOCUMENT.with_name("brownian.json")
            .read_bytes()
            .replace(b'"coagulation"', b'"collisions"')
        )
    with pytest.raises(ValueError, match="tutorial"):
        experiment = par.Experiment.from_json(
            DOCUMENT.with_name("brownian.json").read_bytes()
        )
        experiment.environment = chamber().environment
        experiment.plan()
    assert not Path(".artifacts").exists()


def test_chamber_input_issues():
    """Report independent issues before attempting dependent checks."""
    experiment = chamber()
    experiment.aerosol = replace(
        experiment.aerosol,
        material="other",
        median_diameter=None,
        geometric_std=None,
    )
    experiment.environment = par.Environment(
        temperature="25 C", pressure="1", relative_humidity="50 %"
    )
    experiment.backend = "cuda"
    experiment.duration = "13 s"
    experiment.record_every = "25 s"
    issues = experiment.validate()
    assert len(issues) == 9
    for field in (
        "median_diameter",
        "geometric_std",
        "material",
        "temperature",
        "pressure",
        "relative_humidity",
        "backend",
        "duration",
        "record_every",
    ):
        assert any(field in issue for issue in issues)
    assert par.Experiment.from_json(experiment.to_json()).validate() == issues
    with pytest.raises(ValueError) as caught:
        experiment.plan()
    assert str(caught.value).split("; ") == issues
    experiment.profile = "dry_chamber_vl"
    assert "profile" in experiment.validate()[0]
    with pytest.raises(ValueError, match="profile"):
        par.Experiment.from_json(
            chamber().to_json().replace("dry_chamber_v1", "dry_chamber_vl")
        )
    assert not Path(".artifacts").exists()


@pytest.mark.parametrize(
    ("duration", "stride", "key"),
    [
        ("21610 s", "1 min", "slot_pair_steps"),
        ("3700 s", "10 s", "output_bytes"),
    ],
)
def test_combined_limit(duration, stride, key):
    """Neither fitting job can reserve if the total exceeds a limit."""
    experiment = chamber()
    experiment.duration, experiment.record_every = duration, stride
    plan = experiment.plan()
    review = plan.summary
    assert not review["runnable"]
    assert review["estimates"][key] > review["limits"]["combined"][key]
    for case in review["cases"].values():
        assert paired._budget({"case": case})[1]
    with pytest.raises(ExperimentError, match="limit"):
        plan.run()
    assert not (plan.directory / "runs").exists()
    assert not (plan.directory / "submitted").exists()


@pytest.mark.parametrize("limit", [paired._CASE, paired._TOTAL])
def test_wall_time_rechecked(monkeypatch, limit):
    """A reviewed deadline also counts against current admission limits."""
    plan = _short().plan()
    monkeypatch.setitem(limit, "walltime_s", limit["walltime_s"] - 1)
    with pytest.raises(ExperimentError, match="limit"):
        plan.run()
    assert not (plan.directory / "runs").exists()


@pytest.mark.parametrize(
    "path",
    [
        "experiment_plan.json",
        "experiment.json",
        "initial.aerosol",
        f"cases/{WALL}/files/initial.aerosol",
        f"cases/{WALL}/files/simulation.json",
        f"cases/{WALL}/job.json",
    ],
)
def test_changed_second_input(path):
    """Recheck the entire pair before the first reservation."""
    plan = _short().plan()
    (plan.directory / path).write_bytes(b"changed")
    with pytest.raises(ExperimentError):
        plan.run()
    assert not (plan.directory / "runs").exists()


@pytest.mark.parametrize("outcome", ["lost", "timeout", "unknown"])
def test_recover_partial(monkeypatch, outcome):
    """Reconcile every ID without launching the unstarted second case."""
    plan = _short().plan()
    request = ComputeClient.request
    submitted = []
    lookups = []

    def interrupt(client, operation, **kwargs):
        if operation == "lookup":
            lookups.append(kwargs["submission_id"])
        if operation == "submit":
            submitted.append(kwargs["job"])
            if outcome == "unknown":
                raise ConnectionError
        response = request(client, operation, **kwargs)
        if operation == "submit" and outcome == "lost":
            assert response["ok"], response
            raise ConnectionError
        return response

    def timeout(*args):
        raise subprocess.TimeoutExpired("runner", 120)

    monkeypatch.setattr(ComputeClient, "request", interrupt)
    if outcome == "timeout":
        monkeypatch.setattr(_local, "_launch", timeout)
    with pytest.raises(
        ExperimentError if outcome == "timeout" else ConnectionError
    ):
        plan.run()
    recovered = ExperimentPlan(plan.handle, plan.plan_sha256)
    results = recovered.inspect()
    report = results.summary()
    assert lookups == [
        case["job"]["submission_id"] for case in plan.summary["cases"].values()
    ]
    assert "comparison" not in report
    assert report["cases"][WALL]["state"] == "unstarted"
    assert (
        report["cases"][CONTROL]["state"]
        == {"lost": "succeeded", "timeout": "failed", "unknown": "unknown"}[
            outcome
        ]
    )
    if outcome == "timeout":
        assert report["cases"][CONTROL]["code"] == "timeout"
        assert report["cases"][CONTROL]["attempt"]
    assert recovered.run().summary() == report
    with pytest.raises(ExperimentError, match="Both verified"):
        results.save("partial")
    assert len(submitted) == 1
    assert not Path("partial").exists()


def check_histories(left, right):
    """Compare scientific provenance, axes, units, times and every bin."""
    assert left.metadata == right.metadata
    assert left.arrays.keys() == right.arrays.keys()
    for key, values in left.arrays.items():
        np.testing.assert_array_equal(values, right.arrays[key])


def _round_trip(experiment):
    plan = experiment.plan()
    report = plan.summary
    experiment.duration = "30 s"
    result = plan.run()
    assert "comparison" in result.summary()
    assert plan.run().summary() == result.summary()
    assert len(json.dumps(result.summary())) < 8192
    bundle = result.save("bundle")
    assert len(list(bundle.rglob("*.aerosol"))) == 1
    assert plan.handle not in (bundle / "experiment.json").read_text()
    assert (
        par.Experiment.from_json((bundle / "experiment.json").read_bytes())
        .plan()
        .summary["scientific_sha256"]
        == report["scientific_sha256"]
    )
    for name, case in report["cases"].items():
        dest = bundle / "cases" / name
        digest = (dest / "scientific_sha256.txt").read_text().strip()
        assert digest == case["scientific_sha256"]
        receipt = json.loads((dest / "receipt.json").read_bytes())
        assert receipt == result.summary()["cases"][name]
        assert receipt["run_id"] and receipt["attempt"]
        fresh = Path(name)
        fresh.mkdir()
        for source in (bundle / "initial.aerosol", dest / "simulation.json"):
            assert plan.handle.encode() not in source.read_bytes()
            assert (
                case["job"]["submission_id"].encode() not in source.read_bytes()
            )
            (fresh / source.name).write_bytes(source.read_bytes())
        replay = _replay(fresh, (bundle / "replay.py").read_bytes(), digest)
        assert replay.returncode == 0, replay.stderr
        observed = load_analysis(fresh / "replay/history.analysis")
        check_histories(observed, result.histories[name])
        check_histories(observed, load_analysis(dest / "history.analysis"))
        assert (
            observed.metadata["source_identity"]["aerosol_sha256"]
            == report["aerosol_sha256"]
        )
        assert (
            sum(a.nbytes for a in observed.arrays.values())
            == case["estimates"]["output_bytes"]
        )
    return result


def test_short_replay(monkeypatch):
    """Replay both cases, then withhold comparisons after a failed budget."""
    result = _round_trip(_short())
    history = result.histories[WALL]
    np.testing.assert_array_equal(history.arrays["time"], [0, 60, 120, 130])
    assert (
        history.metadata["numerical_settings"]["wall_integration"]
        == "forward_euler"
    )
    for key in (
        "deposited_number_density",
        "deposited_mass_density",
        "mass_closure_residual",
    ):
        np.testing.assert_array_equal(history.arrays[key][0], 0)
    monkeypatch.setattr(paired, "_MASS_LIMIT", 1e-12)
    report = result.plan.inspect().summary()
    assert "comparison" not in report
    assert report["cases"][WALL]["code"] == "budget"


def test_mass_guard_stops_pair():
    """A runnable dense control fails the unchanged guard before its partner."""
    experiment = _short()
    experiment.aerosol = replace(
        experiment.aerosol, number_density="2000000 /cm^3"
    )
    plan = experiment.plan()
    assert plan.summary["runnable"]
    assert any(
        "0.013%" in w and "refinement" in w for w in plan.summary["warnings"]
    )
    with pytest.raises(ExperimentError, match=CONTROL) as caught:
        plan.run()
    error = caught.value
    assert error.code == "budget"
    assert error.state == "failed"
    ids = error.ids
    runs = plan.directory / "runs"
    source = (
        runs / ids["run_id"] / "copies" / ids["attempt"] / "history.analysis"
    )
    history = load_analysis(source)
    mass = history.arrays["particle_mass_density"][:, 0, 0]
    relative = (mass - mass[0]) / mass[0]
    assert np.all(abs(relative[:2]) < 1.3e-4)
    assert relative[-1] < relative[2] < -1.3e-4
    assert error.details == {
        "case": CONTROL,
        "check": "mass_residual",
        "time_s": 120.0,
        "relative_mass_residual": relative[2],
        "max_relative_mass_residual_exclusive": 1.3e-4,
        "peak_relative_mass_residual": relative[-1],
        "peak_time_s": 130.0,
    }
    recovered = ExperimentPlan(plan.handle, plan.plan_sha256)
    with patch.object(_local, "submit", side_effect=AssertionError):
        results = recovered.inspect()
        report = results.summary()
        assert recovered.run().summary() == report
        assert "comparison" not in report
        assert report["cases"][WALL]["state"] == "unstarted"
        failed = report["cases"][CONTROL]
        assert failed["details"] == error.details
        assert failed["message"] == str(error)
        assert failed["state"] == "failed" and failed["code"] == "budget"
        assert {k: failed[k] for k in ids} == ids
        with pytest.raises(ExperimentError, match="Both verified"):
            results.save("partial")
    assert not Path("partial").exists()
    assert not (plan.directory / "cases" / WALL / "submitted").exists()


@pytest.mark.slow
def test_six_hour_replay():
    """Require the independently qualified effect at the reported precision."""
    result = _round_trip(chamber())
    summary = result.summary()
    cases = summary["cases"]
    print(json.dumps(summary, indent=2))
    for name, loss, drift in [(CONTROL, 15.4, -0.0121), (WALL, 22.8, -0.0108)]:
        np.testing.assert_array_equal(
            result.histories[name].arrays["time"], np.arange(361) * 60
        )
        assert round(100 * cases[name]["number_loss_fraction"], 1) == loss
        assert round(100 * cases[name]["relative_mass_residual"], 4) == drift
        assert cases[name]["max_relative_mass_residual"] < 1.3e-4
    assert (
        round(
            100
            * summary["comparison"]["airborne_number_gap_fraction_of_initial"],
            1,
        )
        == 7.4
    )
    assert round(100 * cases[WALL]["deposited_number_fraction"], 1) == 8.7
    assert round(100 * cases[WALL]["deposited_mass_fraction"], 1) == 12.3
    assert cases[WALL]["deposited_mass_density_kg_m3"] * 1e9 == pytest.approx(
        2.391216, abs=1e-6
    )


def test_uncertain_reservation_or_status(monkeypatch):
    """Keep the verified partner when the first outcome cannot be read."""
    plan = _short().plan()
    completed = plan.run()
    original = completed.summary()["cases"]
    control = original[CONTROL]
    run = plan.directory / "runs" / control["run_id"]
    reservation = run / "compute-run.json"
    status = run / "attempts" / control["attempt"] / "status.json"
    request = ComputeClient.request

    def inspect_only(client, action, **options):
        assert action in {"lookup", "status", "fetch"}
        return request(client, action, **options)

    monkeypatch.setattr(ComputeClient, "request", inspect_only)
    recovered = ExperimentPlan(plan.handle, plan.plan_sha256)

    def check(state, code, *, known_ids):
        results = recovered.inspect()
        report = results.summary()
        assert "comparison" not in report
        assert set(results.histories) == {WALL}
        assert report["cases"][WALL] == original[WALL]
        case = report["cases"][CONTROL]
        assert (case["state"], case["code"]) == (state, code)
        for key in ("run_id", "attempt"):
            if known_ids:
                assert case[key] == control[key]
            else:
                assert key not in case
        assert recovered.run().summary() == report
        with pytest.raises(ExperimentError, match="Both verified"):
            completed.save("unverified")
        assert not Path("unverified").exists()

    work = status.parent / "work" / "history.analysis"
    history = work.read_bytes()
    work.write_bytes(b"damaged")
    check("unknown", "integrity", known_ids=True)
    work.write_bytes(history)

    for record in (status, reservation):
        saved = record.read_bytes()
        record.write_bytes(b"{}")
        check("unknown", "integrity", known_ids=record == status)
        record.unlink()
        check("unknown", "integrity", known_ids=record == status)
        record.write_bytes(saved)

    terminal = json.loads(status.read_bytes())
    pending = _local._initial(
        json.loads(reservation.read_bytes()), terminal["started_at"]
    )
    status.write_text(json.dumps(pending), encoding="utf-8")
    check("unknown", "unknown", known_ids=True)
    terminal.update(state="failed", error="integrity")
    status.write_text(json.dumps(terminal), encoding="utf-8")
    check("failed", "integrity", known_ids=True)
    run.rename(plan.directory / "unavailable")
    check("unknown", "not_found", known_ids=False)


def test_recover_damaged_pair(monkeypatch):
    """Reject mismatched approvals, failed attempts and damaged fetches."""
    plan = _short().plan()
    original = plan.run().summary()["cases"]
    request = ComputeClient.request
    wall = original[WALL]

    def check_failure(code):
        summary = plan.inspect().summary()
        assert "comparison" not in summary
        assert summary["cases"][CONTROL] == original[CONTROL]
        report = summary["cases"][WALL]
        assert report["state"] == "failed"
        assert report["code"] == code
        assert report["run_id"] == wall["run_id"]
        assert report["attempt"] == wall["attempt"]

    def different_plan(client, action, **kwargs):
        answer = request(client, action, **kwargs)
        if action == "lookup" and answer["result"]["run_id"] == wall["run_id"]:
            answer["result"]["plan_sha256"] = original[CONTROL][
                "compute_plan_sha256"
            ]
        return answer

    def failed(client, action, **kwargs):
        if action == "status" and kwargs["run_id"] == wall["run_id"]:
            return {
                "ok": True,
                "result": {"state": "failed", "error": "local_io"},
            }
        return request(client, action, **kwargs)

    with monkeypatch.context() as changes:
        changes.setattr(ComputeClient, "request", different_plan)
        check_failure("integrity")
        changes.setattr(ComputeClient, "request", failed)
        check_failure("local_io")

    path = plan.directory / "runs" / wall["run_id"] / "copies" / wall["attempt"]
    (path / "history.analysis").write_bytes(b"damaged")
    check_failure("integrity")
    with pytest.raises(ExperimentError, match="Both verified"):
        plan.inspect().save("damaged")
    assert not Path("damaged").exists()
