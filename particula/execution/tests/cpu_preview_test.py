"""Configuration bibliography and its boundary with accepted CPU history."""

import json

import pytest

from particula import _cpu_batch, citations, dynamics
from particula.citations import _catalog, _collection
from particula.citations.tests.citation_runs_test import catalog_dir
from particula.execution import _cpu_citations, _cpu_preview
from particula.execution.analysis_io import save_analysis
from particula.execution.cpu_context import CPUExecutionContext
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.recording import Recorder, run_until
from particula.execution.tests.cpu_citations_test import _archive, scenario
from particula.recipes.tests.conftest import state as discrete_state


def forbidden(*args, **kwargs):
    """Fail on any call across the boundary under test."""
    raise AssertionError("Unexpected numerical, custom or citation execution")


def test_run_save_then_preview(monkeypatch, tmp_path):
    """A default run saves only science and preserves its preview."""
    state, sequence, dt = scenario("sequence")
    simulation = CPUSimulation(state, sequence, time_step=dt, root_seed=35)
    before = simulation.cite()
    assert simulation.cite(mode="configured") == before
    run_until(simulation, 2 * dt)
    assert simulation.cite() == before
    with monkeypatch.context() as patch:
        patch.setattr(_catalog, "documents", forbidden)
        patch.setattr(_collection._Collector, "__enter__", forbidden)
        patch.setattr(_cpu_preview, "configuration_report", forbidden)
        patch.setattr(
            _cpu_citations.AcceptedEvidence, "record_process", forbidden
        )
        patch.setattr(_cpu_citations.AcceptedEvidence, "accept", forbidden)
        # A second owner follows the normal run/save workflow without having
        # requested a preview (or primed a per-owner citation cache).
        simulation = CPUSimulation(state, sequence, time_step=dt, root_seed=35)
        history = Recorder()
        run_until(simulation, 2 * dt, recorder=history)
        save_analysis(
            history,
            tmp_path / "results.npz",
            configuration={},
            numerical_settings={"step": dt},
            source_identity={},
        )
    assert simulation._citations is None
    with pytest.raises(RuntimeError, match="capture_citations=True"):
        simulation.cite(mode="observed")
    with pytest.raises(ValueError, match="mode"):
        simulation.cite(mode="mistyped")
    checkpoint = _archive(simulation, tmp_path / "checkpoint.npz")
    files = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with monkeypatch.context() as patch:
        for obj, hook in (
            (_cpu_batch, "validate"),
            (_cpu_batch, "detached"),
            (CPUExecutionContext, "_begin"),
            (CPUSimulation, "step"),
            (CPUSimulation, "snapshot"),
            (dynamics.Coagulation, "execute"),
            (dynamics.BrownianCoagulationStrategy, "kernel"),
        ):
            patch.setattr(obj, hook, forbidden)
        with citations.collect() as outer:
            assert simulation.cite() == before
        assert outer.cite().snapshots() == ()
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == files
    assert _archive(simulation, tmp_path / "after.npz") == checkpoint
    assert simulation.completed_steps == 2 and simulation.time == 2 * dt
    assert set(before.data()["works"]) == {"Particula"}


def test_nested_candidates_and_observed_separation(monkeypatch, tmp_path):
    """Preserve each declared path through frozen export and reload."""
    catalog = _catalog.load_catalog(catalog_dir.__wrapped__(tmp_path))
    brown = dynamics.BrownianCoagulationStrategy("discrete")
    shear = dynamics.TurbulentShearCoagulationStrategy(
        "discrete", turbulent_dissipation=0.01, fluid_density=1.2
    )
    inner = dynamics.CombineCoagulationStrategy([brown, shear])
    tree = dynamics.CombineCoagulationStrategy([inner, brown])
    simulation = CPUSimulation(
        discrete_state.__wrapped__(),
        dynamics.Coagulation(tree),
        time_step=0.1,
        capture_citations=True,
    )
    simulation.step(0.1)
    observed = simulation.cite(mode="observed")
    monkeypatch.setattr(_cpu_preview, "load_catalog", lambda: catalog)
    monkeypatch.setitem(_cpu_preview._SCOPES, (type(brown), ""), "brown")
    monkeypatch.setitem(
        _cpu_preview._DEPENDENCIES,
        type(shear),
        (("input-dependent test branch", "conditional"),),
    )
    monkeypatch.setitem(
        _cpu_preview._SCOPES,
        (type(shear), "input-dependent test branch"),
        "variant",
    )

    root = simulation._processes[0].coagulation_strategy

    class Opaque:
        __getattribute__ = forbidden
        __iter__ = forbidden

    root.strategies = [*root.strategies, Opaque()]
    report = simulation.cite()
    data = report.data()
    assert "runs" not in data
    assert data["kind"] == "configuration"
    prefix = "processes[0].coagulation_strategy.strategies"
    assert data["components"][-1] == dict(
        path=prefix + "[2]",
        component="Opaque",
        basis="configured",
        gap="opaque",
    )
    works = data["works"]
    assert {key: entry["priority"] for key, entry in works.items()} == {
        "Brownian": "P2",
        "Section": "P2",
        "Charged": "P1",
        "Contributor": "P1",
        "Transport": "P1",
        "Project": "P1",
    }
    assert {u["path"] for u in works["Brownian"]["uses"]} == {
        prefix + "[0].strategies[0]",
        prefix + "[1]",
    }
    assert "basis=conditional" in report.explain("Charged")
    assert "basis=configured" in report.explain("Brownian")
    assert "Configuration preview" in str(report)
    assert "unindexed" in str(report) and "opaque" in str(report)

    for fmt in ("text", "markdown", "csl-json", "bibtex"):
        path = tmp_path / fmt
        report.export(path, format=fmt)
        if fmt in ("text", "markdown"):
            assert prefix + "[1]" in path.read_text()
            continue
        if fmt == "csl-json":
            assert {w["id"] for w in json.loads(path.read_bytes())} == set(
                works
            )
        else:
            assert path.read_text().count("@book{Brownian,") == 1
        assert citations.load(tmp_path / (fmt + ".provenance.json")) == report

    path = tmp_path / "preview.json"
    report.save(path)
    monkeypatch.setattr(_catalog, "documents", forbidden)
    reloaded = citations.load(path)
    assert reloaded == report
    for selection in ((reloaded,), (observed, reloaded), (reloaded, observed)):
        with pytest.raises(ValueError, match="Configuration previews"):
            citations.combine(*selection)
    with citations.collect() as outer:
        with pytest.raises(ValueError, match="configuration preview"):
            _collection.inherit(reloaded)
    assert outer.cite().snapshots() == ()
    assert simulation.cite(mode="observed") is observed
    assert set(citations.combine(observed).data()["works"]) == {"Particula"}
    data["works"]["Brownian"]["uses"][0]["basis"] = "observed"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Inconsistent configuration"):
        citations.load(path)


def test_configured_fields_never_invoke_descriptors(monkeypatch):
    """An opaque strategy field ends discovery at its path."""
    state, process, dt = scenario("coagulation")
    simulation = CPUSimulation(state, process, time_step=dt)
    monkeypatch.setattr(
        dynamics.Coagulation,
        "coagulation_strategy",
        property(forbidden),
        raising=False,
    )
    rows = simulation.cite().data()["components"]
    assert rows[-1]["path"] == "processes[0].coagulation_strategy"
    assert rows[-1]["gap"] == "opaque"


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_charged_choices_are_conditional(monkeypatch, mode):
    """Both input-dependent alternatives remain candidates in optimized mode."""
    strategy = dynamics.ChargedCoagulationStrategy(
        "discrete", dynamics.HardSphereKernelStrategy()
    )
    simulation = CPUSimulation(
        discrete_state.__wrapped__(),
        dynamics.Coagulation(strategy, algorithm_mode=mode),
        time_step=0.1,
    )
    monkeypatch.setattr(type(strategy), "kernel", forbidden)
    rows = simulation.cite().data()["components"]
    assert {r["component"] for r in rows if r["basis"] == "conditional"} == (
        {"optimized matrix", "reference fallback"}
        if mode == "optimized"
        else set()
    )
    assert any(r["component"] == "HardSphereKernelStrategy" for r in rows)


def test_preview_export_conflicts_preserve_files(tmp_path):
    """A collision in either half of a bibliography export preserves prior files."""
    state, process, dt = scenario("coagulation")
    preview = CPUSimulation(state, process, time_step=dt).cite()
    path = tmp_path / "sources.json"
    companion = tmp_path / "sources.json.provenance.json"
    for existing in (path, companion):
        existing.write_text("previous contents")
        with pytest.raises(FileExistsError):
            preview.export(path, format="csl-json")
        assert list(tmp_path.iterdir()) == [existing]
        assert existing.read_text() == "previous contents"
        existing.unlink()
