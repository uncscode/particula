"""Configuration bibliography and its boundary with accepted CPU history."""

import json
import os
import signal
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from particula import _cpu_batch, citations, dynamics
from particula.citations import _catalog, _collection
from particula.citations.tests.citation_runs_test import catalog_dir
from particula.dynamics.coagulation.coagulation_strategy import (
    _native_step,
)
from particula.dynamics.coagulation.coagulation_strategy import (
    charged_coagulation_strategy as charged,
)
from particula.execution import _cpu_citations, _cpu_preview
from particula.execution.analysis_io import save_analysis
from particula.execution.cpu_context import CPUExecutionContext
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.recording import Recorder, run_until
from particula.execution.tests.cpu_citations_test import _archive, scenario
from particula.recipes.tests.conftest import state as discrete_state

BROWNIAN_TRANSPORT = [
    "gas.mean_free_path.air_molar_mass",
    "gas.mean_free_path.numpy",
    "gas.viscosity.air_constant",
    "gas.viscosity.reference_temperature",
    "gas.viscosity.reference_viscosity",
    "gas.viscosity.sutherland.numpy",
    "particle.transport.knudsen.numpy",
    "particle.transport.mean_thermal_speed.numpy",
    "particle.transport.mobility.numpy",
    "particle.transport.slip.numpy",
]


def _with_shear(uses):
    return sorted(
        [*uses, "coagulation.shear.kernel", "gas.viscosity.kinematic"]
    )


def _kernel_uses(mode):
    return [
        "coagulation.brownian.collection",
        f"coagulation.brownian.kernel.{mode}",
        *BROWNIAN_TRANSPORT,
    ]


def _loss_use(mode):
    loss = "contraction" if mode == "optimized" else "outer"
    return f"coagulation.discrete.loss.{loss}"


def _rate_uses(mode):
    return sorted(
        [
            *_kernel_uses(mode),
            "coagulation.discrete.gain.spline",
            _loss_use(mode),
        ]
    )


def _step_uses(mode):
    return sorted([*_rate_uses(mode), "coagulation.brownian.discrete"])


def _preview_scopes(preview):
    return {
        row["scope"] for row in preview.data()["components"] if "scope" in row
    }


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
            (_native_step, "step_native"),
            (dynamics.BrownianCoagulationStrategy, "kernel"),
        ):
            patch.setattr(obj, hook, forbidden)
        with citations.collect() as outer:
            assert simulation.cite() == before
        assert outer.cite().snapshots() == ()
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == files
    assert _archive(simulation, tmp_path / "after.npz") == checkpoint
    assert simulation.completed_steps == 2 and simulation.time == 2 * dt
    assert _preview_scopes(before) == {"particula"}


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
        if fmt in ("text", "markdown"):
            path = tmp_path / fmt
            report.export(path, format=fmt)
            assert prefix + "[1]" in path.read_text()
            continue
        path = tmp_path / (fmt + ".zip")
        report.export(path, format=fmt)
        with ZipFile(path) as archive:
            if fmt == "csl-json":
                assert {
                    w["id"] for w in json.loads(archive.read("references.json"))
                } == set(works)
            else:
                assert (
                    archive.read("references.bib").count(b"@book{Brownian,")
                    == 1
                )
            assert (
                citations.load(archive.extract("provenance.json", tmp_path))
                == report
            )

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
    assert citations.combine(observed).snapshots()[0].data()[
        "observed"
    ] == _with_shear([*_rate_uses("optimized"), "particula"])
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
    monkeypatch.setattr(charged, "charged_kernel_matrix_optimized", forbidden)
    rows = simulation.cite().data()["components"]
    assert {r["component"] for r in rows if r["basis"] == "conditional"} == (
        {"optimized matrix", "reference fallback"}
        if mode == "optimized"
        else set()
    )
    assert any(r["component"] == "HardSphereKernelStrategy" for r in rows)


@pytest.mark.parametrize("committed", [False, True])
def test_preview_bundle_process_stop(tmp_path, committed):
    """SIGTERM on either side of publication exposes zero or one complete ZIP."""
    state, process, dt = scenario("coagulation")
    preview = CPUSimulation(state, process, time_step=dt).cite()
    source = tmp_path / "input.json"
    preview.save(source)
    path = tmp_path / "configured.zip"
    script = """
import os, signal, sys
from particula import citations
report = citations.load(sys.argv[1])
link = os.link
def stop(staged, destination):
    if sys.argv[3] == "after":
        link(staged, destination)
    os.kill(os.getpid(), signal.SIGTERM)
os.link = stop
report.export(sys.argv[2], format="csl-json")
"""
    stopped = subprocess.run(  # noqa: S603 -- fixed child and local fixture
        [
            sys.executable,
            "-c",
            script,
            str(source),
            str(path),
            "after" if committed else "before",
        ],
        check=False,
        timeout=30,
    )
    assert stopped.returncode == (
        -signal.SIGTERM if os.name == "posix" else signal.SIGTERM
    )
    assert path.exists() == committed
    if committed:
        with pytest.raises(FileExistsError):
            preview.export(path, format="csl-json")
    else:
        preview.export(path, format="csl-json")
    with ZipFile(path) as archive:
        assert set(archive.namelist()) == {"references.json", "provenance.json"}
        assert "Particula" in {
            w["id"] for w in json.loads(archive.read("references.json"))
        }
        assert (
            citations.load(archive.extract("provenance.json", tmp_path))
            == preview
        )


@pytest.mark.parametrize(
    "hook",
    [
        "diffusive_knudsen",
        "friction_factor",
        "coulomb_potential_ratio",
        "kernel",
    ],
)
def test_charged_override_stops_matrix_discovery(monkeypatch, hook):
    """A replaced plain function cannot qualify the optimized matrix path."""
    strategy = dynamics.ChargedCoagulationStrategy(
        "discrete", dynamics.HardSphereKernelStrategy()
    )
    simulation = CPUSimulation(
        discrete_state.__wrapped__(),
        dynamics.Coagulation(strategy),
        time_step=0.1,
    )
    monkeypatch.setattr(type(strategy), hook, forbidden)
    rows = simulation.cite().data()["components"]
    assert any(
        row.get("gap") == "opaque"
        and row["component"] == type(strategy).__name__
        for row in rows
    )
    assert all(row["component"] != "optimized matrix" for row in rows)


@pytest.mark.parametrize(
    "direct, override", [(False, False), (True, False), (True, True)]
)
def test_resolved_evaluator_matches_callback(monkeypatch, direct, override):
    """Verify the declared evaluator against the callback in a real CPU step."""
    state, _, dt = scenario("coagulation")
    strategy = dynamics.ChargedCoagulationStrategy(
        "particle_resolved",
        dynamics.HardSphereKernelStrategy(),
        use_direct_kernel=direct,
    )
    simulation = CPUSimulation(
        state, dynamics.Coagulation(strategy), time_step=dt
    )
    calls = []
    if override:
        original_diffusion = strategy.diffusive_knudsen.__func__

        def custom_diffusion(*args, **kwargs):
            calls.append(True)
            return original_diffusion(*args, **kwargs)

        monkeypatch.setattr(
            type(strategy), "diffusive_knudsen", custom_diffusion
        )
    with monkeypatch.context() as patch:
        patch.setattr(_native_step, "_direct_kernel", forbidden)
        patch.setattr(_native_step, "step_native", forbidden)
        rows = simulation.cite().data()["components"]
    components = {row["component"]: row for row in rows}
    assert components[f"use_direct_kernel={direct}"]["basis"] == "configured"
    assert not calls
    if override:
        assert components[type(strategy).__name__]["gap"] == "opaque"
        assert "optimized matrix" not in components
    expected = "direct pair evaluator" if direct else "binned pair evaluator"
    assert components[expected]["basis"] == "conditional"
    assert components[expected]["gap"] == "unindexed"

    selector = _native_step.particle_resolved_method
    original = selector.get_particle_resolved_coagulation_step
    callbacks = []

    def record(**kwargs):
        callbacks.append(callable(kwargs["kernel_index_func"]))
        return original(**kwargs)

    monkeypatch.setattr(
        selector, "get_particle_resolved_coagulation_step", record
    )
    simulation.step(dt)
    assert callbacks == [direct]
    assert bool(calls) == override


def test_competing_export_leaves_winner_intact(monkeypatch, tmp_path):
    """A destination published by a competing writer always survives."""
    state, process, dt = scenario("coagulation")
    preview = CPUSimulation(state, process, time_step=dt).cite()
    path = tmp_path / "sources.zip"
    link = os.link

    def compete(staged, target):
        target.write_bytes(b"other writer")
        link(staged, target)

    monkeypatch.setattr(os, "link", compete)
    with pytest.raises(FileExistsError):
        preview.export(path, format="bibtex")
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"other writer"
    with pytest.raises(ValueError, match=".zip"):
        preview.export(tmp_path / "mistyped.bib", format="bibtex")


def test_matrix_rejects_custom_kernel_model_dispatch(monkeypatch):
    """An overridden model kernel is opaque even if its class is supported."""
    strategy = dynamics.ChargedCoagulationStrategy(
        "discrete", dynamics.HardSphereKernelStrategy()
    )
    simulation = CPUSimulation(
        discrete_state.__wrapped__(),
        dynamics.Coagulation(strategy),
        time_step=0.1,
    )
    monkeypatch.setattr(dynamics.HardSphereKernelStrategy, "kernel", forbidden)
    rows = simulation.cite().data()["components"]
    assert all(row["component"] != "optimized matrix" for row in rows)
    assert rows[-1]["gap"] == "opaque"
    assert rows[-1]["component"] == "HardSphereKernelStrategy"


def test_replaced_composite_kernel_hides_configured_children(monkeypatch):
    """A successful substitute kernel can bypass every configured child."""
    brown = dynamics.BrownianCoagulationStrategy("discrete")
    composite = dynamics.CombineCoagulationStrategy([brown])
    simulation = CPUSimulation(
        discrete_state.__wrapped__(),
        dynamics.Coagulation(composite),
        time_step=0.1,
    )
    calls = []

    def substitute(self, particle, **kwargs):
        calls.append(True)
        return np.zeros((particle.n_particles, particle.n_particles))

    monkeypatch.setattr(type(composite), "kernel", substitute)
    monkeypatch.setattr(type(brown), "kernel", forbidden)
    rows = simulation.cite().data()["components"]
    assert rows[-1]["component"] == type(composite).__name__
    assert rows[-1]["gap"] == "opaque"
    assert all(".strategies[" not in row["path"] for row in rows)
    assert not calls
    simulation.step(0.1)
    assert simulation.time == 0.1 and calls


def test_reference_model_dimensionless_override_is_opaque(monkeypatch):
    """Reference evaluation selects the model's own dimensionless law."""
    model = dynamics.HardSphereKernelStrategy()
    strategy = dynamics.ChargedCoagulationStrategy("discrete", model)
    simulation = CPUSimulation(
        discrete_state.__wrapped__(),
        dynamics.Coagulation(strategy, algorithm_mode="reference"),
        time_step=0.1,
    )
    native = type(model).dimensionless
    calls = []

    def replacement(*args, **kwargs):
        calls.append(True)
        return native(*args, **kwargs)

    monkeypatch.setattr(type(model), "dimensionless", replacement)
    rows = simulation.cite().data()["components"]
    assert rows[-1]["component"] == type(model).__name__
    assert rows[-1]["gap"] == "opaque"
    assert not calls
    simulation.step(0.1)
    assert calls


def test_resolved_evaluator_requires_native_inherited_step(monkeypatch):
    """A shared descriptor can select a different step for the charged owner."""
    state, _, dt = scenario("coagulation")
    strategy = dynamics.ChargedCoagulationStrategy(
        "particle_resolved",
        dynamics.HardSphereKernelStrategy(),
        use_direct_kernel=True,
    )
    simulation = CPUSimulation(
        state, dynamics.Coagulation(strategy), time_step=dt
    )
    base = dynamics.CoagulationStrategyABC
    native_step = base.step
    bindings = []
    steps = []

    def substitute(*, particle, **kwargs):
        steps.append(True)
        return particle

    class OwnerStep:
        def __get__(self, instance, owner):
            bindings.append(owner)
            return native_step if owner is base else substitute

    monkeypatch.setattr(base, "step", OwnerStep())
    monkeypatch.setattr(_native_step, "_direct_kernel", forbidden)
    rows = simulation.cite().data()["components"]
    assert not bindings
    assert all(row["component"] != "direct pair evaluator" for row in rows)
    assert any(
        row.get("gap") == "opaque"
        and row["component"] == type(strategy).__name__
        for row in rows
    )
    simulation.step(dt)
    assert simulation.time == dt and steps == [True]


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_particle_transport_candidates_and_observation(mode, monkeypatch):
    """Brownian previews name dependencies without observing a run."""
    from particula.gas.properties import dynamic_viscosity, mean_free_path
    from particula.particles.properties import (
        aerodynamic_mobility_module as mobility,
    )
    from particula.particles.properties import knudsen_number_module as kn
    from particula.particles.properties import (
        mean_thermal_speed_module as speed,
    )
    from particula.particles.properties import slip_correction_module as slip

    state = discrete_state.__wrapped__()
    process = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("discrete"), algorithm_mode=mode
    )
    sim = CPUSimulation(state, process, time_step=0.1, capture_citations=True)
    with monkeypatch.context() as patch:
        patch.setattr(mean_free_path, "seen_marks", forbidden)
        patch.setattr(dynamic_viscosity, "seen_marks", forbidden)
        patch.setattr(kn, "seen_marks", forbidden)
        patch.setattr(slip, "seen_marks", forbidden)
        patch.setattr(mobility, "seen_marks", forbidden)
        patch.setattr(speed, "seen_marks", forbidden)
        patch.setattr(CPUSimulation, "step", forbidden)
        preview = sim.cite()
    uses = [
        row
        for row in preview.data()["components"]
        if row.get("scope") not in (None, "particula")
    ]
    assert {row["scope"] for row in uses} == {
        scope.removesuffix(".numpy") for scope in BROWNIAN_TRANSPORT
    } | {
        "coagulation.discrete.gain",
        "coagulation.discrete.loss",
        "coagulation.brownian.collection",
        "coagulation.brownian.kernel",
        "coagulation.brownian.discrete",
    }
    for use in uses:
        assert use["basis"] == "conditional"
        assert (
            use["path"]
            == "processes[0].coagulation_strategy." + use["component"]
        )
    assert sim.cite(mode="observed").snapshots() == ()
    with citations.collect() as outer:
        sim.step(0.1)
    assert outer.cite().snapshots()[0].data()["observed"] == ["particula"]
    assert sim.cite() == preview
    assert sim.cite(mode="observed").snapshots()[0].data()[
        "observed"
    ] == sorted([*_step_uses(mode), "particula"])
    sim._processes[0].coagulation_strategy.kernel = forbidden
    assert _preview_scopes(sim.cite()) == {"particula"}


def test_direct_zero_step_and_rejected_rate_do_not_observe_helpers(monkeypatch):
    """Direct native owners also suppress validation and discarded values."""
    from particula import particles

    state = discrete_state.__wrapped__()
    process = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("discrete"),
        algorithm_mode="reference",
    )
    original = particles.get_knudsen_number
    computed = []

    def counted(*args, **kwargs):
        value = original(*args, **kwargs)
        computed.append(value)
        return value

    monkeypatch.setattr(particles, "get_knudsen_number", counted)
    initial = state.particles.population.copy()
    with citations.collect() as rejected:
        process.execute(state, 0.0)
        assert computed

        def invalid_rate(*args):
            assert original(1.0, 2.0) == 0.5
            raise ValueError("rejected after transport")

        monkeypatch.setattr(type(process), "_rate_box", invalid_rate)
        with pytest.raises(ValueError, match="rejected after transport"):
            process.rate(state)
    np.testing.assert_array_equal(state.particles.population, initial)
    assert rejected.cite().snapshots() == ()


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_native_brownian_rate_credits_successful_transport(mode):
    """Stage transport helpers through a completed direct rate query."""
    state = discrete_state.__wrapped__()
    process = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("discrete"), algorithm_mode=mode
    )
    expected = process.rate(state)
    with citations.collect() as query:
        actual = process.rate(state)
    np.testing.assert_array_equal(actual, expected)
    assert query.cite().snapshots()[0].data()["observed"] == _rate_uses(mode)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_empty_bins_keep_brownian_transport_and_loss(mode):
    """Positive radii still select the kernel and loss when gain is skipped."""
    state = discrete_state.__wrapped__()
    state.particles.population[:] = 0
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    process = dynamics.Coagulation(strategy, algorithm_mode=mode)
    expected = _rate_uses(mode)
    expected.remove("coagulation.discrete.gain.spline")

    with citations.collect() as direct:
        net = strategy.net_rate(
            state.particles, 298.15, 101325.0, algorithm_mode=mode
        )
    np.testing.assert_array_equal(net, np.zeros(4))
    assert direct.cite().snapshots()[0].data()["observed"] == expected

    with citations.collect() as query:
        np.testing.assert_array_equal(process.rate(state), np.zeros((1, 4)))
    assert query.cite().snapshots()[0].data()["observed"] == expected

    other = "optimized" if mode == "reference" else "reference"
    populated = dynamics.Coagulation(strategy, algorithm_mode=other)
    with citations.collect() as combined:
        process.rate(state)
        populated.rate(discrete_state.__wrapped__())
    assert combined.cite().snapshots()[0].data()["observed"] == sorted(
        set(expected) | set(_rate_uses(other))
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("operation", ["execute", "rate", "advance"])
def test_statistical_boundaries_do_not_collect_transport(mode, operation):
    """Statistical rate, step and cycle never certify nested helper calls."""
    from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
        _two_modes,
    )
    from particula.execution.statistical_coupling import StatisticalCoupling

    state = _two_modes([3, 2])
    process = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("particle_resolved"),
        algorithm_mode=mode,
    )
    with citations.collect() as outer:
        if operation == "advance":
            StatisticalCoupling().advance(state, [process], None, 0.01, 0.0)
        elif operation == "rate":
            process.rate(state)
        else:
            process.execute(state, 0.01)
    assert outer.cite().snapshots() == ()


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_rejected_statistical_step_retains_prior_selection(mode):
    """A failed weighted collision attempt leaves earlier evidence intact."""
    from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
        _two_modes,
    )

    state = _two_modes([3, 2], buffer_capacity=2)
    process = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("particle_resolved"),
        algorithm_mode=mode,
        statistical_max_events=1,
    )
    earlier = CPUSimulation(
        discrete_state.__wrapped__(),
        dynamics.Coagulation(dynamics.BrownianCoagulationStrategy("discrete")),
        time_step=0.1,
    )
    with citations.collect() as outer:
        earlier.step(0.1)
        with pytest.raises(RuntimeError, match="event budget exhausted"):
            process.execute(state, 1e18)
    assert outer.cite().snapshots()[0].data()["observed"] == ["particula"]


def test_rejected_brownian_rate_discards_actual_transport(monkeypatch):
    """A downstream rejection rolls back even successful native transport."""
    from particula import particles
    from particula.dynamics.coagulation import brownian_kernel

    process = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("discrete")
    )
    state = discrete_state.__wrapped__()
    original = particles.get_knudsen_number
    calls = []

    def measured(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result)
        return result

    def reject(*args, **kwargs):
        raise ValueError("reject completed transport")

    monkeypatch.setattr(particles, "get_knudsen_number", measured)
    monkeypatch.setattr(brownian_kernel, "get_brownian_kernel", reject)
    with citations.collect() as outer:
        with pytest.raises(ValueError, match="reject completed transport"):
            process.rate(state)
    assert len(calls) == 1
    assert outer.cite().snapshots() == ()


def test_replaced_box_rate_cannot_certify_discarded_calculation(monkeypatch):
    """Successful custom results cannot certify a discarded native helper."""
    from particula import particles

    process = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("discrete")
    )

    def custom(self, state):
        particles.get_knudsen_number(1.0, 2.0)
        return np.zeros(state.particles.n_particles)

    monkeypatch.setattr(type(process), "_rate_box", custom)
    with citations.collect() as outer:
        process.rate(discrete_state.__wrapped__())
    assert outer.cite().snapshots() == ()


def test_statistical_cycle_masks_its_own_dispatch():
    """Nested unaudited work is masked independently of concrete process guards."""
    from particula import particles
    from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
        _two_modes,
    )
    from particula.execution.statistical_coupling import StatisticalCoupling

    class Query:
        def execute(self, state, duration, **kwargs):
            assert particles.get_knudsen_number(2.0, 1.0) == 2.0
            return state

    with citations.collect() as outer:
        StatisticalCoupling().advance(
            _two_modes([3, 2]), [Query()], None, 0.01, 0.0
        )
    assert outer.cite().snapshots() == ()


def test_direct_rate_admits_only_reviewed_helper(monkeypatch):
    """A future standalone enrollment cannot silently enroll its rate owner."""
    process = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("discrete")
    )
    from particula.particles.properties import knudsen_number_module as kn

    original = kn._record_native_result

    def another_enrollment(*args):
        original(*args)
        _collection.mark("unreviewed.standalone")

    monkeypatch.setattr(kn, "_record_native_result", another_enrollment)
    state = discrete_state.__wrapped__()
    with citations.collect() as run:
        process.coagulation_strategy.kernel(state.particles, 300.0, 101325.0)
        process.rate(state)
        process.rate(state)
    assert run.cite().snapshots()[0].data()["observed"] == _rate_uses(
        "optimized"
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_public_brownian_queries_commit_only_successful_results(
    monkeypatch, mode
):
    """A direct successful query requires the native downstream pair law."""
    from particula.dynamics.coagulation import brownian_kernel
    from particula.runnable import RunnableABC

    state = discrete_state.__wrapped__()
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    process = dynamics.Coagulation(strategy, algorithm_mode=mode)
    options = dict(
        particle=state.particles,
        temperature=300.0,
        pressure=101325.0,
        algorithm_mode=mode,
    )
    for method in (strategy.kernel, strategy.net_rate):
        with citations.collect() as successful:
            method(**options)
        assert successful.cite().snapshots()[0].data()["observed"] == (
            _kernel_uses(mode)
            if method == strategy.kernel
            else _rate_uses(mode)
        )
    system_args = (
        state.particles.radii[0],
        state.particles.masses[0, :, 0],
        300.0,
        101325.0,
    )
    system_kernel = brownian_kernel.get_brownian_kernel_via_system_state
    expected = system_kernel(*system_args, algorithm_mode=mode)
    with citations.collect() as successful:
        actual = system_kernel(*system_args, algorithm_mode=mode)
    np.testing.assert_array_equal(actual, expected)
    assert successful.cite().snapshots()[0].data()["observed"] == _kernel_uses(
        mode
    )
    with citations.collect() as successful:
        RunnableABC.rate(self=process, aerosol=state)
    assert successful.cite().snapshots()[0].data()["observed"] == _rate_uses(
        mode
    )

    def discard(**kwargs):
        return np.zeros((len(kwargs["particle_radius"]),) * 2)

    monkeypatch.setattr(brownian_kernel, "get_brownian_kernel", discard)
    with citations.collect() as opaque:
        strategy.kernel(**options)
        strategy.net_rate(**options)
        process.rate(state)
        brownian_kernel.get_brownian_kernel_via_system_state(
            state.particles.radii[0],
            state.particles.masses[0, :, 0],
            300.0,
            101325.0,
            algorithm_mode=mode,
        )
    assert opaque.cite().snapshots() == ()
    sim = CPUSimulation(state, process, time_step=0.01)
    assert _preview_scopes(sim.cite()) == {"particula"}


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_failed_public_brownian_strategy_rolls_back(mode, monkeypatch):
    """Overflows and later pair failures preserve the entry evidence."""
    from particula.dynamics.coagulation import brownian_kernel

    state = discrete_state.__wrapped__()
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    options = dict(
        particle=state.particles,
        temperature=300.0,
        pressure=101325.0,
        algorithm_mode=mode,
    )
    state.particles.population[:] = 1e170
    with citations.collect() as query, np.errstate(over="raise"):
        with pytest.raises((FloatingPointError, ValueError)):
            strategy.net_rate(**options)
    assert query.cite().snapshots() == ()
    process = dynamics.Coagulation(strategy, algorithm_mode=mode)
    with citations.collect() as query, np.errstate(over="raise"):
        with pytest.raises((FloatingPointError, ValueError)):
            process.rate(state)
    assert query.cite().snapshots() == ()

    # A real pair overflow after transport must preserve earlier evidence.
    from particula import particles

    state.particles.population[:] = 1.0
    with citations.collect() as earlier, np.errstate(over="raise"):
        particles.get_knudsen_number(1.0, 2.0)
        with pytest.raises((ValueError, FloatingPointError)):
            strategy.kernel(**{**options, "pressure": 1e-120})
    assert earlier.cite().snapshots()[0].data()["observed"] == [
        "particle.transport.knudsen.numpy"
    ]
    with citations.collect() as empty, np.errstate(over="raise"):
        with pytest.raises((ValueError, FloatingPointError)):
            strategy.kernel(**{**options, "pressure": 1e-120})
    assert empty.cite().snapshots() == ()

    def reject(**kwargs):
        raise ValueError("pair rejected")

    monkeypatch.setattr(brownian_kernel, "get_brownian_kernel", reject)
    with citations.collect() as query:
        with pytest.raises(ValueError, match="pair rejected"):
            strategy.kernel(**options)
    assert query.cite().snapshots() == ()
    with citations.collect() as query:
        with pytest.raises(ValueError, match="pair rejected"):
            brownian_kernel.get_brownian_kernel_via_system_state(
                state.particles.radii[0],
                state.particles.masses[0, :, 0],
                300.0,
                101325.0,
                algorithm_mode=mode,
            )
    assert query.cite().snapshots() == ()


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_detached_gas_copy_does_not_supply_rate_evidence(mode):
    """A zero rate cannot inherit an auxiliary quotient from detached setup."""
    from particula import particles
    from particula.gas.gas_data import GasData

    state = discrete_state.__wrapped__()

    class CopyQuery(GasData):
        def copy(self):
            assert particles.get_knudsen_number(1.0, 2.0) == 0.5
            assert particles.get_cunningham_slip_correction(0.0) == 1.0
            return super().copy()

    gas = state.gas
    state.gas = CopyQuery(
        gas.name, gas.molar_mass, gas.concentration, gas.partitioning
    )
    state.particles.masses[:] = 0
    state.particles.population[:] = 0
    process = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("discrete"), algorithm_mode=mode
    )
    with citations.collect() as run:
        assert not np.any(process.rate(state))
    assert run.cite().snapshots()[0].data()["observed"] == [_loss_use(mode)]


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "operation", ["system_kernel", "net_rate", "process_rate"]
)
def test_nonfinite_brownian_return_preserves_warnings_without_credit(
    mode, operation
):
    """A warning-returning calculation retains its numeric result and no new use."""
    import warnings

    from particula.dynamics.coagulation import brownian_kernel

    state = discrete_state.__wrapped__()
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    process = dynamics.Coagulation(strategy, algorithm_mode=mode)
    state.particles.population[:] = 1e170

    def run():
        if operation == "process_rate":
            return process.rate(state)
        if operation == "net_rate":
            return strategy.net_rate(
                state.particles, 300.0, 101325.0, algorithm_mode=mode
            )
        return brownian_kernel.get_brownian_kernel_via_system_state(
            state.particles.radii[0],
            state.particles.masses[0, :, 0],
            300.0,
            1e-120,
            algorithm_mode=mode,
        )

    with (
        np.errstate(divide="warn", over="warn", invalid="warn", under="ignore"),
        warnings.catch_warnings(record=True) as expected,
    ):
        warnings.simplefilter("always")
        baseline = run()
    with (
        citations.collect() as scope,
        np.errstate(divide="warn", over="warn", invalid="warn", under="ignore"),
        warnings.catch_warnings(record=True) as actual,
    ):
        warnings.simplefilter("always")
        result = run()
    assert expected
    assert not np.all(np.isfinite(result))
    np.testing.assert_equal(result, baseline)
    assert [(w.category, str(w.message)) for w in actual] == [
        (w.category, str(w.message)) for w in expected
    ]
    assert scope.cite().snapshots() == ()
    earlier = CPUSimulation(
        discrete_state.__wrapped__(),
        dynamics.Coagulation(dynamics.BrownianCoagulationStrategy("discrete")),
        time_step=0.1,
    )
    with citations.collect() as kept, np.errstate(all="ignore"):
        earlier.step(0.1)
        run()
    assert kept.cite().snapshots()[0].data()["observed"] == ["particula"]


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("operation", ["kernel", "net_rate", "process_rate"])
def test_setup_quotient_is_not_brownian_transport(mode, operation):
    """User conversion and dispatch can ask unrelated questions during a zero query."""
    from particula import particles
    from particula.aerosol import Aerosol

    state = discrete_state.__wrapped__()
    state.particles.masses[:] = 0
    state.particles.population[:] = 0
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    process = dynamics.Coagulation(strategy, algorithm_mode=mode)
    calls = []

    def auxiliary():
        calls.append(particles.get_knudsen_number(1.0, 2.0))

    class AuxiliaryTemperature(float):
        def __float__(self):
            auxiliary()
            return super().__float__()

    class AuxiliaryAerosol(Aerosol):
        @property
        def particles(self):
            auxiliary()
            return super().particles

        @particles.setter
        def particles(self, value):
            Aerosol.particles.__set__(self, value)

    aerosol = AuxiliaryAerosol(
        particles=state.particles, gas=state.gas, environment=state.environment
    )
    calls.clear()
    with citations.collect() as scope:
        if operation == "process_rate":
            result = process.rate(aerosol)
        else:
            result = getattr(strategy, operation)(
                state.particles,
                AuxiliaryTemperature(300.0),
                101325.0,
                algorithm_mode=mode,
            )
    assert calls and not np.any(result)
    assert scope.cite().snapshots() == ()


def test_replaced_kernel_selector_runs_and_cannot_supply_native_rate_credit(
    monkeypatch,
):
    """An opt-in query still executes the replaced selector exactly once."""
    from particula import particles

    state = discrete_state.__wrapped__()
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    calls = []

    def discard(strategy, particle, *args, **kwargs):
        calls.append(particles.get_knudsen_number(1.0, 2.0))
        return np.zeros((particle.n_particles, particle.n_particles))

    monkeypatch.setattr(_native_step, "_call_strategy_kernel", discard)
    with citations.collect() as scope:
        value = strategy.net_rate(state.particles, 300.0, 101325.0)
    assert calls == [0.5]
    assert not np.any(value)
    assert scope.cite().snapshots() == ()


@pytest.mark.parametrize("layer", ["material", "system"])
def test_custom_brownian_law_uses_its_ordinary_call_signature(
    monkeypatch, layer
):
    """An opaque replacement receives the same arguments with capture enabled."""
    from particula import particles
    from particula.dynamics.coagulation import brownian_kernel
    from particula.dynamics.coagulation.coagulation_strategy import (
        brownian_coagulation_strategy as brownian,
    )

    state = discrete_state.__wrapped__()
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    calls = []

    def custom_material(
        strategy,
        particle,
        temperature,
        pressure,
        *,
        algorithm_mode,
        system_kernel,
    ):
        calls.append(particles.get_knudsen_number(1.0, 2.0))
        return np.zeros((particle.n_particles, particle.n_particles))

    def custom_system(
        radii, masses, temperature, pressure, efficiency, *, algorithm_mode
    ):
        calls.append(particles.get_knudsen_number(1.0, 2.0))
        return np.zeros((len(radii), len(radii)))

    if layer == "material":
        monkeypatch.setattr(brownian, "_material_kernel", custom_material)
    else:
        monkeypatch.setattr(
            brownian_kernel, "_system_state_kernel", custom_system
        )
    with citations.collect() as scope:
        value = strategy.kernel(state.particles, 300.0, 101325.0)
    assert calls == [0.5] and not np.any(value)
    assert scope.cite().snapshots() == ()


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("replacement", ["consumers", "material"])
@pytest.mark.parametrize("hook", ["temperature", "particle_validation"])
def test_validation_can_replace_actual_brownian_dispatch(
    monkeypatch, mode, replacement, hook
):
    """Capture preserves call counts, warnings, and results after validation hooks."""
    import warnings

    from particula.dynamics.coagulation.coagulation_strategy import (
        brownian_coagulation_strategy as brownian,
    )

    state = discrete_state.__wrapped__()
    particle = state.particles
    method_name = {"material": "kernel", "consumers": "net_rate"}[replacement]
    prior = CPUSimulation(
        discrete_state.__wrapped__(),
        dynamics.Coagulation(dynamics.BrownianCoagulationStrategy("discrete")),
        time_step=0.1,
    )

    def evaluate():
        strategy = dynamics.BrownianCoagulationStrategy("discrete")
        calls = []

        def zero(name, shape):
            calls.append(name)
            warnings.warn(name, UserWarning, stacklevel=2)
            return np.zeros(shape)

        def material(*args, **kwargs):
            return zero("material", (particle.n_particles,) * 2)

        def replace_dispatch():
            calls.append("validate")
            if replacement == "material":
                patch.setattr(brownian, "_material_kernel", material)
            else:
                strategy.loss_rate = lambda **kw: zero(
                    "loss", particle.n_particles
                )
                strategy.gain_rate = lambda **kw: zero(
                    "gain", particle.n_particles
                )

        class Temperature(float):
            def __float__(self):
                replace_dispatch()
                return super().__float__()

        original_validate = particle.validate_representation

        def validate():
            replace_dispatch()
            return original_validate()

        method = getattr(strategy, method_name)
        with (
            monkeypatch.context() as patch,
            warnings.catch_warnings(record=True) as emitted,
        ):
            warnings.simplefilter("always")
            temperature = 300.0
            if hook == "temperature":
                temperature = Temperature(300.0)
            else:
                patch.setattr(particle, "validate_representation", validate)
            result = method(
                particle, temperature, 101325.0, algorithm_mode=mode
            )
        assert not np.any(result)
        assert calls.count("validate") > 0
        expected = {"material": ["material"], "consumers": ["loss", "gain"]}[
            replacement
        ]
        assert [name for name in calls if name != "validate"] == expected
        return (
            calls,
            result.dtype,
            result.shape,
            result.tobytes(),
            [(w.category, str(w.message)) for w in emitted],
        )

    baseline = evaluate()
    with citations.collect() as empty:
        assert evaluate() == baseline
    assert empty.cite().snapshots() == ()
    with citations.collect() as kept:
        prior.step(0.1)
        assert evaluate() == baseline
    assert kept.cite().snapshots()[0].data()["observed"] == ["particula"]
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    method = getattr(strategy, method_name)
    with citations.collect() as native:
        assert np.any(method(particle, 300.0, 101325.0, algorithm_mode=mode))
    expected = (
        _rate_uses(mode) if method_name == "net_rate" else _kernel_uses(mode)
    )
    assert native.cite().snapshots()[0].data()["observed"] == expected


def _brownian_query_calls(particle, mode, temperature, pressure):
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    args = (particle, temperature, pressure)
    system_args = (
        particle.radii[0],
        particle.masses[0, :, 0],
        temperature,
        pressure,
    )
    for method, inputs in (
        (strategy.kernel, args),
        (strategy.net_rate, args),
        (dynamics.get_brownian_kernel_via_system_state, system_args),
    ):
        yield lambda method=method, inputs=inputs: method(
            *inputs, algorithm_mode=mode
        )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "scalar",
    [
        np.int8,
        np.uint8,
        np.int16,
        np.uint16,
        np.int32,
        np.uint32,
        np.int64,
        np.uint64,
        np.longlong,
        np.ulonglong,
        np.float64,
    ],
)
def test_brownian_native_scalar_controls(mode, scalar):
    """All native integer widths and binary64 accept the same physical inputs."""
    particle = discrete_state.__wrapped__().particles
    calls = _brownian_query_calls(particle, mode, scalar(100), scalar(100))
    for call, uses in zip(
        calls,
        (_kernel_uses(mode), _rate_uses(mode), _kernel_uses(mode)),
        strict=True,
    ):
        expected = call()
        with citations.collect() as query:
            result = call()
        assert np.any(expected) and np.all(np.isfinite(expected))
        np.testing.assert_array_equal(result, expected, strict=True)
        assert query.cite().snapshots()[0].data()["observed"] == uses


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_brownian_custom_scalar_controls_remain_opaque(mode):
    """An integer subclass keeps its ordinary conversions and numerical output."""

    class Custom(np.int32):
        def __float__(self):
            conversions.append(1)
            return super().__float__()

    particle = discrete_state.__wrapped__().particles
    for call in _brownian_query_calls(particle, mode, Custom(100), Custom(100)):
        conversions = []
        expected = call()
        before = len(conversions)
        with citations.collect() as query:
            result = call()
        assert len(conversions) == 2 * before
        np.testing.assert_array_equal(result, expected, strict=True)
        assert query.cite().snapshots() == ()


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_mixed_object_box_rate_preserves_return(mode, monkeypatch):
    """A native box and an opaque Decimal box retain their stacked object dtype."""
    from decimal import Decimal

    from particula.particles import ParticleData
    from particula.tests.cpu_batch_test import state as two_boxes

    state = two_boxes()
    p = discrete_state.__wrapped__().particles
    state.particles = ParticleData(
        masses=p.masses.repeat(2, axis=0),
        population=p.population.repeat(2, axis=0),
        charge=p.charge.repeat(2, axis=0),
        density=p.density,
        volume=p.volume.repeat(2),
        distribution_type="discrete",
    )
    process = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("discrete"), algorithm_mode=mode
    )
    value = Decimal("1.125")
    original_view = _cpu_batch.box_view

    def evaluate():
        def late_box_view(aerosol, index):
            if index == 1:
                patch.setattr(
                    type(process),
                    "_rate_box",
                    lambda self, state: np.full(4, value),
                )
            return original_view(aerosol, index)

        with monkeypatch.context() as patch:
            patch.setattr(_cpu_batch, "box_view", late_box_view)
            return process.rate(state)

    expected = evaluate()
    with citations.collect() as run:
        actual = evaluate()
    assert actual.shape == (2, 4) and actual.dtype == object
    assert all(type(v) is Decimal for v in actual[1])
    assert np.any(expected[0])
    np.testing.assert_array_equal(actual, expected)
    assert run.cite().snapshots() == ()


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("outer_material", [True, False])
@pytest.mark.parametrize("inner_kind", ["system", "kernel", "net", "process"])
def test_nested_validation_query_preserves_outer_receipt(
    mode, outer_material, inner_kind, monkeypatch
):
    """Numerical work in validation neither supplies nor erases the outer rate."""
    particle = discrete_state.__wrapped__().particles
    if not outer_material:
        particle.masses[:] = 0
        particle.population[:] = 0
    other = discrete_state.__wrapped__()
    inner_kernel, inner_net, inner_system = _brownian_query_calls(
        other.particles, mode, 300.0, 101325.0
    )
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    process = dynamics.Coagulation(strategy, algorithm_mode=mode)
    inner = {
        "system": inner_system,
        "kernel": inner_kernel,
        "net": inner_net,
        "process": lambda: process.rate(other),
    }[inner_kind]
    validate = particle.validate_representation
    calls = []

    def probe():
        assert np.any(inner())
        calls.append(True)
        return validate()

    monkeypatch.setattr(particle, "validate_representation", probe)
    expected = strategy.net_rate(particle, 300.0, 101325.0, algorithm_mode=mode)
    count = len(calls)
    with citations.collect() as run:
        result = strategy.net_rate(
            particle, 300.0, 101325.0, algorithm_mode=mode
        )
    assert count and len(calls) == 2 * count
    np.testing.assert_array_equal(result, expected, strict=True)
    expected_uses = _rate_uses(mode) if outer_material else [_loss_use(mode)]
    assert run.cite().snapshots()[0].data()["observed"] == expected_uses


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "scalar", [np.float16, np.float32, np.float64, np.longdouble]
)
def test_native_collision_efficiency_scalar(mode, scalar):
    """A finite native efficiency uses Brownian transport in either pair law."""
    particle = discrete_state.__wrapped__().particles
    args = (
        particle.radii[0],
        particle.masses[0, :, 0],
        300.0,
        101325.0,
        scalar(0.75),
    )
    method = dynamics.get_brownian_kernel_via_system_state
    expected = method(*args, algorithm_mode=mode)
    with citations.collect() as run:
        result = method(*args, algorithm_mode=mode)
    np.testing.assert_array_equal(result, expected, strict=True)
    assert np.all(np.isfinite(result)) and np.any(result)
    assert run.cite().snapshots()[0].data()["observed"] == _kernel_uses(mode)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "installation", ["particle_validation", "gas_viscosity"]
)
def test_self_restoring_slip_dispatch_discards_quotient(
    mode, installation, monkeypatch
):
    """Restoring a module binding during the call cannot change its provenance."""
    from particula import gas, particles

    particle = discrete_state.__wrapped__().particles
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    host, method = {
        "particle_validation": (particle, "validate_representation"),
        "gas_viscosity": (gas, "get_dynamic_viscosity"),
    }[installation]
    original = getattr(host, method)
    native = particles.get_cunningham_slip_correction

    def evaluate():
        calls = []

        def discard(knudsen_number):
            calls.append("slip")
            patch.setattr(particles, "get_cunningham_slip_correction", native)
            return np.ones_like(knudsen_number)

        def install(*args, **kwargs):
            patch.setattr(particles, "get_cunningham_slip_correction", discard)
            return original(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(host, method, install)
            value = strategy.kernel(
                particle, 300.0, 101325.0, algorithm_mode=mode
            )
        assert calls == ["slip"]
        return value

    expected = evaluate()
    with citations.collect() as opaque:
        actual = evaluate()
    np.testing.assert_array_equal(actual, expected, strict=True)
    assert opaque.cite().snapshots() == ()
    with citations.collect() as normal:
        native_kernel = strategy.kernel(
            particle, 300.0, 101325.0, algorithm_mode=mode
        )
    assert np.any(native_kernel != actual)
    assert normal.cite().snapshots()[0].data()["observed"] == _kernel_uses(mode)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("scalar", [np.float16, np.float32, np.longdouble])
def test_rejected_thermodynamic_scalar_keeps_native_error(mode, scalar):
    """These inputs produce a gas-path scalar outside the Kn helper contract."""
    particle = discrete_state.__wrapped__().particles
    for call in _brownian_query_calls(particle, mode, scalar(100), scalar(100)):
        with pytest.raises(TypeError) as baseline:
            call()
        with citations.collect() as run, pytest.raises(TypeError) as captured:
            call()
        assert str(captured.value) == str(baseline.value)
        assert run.cite().snapshots() == ()


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("reject_reduction", [True, False])
def test_late_opaque_quotient_is_never_reduced(
    mode, reject_reduction, monkeypatch
):
    """A replacement's array is consumed normally, without citation reductions."""
    import warnings

    from particula import particles
    from particula.dynamics.coagulation import brownian_kernel

    p = discrete_state.__wrapped__().particles
    args = (p.radii[0], p.masses[0, :, 0], 300.0, 101325.0)
    method = dynamics.get_brownian_kernel_via_system_state
    validate = brownian_kernel.validate_algorithm_mode
    native_knudsen = particles.get_knudsen_number

    class Opaque(np.ndarray):
        def max(self, *args, **kwargs):
            warnings.warn(
                "opaque quotient reduction", UserWarning, stacklevel=2
            )
            if reject_reduction:
                raise RuntimeError("opaque quotient reduction")
            return super().max(*args, **kwargs)

        def __array_ufunc__(self, ufunc, operation, *inputs, **kwargs):
            def ordinary(x):
                return np.asarray(x) if isinstance(x, Opaque) else x

            if "out" in kwargs:
                kwargs["out"] = tuple(ordinary(x) for x in kwargs["out"])
            return getattr(ufunc, operation)(*map(ordinary, inputs), **kwargs)

    def evaluate():
        calls = []

        def replacement(path, radii):
            calls.append("quotient")
            patch.setattr(particles, "get_knudsen_number", native_knudsen)
            return native_knudsen(path, radii).view(Opaque)

        def install(*args, **kwargs):
            patch.setattr(particles, "get_knudsen_number", replacement)
            return validate(*args, **kwargs)

        with (
            monkeypatch.context() as patch,
            warnings.catch_warnings(record=True) as emitted,
        ):
            patch.setattr(brownian_kernel, "validate_algorithm_mode", install)
            warnings.simplefilter("always")
            result = method(*args, algorithm_mode=mode)
        assert calls == ["quotient"]
        return result, [(w.category, str(w.message)) for w in emitted]

    expected, warnings_off = evaluate()
    with citations.collect() as run:
        actual, warnings_on = evaluate()
    assert np.all(np.isfinite(expected)) and np.any(expected)
    np.testing.assert_array_equal(actual, expected, strict=True)
    assert warnings_on == warnings_off == []
    assert run.cite().snapshots() == ()


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_mutating_optimized_backend_requesting_fallback(mode, monkeypatch):
    """The fallback uses modified arrays whenever the opaque backend ran."""
    import warnings

    from particula.dynamics.coagulation import brownian_kernel

    p = discrete_state.__wrapped__().particles
    args = (p.radii[0], p.masses[0, :, 0], 300.0, 101325.0)
    method = dynamics.get_brownian_kernel_via_system_state
    ordinary = method(*args, algorithm_mode=mode)
    validate = brownian_kernel.validate_algorithm_mode
    backend = brownian_kernel.brownian_kernel_optimized

    def evaluate():
        calls = []

        def modified(**kwargs):
            calls.append("backend")
            patch.setattr(brownian_kernel, "brownian_kernel_optimized", backend)
            kwargs["diffusivity_particle"][:] = 1e-9
            kwargs["g_collection_term_particle"][:] = 1e-8
            return None

        def install(*args, **kwargs):
            patch.setattr(
                brownian_kernel, "brownian_kernel_optimized", modified
            )
            return validate(*args, **kwargs)

        with (
            monkeypatch.context() as patch,
            warnings.catch_warnings(record=True) as emitted,
        ):
            warnings.simplefilter("always")
            patch.setattr(brownian_kernel, "validate_algorithm_mode", install)
            value = method(*args, algorithm_mode=mode)
        assert calls == (["backend"] if mode == "optimized" else [])
        return value, [(w.category, str(w.message)) for w in emitted]

    expected, warnings_off = evaluate()
    with citations.collect() as scope:
        actual, warnings_on = evaluate()
    np.testing.assert_array_equal(actual, expected, strict=True)
    assert np.all(np.isfinite(expected)) and np.any(expected)
    assert warnings_off == warnings_on
    if mode == "optimized":
        assert np.any(actual != ordinary)
        assert scope.cite().snapshots() == ()
    else:
        np.testing.assert_array_equal(actual, ordinary, strict=True)
        assert scope.cite().snapshots()[0].data()["observed"] == _kernel_uses(
            mode
        )


def test_query_adds_missing_transport_after_standalone_use():
    """A prior helper never suppresses the other leaf of a native query."""
    from particula import particles

    process = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("discrete")
    )
    state = discrete_state.__wrapped__()
    with citations.collect() as scope:
        particles.get_knudsen_number(1.0, 2.0)
        process.rate(state)
    assert scope.cite().snapshots()[0].data()["observed"] == _rate_uses(
        "optimized"
    )


def test_opaque_viscosity_does_not_supply_transport_evidence(monkeypatch):
    """A custom viscosity value can give a usable kernel without a citation."""
    from particula import gas

    class Viscosity(float):
        pass

    p = discrete_state.__wrapped__().particles
    args = (p.radii[0], p.masses[0, :, 0], 300.0, 101325.0)
    viscosity = Viscosity(gas.get_dynamic_viscosity(300.0))
    monkeypatch.setattr(gas, "get_dynamic_viscosity", lambda t: viscosity)
    with citations.collect() as scope:
        result = dynamics.get_brownian_kernel_via_system_state(*args)
    assert np.all(np.isfinite(result)) and np.any(result)
    assert scope.cite().snapshots() == ()


def test_shear_query_and_preview_are_separate():
    """Preview a conditional kernel without publishing any observations."""
    state = discrete_state.__wrapped__()
    process = dynamics.Coagulation(
        dynamics.TurbulentShearCoagulationStrategy(
            "discrete", turbulent_dissipation=0.01, fluid_density=1.2
        )
    )
    sim = CPUSimulation(state, process, time_step=0.1)
    with citations.collect() as run:
        preview = sim.cite()
        assert _preview_scopes(preview) == {
            "particula",
            "coagulation.shear.kernel",
        }
        assert "basis=conditional" in preview.explain(
            "SaffmanTurner1956Collisions"
        )
    assert not run.cite().snapshots()
    with citations.collect() as direct:
        assert np.any(
            process.coagulation_strategy.kernel(
                state.particles, 300.0, 101325.0
            )
        )
    uses = set(direct.cite().snapshots()[0].data()["observed"])
    assert uses == {
        "coagulation.shear.kernel",
        "gas.viscosity.kinematic",
        "gas.viscosity.sutherland.numpy",
        "gas.viscosity.air_constant",
        "gas.viscosity.reference_temperature",
        "gas.viscosity.reference_viscosity",
    }
    with citations.collect() as rate:
        assert np.any(process.rate(state))
    assert set(rate.cite().snapshots()[0].data()["observed"]) == uses | {
        "coagulation.discrete.gain.spline",
        _loss_use("optimized"),
    }


def test_zero_gas_path_does_not_earn_length_credit():
    """Infinite pressure can yield a finite kernel with zero slip argument."""
    with citations.collect() as run:
        kernel = dynamics.get_brownian_kernel_via_system_state(
            np.array([1e-7]), np.array([1e-18]), 300.0, np.inf
        )
    assert np.isfinite(kernel).all()
    (snapshot,) = run.cite().snapshots()
    assert snapshot.data()["observed"] == [
        "coagulation.brownian.collection",
        "coagulation.brownian.kernel.optimized",
        "gas.viscosity.air_constant",
        "gas.viscosity.reference_temperature",
        "gas.viscosity.reference_viscosity",
        "gas.viscosity.sutherland.numpy",
        "particle.transport.knudsen.numpy",
        "particle.transport.mean_thermal_speed.numpy",
        "particle.transport.mobility.numpy",
        "particle.transport.slip.numpy",
    ]


def test_vacant_brownian_slots_still_run_loss():
    """The loss calculation still consumes the native zero matrix."""
    state = discrete_state.__wrapped__()
    state.particles.population[:] = 0
    state.particles.masses[:] = 0
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    process = dynamics.Coagulation(strategy)
    with citations.collect() as validation:
        process.execute(state, 0.0)
        assert not np.any(strategy.kernel(state.particles, 300.0, 101325.0))
    assert not validation.cite().snapshots()
    with citations.collect() as direct:
        rate = strategy.net_rate(state.particles, 300.0, 101325.0)
    np.testing.assert_array_equal(rate, np.zeros(4))
    loss = "coagulation.discrete.loss.contraction"
    assert direct.cite().snapshots()[0].data()["observed"] == [loss]
    owner = CPUSimulation(state, process, time_step=0.1, capture_citations=True)
    owner.step(0.1)
    assert owner.cite(mode="observed").snapshots()[0].data()["observed"] == [
        "coagulation.brownian.discrete",
        loss,
        "particula",
    ]


@pytest.mark.parametrize("shear_first", [False, True])
def test_composite_preserves_wide_shear_contribution(shear_first):
    """Either the added term or the accumulated sum can use long double."""
    state = discrete_state.__wrapped__()
    shear = dynamics.TurbulentShearCoagulationStrategy(
        "discrete", 0.01, np.longdouble(1.2)
    )
    brownian = dynamics.BrownianCoagulationStrategy("discrete")
    combined = dynamics.CombineCoagulationStrategy(
        [shear, brownian] if shear_first else [brownian, shear]
    )
    args = state.particles, 300.0, 101325.0
    expected = combined.kernel(*args)
    with citations.collect() as direct:
        kernel = combined.kernel(*args)
    np.testing.assert_array_equal(kernel, expected, strict=True)
    assert kernel.dtype == np.float64 and np.count_nonzero(kernel) == 16
    assert direct.cite().snapshots()[0].data()["observed"] == _with_shear(
        _kernel_uses("optimized")
    )
    with citations.collect() as step:
        dynamics.Coagulation(combined).execute(state, 0.1)
    assert step.cite().snapshots()[0].data()["observed"] == _with_shear(
        _rate_uses("optimized")
    )


def test_vacant_composite_observes_only_consumed_loss():
    """A zero matrix reaches loss without evaluating either child."""
    state = discrete_state.__wrapped__()
    state.particles.population[:] = 0
    state.particles.masses[:] = 0
    combined = dynamics.CombineCoagulationStrategy(
        [
            dynamics.BrownianCoagulationStrategy("discrete"),
            dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2),
        ]
    )
    process = dynamics.Coagulation(combined)
    with citations.collect() as validation:
        process.execute(state, 0.0)
    assert not validation.cite().snapshots()
    owner = CPUSimulation(state, process, time_step=0.1, capture_citations=True)
    owner.step(0.1)
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert record["observed"] == [_loss_use("optimized"), "particula"]
    assert not any("unverified" in gap for gap in record["gaps"])


def test_composite_keeps_material_evidence_after_restoring_vacant_slot():
    """Only the three material bins contribute to the four-slot kernel."""
    state = discrete_state.__wrapped__()
    state.particles.population[:] = 0
    state.particles.masses[:, 0, :] = 0
    shear = dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    combined = dynamics.CombineCoagulationStrategy(
        [dynamics.BrownianCoagulationStrategy("discrete"), shear]
    )
    with citations.collect() as direct:
        kernel = combined.kernel(state.particles, 300.0, 101325.0)
    expected = np.ones((4, 4), dtype=bool)
    expected[0, :] = expected[:, 0] = False
    np.testing.assert_array_equal(kernel > 0, expected)
    uses = _with_shear(_kernel_uses("optimized"))
    assert direct.cite().snapshots()[0].data()["observed"] == uses
    owner = CPUSimulation(
        state,
        dynamics.Coagulation(combined),
        time_step=0.1,
        capture_citations=True,
    )
    owner.step(0.1)
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert record["observed"] == sorted(
        [*uses, "coagulation.discrete.loss.contraction", "particula"]
    )
    assert not any(type(shear).__name__ in gap for gap in record["gaps"])


def test_brownian_updates_require_an_accepted_positive_step():
    """A rejected step leaves the earlier accepted implementation intact."""
    state = discrete_state.__wrapped__()
    strategy = dynamics.BrownianCoagulationStrategy("discrete")
    process = dynamics.Coagulation(strategy)
    with citations.collect() as run:
        process.execute(state, 0.0)
        strategy.step(
            state.particles, 300.0, 101325.0, 0.1, algorithm_mode="reference"
        )
        before = state.particles.population.copy()
        with pytest.raises(ValueError, match="smaller finite"):
            process.execute(state, 1e30)
    np.testing.assert_array_equal(state.particles.population, before)
    assert run.cite().snapshots()[0].data()["observed"] == _step_uses(
        "reference"
    )
    with citations.collect() as accepted:
        process.execute(state, 0.1)
    assert accepted.cite().snapshots()[0].data()["observed"] == _step_uses(
        "optimized"
    )


def test_composite_kernel_waits_for_the_last_child(monkeypatch):
    """An earlier Brownian return alone cannot establish a successful sum."""
    brown = dynamics.BrownianCoagulationStrategy("discrete")
    shear = dynamics.TurbulentShearCoagulationStrategy(
        "discrete", turbulent_dissipation=0.01, fluid_density=1.2
    )
    combined = dynamics.CombineCoagulationStrategy([brown, shear])
    args = discrete_state.__wrapped__().particles, 300.0, 101325.0
    with citations.collect() as accepted:
        combined.kernel(*args)
    assert accepted.cite().snapshots()[0].data()["observed"] == _with_shear(
        _kernel_uses("optimized")
    )

    def reject(**kwargs):
        raise ValueError("rejected sibling")

    monkeypatch.setattr(shear, "kernel", reject)
    with (
        citations.collect() as rejected,
        pytest.raises(ValueError, match="rejected sibling"),
    ):
        combined.kernel(*args)
    assert not rejected.cite().snapshots()
