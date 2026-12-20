"""Accepted native CPU work and citation observation boundaries."""

from zipfile import ZipFile

import pytest

from particula import citations
from particula.citations._collection import mark
from particula.execution import _cpu_citations
from particula.execution.cpu_restart import save_cpu_checkpoint
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.tests.prepared_restart_capture_test import scenario


def _archive(owner, path):
    save_cpu_checkpoint(owner.checkpoint(), path)
    with ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_sequence_credits_only_accepted_work(monkeypatch, tmp_path):
    """A rejected later sibling preserves the prior report and checkpoint."""
    state, sequence, dt = scenario("sequence")
    owner = CPUSimulation(state, sequence, time_step=dt, capture_citations=True)
    assert owner.cite().snapshots() == ()
    owner.step(0)
    assert owner.cite().snapshots() == ()

    first, *siblings = owner._processes
    key = (type(first), type(first).execute)
    monkeypatch.setitem(
        _cpu_citations._PROCESS_RULES, key, lambda _: "fixture.first"
    )
    with citations.collect() as outer:
        owner.step(dt)
    assert outer.cite().snapshots()[0].data()["observed"] == ["particula"]
    report = owner.cite()
    snap = report.snapshots()[0].data()
    assert snap["observed"] == ["fixture.first", "particula"]
    assert any(type(siblings[-1]).__name__ in gap for gap in snap["gaps"])
    before = _archive(owner, tmp_path / "before")

    def reject(*args, **kwargs):
        mark("fixture.discard")
        raise KeyboardInterrupt

    with monkeypatch.context() as changes:
        changes.setattr(siblings[-1].__class__, "execute", reject)
        changes.setitem(
            _cpu_citations._PROCESS_RULES,
            key,
            lambda _: "fixture.discard",
        )
        with citations.collect() as interrupted:
            with pytest.raises(KeyboardInterrupt):
                owner.step(2 * dt)
        assert interrupted.cite().snapshots() == ()
    assert owner.cite() == report
    assert _archive(owner, tmp_path / "after") == before
    owner.step(2 * dt)
    assert owner.cite() != report
    assert report.snapshots()[0].data() == snap


@pytest.mark.parametrize("name", ["sequence", "condensation", "coagulation"])
def test_capture_preserves_exact_restart_content(tmp_path, name):
    """Compare archive member contents across capture modes and restart."""
    state, process, dt = scenario(name)
    kwargs = dict(time_step=dt, root_seed=35)
    control = CPUSimulation(state, process, **kwargs)
    tracked = CPUSimulation(state, process, capture_citations=True, **kwargs)
    for owner in (tracked, control):
        owner.step(dt)
    restored = CPUSimulation.resume(
        tracked.checkpoint(), process, capture_citations=True
    )
    assert restored.cite().snapshots() == ()
    for owner in (control, restored, tracked):
        owner.step(2 * dt)
    expected = _archive(control, tmp_path / "control")
    for name, owner in [("restored", restored), ("tracked", tracked)]:
        assert _archive(owner, tmp_path / name) == expected
    record = restored.cite().snapshots()[0].data()
    assert (
        record["execution"] != tracked.cite().snapshots()[0].data()["execution"]
    )
    assert record["coverage"] == "since-resume"
    assert "Prior checkpoint history is unverified" in record["gaps"]


def test_instance_override_is_unqualified(monkeypatch):
    """A replaced dispatch cannot claim its original registration."""
    state, process, dt = scenario("coagulation")
    owner = CPUSimulation(state, process, time_step=dt, capture_citations=True)
    p = owner._processes[0]
    key = type(p), type(p).execute
    monkeypatch.setitem(_cpu_citations._PROCESS_RULES, key, lambda _: "old")

    def replacement(candidate, *args, **kwargs):
        mark("unused.helper")
        return candidate

    monkeypatch.setattr(p, "execute", replacement)
    with citations.collect() as outer:
        owner.step(dt)
    for report in (owner.cite(), outer.cite()):
        assert report.snapshots()[0].data()["observed"] == ["particula"]
    assert any(
        "Custom " in gap and ".execute" in gap
        for gap in owner.cite().snapshots()[0].data()["gaps"]
    )


def test_statistical_owner_reports_unqualified_cache():
    """Fitted-population work earns project credit even with unknown reuse."""
    from particula.dynamics import Dilution, DilutionStrategy
    from particula.particles.tests.statistical_particle_data_test import (
        _build_test_aerosol,
        _fit_test_population,
        _make_singleton_fixture,
    )

    fitted = _fit_test_population(_make_singleton_fixture(), capacity=3)
    owner = CPUSimulation(
        _build_test_aerosol(fitted),
        Dilution(DilutionStrategy(0.1)),
        time_step=1,
        capture_citations=True,
    )
    owner.step(1)
    record = owner.cite().snapshots()[0].data()
    assert record["observed"] == ["particula"]
    assert record["gaps"] == [
        "StatisticalCoupling and cache reuse are unqualified"
    ]


def test_combined_kernel_reports_each_unindexed_sibling():
    """Preserve both child gaps through nested native composite dispatch."""
    from particula import dynamics
    from particula.recipes.tests.conftest import state

    brownian = dynamics.BrownianCoagulationStrategy("discrete")
    shear = dynamics.TurbulentShearCoagulationStrategy(
        "discrete", turbulent_dissipation=0.01, fluid_density=1.2
    )
    combined = dynamics.CombineCoagulationStrategy(
        [dynamics.CombineCoagulationStrategy([brownian]), shear]
    )
    owner = CPUSimulation(
        state.__wrapped__(),
        dynamics.Coagulation(combined),
        time_step=0.1,
        capture_citations=True,
    )
    owner.step(0.1)
    record = owner.cite().snapshots()[0].data()
    assert record["observed"] == ["particula"]
    for child in (brownian, shear, combined):
        assert any(type(child).__name__ in gap for gap in record["gaps"])


def test_capture_is_opt_in_and_storage_counts_distinct_uses(monkeypatch):
    """Observation needs no catalog reads during stepping or per-step logs."""
    state, process, dt = scenario("dilution")
    control = CPUSimulation(state, process, time_step=dt)
    control.step(dt)
    with pytest.raises(RuntimeError, match="capture_citations=True"):
        control.cite()

    tracked = CPUSimulation(
        state, process, time_step=dt, capture_citations=True
    )

    def forbidden():
        pytest.fail("catalog loaded during integration")

    with monkeypatch.context() as changes:
        changes.setattr(_cpu_citations, "load_catalog", forbidden)
        for i in range(1, 97):
            tracked.step(i * dt)
        assert tracked._citations.uses == {"particula"}
        assert len(tracked._citations.gaps) == 1

    first = tracked.cite()
    with monkeypatch.context() as changes:
        changes.setattr(_cpu_citations, "load_catalog", forbidden)
        tracked.step(tracked.time)
        assert tracked.cite() is first
