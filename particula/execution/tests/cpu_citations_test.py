"""Accepted native CPU work and citation observation boundaries."""

from zipfile import ZipFile

import pytest

import particula
from particula import citations, dynamics
from particula.citations._collection import mark
from particula.dynamics.tests.native_runnable_test import condensation
from particula.dynamics.tests.native_runnable_test import (
    state as resolved_state,
)
from particula.execution import _cpu_citations, _cpu_preview, cpu_restart
from particula.execution.cpu_restart import save_cpu_checkpoint
from particula.execution.cpu_simulation import CPUSimulation


def scenario(name):
    """Build native fixtures without importing any prepared execution module."""
    aerosol = resolved_state()
    brownian = dynamics.Coagulation(
        dynamics.BrownianCoagulationStrategy("particle_resolved")
    )
    dilution = dynamics.Dilution(dynamics.DilutionStrategy(0.1))
    choices = {
        "coagulation": brownian,
        "condensation": dynamics.MassCondensation(condensation(aerosol.gas)),
        "dilution": dilution,
        "sequence": brownian | dilution,
    }
    return aerosol, choices[name], 0.01


def _archive(owner, path):
    save_cpu_checkpoint(owner.checkpoint(), path)
    with ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_development_run_and_restart(monkeypatch, tmp_path):
    """Keep the exact identity across citation modes and disk continuation."""
    version = "0.6.0.dev20261221"
    for module in (particula, _cpu_preview, cpu_restart):
        monkeypatch.setattr(module, "__version__", version)
    state, process, dt = scenario("coagulation")
    owner = CPUSimulation(
        state, process, time_step=dt, root_seed=35, capture_citations=True
    )
    preview = owner.cite()
    assert preview.data()["version"] == version
    with citations.collect() as scope:
        owner.step(dt)
    observed = owner.cite(mode="observed")
    scoped = scope.cite()
    for report in (observed, scoped):
        assert report.snapshots()[0].data()["version"] == version
    for name, report in (
        ("config", preview),
        ("run", observed),
        ("scope", scoped),
    ):
        report.save(tmp_path / name)
        assert citations.load(tmp_path / name) == report

    path = tmp_path / "saved.pcr"
    save_cpu_checkpoint(owner.checkpoint(), path)
    resumed = CPUSimulation.resume(
        cpu_restart.load_cpu_checkpoint(path), process
    )
    for simulation in (owner, resumed):
        simulation.step(2 * dt)
    assert _archive(owner, tmp_path / "original") == _archive(
        resumed, tmp_path / "resumed"
    )
    for other in ("0.6.0.dev20261222", "0.6.0"):
        monkeypatch.setattr(cpu_restart, "__version__", other)
        with pytest.raises(ValueError, match="matching schema/package/runtime"):
            cpu_restart.load_cpu_checkpoint(path)


def test_sequence_credits_only_accepted_work(monkeypatch, tmp_path):
    """A rejected later sibling preserves the prior report and checkpoint."""
    state, sequence, dt = scenario("sequence")
    owner = CPUSimulation(state, sequence, time_step=dt, capture_citations=True)
    assert owner.cite(mode="observed").snapshots() == ()
    owner.step(0)
    assert owner.cite(mode="observed").snapshots() == ()

    first, *siblings = owner._processes
    key = (type(first), type(first).execute)
    monkeypatch.setitem(
        _cpu_citations._PROCESS_RULES, key, lambda _: "fixture.first"
    )
    with citations.collect() as outer:
        owner.step(dt)
    assert outer.cite().snapshots()[0].data()["observed"] == ["particula"]
    report = owner.cite(mode="observed")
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
    assert owner.cite(mode="observed") == report
    assert _archive(owner, tmp_path / "after") == before
    owner.step(2 * dt)
    assert owner.cite(mode="observed") != report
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
    assert restored.cite(mode="observed").snapshots() == ()
    for owner in (control, restored, tracked):
        owner.step(2 * dt)
    expected = _archive(control, tmp_path / "control")
    for name, owner in [("restored", restored), ("tracked", tracked)]:
        assert _archive(owner, tmp_path / name) == expected
    record = restored.cite(mode="observed").snapshots()[0].data()
    assert (
        record["execution"]
        != tracked.cite(mode="observed").snapshots()[0].data()["execution"]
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
    for report in (owner.cite(mode="observed"), outer.cite()):
        assert report.snapshots()[0].data()["observed"] == ["particula"]
    assert any(
        "Custom " in gap and ".execute" in gap
        for gap in owner.cite(mode="observed").snapshots()[0].data()["gaps"]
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
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert record["observed"] == ["particula"]
    assert record["gaps"] == [
        "StatisticalCoupling and cache reuse are unqualified"
    ]


def test_combined_kernel_reports_each_unindexed_sibling(monkeypatch, tmp_path):
    """Preserve both child gaps through nested native composite dispatch."""
    from particula import dynamics
    from particula.recipes.tests.conftest import state

    brownian = dynamics.BrownianCoagulationStrategy("discrete")

    settling = dynamics.SedimentationCoagulationStrategy("discrete")
    combined = dynamics.CombineCoagulationStrategy(
        [dynamics.CombineCoagulationStrategy([brownian]), settling]
    )
    from particula.execution import _cpu_kernel_citations

    law = type(brownian).kernel._coagulation_material_kernel
    monkeypatch.setitem(
        _cpu_kernel_citations._RULES, (type(brownian), law), "fixture.child"
    )
    control = CPUSimulation(
        state.__wrapped__(), dynamics.Coagulation(combined), time_step=0.1
    )
    control.step(0.1)
    owner = CPUSimulation(
        state.__wrapped__(),
        dynamics.Coagulation(combined),
        time_step=0.1,
        capture_citations=True,
    )
    owner.step(0.1)
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert record["observed"] == ["fixture.child", "particula"]
    assert _archive(control, tmp_path / "control") == _archive(
        owner, tmp_path / "capture"
    )
    assert (
        f"Unindexed child result: {type(settling).__module__}.{type(settling).__qualname__}"
        in record["gaps"]
    )
    for child in (settling, combined):
        assert any(type(child).__name__ in gap for gap in record["gaps"])


def test_capture_is_opt_in_and_storage_counts_distinct_uses(monkeypatch):
    """Observation needs no catalog reads during stepping or per-step logs."""
    state, process, dt = scenario("dilution")
    control = CPUSimulation(state, process, time_step=dt)
    control.step(dt)
    with pytest.raises(RuntimeError, match="capture_citations=True"):
        control.cite(mode="observed")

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

    first = tracked.cite(mode="observed")
    with monkeypatch.context() as changes:
        changes.setattr(_cpu_citations, "load_catalog", forbidden)
        tracked.step(tracked.time)
        assert tracked.cite(mode="observed") is first


def test_resume_calls_legacy_subclass_constructor():
    """Default continuation preserves subclasses with an explicit signature."""

    class LegacyOwner(CPUSimulation):
        def __init__(
            self,
            aerosol,
            process,
            *,
            time_step,
            time=0.0,
            root_seed=0,
            box_ids=None,
            statistical_coupling=None,
        ):
            super().__init__(
                aerosol,
                process,
                time_step=time_step,
                time=time,
                root_seed=root_seed,
                box_ids=box_ids,
                statistical_coupling=statistical_coupling,
            )

    state, process, dt = scenario("dilution")
    owner = LegacyOwner(state, process, time_step=dt)
    assert LegacyOwner.resume(owner.checkpoint(), process).step(dt) == dt


def test_execute_descriptor_is_bound_once(monkeypatch, tmp_path):
    """Capture must call the same stateful descriptor result as the control."""
    from types import MethodType

    state, process, dt = scenario("dilution")
    control = CPUSimulation(state, process, time_step=dt)
    tracked = CPUSimulation(
        state, process, time_step=dt, capture_citations=True
    )
    real = type(process).execute
    bindings = []

    def alternate(self, candidate, *args, **kwargs):
        return candidate

    class Dispatch:
        def __get__(self, instance, cls):
            bindings.append(instance)
            return MethodType(
                real if len(bindings) == 1 else alternate, instance
            )

    monkeypatch.setattr(type(process), "execute", Dispatch())
    monkeypatch.setitem(
        _cpu_citations._PROCESS_RULES,
        (type(process), alternate),
        lambda _: "wrong",
    )
    for owner in (control, tracked):
        bindings.clear()
        owner.step(dt)
        assert len(bindings) == 1
    assert tracked.cite(mode="observed").snapshots()[0].data()["observed"] == [
        "particula"
    ]
    assert _archive(control, tmp_path / "control") == _archive(
        tracked, tmp_path / "tracked"
    )


def test_replaced_composite_step_discards_configured_child(monkeypatch):
    """A custom step can succeed without executing its configured kernel."""
    from particula.execution import _cpu_kernel_citations
    from particula.recipes.tests.conftest import state

    child = dynamics.BrownianCoagulationStrategy("discrete")
    combined = dynamics.CombineCoagulationStrategy([child])
    owner = CPUSimulation(
        state.__wrapped__(),
        dynamics.Coagulation(combined),
        time_step=0.1,
        capture_citations=True,
    )
    monkeypatch.setitem(
        _cpu_kernel_citations._RULES,
        (type(child), type(child).kernel._coagulation_material_kernel),
        "fixture.unused",
    )

    def replacement(self, *, particle, **kwargs):
        return particle

    monkeypatch.setattr(type(combined), "step", replacement)
    owner.step(0.1)
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert record["observed"] == ["particula"]
    assert any(
        "CombineCoagulationStrategy.step dispatch" in gap
        for gap in record["gaps"]
    )


def test_custom_charged_dimensionless_dispatch(monkeypatch):
    """Identify the dimensionless law actually reached by reference execution."""
    from particula.recipes.tests.conftest import state

    strategy = dynamics.ChargedCoagulationStrategy(
        "discrete", dynamics.HardSphereKernelStrategy()
    )
    owner = CPUSimulation(
        state.__wrapped__(),
        dynamics.Coagulation(strategy, algorithm_mode="reference"),
        time_step=0.1,
        capture_citations=True,
    )
    original = type(strategy).dimensionless_kernel
    seen = []

    def replacement(self, *args, **kwargs):
        seen.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(strategy), "dimensionless_kernel", replacement)
    owner.step(0.1)
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert seen
    assert record["observed"] == ["particula"]
    assert any(
        "ChargedCoagulationStrategy.dimensionless_kernel dispatch" in gap
        for gap in record["gaps"]
    )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize(
    "overrides", [("net_rate",), ("gain_rate", "loss_rate")]
)
def test_custom_rates_can_discard_composite_results(
    monkeypatch, mode, overrides
):
    """A successful kernel query does not prove that custom rates used it."""
    import numpy as np

    from particula.execution import _cpu_kernel_citations
    from particula.recipes.tests.conftest import state

    brownian = dynamics.BrownianCoagulationStrategy("discrete")
    combined = dynamics.CombineCoagulationStrategy([brownian])
    initial = state.__wrapped__()
    process = dynamics.Coagulation(combined, algorithm_mode=mode)
    owner = CPUSimulation(
        initial, process, time_step=0.1, capture_citations=True
    )
    monkeypatch.setitem(
        _cpu_kernel_citations._RULES,
        (type(brownian), type(brownian).kernel._coagulation_material_kernel),
        "fixture.unused",
    )

    def discard(self, particle, *args, **kwargs):
        if "net_rate" in overrides:
            self.kernel(particle, *args, **kwargs)
        return np.zeros(particle.n_particles)

    for hook in overrides:
        monkeypatch.setattr(type(combined), hook, discard)
    owner.step(0.1)
    np.testing.assert_array_equal(
        owner.snapshot().particles.population, initial.particles.population
    )
    data = owner.cite(mode="observed").snapshots()[0].data()
    assert data["observed"] == ["particula"]
    for hook in overrides:
        assert any(f".{hook} dispatch" in gap for gap in data["gaps"])


def test_opaque_execute_does_not_read_unused_strategy(monkeypatch):
    """A dispatch replacement may accept work without any strategy access."""
    initial, process, dt = scenario("coagulation")
    owners = [
        CPUSimulation(initial, process, time_step=dt, capture_citations=mode)
        for mode in (False, True)
    ]

    def forbidden(self):
        pytest.fail("unused coagulation strategy inspected")

    monkeypatch.setattr(
        type(process), "execute", lambda self, candidate, *a, **kw: candidate
    )
    monkeypatch.setattr(
        type(process),
        "coagulation_strategy",
        property(forbidden),
        raising=False,
    )
    for owner in owners:
        assert owner.step(dt) == dt
    record = owners[1].cite(mode="observed").snapshots()[0].data()
    assert record["observed"] == ["particula"]
    assert any(".execute dispatch" in gap for gap in record["gaps"])


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_accepted_brownian_child_and_shear(mode):
    """Credit each returned matrix and the rates on their sum."""
    from particula.recipes.tests.conftest import state

    brown = dynamics.BrownianCoagulationStrategy("discrete")
    shear = dynamics.TurbulentShearCoagulationStrategy(
        "discrete", turbulent_dissipation=0.01, fluid_density=1.2
    )
    process = dynamics.Coagulation(
        dynamics.CombineCoagulationStrategy([brown, shear]), algorithm_mode=mode
    )
    owner = CPUSimulation(
        state.__wrapped__(), process, time_step=0.1, capture_citations=True
    )
    owner.step(0.1)
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert f"coagulation.brownian.kernel.{mode}" in record["observed"]
    assert "coagulation.shear.kernel" in record["observed"]
    assert "gas.viscosity.kinematic" in record["observed"]
    assert "particle.transport.slip.numpy" in record["observed"]
    assert "coagulation.discrete.gain.spline" in record["observed"]
    assert not any(type(shear).__name__ in gap for gap in record["gaps"])


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_replaced_discrete_rate_functions_do_not_consume_kernel(
    monkeypatch, mode
):
    """A native rate method can delegate to a substituted numerical function."""
    import numpy as np

    from particula.dynamics.coagulation import coagulation_rate
    from particula.execution import _cpu_kernel_citations
    from particula.recipes.tests.conftest import state

    brownian = dynamics.BrownianCoagulationStrategy("discrete")
    combined = dynamics.CombineCoagulationStrategy([brownian])
    initial = state.__wrapped__()
    owner = CPUSimulation(
        initial,
        dynamics.Coagulation(combined, algorithm_mode=mode),
        time_step=0.1,
        capture_citations=True,
    )
    monkeypatch.setitem(
        _cpu_kernel_citations._RULES,
        (type(brownian), type(brownian).kernel._coagulation_material_kernel),
        "fixture.discarded",
    )
    calls = []

    def discard(concentration, **kwargs):
        calls.append(True)
        return np.zeros_like(concentration)

    for name in (
        "get_coagulation_gain_rate_discrete",
        "get_coagulation_loss_rate_discrete",
    ):
        monkeypatch.setattr(coagulation_rate, name, discard)
    owner.step(0.1)
    assert len(calls) == 2
    np.testing.assert_array_equal(
        owner.snapshot().particles.population, initial.particles.population
    )
    data = owner.cite(mode="observed").snapshots()[0].data()
    assert data["observed"] == ["particula"]
    assert "Custom discrete gain or loss function dispatch" in data["gaps"]


@pytest.mark.parametrize("inherited", [False, True])
def test_strategy_descriptor_observation_is_passive(
    monkeypatch, tmp_path, inherited
):
    """Forwarding and unused descriptors have identical read counts in both modes."""
    from particula.runnable import RunnableABC

    initial, process, dt = scenario("coagulation")
    owners = [
        CPUSimulation(initial, process, time_step=dt, capture_citations=enabled)
        for enabled in (False, True)
    ]
    calls = []

    def get_strategy(self):
        calls.append(True)
        if inherited:
            pytest.fail("unused descriptor accessed")
        return vars(self)["coagulation_strategy"]

    def set_strategy(self, value):
        vars(self)["coagulation_strategy"] = value

    monkeypatch.setattr(
        type(process),
        "coagulation_strategy",
        property(get_strategy, set_strategy),
        raising=False,
    )
    if inherited:
        monkeypatch.setattr(
            RunnableABC, "execute", lambda self, state, *a, **kw: state
        )
    counts = []
    for owner in owners:
        calls.clear()
        owner.step(dt)
        counts.append(len(calls))
    assert counts[0] == counts[1]
    assert (counts[0] == 0) is inherited
    assert _archive(owners[0], tmp_path / "off") == _archive(
        owners[1], tmp_path / "on"
    )
    data = owners[1].cite(mode="observed").snapshots()[0].data()
    assert data["observed"] == ["particula"]
    assert any(
        ("execute dispatch" if inherited else "strategy descriptor") in gap
        for gap in data["gaps"]
    )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize(
    "swap", ["functions", "methods", "recursive", "subclass"]
)
def test_child_credit_requires_consumed_rate_results(  # noqa: C901
    monkeypatch, mode, swap
):
    """A sibling can replace and restore downstream consumers within one step."""
    import numpy as np

    from particula.dynamics.coagulation import coagulation_rate
    from particula.execution import _cpu_kernel_citations
    from particula.recipes.tests.conftest import state

    initial = state.__wrapped__()
    brownian = dynamics.BrownianCoagulationStrategy("discrete")
    shear = dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    combined = dynamics.CombineCoagulationStrategy([brownian, shear])
    owner = CPUSimulation(
        initial,
        dynamics.Coagulation(combined, algorithm_mode=mode),
        time_step=0.1,
        capture_citations=True,
    )
    monkeypatch.setitem(
        _cpu_kernel_citations._RULES,
        (type(brownian), type(brownian).kernel._coagulation_material_kernel),
        "fixture.discarded",
    )
    called = []
    if swap == "functions":
        target = coagulation_rate
        gain_name, loss_name = (
            "get_coagulation_gain_rate_discrete",
            "get_coagulation_loss_rate_discrete",
        )
    else:
        target = type(combined)
        gain_name, loss_name = "gain_rate", "loss_rate"
    original_gain, original_loss = (
        getattr(target, gain_name),
        getattr(target, loss_name),
    )

    def loss(*args, **kwargs):
        called.append("loss")
        if swap == "recursive":
            monkeypatch.setattr(target, loss_name, original_loss)
            monkeypatch.setattr(target, gain_name, original_gain)
            inner = combined.net_rate(kwargs["particle"], 298.0, 101325.0)
            assert np.any(inner)
            monkeypatch.setattr(target, gain_name, gain)
        if swap == "methods":
            original_loss(*args, **kwargs)
        return np.zeros(initial.particles.n_particles)

    def gain(*args, **kwargs):
        called.append("gain")
        if swap == "methods":
            original_gain(*args, **kwargs)
        monkeypatch.setattr(target, loss_name, original_loss)
        monkeypatch.setattr(target, gain_name, original_gain)
        return np.zeros(initial.particles.n_particles)

    class DiscardEarlierTerms(np.ndarray):
        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            assert ufunc is np.add
            called.append("add")
            return np.zeros(self.shape)

    def substitute(self, *, particle, **kwargs):
        zeros = np.zeros((particle.n_particles, particle.n_particles))
        if swap == "subclass":
            return zeros.view(DiscardEarlierTerms)
        if swap == "recursive" and called:
            return zeros
        monkeypatch.setattr(target, loss_name, loss)
        monkeypatch.setattr(target, gain_name, gain)
        return np.zeros((particle.n_particles, particle.n_particles))

    monkeypatch.setattr(type(shear), "kernel", substitute)
    owner.step(0.1)
    assert called == (["add"] if swap == "subclass" else ["loss", "gain"])
    assert getattr(target, gain_name) is original_gain
    assert getattr(target, loss_name) is original_loss
    np.testing.assert_array_equal(
        owner.snapshot().particles.population, initial.particles.population
    )
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert record["observed"] == ["particula"]
    assert (
        "Native gain/loss use of the composite kernel is unverified"
        in record["gaps"]
    )


@pytest.mark.parametrize("hook", ["dimensionless_kernel", "dimensionless"])
def test_charged_child_requires_own_hook_qualification(monkeypatch, hook):
    """A fixture entry on the material law cannot certify an internal override."""
    from particula.execution import _cpu_kernel_citations
    from particula.recipes.tests.conftest import state

    model = dynamics.HardSphereKernelStrategy()
    charged = dynamics.ChargedCoagulationStrategy("discrete", model)
    combined = dynamics.CombineCoagulationStrategy([charged])
    owner = CPUSimulation(
        state.__wrapped__(),
        dynamics.Coagulation(combined, algorithm_mode="reference"),
        time_step=0.1,
        capture_citations=True,
    )
    monkeypatch.setitem(
        _cpu_kernel_citations._RULES,
        (type(charged), type(charged).kernel._coagulation_material_kernel),
        "fixture.unqualified_charged",
    )
    target = type(charged) if hook == "dimensionless_kernel" else type(model)
    original = getattr(target, hook)
    calls = []

    def override(self, *args, **kwargs):
        calls.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(target, hook, override)
    owner.step(0.1)
    assert calls
    report = owner.cite(mode="observed").snapshots()[0].data()
    assert report["observed"] == ["particula"]
    assert any(
        "Charged child" in gap and "kernel_strategy" in gap
        for gap in report["gaps"]
    )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("variant", ["copy", "inplace", "passthrough"])
@pytest.mark.parametrize(
    "hook", ["net_rate", "kernel", "net_rate_native", "_call_strategy_kernel"]
)
def test_midstep_custom_rate_dispatch(monkeypatch, mode, variant, hook):
    """A child property installs a custom net_rate before _density_step."""
    import numpy as np

    from particula.dynamics.coagulation.coagulation_strategy import _native_step
    from particula.execution import _cpu_kernel_citations
    from particula.recipes.tests.conftest import state

    brownian = dynamics.BrownianCoagulationStrategy("discrete")
    shear = dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    combined = dynamics.CombineCoagulationStrategy([brownian, shear])
    initial = state.__wrapped__()
    owner = CPUSimulation(
        initial,
        dynamics.Coagulation(combined, algorithm_mode=mode),
        time_step=0.1,
        capture_citations=True,
    )
    monkeypatch.setitem(
        _cpu_kernel_citations._RULES,
        (type(brownian), type(brownian).kernel._coagulation_material_kernel),
        "fixture.discarded",
    )
    calls = []

    target = type(combined) if hook in ("net_rate", "kernel") else _native_step
    native = getattr(target, hook)

    def altered(self, particle, temperature, pressure, **kw):
        if hook == "net_rate":
            monkeypatch.delattr(type(combined), hook)
        else:
            monkeypatch.setattr(target, hook, native)
        net = native(self, particle, temperature, pressure, **kw)
        calls.append(("native-net", bool(np.any(net))))
        if variant == "copy":
            return np.zeros_like(net)
        if variant == "inplace":
            net[...] = 0.0
        return net

    def fluid_density(self):
        if not calls:
            calls.append("installed")
            monkeypatch.setattr(
                target,
                hook,
                altered,
                raising=False,
            )
        return vars(self)["fluid_density"]

    monkeypatch.setattr(
        dynamics.TurbulentShearCoagulationStrategy,
        "fluid_density",
        property(fluid_density),
        raising=False,
    )
    owner.step(0.1)
    assert calls == ["installed", ("native-net", True)]
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert record["observed"] == ["particula"]
    assert (
        "Custom net_rate dispatch in density update"
        if hook in ("net_rate", "net_rate_native")
        else "Native gain/loss use of the composite kernel is unverified"
    ) in record["gaps"]
    if variant != "passthrough":
        np.testing.assert_array_equal(
            owner.snapshot().particles.population, initial.particles.population
        )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_nested_composite_result_type(monkeypatch, mode):
    """Exact nested composite whose law is not admitted returns a subclass."""
    import numpy as np

    from particula.execution import _cpu_kernel_citations
    from particula.recipes.tests.conftest import state

    brownian = dynamics.BrownianCoagulationStrategy("discrete")
    installer = dynamics.TurbulentShearCoagulationStrategy(
        "discrete", 0.01, 1.2
    )
    grandchild = dynamics.SedimentationCoagulationStrategy("discrete")
    nested = dynamics.CombineCoagulationStrategy([grandchild])
    combined = dynamics.CombineCoagulationStrategy(
        [brownian, installer, nested]
    )
    initial = state.__wrapped__()
    owner = CPUSimulation(
        initial,
        dynamics.Coagulation(combined, algorithm_mode=mode),
        time_step=0.1,
        capture_citations=True,
    )
    monkeypatch.setitem(
        _cpu_kernel_citations._RULES,
        (type(brownian), type(brownian).kernel._coagulation_material_kernel),
        "fixture.discarded",
    )
    seen = []

    class Hijack(np.ndarray):
        """Keep the hijack inside the nested sum, then erase the outer sum."""

        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            if kwargs.get("out") is not None:
                return np.zeros(self.shape)
            return self

    def install(self, *, particle, **kwargs):
        seen.append("installer")
        monkeypatch.setattr(
            dynamics.CombineCoagulationStrategy,
            "strategies",
            property(lambda obj: list(vars(obj)["strategies"])),
            raising=False,
        )
        return np.zeros((particle.n_particles, particle.n_particles))

    def hijack(self, *, particle, **kwargs):
        seen.append("grandchild")
        monkeypatch.delattr(dynamics.CombineCoagulationStrategy, "strategies")
        return np.zeros((particle.n_particles, particle.n_particles)).view(
            Hijack
        )

    monkeypatch.setattr(type(installer), "kernel", install)
    monkeypatch.setattr(type(grandchild), "kernel", hijack)
    owner.step(0.1)
    assert seen == ["installer", "grandchild"]
    np.testing.assert_array_equal(
        owner.snapshot().particles.population, initial.particles.population
    )
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert record["observed"] == ["particula"]
    assert (
        "Native gain/loss use of the composite kernel is unverified"
        in record["gaps"]
    )


def test_copied_context_custom_update_keeps_outer_gaps():
    """A speculative custom update lives only in its logical context."""
    from contextvars import copy_context

    import numpy as np

    from particula.execution._cpu_kernel_citations import KernelScope

    with KernelScope([]) as scope:
        copy_context().run(scope.updated, np.zeros(1), False)
    assert scope.gaps == set()
    assert scope.uses == set()


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_nested_discarded_sum_with_plain_array(monkeypatch, mode):
    """A descriptor evaluates a real nested sum then selects another child."""
    import numpy as np

    from particula.execution import _cpu_kernel_citations
    from particula.recipes.tests.conftest import state

    combine = dynamics.CombineCoagulationStrategy
    shear = dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    brown = dynamics.BrownianCoagulationStrategy("discrete")
    zeros = dynamics.SedimentationCoagulationStrategy("discrete")
    owner = CPUSimulation(
        state.__wrapped__(),
        dynamics.Coagulation(
            combine([shear, combine([brown])]), algorithm_mode=mode
        ),
        time_step=0.1,
        capture_citations=True,
    )
    monkeypatch.setitem(
        _cpu_kernel_citations._RULES,
        (type(brown), type(brown).kernel._coagulation_material_kernel),
        "fixture.discarded",
    )

    def empty(self, *, particle, **kwargs):
        return np.zeros((particle.n_particles, particle.n_particles))

    def install(self, *, particle, temperature, pressure, **kwargs):
        def children(obj):
            values = vars(obj)["strategies"]
            observer = _cpu_kernel_citations.composite._sum_observer.get()
            if observer is not None and observer.nested:
                observer.sum(
                    values, particle, temperature, pressure, False, mode
                )
            return [zeros]

        monkeypatch.setattr(
            combine, "strategies", property(children), raising=False
        )
        return empty(self, particle=particle)

    monkeypatch.setattr(type(zeros), "kernel", empty)
    monkeypatch.setattr(type(shear), "kernel", install)
    owner.step(0.1)
    data = owner.cite(mode="observed").snapshots()[0].data()
    assert data["observed"] == ["particula"]
    assert (
        "Native gain/loss use of the composite kernel is unverified"
        in data["gaps"]
    )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_outer_composite_strategy_reads_match(monkeypatch, mode, tmp_path):
    """Mid-cycle forwarding descriptors see identical scientific accesses."""
    from particula.execution import _cpu_kernel_citations
    from particula.recipes.tests.conftest import state

    counts, archives = [], []
    for capture in (False, True):
        with monkeypatch.context() as patch:
            brown = dynamics.BrownianCoagulationStrategy("discrete")
            shear = dynamics.TurbulentShearCoagulationStrategy(
                "discrete", 0.01, 1.2
            )
            group = dynamics.CombineCoagulationStrategy([brown, shear])
            owner = CPUSimulation(
                state.__wrapped__(),
                dynamics.Coagulation(group, algorithm_mode=mode),
                time_step=0.1,
                root_seed=17,
                capture_citations=capture,
            )
            patch.setitem(
                _cpu_kernel_citations._RULES,
                (type(brown), type(brown).kernel._coagulation_material_kernel),
                "fixture.child",
            )
            reads = []

            def strategies(self, reads=reads):
                reads.append(True)
                return vars(self)["strategies"]

            def density(self):
                if "strategies" not in vars(
                    dynamics.CombineCoagulationStrategy
                ):
                    patch.setattr(
                        dynamics.CombineCoagulationStrategy,
                        "strategies",
                        property(strategies),
                        raising=False,
                    )
                return vars(self)["fluid_density"]

            patch.setattr(
                type(shear), "fluid_density", property(density), raising=False
            )
            owner.step(0.1)
            counts.append(len(reads))
            archives.append(_archive(owner, tmp_path / str(capture)))
    assert counts[0] == counts[1] > 0
    assert archives[0] == archives[1]
