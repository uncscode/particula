"""Gas law evidence follows accepted CPU results, independently of solvers."""

from dataclasses import replace

import numpy as np
import pytest
from particula import citations
from particula.citations._collection import attempt
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import GasChemistry
from particula.dynamics.chemistry.tests import network_photolysis_test as light
from particula.dynamics.chemistry.tests.mechanism_test import conversion
from particula.dynamics.chemistry.tests.process_test import state_and_process
from particula.execution.cpu_simulation import CPUSimulation


@pytest.mark.parametrize("method", ["rk23", "ros3"])
@pytest.mark.parametrize(
    "law,work",
    [("constant", "IUPACRateLaw"), ("arrhenius", "IUPACModifiedArrhenius")],
)
def test_accepted_law(law, work, method):
    """Change only k(T) for A + B → C and compare to the analytic solution."""
    state, process = state_and_process("arrhenius", method)
    temp = state.environment.temperature
    if law == "constant":
        process.bound = ReactionMechanism(conversion()).bind(state.gas)
        k = 2.0
    else:
        k = 2 * (temp / 298) * np.exp(-1000 / (8.31446261815324 * temp))

    plain = CPUSimulation(state, process, time_step=0.1)
    owner = CPUSimulation(state, process, time_step=0.1, capture_citations=True)
    assert not owner.cite(mode="observed").snapshots()
    plain.step(0.1)
    owner.step(0.1)
    with citations.collect() as calls:
        process.execute(state, 0.1)
    actual = state.gas.concentration
    assert actual.tobytes() == plain.snapshot().gas.concentration.tobytes()
    assert actual.tobytes() == owner.snapshot().gas.concentration.tobytes()
    initial = np.array([1.0, 2.0])
    remaining = initial / (1 + k * initial * 0.1)
    expected = np.column_stack([remaining, remaining, initial - remaining])
    np.testing.assert_allclose(
        actual[:, :3] / state.gas.molar_mass[:3], expected, rtol=1e-7
    )
    for report in (calls.cite(), owner.cite(mode="observed")):
        (snapshot,) = report.snapshots()
        assert set(snapshot.data()["observed"]) - {"particula"} == {
            f"gas.chemistry.{law}"
        }
        works = report.data()["works"]
        assert set(works) == {"Particula", "IUPACOrderOfReaction", work}
        assert works[work]["priority"] == "P2"
        assert works["IUPACOrderOfReaction"]["priority"] == "P3"


@pytest.mark.parametrize("method", ["rk23", "ros3"])
def test_identical_coefficients(method):
    """Even with b = Ea = 0, use the selected form to identify the law."""
    state, process = state_and_process("arrhenius", method)
    record = process.bound.mechanism.to_dict()
    record["reactions"][0]["rate"].update(b=0, Ea_J_per_mol=0)
    process.bound = ReactionMechanism(record).bind(state.gas)
    other = GasChemistry(
        ReactionMechanism(conversion()).bind(state.gas), process.solver
    )
    results = []
    for gas, law in ((process, "arrhenius"), (other, "constant")):
        owner = CPUSimulation(state, gas, time_step=0.1, capture_citations=True)
        owner.step(0.1)
        (snapshot,) = owner.cite(mode="observed").snapshots()
        assert set(snapshot.data()["observed"]) == {
            "particula",
            f"gas.chemistry.{law}",
        }
        results.append(owner.snapshot().gas.concentration.tobytes())
    assert results[0] == results[1]


def test_discarded_gas_calculations():
    """A valid coefficient table or inner update can still be discarded."""
    state, process = state_and_process("arrhenius", "rk23")
    with citations.collect() as calls:
        process.bound.kinetics(298)
        process.execute(state, 0.0)
        with attempt():
            process.execute(state, 0.1)
    assert not calls.cite().snapshots()


def test_later_box_fails():
    """Box one succeeds with zero flux. Box two rejects its only trial."""
    state, process = state_and_process("arrhenius", "rk23")
    state.gas.concentration[0] = 0
    process.solver = replace(process.solver, first_step=0.1, max_trials=1)
    owner = CPUSimulation(state, process, time_step=0.1, capture_citations=True)
    before = state.gas.concentration.copy()
    with citations.collect() as calls:
        with pytest.raises(RuntimeError, match="trial"):
            process.execute(state, 0.1)
    with pytest.raises(RuntimeError, match="trial"):
        owner.step(0.1)
    np.testing.assert_array_equal(state.gas.concentration, before)
    assert not owner.cite(mode="observed").snapshots()
    assert not calls.cite().snapshots()


def test_unqualified_dispatch_and_stale_parameters():
    """Neither an overridden integrator nor a relabeled table earns credit."""
    state, process = state_and_process("arrhenius", "rk23")
    with citations.collect() as calls:
        process.integrate = lambda y, t, dt: (y, None)
        process.execute(state, 0.1)
        constant = ReactionMechanism(conversion()).bind(state.gas)
        stale = replace(constant, parameters=process.bound.parameters)
        GasChemistry(stale).execute(state, 0.1)
    assert not calls.cite().snapshots()


def test_discarded_cycle():
    """Discard the first process and an accepted internal step in the second."""
    state, process = state_and_process("arrhenius", "rk23")
    second = GasChemistry(
        ReactionMechanism(conversion()).bind(state.gas),
        replace(process.solver, first_step=1e-5, max_trials=1),
        name="second",
    )
    owner = CPUSimulation(
        state, process | second, time_step=0.1, capture_citations=True
    )
    with pytest.raises(RuntimeError, match="trial budget"):
        owner.step(0.1)
    assert owner.time == 0
    assert not owner.cite(mode="observed").snapshots()
    with citations.collect() as calls:
        with pytest.raises(RuntimeError, match="trial budget"):
            second.integrate(np.array([1.0, 1.0, 0.0]), 298.0, 0.1)
    assert not calls.cite().snapshots()


def test_replaced_kinetics(monkeypatch):
    """A custom table can bypass every rate declared by the mechanism."""
    state, process = state_and_process("arrhenius", "rk23")
    table = ReactionMechanism(conversion()).bind(state.gas).kinetics(298)
    monkeypatch.setattr(type(process.bound), "_kinetics", lambda self, t: table)
    with citations.collect() as calls:
        process.execute(state, 0.1)
    assert not calls.cite().snapshots()


def test_supplied_photolysis():
    """A mixed network uses both laws without identifying a light dataset."""
    state = light._box()
    process = GasChemistry(
        light._mechanism().bind(state.gas), photolysis=light._history()
    )
    process.initialize_budget(state)
    with citations.collect() as calls:
        process.execute(state, 1.0)
    report = calls.cite()
    (snapshot,) = report.snapshots()
    assert set(snapshot.data()["observed"]) == {
        "gas.chemistry.photolysis",
        "gas.chemistry.constant",
    }
    assert set(report.data()["works"]) == {
        "Particula",
        "IUPACOrderOfReaction",
        "IUPACRateLaw",
    }
    assert any(
        item["scope"] == "gas.chemistry.photolysis"
        for issues in report.data()["unresolved"].values()
        for item in issues
    )


def test_replaced_interval(monkeypatch):
    """An accepted counter cannot qualify a solver that bypasses kinetics."""
    from particula.dynamics.chemistry import process as module
    from particula.execution.ode import StepStatistics

    state, process = state_and_process("arrhenius", "rk23")
    monkeypatch.setattr(
        module,
        "_integrate_problem",
        lambda problem, y, *args: (y, StepStatistics(accepted=1)),
    )
    owner = CPUSimulation(state, process, time_step=0.1, capture_citations=True)
    owner.step(0.1)
    (snapshot,) = owner.cite(mode="observed").snapshots()
    assert snapshot.data()["observed"] == ["particula"]
    assert "Unqualified GasChemistry dispatch" in snapshot.data()["gaps"]
    with citations.collect() as calls:
        process.execute(state, 0.1)
    assert not calls.cite().snapshots()


def test_replaced_budget_kinetics(monkeypatch):
    """Keep overridden stage coefficients out of accepted gas evidence."""
    state = light._box()
    process = GasChemistry(
        light._mechanism().bind(state.gas), photolysis=light._history()
    )
    process.initialize_budget(state)
    cls = type(process._budget)
    original = cls._stage_kinetics

    def dark_thermal(*args):
        kinetics = original(*args)
        kinetics.thermal[:] = 0
        return kinetics

    monkeypatch.setattr(cls, "_stage_kinetics", dark_thermal)
    with citations.collect() as calls:
        process.execute(state, 1.0)
    assert not calls.cite().snapshots()


@pytest.mark.parametrize("hook", [None, "execute", "_box_substep_observations"])
def test_gas_only_statistical_particles(monkeypatch, hook):
    """A gas-only row still consumes k when particles use statistical slots."""
    from particula.box_process import BoxProcess
    from particula.dynamics.chemistry.tests.statistical_test import (
        _get_gas_growth,
    )

    state, process, _ = _get_gas_growth()
    if hook is not None:
        monkeypatch.setattr(BoxProcess, hook, None)
    initial = state.gas.concentration.copy()
    with citations.collect() as calls:
        process.execute(state, 0.01)
    assert np.any(state.gas.concentration != initial)
    (snapshot,) = calls.cite().snapshots()
    assert snapshot.data()["observed"] == ["gas.chemistry.constant"]


@pytest.mark.parametrize(
    "target",
    ["coefficient", "tendency", "extent", "stage", "problem", "table", "trial"],
)
def test_bypassed_rate_evaluation(monkeypatch, target):
    """An advancing clock can hide a replacement zero derivative."""
    from particula.dynamics.chemistry import binding
    from particula.dynamics.chemistry import process as module

    if target == "extent":
        state = light._box()
        process = GasChemistry(
            light._mechanism().bind(state.gas), photolysis=light._history()
        )
        process.initialize_budget(state)
        monkeypatch.setattr(
            module,
            "_extent_problem",
            lambda *args: module.ODEProblem(
                lambda t, y: np.zeros_like(y), lambda y: True
            ),
        )
    else:
        state, process = state_and_process("arrhenius", "rk23")
        if target == "coefficient":
            monkeypatch.setattr(
                binding, "_thermal_rates", lambda rows, t: np.zeros(len(rows))
            )
        elif target == "problem":
            problem = module.ODEProblem
            monkeypatch.setattr(
                module,
                "ODEProblem",
                lambda rate, *args: problem(
                    lambda t, y: np.zeros_like(y), *args
                ),
            )
        elif target == "table":

            class EmptyTable(binding.MolarKinetics):
                def __init__(self, net, orders, coefficients):
                    super().__init__(net, orders, np.zeros_like(coefficients))

            monkeypatch.setattr(binding, "MolarKinetics", EmptyTable)
        elif target == "trial":
            monkeypatch.setattr(
                module.AdaptiveSolver,
                "_trial",
                lambda self, h, end: (self.state, np.zeros_like(self.state)),
            )
        else:
            cls, hook = (
                (module.AdaptiveSolver, "_rate")
                if target == "stage"
                else (binding.MolarKinetics, "rate")
            )
            monkeypatch.setattr(cls, hook, lambda self, t, y: np.zeros_like(y))
    owner = CPUSimulation(state, process, time_step=0.1, capture_citations=True)
    owner.step(0.1)
    np.testing.assert_array_equal(
        owner.snapshot().gas.concentration, state.gas.concentration
    )
    (snapshot,) = owner.cite(mode="observed").snapshots()
    assert snapshot.data()["observed"] == ["particula"]
    with citations.collect() as calls:
        process.execute(state, 0.1)
    assert not calls.cite().snapshots()


def test_unused_branch_replacement(monkeypatch):
    """Changing the light path cannot hide an ordinary thermal calculation."""
    state, process = state_and_process("arrhenius", "rk23")
    monkeypatch.setattr(type(process.bound), "_network_kinetics", None)
    with citations.collect() as calls:
        process.execute(state, 0.1)
    (snapshot,) = calls.cite().snapshots()
    assert snapshot.data()["observed"] == ["gas.chemistry.arrhenius"]


def test_replaced_validation(monkeypatch):
    """An override can replace the rate table after capture starts."""
    state, process = state_and_process("arrhenius", "rk23")
    constant = ReactionMechanism(conversion()).bind(state.gas).kinetics(298)
    validate = process.validate

    def change_law(aerosol):
        validate(aerosol)
        monkeypatch.setattr(
            type(process.bound), "_kinetics", lambda self, t: constant
        )

    monkeypatch.setattr(process, "validate", change_law)
    with citations.collect() as calls:
        process.execute(state, 0.1)
    assert not calls.cite().snapshots()


def test_custom_gas_execute(monkeypatch):
    """Record the custom dispatch gap when the class method is replaced."""
    state, process = state_and_process("arrhenius", "rk23")
    monkeypatch.setattr(
        GasChemistry, "execute", lambda self, aerosol, *a, **kw: aerosol
    )
    owner = CPUSimulation(state, process, time_step=0.1, capture_citations=True)
    owner.step(0.1)
    (snapshot,) = owner.cite(mode="observed").snapshots()
    assert snapshot.data()["observed"] == ["particula"]
    assert any(
        "GasChemistry.execute dispatch" in gap
        for gap in snapshot.data()["gaps"]
    )


@pytest.mark.parametrize("target", ["branch", "check"])
def test_replaced_light_path(monkeypatch, target):
    """A different photolysis evaluator can be installed during validation."""
    from particula.dynamics.chemistry import gas_budget

    state = light._box()
    gas = GasChemistry(
        light._mechanism().bind(state.gas), photolysis=light._history()
    )
    gas.initialize_budget(state)

    class Dark(gas_budget._PhotolysisKinetics):
        def extent_rates(self, state, frequency):
            return np.zeros(1)

    if target == "check":
        check = gas._budget.check

        def replace_branch(*args, **kwargs):
            check(*args, **kwargs)
            monkeypatch.setattr(gas_budget, "_PhotolysisKinetics", Dark)

        monkeypatch.setattr(gas._budget, "check", replace_branch)
    else:
        monkeypatch.setattr(gas_budget, "_PhotolysisKinetics", Dark)
    with citations.collect() as calls:
        gas.execute(state, 1.0)
    assert not calls.cite().snapshots()


@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("failure", [None, 1, 2])
def test_callback_gas_is_provisional(wrap, failure):
    """Staged callback calls are internal even when all boxes succeed."""
    from particula import CPUTransfer, FunctionProcess

    state, gas = state_and_process("arrhenius", "rk23")
    initial = state.gas.concentration.copy()
    count = 0

    def update(box, *, time_step, **kwargs):
        nonlocal count
        gas.execute(box, time_step)
        count += 1
        if count == failure:
            raise ValueError("reject staged box")

    process = FunctionProcess(update, name="gas", writes=("gas.concentration",))
    runner = CPUTransfer(process) if wrap else process
    with citations.collect() as calls:
        if failure is None:
            runner.execute(state, 0.1)
            assert count == 2
            assert np.all(state.gas.concentration[:, 0] < initial[:, 0])
        else:
            with pytest.raises(ValueError, match="reject staged box"):
                runner.execute(state, 0.1)
            np.testing.assert_array_equal(state.gas.concentration, initial)
    assert not calls.cite().snapshots()


def test_validation_copy_has_no_credit():
    """A validation probe can discard a completed calculation at zero time."""
    from copy import deepcopy

    from particula import FunctionProcess

    state, gas = state_and_process("arrhenius", "rk23")

    def validate(aerosol):
        gas.execute(deepcopy(aerosol), 0.1)

    probe = FunctionProcess(
        lambda *a, **kw: None, name="probe", validate=validate
    )
    with citations.collect() as calls:
        probe.execute(state, 0.0)
    assert not calls.cite().snapshots()


@pytest.mark.parametrize("hook", ["execute", "_box_substep_observations"])
def test_replaced_box_staging(monkeypatch, hook):
    """A replacement can evaluate a real rate and discard the whole update."""
    from contextlib import contextmanager
    from copy import deepcopy

    from particula.box_process import BoxProcess

    state, gas = state_and_process("arrhenius", "rk23")
    initial = state.gas.concentration.copy()

    def discard(self, aerosol, time_step, *args, **kwargs):
        self.advance(
            deepcopy(aerosol), time=0, time_step=time_step, context=None
        )
        return aerosol

    @contextmanager
    def rollback(self, *, validating=False):
        yield
        if not validating:
            state.gas.concentration[:] = initial

    monkeypatch.setattr(
        BoxProcess, hook, discard if hook == "execute" else rollback
    )
    with citations.collect() as calls:
        gas.execute(state, 0.1)
    np.testing.assert_array_equal(state.gas.concentration, initial)
    assert not calls.cite().snapshots()
