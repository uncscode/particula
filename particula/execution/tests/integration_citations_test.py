"""Numerical method evidence follows accepted CPU work."""

import numpy as np
import pytest

from particula import citations
from particula.dynamics.chemistry.process import (
    ChemistrySolver,
    _integrate_problem,
)
from particula.execution.condensation_ode import CondensationODE
from particula.execution.forcing import EnvironmentForcing
from particula.execution.ode import AdaptiveSolver, ODEProblem, TrialDomainError
from particula.execution.splitting import (
    Flow,
    SplitGroup,
    SplitSimulation,
    condensation_flow,
)
from particula.execution.tests.condensation_ode_test import case
from particula.gas.properties.dynamic_viscosity import get_dynamic_viscosity


@pytest.mark.parametrize("method", ["rk23", "ros2", "ros3"])
def test_condensation_selects_one_pair(method):
    """Keep accepted state and work identical with capture on and off."""
    initial, strategy = case()

    def solve():
        owner = CondensationODE(
            initial, strategy, method=method, first_step=0.1, rtol=1e-8
        )
        while owner.time < 0.2:
            owner.step(0.2)
        return owner.solver

    control = solve()
    with citations.collect() as run:
        observed = solve()
    np.testing.assert_array_equal(observed.state, control.state)
    assert observed.statistics == control.statistics
    assert observed.statistics.rejected > 0
    snapshot = run.cite().snapshots()[0].data()
    assert snapshot["observed"] == [f"integration.{method}"]
    assert sum("CondensationODE" in gap for gap in snapshot["gaps"]) == 1
    assert "growth" in str(run.cite())
    with citations.collect() as noop:
        observed.step(observed.time)
    assert not noop.cite().snapshots()


@pytest.mark.parametrize("domain", [False, True])
def test_rejected_trial_has_no_evidence(domain):
    """Only the discarded step evaluates viscosity at late stage times."""

    def rate(time, state):
        if time > 0.2:
            get_dynamic_viscosity(298.15)
            if domain:
                raise TrialDomainError("outside rate domain")
        return -state

    problem = ODEProblem(rate, lambda state: True)
    solver = AdaptiveSolver(
        problem, [1.0], first_step=0.5, rtol=1e-6, max_trials=1
    )
    with citations.collect() as failed:
        with pytest.raises(RuntimeError, match="maximum trial"):
            solver.step(0.5)
    assert not failed.cite().snapshots()
    assert solver.time == 0

    solver.max_trials = 10
    with citations.collect() as run:
        solver.step(0.5)
    assert solver.statistics.rejected >= 2
    assert 0 < solver.time < 0.2
    assert solver.state[0] == pytest.approx(np.exp(-solver.time), rel=1e-6)
    assert run.cite().snapshots()[0].data()["observed"] == ["integration.rk23"]
    assert "CondensationODE" not in str(run.cite())


def test_unpublished_chemistry_interval():
    """A box can exhaust its budget after an internal accepted step."""
    with citations.collect() as run:
        with pytest.raises(RuntimeError, match="trial budget"):
            _integrate_problem(
                ODEProblem(lambda t, y: -y, lambda y: True),
                [1.0],
                1.0,
                ChemistrySolver(max_trials=1),
                "box",
            )
    assert not run.cite().snapshots()


@pytest.mark.parametrize("method", ["sequential", "strang"])
def test_splitting_requires_a_complete_cycle(method):
    """A later flow failure discards both composition and solver credit."""
    initial, strategy = case()
    growth = condensation_flow("growth", strategy, method="ros3")

    def fail(state, time, duration):
        raise ValueError("failed flow")

    def cycle(second):
        group = SplitGroup((growth, Flow("other", second)), method)
        return SplitSimulation(initial, group, time_step=0.001)

    with citations.collect() as failed:
        with pytest.raises(ValueError, match="failed flow"):
            cycle(fail).step(0.001)
    assert not failed.cite().snapshots()
    with citations.collect() as mixed:
        get_dynamic_viscosity(298.15)
        owner = CondensationODE(initial, strategy)
        owner.step(owner.time)
        with pytest.raises(ValueError, match="failed flow"):
            cycle(fail).step(0.001)
    assert "CondensationODE" not in str(mixed.cite())
    with citations.collect() as run:
        cycle(lambda state, t, dt: state).step(0.001)
    assert "CondensationODE" in str(run.cite())
    assert run.cite().snapshots()[0].data()["observed"] == [
        "integration.ros3",
        f"splitting.{method}",
    ]


def test_single_child_is_not_a_split():
    """A wrapper around one flow contributes no composition."""
    initial, strategy = case()
    with citations.collect() as run:
        group = SplitGroup((condensation_flow("growth", strategy),))
        SplitSimulation(initial, group, time_step=0.001).step(0.001)
    assert run.cite().snapshots()[0].data()["observed"] == ["integration.rk23"]


def test_collapsed_half_steps_do_not_establish_strang():
    """One clock tick advances the middle flow but skips both outer solves."""
    initial, strategy = case()

    def middle(state, time, duration):
        state.gas.concentration *= 0.5
        return state

    group = SplitGroup(
        (condensation_flow("growth", strategy), Flow("b", middle))
    )
    owner = SplitSimulation(initial, group, time=1.0, time_step=1.0)
    bound = np.nextafter(1.0, 2.0)
    with citations.collect() as run:
        assert owner.step(bound) == bound
    assert not run.cite().snapshots()
    np.testing.assert_array_equal(
        owner.snapshot().gas.concentration, initial.gas.concentration * 0.5
    )


@pytest.mark.parametrize("ticks", [2, 3, 4, 5, 10001])
@pytest.mark.parametrize("start", [1.0, np.nextafter(1.0, 2.0)])
def test_half_steps_must_reach_the_forcing_knot(ticks, start):
    """Even a small timing difference cannot shift a forcing knot."""
    initial, strategy = case()
    knot = start + ticks * np.spacing(start)
    table = EnvironmentForcing(
        (0.0, knot), (298.15, 300.0), (101325.0, 101325.0), "step"
    )
    growth = condensation_flow("growth", strategy, forcing=table)
    inner = SplitGroup((growth, Flow("b", lambda s, t, h: s)))
    outer = SplitGroup((inner, Flow("c", lambda s, t, h: s)), "sequential")
    owner = SplitSimulation(initial, outer, time=start, time_step=1.0)
    with citations.collect() as run:
        assert owner.step(2.0) == knot
    expected = ["integration.rk23"]
    # At 10001 ticks the halves agree within the attribution tolerance,
    # but only the odd starting tick lets the second half reach the knot.
    if ticks % 2 == 0 or (ticks == 10001 and start > 1.0):
        expected.extend(["splitting.sequential", "splitting.strang"])
    assert run.cite().snapshots()[0].data()["observed"] == expected


@pytest.mark.parametrize(
    ("start", "step"),
    [(1.0, 0.01), (3600.0, 0.1), (86400.0, 0.01), (1e6, 0.001)],
)
def test_strang_on_a_late_clock(start, step):
    """Adding a decimal step to a late clock rounds at the clock's scale."""
    initial, strategy = case()
    growth = condensation_flow("growth", strategy)
    inner = SplitGroup((growth, Flow("b", lambda s, t, h: s)))
    group = SplitGroup((inner, Flow("c", lambda s, t, h: s)), "sequential")
    owner = SplitSimulation(initial, group, time=start, time_step=step)
    with citations.collect() as run:
        assert owner.step(start + step) == start + step
    assert run.cite().snapshots()[0].data()["observed"] == [
        "integration.rk23",
        "splitting.sequential",
        "splitting.strang",
    ]


@pytest.mark.parametrize("method", ["sequential", "strang"])
@pytest.mark.parametrize("bound", [0.4, 0.9])
def test_snapshot_forcing_and_rounded_output_bound(method, bound):
    """A passive forcing probe adds no evidence to a complete flow interval."""

    def forcing(time):
        get_dynamic_viscosity(298.15)
        return 298.15, 101325.0

    initial, strategy = case()
    with citations.collect() as passive:
        CondensationODE(initial, strategy, forcing=forcing).snapshot()
    assert not passive.cite().snapshots()

    growth = condensation_flow("growth", strategy, forcing=forcing)
    group = SplitGroup((growth, Flow("b", lambda s, t, h: s)), method)
    owner = SplitSimulation(initial, group, time=0.3, time_step=1.0)
    with citations.collect() as run:
        assert owner.step(bound) == bound
    assert run.cite().snapshots()[0].data()["observed"] == [
        "integration.rk23",
        f"splitting.{method}",
    ]
