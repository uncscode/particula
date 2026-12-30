"""Select accepted CPU runs with partial kernel coverage."""

import numpy as np
import pytest

from particula import citations, dynamics, gas
from particula.execution.cpu_simulation import CPUSimulation
from particula.recipes.tests.conftest import state


def _run(strategy, mode="optimized", capture=True):
    aerosol = state.__wrapped__()
    aerosol.particles.population[:] *= 1e10
    owner = CPUSimulation(
        aerosol,
        dynamics.Coagulation(strategy, algorithm_mode=mode),
        time_step=0.1,
        capture_citations=capture,
    )
    owner.step(0.1)
    return owner


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_shear_records_only_consumed_viscosity_and_rates(mode):
    """The control uses air viscosity, without any particle transport."""
    shear = dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    owner = _run(shear, mode)
    counts = owner.snapshot().particles.population
    np.testing.assert_array_equal(
        counts, _run(shear, mode, capture=False).snapshot().particles.population
    )
    assert counts.sum() < 1e11
    record = owner.cite(mode="observed").snapshots()[0].data()
    loss = "contraction" if mode == "optimized" else "outer"
    assert set(record["observed"]) == {
        "particula",
        "gas.viscosity.sutherland.numpy",
        "gas.viscosity.kinematic",
        "gas.viscosity.air_constant",
        "gas.viscosity.reference_temperature",
        "gas.viscosity.reference_viscosity",
        "coagulation.discrete.gain.spline",
        f"coagulation.discrete.loss.{loss}",
    }
    assert any("shear kernel" in gap for gap in record["gaps"])
    assert not any("kinematic viscosity" in gap for gap in record["gaps"])


@pytest.mark.parametrize("collect", [False, True])
@pytest.mark.parametrize("nested_kernel", [False, True])
def test_diagnostic_viscosity_preserves_shear_credit(collect, nested_kernel):
    """Underflow in the native conversion can run a second air query."""
    from contextlib import nullcontext

    shear = dynamics.TurbulentShearCoagulationStrategy(
        "discrete", np.float64(1e-308), np.float64(1e305)
    )
    diagnostics = []

    def diagnostic(message, flag):
        diagnostics.append(message)
        if nested_kernel:
            dynamics.get_turbulent_shear_kernel_st1956_via_system_state(
                np.array([1e-6]), 0.01, 290.0, 1.0
            )
        else:
            gas.get_kinematic_viscosity_via_system_state(290.0, 1.0)

    with np.errstate(under="ignore"):
        control = _run(shear)
    with (
        citations.collect() if collect else nullcontext() as outer,
        np.errstate(under="call", call=diagnostic),
    ):
        actual = _run(shear)
    assert "underflow" in diagnostics
    if outer is not None:
        assert not any(
            use.startswith("gas.")
            for snapshot in outer.cite().snapshots()
            for use in snapshot.data()["observed"]
        )
    np.testing.assert_array_equal(
        actual.snapshot().particles.population,
        control.snapshot().particles.population,
    )
    expected = control.cite(mode="observed").snapshots()[0].data()["observed"]
    assert "gas.viscosity.kinematic" in expected
    assert (
        actual.cite(mode="observed").snapshots()[0].data()["observed"]
        == expected
    )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_diagnostic_viscosity_preserves_brownian_credit(mode):
    """Squaring a tiny collection length triggers one benign underflow."""
    args = tuple(np.array([x]) for x in (1e-7, 1e-10, 1e-200, 0.3))
    diagnostics = []

    def diagnostic(message, flag):
        diagnostics.append(message)
        gas.get_kinematic_viscosity_via_system_state(300.0, 1.2)

    with np.errstate(under="ignore"):
        expected = dynamics.get_brownian_kernel(*args, algorithm_mode=mode)
    with citations.collect() as run, np.errstate(under="call", call=diagnostic):
        actual = dynamics.get_brownian_kernel(*args, algorithm_mode=mode)
    np.testing.assert_array_equal(actual, expected)
    assert diagnostics == ["underflow"]
    (snapshot,) = run.cite().snapshots()
    assert snapshot.data()["observed"] == [
        f"coagulation.brownian.kernel.{mode}"
    ]


@pytest.mark.parametrize(
    "name",
    [
        "get_kinematic_viscosity_via_system_state",
        "_unobserved_conversion",
        "_unobserved_viscosity",
    ],
)
def test_shear_requires_the_native_air_calculation(monkeypatch, name):
    """A supplied value cannot establish that the viscosity law ran."""
    from particula.dynamics.coagulation import turbulent_shear_kernel
    from particula.gas.properties import dynamic_viscosity, kinematic_viscosity

    def supplied(**kwargs):
        return 1.5e-5

    if name == "get_kinematic_viscosity_via_system_state":
        monkeypatch.setattr(turbulent_shear_kernel, name, supplied)
    else:
        monkeypatch.setattr(kinematic_viscosity, name, supplied)
        if name == "_unobserved_viscosity":
            monkeypatch.setattr(dynamic_viscosity, name, supplied)
    owner = _run(
        dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    )
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert not any(key.startswith("gas.") for key in record["observed"])


def test_select_saved_runs_and_refresh_separately(tmp_path):
    """Repeated selection preserves two reasons for one software entry."""
    for name, strategy in (
        ("A", dynamics.BrownianCoagulationStrategy("discrete")),
        (
            "B",
            dynamics.ChargedCoagulationStrategy(
                "discrete", dynamics.CoulombGopalakrishnan2012KernelStrategy()
            ),
        ),
        (
            "C",
            dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2),
        ),
    ):
        _run(strategy).cite(mode="observed").save(tmp_path / name)
    a, b, c = (citations.load(tmp_path / name) for name in "ABC")
    report = citations.combine(a, b, a)
    assert report == citations.combine(b, a)
    data = report.data()
    assert len(data["runs"]) == 2
    assert data["runs"].keys().isdisjoint(c.data()["runs"])
    project = data["works"]["Particula"]
    assert project["priority"] == "P1"
    assert {u["execution"] for u in project["uses"]} == data["runs"].keys()
    updated, changes = report.refresh()
    assert changes.keys() == data["runs"].keys()
    assert {s.data()["refresh_of"] for s in updated.snapshots()} == set(
        data["snapshots"]
    )
    assert report.data() == data
