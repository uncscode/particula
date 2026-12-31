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


@pytest.mark.parametrize("capture", [False, True])
def test_outer_collection_explains_separate_cpu_capture(capture):
    """Only the owner's accepted report can identify the Brownian kernel."""
    with citations.collect() as outer:
        owner = _run(
            dynamics.BrownianCoagulationStrategy("discrete"), capture=capture
        )
    report = outer.cite()
    assert set(report.data()["works"]) == {"Particula"}
    assert report.snapshots()[0].data()["observed"] == ["particula"]
    assert "capture_citations=True" in str(report)
    assert 'simulation.cite(mode="observed")' in str(report)
    with citations.collect() as noop:
        owner.step(owner.time)
        gas.get_dynamic_viscosity(300.0)
    assert "CPUSimulation" not in str(noop.cite())
    if capture:
        observed = owner.cite(mode="observed")
        assert "Jacobson1994Coagulation" in observed.data()["works"]
    else:
        with pytest.raises(RuntimeError, match="capture_citations=True"):
            owner.cite(mode="observed")


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_shear_records_kernel_viscosity_and_rates(mode):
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
        "coagulation.shear.discrete",
        "coagulation.shear.kernel",
        "gas.viscosity.sutherland.numpy",
        "gas.viscosity.kinematic",
        "gas.viscosity.air_constant",
        "gas.viscosity.reference_temperature",
        "gas.viscosity.reference_viscosity",
        "coagulation.discrete.gain.spline",
        f"coagulation.discrete.loss.{loss}",
    }
    assert not any("shear kernel" in gap for gap in record["gaps"])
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


@pytest.mark.parametrize("kernel", ["brownian", "shear"])
def test_diagnostic_shear_preserves_accepted_rate(kernel):
    """An unrelated shear query during a rate must leave its uses intact."""
    strategy = (
        dynamics.BrownianCoagulationStrategy("discrete")
        if kernel == "brownian"
        else dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    )

    def step():
        aerosol = state.__wrapped__()
        aerosol.particles.population[0, 0] = 1e-310
        owner = CPUSimulation(
            aerosol,
            dynamics.Coagulation(strategy),
            time_step=0.1,
            capture_citations=True,
        )
        owner.step(0.1)
        return owner

    events = []

    def diagnostic(message, flag):
        events.append(message)
        dynamics.get_turbulent_shear_kernel_st1956_via_system_state(
            np.array([1e-6]), 0.01, 298.15, 1.2
        )

    with np.errstate(under="ignore"):
        control = step()
    with np.errstate(under="call", call=diagnostic):
        actual = step()
    assert "underflow" in events
    np.testing.assert_array_equal(
        actual.snapshot().particles.population,
        control.snapshot().particles.population,
        strict=True,
    )
    expected = control.cite(mode="observed").snapshots()[0].data()["observed"]
    assert f"coagulation.{kernel}.discrete" in expected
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


def test_shear_uses_supplied_or_calculated_viscosity():
    """Compare the implemented diameter form to Eq. (1) in radii."""
    from particula.dynamics.coagulation.turbulent_shear_kernel import (
        get_turbulent_shear_kernel_st1956 as pair,
    )

    radii = np.array([1e-6, 1.6e-6])
    viscosity = gas.get_kinematic_viscosity_via_system_state(298.15, 1.2)
    contact = np.add.outer(radii, radii)
    expected = np.sqrt(8 * np.pi * 0.01 / (15 * viscosity)) * contact**3
    with citations.collect() as supplied:
        kernel = pair(radii, 0.01, viscosity)
    np.testing.assert_allclose(kernel, expected, rtol=1e-14, atol=0)
    assert supplied.cite().snapshots()[0].data()["observed"] == [
        "coagulation.shear.kernel"
    ]
    with citations.collect() as computed:
        actual = dynamics.get_turbulent_shear_kernel_st1956_via_system_state(
            radii, 0.01, 298.15, 1.2
        )
    np.testing.assert_array_equal(actual, kernel, strict=True)
    assert set(computed.cite().snapshots()[0].data()["observed"]) == {
        "coagulation.shear.kernel",
        "gas.viscosity.kinematic",
        "gas.viscosity.sutherland.numpy",
        "gas.viscosity.air_constant",
        "gas.viscosity.reference_temperature",
        "gas.viscosity.reference_viscosity",
    }
    with citations.collect() as omitted:
        assert pair(radii[:0], 0.01, viscosity).size == 0
        assert np.isnan(pair(np.array([np.nan]), 0.01, viscosity)).all()
        with pytest.raises(ValueError):
            dynamics.get_turbulent_shear_kernel_st1956_via_system_state(
                radii, 0.01, 298.15, -1.2
            )
    assert not omitted.cite().snapshots()


@pytest.mark.parametrize("discard_shear", [False, True])
def test_sum_ignores_discarded_child_calculation(monkeypatch, discard_shear):
    """A custom child calls the native law but supplies zeros to the sum."""
    brown = dynamics.BrownianCoagulationStrategy("discrete")
    shear = dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    combined = dynamics.CombineCoagulationStrategy([brown, shear])
    child, control = (shear, brown) if discard_shear else (brown, shear)
    native = type(child).kernel._coagulation_material_kernel
    discarded = []

    def replace(self, particle, temperature, pressure, **kwargs):
        matrix = native(self, particle, temperature, pressure, **kwargs)
        discarded.append(matrix)
        return np.zeros_like(matrix)

    monkeypatch.setattr(
        type(child).kernel, "_coagulation_material_kernel", replace
    )
    owner = _run(combined)
    assert discarded and np.any(discarded[0])
    np.testing.assert_array_equal(
        owner.snapshot().particles.population,
        _run(control).snapshot().particles.population,
    )
    observed = owner.cite(mode="observed").snapshots()[0].data()["observed"]
    if discard_shear:
        assert "coagulation.brownian.kernel.optimized" in observed
        assert "coagulation.shear.kernel" not in observed
        assert "gas.viscosity.kinematic" not in observed
    else:
        assert "coagulation.shear.kernel" in observed
        assert not any(
            key.startswith("coagulation.brownian") for key in observed
        )


def test_rejected_shear_sum_leaves_no_uses():
    """A zero step or a rejected update publishes neither child."""
    process = dynamics.Coagulation(
        dynamics.CombineCoagulationStrategy(
            [
                dynamics.TurbulentShearCoagulationStrategy(
                    "discrete", 0.01, 1.2
                ),
                dynamics.BrownianCoagulationStrategy("discrete"),
            ]
        )
    )
    aerosol = state.__wrapped__()
    before = aerosol.particles.population.copy()
    with citations.collect() as run:
        process.execute(aerosol, 0.0)
        with pytest.raises(ValueError, match="smaller finite"):
            process.execute(aerosol, 1e30)
    np.testing.assert_array_equal(aerosol.particles.population, before)
    assert not run.cite().snapshots()


@pytest.mark.parametrize("material_bins", [1, 2])
def test_excluded_self_pairs_require_surviving_material(material_bins):
    """Padding must not turn one masked pair into an observed sum."""
    particles = state.__wrapped__().particles
    particles.masses[:, material_bins:] = 0
    particles.population[:, material_bins:] = 0
    particles.charge[:, material_bins:] = 0
    combined = dynamics.CombineCoagulationStrategy(
        [
            dynamics.BrownianCoagulationStrategy("discrete"),
            dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2),
        ]
    )
    args = particles, 298.15, 101325.0
    expected = combined.kernel(*args, exclude_self_pairs=True)
    with citations.collect() as run:
        result = combined.kernel(*args, exclude_self_pairs=True)
    np.testing.assert_array_equal(result, expected, strict=True)
    if material_bins == 1:
        assert not np.any(result)
        assert not run.cite().snapshots()
    else:
        assert np.count_nonzero(result) == 2
        assert {
            "coagulation.brownian.kernel.optimized",
            "coagulation.shear.kernel",
        } <= set(run.cite().snapshots()[0].data()["observed"])


def test_shear_numpy_scalar_controls():
    """Native integer dissipation and half-precision air inputs qualify."""
    from particula.dynamics.coagulation.turbulent_shear_kernel import (
        get_turbulent_shear_kernel_st1956 as pair,
    )

    radii = np.array([1e-6])
    with citations.collect() as supplied:
        actual = pair(radii, np.int64(1), 1.5e-5)
    np.testing.assert_array_equal(actual, pair(radii, 1, 1.5e-5))
    assert supplied.cite().snapshots()[0].data()["observed"] == [
        "coagulation.shear.kernel"
    ]
    system = dynamics.get_turbulent_shear_kernel_st1956_via_system_state
    args = radii, 0.01, np.float16(300), np.float16(1.2)
    with citations.collect() as computed:
        result = system(*args)
    np.testing.assert_array_equal(result, system(*args), strict=True)
    assert {"coagulation.shear.kernel", "gas.viscosity.kinematic"} <= set(
        computed.cite().snapshots()[0].data()["observed"]
    )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_zero_shear_does_not_credit_the_kernel_or_its_air_inputs(mode):
    """Only the Brownian child contributes when dissipation vanishes."""
    from particula.dynamics.coagulation import turbulent_shear_kernel as shear

    strategy = dynamics.TurbulentShearCoagulationStrategy("discrete", 0.0, 1.2)
    brownian = dynamics.BrownianCoagulationStrategy("discrete")
    combined = dynamics.CombineCoagulationStrategy([brownian, strategy])
    radii = np.array([1e-6])
    with citations.collect() as run:
        assert not shear.get_turbulent_shear_kernel_st1956(
            radii, -0.0, 1.5e-5
        ).any()
        assert not shear.get_turbulent_shear_kernel_st1956_via_system_state(
            radii, 0.0, 298.15, 1.2
        ).any()
        assert not strategy.kernel(
            state.__wrapped__().particles, 298.15, 101325.0
        ).any()
    assert not run.cite().snapshots()

    owner = _run(strategy, mode)
    standalone = owner.cite(mode="observed").snapshots()[0].data()
    loss = "contraction" if mode == "optimized" else "outer"
    assert set(standalone["observed"]) == {
        "particula",
        "coagulation.discrete.gain.spline",
        f"coagulation.discrete.loss.{loss}",
    }
    owner = _run(combined, mode)
    control = _run(brownian, mode)
    np.testing.assert_array_equal(
        owner.snapshot().particles.population,
        control.snapshot().particles.population,
    )
    actual = owner.cite(mode="observed").snapshots()[0].data()
    expected = control.cite(mode="observed").snapshots()[0].data()
    assert set(actual["observed"]) == set(expected["observed"]) - {
        "coagulation.brownian.discrete"
    }
    assert not any(type(strategy).__name__ in gap for gap in actual["gaps"])


@pytest.mark.skipif(
    np.finfo(np.longdouble).minexp >= 2 * np.finfo(np.float64).minexp,
    reason="Requires an exponent range wider than float64",
)
def test_shear_underflows_only_in_native_kernel_conversion():
    """Direct extended results can survive when a float64 kernel cannot."""
    dissipation = np.finfo(np.longdouble).tiny
    strategy = dynamics.TurbulentShearCoagulationStrategy(
        "discrete", dissipation, 1.2
    )
    with citations.collect() as direct:
        result = dynamics.get_turbulent_shear_kernel_st1956_via_system_state(
            np.array([1e-6]), dissipation, 298.15, 1.2
        )
    assert np.any(result)
    assert (
        "coagulation.shear.kernel"
        in direct.cite().snapshots()[0].data()["observed"]
    )
    with citations.collect() as query:
        matrix = strategy.kernel(
            state.__wrapped__().particles, 298.15, 101325.0
        )
    assert not np.any(matrix)
    assert not query.cite().snapshots()
    for child in (strategy, dynamics.CombineCoagulationStrategy([strategy])):
        with citations.collect() as step:
            dynamics.Coagulation(child).execute(state.__wrapped__(), 0.1)
        assert set(step.cite().snapshots()[0].data()["observed"]) == {
            "coagulation.discrete.gain.spline",
            "coagulation.discrete.loss.contraction",
        }

    # Two positive children can round to zero separately but survive
    # when added in the precision of their material matrices.
    args = state.__wrapped__().particles, 298.15, 101325.0
    unit = dynamics.TurbulentShearCoagulationStrategy("discrete", 1.0, 1.2)
    smallest = np.longdouble(np.finfo(np.float64).smallest_subnormal)
    epsilon = (0.3 * smallest / unit.kernel(*args).max()) ** 2
    children = [
        dynamics.TurbulentShearCoagulationStrategy("discrete", epsilon, 1.2)
        for _ in range(2)
    ]
    assert not any(np.any(child.kernel(*args)) for child in children)
    # Masking removes the only term that rounds up for this dissipation.
    diagonal = dynamics.TurbulentShearCoagulationStrategy(
        "discrete", epsilon * 4, 1.2
    )
    assert np.count_nonzero(diagonal.kernel(*args)) == 1
    brownian = dynamics.BrownianCoagulationStrategy("discrete")
    nested_diagonal = dynamics.CombineCoagulationStrategy([diagonal])
    for terms in ([brownian, diagonal], [nested_diagonal, brownian]):
        masked = dynamics.CombineCoagulationStrategy(terms)
        with citations.collect() as masked_query:
            masked.kernel(*args, exclude_self_pairs=True)
        observed = masked_query.cite().snapshots()[0].data()["observed"]
        assert "coagulation.brownian.kernel.optimized" in observed
        assert "coagulation.shear.kernel" not in observed
        assert "gas.viscosity.kinematic" not in observed
    combined = dynamics.CombineCoagulationStrategy(children)
    with citations.collect() as pair:
        actual = combined.kernel(*args)
    assert actual.max() == smallest
    assert (
        "coagulation.shear.kernel"
        in pair.cite().snapshots()[0].data()["observed"]
    )

    # A nonzero settling term cannot establish a shear contribution.
    settling = dynamics.SedimentationCoagulationStrategy("discrete")
    expected = settling.kernel(*args)
    assert expected.any()
    with citations.collect() as unequal:
        mixed = dynamics.CombineCoagulationStrategy([children[0], settling])
        np.testing.assert_array_equal(mixed.kernel(*args), expected)
    assert not unequal.cite().snapshots()

    # Equal radii give equal settling speeds. Adding that zero sibling
    # leaves the shear-only sum and its evidence unchanged.
    args[0].masses[:] = args[0].masses[:, -1:, :]
    assert not settling.kernel(*args).any()
    # A float64 first child narrows each addition separately.
    narrow = dynamics.CombineCoagulationStrategy([settling, *children])
    with citations.collect() as narrow_query:
        assert not narrow.kernel(*args).any()
    assert not narrow_query.cite().snapshots()
    nested = dynamics.CombineCoagulationStrategy([children[0], settling])
    for terms in ([*children, settling], [nested, children[1]]):
        mixed = dynamics.CombineCoagulationStrategy(terms)
        with citations.collect() as mixed_query:
            actual = mixed.kernel(*args)
        np.testing.assert_array_equal(
            actual, combined.kernel(*args), strict=True
        )
        assert actual.max() == smallest
        observed = mixed_query.cite().snapshots()[0].data()["observed"]
        assert "coagulation.shear.kernel" in observed


@pytest.mark.skipif(
    np.finfo(np.longdouble).minexp >= 3 * np.finfo(np.float64).minexp,
    reason="Requires extended precision for the shear controls",
)
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("survives", [False, True])
def test_shear_terms_must_refer_to_the_same_pair(mixed, survives):
    """An underflow callback moves the largest bin between evaluations."""
    particles = state.__wrapped__().particles
    if survives:
        # Every aligned sum reaches 0.54 of the smallest subnormal,
        # even though each child's largest term is only 0.30.
        particles.masses[:] = np.linspace(6.4e-20, 8e-20, 4)[None, :, None]
    args = particles, 298.15, 101325.0
    density = np.float64(1e305)
    shear = dynamics.TurbulentShearCoagulationStrategy
    smallest = np.longdouble(np.finfo(np.float64).smallest_subnormal)
    with np.errstate(under="ignore"):
        unit = shear("discrete", np.longdouble(1), density).kernel(*args)
        epsilon = (0.3 * smallest / unit.max()) ** 2
        children = [shear("discrete", epsilon, density) for _ in range(2)]
        settling = dynamics.SedimentationCoagulationStrategy("discrete")
        combined = dynamics.CombineCoagulationStrategy(
            [*children, settling] if mixed else children
        )
        assert combined.kernel(*args).diagonal().max() == smallest

    original = particles.masses.copy()
    events = []

    def reverse(message, flag):
        events.append(message)
        if len(events) <= 2:
            particles.masses[:] = particles.masses[:, ::-1].copy()

    with citations.collect() as query, np.errstate(under="call", call=reverse):
        result = combined.kernel(*args)
    assert events[:2] == ["underflow", "underflow"]
    np.testing.assert_array_equal(particles.masses, original)
    if survives:
        assert result.diagonal().min() == smallest
        assert (
            "coagulation.shear.kernel"
            in query.cite().snapshots()[0].data()["observed"]
        )
    elif mixed:
        np.testing.assert_array_equal(result, settling.kernel(*args))
    else:
        assert not result.any()
    if not survives:
        assert not query.cite().snapshots()


def test_shear_replacement_cannot_reuse_a_nested_matrix(monkeypatch):
    """A replacement can overwrite a native return without changing identity."""
    from particula.dynamics.coagulation import turbulent_shear_kernel as shear

    system = shear.get_turbulent_shear_kernel_st1956_via_system_state
    args = np.array([1e-6]), 0.01, 298.15, 1.2
    air = shear.get_kinematic_viscosity_via_system_state

    def supplied(**kwargs):
        monkeypatch.setattr(
            shear, "get_kinematic_viscosity_via_system_state", air
        )
        nested = system(*args)
        nested.fill(1e-17)
        monkeypatch.setattr(
            shear, "get_turbulent_shear_kernel_st1956", lambda **kw: nested
        )
        return 1.5e-5

    monkeypatch.setattr(
        shear, "get_kinematic_viscosity_via_system_state", supplied
    )
    with citations.collect() as query:
        result = system(*args)
    assert result[0, 0] == 1e-17
    assert not query.cite().snapshots()


@pytest.mark.parametrize("entry", ["_pair", "_system"])
def test_incidental_shear_replacement_preserves_outer_result(
    monkeypatch, entry
):
    """A discarded query in a NumPy callback cannot reject the outer pair."""
    from particula.dynamics.coagulation import turbulent_shear_kernel as shear

    system = shear.get_turbulent_shear_kernel_st1956_via_system_state
    args = np.array([1e-105]), 0.01, 298.15, 1.2
    with citations.collect() as control, np.errstate(under="ignore"):
        expected = system(*args)
    assert expected[0, 0] > 0
    events = []

    def diagnostic(message, flag):
        events.append(message)
        with monkeypatch.context() as patch:
            patch.setattr(shear, entry, lambda *_: np.ones((1, 1)))
            if entry == "_pair":
                shear.get_turbulent_shear_kernel_st1956(args[0], 0.01, 1.5e-5)
            else:
                system(*args)

    with (
        citations.collect() as query,
        np.errstate(under="call", call=diagnostic),
    ):
        result = system(*args)
    assert "underflow" in events
    np.testing.assert_array_equal(result, expected, strict=True)
    assert (
        query.cite().snapshots()[0].data()["observed"]
        == control.cite().snapshots()[0].data()["observed"]
    )


@pytest.mark.parametrize("entry", ["_pair", "_system"])
@pytest.mark.parametrize("path", ["system", "strategy", "combined"])
def test_substituted_shear_cannot_claim_native_credit(monkeypatch, entry, path):
    """A replacement can restore the binding before returning its own result."""
    from particula.dynamics.coagulation import turbulent_shear_kernel as shear

    strategy = dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    brownian = dynamics.BrownianCoagulationStrategy("discrete")
    combined = dynamics.CombineCoagulationStrategy([brownian, strategy])

    native = getattr(shear, entry)
    calls = []

    def replacement(radius, *args):
        calls.append(entry)
        monkeypatch.setattr(shear, entry, native)
        if entry == "_system":
            result = native(radius, *args)
            result.fill(1e-17)
            return result
        return np.full((radius.size, radius.size), 1e-17)

    monkeypatch.setattr(shear, entry, replacement)
    if path != "combined":
        with citations.collect() as query:
            if path == "system":
                result = (
                    shear.get_turbulent_shear_kernel_st1956_via_system_state(
                        np.array([1e-6]), 0.01, 298.15, 1.2
                    )
                )
            else:
                result = strategy.kernel(
                    state.__wrapped__().particles, 298.15, 101325.0
                )
        assert calls == [entry]
        assert np.all(result == 1e-17)
        assert not query.cite().snapshots()
        return

    owner = _run(combined)
    assert calls == [entry]
    record = owner.cite(mode="observed").snapshots()[0].data()
    assert "coagulation.brownian.kernel.optimized" in record["observed"]
    assert "gas.viscosity.kinematic" not in record["observed"]
    assert "coagulation.shear.kernel" not in record["observed"]
    assert any(type(strategy).__name__ in gap for gap in record["gaps"])


def test_rate_then_accepted_shear_update_adds_pending_update():
    """A cached rate must not hide the subsequent standalone write."""
    strategy = dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    process = dynamics.Coagulation(strategy)
    aerosol = state.__wrapped__()
    with citations.collect() as run:
        process.rate(aerosol)
        process.execute(aerosol, 0.1)
    observed = run.cite().snapshots()[0].data()["observed"]
    assert "coagulation.shear.discrete" in observed
    assert "coagulation.shear.kernel" in observed


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_direct_shear_rate_and_step(mode):
    """Only a successful standalone write adds the update scope."""
    strategy = dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    particles = state.__wrapped__().particles
    args = particles, 298.15, 101325.0
    with citations.collect() as rate:
        actual = strategy.net_rate(*args, algorithm_mode=mode)
    np.testing.assert_array_equal(
        actual, strategy.net_rate(*args, algorithm_mode=mode), strict=True
    )
    observed = set(rate.cite().snapshots()[0].data()["observed"])
    loss = "contraction" if mode == "optimized" else "outer"
    assert {
        "coagulation.shear.kernel",
        f"coagulation.discrete.loss.{loss}",
    } <= observed
    assert "coagulation.shear.discrete" not in observed
    with citations.collect() as zero:
        strategy.step(*args, 0.0, algorithm_mode=mode)
    assert not zero.cite().snapshots()
    with citations.collect() as step:
        strategy.step(*args, 0.1, algorithm_mode=mode)
    assert set(step.cite().snapshots()[0].data()["observed"]) == observed | {
        "coagulation.shear.discrete"
    }

    particles.masses[:] = 0
    particles.population[:] = 0
    particles.charge[:] = 0
    with citations.collect() as vacant:
        strategy.step(*args, 0.1, algorithm_mode=mode)
    assert vacant.cite().snapshots()[0].data()["observed"] == [
        f"coagulation.discrete.loss.{loss}"
    ]


def _replace_net_rate(monkeypatch, entry):
    """Overwrite the selected rate without changing its return identity."""
    from particula.dynamics.coagulation.coagulation_strategy import (
        _native_step,
        coagulation_strategy_abc,
    )

    def discard(*args, **kwargs):
        result = _native_step._NATIVE_NET_RATE(*args, **kwargs)
        assert np.any(result)
        result.fill(0)
        return result

    target = coagulation_strategy_abc if entry == "strategy" else _native_step
    monkeypatch.setattr(target, "net_rate_native", discard)


@pytest.mark.parametrize("entry", ["strategy", "step"])
def test_replaced_shear_net_rate_is_unqualified(monkeypatch, entry):
    """Only calculations that use the overwritten rate lose credit."""
    strategy = dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2)
    aerosol = state.__wrapped__()
    owner = CPUSimulation(
        aerosol, dynamics.Coagulation(strategy), time_step=0.1
    )
    _replace_net_rate(monkeypatch, entry)
    with citations.collect() as run:
        if entry == "strategy":
            assert not strategy.net_rate(
                aerosol.particles, 298.15, 101325.0
            ).any()
        else:
            strategy.step(aerosol.particles, 298.15, 101325.0, 0.1)
    assert not run.cite().snapshots()
    preview = any(
        row.get("scope") == "coagulation.shear.kernel"
        for row in owner.cite().data()["components"]
    )
    assert preview == (entry == "strategy")

    # Kernel queries use neither net-rate alias. Steps and process rates
    # use the alias in _native_step, independent of the strategy method.
    combined = dynamics.CombineCoagulationStrategy(
        [dynamics.BrownianCoagulationStrategy("discrete"), strategy]
    )
    args = aerosol.particles, 298.15, 101325.0
    charged = dynamics.ChargedCoagulationStrategy(
        "discrete", dynamics.CoulombGopalakrishnan2012KernelStrategy()
    )
    with citations.collect() as charged_query:
        dynamics.CombineCoagulationStrategy([charged, strategy]).kernel(*args)
    assert (
        "coagulation.charged.gopalakrishnan.optimized"
        in (charged_query.cite().snapshots()[0].data()["observed"])
    )
    for child in (strategy, combined):
        kernel = child.kernel
        expected = kernel(*args)
        with citations.collect() as query:
            actual = kernel(*args)
        np.testing.assert_array_equal(actual, expected, strict=True)
        observed = query.cite().snapshots()[0].data()["observed"]
        assert "coagulation.shear.kernel" in observed
        if child is combined:
            assert "coagulation.brownian.kernel.optimized" in observed
    with citations.collect() as other:
        if entry == "strategy":
            dynamics.Coagulation(strategy).rate(aerosol)
        else:
            strategy.net_rate(*args)
    assert (
        "coagulation.shear.kernel"
        in (other.cite().snapshots()[0].data()["observed"])
    )
    if entry == "strategy":
        with citations.collect() as step:
            strategy.step(*args, 0.1)
        assert (
            "coagulation.shear.discrete"
            in (step.cite().snapshots()[0].data()["observed"])
        )


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("entry", ["strategy", "step"])
def test_composite_requires_the_selected_rate(monkeypatch, entry, mode):
    """An in-place overwrite defeats an identity-only check on the sum."""
    _replace_net_rate(monkeypatch, entry)
    combined = dynamics.CombineCoagulationStrategy(
        [
            dynamics.BrownianCoagulationStrategy("discrete"),
            dynamics.TurbulentShearCoagulationStrategy("discrete", 0.01, 1.2),
        ]
    )
    owner = _run(combined, mode)
    observed = owner.cite(mode="observed").snapshots()[0].data()["observed"]
    if entry == "step":
        np.testing.assert_array_equal(
            owner.snapshot().particles.population,
            state.__wrapped__().particles.population * 1e10,
        )
        assert observed == ["particula"]
    else:
        assert "coagulation.shear.kernel" in observed
        assert f"coagulation.brownian.kernel.{mode}" in observed
