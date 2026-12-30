"""Selected terms and accepted native charged coagulation work."""

import warnings

import numpy as np
import pytest

from particula import citations, dynamics
from particula.dynamics.coagulation import _optimized_cpu
from particula.execution.cpu_simulation import CPUSimulation
from particula.recipes.tests.conftest import state
from particula.util.constants import (
    BOLTZMANN_CONSTANT,
    ELECTRIC_PERMITTIVITY,
    ELEMENTARY_CHARGE_VALUE,
)

MODEL = "coagulation.charged.gopalakrishnan"
FIT = "coagulation.charged.hard_sphere"
CORRECTION = "coagulation.charged.attraction"
UPDATE = "coagulation.charged.discrete"
SYSTEM = dynamics.get_coulomb_kernel_gopalakrishnan2012_via_system_state


def _observed(run):
    return set(run.cite().snapshots()[0].data()["observed"])


def test_supplied_kn_and_potential_select_only_one_fit():
    """At Kn_D = 1 compare Eqs. (5) and (18) without transport inputs."""
    kernel = dynamics.get_coulomb_kernel_gopalakrishnan2012
    with citations.collect() as attractive:
        assert kernel(1.0, 1.0) == pytest.approx(4 * np.pi / 2.598)
    assert _observed(attractive) == {MODEL, CORRECTION}

    with citations.collect() as weak:
        h = kernel(1.0, 0.5)
    expected = (4 * np.pi + 25.836 + np.sqrt(8 * np.pi) * 11.211) / (
        1 + 3.502 + 7.211 + 11.211
    )
    assert h == pytest.approx(expected)
    assert _observed(weak) == {MODEL, FIT}


@pytest.mark.parametrize(
    ("kn", "phi", "term"),
    [
        (1.0, np.nextafter(0.5, 0), FIT),
        (1.0, np.nextafter(0.5, 1), CORRECTION),
        (np.nextafter(2.5, 0), 1.0, CORRECTION),
        (2.5, 1.0, FIT),
        (np.nextafter(2.5, 3), 1.0, FIT),
    ],
)
def test_strict_boundaries(kn, phi, term):
    """Equality and adjacent floats distinguish both strict comparisons."""
    with citations.collect() as run:
        dynamics.get_coulomb_kernel_gopalakrishnan2012(kn, phi)
    assert _observed(run) == {MODEL, term}


def _strategy():
    return dynamics.ChargedCoagulationStrategy(
        "discrete", dynamics.CoulombGopalakrishnan2012KernelStrategy()
    )


def _mixed_kernel(mode):
    suffix = ".numpy" if mode == "reference" else ""
    return {
        MODEL + "." + mode,
        FIT,
        CORRECTION,
        "coagulation.charged.dimensional",
        "gas.viscosity.sutherland.numpy",
        "gas.viscosity.air_constant",
        "gas.viscosity.reference_temperature",
        "gas.viscosity.reference_viscosity",
        "gas.mean_free_path.numpy",
        "gas.mean_free_path.air_molar_mass",
        "particle.transport.knudsen.numpy",
        "particle.transport.slip.numpy",
        "particle.transport.friction.numpy",
        "particle.coulomb.potential" + suffix,
        "particle.coulomb.kinetic" + suffix,
        "particle.coulomb.continuum" + suffix,
        "particle.coulomb.diffusive_knudsen" + suffix,
    }


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_mixed_discrete_owner(mode):
    """The preview stays conditional even after observing both terms."""
    process = dynamics.Coagulation(_strategy(), algorithm_mode=mode)
    sim = CPUSimulation(
        state.__wrapped__(), process, time_step=1e30, capture_citations=True
    )
    preview = sim.cite()
    rows = preview.data()["components"]
    possible = {r.get("scope") for r in rows if r["basis"] == "conditional"}
    assert any(
        r.get("scope") == MODEL and r["basis"] == "configured" for r in rows
    )
    assert {FIT, CORRECTION, UPDATE, MODEL + ".reference"} <= possible
    assert (MODEL + ".optimized" in possible) == (mode == "optimized")
    assert sim.completed_steps == 0
    assert not sim.cite(mode="observed").snapshots()

    sim.step(0.1)
    report = sim.cite(mode="observed")
    loss = "outer" if mode == "reference" else "contraction"
    assert set(report.snapshots()[0].data()["observed"]) == _mixed_kernel(
        mode
    ) | {
        "particula",
        UPDATE,
        "coagulation.discrete.gain.spline",
        "coagulation.discrete.loss." + loss,
    }
    with pytest.raises(ValueError, match="smaller finite"):
        sim.step(1e30)
    assert sim.cite(mode="observed") == report
    assert sim.cite() == preview


def test_rejected_and_zero_updates_preserve_earlier_query():
    """The rejected optimized update must leave only the earlier kernel."""
    aerosol = state.__wrapped__()
    process = dynamics.Coagulation(_strategy())
    with citations.collect() as run:
        _strategy().kernel(
            aerosol.particles, 298.15, 101325.0, algorithm_mode="reference"
        )
        process.execute(aerosol, 0.0)
        with pytest.raises(ValueError, match="smaller finite"):
            process.execute(aerosol, 1e30)
    assert _observed(run) == _mixed_kernel("reference")


def test_empty_system():
    """Empty matrices have no contacts or selected methods."""
    empty = np.empty(0)
    with citations.collect() as run:
        assert SYSTEM(empty, empty, empty, 300.0, 101325.0).size == 0
    assert not run.cite().snapshots()


def test_optimized_limits():
    """A neutral pair skips contact. A fully cut off pair skips the fit."""

    def pair(charge):
        with citations.collect() as run:
            k = SYSTEM(50e-9, 2e-18, charge, 300.0, 101325.0)
        return k.item(), _observed(run)

    neutral, uses = pair(0.0)
    assert FIT in uses and CORRECTION not in uses
    assert "particle.coulomb.potential" not in uses
    repulsive, uses = pair(1.0)
    assert 0 < repulsive < neutral
    assert uses == _mixed_kernel("optimized") - {CORRECTION}
    zero, uses = pair(50.0)
    assert zero == 0
    assert uses == {
        MODEL + ".optimized",
        "particle.coulomb.potential",
        "coagulation.charged.cutoff",
    }


def test_masked_repulsion_does_not_supply_a_fit():
    """Only the two attractive cross pairs survive the optimized mask."""
    with citations.collect() as run:
        k = SYSTEM(
            np.full(2, 50e-9),
            np.full(2, 2e-18),
            np.array([-50.0, 50.0]),
            300.0,
            101325.0,
        )
    assert k[0, 0] == k[1, 1] == 0 < k[0, 1]
    assert _observed(run) == (_mixed_kernel("optimized") - {FIT}) | {
        "coagulation.charged.cutoff"
    }


def test_late_tile_fallback(monkeypatch):
    """A successful zero tile precedes an opposite-sign pair at Ψ ≈ 0.5."""
    radius = 50e-9
    charge = np.full(257, 50.0)
    charge[-1] = (
        -0.5
        * 4
        * np.pi
        * ELECTRIC_PERMITTIVITY
        * (2 * radius)
        * BOLTZMANN_CONSTANT
        * 300
        / (50 * ELEMENTARY_CHARGE_VALUE**2)
    )
    args = (np.full(257, radius), np.full(257, 2e-18), charge, 300.0, 101325.0)
    block = _optimized_cpu._eval_charged_block
    accepted = []

    def observe(*args):
        result = block(*args)
        accepted.append(result is not None)
        return result

    monkeypatch.setattr(_optimized_cpu, "_eval_charged_block", observe)
    with citations.collect() as run:
        result = SYSTEM(*args)
    assert accepted == [True, False]
    np.testing.assert_array_equal(
        result, SYSTEM(*args, algorithm_mode="reference")
    )
    uses = _observed(run)
    assert MODEL + ".reference" in uses
    assert MODEL + ".optimized" not in uses
    assert "coagulation.charged.cutoff" not in uses
    assert "particle.coulomb.potential" not in uses


def test_sibling_and_composite():
    """Only the selected composite child can establish a charged use."""
    other = dynamics.ChargedCoagulationStrategy(
        "discrete", dynamics.HardSphereKernelStrategy()
    )
    with citations.collect() as sibling:
        other.kernel(state.__wrapped__().particles, 298.15, 101325.0)
    assert not sibling.cite().snapshots()
    shear = dynamics.TurbulentShearCoagulationStrategy(
        "discrete", turbulent_dissipation=0.01, fluid_density=1.2
    )
    process = dynamics.Coagulation(
        dynamics.CombineCoagulationStrategy([_strategy(), shear])
    )
    sim = CPUSimulation(
        state.__wrapped__(), process, time_step=0.1, capture_citations=True
    )
    sim.step(0.1)
    record = sim.cite(mode="observed").snapshots()[0].data()
    assert set(record["observed"]) == _mixed_kernel("optimized") | {
        "coagulation.shear.kernel",
        "gas.viscosity.kinematic",
        "particula",
        "coagulation.discrete.gain.spline",
        "coagulation.discrete.loss.contraction",
    }
    assert not any(type(shear).__name__ in gap for gap in record["gaps"])


def test_integer_charge_uses_returned_arithmetic():
    """The optimized matrix widens charge before forming pair products."""
    radius = np.array([50e-9, 35e-9])
    mass = np.array([2e-18, 8e-19])
    charge = np.array([-20, 20], dtype=np.int8)
    with citations.collect() as run:
        k = SYSTEM(radius, mass, charge, 300.0, 101325.0)
    np.testing.assert_array_equal(
        k, SYSTEM(radius, mass, charge.astype(np.int64), 300.0, 101325.0)
    )
    assert _observed(run) == (_mixed_kernel("optimized") - {FIT}) | {
        "coagulation.charged.cutoff"
    }
    with citations.collect() as raw:
        SYSTEM(
            radius, mass, charge, 300.0, 101325.0, algorithm_mode="reference"
        )
    assert not raw.cite().snapshots()


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_reference_radius_cube_overflow(mode):
    """Large radii force fallback. Cubing their sums overflows int8."""
    with citations.collect() as run:
        SYSTEM(
            np.array([5, 6], dtype=np.int8),
            np.full(2, 2e-18),
            np.zeros(2),
            300.0,
            101325.0,
            algorithm_mode=mode,
        )
    assert not run.cite().snapshots()


def test_reference_transport_dispatch(monkeypatch):
    """Only the optimized matrix still uses the native gas law."""
    from particula import gas

    monkeypatch.setattr(gas, "get_dynamic_viscosity", lambda temperature: 3e-5)
    particle = state.__wrapped__().particles
    with citations.collect() as run:
        _strategy().kernel(particle, 298.15, 101325.0)
        _strategy().kernel(
            particle, 298.15, 101325.0, algorithm_mode="reference"
        )
    assert _observed(run) == _mixed_kernel("optimized")

    process = dynamics.Coagulation(_strategy(), algorithm_mode="reference")
    sim = CPUSimulation(
        state.__wrapped__(), process, time_step=0.1, capture_citations=True
    )
    sim.step(0.1)
    snapshot = sim.cite(mode="observed").snapshots()[0].data()
    assert snapshot["observed"] == ["particula"]
    assert snapshot["gaps"]


def test_reference_conversion_dispatch(monkeypatch):
    """An unrelated conversion can discard the entire dimensionless result."""
    from particula.dynamics.coagulation import charged_dimensionless_kernel

    monkeypatch.setattr(
        charged_dimensionless_kernel,
        "get_dimensional_kernel",
        lambda **kwargs: np.ones((4, 4)),
    )
    process = dynamics.Coagulation(_strategy(), algorithm_mode="reference")
    with citations.collect() as run:
        process.rate(state.__wrapped__())
    assert not run.cite().snapshots()


@pytest.fixture(params=["call", "warn"])
def diagnostics(request):
    """Probe attraction from either a NumPy callback or a Python warning."""
    calls = []

    def diagnostic(error, *args, **kwargs):
        calls.append(str(error).split()[0])
        dynamics.get_coulomb_kernel_gopalakrishnan2012(1.0, 1.0)

    handler = diagnostic if request.param == "call" else None
    with (
        warnings.catch_warnings(),
        np.errstate(under=request.param, call=handler),
    ):
        if request.param == "warn":
            warnings.simplefilter("always", RuntimeWarning)
            warnings.showwarning = diagnostic
        yield calls


def test_dimensionless_diagnostic(diagnostics):
    """Deliver diagnostics without recording the attractive probe."""
    with citations.collect() as run:
        dynamics.get_coulomb_kernel_gopalakrishnan2012(np.array([1e-110]), 0.0)
    assert diagnostics == ["underflow"] * 3
    assert _observed(run) == {MODEL, FIT}


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_system_conversion_diagnostic(mode, diagnostics):
    """Conversion diagnostics leave the repulsive and neutral fit intact."""
    with citations.collect() as run:
        result = SYSTEM(
            np.array([1e-105, 50e-9]),
            np.array([1e-100, 2e-18]),
            np.array([10.0, 0.0]),
            300.0,
            1e115,
            algorithm_mode=mode,
        )
    assert np.isfinite(result).all()
    assert diagnostics == ["underflow"] * 2
    assert _observed(run) == _mixed_kernel("reference") - {CORRECTION}


def test_unobserved_conversion_diagnostic(diagnostics):
    """A supplied dimensionless kernel gives no credit to a nested probe."""
    ones = np.ones((1, 1))
    with citations.collect() as run:
        dynamics.get_dimensional_kernel(ones, -1000 * ones, ones, ones, ones)
    assert diagnostics == ["underflow"]
    assert not run.cite().snapshots()


@pytest.mark.parametrize(
    "kernel",
    [
        dynamics.get_coulomb_kernel_gatti2008,
        dynamics.get_coulomb_kernel_dyachkov2007,
    ],
)
def test_unobserved_kernel_diagnostic(kernel, diagnostics):
    """Diagnostics inside sibling kernels cannot enroll the probed model."""
    with citations.collect() as run:
        kernel(np.array([1e-200]), np.array([0.0]))
    assert diagnostics
    assert not run.cite().snapshots()


def test_direct_model_after_system_fit():
    """The same fit can also be selected by a standalone scalar call."""
    with citations.collect() as run:
        SYSTEM(50e-9, 2e-18, 0.0, 300.0, 101325.0)
        dynamics.get_coulomb_kernel_gopalakrishnan2012(1.0, 0.5)
    assert {MODEL + ".optimized", MODEL, FIT} <= _observed(run)


def test_scalar_mass_overflow_on_fallback():
    """The reference self product wraps in int8 but fits in int16."""
    with citations.collect() as raw:
        wrapped = SYSTEM(2.0, np.int8(25), 0.0, 300.0, 101325.0)
    with citations.collect() as safe:
        widened = SYSTEM(2.0, np.int16(25), 0.0, 300.0, 101325.0)
    expected = SYSTEM(2.0, 25.0, 0.0, 300.0, 101325.0)
    np.testing.assert_array_equal(widened, expected)
    assert wrapped.item() != expected.item()
    assert not raw.cite().snapshots()
    assert MODEL + ".reference" in _observed(safe)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_reduced_mass_diagnostic(mode, diagnostics):
    """A late diagnostic cannot replace the neutral kernel's selection."""
    from particula.particles import ParticleData

    particle = ParticleData(
        masses=np.array([[[1e-160], [2e-160]]]),
        population=np.full((1, 2), 1e6),
        charge=np.zeros((1, 2)),
        density=np.array([1e-136]),
        volume=np.ones(1),
        distribution_type="discrete",
    )
    with citations.collect() as run:
        _strategy().kernel(particle, 300.0, 101325.0, algorithm_mode=mode)
    assert diagnostics == ["underflow"] * 2
    assert _observed(run) == _mixed_kernel("reference") - {CORRECTION}
