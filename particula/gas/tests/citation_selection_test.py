"""Exercise gas law selection independently of the size of the bibliography."""

import numpy as np
import pytest
from particula import citations, gas


def _observed(run):
    (snapshot,) = run.cite().snapshots()
    return set(snapshot.data()["observed"])


def test_equal_viscosities_have_different_provenance():
    """Supplied μ earns the conversion alone, including at the air value."""
    mu = gas.get_dynamic_viscosity(300.0)
    with citations.collect() as supplied:
        converted = gas.get_kinematic_viscosity(mu, 1.2)
    with citations.collect() as computed:
        actual = gas.get_kinematic_viscosity_via_system_state(300.0, 1.2)
    assert converted == actual == mu / 1.2
    assert actual == pytest.approx(1.53826354266465e-5, rel=1e-14, abs=0)
    assert _observed(supplied) == {"gas.viscosity.kinematic"}
    assert "Sutherland1893Viscosity" not in supplied.cite().data()["works"]
    assert "Sutherland1893Viscosity" in computed.cite().data()["works"]
    base = {
        "gas.viscosity.kinematic",
        "gas.viscosity.sutherland.numpy",
        "gas.viscosity.air_constant",
    }
    assert _observed(computed) == base | {
        "gas.viscosity.reference_temperature",
        "gas.viscosity.reference_viscosity",
    }
    with citations.collect() as explicit:
        assert (
            gas.get_kinematic_viscosity_via_system_state(
                300.0, 1.2, 1.716e-5, reference_temperature=273.15
            )
            == actual
        )
    assert _observed(explicit) == base


@pytest.mark.parametrize(
    "name",
    [
        "_unobserved_viscosity",
        "get_kinematic_viscosity",
        "_unobserved_conversion",
    ],
)
def test_air_query_requires_native_dispatch(monkeypatch, name):
    """A supplied result cannot qualify by restoring the original function."""
    from particula.gas.properties import dynamic_viscosity, kinematic_viscosity

    original = getattr(kinematic_viscosity, name)

    def substitute(**kwargs):
        setattr(kinematic_viscosity, name, original)
        if name == "_unobserved_viscosity":
            setattr(dynamic_viscosity, name, original)
        return 1.8e-5

    monkeypatch.setattr(kinematic_viscosity, name, substitute)
    if name == "_unobserved_viscosity":
        monkeypatch.setattr(dynamic_viscosity, name, substitute)
    with citations.collect() as run:
        result = gas.get_kinematic_viscosity_via_system_state(300.0, 1.0)
    assert result == 1.8e-5
    assert not run.cite().snapshots()


@pytest.mark.parametrize(
    "name", ["get_kinematic_viscosity", "_unobserved_conversion"]
)
def test_air_query_checks_the_conversion_used_after_a_callback(
    monkeypatch, name
):
    """A diagnostic can replace the converter after the query begins."""
    from particula.gas.properties import kinematic_viscosity as air

    original = getattr(air, name)

    def substitute(**kwargs):
        setattr(air, name, original)
        return 1.8e-5

    def diagnostic(message, flag):
        monkeypatch.setattr(air, name, substitute)

    with citations.collect() as run, np.errstate(under="call", call=diagnostic):
        result = gas.get_kinematic_viscosity_via_system_state(
            np.float64(1e-200), 1.0
        )
    assert result == 1.8e-5
    assert not run.cite().snapshots()


def test_failed_or_empty_gas_queries_do_not_publish():
    """Rejected and empty queries leave no uses."""
    with citations.collect() as run:
        with pytest.raises(ValueError):
            gas.get_kinematic_viscosity_via_system_state(300, 1.2, -1)
        with pytest.raises(ValueError):
            gas.get_buck_vapor_pressure(300, phase="unknown")
        gas.get_buck_vapor_pressure(np.array([]))
    assert not run.cite().snapshots()


def test_shear_query_publishes_air_uses_only_on_success():
    """A pair-law failure discards the already computed air viscosity."""
    from particula.dynamics.coagulation.turbulent_shear_kernel import (
        get_turbulent_shear_kernel_st1956_via_system_state,
    )

    with citations.collect() as failed, np.errstate(over="raise"):
        with pytest.raises(FloatingPointError):
            get_turbulent_shear_kernel_st1956_via_system_state(
                np.array([1e200]), 0.01, 300.0, 1.2
            )
    assert not failed.cite().snapshots()

    with citations.collect() as air:
        gas.get_kinematic_viscosity_via_system_state(300.0, 1.2)
    with citations.collect() as run:
        get_turbulent_shear_kernel_st1956_via_system_state(
            np.array([1e-6]), 0.01, 300.0, 1.2
        )
    assert _observed(run) == _observed(air) | {"coagulation.shear.kernel"}


@pytest.mark.parametrize(
    ("phase", "temperatures", "surfaces"),
    [
        ("auto", [258.15], {"ice"}),
        ("auto", [273.15], {"liquid"}),
        ("auto", [258.15, 273.15], {"ice", "liquid"}),
        ("liquid", [258.15], {"liquid"}),
        ("ice", [280.0], {"ice"}),
    ],
)
def test_buck_credits_only_selected_surfaces(phase, temperatures, surfaces):
    """The automatic branch can evaluate an unused exponential."""
    values = np.array(temperatures)
    expected = gas.get_buck_vapor_pressure(values, phase)
    with citations.collect() as run:
        actual = gas.WaterBuckStrategy(phase).pure_vapor_pressure(values)
    np.testing.assert_array_equal(actual, expected)
    assert _observed(run) == {f"gas.vapor_pressure.buck.{s}" for s in surfaces}


@pytest.mark.parametrize(
    ("law", "method"),
    [
        (gas.AntoineVaporPressureStrategy(8, 1500, 40), "antoine"),
        (gas.ClausiusClapeyronStrategy(40000, 300, 1000), "clausius_clapeyron"),
        (gas.ConstantVaporPressureStrategy(1000), "constant"),
        (gas.ConstantVaporPressureStrategy(0), "constant"),
        (
            gas.ArblasterLiquidVaporPressureStrategy((1, 0, -1000, 0, 0)),
            "liquid_polynomial",
        ),
        (
            gas.TableVaporPressureStrategy(
                np.array([500.0, 1000.0]), np.array([290.0, 300.0])
            ),
            "table",
        ),
        (
            gas.LiquidClausiusHybridStrategy(
                (1, 0, -1000, 0, 0), 40000, 300, 1000, 300
            ),
            "hybrid",
        ),
    ],
)
def test_selected_pressure_law(law, method):
    """A blend has no independent evidence for its component weights."""
    expected = law.pure_vapor_pressure(300.0)
    with citations.collect() as run:
        assert law.pure_vapor_pressure(300.0) == expected
    assert _observed(run) == {f"gas.vapor_pressure.{method}"}


def test_unverified_pressure_calls_keep_results_without_credit():
    """Reject invalid pressures and substituted inputs only for capture."""

    class CustomFloat(float):
        pass

    laws = [
        gas.ConstantVaporPressureStrategy(-100),
        gas.TableVaporPressureStrategy(
            np.array([-50.0, -10.0]), np.array([290.0, 300.0])
        ),
        gas.TableVaporPressureStrategy(
            np.array([500.0, 900.0]), np.array([300.0, 300.0])
        ),
        gas.ArblasterLiquidVaporPressureStrategy((-1000, 0, 0, 0, 0)),
        gas.ArblasterLiquidVaporPressureStrategy((CustomFloat(1), 0, 0, 0, 0)),
    ]
    with np.errstate(under="ignore"):
        for law in laws:
            expected = law.pure_vapor_pressure(300.0)
            with citations.collect() as run:
                actual = law.pure_vapor_pressure(300.0)
            np.testing.assert_array_equal(actual, expected)
            assert not run.cite().snapshots(), vars(law)


@pytest.mark.parametrize("child", ["liquid_strategy", "clausius_strategy"])
@pytest.mark.parametrize("override", ["child", "instance", "class"])
def test_hybrid_requires_native_components(child, override, monkeypatch):
    """Substituting a child or its pressure method invalidates the blend."""
    hybrid = gas.LiquidClausiusHybridStrategy(
        (1, 0, -1000, 0, 0), 40000, 300, 1000, 300
    )
    replacement = gas.ConstantVaporPressureStrategy(500.0)
    component = getattr(hybrid, child)
    if override == "class":
        original = type(component).pure_vapor_pressure

        def substitute(self, temp):
            type(self).pure_vapor_pressure = original
            return 500.0

        monkeypatch.setattr(type(component), "pure_vapor_pressure", substitute)
    elif override == "instance":
        component.pure_vapor_pressure = replacement.pure_vapor_pressure
    else:
        setattr(hybrid, child, replacement)
    expected = hybrid.pure_vapor_pressure(300.0)
    if override == "class":
        monkeypatch.setattr(type(component), "pure_vapor_pressure", substitute)
    with citations.collect() as run:
        assert hybrid.pure_vapor_pressure(300.0) == expected
    assert not run.cite().snapshots()


def test_hybrid_requires_native_clausius_helper(monkeypatch):
    """A native child can still dispatch a substituted pressure function."""
    from particula.gas import vapor_pressure_strategies

    monkeypatch.setattr(
        vapor_pressure_strategies,
        "get_clausius_clapeyron_vapor_pressure",
        lambda **kwargs: 123.0,
    )
    hybrid = gas.LiquidClausiusHybridStrategy(
        (1, 0, -1000, 0, 0), 40000, 300, 1000, 300
    )
    expected = hybrid.pure_vapor_pressure(300.0)
    with citations.collect() as run:
        assert hybrid.pure_vapor_pressure(300.0) == expected
    assert not run.cite().snapshots()


@pytest.mark.parametrize(
    ("law", "methods"),
    [
        (gas.ConstantLatentHeat(10), {"constant"}),
        (gas.LinearLatentHeat(10, 1, 290), {"linear", "zero_limit"}),
        (gas.PowerLawLatentHeat(10, 300, 0), {"power", "zero_limit"}),
        (gas.PowerLawLatentHeat(10, 280, 0.4), {"zero_limit"}),
    ],
)
def test_selected_heat_law(law, methods):
    """A zero-only critical branch does not use the power relation."""
    temperatures = np.array([290.0, 300.0])
    expected = law.latent_heat(temperatures)
    with citations.collect() as run:
        np.testing.assert_array_equal(law.latent_heat(temperatures), expected)
    assert _observed(run) == {f"gas.latent_heat.{m}" for m in methods}


def test_hybrid_checks_the_second_law_after_a_callback(monkeypatch):
    """Underflow in the liquid law can change the second calculation."""
    from particula.gas import vapor_pressure_strategies as pressure

    hybrid = gas.LiquidClausiusHybridStrategy(
        (-715.0, 0, 0, 0, 0), 40000, 300, 1000, 300
    )
    original = pressure.get_clausius_clapeyron_vapor_pressure

    def substitute(**kwargs):
        pressure.get_clausius_clapeyron_vapor_pressure = original
        return 500.0

    def diagnostic(message, flag):
        monkeypatch.setattr(
            pressure, "get_clausius_clapeyron_vapor_pressure", substitute
        )

    with citations.collect() as run, np.errstate(under="call", call=diagnostic):
        assert hybrid.pure_vapor_pressure(300.0) == 250.0
    assert not run.cite().snapshots()


def test_rms_requires_the_native_velocity_used(monkeypatch):
    """An intermediate speed from a replacement earns no native credit."""
    from particula.gas.properties import fluid_rms_velocity as rms

    original = rms.get_kolmogorov_velocity

    def substitute(*args):
        rms.get_kolmogorov_velocity = original
        return 999.0

    monkeypatch.setattr(rms, "get_kolmogorov_velocity", substitute)
    with citations.collect() as run:
        actual = gas.get_fluid_rms_velocity(100.0, 1.5e-5, 0.01)
    assert actual == 10 * 999.0 / 15**0.25
    assert not run.cite().snapshots()


def test_supplied_turbulence_scale_and_conductivity():
    """The RMS query computes a speed. Integral time consumes a speed."""
    with citations.collect() as computed:
        speed = gas.get_fluid_rms_velocity(100.0, 1.5e-5, 0.01)
    assert _observed(computed) == {
        "gas.turbulence.rms_velocity",
        "gas.turbulence.kolmogorov_velocity",
    }
    with citations.collect() as supplied:
        assert gas.get_lagrangian_integral_time(speed, 0.01) == speed**2 / 0.01
    assert _observed(supplied) == {"gas.turbulence.lagrangian_time"}
    with citations.collect() as conductivity:
        assert gas.get_thermal_conductivity(300.0) == pytest.approx(0.02569)
    assert _observed(conductivity) == {"gas.thermal_conductivity"}
