"""Separate direct deposition and dilution evidence from unobserved updates."""

import warnings

import numpy as np
import pytest
from particula import citations, dynamics
from particula.dynamics import dilution
from particula.dynamics.properties import wall_loss_coefficient as wall
from particula.dynamics.tests.dilution_test import _make_aerosol
from particula.dynamics.tests.statistical_loss_test import (
    _population,
    _wall_strategies,
)
from particula.dynamics.wall_loss import CoupledRectangularWallLossStrategy
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
)


def _observed(run):
    return set(run.cite().snapshots()[0].data()["observed"])


def test_same_loss_rate_selects_only_the_evaluated_model():
    """Use projected area over volume to match three first-order rates."""
    number = 1e6
    speed = 1e-4
    with citations.collect() as sphere:
        spherical = dynamics.get_spherical_wall_loss_coefficient(
            0.0, 5e-6, speed, 0.75
        )
    with citations.collect() as box:
        rectangular = dynamics.get_rectangle_wall_loss_coefficient(
            0.0, 5e-6, speed, (1.5, 2.0, 1.0)
        )
    with citations.collect() as air:
        frequency = dynamics.get_volume_dilution_coefficient(3.0, 3e-4)
        rate = dynamics.get_dilution_rate(frequency, number)
    np.testing.assert_allclose(
        [-spherical * number, -rectangular * number, rate], -100.0, rtol=1e-14
    )
    assert _observed(sphere) == {"wall.spherical"}
    assert _observed(box) == {"wall.rectangular"}
    assert _observed(air) == {"dilution.exchange", "dilution.rate"}
    for run in (sphere, box):
        assert "Crump1981Deposition" in run.cite().data()["works"]
        assert "Persily1988AirExchange" not in run.cite().data()["works"]
    assert "Crump1982Vessels" in sphere.cite().data()["works"]
    assert "Crump1982Vessels" not in box.cite().data()["works"]
    assert "Persily1988AirExchange" in air.cite().data()["works"]
    assert "Crump1981Deposition" not in air.cite().data()["works"]


def test_supplied_constants_do_not_identify_their_source():
    """The cylinder accepts transport and decay accepts a frequency."""
    with citations.collect() as cylinder:
        wall.get_cylindrical_wall_loss_coefficient(0.1, 2e-9, 0.0, 1.0, 2.0)
    with citations.collect() as decay:
        result = dilution.get_dilution_step(0.1, np.array([2.0, 3.0]), 10.0)
    np.testing.assert_array_equal(result, np.array([2.0, 3.0]) * np.exp(-1.0))
    assert _observed(cylinder) == {"wall.cylindrical"}
    assert _observed(decay) == {"dilution.decay"}


@pytest.mark.parametrize(
    "query, geometry, scope",
    [
        (dynamics.get_spherical_wall_loss_rate, 0.5, "wall.spherical"),
        (
            dynamics.get_rectangle_wall_loss_rate,
            (1.0, 2.0, 3.0),
            "wall.rectangular",
        ),
    ],
)
def test_system_rate_reuses_contributing_transport(query, geometry, scope):
    """Both terms use gas and slip, only diffusion uses computed mobility."""
    args = (np.array([1e-7, 3e-7]), 1000.0, 1e6, 298.0, 101325.0, geometry)
    expected = query(0.01, *args)
    with citations.collect() as mixed:
        actual = query(0.01, *args)
    np.testing.assert_array_equal(actual, expected)
    assert {
        scope,
        "gas.viscosity.sutherland.numpy",
        "gas.mean_free_path.numpy",
        "particle.transport.slip.numpy",
        "particle.transport.knudsen.numpy",
        "particle.transport.mobility.numpy",
    } <= _observed(mixed)
    assert "Davies1945Resistance" in mixed.cite().data()["works"]
    with citations.collect() as settling:
        query(0.0, *args)
    assert scope in _observed(settling)
    assert "particle.transport.mobility.numpy" not in _observed(settling)


def test_failed_or_opaque_calls_cannot_publish_intermediate_credit(monkeypatch):
    """Discard an evaluated coefficient if multiplication fails downstream."""
    with citations.collect() as run:
        with pytest.raises(ValueError):
            dynamics.get_spherical_wall_loss_rate(
                0.1,
                np.array([1e-7, 2e-7]),
                1000.0,
                np.ones(3),
                298.0,
                101325.0,
                0.5,
            )
        with pytest.raises(ValueError):
            dilution.get_dilution_step(0.1, 2.0, -1.0)
        dilution.get_dilution_rate(0.1, np.empty(0))
        wall.get_spherical_wall_loss_coefficient(0.0, 1.0, np.nan, 1.0)
        # The spherical settling-only term uses the supplied sign.
        wall.get_spherical_wall_loss_coefficient(0.0, 1.0, -1e-4, 1.0)
        wall.get_rectangle_wall_loss_coefficient(
            0.1, 1.0, 0.0, (-1.0, 1.0, 1.0)
        )
        monkeypatch.setattr(
            wall,
            "get_diffusion_coefficient_via_system_state",
            lambda **kwargs: 2e-9,
        )
        wall.get_spherical_wall_loss_coefficient_via_system_state(
            0.01, 1e-7, 1000.0, 298.0, 101325.0, 0.5
        )
        wall.get_rectangle_wall_loss_coefficient_via_system_state(
            0.01, 1e-7, 1000.0, 298.0, 101325.0, (1.0, 2.0, 3.0)
        )
    assert not run.cite().snapshots()


def test_preflight_and_electric_models_do_not_claim_standalone_queries():
    """Avoid incidental credit from staged decay or a neutral baseline."""
    coupled = CoupledRectangularWallLossStrategy(
        0.1, (1.0, 2.0, 3.0), field_axis="x", wall_electric_field=100.0
    )
    aerosol = _make_aerosol()
    with citations.collect() as run:
        dynamics.DilutionStrategy(0.1).rate(aerosol)
        dynamics.DilutionStrategy(0.1).step(aerosol, 1.0)
        coupled.compute_coefficient_from_arrays(
            np.array([1e-7]),
            np.array([1000.0]),
            np.array([1.0]),
            298.0,
            101325.0,
        )
        dynamics.get_charged_wall_loss_rate(
            0.1,
            np.array([1e-7]),
            np.array([1000.0]),
            1e6,
            np.array([1.0]),
            298.0,
            101325.0,
            "spherical",
            chamber_radius=0.5,
        )
    assert not run.cite().snapshots()


@pytest.mark.parametrize(
    "geometry, dimensions",
    [
        ("spherical", {"chamber_radius": 0.5}),
        ("rectangular", {"chamber_dimensions": (1.0, 0.5, 0.8)}),
    ],
)
def test_image_warning_does_not_credit_nested_transport(geometry, dimensions):
    """The thermal diagnostic leaves the rate and citation boundary intact."""
    args = (1e-3, 2e-9 * np.cbrt(2.0), 1000.0, 1e6, 2.0, 298.15, 101325.0)
    with pytest.warns(RuntimeWarning, match="image.*thermal flux"):
        plain = dynamics.get_charged_wall_loss_rate(
            *args, geometry, **dimensions
        )
    with citations.collect() as run:
        with pytest.warns(RuntimeWarning, match="image.*thermal flux"):
            captured = dynamics.get_charged_wall_loss_rate(
                *args, geometry, **dimensions
            )
    assert np.isfinite(plain) and plain < 0
    assert captured == plain
    assert not run.cite().snapshots()


def test_image_warning_handler_cannot_supply_model_evidence(monkeypatch):
    """Deliver the warning without crediting queries made by its handler."""
    calls = []

    def diagnostic(message, category, *args, **kwargs):
        assert category is RuntimeWarning and "thermal flux" in str(message)
        calls.append(dynamics.get_dilution_rate(0.125, 2.0))
        dynamics.get_spherical_wall_loss_coefficient(0.01, 5e-6, 0.0, 0.5)

    with citations.collect() as run, warnings.catch_warnings():
        warnings.simplefilter("always", RuntimeWarning)
        monkeypatch.setattr(warnings, "showwarning", diagnostic)
        dynamics.get_charged_wall_loss_rate(
            1e-3,
            2e-9 * np.cbrt(2.0),
            1000.0,
            1e6,
            2.0,
            298.15,
            101325.0,
            "rectangular",
            chamber_dimensions=(1.0, 0.5, 0.8),
        )
    assert calls == [-0.25]
    assert not run.cite().snapshots()


def test_image_mass_underflow_callback_preserves_outer_evidence():
    """Only the diagnostic particle mass underflows in this array probe."""
    calls = []

    def diagnostic(error, flag):
        calls.append(dynamics.get_dilution_rate(0.125, 2.0))

    args = (
        1e-3,
        np.array([2e-9 * np.cbrt(2.0)]),
        1e-290,
        1e6,
        np.array([2.0]),
        298.15,
        101325.0,
        "rectangular",
    )
    with np.errstate(under="call", call=diagnostic):
        expected = dynamics.get_charged_wall_loss_rate(
            *args, chamber_dimensions=(1.0, 0.5, 0.8)
        )
        expected_calls = calls.copy()
        calls.clear()
        with citations.collect() as run:
            dilution.get_volume_dilution_coefficient(1.0, 0.1)
            actual = dynamics.get_charged_wall_loss_rate(
                *args, chamber_dimensions=(1.0, 0.5, 0.8)
            )
    assert calls == expected_calls and calls
    np.testing.assert_array_equal(actual, expected)
    assert _observed(run) == {"dilution.exchange"}


@pytest.mark.parametrize(
    "query, dimensions, scope",
    [
        (
            wall.get_rectangle_wall_loss_coefficient,
            ((1.0, 2.0, 3.0),),
            "wall.rectangular",
        ),
        (
            wall.get_cylindrical_wall_loss_coefficient,
            (1.0, 2.0),
            "wall.cylindrical",
        ),
    ],
)
def test_opposing_caps_exchange_roles_when_drift_reverses(
    query, dimensions, scope
):
    """Both end caps absorb, so the summed loss uses the speed magnitude."""
    positive = query(0.01, 5e-6, 1e-4, *dimensions)
    with citations.collect() as reverse:
        assert query(0.01, 5e-6, -1e-4, *dimensions) == positive
    assert _observed(reverse) == {scope}

    # NumPy cannot represent abs(-128) as int8. Keep the numerical
    # result unchanged, but withhold evidence for an invalid magnitude.
    extreme = np.array([-128], dtype=np.int8)
    expected = query(0.0, 5e-6, extreme, *dimensions)
    with citations.collect() as overflow:
        result = query(0.0, 5e-6, extreme, *dimensions)
    np.testing.assert_array_equal(result, expected)
    assert not overflow.cite().snapshots()


def test_statistical_dispatch_does_not_publish_direct_query_evidence():
    """Wet cohort rates can call the same geometry helpers internally."""
    aerosol = _build_test_aerosol(_population())
    with citations.collect() as run:
        for strategy in _wall_strategies():
            dynamics.WallLoss(strategy).rate(aerosol)
        dynamics.Dilution(dynamics.DilutionStrategy(0.1)).rate(aerosol)
    assert not run.cite().snapshots()


def test_only_representable_transport_contributes():
    """A finite coefficient can survive a vanished gas path or mixing term."""
    with citations.collect() as short_path:
        result = wall.get_spherical_wall_loss_coefficient_via_system_state(
            0.01, 1e-7, 1000.0, 1e-20, 1e308, 0.5
        )
    assert np.isfinite(result)
    assert "wall.spherical" in _observed(short_path)
    assert not {
        "gas.mean_free_path.numpy",
        "gas.mean_free_path.air_molar_mass",
    } & _observed(short_path)
    with citations.collect() as no_mixing:
        wall.get_rectangle_wall_loss_coefficient_via_system_state(
            5e-324, 1e-7, 1000.0, 298.0, 101325.0, (1.0, 2.0, 3.0)
        )
    assert "wall.rectangular" in _observed(no_mixing)
    assert "particle.transport.mobility.numpy" not in _observed(no_mixing)


def test_replaced_transport_withholds_chain(monkeypatch):
    """A substitute can call unrelated methods while producing a number."""
    from particula.particles.properties import diffusion_coefficient

    def replacement(**kwargs):
        return dilution.get_dilution_rate(0.0, 1.0)

    monkeypatch.setattr(
        diffusion_coefficient, "get_diffusion_coefficient", replacement
    )
    with citations.collect() as run:
        dynamics.get_spherical_wall_loss_rate(
            0.01, 1e-7, 1000.0, 1e6, 298.0, 101325.0, 0.5
        )
    assert not run.cite().snapshots()


def test_citation_probe_preserves_mixing_overflow_warning():
    """Only the original geometry calculation should signal overflow."""
    args = (1e308, 1e-14, 1000.0, 298.0, 101325.0, (1.0, 2.0, 3.0))
    query = wall.get_rectangle_wall_loss_coefficient_via_system_state
    with np.errstate(over="warn"):
        with pytest.warns(RuntimeWarning, match="overflow") as plain:
            expected = query(*args)
        with citations.collect() as run:
            with pytest.warns(RuntimeWarning, match="overflow") as collected:
                result = query(*args)
    assert result == expected
    assert len(collected) == len(plain) == 1
    assert collected[0].filename == plain[0].filename
    assert not run.cite().snapshots()


@pytest.mark.parametrize(
    "query, geometry, scope",
    [
        (dynamics.get_spherical_wall_loss_rate, 0.5, "wall.spherical"),
        (
            dynamics.get_rectangle_wall_loss_rate,
            (1.0, 2.0, 3.0),
            "wall.rectangular",
        ),
    ],
)
@pytest.mark.parametrize("underflow", ["settling", "rate"])
def test_wall_diagnostics_are_not_model_observations(
    query, geometry, scope, underflow
):
    """Floating-point callbacks still run but supply no loss evidence."""
    calls = []

    def diagnostic(error, flag):
        calls.append(dilution.get_dilution_rate(0.1, 1.0))

    density = np.array([1e-315 if underflow == "settling" else 1000.0])
    number = np.array([1e-320 if underflow == "rate" else 1e6])
    args = (0.01, np.array([1e-7]), density, number, 298.0, 101325.0, geometry)
    with np.errstate(under="call", call=diagnostic):
        expected = query(*args)
        expected_calls = calls.copy()
        calls.clear()
        with citations.collect() as run:
            dilution.get_volume_dilution_coefficient(1.0, 0.1)
            actual = query(*args)
    assert calls == expected_calls and calls
    np.testing.assert_array_equal(actual, expected)
    assert {scope, "dilution.exchange"} <= _observed(run)
    assert "dilution.rate" not in _observed(run)
