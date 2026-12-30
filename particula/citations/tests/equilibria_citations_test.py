"""Separate the organic balance, BAT property queries and scalar searches."""

from types import SimpleNamespace

import numpy as np
import pytest

from particula import citations
from particula.activity.water_activity import get_bat_phases_at_water_activity
from particula.equilibria import (
    Equilibria,
    LiquidVaporPartitioningStrategy,
    partitioning,
)


def _scopes(run):
    return set(run.cite().snapshots()[0].data()["observed"])


def _inputs():
    return (
        np.array([0.0, 5.0]),
        np.array([0.1, 6.0]),
        np.full(2, 200.0),
        np.full(2, 0.5),
        np.full(2, 1400.0),
    )


def test_balance_with_and_without_bat():
    """The same small seed gives the same answer with distinct uses."""
    args = _inputs()
    strategy = LiquidVaporPartitioningStrategy(0.0)
    baseline = strategy.solve(*args)
    with citations.collect() as solution:
        result = strategy.solve(*args)
    with citations.collect() as activity:
        properties = partitioning.get_properties_for_liquid_vapor_partitioning(
            0.0, *args[2:]
        )
    with citations.collect() as supplied:
        _, _, system, _ = partitioning.liquid_vapor_partitioning(
            *args[:3], *properties
        )

    # If x condenses, 6 - x = 5x / (0.1 + x) in µg/m³.
    x = (0.9 + np.sqrt(0.9**2 + 4 * 0.6)) / 2
    np.testing.assert_allclose(
        result.partition_coefficients * args[1], [0.1, x], rtol=1e-12
    )
    np.testing.assert_array_equal(
        result.partition_coefficients, baseline.partition_coefficients
    )
    np.testing.assert_array_equal(system[2], result.partition_coefficients)
    assert _scopes(supplied) == {
        "equilibria.partitioning",
        "equilibria.partitioning.balance",
        "equilibria.partitioning.brentq",
    }
    assert "activity.bat.coefficients" in _scopes(activity)
    assert all(scope.startswith("activity.") for scope in _scopes(activity))
    assert _scopes(solution) == _scopes(activity) | _scopes(supplied)
    works = supplied.cite().data()["works"]
    for key, category, priority in (
        ("Gorkowski2019BAT", "Process", "P1"),
        ("Gorkowski2019BATMatlab", "Implementation", "P2"),
        ("SciPyBrentq", "Implementation", "P3"),
    ):
        (use,) = works[key]["uses"]
        assert (use["category"], use["priority"]) == (category, priority)
        assert use["scope"].startswith("equilibria.")
    assert "SciPyBrentq" not in activity.cite().data()["works"]


@pytest.mark.parametrize("aw", [0.985, 0.993, 0.997])
def test_strategy_reuses_only_selected_bat_branches(aw):
    """The smooth allocation contributes only inside the overlap."""
    with citations.collect() as activity:
        get_bat_phases_at_water_activity(aw, 18.015 / 200, 0.25, 1072.0)
    with citations.collect() as solution:
        LiquidVaporPartitioningStrategy(aw).solve(
            *(np.array([v]) for v in (0.01, 1.0, 200.0, 0.25, 1072.0))
        )
    assert ("activity.alpha" in _scopes(solution)) == (aw == 0.993)
    assert {
        s for s in _scopes(solution) if s.startswith("activity.")
    } == _scopes(activity)
    assert "equilibria.partitioning" in _scopes(solution)
    assert "equilibria.partitioning" not in _scopes(activity)


@pytest.mark.parametrize(("dry", "fraction"), [(5.0, 0.0), (0.0, 1.0)])
def test_endpoints_skip_brent(dry, fraction):
    """An unused column may be undefined. Neither endpoint needs SciPy."""
    with citations.collect() as run:
        _, _, system, _ = partitioning.liquid_vapor_partitioning(
            np.array([dry]),
            np.array([1.0]),
            np.array([200.0]),
            np.array([[1.0, np.nan]]),
            np.array([[0.0, 1.0]]),
            np.array([[1.0, 0.0]]),
        )
    assert system[2][0] == fraction
    assert _scopes(run) == {
        "equilibria.partitioning",
        "equilibria.partitioning.balance",
    }
    assert "SciPyBrentq" not in run.cite().data()["works"]


def test_no_solution_credit_for_trials_or_failures(monkeypatch):
    """Discard BAT after invalid inputs and roots after a rejected balance."""
    args = _inputs()
    strategy = LiquidVaporPartitioningStrategy(0.0)
    properties = partitioning.get_properties_for_liquid_vapor_partitioning(
        0.0, *args[2:]
    )
    with citations.collect() as run:
        partitioning.liquid_vapor_obj_function(
            np.ones(2), *args[:2], *properties, args[2], error_only=False
        )
        strategy.solve(args[0], np.zeros(2), *args[2:])
        with pytest.raises(ValueError, match="guess length"):
            strategy.solve(*args, partition_coefficient_guess=np.ones(3))
        monkeypatch.setattr(partitioning, "brentq", lambda *a, **kw: 0.01)
        with pytest.raises(RuntimeError, match="mass balance"):
            strategy.solve(*args)
        with pytest.raises(RuntimeError, match="mass balance"):
            partitioning.liquid_vapor_partitioning(*args[:3], *properties)
    assert not run.cite().snapshots()


def test_configured_provider_is_an_opaque_boundary():
    """A provider's internal probes cannot attest to the native balance."""

    class Provider:
        water_index = 0
        mixture = SimpleNamespace(components=("water",))

        @property
        def solve_partitioning(self):
            get_bat_phases_at_water_activity(0.5, 0.09, 0.5, 1400.0)
            return self.bulk

        def bulk(self, **kwargs):
            get_bat_phases_at_water_activity(0.5, 0.09, 0.5, 1400.0)
            return SimpleNamespace(
                gas_concentrations=kwargs["inventories"],
                liquids=None,
                solid_liquid=None,
                relative_humidity=0.5,
                water_exchanged=0.0,
                vapor_residual=0.0,
            )

        def equilibrate_species(self, **kwargs):
            get_bat_phases_at_water_activity(0.5, 0.09, 0.5, 1400.0)
            return kwargs["species_inventory"]

        @property
        def apply_species_equilibrium(self):
            get_bat_phases_at_water_activity(0.5, 0.09, 0.5, 1400.0)
            return self.apply

        def apply(self, aerosol, layout):
            return self.equilibrate_species(species_inventory=layout)

    inventory = object()
    with citations.collect() as run:
        strategy = LiquidVaporPartitioningStrategy(activity_model=Provider())
        bulk = strategy.solve(
            inventories=np.ones(1),
            temperature=298.0,
            saturation_concentrations={"water": 2.0},
        )
        np.testing.assert_array_equal(bulk.partition_coefficients, [0.0])
        assert (
            strategy.solve(species_inventory=inventory, temperature=298.0)
            is inventory
        )
        state = SimpleNamespace()
        Equilibria(strategy, species_layout=inventory).execute(state, 1.0)
        assert state.equilibria_result is inventory
    assert not run.cite().snapshots()


def test_absent_species_keeps_coefficient_without_bat_credit():
    """Only a property query should count the absent first species' split."""
    args = (
        np.array([0.0, 0.01]),
        np.array([0.0, 1.0]),
        np.full(2, 200.0),
        np.array([0.25, 1.0]),
        np.full(2, 1072.0),
    )
    strategy = LiquidVaporPartitioningStrategy(0.993)
    baseline = strategy.solve(*args)
    with citations.collect() as solution:
        result = strategy.solve(*args)
    with citations.collect() as properties:
        partitioning.get_properties_for_liquid_vapor_partitioning(
            0.993, *args[2:]
        )
    with citations.collect() as occupied:
        get_bat_phases_at_water_activity(0.993, 18.015 / 200, 1.0, 1072.0)
    np.testing.assert_array_equal(
        result.partition_coefficients, baseline.partition_coefficients
    )
    assert result.partition_coefficients[0] == 1
    assert "activity.alpha" in _scopes(properties)
    assert "activity.alpha" not in _scopes(solution)
    assert {
        s for s in _scopes(solution) if s.startswith("activity.")
    } == _scopes(occupied)


def test_absent_volatile_coefficient_is_outside_balance_citations():
    """Changing only the probe coefficient leaves mass and uses unchanged."""
    strategy = LiquidVaporPartitioningStrategy(0.5)

    def solve(oxygen):
        with citations.collect() as run:
            result = strategy.solve(
                np.array([5.0, 0.0]),
                np.array([0.0, 10.0]),
                np.full(2, 200.0),
                np.array([oxygen, 1.0]),
                np.full(2, 1400.0),
            )
        return result, _scopes(run)

    probe, uses = solve(0.4)
    control, expected = solve(1.0)
    assert probe.partition_coefficients[0] != control.partition_coefficients[0]
    for name in ("alpha_phase", "beta_phase"):
        np.testing.assert_array_equal(
            getattr(probe, name).species_concentrations,
            getattr(control, name).species_concentrations,
        )
    assert uses == expected
    assert "activity.bat.fit.mid" not in uses


@pytest.mark.parametrize("second_mass", [0.0, 1.0])
def test_water_endpoint_requires_inventory(second_mass):
    """Only an occupied species uses the singular water ratio convention."""
    with citations.collect() as run:
        alpha, _, _, _ = partitioning.liquid_vapor_partitioning(
            np.zeros(2),
            np.array([1.0, second_mass]),
            np.full(2, 200.0),
            np.ones((2, 2)),
            np.array([[0.0, 0.0], [1.0, 0.0]]),
            np.array([[1.0, 0.0], [1.0, 0.0]]),
        )
    assert alpha[3] == 0.0
    assert ("equilibria.partitioning.water_limit" in _scopes(run)) == (
        second_mass > 0
    )
