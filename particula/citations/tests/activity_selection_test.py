"""Distinguish activity models and their contributing parameterizations."""

import numpy as np
import pytest

from particula import citations
from particula.activity import (
    get_activity_phase_separation_indices,
    get_bat_activity_coefficients,
    get_blended_bat_excess_gibbs_energy_and_derivative,
    get_gibbs_free_energy_of_mixing,
    get_organic_water_miscibility_threshold,
)
from particula.activity.water_activity import (
    get_bat_biphasic_water_activity,
    get_bat_phases_at_water_activity,
)
from particula.execution._bat_table import _binary_activity_table
from particula.particles.activity_strategies import (
    ActivityBAT,
    ActivityIdealMass,
    ActivityIdealMolar,
    ActivityIdealVolume,
    ActivityKappaParameter,
)


def _scopes(run):
    return set(run.cite().snapshots()[0].data()["observed"])


@pytest.mark.parametrize(
    ("oc", "regions"),
    [(0.1, {"low", "mid"}), (0.4, {"mid", "high"}), (1.0, {"high"})],
)
def test_binary_activity_selection(oc, regions):
    """Compare the same equimolar binary with and without excess energy."""
    masses = np.array([0.01801528, 0.2])
    bat = ActivityBAT(0.2, oc, 1300.0)
    reference = bat.activity(masses)
    with citations.collect() as binary:
        result = bat.activity(masses)
    with citations.collect() as ideal:
        fractions = ActivityIdealMolar(masses).activity(masses)
    np.testing.assert_array_equal(result, reference)
    np.testing.assert_array_equal(fractions, [0.5, 0.5])
    assert not np.allclose(result, fractions)
    uses = binary.cite().data()["works"]["Gorkowski2019BAT"]["uses"]
    assert any(u["category"] == "Theory" for u in uses)
    assert {
        u["scope"]
        for u in uses
        if u["category"] == "Parameterization"
        and u["scope"].startswith("activity.bat.fit.")
    } == {"activity.bat.fit." + name for name in regions}
    assert ("activity.bat.blend" in _scopes(binary)) == (oc < 1.0)
    assert "activity.screen" not in _scopes(binary)
    assert _scopes(ideal) == {"activity.ideal.molar"}
    assert "IUPACIdealMixture" in ideal.cite().data()["works"]
    assert "Gorkowski2019BAT" not in ideal.cite().data()["works"]
    assert "Petters2007Kappa" not in binary.cite().data()["works"]


def test_kappa_water_and_dry_control():
    """Only wet mixtures use the water volume ratio."""
    strategy = ActivityKappaParameter(
        kappa=np.array([0.1, 0.0, 0.4]),
        density=np.array([1000.0, 1000.0, 2000.0]),
        molar_mass=np.array([0.1, 0.018, 0.2]),
        water_index=1,
    )
    with citations.collect() as wet:
        result = strategy.activity(np.array([1.0, 2.0, 2.0]))
    assert result[1] == pytest.approx(1 / (1 + (0.1 + 0.4) / 2))
    assert _scopes(wet) == {"activity.kappa", "activity.kappa.solute"}
    assert "Petters2007Kappa" in wet.cite().data()["works"]
    assert "Gorkowski2019BAT" not in wet.cite().data()["works"]
    with citations.collect() as dry:
        strategy.activity(np.array([1.0, 0.0, 2.0]))
    assert _scopes(dry) == {"activity.kappa.dry", "activity.kappa.solute"}
    assert "Petters2007Kappa" not in dry.cite().data()["works"]


def test_empty_slots_do_not_add_dry_or_solute_uses():
    """Only the occupied pure water row contributes."""
    strategy = ActivityKappaParameter(
        kappa=np.array([0.0, 0.4]),
        density=np.array([1000.0, 1300.0]),
        molar_mass=np.array([0.018, 0.2]),
    )
    with citations.collect() as run:
        strategy.activity(np.array([[0.0, 0.0], [1.0, 0.0]]))
    assert _scopes(run) == {"activity.kappa"}
    with citations.collect() as empty:
        strategy.activity(np.zeros(2))
    assert not empty.cite().data()["works"]


def test_supplied_curves_and_energy_do_not_select_fits():
    """A sampled plateau can flag a curve without establishing coexistence."""
    with citations.collect() as supplied:
        flags = get_activity_phase_separation_indices(
            np.array([0.1, 0.2, 0.2, 0.3])
        )
        _, total = get_gibbs_free_energy_of_mixing(
            np.array([0.5]), np.array([0.1])
        )
    assert flags["phase_sep_curve"] == 1
    np.testing.assert_allclose(total, [0.1 - np.log(2)])
    assert _scopes(supplied) == {"activity.screen", "activity.gibbs"}


def test_only_overlap_uses_alpha_transfer():
    """A discarded sigmoid outside the overlap must not be cited."""
    args = (18.015 / 200, 0.25, 1072.0)
    with citations.collect() as overlap:
        _, _, q = get_bat_phases_at_water_activity(0.993, *args)
    assert 0 < q < 1
    assert "activity.alpha" in _scopes(overlap)
    with citations.collect() as endpoints:
        get_bat_phases_at_water_activity(np.array([0.0, 1.0]), *args)
    assert "activity.alpha" not in _scopes(endpoints)
    assert "activity.screen" in _scopes(endpoints)


def test_rejected_and_empty_queries_do_not_contribute():
    """Discard intermediate BAT evaluations if inversion fails."""
    with citations.collect() as run:
        bat = ActivityBAT(0.2, 0.4, 1300.0)
        bat.activity(np.zeros(2))
        ActivityIdealMolar(np.ones(2)).activity(np.zeros(2))
        _binary_activity_table(bat)
        with pytest.raises(ValueError):
            bat.partial_pressure(-1.0, np.ones(2))
        with pytest.raises(ValueError, match="Cannot bracket"):
            get_bat_phases_at_water_activity(0.5, 18.015 / 1200, 0.35, 700.0)
    assert not run.cite().data()["works"]


def test_pending_conventions_are_distinct_from_mole_fractions():
    """Mass and volume conventions have no verified ideal molar source."""
    with citations.collect() as run:
        ActivityIdealMass().activity(np.ones(2))
        ActivityIdealVolume(np.ones(2)).activity(np.ones(2))
    assert _scopes(run) == {"activity.ideal.mass", "activity.ideal.volume"}
    assert "IUPACIdealMixture" not in run.cite().data()["works"]


def test_out_of_domain_compositions_preserve_results_without_credit():
    """Finite extrapolations do not establish a physical composition."""
    bat = get_bat_activity_coefficients(0.09, 1.1, 0.4, 1300.0)
    with citations.collect() as run:
        result = get_bat_activity_coefficients(0.09, 1.1, 0.4, 1300.0)
        get_blended_bat_excess_gibbs_energy_and_derivative(
            molar_mass_ratio=0.09,
            organic_mole_fraction=np.array([0.1, 1.1]),
            oxygen2carbon=0.4,
            density=1300.0,
        )
        get_gibbs_free_energy_of_mixing(np.array([-0.1]), np.array([0.2]))
        assert ActivityIdealMolar(0.01801528).activity(0.0) == 1.0
    np.testing.assert_array_equal(result, bat)
    assert not run.cite().data()["works"]


def test_crossover_estimates_density_but_direct_bat_uses_supplied_density():
    """Keep estimated organic density distinct from the fixed water density."""
    with citations.collect() as crossover:
        get_bat_biphasic_water_activity(0.3, 0.0, 0.09)
    with citations.collect() as direct:
        get_bat_activity_coefficients(0.09, 0.5, 0.3, 1300.0)
    assert "activity.crossover.density" in _scopes(crossover)
    assert "activity.crossover.density" not in _scopes(direct)


def test_threshold_requires_a_positive_mass_ratio_for_credit():
    """The empirical boundary has no physical meaning for nonpositive ratios."""
    ratios = np.array([0.09, -1.0])
    expected = get_organic_water_miscibility_threshold(ratios)
    with citations.collect() as invalid:
        get_organic_water_miscibility_threshold(0.0)
        actual = get_organic_water_miscibility_threshold(ratios)
    np.testing.assert_array_equal(actual, expected)
    assert not invalid.cite().data()["works"]
    with citations.collect() as valid:
        get_organic_water_miscibility_threshold(molar_mass_ratio=0.09)
    assert _scopes(valid) == {"activity.bat.threshold"}


def test_underflow_does_not_confuse_solute_mass_volume_and_mole_fraction():
    """A retained mole fraction can survive a zero computed solute volume."""
    tiny = np.nextafter(0.0, 1.0)
    density = np.array([1000.0, 1300.0])
    with citations.collect() as ideal:
        for strategy in (
            ActivityIdealMolar(np.array([3.0, 4.0])),
            ActivityIdealVolume(density),
        ):
            np.testing.assert_array_equal(
                strategy.activity(np.array([tiny, tiny])), [0.0, 0.0]
            )
    assert not ideal.cite().data()["works"]

    kappa = ActivityKappaParameter(
        kappa=np.array([0.0, 0.4]),
        density=density,
        molar_mass=np.array([0.018, 0.2]),
    )
    with citations.collect() as dry:
        result = kappa.activity(np.array([0.0, tiny]))
    np.testing.assert_array_equal(result, [0.0, 1.0])
    assert _scopes(dry) == {"activity.kappa.dry", "activity.kappa.solute"}


@pytest.mark.parametrize("water_index", [0, 1])
def test_kappa_capture_uses_broadcast_mass_lanes(water_index):
    """A singleton input column represents both water and solute masses."""
    strategy = ActivityKappaParameter(
        kappa=np.array([0.0, 0.4]),
        density=np.array([1000.0, 1300.0]),
        molar_mass=np.array([0.018, 0.2]),
        water_index=water_index,
    )
    tiny = np.nextafter(0.0, 1.0)
    for mass in (np.array([tiny]), np.array([[0.0], [1.0], [tiny]])):
        expected = strategy.activity(mass)
        with citations.collect() as expanded:
            strategy.activity(np.broadcast_to(mass, expected.shape))
        with citations.collect() as implicit:
            actual = strategy.activity(mass)
        np.testing.assert_array_equal(actual, expected)
        assert _scopes(implicit) == _scopes(expanded)
        assert "activity.kappa.dry" in _scopes(implicit)
