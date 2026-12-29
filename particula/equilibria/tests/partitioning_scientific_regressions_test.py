"""Analytical limits for liquid–vapor equilibrium and water inventories."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula.activity.water_activity import get_bat_phases_at_water_activity
from particula.equilibria import LiquidVaporPartitioningStrategy, partitioning


@pytest.mark.parametrize(
    ("target", "oxygen", "occupied"),
    [
        (0.985, 0.25, [False, True]),
        (0.993, 0.25, [True, True]),
        (0.997, 0.25, [True, False]),
        (0.997, 0.5, [True, False]),  # miscible
    ],
)
def test_bat_water_and_organic_inventories_at_branch_limits(
    target, oxygen, occupied
):
    """Check each liquid separately with a prescribed humidity reservoir."""
    descriptors = {
        "molar_mass": np.array([200.0]),
        "oxygen2carbon": np.array([oxygen]),
        "density": np.array([1072.0]),
    }
    phases = get_bat_phases_at_water_activity(
        target, 18.015 / 200, oxygen, 1072.0
    )
    assert (phases.beta is None) == (oxygen == 0.5)
    _, _, allocation = (
        partitioning.get_properties_for_liquid_vapor_partitioning(
            target, **descriptors
        )
    )
    assert_array_equal(allocation[0] > 0, occupied)
    assert np.all(allocation >= 0)
    assert_allclose(allocation.sum(), 1, rtol=0, atol=2e-15)

    inventory = 1.0  # µg/m³
    result = LiquidVaporPartitioningStrategy(water_activity=target).solve(
        c_star_j_dry=np.array([0.01]),
        concentration_organic_matter=np.array([inventory]),
        **descriptors,
    )
    assert result.error < 1e-8
    assert result.beta_phase is not None
    condensed = result.partition_coefficients[0] * inventory
    assert 0 < condensed <= inventory
    gas = inventory - condensed
    liquids = (result.alpha_phase, result.beta_phase)
    organic = np.array(
        [p.total_concentration - p.water_concentration for p in liquids]
    )
    assert_allclose(gas + organic.sum(), inventory, rtol=0, atol=1e-13)
    assert_allclose(organic, condensed * allocation[0], rtol=1e-13, atol=0)
    for i, phase in enumerate((phases.alpha, phases.beta)):
        if not occupied[i]:
            assert (
                liquids[i].total_concentration == result.water_content[i] == 0
            )
            continue
        assert phase is not None
        assert_allclose(phase[0], target, rtol=0, atol=3e-5)
        # Water follows the branch composition, with no inventory cap.
        assert_allclose(
            result.water_content[i],
            organic[i] * phase[2] / phase[3],
            rtol=1e-13,
            atol=0,
        )


@pytest.mark.parametrize("target", [0.0, 0.3])
@pytest.mark.parametrize(
    ("oxygen", "alpha", "wet_total"),
    [
        ([0.8, 0.8], [1, 1], 6.3706),
        ([0.8, 0.335294], [1, 1], 5.8084),
        ([0.8, 0.335292], [1, 0], 4.1277),
        ([0.2, 0.2], [0, 0], 5.2931),
    ],
)
def test_bat_allocation_across_binary_miscibility_limit(
    target, oxygen, alpha, wet_total
):
    """Track both organics as the semivolatile switches liquids."""
    inventory = np.array([2.0, 6.0])  # µg/m³
    descriptors = {
        "molar_mass": np.full(2, 200.0),
        "oxygen2carbon": np.array(oxygen),
        "density": np.full(2, 1400.0),
    }
    gamma, water, allocation = (
        partitioning.get_properties_for_liquid_vapor_partitioning(
            target, **descriptors
        )
    )
    expected = np.column_stack((alpha, 1 - np.array(alpha)))
    assert_array_equal(allocation, expected)
    result = LiquidVaporPartitioningStrategy(target).solve(
        c_star_j_dry=np.array([0.0, 5.0]),
        concentration_organic_matter=inventory,
        **descriptors,
    )
    assert result.beta_phase is not None
    liquids = (result.alpha_phase, result.beta_phase)
    wet = np.column_stack([p.species_concentrations for p in liquids])
    organic = wet * (1 - water)
    condensed = inventory * result.partition_coefficients
    assert_allclose(organic, condensed[:, None] * expected, rtol=1e-13, atol=0)
    assert_allclose(
        (wet * water).sum(axis=0), result.water_content, rtol=1e-13, atol=0
    )
    assert_allclose(
        organic.sum(axis=0),
        [p.total_concentration - p.water_concentration for p in liquids],
        rtol=1e-13,
        atol=0,
    )

    # Recover vapor from the semivolatile's mole fraction in its liquid.
    phase = 1 - alpha[1]
    moles = organic[:, phase].sum() / 200 + result.water_content[phase] / 18.015
    vapor = 5 * gamma[1, phase] * (organic[1, phase] / 200) / moles
    assert_allclose(organic.sum(axis=1) + [0, vapor], inventory, rtol=1e-12)
    if target == 0:
        # Shared: 6-x = 5x/(2+x). Separate: 6-x = 5.
        assert result.water_content == (0.0, 0.0)
        solute = 3.0 if alpha[0] == alpha[1] else 1.0
        assert_allclose(condensed, [2, solute], rtol=0, atol=1e-12)
    else:
        assert_allclose(condensed.sum(), wet_total, rtol=0, atol=5e-5)


def test_hydrophobic_organic_shares_a_solve_with_a_miscible_species():
    """The first wet sample exceeds unit activity for the second species."""
    target = 0.6
    descriptors = {
        "molar_mass": np.array([200.0, 150.0]),
        "oxygen2carbon": np.array([0.5, 0.0]),
        "density": np.array([1400.0, 1400.0]),
    }
    _, beta, q = get_bat_phases_at_water_activity(
        target, 18.015 / 150, 0.0, 1400.0
    )
    assert beta is not None and q == 0
    assert_allclose(beta[0], target, rtol=0, atol=1e-9)
    inventory = np.array([1.0, 2.0])
    result = LiquidVaporPartitioningStrategy(water_activity=target).solve(
        c_star_j_dry=np.array([0.01, 0.01]),
        concentration_organic_matter=inventory,
        **descriptors,
    )
    assert result.beta_phase is not None
    assert result.alpha_phase.species_concentrations[1] == 0
    assert result.beta_phase.species_concentrations[0] == 0
    gas = (1 - result.partition_coefficients) * inventory
    organic = np.array(
        [
            p.total_concentration - p.water_concentration
            for p in (result.alpha_phase, result.beta_phase)
        ]
    )
    assert np.all(organic > 0)
    assert_allclose(gas + organic, inventory, rtol=0, atol=1e-13)


def test_partitioning_properties_use_each_species_own_ideal_humidity(
    monkeypatch,
):
    """Raoult's law supplies distinct liquid water fractions for two species."""

    def ideal_phase(water_activity, molar_mass_ratio, **_descriptors):
        # Ideal binary vapor equilibrium gives x_w = a_w. Convert the two
        # mole contributions into a water mass fraction in the provider.
        water = water_activity * molar_mass_ratio
        organic = 1 - water_activity
        mass_fraction = water / (water + organic)
        unity = np.ones_like(water_activity)
        phase = (
            water_activity,
            organic,
            mass_fraction,
            1 - mass_fraction,
            unity,
            unity,
        )
        return phase, None, unity

    monkeypatch.setattr(
        partitioning, "get_bat_phases_at_water_activity", ideal_phase
    )
    gamma, water, allocation = (
        partitioning.get_properties_for_liquid_vapor_partitioning(
            water_activity_desired=np.array([0.5, 0.75]),
            molar_mass=18.015 * np.array([5.0, 10.0]),
            oxygen2carbon=np.array([0.70, 0.85]),
            density=np.array([1200.0, 1500.0]),
        )
    )
    assert_allclose(water, [[1 / 6, 0.0], [3 / 13, 0.0]], rtol=2e-15, atol=0)
    assert_array_equal(gamma, [[1.0, 0.0], [1.0, 0.0]])
    assert_array_equal(allocation, [[1.0, 0.0], [1.0, 0.0]])


def test_bat_preserves_absent_and_occupied_beta_phases_together():
    """Only the low-O:C species separates at the selected humidities."""
    gamma, water, allocation = (
        partitioning.get_properties_for_liquid_vapor_partitioning(
            water_activity_desired=np.array([0.65, 0.993]),
            molar_mass=np.array([200.0, 250.0]),
            oxygen2carbon=np.array([0.85, 0.30]),
            density=np.array([1300.0, 1500.0]),
        )
    )
    # The first species is miscible. Its unused beta column stays empty.
    assert_array_equal(allocation[0], [1, 0])
    assert gamma[0, 1] == water[0, 1] == 0
    # Both branches are interior in the overlap. Require at least 1% of
    # each component so roundoff at a clamped pure endpoint cannot pass.
    assert 0.01 < water[1, 1] < water[1, 0] < 0.99
    assert np.all(gamma[1] > 0)
    assert np.all(allocation[1] > 0)
    assert_allclose(allocation[1].sum(), 1, rtol=0, atol=2e-15)


def test_partitioning_objective_counts_water_in_both_liquid_phases():
    """Nonvolatile organic inventory stays liquid and hydrates each phase."""
    alpha, beta, system = partitioning.liquid_vapor_obj_function(
        e_j_partition_guess=np.ones(2),
        c_star_j_dry=np.zeros(2),
        concentration_organic_matter=np.array([8.0, 4.0]),
        gamma_organic_ab=np.ones((2, 2)),
        mass_fraction_water_ab=np.array([[0.50, 0.20], [0.75, 0.25]]),
        q_ab=np.array([[0.75, 0.25], [0.25, 0.75]]),
        molar_mass=np.array([100.0, 200.0]),
        error_only=False,
    )
    # Dry alpha/beta inventories are [6,1] and [2,3] µg/m³. The specified
    # water fractions give water:dry mass ratios 1 and 3 in alpha, 1/4
    # and 1/3 in beta.
    assert_array_equal(alpha[0], [6.0, 1.0])
    assert_array_equal(beta[0], [2.0, 3.0])
    assert_allclose(alpha[1], [6.0, 3.0], rtol=5e-14, atol=0)
    assert_allclose(beta[1], [0.5, 1.0], rtol=5e-14, atol=0)
    assert_allclose(system[:2], [12.0, 10.5], rtol=5e-14, atol=0)
    assert_array_equal(system[2], [1.0, 1.0])
    assert system[3] == 0.0


@pytest.mark.parametrize("vapor", [2.49, 2.50, 2.51])
def test_dry_partition_update_crosses_saturation_at_unit_activity(vapor):
    """A thin pure beta phase grows only when its vapor exceeds saturation."""
    liquid = 0.01  # µg/m³
    total = liquid + vapor
    alpha, beta, system = partitioning.liquid_vapor_obj_function(
        e_j_partition_guess=np.array([liquid / total]),
        c_star_j_dry=np.array([2.5]),
        concentration_organic_matter=np.array([total]),
        gamma_organic_ab=np.ones((1, 2)),
        mass_fraction_water_ab=np.zeros((1, 2)),
        q_ab=np.array([[0.0, 1.0]]),
        molar_mass=np.array([150.0]),
        error_only=False,
    )
    assert_array_equal(alpha[0], [0])
    if vapor == 2.5:
        assert_allclose(beta[0], [liquid], rtol=2e-14, atol=0)
        assert system[3] < 1e-28
    elif vapor < 2.5:
        assert 0 < beta[0][0] < liquid
    else:
        assert liquid < beta[0][0] < total


@pytest.mark.parametrize("guess", [[0.3, 0.8], [0.95, 0.1]])
def test_trace_vapor_partitions_into_nonvolatile_carrier(guess):
    """A trace solute equilibrates from either side of its ideal dilution limit."""
    trace = 1e-11  # µg/m³, a trillionth of the carrier mass
    alpha, beta, system, fit = partitioning.liquid_vapor_partitioning(
        c_star_j_dry=np.array([0.0, 60.0]),
        concentration_organic_matter=np.array([10.0, trace]),
        molar_mass=np.array([100.0, 200.0]),
        gamma_organic_ab=np.ones((2, 2)),
        mass_fraction_water_ab=np.zeros((2, 2)),
        q_ab=np.array([[1.0, 0.0], [1.0, 0.0]]),
        partition_coefficient_guess=np.array(guess),
    )
    # Raoult's law gives vapor = 60 × (liquid / 200) / (10 / 100)
    # in µg/m³. Neglecting trace moles changes the ratio by < 5e-13.
    assert fit.success
    assert_allclose(fit.x, [1, 0.25], rtol=0, atol=2e-6)
    assert_allclose(system[2], [1, 0.25], rtol=0, atol=2e-6)
    assert_allclose(alpha[0], [10, trace / 4], rtol=8e-6, atol=0)
    assert_array_equal(beta[0], [0, 0])
    assert system[1] == 0


def test_dry_single_species_partitioning_leaves_saturated_vapor():
    """A pure liquid above saturation retains the mass in excess of C*."""
    total = 10.0  # µg/m³, liquid plus gas
    saturation = 2.5  # µg/m³ at unit liquid activity
    alpha, beta, system, fit = partitioning.liquid_vapor_partitioning(
        c_star_j_dry=np.array([saturation]),
        concentration_organic_matter=np.array([total]),
        molar_mass=np.array([150.0]),
        gamma_organic_ab=np.ones((1, 2)),
        mass_fraction_water_ab=np.zeros((1, 2)),
        q_ab=np.array([[1.0, 0.0]]),
    )
    assert fit.success
    assert_allclose(fit.x, [0.75], rtol=0, atol=2e-6)
    assert_allclose(system[2], [0.75], rtol=0, atol=2e-6)
    assert_allclose(total - alpha[0], [saturation], rtol=0, atol=2e-5)
    assert_array_equal(beta[0], [0.0])
    assert system[1] == 0.0
