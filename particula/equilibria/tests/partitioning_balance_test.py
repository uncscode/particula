"""Independent organic and water balances for fixed phase properties."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula.equilibria import LiquidVaporPartitioningStrategy, partitioning


def _dry_solutions(seed, total, guess, seed_molar_mass=200.0):
    """Return the direct and BAT condensed inventories in µg/m³."""
    inventory = np.array([seed, total], dtype=float)
    inputs = (
        np.array([0.0, 5.0]),
        inventory,
        np.array([seed_molar_mass, 200.0]),
    )
    alpha, beta, system, fit = partitioning.liquid_vapor_partitioning(
        *inputs,
        np.ones((2, 2)),
        np.zeros((2, 2)),
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        guess,
    )
    result = LiquidVaporPartitioningStrategy(water_activity=0).solve(
        *inputs,
        np.full(2, 0.5),
        np.full(2, 1400.0),
        guess,
    )
    assert fit.success
    assert_allclose(fit.x, system[2], rtol=1e-10, atol=0)
    assert_allclose(alpha[0] + beta[0], inventory * system[2], atol=0)
    assert_allclose(system[0], sum(alpha[0] + beta[0]), atol=0)
    return alpha[0] + beta[0], result.partition_coefficients * inventory


@pytest.mark.parametrize("start", [None, 0.0, 0.1, 0.5, 1.0])
@pytest.mark.parametrize(
    ("seed", "total"),
    [
        (2, 6),
        (0.5, 6),
        (0.2, 6),
        (0.1, 6),
        (0.01, 6),
        (0, 6),
        (0, 5.05),
        (0, 5),
        (0, 3),
        (0, 5 - 1e-8),
        (0, 5 + 1e-8),
    ],
)
def test_dry_partitioning_largest_root(seed, total, start):
    """Select the nonempty root whenever the vapor can sustain a liquid."""
    b = seed + total - 5
    expected = (b + np.sqrt(b**2 + 4 * seed * 5)) / 2
    guess = None if start is None else np.full(2, start)
    for liquid in _dry_solutions(seed, total, guess):
        assert_allclose(liquid, [seed, expected - seed], rtol=0, atol=1e-12)
        assert_allclose(liquid.sum(), expected, rtol=0, atol=1e-6)
        if expected == 0:
            assert liquid.sum() == 0
        else:
            vapor = 5 * liquid[1] / liquid.sum()
            assert_allclose(vapor + liquid[1], total, rtol=1e-12)


def test_heavier_seed_supplies_fewer_absorbing_moles():
    """A 400 g/mol seed supplies half as many moles as the vapor per µg."""
    # x µg/m³ of condensed solute leaves 6-x = 5x/(x+0.1) in the gas.
    expected = (0.9 + np.sqrt(0.9**2 + 4 * 0.6)) / 2
    for liquid in _dry_solutions(0.2, 6, None, seed_molar_mass=400):
        assert_allclose(liquid, [0.2, expected], rtol=1e-12, atol=0)


@pytest.mark.parametrize("wet", [False, True])
def test_two_liquid_vapor_and_water_balances(wet):
    """Recover vapor from the allocated mole fractions in both liquids."""
    inventory = np.array([0.1, 6.0])
    q = np.array([[0.6, 0.4], [0.4, 0.6]])
    masses = np.array([150.0 if wet else 200.0, 200.0])
    water = np.array([[0.25, 0.1], [0.3, 0.05]]) * wet
    gamma = np.array([[1, 1], [1.2, 0.8]]) if wet else np.ones((2, 2))
    alpha, beta, system, fit = partitioning.liquid_vapor_partitioning(
        np.array([0, 5.0]),
        inventory,
        masses,
        gamma,
        water,
        q,
    )
    assert fit.success
    if not wet:
        assert_allclose(system[0], 1.4429, rtol=0, atol=5e-5)
    organic = np.column_stack((alpha[0], beta[0]))
    aqueous = np.column_stack((alpha[1], beta[1]))
    assert_allclose(organic, (inventory * system[2])[:, None] * q, atol=0)
    assert_allclose(aqueous, organic * water / (1 - water), rtol=1e-13, atol=0)
    assert_allclose(system[:2], [organic.sum(), aqueous.sum()], atol=0)
    moles = (organic / masses[:, None] + aqueous / 18.015).sum(axis=0)
    x = organic[1] / masses[1] / moles
    vapor = 5 * np.sum(q[1] * gamma[1] * x)
    assert_allclose(organic.sum(axis=1), [0.1, 6 - vapor], rtol=1e-12, atol=0)


@pytest.mark.parametrize("total", [4.99, 5.0, 5.01])
def test_unseeded_split_liquids_at_saturation(total):
    """An ideal pure compound has the same vapor over either liquid."""
    alpha, beta, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([5.0]),
        np.array([total]),
        np.array([200.0]),
        np.ones((1, 2)),
        np.zeros((1, 2)),
        np.array([[0.5, 0.5]]),
    )
    expected = max(total - 5, 0)
    assert_allclose(system[0], expected, rtol=1e-12, atol=0)
    assert_allclose([alpha[2], beta[2]], expected / 2, rtol=1e-12, atol=0)


def test_unseeded_liquid_can_vanish_beside_a_seeded_liquid():
    """A subcritical beta phase cannot absorb part of a shared species."""
    alpha, beta, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([0.0, 5.0]),
        np.array([1.0, 1.0]),
        np.full(2, 200.0),
        np.ones((2, 2)),
        np.zeros((2, 2)),
        np.array([[1, 0], [0.5, 0.5]]),
    )
    assert_allclose(alpha[0], [1, 0], atol=0)
    assert beta[2] == 0
    assert system[0] == 1


def test_strategy_rejects_small_but_unbalanced_liquid(monkeypatch):
    """Halving a trace phase can leave a negligible squared residual."""
    # The true mass is 1e-5 µg/m³. At half that mass the next update
    # differs by only 5e-12 µg/m³, but about one part per million.
    trial = 5e-6
    total = 5.00001
    updated = total * trial / (5.0 + trial)
    assert (updated - trial) ** 2 < 1e-21
    assert (updated - trial) / trial > 9e-7
    monkeypatch.setattr(
        partitioning,
        "_solve_phase_moles",
        lambda *_: np.array([trial / 200, 0.0]),
    )
    with pytest.raises(RuntimeError, match="balance"):
        LiquidVaporPartitioningStrategy(water_activity=0).solve(
            np.array([5.0]),
            np.array([total]),
            np.array([200.0]),
            np.array([0.5]),
            np.array([1400.0]),
        )


def test_saturated_vapor_with_trace_seed():
    """At exact saturation the liquid scales as the square root of seed."""
    for liquid in _dry_solutions(1e-36, 5.0, None):
        assert_allclose(liquid.sum(), np.sqrt(5e-36), rtol=1e-12, atol=0)


def test_strategy_rejects_unsuccessful_fit_with_zero_error(monkeypatch):
    """A failed solve cannot be represented by the residual alone."""
    monkeypatch.setattr(
        partitioning,
        "liquid_vapor_partitioning",
        lambda **_: (
            None,
            None,
            (0, 0, np.zeros(1), 0),
            partitioning.OptimizeResult(success=False),
        ),
    )
    with pytest.raises(RuntimeError, match="balance"):
        LiquidVaporPartitioningStrategy(water_activity=0).solve(
            np.array([5.0]),
            np.array([6.0]),
            np.array([200.0]),
            np.array([0.5]),
            np.array([1400.0]),
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_wet_split_with_seed_in_only_one_phase(reverse):
    """Manufacture a known equilibrium by adding its vapor to the liquids."""
    liquid = np.array([0.03, 0.01, 0.25])
    q = np.array([[1, 0], [0.2, 0.8], [0.7, 0.3]])
    water = np.array([[0.1, 0], [0.1, 0.05], [0.3, 0.01]])
    gamma = np.array([[1, 0], [2, 0.6], [1, 0.7]])
    masses = np.array([100, 150, 250])
    dry = np.array([0, 30, 4])
    if reverse:
        q, water, gamma = (matrix[:, ::-1] for matrix in (q, water, gamma))
    organic = q * liquid[:, None]
    aqueous = organic * water / (1 - water)
    moles = organic / masses[:, None]
    x = moles / (moles + aqueous / 18.015).sum(axis=0)
    gas = dry * (x * gamma * q).sum(axis=1)
    alpha, beta, system, _ = partitioning.liquid_vapor_partitioning(
        dry,
        liquid + gas,
        masses,
        gamma,
        water,
        q,
    )
    assert_allclose((liquid + gas) * system[2], liquid, rtol=1e-12, atol=0)
    for index, phase in enumerate((alpha, beta)):
        assert_allclose(phase[0], organic[:, index], rtol=1e-12, atol=0)
        assert_allclose(phase[1], aqueous[:, index], rtol=1e-12, atol=0)


def test_only_unallocated_phase_properties_can_be_undefined():
    """An unknown activity on a populated branch cannot imply zero vapor."""
    for q in (np.array([[1, 0]]), np.array([[0, 1]])):
        with pytest.raises(ValueError, match="phase properties"):
            partitioning.liquid_vapor_partitioning(
                np.array([5]),
                np.array([6]),
                np.array([200]),
                np.array([[np.nan, np.nan]]),
                np.zeros((1, 2)),
                q,
            )
        _, _, system, _ = partitioning.liquid_vapor_partitioning(
            np.array([5]),
            np.array([6]),
            np.array([200]),
            np.where(q, 1, np.nan),
            np.where(q, 0, np.nan),
            q,
        )
        assert_allclose(system[0], 1.0, rtol=1e-14)


@pytest.mark.parametrize("share", [0.2, 0.5, 0.6])
def test_saturated_split_vapor_with_trace_seed(share):
    """Identical dry compositions give the same root as a single liquid."""
    q = np.tile([share, 1 - share], (2, 1))
    _, _, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([0.0, 5.0]),
        np.array([1e-36, 5.0]),
        np.full(2, 200.0),
        np.ones((2, 2)),
        np.zeros((2, 2)),
        q,
    )
    assert_allclose(system[0], np.sqrt(5e-36), rtol=1e-12, atol=0)


def test_water_ratio_just_below_pure_water():
    """A representable organic mass fraction must retain its full value."""
    water = np.nextafter(1.0, 0.0)
    alpha, _, _, _ = partitioning.liquid_vapor_partitioning(
        np.array([0.0]),
        np.array([1.0]),
        np.array([200.0]),
        np.ones((1, 2)),
        np.array([[water, 0.0]]),
        np.array([[1.0, 0.0]]),
    )
    assert_allclose(alpha[3], water / (1 - water), rtol=1e-15)


@pytest.mark.parametrize("seed", [0.0, 1e-36])
@pytest.mark.parametrize("share", [1.0, 0.5, 0.6, 0.2])
def test_two_saturated_vapors_preserve_the_seed_limit(seed, share):
    """Two half-saturated vapors in identical liquids act as one vapor."""
    _, _, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([0.0, 10.0, 10.0]),
        np.array([seed, 5.0, 5.0]),
        np.full(3, 200.0),
        np.ones((3, 2)),
        np.zeros((3, 2)),
        np.tile([share, 1 - share], (3, 1)),
    )
    assert_allclose(system[0], np.sqrt(10 * seed), rtol=1e-12, atol=0)


@pytest.mark.parametrize("seed", [0.0, 1.0])
@pytest.mark.parametrize(
    "total, dry, gamma", [(1e-300, 1e10, 1.0), (1e-155, 1e155, 1e-300)]
)
def test_trace_inventory_does_not_require_dry_saturation_over_total(
    seed, total, dry, gamma
):
    """The effective volatility and equilibrium are both representable."""
    _, _, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([0.0, dry]),
        np.array([seed, total]),
        np.full(2, 200.0),
        np.array([[1.0, 1.0], [gamma, gamma]]),
        np.zeros((2, 2)),
        np.full((2, 2), 0.5),
    )
    expected = seed / (seed + dry * gamma)
    assert_allclose(system[2][1], expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("seed", [0.0, 1e-36])
@pytest.mark.parametrize("share", [1.0, 0.5, 0.2])
def test_nonideal_vapor_at_exact_effective_saturation(seed, share):
    """The product 12 × 0.75 equals the inventory before conversion to moles."""
    _, _, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([0.0, 12.0]),
        np.array([seed, 9.0]),
        np.full(2, 102.0),
        np.array([[1.0, 1.0], [0.75, 0.75]]),
        np.zeros((2, 2)),
        np.tile([share, 1 - share], (2, 1)),
    )
    assert_allclose(system[0], np.sqrt(9 * seed), rtol=1e-12, atol=0)


@pytest.mark.parametrize("share", [1.0, 0.5])
def test_nearly_involatile_seed_does_not_overflow_the_onset_balance(share):
    """Above saturation the limiting ratio can exceed the float range."""
    _, _, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([1e-315, 1e22]),
        np.array([1e-6, 1e10]),
        np.full(2, 200.0),
        np.ones((2, 2)),
        np.zeros((2, 2)),
        np.tile([share, 1 - share], (2, 1)),
    )
    assert_allclose(system[2], [1, 1e-28], rtol=2e-12, atol=0)


def test_unrepresentable_effective_saturation_fails_explicitly():
    """Overflow must not reach the root finder as a NaN."""
    with pytest.raises(RuntimeError, match="balance"):
        partitioning.liquid_vapor_partitioning(
            np.array([0.0, 1e300]),
            np.ones(2),
            np.full(2, 200.0),
            np.array([[1.0, 1.0], [1e10, 1e10]]),
            np.zeros((2, 2)),
            np.array([[0.5, 0.5], [0.3, 0.7]]),
        )


@pytest.mark.parametrize("share", [1.0, 0.5])
def test_molar_saturation_can_fit_when_effective_mass_does_not(share):
    """A large seed makes the vapor-to-liquid ratio representable."""
    _, _, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([0.0, 1e155]),
        np.array([1e150, 1.0]),
        np.full(2, 200.0),
        np.array([[1.0, 1.0], [1e154, 1e154]]),
        np.zeros((2, 2)),
        np.tile([share, 1 - share], (2, 1)),
    )
    assert_allclose(system[2], [1, 1e-159], rtol=1e-12, atol=0)


def test_nearly_involatile_seed_in_distinct_liquids():
    """The dilute vapor sees half the seed in each liquid."""
    _, _, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([1e-315, 1e22]),
        np.array([1e-6, 1e10]),
        np.full(2, 200.0),
        np.ones((2, 2)),
        np.zeros((2, 2)),
        np.array([[0.5, 0.5], [0.3, 0.7]]),
    )
    expected = 0.5e-6 / (1e22 * (0.3**2 + 0.7**2))
    assert_allclose(system[2], [1, expected], rtol=2e-12, atol=0)


def test_nearly_involatile_beta_only_seed():
    """The shared volatile cannot sustain alpha without its own seed."""
    _, _, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([1e-315, 5.0]),
        np.array([1e-6, 1.0]),
        np.full(2, 200.0),
        np.ones((2, 2)),
        np.zeros((2, 2)),
        np.array([[0.0, 1.0], [0.6, 0.4]]),
    )
    assert_allclose(system[2], [1, 0], atol=0)


@pytest.mark.parametrize("shared_vapor", [False, True])
def test_allocation_precedes_overflow_in_distinct_liquids(shared_vapor):
    """Both phase-weighted vapor terms fit, even if their raw product does not."""
    if shared_vapor:
        inventory = [1e150, 1, 1]
        dry = [0, 1e156, 1]
        mass = 20
        q = [[0.4, 0.6], [0.5, 0.5], [0.5, 0.5]]
    else:
        inventory = [1e150, 1]
        dry = [0, 1e155]
        mass = 200
        q = [[0.5, 0.5], [0.3, 0.7]]
    gamma = np.ones((len(dry), 2))
    gamma[1] = 1e154
    _, _, system, _ = partitioning.liquid_vapor_partitioning(
        np.array(dry),
        np.array(inventory),
        np.full(len(dry), mass),
        gamma,
        np.zeros_like(gamma),
        np.array(q),
    )
    # The seed supplies all absorbing moles to floating-point precision.
    loading = sum(
        weight**2 / seed for weight, seed in zip(q[1], q[0], strict=True)
    )
    expected = (inventory[0] / dry[1]) / gamma[1, 0] / loading
    assert_allclose(system[2][1], expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("share, mass", [(0.4, 200.0), (0.5, 1.0)])
def test_phase_limits_fit_but_their_sum_overflows(share, mass):
    """Use the phase balances when reduced vapor limits overflow."""
    _, _, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([0, 1.75e308]),
        np.array([1e150, 2e150]),
        np.full(2, mass),
        np.array([[1.0, 1.0], [1.5, 1.5]]),
        np.zeros((2, 2)),
        np.array([[0.5, 0.5], [share, 1 - share]]),
    )
    loading = (share**2 + (1 - share) ** 2) / 0.5
    expected = (1e150 / 1.75e308) / 1.5 / loading
    assert_allclose(system[2][1], expected, rtol=1e-12, atol=0)


def test_unrepresentable_vapor_ratio_fails_explicitly():
    """A positive liquid can yield an unrepresentable vapor ratio."""
    with pytest.raises(RuntimeError, match="vapor balance ratio"):
        partitioning.liquid_vapor_partitioning(
            np.array([0.0, 1e300]),
            np.array([1e-10, 1.0]),
            np.full(2, 200.0),
            np.ones((2, 2)),
            np.zeros((2, 2)),
            np.array([[1.0, 0.0], [1.0, 0.0]]),
        )


def test_absent_species_preserves_shared_saturation_limit():
    """An absent species need not have a finite combined saturation."""
    _, _, system, _ = partitioning.liquid_vapor_partitioning(
        np.array([0.0, 2e20, 2e20, 1e156]),
        np.array([1e-10, 1e20, 1e20, 0.0]),
        np.array([200.0, 200.0, 200.0, 20.0]),
        np.array([[1, 1], [1, 1], [1, 1], [1e154, 1e154]]),
        np.zeros((4, 2)),
        np.full((4, 2), 0.5),
    )
    # At saturation M² = seed * (M + C*).
    expected = 0.5e-10 + np.sqrt(2e10 + 0.25e-20)
    assert_allclose(system[0], expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("dry", [1e300, 1e305])
def test_objective_reports_overflow_in_ratio_or_vapor_term(dry):
    """An overflow cannot masquerade as a fully evaporated species."""
    with pytest.raises(RuntimeError, match="balance"):
        partitioning.liquid_vapor_obj_function(
            np.array([0.5]),
            np.array([dry]),
            np.ones(1),
            np.full((1, 2), 1e10),
            np.zeros((1, 2)),
            np.full((1, 2), 0.5),
            np.array([200.0]),
        )


@pytest.mark.parametrize("total", [5e307, 1e308])
def test_unrepresentable_balance_intermediate_fails_explicitly(total):
    """A finite inventory need not have a representable balance bracket."""
    with pytest.raises(RuntimeError, match="balance"):
        partitioning.liquid_vapor_partitioning(
            np.array([0.0, 1e308]),
            np.array([1e308, total]),
            np.ones(2),
            np.ones((2, 2)),
            np.zeros((2, 2)),
            np.array([[1.0, 0.0], [1.0, 0.0]]),
        )


def test_objective_reports_overflow_in_combined_water():
    """Each liquid can hold a representable amount of water in isolation."""
    inventory = 2.2e307
    # The trial liquid moles give a half-condensed first species. The
    # second condenses fully, adding 9.9e307 µg/m³ of water per phase.
    saturation = 1.5 * inventory + (0.5 * inventory * 9) / 18.015
    with pytest.raises(RuntimeError, match="balance"):
        partitioning.liquid_vapor_obj_function(
            np.array([1.0, 0.5]),
            np.array([saturation, 0.0]),
            np.full(2, inventory),
            np.ones((2, 2)),
            np.array([[0.0, 0.0], [0.9, 0.9]]),
            np.full((2, 2), 0.5),
            np.ones(2),
            error_only=False,
        )


def test_invalid_phase_fractions_are_rejected_before_summing():
    """An overflowing allocation sum represents invalid input."""
    with pytest.raises(ValueError, match="phase properties"):
        partitioning.liquid_vapor_partitioning(
            np.array([5.0]),
            np.array([6.0]),
            np.array([200.0]),
            np.ones((1, 2)),
            np.zeros((1, 2)),
            np.full((1, 2), 1e308),
        )
