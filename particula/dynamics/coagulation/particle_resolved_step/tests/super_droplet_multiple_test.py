"""Inventory and timestep checks for batched super-droplet collection."""

from unittest.mock import Mock

import numpy as np
import pytest
from particula.dynamics.coagulation.particle_resolved_step import (
    super_droplet_method as droplets,
)


def _pair(count, intensity, ticket=0.5):
    """Use two distinct bins and K h / V = intensity / max(count)."""
    rng = Mock(wraps=np.random.default_rng(32))
    rng.uniform.return_value = np.array([ticket])
    radius = np.array([4.0, 1.0])
    return droplets.get_super_droplet_coagulation_step(
        radius,
        np.array(count),
        np.ones((3, 3)),
        np.array([1.0, 2.0, 4.0]),
        max(count),
        intensity,
        rng,
        multiple_collection=True,
    )


@pytest.mark.parametrize("ticket, rounds", [(0.249, 3), (0.25, 2)])
@pytest.mark.parametrize("donor", [0, 1])
def test_multiple_collections_follow_multiplicity(ticket, rounds, donor):
    """Each of three products takes two or three donors at p = 2.25."""
    count = np.array([3.0, 3.0])
    count[donor] = 20
    radius, after = _pair(count, 2.25, ticket)
    cubes = np.array([64.0, 1.0])
    expected = cubes.copy()
    expected[1 - donor] += rounds * cubes[donor]
    np.testing.assert_allclose(radius**3, expected, rtol=2e-15)
    assert after[donor] == 20 - 3 * rounds
    assert after[1 - donor] == 3
    assert count.sum() - after.sum() == 3 * rounds
    np.testing.assert_allclose(after @ radius**3, count @ cubes, rtol=2e-15)


@pytest.mark.parametrize(
    "products, shares", [(1, [0, 1]), (5, [2, 3]), (1.5, [0.75, 0.75])]
)
def test_exhaustion_splits_only_products(products, shares):
    """Three donors per product leave no residual parents."""
    radius, count = _pair([3 * products, products], 3)
    np.testing.assert_array_equal(count, shares)
    np.testing.assert_allclose(
        radius**3, np.where(count > 0, 193, 0), rtol=2e-15
    )


@pytest.mark.parametrize("counts", [[7, 3], [3, 3], [1.5, 0.75]])
def test_reject_even_possible_overdraft(counts):
    """Even a ticket rounding down cannot authorize a biased batch."""
    with pytest.raises(ValueError, match="capacity"):
        _pair(counts, 2.01, ticket=0.99)


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf, 1e308])
def test_invalid_intensity(value):
    """Reject negative, nonfinite and overflowing scaled rates."""
    with pytest.raises(ValueError, match="finite and nonnegative"):
        droplets._pair_probabilities(
            np.array([value]), 2, 1, 1.0, 1.0, multiple_collection=True
        )


def test_unresolvable_debit():
    """Adding product volume without removing donor count is invalid."""
    with pytest.raises(ValueError, match="debit"):
        _pair([2.0**60, 1], 2.0)


def test_seed_replay_and_default_compatibility():
    """Mixed bin competition consumes the same draws in the Bernoulli limit."""
    radius = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 0.0])
    count = np.array([8.0, 2.0, 1.0, 3.0, 4.0, 0.0])
    args = (
        radius,
        count,
        np.ones((3, 3)),
        np.array([1.0, 2.0, 5.0]),
        32.0,
        1.0,
    )
    results = []
    for options in (
        {},
        {"multiple_collection": False},
        {"multiple_collection": True},
    ):
        rng = np.random.default_rng(73)
        result = droplets.get_super_droplet_coagulation_step(
            *args, rng, **options
        )
        results.append((*result, rng.random()))
    for other in results[1:]:
        for actual, expected in zip(other, results[0], strict=True):
            np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(radius, [1, 3, 2, 5, 4, 0])
    np.testing.assert_array_equal(count, [8, 2, 1, 3, 4, 0])
    with pytest.raises(ValueError, match="boolean"):
        droplets.get_super_droplet_coagulation_step(
            *args, rng, multiple_collection="no"
        )


def _mean_remaining(steps, multiple):
    """Simulate a cross-only kernel with n donors and n unit collectors."""
    n = 8192
    grid = np.array([1.0, 2.0, 3.0, 12.0])
    kernel = np.zeros((4, 4))
    kernel[:2, 2:] = kernel[2:, :2] = 1.0
    radius = np.repeat([1.0, 10.0], n)
    count = np.repeat([32.0, 1.0], n)
    rng = np.random.default_rng(812)
    for _ in range(steps):
        radius, count = droplets.get_super_droplet_coagulation_step(
            radius,
            count,
            kernel,
            grid,
            4 * n,
            1 / steps,
            rng,
            multiple_collection=multiple,
        )
    np.testing.assert_allclose(count @ radius**3, n * 1032, rtol=2e-14)
    np.testing.assert_array_equal(count[n:], 1)
    return count[:n].mean()


@pytest.mark.stochastic
def test_refinement_toward_short_bernoulli_steps():
    """For n² cross pairs and n trials, each donor loses a/(4 steps).

    The expected remaining count after m steps is 32 (1-1/(4m))**m.
    The rounded loss has conditional variance at most 1/4 per trial.
    Prior errors contract, so m/(4n) bounds variance of the mean.
    """
    reference = _mean_remaining(32, False)
    errors = []
    for steps in (1, 2, 4, 8, 32):
        actual = _mean_remaining(steps, True)
        expected = 32 * (1 - 1 / (4 * steps)) ** steps
        assert abs(actual - expected) < 6 * np.sqrt(steps / (4 * 8192))
        errors.append(abs(actual - reference))
    assert errors[-1] == 0
    assert np.all(np.diff(errors) < 0)


def test_batch_uses_donor_once_across_competing_bins():
    """One of two collector bins takes a batch, even with donors left."""
    grid = np.array([1.0, 2.0, 3.0, 4.0])
    kernel = np.zeros((4, 4))
    kernel[0, 2:] = kernel[2:, 0] = 1.0
    args = (
        grid[[0, 2, 3]],
        np.array([100.0, 1.0, 1.0]),
        kernel,
        grid,
        100.0,
        2.5,
    )
    results = []
    for _ in range(2):
        rng = np.random.default_rng(47)
        radius, count = droplets.get_super_droplet_coagulation_step(
            *args, rng, multiple_collection=True
        )
        results.append((radius, count))
        assert count[0] in (97, 98)
        assert np.count_nonzero(radius != args[0]) == 1
        np.testing.assert_allclose(count @ radius**3, 191, rtol=2e-15)
    np.testing.assert_array_equal(*results)


def test_invalid_batch_arithmetic_leaves_inputs_unchanged():
    """Reject overflow in both the kernel weight and product volume."""
    count = np.array([4.0, 1.0])
    for scale, rate in [(1.0, 1e308), (1e110, 0.5)]:
        grid = np.array([1.0, 2.0]) * scale
        with pytest.raises(ValueError, match="finite|Unrepresentable"):
            droplets.get_super_droplet_coagulation_step(
                grid,
                count,
                np.full((2, 2), rate),
                grid,
                1.0,
                1.0,
                np.random.default_rng(4),
                multiple_collection=True,
            )
        np.testing.assert_array_equal(grid, np.array([1.0, 2.0]) * scale)
        np.testing.assert_array_equal(count, [4.0, 1.0])


@pytest.mark.parametrize("rounds", [1, 2, 4])
def test_small_fractional_debit(rounds):
    """Subtraction error scales with the large donor population."""
    radius, count = _pair([1e7, 0.3], rounds)
    np.testing.assert_array_equal(count, [1e7 - rounds * 0.3, 0.3])
    np.testing.assert_allclose(radius**3, [64, 1 + rounds * 64])


@pytest.mark.parametrize("donors,products", [(0.3, 0.1), (0.9, 0.3)])
def test_fractional_exhaustion(donors, products):
    """Decimal product weights round on either side of exact depletion."""
    radius, count = _pair([donors, products], 3)
    np.testing.assert_allclose(count, [products / 2] * 2)
    np.testing.assert_allclose(radius**3, [193, 193])
    with pytest.raises(ValueError, match="capacity"):
        _pair([donors - 1e-10, products], 3)


def test_large_whole_count_remainder():
    """One whole donor remains even near the integer precision limit."""
    products = 2**51
    _, count = _pair([2 * products + 1, products], 2)
    np.testing.assert_array_equal(count, [1, products])


def test_fractional_batch_must_not_round_away_a_whole_donor():
    """One floating-point step may itself be a whole parent."""
    products = 2**51 + 0.5
    _, count = _pair([2**52 + 2, products], 2)
    np.testing.assert_array_equal(count, [1, products])
    with pytest.raises(ValueError, match="capacity"):
        _pair([2**52, products], 2)
