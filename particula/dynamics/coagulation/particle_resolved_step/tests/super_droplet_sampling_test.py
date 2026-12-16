"""Pair probabilities and conservation for the standalone super-droplet step."""

from unittest.mock import Mock

import numpy as np
import pytest
from particula.dynamics.coagulation.particle_resolved_step import (
    super_droplet_method as droplets,
)


def test_radius_groups_count_the_same_slots_they_sample():
    """Preserve the synthetic slot inventory at bin edges and in the tails.

    Each computational droplet must occupy exactly one candidate set
    (Shima et al., 2009, §5.1.3, https://doi.org/10.1002/qj.441).
    For Particula's right-closed grouping in nm, 5 and 10 occupy the first
    bin with 1. The second contains 18 and 20. Tails use end bins.
    Identical radii at a single kernel node still form one group.
    """
    radii = 1e-9 * np.array([1, 5, 10, 18, 20, 21, 35])
    edges = 1e-9 * np.array([5, 10, 20, 30])
    counts, groups = droplets._bin_particles(radii, edges)
    np.testing.assert_array_equal(groups, [0, 0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(counts, [3, 2, 2])

    counts, groups = droplets._bin_particles(np.full(3, 1e-8), np.array([1e-8]))
    np.testing.assert_array_equal(groups, [0, 0, 0])
    np.testing.assert_array_equal(counts, [3])
    with pytest.raises(ValueError, match="increasing"):
        droplets._bin_particles(radii, edges[::-1])


def test_active_slots_exclude_empty_records():
    """Only physical representatives can enter a candidate pair.

    Shima et al. (2009), after Eq. (19), https://doi.org/10.1002/qj.441,
    remove exhausted representatives. In this synthetic fixed array only
    two slots have both a positive count and a positive radius in metres.
    """
    radius = 1e-6 * np.array([0, 2, 0, 4, 5])
    count = np.array([0, 3, 7, 0, 1])
    np.testing.assert_array_equal(droplets._active_slots(radius, count), [1, 4])
    for invalid in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            droplets._active_slots(radius, np.array([invalid, 3, 7, 0, 1]))


def test_equal_weights_partition_product_inventory():
    """Split five synthetic products into two whole groups of two and three.

    Shima et al. (2009), Eqs. (16)–(19), https://doi.org/10.1002/qj.441.
    Each product has cubed radius 1³ + 2³ = 9 µm³. For fractional
    weights Particula keeps equal shares, giving 1.5 / 2 per slot.
    """
    radius, count, events = droplets._super_droplet_update_step(
        1e-6 * np.array([1, 1, 2, 2]),
        np.array([5.0, 1.5, 5.0, 1.5]),
        np.zeros(4, dtype=int),
        np.array([0, 1]),
        np.array([2, 3]),
    )
    np.testing.assert_array_equal(count, [2, 0.75, 3, 0.75])
    np.testing.assert_allclose((radius / 1e-6) ** 3, 9, rtol=3e-15, atol=0)
    np.testing.assert_array_equal(events, [1, 1, 1, 1])


def test_rate_counts_each_unordered_pair_once():
    """Enumerate equal-kernel pairs in two synthetic bins of unit droplets.

    Shima et al. (2009), §5.1.3, https://doi.org/10.1002/qj.441.
    Four slots A–D give AB, AC, AD, BC, BD, CD. With a fifth slot E
    in a second bin there are four cross pairs and no E–E encounter.
    """
    slots = np.array([4, 1])
    pairs = [
        droplets._event_pairs(i, j, slots) for i, j in [(0, 0), (0, 1), (1, 1)]
    ]
    np.testing.assert_array_equal(pairs, [6, 4, 0])


def test_disjoint_trials_preserve_swept_volume():
    """Ten possible pairs share two trials for five synthetic slots.

    Shima et al. (2009), Eq. (3) and §5.1.3, https://doi.org/10.1002/qj.441.
    A weighted kernel of 8e-15 m³/s sweeps 2e-15 m³ in 0.25 s, one
    twentieth of the box. Each matched pair stands for five pairs,
    so two trials must each have probability 1/4.
    """
    p = droplets._pair_probabilities(np.full(2, 8e-15), 10, 2, 0.25, 4e-14)
    np.testing.assert_allclose(p, [0.25, 0.25], rtol=2e-15, atol=0)


def test_candidate_pairs_never_reuse_a_slot():
    """Partition synthetic slots into disjoint candidate pairs.

    Shima et al. (2009), §5.1.3, https://doi.org/10.1002/qj.441.
    Four droplets support two independent binary mergers within a bin,
    or four against another four. Every available slot is then exhausted.
    """
    rng = np.random.default_rng(17)
    slots = np.array([4, 4])
    first, second = droplets._select_random_indices(0, 0, 2, slots, rng)
    np.testing.assert_array_equal(np.sort(np.r_[first, second]), np.arange(4))
    for side in droplets._select_random_indices(0, 1, 4, slots, rng):
        np.testing.assert_array_equal(np.sort(side), np.arange(4))


def test_bernoulli_trials_recover_pair_intensities():
    """Integrate acceptance over four equal-probability uniform intervals.

    Shima et al. (2009), Eq. (3), https://doi.org/10.1002/qj.441.
    Synthetic pair probabilities of 0, 1/4, 3/4 and 1 must retain
    0, 1, 3 and 4 of the four uniform midpoints respectively.
    """
    rng = Mock()
    rng.uniform.return_value = np.tile([0.125, 0.375, 0.625, 0.875], 4)
    first = np.repeat(np.arange(4), 4)
    accepted, partners = droplets._coagulation_events(
        first, first + 4, np.repeat([0, 0.25, 0.75, 1], 4), rng
    )
    np.testing.assert_array_equal(accepted, [1, 2, 2, 2, 3, 3, 3, 3])
    np.testing.assert_array_equal(partners, accepted + 4)


@pytest.mark.parametrize("draw, merges", [(0.0139, True), (0.0141, False)])
def test_weighted_collision_uses_original_particle_identities(draw, merges):
    """Bracket one encounter in an unsorted synthetic population.

    Shima et al. (2009), Eqs. (3), (12)–(13) and (20),
    https://doi.org/10.1002/qj.441. The two slots represent 3 and 7 drops.
    One accepted event merges three pairs, leaving four 2 µm parents.
    The pair rate must be seven times K so its expected transfer accounts
    for all 21 physical pairs in the short-step limit. The acceptance
    probability is 7 × 2e-15 m³/s × 0.1 s / 1e-13 m³ = 0.014.
    """
    rng = Mock(wraps=np.random.default_rng(23))
    rng.uniform.return_value = np.array([draw])
    radius, count = droplets.get_super_droplet_coagulation_step(
        np.array([8e-6, 2e-6]),
        np.array([3.0, 7.0]),
        np.full((4, 4), 2e-15),
        1e-6 * np.array([1, 3, 6, 9]),
        1e-13,
        0.1,
        rng,
    )
    np.testing.assert_array_equal(count, [3, 4] if merges else [3, 7])
    np.testing.assert_allclose(
        (radius / 1e-6) ** 3,
        [520, 8] if merges else [512, 8],
        rtol=3e-15,
        atol=0,
    )


def test_zero_duration_preserves_unsorted_slots():
    """Keep every radius paired with its input slot when no time passes.

    Shima et al. (2009), Eq. (3), https://doi.org/10.1002/qj.441.
    All pair probabilities vanish at dt = 0, even with a positive kernel.
    The synthetic permutation is a three-cycle so its inverse differs.
    """
    radii = 1e-6 * np.array([8, 2, 5])
    counts = np.array([3.0, 7.0, 1.0])
    out_r, out_c = droplets.get_super_droplet_coagulation_step(
        radii.copy(),
        counts.copy(),
        np.full((4, 4), 2e-15),
        1e-6 * np.array([1, 3, 6, 9]),
        1e-13,
        0.0,
        np.random.default_rng(2),
    )
    np.testing.assert_array_equal(out_r, radii)
    np.testing.assert_array_equal(out_c, counts)


def test_same_bin_scales_by_selected_weights():
    """Use individual pair weights within a synthetic disjoint matching.

    Shima et al. (2009), Eq. (20) and §5.1.3, https://doi.org/10.1002/qj.441.
    Two trials represent six pairs. With K dt/V = 0.002, slots (0, 2)
    have probability 3 × 2 × 0.002 and (1, 3) have 3 × 8 × 0.002.
    A draw of 0.03 accepts only the latter.
    """
    rng = Mock(wraps=np.random.default_rng(3))
    rng.choice.side_effect = lambda n, size, replace: np.arange(size)
    rng.uniform.side_effect = lambda low, high, size: np.full(size, 0.03)
    out_r, out_c = droplets.get_super_droplet_coagulation_step(
        1e-6 * np.array([2, 3, 4, 5]),
        np.array([1.0, 8.0, 2.0, 3.0]),
        np.full((4, 4), 2e-15),
        1e-6 * np.array([1, 6, 7, 8]),
        1e-13,
        0.1,
        rng,
    )
    np.testing.assert_array_equal(out_c, [1, 5, 2, 3])
    np.testing.assert_allclose(
        (out_r / 1e-6) ** 3, [8, 27, 64, 152], rtol=3e-15, atol=0
    )


@pytest.mark.parametrize("draw, merges", [(0.0119, True), (0.0121, False)])
def test_growing_kernel_uses_pair_radii(draw, merges):
    """Bracket the exact probability of a synthetic bilinear kernel.

    Shima et al. (2009), Eqs. (3) and (20), https://doi.org/10.1002/qj.441.
    K = 0.001 m/s times the product of the two radii. The only pair
    has K = 12e-15 m³/s and unit weights, giving probability 0.012.
    """
    grid = 1e-6 * np.array([1, 2, 3, 4])
    rng = Mock(wraps=np.random.default_rng(7))
    rng.uniform.return_value = np.array([draw])
    _, count = droplets.get_super_droplet_coagulation_step(
        grid[2:],
        np.ones(2),
        0.001 * np.outer(grid, grid),
        grid,
        1e-13,
        0.1,
        rng,
    )
    assert count.sum() == (1 if merges else 2)


@pytest.mark.stochastic
def test_distant_kernel_peak_preserves_local_collision_rate():
    """Check one real matching against its binomial number loss.

    Shima et al. (2009), Eq. (20) and §5.1.3, https://doi.org/10.1002/qj.441.
    The synthetic grid spans three decades. Bilinear interpolation at
    55 nm averages 1 and 3 on each axis, giving K = 4e-15 m³/s. A
    peak at 1 nm lies outside the cell. A cubic fit through that peak
    gives a negative value here and suppresses all collisions.
    With unit counts the n/2 independent trials each lose one with
    probability (n-1) K dt/V = 0.05. Use a six-standard-deviation bound.
    """
    n = 8192
    grid = 1e-9 * np.array([1, 10, 100, 1000])
    values = np.array([1000, 1, 3, 3])
    kernel = 1e-15 * np.add.outer(values, values)
    volume = (n - 1) * 4e-15 / 0.05
    _, count = droplets.get_super_droplet_coagulation_step(
        np.full(n, 55e-9),
        np.ones(n),
        kernel,
        grid,
        volume,
        1.0,
        np.random.default_rng(42),
    )
    expected = n / 2 * 0.05
    assert abs(n - count.sum() - expected) < 6 * np.sqrt(expected * 0.95)


@pytest.mark.stochastic
def test_cross_bin_rate_with_unequal_weights():
    """Measure transfers between synthetic groups of two and seven drops.

    Shima et al. (2009), Eqs. (12), (20) and §5.1.3,
    https://doi.org/10.1002/qj.441. Only cross-bin kernels are nonzero.
    The n² possible pairs share n disjoint trials of probability
    n × 7 K dt/V = 0.05. Each success consumes two physical droplets.
    Compare the inferred event count to its binomial mean within six SD.
    """
    n = 4096
    grid = 1e-6 * np.array([1, 2, 3, 4])
    kernel = np.zeros((4, 4))
    kernel[:2, 2:] = kernel[2:, :2] = 1e-15
    radius = np.repeat([1.5e-6, 3.5e-6], n)
    count = np.repeat([2.0, 7.0], n)
    volume = n * 7 * 1e-15 / 0.05
    out_r, out_c = droplets.get_super_droplet_coagulation_step(
        radius, count, kernel, grid, volume, 1.0, np.random.default_rng(23)
    )
    events = (9 * n - out_c.sum()) / 2
    assert abs(events - n * 0.05) < 6 * np.sqrt(n * 0.05 * 0.95)
    np.testing.assert_allclose(
        np.sum(out_c * out_r**3),
        np.sum(count * radius**3),
        rtol=2e-14,
        atol=0,
    )


def test_inactive_slots_leave_one_physical_product():
    """Do not match empty slots or re-collide a lone product.

    Shima et al. (2009), Eqs. (16)–(19), https://doi.org/10.1002/qj.441.
    Two synthetic unit droplets at the single-event limit produce
    one occupied slot. Padding, a zero count and a zero radius have
    no collision partners. The next step must be an exact no-op.
    """
    radius = np.zeros(100)
    count = np.zeros(100, dtype=int)
    radius[[1, 17, 98]] = [2e-6, 2.5e-6, 5e-6]
    count[[1, 17, 99]] = [1, 1, 7]
    settings = dict(
        kernel=np.full((4, 4), 2e-15),
        kernel_radius=1e-6 * np.array([1, 3, 6, 9]),
        volume=2e-15,
        time_step=1.0,
        random_generator=np.random.default_rng(2),
    )
    out_r, out_c = droplets.get_super_droplet_coagulation_step(
        radius, count, **settings
    )
    inactive = np.ones(100, dtype=bool)
    inactive[[1, 17]] = False
    np.testing.assert_array_equal(out_r[inactive], radius[inactive])
    np.testing.assert_array_equal(out_c[inactive], count[inactive])
    np.testing.assert_array_equal(np.sort(out_c[~inactive]), [0, 1])
    np.testing.assert_allclose(
        np.sort(out_r[~inactive]) ** 3,
        [0, (8 + 2.5**3) * 1e-18],
        rtol=3e-15,
        atol=0,
    )
    again = droplets.get_super_droplet_coagulation_step(
        out_r, out_c, **settings
    )
    np.testing.assert_array_equal(again[0], out_r)
    np.testing.assert_array_equal(again[1], out_c)


def test_competing_bin_pairs_use_each_slot_at_most_once():
    """Three synthetic slots allow only one disjoint encounter per step.

    Shima et al. (2009), §5.1.3, https://doi.org/10.1002/qj.441.
    At the single-event boundary each pair has 2 K dt/V = 1. Whichever
    bin pair goes first, two parents of each size form two products.
    This tests the conflict rule outside the dilute accuracy regime.
    """
    radius = 1e-6 * np.array([2, 4, 8])
    count = np.full(3, 2.0)
    out_r, out_c = droplets.get_super_droplet_coagulation_step(
        radius,
        count,
        np.full((4, 4), 1e-15),
        1e-6 * np.array([1, 3, 6, 9]),
        2e-15,
        1.0,
        np.random.default_rng(9),
    )
    np.testing.assert_array_equal(np.sort(out_c), [1, 1, 2])
    np.testing.assert_allclose(
        np.sum(out_c * out_r**3), 2 * (8 + 64 + 512) * 1e-18, rtol=3e-15, atol=0
    )
    np.testing.assert_array_equal(radius, 1e-6 * np.array([2, 4, 8]))
    np.testing.assert_array_equal(count, [2, 2, 2])


def test_oversized_step_rejects_instead_of_clipping():
    """Reject a trial that needs more than one merger.

    Shima et al. (2009), §5.1.3, https://doi.org/10.1002/qj.441.
    Four synthetic unit slots give six pairs in two trials. At
    K dt/V = 0.4 each trial would require 1.2 expected collisions.
    This single-collision variant cannot represent that expectation.
    """
    with pytest.raises(ValueError, match="Reduce time_step"):
        droplets.get_super_droplet_coagulation_step(
            np.full(4, 2e-6),
            np.ones(4),
            np.full((4, 4), 4e-15),
            1e-6 * np.array([1, 3, 6, 9]),
            1e-14,
            1.0,
            np.random.default_rng(2),
        )
