"""Deterministic collision proposals for the standalone super-droplet step."""

from unittest.mock import Mock

import numpy as np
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


def test_bin_bound_uses_largest_represented_multiplicity():
    """Bound grouped collision probabilities even with empty size classes.

    Shima et al. (2009), Eq. (20), https://doi.org/10.1002/qj.441.
    Each accepted pair transfers the smaller multiplicity. The larger
    multiplicity therefore scales its probability. For synthetic weights
    [2, 7, 3] the largest possible scale against a unit droplet is seven.
    """
    bound = droplets._max_multiplicity_in_bins(
        np.array([0, 0, 0, 2]),
        np.array([2.0, 7.0, 3.0, 4.0]),
        np.array([3, 0, 1]),
    )
    np.testing.assert_array_equal(bound, [7, 0, 4])


def test_rate_counts_each_unordered_pair_once():
    """Enumerate equal-kernel pairs in two synthetic bins of unit droplets.

    Shima et al. (2009), §5.1.3, https://doi.org/10.1002/qj.441.
    Four slots A–D give AB, AC, AD, BC, BD, CD. With a fifth slot E
    in a second bin there are four cross pairs and no E–E encounter.
    """
    slots = np.array([4, 1])
    kernel = 2e-15  # m³/s
    rates = [
        droplets._event_pairs(i, j, kernel, slots)
        for i, j in [(0, 0), (0, 1), (1, 1)]
    ]
    np.testing.assert_allclose(rates, [12e-15, 8e-15, 0], rtol=2e-15, atol=0)


def test_poisson_mean_uses_swept_fraction_of_air_volume():
    """Check the proposal mean before drawing any random counts.

    Shima et al. (2009), Eq. (3), https://doi.org/10.1002/qj.441.
    A synthetic total kernel of 8e-15 m³/s sweeps 2e-15 m³ in 0.25 s,
    one twentieth of the box. Particula uses this as its Poisson mean.
    """
    rng = Mock()
    rng.poisson.return_value = 1
    assert droplets._sample_events(8e-15, 4e-14, 0.25, rng) == 1
    np.testing.assert_allclose(
        rng.poisson.call_args.args[0], 0.05, rtol=2e-15, atol=0
    )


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


def test_kernel_thinning_recovers_pair_intensities():
    """Integrate acceptance over four equal-probability uniform intervals.

    Shima et al. (2009), Eq. (3), https://doi.org/10.1002/qj.441.
    With proposals at 4e-15 m³/s, synthetic kernels of 0, 1, 3 and 4
    in 10⁻¹⁵ m³/s must retain 0, 1, 3 and 4 of the four midpoints.
    """
    rng = Mock()
    rng.uniform.return_value = np.tile([0.125, 0.375, 0.625, 0.875], 4)
    first = np.repeat(np.arange(4), 4)
    accepted, partners = droplets._coagulation_events(
        first, first + 4, 1e-15 * np.repeat([0, 1, 3, 4], 4), 4e-15, rng
    )
    np.testing.assert_array_equal(accepted, [1, 2, 2, 2, 3, 3, 3, 3])
    np.testing.assert_array_equal(partners, accepted + 4)


def test_weighted_collision_uses_original_particle_identities():
    """Follow one forced encounter in an unsorted synthetic population.

    Shima et al. (2009), Eqs. (3), (12)–(13) and (20),
    https://doi.org/10.1002/qj.441. The two slots represent 3 and 7 drops.
    One accepted event merges three pairs, leaving four 2 µm parents.
    The pair rate must be seven times K so its expected transfer accounts
    for all 21 physical pairs in the short-step limit.
    """
    rng = Mock(wraps=np.random.default_rng(23))
    rng.poisson.side_effect = lambda mean: int(mean > 0)
    radius, count = droplets.get_super_droplet_coagulation_step(
        np.array([8e-6, 2e-6]),
        np.array([3.0, 7.0]),
        np.full((4, 4), 2e-15),
        1e-6 * np.array([1, 3, 6, 9]),
        1e-13,
        0.1,
        rng,
    )
    np.testing.assert_array_equal(count, [3, 4])
    np.testing.assert_allclose(
        (radius / 1e-6) ** 3, [520, 8], rtol=3e-15, atol=0
    )
    means = [call.args[0] for call in rng.poisson.call_args_list]
    np.testing.assert_allclose(sum(means), 0.014, rtol=1e-14, atol=0)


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


def test_same_bin_thins_by_selected_weights_and_limits_mergers():
    """Use individual pair weights within a synthetic saturated batch.

    Shima et al. (2009), Eq. (20) and §5.1.3, https://doi.org/10.1002/qj.441.
    Only two pairs fit in four slots even if three proposals arrive.
    With constant K, slots (0, 2) have acceptance 2/8 and (1, 3) have
    acceptance 8/8. A half-height draw accepts only the latter.
    """
    rng = Mock(wraps=np.random.default_rng(3))
    rng.poisson.return_value = 3
    rng.choice.side_effect = lambda n, size, replace: np.arange(size)
    rng.uniform.side_effect = lambda low, high, size: np.full(size, 0.5)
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


def test_proposal_bounds_growing_kernel_inside_bin():
    """Bound a synthetic bilinear kernel even at the larger radius.

    Shima et al. (2009), Eqs. (3) and (20), https://doi.org/10.1002/qj.441.
    K = 0.001 m/s times the product of the two radii. The only pair
    has K = 12e-15 m³/s and unit weights. Its proposal mean must
    be at least 0.012 or even accepting every proposal loses collisions.
    """
    grid = 1e-6 * np.array([1, 2, 3, 4])
    rng = Mock()
    rng.poisson.return_value = 0
    droplets.get_super_droplet_coagulation_step(
        grid[2:],
        np.ones(2),
        0.001 * np.outer(grid, grid),
        grid,
        1e-13,
        0.1,
        rng,
    )
    means = [call.args[0] for call in rng.poisson.call_args_list]
    assert sum(means) >= 0.012 * (1 - 1e-14)
