"""Pair intensities and local material budgets for resolved particles."""

import numpy as np
from particula.dynamics.coagulation.particle_resolved_step import (
    particle_resolved_method as resolved,
)


def test_interpolated_pair_kernel_preserves_cross_section_product():
    """Reproduce a synthetic bilinear collection kernel on unequal cells.

    By linearity in each coordinate, K = u r_i r_j [m³/s] for a speed u
    must be reproduced exactly, apart from fp64 rounding. This manufactured
    kernel uses the units of Shima et al. (2009), Eq. (3),
    https://doi.org/10.1002/qj.441.
    """
    grid = 1e-6 * np.array([1, 2, 5, 11])
    speed = 0.03  # m/s
    scalar, batch = resolved._make_bilinear_interpolator(
        speed * np.outer(grid, grid), grid
    )
    first = 1e-6 * np.array([1.25, 7, 11])
    second = 1e-6 * np.array([4, 1.75, 8])
    expected = speed * first * second
    pointwise = [scalar(x, y) for x, y in zip(first, second, strict=True)]
    for actual in (pointwise, batch(first, second)):
        np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=0)


def test_subsampled_trials_preserve_expected_collision_count():
    """Match the full synthetic pair inventory with three trials.

    Shima et al. (2009), Eq. (3) and §5.1.3, https://doi.org/10.1002/qj.441.
    Three groups of five pairs have kernels 0, 2 and 6 in 10⁻¹⁵ m³/s.
    For 0.2 s in 4e-14 m³, each unit contributes 0.005 per physical
    pair. One trial per group must carry all five pairs' expectation.
    """
    probabilities = resolved._calculate_probabilities(
        1e-15 * np.array([0, 2, 6]),
        time_step=0.2,
        events=15,
        tests=3,
        volume=4e-14,
    )
    np.testing.assert_allclose(
        probabilities, [0, 0.05, 0.15], rtol=2e-15, atol=0
    )


def test_each_recipient_retains_its_own_donor_volumes():
    """Check local spherical volume conservation for two synthetic products.

    Shima et al. (2009), Eq. (13), https://doi.org/10.1002/qj.441.
    Cancel 4π/3 and count cubic nanometres separately. Exchanging donors
    between products preserves the box total but changes both radii.
    """
    radii = 1e-9 * np.array([2, 3, 4, 6, 7])
    updated, loss, gain = resolved.get_particle_resolved_update_step(
        radii,
        np.zeros(5),
        np.zeros(5),
        np.array([0, 1, 2]),
        np.array([4, 3, 4]),
    )
    np.testing.assert_allclose(
        (updated / 1e-9) ** 3, [0, 0, 0, 243, 415], rtol=3e-15, atol=0
    )
    np.testing.assert_array_equal(loss, 1e-9 * np.array([2, 3, 4, 0, 0]))
    np.testing.assert_array_equal(gain, 1e-9 * np.array([0, 0, 0, 6, 7]))
