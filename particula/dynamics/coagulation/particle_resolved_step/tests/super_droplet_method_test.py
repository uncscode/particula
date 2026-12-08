"""Check represented particle inventories for accepted super-droplet pairs."""

import numpy as np
from particula.dynamics.coagulation.particle_resolved_step.super_droplet_method import (
    _super_droplet_update_step,
)


def test_accepted_pairs_preserve_volume_and_remove_one_count_per_collision():
    """Exercise equal weights, both surplus directions and an untouched slot."""
    radius = 1e-9 * np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    count = np.array([6.0, 9.0, 2.0, 6.0, 3.0, 7.0, 4.0])
    small = np.array([0, 1, 2])
    large = np.array([3, 4, 5])
    initial_volume = count * radius**3
    product_volume = radius[small] ** 3 + radius[large] ** 3

    new_radius, new_count, events = _super_droplet_update_step(
        radius.copy(), count.copy(), np.zeros(7, dtype=int), small, large
    )

    np.testing.assert_array_equal(new_count, [3, 6, 2, 3, 3, 5, 4])
    np.testing.assert_allclose(
        new_radius[[0, 4, 2]] ** 3, product_volume, rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(
        new_radius[3] ** 3, product_volume[0], rtol=2e-15, atol=0
    )
    np.testing.assert_array_equal(new_radius[[1, 5, 6]], radius[[1, 5, 6]])
    final_volume = new_count * new_radius**3
    np.testing.assert_allclose(
        final_volume[small] + final_volume[large],
        initial_volume[small] + initial_volume[large],
        rtol=2e-15,
        atol=0,
    )
    np.testing.assert_array_equal(events, [1, 1, 1, 1, 1, 1, 0])
