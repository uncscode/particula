"""Independent controls for release refinement and cloud-exposure metrics."""

from itertools import product

import numpy as np
import pytest
from particula.coupling.eamxx_split import cell_ids, release
from scripts.eamxx.measure_density import (
    differences,
    independent_squared_bias,
    integrate_weights,
)


def test_refine_release():
    """Split cell number and material equally across new pressure positions."""
    edges = np.broadcast_to(np.array([80000.0, 85000.0, 90000.0]), (10, 10, 3))
    air = np.ones((10, 10, 2))
    base = None
    for h, z in product((2, 4), (2, 4, 8)):
        p, n, m = release(edges, air, 1e8, h, z)
        cells = cell_ids(p, edges)
        occupied = np.unique(cells)
        np.testing.assert_equal(n.size, len(occupied) * h * h * z)
        in_cell = cells == occupied[0]
        layer = occupied[0] % 2
        np.testing.assert_allclose(
            np.unique(p[in_cell, 2]),
            edges[0, 0, layer] + (np.arange(z) + 0.5) * 5000 / z,
        )
        totals = np.stack(
            [
                np.bincount(cells, weights=v, minlength=air.size)
                for v in (n, n * m)
            ]
        )
        if base is None:
            base = totals
        np.testing.assert_allclose(totals, base, rtol=1e-13, atol=0)
    with pytest.raises(ValueError, match="positive integer"):
        release(edges, air, 1e8, 2, 0)


def test_cloud_time_weight_and_cancellation():
    """Two populations can have identical integrated exposure in different cells."""
    b = np.ones((3, 2, 1, 1))
    a = b.copy()
    a[1, :, 0, 0] = [0, 2]
    cloud = np.ones_like(b)
    cloud[0] = 0
    weight = integrate_weights(cloud)
    metrics = differences(a, b, weight)
    assert metrics["cloud_cell_time_l1"] == pytest.approx(2 / 3)
    assert metrics["cloud_time_signed_bias"] == 0
    assert metrics["cell_l1"] == 0
    cloud[1, 0] = 0
    metrics = differences(a, b, integrate_weights(cloud))
    assert metrics["cloud_time_signed_bias"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="positive"):
        differences(a, b, cloud * 0)


def test_squared_bias_excludes_within_seed_variation():
    """The estimate may be negative when sampling obscures a small difference."""
    b = np.ones(4)
    assert independent_squared_bias([b, -b], b, 1) == -1
    assert independent_squared_bias([2 * b] * 4, b, 1) == 4
