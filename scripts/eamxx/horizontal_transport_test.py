"""Controls for local release weighting and periodic transport diagnostics."""

import numpy as np
from particula.coupling.eamxx_split import cell_ids, release
from scripts.eamxx.horizontal_replay import placement_weights
from scripts.eamxx.measure_horizontal import (
    exact_translation,
    horizontal_metrics,
    translation_control,
)


def test_initial_placement():
    """Alternate weights conserve each layer and use one common set of paths."""
    air = np.ones((10, 10, 2))
    edges = np.broadcast_to([80000.0, 85000.0, 90000.0], (10, 10, 3))
    p, w, _ = release(edges, air, 1e8, 12, 4)
    cells = cell_ids(p, edges)
    uniform, gaussian, limited, central = placement_weights(p, w, cells, air)
    goal = np.bincount(cells, weights=w)
    for variant in (uniform, gaussian, limited, central):
        np.testing.assert_allclose(
            np.bincount(cells, weights=variant), goal, rtol=2e-13, atol=0
        )
        assert variant.min() >= 0
    assert np.count_nonzero(central) * 4 == len(w)
    assert not np.allclose(gaussian, uniform)
    assert not np.allclose(limited, uniform)


def test_periodic_transport_control():
    """An exact fractional translation crosses both seams with known signs."""
    a = np.zeros((10, 10))
    a[9, 0] = 1
    b = exact_translation(a, [1.25, -0.5])
    np.testing.assert_array_equal(
        b[[0, 1]][:, [9, 0]], [[0.375, 0.375], [0.125, 0.125]]
    )
    np.testing.assert_allclose(b.sum(), 1)
    moments = horizontal_metrics(np.roll(a, (2, -1), axis=(0, 1)), a)
    np.testing.assert_allclose(
        moments["centroid_difference_xy_m"], [10000, -5000]
    )
    result = translation_control(a)
    assert result["final_column_l1"] < 1e-12
