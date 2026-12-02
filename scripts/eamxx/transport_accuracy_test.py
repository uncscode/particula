"""Independent checks for the transport communication qualification."""

import numpy as np
import pytest
from scripts.eamxx.transport_accuracy import (
    exact_gust,
    hidden_subgrid_wave,
    read_frames,
)
from scripts.eamxx.transport_probes import nest_totals


def test_nested_mass_shares_and_empty_parent():
    """Respect tracer-specific shares and fill empty species by child air."""
    air = np.array([[1, 2], [3, 4], [4, 1], [1, 4]], dtype=float)[..., None]
    mass = np.zeros((*air.shape, 2))
    mass[:2, :, 0, 0] = [[0, 2], [2, 4]]
    mass[2:, :, 0, 1] = [[1, 3], [2, 2]]
    target = np.array([[16, 10], [0, 4]]).reshape(2, 1, 1, 2)
    fit = nest_totals(mass, air, target, 2)
    np.testing.assert_array_equal(fit[:2, :, 0, 0], [[0, 4], [4, 8]])
    np.testing.assert_allclose(fit[:2, :, 0, 1], [[1, 2], [3, 4]])
    np.testing.assert_array_equal(fit[2:, :, 0, 0], 0)
    np.testing.assert_array_equal(fit[2:, :, 0, 1], [[0.5, 1.5], [1, 1]])


def test_translation_observability():
    """Check a known displacement and an unresolved parent-cell wavelength."""
    gust = exact_gust()
    assert gust["80cells_endpoint_winds"]["centroid_displacement_m"] == 0
    for method in ("integrated_600s", "ordered_100s"):
        fine = gust[f"80cells_{method}"]
        assert abs(fine["centroid_displacement_m"] - 3000) < 1
        assert fine["relative_l1"] < gust[f"40cells_{method}"]["relative_l1"]
    hidden = hidden_subgrid_wave()
    assert hidden["fine_l1_if_held_stationary"] == pytest.approx(1.6 / np.pi)
    assert hidden["max_host_mean_difference"] < 2e-14


def test_incomplete_trace_rejected(tmp_path):
    """A missing rank shard cannot silently reduce the comparison domain."""
    with pytest.raises(ValueError, match="expected two ranks"):
        read_frames(tmp_path)
