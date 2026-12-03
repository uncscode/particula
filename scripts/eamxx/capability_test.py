"""Regression checks for exposed particle histories and spatial correlations."""

import numpy as np
from particula.coupling.eamxx_split import mix_positions
from scripts.eamxx.capability_columns import cloud_crossing, vapor_crossing
from scripts.eamxx.capability_horizontal import horizontal_dispersion


def test_global_ids_survive_rank_local_reordering():
    """A rank's row order cannot change its stochastic pressure trajectory."""
    edges = np.broadcast_to([70000.0, 80000.0, 90000.0], (2, 1, 3))
    pm = (edges[..., 1:] + edges[..., :-1]) / 2
    field = np.full(pm.shape, 120.0)
    p = np.array(
        [[0.0, 0.0, 79000.0], [30000.0, 0, 82000.0], [2500.0, 0, 80500.0]]
    )
    ids = np.array([2, 0])
    part = p[ids].copy()
    parameters = (pm, edges, field, 100, 11, "2000-07-24-62500")
    mix_positions(p, *parameters)
    mix_positions(part, *parameters, particle_ids=ids)
    np.testing.assert_array_equal(part, p[ids])


def test_residence_and_encounter_controls():
    """Endpoint uptake can miss both a donor and a cloud encounter."""
    runs = vapor_crossing()["runs"]
    assert runs[0]["donor_relative_l1"] > 0.9
    assert max(r["donor_relative_l1"] for r in runs[1::2]) < 1e-12
    for seed in (None, 412):
        coarse = cloud_crossing(seed)["runs"][0]
        assert coarse["endpoint_ever_activated"] < coarse["true_ever_activated"]


def test_relative_dispersion_and_plume_radius():
    """Independent particle kicks broaden a compact plume in the shear test."""
    cases = horizontal_dispersion()["runs"]
    for measure in ("pair_rms_m", "plume_rms_radius_m"):
        reference = cases["fine12800"][300][measure]
        np.testing.assert_allclose(
            cases["correlated"][300][measure], reference, rtol=0.15
        )
        assert cases["independent"][300][measure] > 1.5 * reference
