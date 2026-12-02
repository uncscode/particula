"""Pressure metric, reproducibility and statistical column controls."""

import numpy as np
import pytest
from particula.coupling.eamxx_dispersion import (
    mix_pressure,
    pressure_diffusivity,
)
from scripts.eamxx.dispersion_columns import gradient_plume, puff, well_mixed


def test_column_controls():
    """Exercise the live update with constant and vertically varying fields."""
    puff()
    well_mixed()
    gradient_plume()


def test_pressure_metric_and_geometry():
    """Local density changes pressure variance quadratically."""
    edges = np.array([[50.0, 150.0, 450.0]])
    dz = np.array([[10.0, 15.0]])
    np.testing.assert_array_equal(
        pressure_diffusivity(edges, dz, dz * 0 + 2), [[200.0, 800.0]]
    )
    for bad_dz, bad_k in [(dz * 0, dz), (dz, -dz), (dz, dz * np.nan)]:
        with pytest.raises(ValueError, match="SHOC"):
            pressure_diffusivity(edges, bad_dz, bad_k)


def test_ids_reflection_and_inactive_columns():
    """Keep particle draws on permutation/subset and reflect overshoots."""
    edges = np.array([[0.0, 50.0, 100.0], [10.0, 60.0, 110.0]])
    mid = (edges[:, :-1] + edges[:, 1:]) / 2
    d = np.array([[100.0, 80.0], [0.0, 0.0]])
    ids = np.arange(64)
    p = np.tile([0.01, 109.99], 32)
    col = ids % 2

    def walk(which, seed):
        return mix_pressure(
            p[which], col[which], ids[which], edges, mid, d, 100, seed, 61200
        )

    initial = walk(ids, 11)
    subset = ids[::-3]
    np.testing.assert_array_equal(walk(subset, 11), initial[subset])
    np.testing.assert_array_equal(walk(ids, 11), initial)
    np.testing.assert_array_equal(initial[col == 1], p[col == 1])
    assert not np.array_equal(initial, walk(ids, 29))
    assert np.all((initial >= edges[col, 0]) & (initial < edges[col, -1]))
    np.testing.assert_array_equal(walk(ids[:0], 11), p[:0])


def test_restart_configuration(tmp_path):
    """Legacy checkpoints can resume resolved-only, and seeded ones bind the seed."""
    from types import SimpleNamespace

    from particula.coupling.eamxx_split import ParticleExchange

    stamp = "2000-07-24-61200"
    state = dict(
        version=2,
        timestamp=stamp,
        uptake_basis="surface",
        feedback="off",
        config=np.array([1.0]),
        count=np.ones(1),
        mass=np.ones(1),
        position=np.ones((1, 3)),
        pressure=np.array([[[1.0, 2.0]]]),
        velocity=np.zeros((1, 1, 2, 3)),
    )
    path = tmp_path / f"split-{stamp}.npz"
    exchange = SimpleNamespace(
        directory=tmp_path,
        uptake_basis="surface",
        feedback="off",
        grid=SimpleNamespace(shape=(1, 1)),
        vertical_mixing_seed=-1,
        config=lambda: state["config"],
    )
    np.savez(path, **state)
    ParticleExchange.restore(exchange, stamp)
    exchange.vertical_mixing_seed = 11
    with pytest.raises(ValueError, match="does not match"):
        ParticleExchange.restore(exchange, stamp)
    np.savez(path, **(state | dict(version=3, vertical_mixing_seed=11)))
    ParticleExchange.restore(exchange, stamp)
    exchange.vertical_mixing_seed = 29
    with pytest.raises(ValueError, match="does not match"):
        ParticleExchange.restore(exchange, stamp)
