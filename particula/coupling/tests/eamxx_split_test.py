"""Analytic trajectory and local phase-exchange checks for the EAMxx split."""

import numpy as np
import pytest
from particula.coupling.eamxx_grid import advect
from particula.coupling.eamxx_split import (
    LENGTH,
    advance_positions,
    cell_ids,
    exchange_material,
    exchange_seconds,
    sample_velocity,
)


def test_one_cell_translation():
    """Two half-cell moves preserve all continuous offsets and plume width."""
    shape = (10, 2, 3)
    edges = np.broadcast_to([0.0, 100.0, 200.0, 300.0], (*shape[:2], 4))
    pm = (edges[..., 1:] + edges[..., :-1]) / 2
    velocity = np.zeros((*shape, 3))
    velocity[..., 0] = 25
    position = np.column_stack(
        (
            45000 + (np.arange(64) + 0.5) * 5000 / 64,
            np.full(64, 1000.0),
            np.full(64, 150.0),
        )
    )
    frame = (pm, velocity)
    mid = advance_positions(position, frame, frame, 100, 25)
    final = advance_positions(mid, frame, frame, 100, 25)
    np.testing.assert_array_equal(final, position + [5000, 0, 0])
    np.testing.assert_array_equal(cell_ids(final, edges), 1)
    air = np.ones((10, 1, 1))
    q = np.zeros((*air.shape, 1))
    q[9] = 1
    for _ in range(2):
        q, _ = advect(q, air, air, (air / 2, air * 0, air * 0))
    np.testing.assert_array_equal(q[[9, 0, 1]].ravel(), [0.25, 0.5, 0.25])


def test_time_varying_vertical_shear():
    """Integrate a linear shear and nonzero pressure velocity analytically."""
    # Each column has different pressure levels. At a given particle pressure
    # wind is linear in x, y or p and the host endpoint fields vary in time.
    x, y = np.meshgrid(
        np.arange(5) * 10000 + 5000, np.arange(4) * 12500 + 6250, indexing="ij"
    )
    p = (
        np.array([30000, 50000, 70000, 90000])[None, None, :]
        + (x / 100 + y / 80)[..., None]
    )
    omega = 3.0
    v = np.zeros((*p.shape, 3))
    v[..., 0] = 4 + 0.0003 * (p - 50000)
    v[..., 2] = omega
    pos = np.array([[21000.0, 20000.0, 49993.0], [24000.0, 21000.0, 66011.0]])
    other = v.copy()
    other[..., 0] += 2.0
    h = 100.0
    actual = advance_positions(pos, (p, v), (p, other), h, 25)
    expected = pos.copy()
    expected[:, 0] += h * (
        4 + 0.0003 * (pos[:, 2] + h * omega / 2 - 50000) + 1.0
    )
    expected[:, 2] += h * omega
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-11)
    v[..., 1] = (x / 10000 + y / 12500)[..., None]
    np.testing.assert_allclose(
        sample_velocity(pos, p, v)[:, 1], pos[:, 0] / 10000 + pos[:, 1] / 12500
    )


def test_moving_interfaces_and_unequal_particle_weights():
    """Locate by physical pressure, allocate vapor locally and preserve count."""
    edges = np.array([[[100, 200, 300]], [[100, 250, 300]]], dtype=float)
    pos = np.array(
        [[LENGTH - 1, 10, 220], [1, 10, 220], [-1, 10, 225]], dtype=float
    )
    np.testing.assert_array_equal(cell_ids(pos, edges), [2, 1, 2])
    with pytest.raises(ValueError, match="outside"):
        cell_ids(np.array([[0, 0, 301.0]]), edges)
    cells = np.array([1, 1, 0])
    weight = np.array([1.0, 3.0, 1.0])
    mass = np.array([2.0, 1.0, 4.0])
    air = np.array([2.0, 6.0, 3.0])
    vapor = np.array([1.0, 2.0, 3.0])
    new, remaining, gain = exchange_material(
        cells, weight, mass, vapor, air, 1, np.log(2), "occupied"
    )
    np.testing.assert_allclose(remaining, [0.5, 1, 3])
    np.testing.assert_allclose(weight * (new - mass), [1.5, 4.5, 1])
    np.testing.assert_allclose(gain, (vapor - remaining) * air)
    np.testing.assert_allclose(weight @ (new - mass), gain.sum())


def test_surface_uptake_normalization_and_particle_splitting():
    """Both the rate and phase allocation use actual represented seed area."""
    from particula.coupling.eamxx_split import SEED_MASS

    # Half of the reference area from each size, with eightfold mass and
    # fourfold surface area per large seed. Total equals the reference.
    n = np.array([5e7, 1.25e7])
    m = SEED_MASS * np.array([1.0, 8.0])
    gas = np.array([1e-9])
    new, remaining, gain = exchange_material(
        np.zeros(2, int), n, m, gas, np.ones(1), 1, np.log(2), "surface"
    )
    np.testing.assert_allclose(remaining, gas / 2, rtol=1e-14, atol=0)
    np.testing.assert_allclose(
        n * (new - m), np.repeat(gain / 2, 2), rtol=1e-14, atol=0
    )
    duplicated, gas2, _ = exchange_material(
        np.zeros(4, int),
        np.repeat(n / 2, 2),
        np.repeat(m, 2),
        gas,
        np.ones(1),
        1,
        np.log(2),
        "surface",
    )
    np.testing.assert_allclose(
        duplicated, np.repeat(new, 2), rtol=1e-14, atol=0
    )
    np.testing.assert_array_equal(gas2, remaining)


def test_particle_weighted_optical_properties():
    """Combine extinction and scattering moments for two different radii."""
    from types import SimpleNamespace

    from particula.coupling.eamxx_split import DENSITY, ParticleExchange

    class OpticalControl:
        def layer_properties(self, radius, column):
            np.testing.assert_allclose(radius[:, 0], [50e-9, 200e-9], atol=0)
            np.testing.assert_allclose(column[:, 0], [1.0, 2.0])
            ext = np.broadcast_to(
                np.array([1.0, 3.0])[:, None, None], (2, 14, 1)
            )
            ssa = np.broadcast_to(
                np.array([0.8, 0.4])[:, None, None], ext.shape
            )
            g = np.broadcast_to(np.array([0.1, 0.6])[:, None, None], ext.shape)
            return ext, ssa, g, np.ones((2, 16, 1))

    air = np.ones((1, 1, 2))
    radius = np.array([50e-9, 200e-9])
    material = 4 * np.pi / 3 * radius**3 * DENSITY
    results = ParticleExchange.diagnose(
        SimpleNamespace(feedback="both", area=3.0, optics=OpticalControl()),
        np.array([1, 1]),
        np.array([3.0, 6.0]),
        material,
        air,
        air * 0.9,
        air * 290,
    )
    np.testing.assert_allclose(results["nccn"].ravel(), [0.0, 6.0 / 0.9])
    np.testing.assert_allclose(results["aero_tau_sw"][0, 0, :, 1], 4.0)
    np.testing.assert_allclose(results["aero_ssa_sw"][0, 0, :, 1], 0.5)
    np.testing.assert_allclose(results["aero_g_sw"][0, 0, :, 1], 0.4)
    np.testing.assert_allclose(results["aero_tau_lw"][0, 0, :, 1], 2.0)
    np.testing.assert_array_equal(results["aero_ssa_sw"][0, 0, :, 0], 1.0)


def test_interval_crossing_midnight():
    """Use the actual elapsed interval when the atmospheric date changes."""
    assert (
        exchange_seconds("2000-07-25-00050")
        - exchange_seconds("2000-07-24-86350")
        == 100
    )
    with pytest.raises(ValueError):
        exchange_seconds("2000-07-25-86400")
