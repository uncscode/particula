"""Analytic column controls for the pressure-coordinate turbulent walk."""

import numpy as np
from particula.coupling.eamxx_dispersion import (
    mix_pressure,
    pressure_diffusivity,
)


def puff():
    """Measure still-air growth and displacement after a 100-second release."""
    n = 32768
    ids = np.arange(n)
    edges = np.linspace(30000, 90000, 21)[None, :]
    mid = (edges[:, 1:] + edges[:, :-1]) / 2
    metric = 10.0  # Pa/m
    k = 4.0  # m²/s
    d = pressure_diffusivity(
        edges, np.diff(edges) / metric, np.full_like(mid, k)
    )
    t = 100.0
    p0 = np.full(n, 60000.0)
    p = mix_pressure(p0, ids * 0, ids, edges, mid, d, t, 11, 100)
    z = (p0 - p) / metric
    target = 2 * k * t
    observed = z.var(ddof=1)
    mean = z.mean()
    np.testing.assert_array_less(
        abs(observed / target - 1), 5 * np.sqrt(2 / (n - 1))
    )
    np.testing.assert_array_less(abs(mean), 5 * np.sqrt(target / n))
    return dict(
        n=n,
        seconds=t,
        expected_variance_m2=target,
        variance_m2=float(observed),
        mean_displacement_m=float(mean),
    )


def well_mixed():
    """Preserve constant number/kg through gradients of both K and density."""
    n = 32768
    ids = np.arange(n)
    nz = 12
    # Equal geometric layer thickness, air mass per metre increases downward.
    dz = np.full((1, nz), 30.0)
    metric = np.linspace(6.0, 12.0, nz)[None, :]
    edges = 80000 + np.concatenate(([0.0], np.cumsum(dz * metric)))[None, :]
    mid = (edges[:, 1:] + edges[:, :-1]) / 2
    eddy = 2 + 13 * np.sin(np.linspace(0, np.pi, nz))[None, :] ** 2
    d = pressure_diffusivity(edges, dz, eddy)
    span = edges[0, -1] - edges[0, 0]
    p = edges[0, 0] + span * (ids + 0.5) / n
    initial = p.copy()
    for clock in range(100, 601, 100):
        p = mix_pressure(p, ids * 0, ids, edges, mid, d, 100, 29, clock)
    probability = np.diff(edges[0]) / span
    counts = np.histogram(p, edges[0])[0]
    scores = (counts - n * probability) / np.sqrt(
        n * probability * (1 - probability)
    )
    np.testing.assert_equal(counts.sum(), n)
    np.testing.assert_array_less(abs(scores).max(), 5)
    crossed = np.mean(
        np.searchsorted(edges[0], p) != np.searchsorted(edges[0], initial)
    )
    np.testing.assert_array_less(0.5, crossed)
    return dict(
        n=n,
        seconds=600,
        max_bin_standard_errors=float(abs(scores).max()),
        final_fraction_changed_layer=float(crossed),
        expected_count=(n * probability).tolist(),
        observed_count=counts.tolist(),
    )


def _column_reference(edges, mid, d, cells, elapsed):
    """Conservative finite-volume solution of dq/dt = d/dp(D dq/dp)."""
    faces = np.linspace(edges[0], edges[-1], cells + 1)
    dp = faces[1] - faces[0]
    centers = (faces[1:] + faces[:-1]) / 2
    coefficient = np.interp(faces[1:-1], mid, d)
    q = ((centers >= 81200) & (centers < 81500)).astype(float)
    steps = int(np.ceil(elapsed * coefficient.max() / (0.4 * dp**2)))
    factor = elapsed / steps / dp**2
    for _ in range(steps):
        # Exterior face fluxes vanish. Each interior flux cancels by pairs.
        transfer = factor * coefficient * np.diff(q)
        q[:-1] += transfer
        q[1:] -= transfer
    return np.histogram(centers, edges, weights=q / q.sum())[0]


def gradient_plume():
    """Test transient redistribution against an independent pressure PDE."""
    n = 65536
    ids = np.arange(n)
    edges = np.linspace(80000, 83600, 13)[None, :]
    mid = (edges[:, 1:] + edges[:, :-1]) / 2
    dz = np.linspace(50.0, 25.0, 12)[None, :]
    eddy = np.linspace(2.0, 15.0, 12)[None, :]
    d = pressure_diffusivity(edges, dz, eddy)
    elapsed = 200.0
    p0 = 81200 + 300 * (ids + 0.5) / n
    p = mix_pressure(p0, ids * 0, ids, edges, mid, d, elapsed, 47, 200)
    observed = np.histogram(p, edges[0])[0] / n
    reference = _column_reference(edges[0], mid[0], d[0], 480, elapsed)
    coarse = _column_reference(edges[0], mid[0], d[0], 240, elapsed)
    difference = float(abs(np.cumsum(observed - reference)).max())
    grid_change = float(abs(np.cumsum(reference - coarse)).max())
    np.testing.assert_array_less(grid_change, 0.001)
    np.testing.assert_array_less(difference, 0.01)
    return dict(
        n=n,
        seconds=elapsed,
        max_cumulative_fraction_difference=difference,
        max_reference_refinement_change=grid_change,
        particle_layer_fraction=observed.tolist(),
        reference_layer_fraction=reference.tolist(),
    )
