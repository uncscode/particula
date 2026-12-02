"""Vertical particle diffusion on the hydrostatic EAMxx pressure grid."""

import numpy as np


def pressure_diffusivity(interfaces, thickness, eddy):
    """Convert SHOC layer diffusivity (m²/s) to pressure diffusivity (Pa²/s)."""
    dp = np.diff(interfaces, axis=-1)
    if (
        dp.shape != thickness.shape
        or eddy.shape != dp.shape
        or not all(np.isfinite(a).all() for a in (dp, thickness, eddy))
        or np.any(dp <= 0)
        or np.any(thickness <= 0)
        or np.any(eddy < 0)
    ):
        raise ValueError("invalid SHOC diffusivity or layer geometry")
    return eddy * (dp / thickness) ** 2


def _reflect(p, top, bottom):
    """Fold overshoots into the closed column, keeping the last cell usable."""
    span = bottom - top
    folded = top + span - abs((p - top) % (2 * span) - span)
    return np.where(
        (p >= top) & (p < bottom),
        p,
        np.minimum(folded, np.nextafter(bottom, top)),
    )


def mix_pressure(
    p, columns, ids, interfaces, mid, diffusivity, dt, seed, clock
):
    """Advance pressure by a reflected Itô walk in fixed host columns.

    Inputs are flattened column-by-level arrays in Pa and Pa²/s. Each
    persistent, dense release ID selects a draw independently of row order.
    SHOC coefficients are held fixed over the atmosphere interval (seconds).
    For hydrostatic layers the air mass per Pa is constant, so the required
    mean drift is dD/dp. This yields the scalar flux -D*dq/dp for number/kg.
    """
    if p.size == 0:
        return p.copy()
    top = interfaces[columns, 0]
    bottom = interfaces[columns, -1]
    p = _reflect(p, top, bottom)
    if not diffusivity.any():
        return p
    gaps = np.diff(mid, axis=1)
    slopes = np.diff(diffusivity, axis=1) / gaps
    # Bound rms motion by half of each adjacent mid-level spacing.
    inverse_time = np.max(
        8 * np.maximum(diffusivity[:, :-1], diffusivity[:, 1:]) / gaps**2
    )
    steps = max(1, int(np.ceil(dt * max(0.2, inverse_time))))
    h = dt / steps
    draws = int(ids.max()) + 1
    for substep in range(steps):
        k = np.clip(
            (mid[columns] <= p[:, None]).sum(axis=1) - 1, 0, mid.shape[1] - 2
        )
        lower = mid[columns, k]
        grad = slopes[columns, k]
        delta = np.clip(p - lower, 0, gaps[columns, k])
        d = np.maximum(0, diffusivity[columns, k] + grad * delta)
        drift = np.where(
            (p > mid[columns, 0]) & (p < mid[columns, -1]), grad, 0
        )
        rng = np.random.Generator(np.random.Philox([seed, clock, substep]))
        increment = (
            h * drift + np.sqrt(2 * h * d) * rng.standard_normal(draws)[ids]
        )
        p = _reflect(p + increment, top, bottom)
    return p
