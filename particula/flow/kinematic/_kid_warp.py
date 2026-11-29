"""Direct float64 KiD-A point winds on Warp CPU and CUDA devices."""

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

if TYPE_CHECKING:
    F = Any
    M = Any
else:
    F = wp.float64
    M = wp.array2d(dtype=wp.float64)

PI = wp.constant(wp.float64(np.pi))


@wp.func
def density(z: F, table: M):
    """Linear interpolation of the uniformly spaced source density levels."""
    dz = table[1, 0] - table[0, 0]
    k = wp.clamp(int(wp.floor((z - table[0, 0]) / dz)), 0, table.shape[0] - 2)
    slope = (table[k + 1, 4] - table[k, 4]) / dz
    return table[k, 4] + slope * (z - table[k, 0]), slope


@wp.kernel
def cumulus(points: M, table: M, out: M, peak: F, shear: F):
    i = wp.tid()
    x = points[i, 0] - F(4500.0)
    z = points[i, 2]
    rho, _ = density(z, table)
    phase = PI * wp.clamp(x / F(1800.0), F(-0.5), F(0.5))
    h = wp.sin(phase)
    hx = F(0.0)
    if wp.abs(x) < F(900.0):
        hx = PI / F(1800.0) * wp.cos(phase)
    m = PI / F(3400.0)
    angle = m * z
    if z >= F(1700.0):
        m = PI / F(2000.0)
        angle = PI / F(2.0) + m * (z - F(1700.0))
    v = F(0.0)
    vz = F(0.0)
    if z < F(2700.0):
        v = wp.sin(angle)
        vz = m * wp.cos(angle)
    amp = peak * F(1800.0) / PI
    out[i, 0] = (-amp * h * vz + shear * z / F(7290000.0)) / rho
    out[i, 1] = F(0.0)
    out[i, 2] = amp * hx * v / rho


@wp.kernel
def stratocumulus(points: M, table: M, out: M, peak: F):
    i = wp.tid()
    z = points[i, 2]
    rho, _ = density(z, table)
    phase = F(2.0) * PI * (points[i, 0] % F(1500.0)) / F(1500.0)
    angle = PI * z / F(1500.0)
    out[i, 0] = F(0.5) * peak * wp.cos(phase) * wp.cos(angle) / rho
    out[i, 1] = F(0.0)
    out[i, 2] = F(0.0)
    if z < F(1500.0):
        out[i, 2] = peak * wp.sin(phase) * wp.sin(angle) / rho


def sample(kernel, table, points, device, parameters):
    """Launch a field kernel with its source sounding and scalar controls."""
    device = wp.get_device("cpu" if device == "warp:cpu" else device)
    if not len(points):
        return np.empty_like(points)
    positions = wp.array(np.ascontiguousarray(points), dtype=F, device=device)
    profile = wp.array(table.copy(), dtype=F, device=device)
    out = wp.empty(positions.shape, dtype=F, device=device)
    wp.launch(
        kernel,
        len(points),
        [positions, profile, out, *parameters],
        device=device,
    )
    return out.numpy()
