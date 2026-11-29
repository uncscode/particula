"""Direct Warp uniform-wind and sounding interpolation kernels."""

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from particula.execution._condensation_ode_kernels import (
    FloatMatrix,
    FloatVector,
)

if TYPE_CHECKING:
    F = Any
else:
    F = wp.float64


def _array(values, device, dtype=F):
    return wp.array(np.ascontiguousarray(values), dtype=dtype, device=device)


@wp.kernel
def _uniform(row: FloatVector, out: FloatMatrix):
    i, j = wp.tid()  # type: ignore[misc]  # two-dimensional launch
    out[i, j] = row[j]


def uniform_sample(n, row, device):
    """Sample uniform forcing on the selected device."""
    out = wp.empty((n, 6), dtype=F, device=device)
    wp.launch(_uniform, (n, 6), [_array(row, device), out], device=device)
    return out.numpy()


@wp.func
def _interp(table: FloatMatrix, z: F, col: int):
    hi = table.shape[0] - 1
    lo = int(0)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if table[mid, 0] <= z:
            lo = mid
        else:
            hi = mid
    f = wp.clamp(
        (z - table[lo, 0]) / (table[hi, 0] - table[lo, 0]),
        F(0.0),
        F(1.0),
    )
    return table[lo, col] + f * (table[hi, col] - table[lo, col])


@wp.kernel
def _profile(
    table: FloatMatrix,
    query: FloatMatrix,
    out: FloatMatrix,
):
    i = wp.tid()
    u = _interp(table, query[i, 1], 1) / query[i, 2]
    out[i, 0] = u
    out[i, 1] = _interp(table, query[i, 1], 2)
    out[i, 2] = u * query[i, 3]
    for j in range(3, 6):
        out[i, j] = _interp(table, query[i, 0], j)


def profile_sample(s, z, eta, jac, gradient, device):
    """Interpolate wind and thermodynamics using the explicit device."""
    table = np.column_stack(
        (s.height, s.east, s.north, s.temperature, s.pressure, s.vapor)
    )
    query = np.column_stack((z, eta, jac, gradient))
    out = wp.empty((len(z), 6), dtype=F, device=device)
    wp.launch(
        _profile,
        len(z),
        [_array(table, device), _array(query, device), out],
        device=device,
    )
    return out.numpy()
