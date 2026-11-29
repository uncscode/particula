"""Direct float64 point evaluation of the paper-era ICMW8 eddy."""

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from particula.flow.profiles import _CP_D, _P_REF, _RD, _RV

if TYPE_CHECKING:
    Matrix = Any
    F = Any
else:
    Matrix = wp.array2d(dtype=wp.float64)
    F = wp.float64

_PI = wp.constant(wp.float64(np.pi))
_EXP = wp.constant(wp.float64(_CP_D / _RD))
_PREF = wp.constant(wp.float64(_P_REF))


@wp.kernel
def _velocity(
    xyz: Matrix,
    wind: Matrix,
    width: F,
    depth: F,
    nominal: F,
    theta: F,
    surface_temperature: F,
    lapse: F,
    gas_constant: F,
):
    i = wp.tid()
    # Match NumPy remainder for negative eastings.
    x = xyz[i, 0] % width
    if x < F(0.0):
        x += width
    z = xyz[i, 2]
    phase = F(2.0) * _PI * x / width
    vertical = _PI * z / depth
    temperature = surface_temperature - lapse * z
    p = _PREF * wp.pow(temperature / theta, _EXP)
    rho_d = p / (gas_constant * temperature)
    wind[i, 0] = (
        nominal * width / depth * wp.cos(phase) * wp.cos(vertical) / rho_d
    )
    wind[i, 1] = F(0.0)
    w = F(0.0)
    if z != depth:
        w = F(2.0) * nominal * wp.sin(phase) * wp.sin(vertical) / rho_d
    wind[i, 2] = w


def sample(eddy, xyz, device):
    """Launch the full point evaluator and return the requested host sample."""
    selected = wp.get_device("cpu" if device == "warp:cpu" else device)
    if len(xyz) == 0:
        return np.empty_like(xyz)
    points = wp.array(np.ascontiguousarray(xyz), dtype=F, device=selected)
    out = wp.empty(xyz.shape, dtype=F, device=selected)
    profile = eddy.profile
    wp.launch(
        _velocity,
        len(xyz),
        inputs=[
            points,
            out,
            eddy.width,
            eddy.depth,
            eddy.nominal_speed,
            profile.potential_temperature,
            profile._surface_temperature,
            profile._lapse,
            _RD + _RV * profile.vapor_mixing_ratio,
        ],
        device=selected,
    )
    return out.numpy()
