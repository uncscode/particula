"""Direct float64 evaluation of the linear mountain wind on Warp CPU/CUDA."""

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

if TYPE_CHECKING:
    Matrix = Any
    F = Any
else:
    Matrix = wp.array2d(dtype=wp.float64)
    F = wp.float64


@wp.kernel
def _velocity(
    xyz: Matrix,
    out: Matrix,
    speed: F,
    wavelength: F,
    k: F,
    m: F,
    amplitude: F,
    propagating: bool,
):
    i = wp.tid()
    x = xyz[i, 0] % wavelength
    if x < F(0.0):
        x += wavelength
    phase = k * x
    height = xyz[i, 2]
    if propagating:
        wave = amplitude * wp.sin(phase + m * height)
        out[i, 0] = speed + m * wave
        out[i, 2] = -k * wave
    else:
        decay = amplitude * wp.exp(-m * height)
        out[i, 0] = speed + m * decay * wp.cos(phase)
        out[i, 2] = -k * decay * wp.sin(phase)
    out[i, 1] = F(0.0)


def sample(wave, xyz, device):
    """Evaluate the wave at N host positions on the selected Warp device."""
    selected = wp.get_device("cpu" if device == "warp:cpu" else device)
    if len(xyz) == 0:
        return np.empty_like(xyz)
    points = wp.array(np.ascontiguousarray(xyz), dtype=F, device=selected)
    out = wp.empty(xyz.shape, dtype=F, device=selected)
    m2 = wave.vertical_wavenumber_squared
    wp.launch(
        _velocity,
        dim=len(xyz),
        inputs=[
            points,
            out,
            wave.wind_speed,
            wave.wavelength,
            2 * np.pi / wave.wavelength,
            np.sqrt(abs(m2)),
            wave.wind_speed * wave.ridge_amplitude,
            m2 >= 0,
        ],
        device=selected,
    )
    return out.numpy()
