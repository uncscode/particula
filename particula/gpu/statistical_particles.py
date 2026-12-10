"""Explicit transfers for statistical storage on Warp CPU and CUDA."""

from dataclasses import dataclass

import numpy as np
import warp as wp

from particula.gpu.conversion import _validate_device
from particula.particles.statistical_archive import pack, unpack


@dataclass(frozen=True)
class WarpStatisticalParticleData:
    """Owned device arrays with the native schema and original array shapes."""

    header: dict
    arrays: dict
    shapes: dict
    device: str


def to_warp_statistical_particles(data, *, device):
    """Upload statistical state without sampling or converting numeric
    precision.
    """
    _validate_device(wp, device)
    header, arrays = pack(data)
    # Flatten to support scalar fields, empty boxes and arbitrary rank in Warp.
    shapes = {k: v.shape for k, v in arrays.items()}
    device_arrays = {
        k: wp.array(
            np.ascontiguousarray(v).reshape(-1), device=device, copy=True
        )
        for k, v in arrays.items()
    }
    return WarpStatisticalParticleData(
        header, device_arrays, shapes, str(wp.get_device(device))
    )


def from_warp_statistical_particles(data):
    """Synchronize and return an independently owned native CPU population."""
    arrays = {
        k: v.numpy().reshape(data.shapes[k]) for k, v in data.arrays.items()
    }
    return unpack(data.header, arrays)
