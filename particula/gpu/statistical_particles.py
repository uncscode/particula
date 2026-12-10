"""Explicit transfers for statistical storage on Warp CPU and CUDA."""

from dataclasses import dataclass

import numpy as np
import warp as wp

from particula.gpu.conversion import _validate_device
from particula.particles.statistical_archive import (
    _pack_statistical_state,
    _unpack_statistical_state,
)


@dataclass(frozen=True)
class WarpStatisticalParticleData:
    """Hold the device copy and the host metadata needed to restore a box batch.

    Attributes:
        header: CPU archive metadata, including box IDs and dry species order.
        arrays: Owned, flat Warp arrays keyed by archive field name.
        shapes: Original NumPy shapes, including scalars and empty axes.
        device: Canonical Warp device name on which the arrays reside.
    """

    header: dict
    arrays: dict
    shapes: dict
    device: str


def to_warp_statistical_particles(data, *, device):
    """Copy fitted statistical state to a Warp device at its native precision.

    Args:
        data: Validated native CPU statistical population.
        device: Warp device identifier, for example cpu or cuda:0.

    Returns:
        Warp population owning flattened numeric arrays and host metadata for
        restoring their shapes, including scalars and empty axes.

    Raises:
        ValueError: The source population is invalid.
        RuntimeError: Warp cannot resolve the requested device.
    """
    _validate_device(wp, device)
    header, arrays = _pack_statistical_state(data)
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
    """Download statistical state and reconstruct its native array shapes.

    Args:
        data: Warp statistical population with its upload metadata and original
            shapes.

    Returns:
        Independent CPU statistical population, including box-local
        continuation state.

    Raises:
        ValueError: The reshaped arrays or schema violate the CPU
            representation contract.
    """
    arrays = {
        k: v.numpy().reshape(data.shapes[k]) for k, v in data.arrays.items()
    }
    return _unpack_statistical_state(data.header, arrays)
