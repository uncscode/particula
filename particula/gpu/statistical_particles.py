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
    shapes = {
        field_name: host_array.shape
        for field_name, host_array in arrays.items()
    }
    device_arrays = {
        field_name: wp.array(
            np.ascontiguousarray(host_array).reshape(-1),
            device=device,
            copy=True,
        )
        for field_name, host_array in arrays.items()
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
        field_name: device_array.numpy().reshape(data.shapes[field_name])
        for field_name, device_array in data.arrays.items()
    }
    return _unpack_statistical_state(data.header, arrays)
