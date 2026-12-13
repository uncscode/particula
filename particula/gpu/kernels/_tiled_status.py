"""Block-uniform decisions for Warp kernels sharing a device status flag."""

from typing import no_type_check

import warp as wp


@no_type_check
@wp.func
def block_status(status: wp.array(dtype=wp.int32), index: int, tid: int):
    """Sample once per block, even when another block is reporting failure."""
    value = wp.int32(0)
    if tid == 0:
        # Atomic read paired with concurrent atomic_min/atomic_max writers.
        value = wp.atomic_add(status, index, wp.int32(0))
    return wp.tile_sum(wp.tile(value))[0]
