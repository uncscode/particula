"""Resident particle binding and signed transfers for forced water parcels.

Packed classes follow box order, then increasing class ID. Only accepted
steps may update the ledger. Publication writes to a detached mass tensor.
"""

import math

import warp as wp

from particula.dynamics.parcel import LATENT
from particula.execution._condensation_ode_kernels import (
    FloatMatrix,
    FloatTensor,
    FloatVector,
    IntVector,
)
from particula.gpu.kernels._forced_air import _accumulate
from particula.gpu.kernels.parcel import F

# Round each extensive increment before applying compensated summation.
wp.set_module_options({"enable_backward": False, "fuse_fp": False})
_SPHERE = wp.constant(F(4 * math.pi / 3))


@wp.kernel
def check_binding(
    actual: FloatVector, expected: FloatVector, status: IntVector
):
    """Flag any mismatch with the validated flat float64 mirror."""
    i = wp.tid()
    if actual[i] != expected[i]:
        wp.atomic_max(status, 0, 1)


@wp.kernel
def check_int_binding(
    actual: IntVector, expected: IntVector, status: IntVector
):
    """Flag any mismatch with the validated flat int32 mirror."""
    i = wp.tid()
    if actual[i] != expected[i]:
        wp.atomic_max(status, 0, 1)


@wp.kernel
def pack(
    masses: FloatTensor,
    population: FloatMatrix,
    box: IntVector,
    slot: IntVector,
    dry_lane: int,
    liquid_lane: int,
    dry_density: F,
    initial: FloatVector,
    counts: FloatVector,
    dry_r3: FloatVector,
    dry: FloatVector,
):
    """Gather occupied water (kg/particle), counts, and dry radii (m³, m)."""
    i = wp.tid()
    b = box[i]
    s = slot[i]
    cube = masses[b, s, dry_lane] / (_SPHERE * dry_density)
    initial[i] = masses[b, s, liquid_lane]
    counts[i] = population[b, s]
    dry_r3[i] = cube
    dry[i] = wp.cbrt(cube)


@wp.func
def _record(
    sums: FloatMatrix, correction: FloatMatrix, row: int, i: int, value: F
):
    """Accumulate one accepted contribution to a packed class."""
    total, residual = _accumulate(sums[row, i], correction[row, i], value)
    sums[row, i] = total
    correction[row, i] = residual


@wp.kernel
def accumulate(
    offsets: IntVector,
    counts: FloatVector,
    start: FloatVector,
    water: FloatVector,
    sums: FloatMatrix,
    correction: FloatMatrix,
):
    """Record heating (J) and cooling (J) in two rows.

    Start and end water are kg per particle. Split the signed heat before
    summing over accepted steps so reversals retain both contributions.
    """
    b = wp.tid()
    for i in range(offsets[b], offsets[b + 1]):  # type: ignore[operator]
        gain = counts[i] * (water[i] - start[i])
        heat = F(LATENT) * gain
        _record(sums, correction, 0, i, wp.max(heat, F(0.0)))
        _record(sums, correction, 1, i, wp.min(heat, F(0.0)))


@wp.kernel
def finish(
    offsets: IntVector,
    slot: IntVector,
    initial: FloatVector,
    counts: FloatVector,
    water: FloatVector,
    liquid_lane: int,
    sums: FloatMatrix,
    correction: FloatMatrix,
    masses: FloatTensor,
    class_gain: FloatVector,
    class_pos: FloatVector,
    class_neg: FloatVector,
    vapor: FloatVector,
    pos: FloatVector,
    neg: FloatVector,
    net: FloatVector,
):
    """Scatter occupied water and reduce signed transfers in class ID order.

    One thread per box leaves dry cores and padding intact in the clone.
    Vapor change (kg) is opposite to liquid gain. Net heat (J) includes
    signed cooling. Empty groups write zero for every box total.
    """
    b = wp.tid()
    gain = F(0.0)
    gain_error = F(0.0)
    heating = F(0.0)
    heating_error = F(0.0)
    cooling = F(0.0)
    cooling_error = F(0.0)
    for i in range(offsets[b], offsets[b + 1]):  # type: ignore[operator]
        masses[b, slot[i], liquid_lane] = water[i]
        # Match the actual represented inventory even after a reversal.
        delta = counts[i] * (water[i] - initial[i])
        positive = sums[0, i] + correction[0, i]
        negative = sums[1, i] + correction[1, i]
        class_gain[i] = delta
        class_pos[i] = positive
        class_neg[i] = negative
        gain, gain_error = _accumulate(gain, gain_error, delta)
        heating, heating_error = _accumulate(heating, heating_error, positive)
        cooling, cooling_error = _accumulate(cooling, cooling_error, negative)
    vapor[b] = -(gain + gain_error)
    pos[b] = heating + heating_error
    neg[b] = cooling + cooling_error
    net[b] = -F(LATENT) * vapor[b]
