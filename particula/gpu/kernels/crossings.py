"""Material-volume crossings for resolved, unit-count particle products."""

from typing import no_type_check

import warp as wp


@no_type_check
@wp.func
def crosses_upward(parent: wp.float64, product: wp.float64, cut: wp.float64):
    """Return whether growth or merger of strictly smaller parents reaches cut.

    All three arguments use the same increasing size coordinate. Native callers
    pass material volume [m³] and use the larger parent for a binary merger.
    """
    return parent < cut and product >= cut


@no_type_check
@wp.func
def _volume(
    masses: wp.array3d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    box: int,
    slot: int,
):
    volume = wp.float64(0.0)
    for lane in range(masses.shape[2]):
        volume += masses[box, slot, lane] / density[lane]
    return volume


@no_type_check
@wp.kernel
def save_volumes(
    masses: wp.array3d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    previous: wp.array2d(dtype=wp.float64),
):
    """Snapshot the material volume [m³] before a physical operation."""
    box, slot = wp.tid()
    previous[box, slot] = _volume(masses, density, box, slot)


@no_type_check
@wp.kernel
def observe_growth(
    masses: wp.array3d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    previous: wp.array2d(dtype=wp.float64),
    cut: wp.float64,
    counts: wp.array2d(dtype=wp.int64),
    failure: wp.array(dtype=wp.int32),
):
    """Compare consecutive substep volumes and count upward passages."""
    box, slot = wp.tid()
    if failure[0] != 0:
        return
    before = previous[box, slot]
    after = _volume(masses, density, box, slot)
    if after < before or not wp.isfinite(after):
        wp.atomic_cas(failure, 0, 0, 14)
        return
    if before > wp.float64(0.0) and crosses_upward(before, after, cut):
        wp.atomic_add(counts, box, 0, wp.int64(1))
    previous[box, slot] = after


@no_type_check
@wp.kernel
def observe_mergers(
    masses: wp.array3d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    previous: wp.array2d(dtype=wp.float64),
    cut: wp.float64,
    counts: wp.array2d(dtype=wp.int64),
    failure: wp.array(dtype=wp.int32),
    pairs: wp.array3d(dtype=wp.int32),
    applied: wp.array(dtype=wp.int32),
):
    """Count applied products whose larger pre-pass parent was below cut."""
    box, event = wp.tid()
    if failure[0] != 0 or event >= applied[box]:
        return
    recipient = pairs[box, event, 0]
    donor = pairs[box, event, 1]
    parent = wp.max(previous[box, recipient], previous[box, donor])
    product = _volume(masses, density, box, recipient)
    if not wp.isfinite(product):
        wp.atomic_cas(failure, 0, 0, 14)
        return
    if crosses_upward(parent, product, cut):
        wp.atomic_add(counts, box, 1, wp.int64(1))
