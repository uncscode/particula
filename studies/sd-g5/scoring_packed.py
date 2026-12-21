"""Lossless column packing for G5 CUDA bootstrap sums."""

import numpy as np
import warp as wp

_D = wp.float64
_STRIP = 8192
_WIDTH = 16


@wp.func
def _address(p: int, n: int, stripe: int):
    # Each strip occupies the same 128 doubles/path as before. Within a
    # strip, adjacent paths in one stripe are 16 doubles apart.
    base = (p // _STRIP) * _STRIP
    return (
        base * (128 // _WIDTH) + stripe * wp.min(_STRIP, n - base) + (p - base)
    )


@wp.kernel(enable_backward=False)
def _stage(
    data: wp.array3d(dtype=_D),
    start: int,
    scratch: wp.array3d(dtype=_D),
    stages: wp.array(dtype=int),
):
    i, col = wp.tid()
    length = wp.min(data.shape[0] - start, _STRIP)
    if i >= length or col >= 128:
        wp.atomic_max(stages, 8, 1)
        return
    scratch[i, col // 32, col % 32] = data[start + i, col // 32, col % 32]
    if i == length - 1 and col == 127:
        wp.atomic_add(stages, 0, 1)


@wp.kernel(enable_backward=False)
def _pack(
    source: wp.array3d(dtype=_D),
    start: int,
    columns: wp.array(dtype=int),
    packed: wp.array2d(dtype=_D),
    stages: wp.array(dtype=int),
):
    i, slot = wp.tid()
    n = packed.shape[0] // (128 // _WIDTH)
    if i >= wp.min(n - start, _STRIP) or slot >= columns.shape[0]:
        wp.atomic_max(stages, 8, 1)
        return
    col = columns[slot]
    value = source[i, col // 32, col % 32]
    if col >= 32:
        value -= source[i, 0, col % 32]
    if not wp.isfinite(value):
        wp.atomic_max(stages, 8, 1)
        return
    row = _address(start + i, n, slot // _WIDTH)
    packed[row, slot % _WIDTH] = value
    if i == wp.min(n - start, _STRIP) - 1 and slot == columns.shape[0] - 1:
        wp.atomic_add(stages, 1, 1)


def prepare(data, summary, stages, launch, check):
    """Repack the private copies one strip at a time, before heap allocation."""
    scratch = wp.empty((_STRIP, 4, 32), dtype=_D, device=stages.device)
    layouts = []
    count = 0
    for x, stats in zip(data, summary, strict=True):
        # Baseline, then paired differences. With initial +0, even an
        # all-negative-zero column gives exactly +0 in every block.
        extrema = stats[[0, 4, 5, 6], :, 1:3].reshape(128, 2)
        active = np.flatnonzero(np.any(extrema != 0, axis=1))
        columns = wp.array(
            active.astype(np.int32), dtype=int, device=stages.device
        )
        n = x.shape[0]
        packed = x.reshape((n * (128 // _WIDTH), _WIDTH))
        inverse = np.full(128, -1, dtype=np.int32)
        inverse[active] = np.arange(len(active))
        layouts.append(
            (
                columns,
                packed,
                wp.array(inverse, dtype=int, device=stages.device),
            )
        )
        for start in range(0, n, _STRIP):
            length = min(_STRIP, n - start)
            launch(_stage, (length, 128), x, start, scratch, stages)
            launch(
                _pack,
                (length, len(active)),
                scratch,
                start,
                columns,
                packed,
                stages,
            )
            count += 1
    check(stages, [count, count, 0, 0, 0, 0, 0, 0, 0])
    return layouts


@wp.kernel(enable_backward=False)
def _gather(
    rows: int,
    data: wp.array2d(dtype=_D),
    index: wp.array2d(dtype=int),
    size: int,
    work: wp.array3d(dtype=_D),
    stages: wp.array(dtype=int),
    columns: wp.array(dtype=int),
):
    stripe, r, block, lane = wp.tid()
    n = data.shape[0] // (128 // _WIDTH)
    slot = stripe * _WIDTH + lane
    last = (size - 1) // 128
    # The last lane can be padding. Require it even then, independently
    # of the submitted grid and before skipping the unused lanes.
    if (
        stripe == (columns.shape[0] - 1) // _WIDTH
        and r == rows - 1
        and block == last
        and lane == _WIDTH - 1
    ):
        wp.atomic_add(stages, 1, 1)
    if (
        r >= rows
        or block > last
        or lane >= _WIDTH
        or stripe > (columns.shape[0] - 1) // _WIDTH
        or rows > work.shape[0]
        or last >= work.shape[1]
        or work.shape[2] < columns.shape[0]
        or rows > index.shape[0]
        or size > index.shape[1]
    ):
        wp.atomic_max(stages, 8, 1)
        return
    if slot >= columns.shape[0]:
        return
    start = block * 128
    end = wp.min(size, start + 128)
    total = _D(0)
    i = start
    # Issue independent reads together but add in path position order.
    while i + 3 < end:
        p0 = index[r, i]
        p1 = index[r, i + 1]
        p2 = index[r, i + 2]
        p3 = index[r, i + 3]
        lo = wp.min(wp.min(p0, p1), wp.min(p2, p3))
        hi = wp.max(wp.max(p0, p1), wp.max(p2, p3))
        if lo < 0 or hi >= n:
            wp.atomic_max(stages, 8, 1)
            return
        x0 = data[_address(p0, n, stripe), lane]
        x1 = data[_address(p1, n, stripe), lane]
        x2 = data[_address(p2, n, stripe), lane]
        x3 = data[_address(p3, n, stripe), lane]
        total += x0
        total += x1
        total += x2
        total += x3
        i += 4
    for j in range(i, end):
        p = index[r, j]
        if p < 0 or p >= n:
            wp.atomic_max(stages, 8, 1)
            return
        total += data[_address(p, n, stripe), lane]
    work[r, block, slot] = total


@wp.kernel(enable_backward=False)
def _expand(
    rows: int,
    work: wp.array3d(dtype=_D),
    blocks: int,
    start: int,
    group: int,
    means: wp.array3d(dtype=_D),
    stages: wp.array(dtype=int),
    inverse: wp.array(dtype=int),
):
    r, col = wp.tid()
    if r >= rows or col >= means.shape[2]:
        wp.atomic_max(stages, 8, 1)
        return
    slot = inverse[col]
    total = _D(0)
    if slot >= 0:
        if start > 0:
            total = means[r, group, col]
        for i in range(blocks):
            total += work[r, i, slot]
    means[r, group, col] = total
    if r == rows - 1 and col == means.shape[2] - 1:
        wp.atomic_add(stages, 2, 1)


def tile_shape(width, rows, paths, summary_bytes):
    """Batch adjacent chunks only when no short block would move."""
    if paths % 128:
        return paths, width
    # The point scratch is dead. Reuse its budget plus the original
    # int32 indices and 128-column binary64 block sums for up to 4 chunks.
    indices = rows * paths * 4
    block_bytes = rows * (paths // 128) * 8
    available = summary_bytes + indices + block_bytes * 128
    copies = min(4, available // (indices + block_bytes * width))
    return copies * paths, width


def reduce_chunk(
    launch, layout, batch, index, size, blocks, work, stages, start, g, sums
):
    """Gather active columns and restore every destination in metric order."""
    columns, packed, inverse = layout
    stripes = (columns.shape[0] + _WIDTH - 1) // _WIDTH
    launch(
        _gather,
        (stripes, batch, blocks, _WIDTH),
        batch,
        packed,
        index,
        size,
        work,
        stages,
        columns,
    )
    launch(
        _expand,
        (batch, 128),
        batch,
        work,
        blocks,
        start,
        g,
        sums,
        stages,
        inverse,
    )
