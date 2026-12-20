"""Optimized fp64 Warp scoring kernels for G5. See scoring.md."""

import warp as wp

_D = wp.float64


@wp.kernel(enable_backward=False)
def _prepare(
    data: wp.array3d(dtype=_D),
    stages: wp.array(dtype=int),
):
    p, offset, j = wp.tid()
    n = data.shape[0]
    if (
        n <= 0
        or data.shape[1] != 4
        or data.shape[2] != 32
        or p < 0
        or p >= n
        or offset < 0
        or offset >= 3
        or j < 0
        or j >= 32
    ):
        wp.atomic_max(stages, 8, 1)
        return
    variant = offset + 1
    diff = data[p, variant, j] - data[p, 0, j]
    if not wp.isfinite(diff):
        wp.atomic_max(stages, 8, 1)
        return
    data[p, variant, j] = diff
    # Credit stages[1] only at the far corner derived from data.shape so
    # rectangular truncation along any launch axis is detected on host check.
    if p == n - 1 and offset == data.shape[1] - 2 and j == data.shape[2] - 1:
        wp.atomic_add(stages, 1, 1)


@wp.kernel(enable_backward=False)
def _partials_fast(
    rows: int,
    data: wp.array3d(dtype=_D),
    index: wp.array2d(dtype=int),
    size: int,
    work: wp.array3d(dtype=_D),
    stages: wp.array(dtype=int),
):
    stripe, r, block, lane = wp.tid()
    n = data.shape[0]
    last_block = (size - 1) // 128
    if (
        rows <= 0
        or size <= 0
        or n <= 0
        or data.shape[1] != 4
        or data.shape[2] != 32
        or work.shape[0] < rows
        or work.shape[1] <= last_block
        or work.shape[2] != 128
        or index.shape[0] < rows
        or index.shape[1] < size
        or stripe < 0
        or stripe >= 4
        or r < 0
        or r >= rows
        or block < 0
        or block > last_block
        or lane < 0
        or lane >= 32
    ):
        wp.atomic_max(stages, 8, 1)
        return
    start = block * 128
    end = wp.min(size, start + 128)
    total = _D(0)
    i = start
    limit4 = end - 3
    while i < limit4:
        p0 = index[r, i]
        p1 = index[r, i + 1]
        p2 = index[r, i + 2]
        p3 = index[r, i + 3]
        lo = wp.min(wp.min(p0, p1), wp.min(p2, p3))
        hi = wp.max(wp.max(p0, p1), wp.max(p2, p3))
        if lo < 0 or hi >= n:
            wp.atomic_max(stages, 8, 1)
            return
        # Preload four independent 32-double warp slices for latency hiding,
        # then accumulate strictly in position order for bit-exact fp64 sums.
        x0 = data[p0, stripe, lane]
        x1 = data[p1, stripe, lane]
        x2 = data[p2, stripe, lane]
        x3 = data[p3, stripe, lane]
        total += x0
        total += x1
        total += x2
        total += x3
        i += 4
    if i < end:
        for j in range(i, end):
            p = index[r, j]
            if p < 0 or p >= n:
                wp.atomic_max(stages, 8, 1)
                return
            total += data[p, stripe, lane]
    col = stripe * 32 + lane
    work[r, block, col] = total
    # Credit stages[1] only at the intended far corner across all four axes.
    if (
        stripe == data.shape[1] - 1
        and r == rows - 1
        and block == last_block
        and lane == data.shape[2] - 1
    ):
        wp.atomic_add(stages, 1, 1)
