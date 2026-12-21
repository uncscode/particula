"""Tiled CUDA mechanics for the G5 comparison. See scoring.md."""

from dataclasses import dataclass
from math import ceil

import numpy as np
import warp as wp
from metrics_gpu import DEVICE, METRICS, valid_fractions
from scipy.stats import binom

GROUPS = (
    "reference",
    *(
        f"{order}_{level}"
        for order in ("collision_first", "growth_first", "symmetric")
        for level in (1, 2)
    ),
)
REFERENCE = ("base", "growth", "hazard", "grid")
CELL = ("base", "collision", "growth", "cycle")
FAMILY = len(METRICS) * 4 * len(GROUPS)
DENOM = 40 * FAMILY
DRAWS = 1000 * DENOM + 1
_D = wp.float64


def rank_error(draws):
    """Bound simultaneous rank error for the one proposed draw count."""
    if draws != DRAWS:
        raise ValueError("Unresolved or undeclared tail precision")
    p = 1 / DENOM
    return 2 * FAMILY * (binom.cdf(799, draws, p) + binom.sf(1200, draws, p))


@wp.func_native("""
    // Philox4x32-10. Distinct counters for every rejected word too.
    for (unsigned attempt = 0; attempt < 16; ++attempt) {
        unsigned x = position, y = replicate, z = attempt, w = 0;
        unsigned a = prefix, b = group;
        for (int i = 0; i < 10; ++i) {
            unsigned long long u = 0xD2511F53ULL * x;
            unsigned long long v = 0xCD9E8D57ULL * z;
            x = (unsigned)(v >> 32) ^ y ^ a;
            y = (unsigned)v;
            z = (unsigned)(u >> 32) ^ w ^ b;
            w = (unsigned)u;
            a += 0x9E3779B9U;
            b += 0xBB67AE85U;
        }
        if (x < (0x100000000ULL / n) * n) return x % n;
    }
    return -1;
""")
def _index(
    prefix: wp.uint32, group: int, replicate: int, position: int, n: int
) -> int: ...


@wp.kernel(enable_backward=False)
def _indices(
    rows: int,
    size: int,
    prefix: wp.uint32,
    group: int,
    first: int,
    start: int,
    n: int,
    fixed: wp.array2d(dtype=int),
    index: wp.array2d(dtype=int),
    stages: wp.array(dtype=int),
):
    r, i = wp.tid()
    if fixed.shape[0] > 1:
        index[r, i] = fixed[first + r, start + i]
    else:
        index[r, i] = _index(prefix, group, first + r, start + i, n)
    # Only the expected far corner credits a launch. Dimensions come
    # from the intended active tile, independent of the submitted grid.
    if r == rows - 1 and i == size - 1:
        wp.atomic_add(stages, 0, 1)


@wp.kernel(enable_backward=False)
def _partials(
    rows: int,
    data: wp.array3d(dtype=_D),
    index: wp.array2d(dtype=int),
    size: int,
    work: wp.array3d(dtype=_D),
    stages: wp.array(dtype=int),
):
    r, block, col = wp.tid()
    variant = col // 32
    metric = col % 32
    total = _D(0)
    for i in range(block * 128, wp.min(size, (block + 1) * 128)):
        p = index[r, i]
        if p < 0 or p >= data.shape[0]:
            wp.atomic_max(stages, 8, 1)
            break
        x = data[p, variant, metric]
        if variant > 0:
            x -= data[p, 0, metric]
        total += x
    work[r, block, col] = total
    if (
        r == rows - 1
        and block == (size - 1) // 128
        and col == work.shape[2] - 1
    ):
        wp.atomic_add(stages, 1, 1)


@wp.kernel(enable_backward=False)
def _accumulate(
    rows: int,
    work: wp.array3d(dtype=_D),
    blocks: int,
    start: int,
    group: int,
    means: wp.array3d(dtype=_D),
    stages: wp.array(dtype=int),
):
    r, col = wp.tid()
    total = _D(0)
    if start > 0:
        total = means[r, group, col]
    for i in range(blocks):
        total += work[r, i, col]
    means[r, group, col] = total
    if r == rows - 1 and col == means.shape[2] - 1:
        wp.atomic_add(stages, 2, 1)


@wp.func
def _column(data: wp.array3d(dtype=_D), i: int, col: int):
    # Four raw variants, then three paired differences.
    j = col % 32
    if col < 128:
        return data[i, col // 32, j]
    return data[i, col // 32 - 3, j] - data[i, 0, j]


@wp.kernel(enable_backward=False)
def _summaries(
    data: wp.array3d(dtype=_D),
    work: wp.array3d(dtype=_D),
    stages: wp.array(dtype=int),
):
    block, col = wp.tid()
    total = _D(0)
    nonzero = int(0)
    nonunit = int(0)
    lo = _column(data, block * 256, col)
    hi = lo
    for i in range(256 * block, wp.min(data.shape[0], 256 * (block + 1))):
        x = _column(data, i, col)
        total += x
        lo = wp.min(lo, x)
        hi = wp.max(hi, x)
        nonzero += int(x != _D(0))
        nonunit += int(x != _D(1))
    work[block, col, 0] = total
    work[block, col, 1] = lo
    work[block, col, 2] = hi
    work[block, col, 3] = _D(nonzero)
    work[block, col, 4] = _D(nonunit)
    if block == work.shape[0] - 1 and col == work.shape[1] - 1:
        wp.atomic_add(stages, 3, 1)


@wp.kernel(enable_backward=False)
def _point(
    work: wp.array3d(dtype=_D),
    n: int,
    group: int,
    stats: wp.array3d(dtype=_D),
    means: wp.array3d(dtype=_D),
    stages: wp.array(dtype=int),
):
    col = wp.tid()
    total = _D(0)
    nonzero = _D(0)
    nonunit = _D(0)
    lo = work[0, col, 1]
    hi = work[0, col, 2]
    for i in range(work.shape[0]):
        total += work[i, col, 0]
        lo = wp.min(lo, work[i, col, 1])
        hi = wp.max(hi, work[i, col, 2])
        nonzero += work[i, col, 3]
        nonunit += work[i, col, 4]
    stats[group, col, 0] = total / _D(n)
    stats[group, col, 1] = lo
    stats[group, col, 2] = hi
    stats[group, col, 3] = nonzero
    stats[group, col, 4] = nonunit
    if col < 32:
        means[0, group, col] = total
    elif col >= 128:
        means[0, group, col - 96] = total
    if col == work.shape[1] - 1:
        wp.atomic_add(stages, 4, 1)


@wp.kernel(enable_backward=False)
def _contrasts(
    rows: int,
    sums: wp.array3d(dtype=_D),
    sizes: wp.array(dtype=int),
    stats: wp.array3d(dtype=_D),
    out: wp.array2d(dtype=_D),
    stages: wp.array(dtype=int),
):
    r, entry = wp.tid()
    g = entry // 128
    col = entry % 128
    j = col % 32
    ref = sums[r, 0, j] / _D(sizes[0])
    scale = _D(2) / _D(100)
    if j < 3:
        scale = ref / _D(100)
        if j == 2:
            scale *= _D(3)
    elif j >= 4 and j < 8:
        scale = (sums[r, 0, 6] + sums[r, 0, 7]) / _D(sizes[0]) / _D(100)
    delta = sums[r, g, col] / _D(sizes[g])
    if col < 32:
        if g == 0:
            delta = ref - stats[0, j, 0]
        else:
            delta -= ref
    value = _D(0)
    if scale > _D(0) and wp.isfinite(scale):
        value = delta / scale
    else:
        wp.atomic_max(stages, 8, 1)
    out[r, entry] = value
    if r == rows - 1 and entry == out.shape[1] - 1:
        wp.atomic_add(stages, 5, 1)


@wp.func
def _sift(heap: wp.array2d(dtype=_D), j: int, end: int, value: _D):
    # Max heap of the smallest values. Negate the other tail.
    pos = int(0)
    while 2 * pos + 1 < end:
        child = 2 * pos + 1
        if child + 1 < end and heap[j, child + 1] > heap[j, child]:
            child += 1
        if value >= heap[j, child]:
            break
        heap[j, pos] = heap[j, child]
        pos = child
    heap[j, pos] = value


@wp.kernel(enable_backward=False)
def _retain(
    values: wp.array2d(dtype=_D),
    rows: int,
    heap: wp.array2d(dtype=_D),
    stages: wp.array(dtype=int),
):
    j = wp.tid()
    for r in range(rows):
        x = values[r, j // 2]
        if not wp.isfinite(x):
            wp.atomic_max(stages, 8, 1)
            return
        if j % 2 == 1:
            x = -x
        if x < heap[j, 0]:
            _sift(heap, j, heap.shape[1], x)
    if j == heap.shape[0] - 1:
        wp.atomic_add(stages, 6, 1)


@wp.kernel(enable_backward=False)
def _select(
    heap: wp.array2d(dtype=_D),
    rank: int,
    fraction: _D,
    outer: int,
    inner: int,
    result: wp.array2d(dtype=_D),
    stages: wp.array(dtype=int),
):
    j = wp.tid()
    for i in range(heap.shape[1] - 1, 0, -1):
        value = heap[j, i]
        heap[j, i] = heap[j, 0]
        _sift(heap, j, i, value)
    sign = _D(1)
    if j % 2 == 1:
        sign = _D(-1)
    a = heap[j, rank]
    b = heap[j, rank + 1]
    result[j, 0] = sign * (a + fraction * (b - a))
    result[j, 1] = sign * heap[j, outer]
    result[j, 2] = sign * heap[j, inner]
    if j == heap.shape[0] - 1:
        wp.atomic_add(stages, 7, 1)


@dataclass(frozen=True)
class Sample:
    """One labeled group, canonical manifest and four audited variants.

    Each variant supplies its own path IDs and success flags (4,N).
    Values are contiguous binary64 (N,4,32) in METRICS order.
    """

    group: str
    variants: tuple
    manifest: np.ndarray
    ids: np.ndarray
    success: np.ndarray
    values: np.ndarray

    def validate(self, g):
        """Bind every row to a complete, strictly ordered ledger."""
        arrays = self.manifest, self.ids, self.success, self.values
        if any(type(a) is not np.ndarray for a in arrays):
            raise ValueError("Expected plain arrays for every path field")
        n = len(self.manifest)
        if (
            not isinstance(self.group, str)
            or not isinstance(self.variants, tuple)
            or not all(isinstance(v, str) for v in self.variants)
            or self.group != GROUPS[g]
            or self.variants != (CELL if g else REFERENCE)
            or not 2 <= n <= 350_000
            or self.manifest.shape != (n,)
            or self.manifest.dtype != np.int64
            or (self.manifest < 0).any()
            or (np.diff(self.manifest) <= 0).any()
            or self.ids.dtype != np.int64
            or self.ids.shape != (4, n)
            or (self.ids != self.manifest).any()
            or self.success.shape != (4, n)
            or self.success.dtype != bool
            or not self.success.all()
        ):
            raise ValueError("Incomplete, mismatched or duplicated paths")
        x = self.values
        if (
            x.shape != (n, 4, 32)
            or x.dtype != np.float64
            or not x.flags.c_contiguous
            or not np.isfinite(x).all()
            or (x[:, :, :3] <= 0).any()
            or (x[:, :, 6:8] < 0).any()
            or not valid_fractions(x)
        ):
            raise ValueError("Invalid path metrics")
        return n


def _summary_bytes(n):
    return ceil(n / 256) * 224 * 5 * 8


def workspace_bytes(sizes, rows, paths, capacity):
    """Bound explicit CUDA arrays, excluding pool and host RAM."""
    # Group data, summary scratch, index tile, partial sums, group sums,
    # contrasts, both heaps and 1 MiB for stats, ranks, statuses, sizes
    # and up to 7 pairs of 128 int32 column maps (7168 bytes). Packed
    # staging uses 8 MiB before allocating the two 1201-entry heaps.
    # Later, tile_shape bounds grouped chunks by the freed summary space
    # plus the original index and partial-sum buffers.
    return (
        sum(sizes) * 128 * 8
        + _summary_bytes(max(sizes))
        + rows * paths * 4
        + rows * ceil(paths / 128) * 128 * 8
        + rows * FAMILY * 16
        + 2 * FAMILY * capacity * 8
        + 2**20
    )


def _validate(samples, fixed, first, draws, prefix, rows, paths):
    if (
        not isinstance(samples, (list, tuple))
        or len(samples) != 7
        or any(type(v) is not int for v in (first, draws, prefix, rows, paths))
        or not 0 <= first
        or not 2 <= draws <= DRAWS - first
        or not 1 <= prefix < 2**32
        or not 1 <= rows <= 256
        or not 1 <= paths <= 4096
    ):
        raise ValueError("Invalid workload")
    sizes = [s.validate(g) for g, s in enumerate(samples)]
    if len(np.unique(np.concatenate([s.manifest for s in samples]))) != sum(
        sizes
    ):
        raise ValueError("Independent groups reuse IDs")
    if fixed is not None:
        if (
            not isinstance(fixed, (list, tuple))
            or first
            or draws > 256
            or len(fixed) != 7
            or max(sizes) > 512
        ):
            raise ValueError("Fixed indices are tiny fixtures only")
        for x, n in zip(fixed, sizes, strict=True):
            if (
                type(x) is not np.ndarray
                or x.shape != (draws, n)
                or x.dtype != np.int32
                or (x < 0).any()
                or (x >= n).any()
            ):
                raise ValueError("Invalid literal indices")
    return sizes


def _check(stages, expected):
    wp.synchronize_device(DEVICE)
    actual = stages.numpy()
    if not np.array_equal(actual, expected):
        raise ArithmeticError(
            f"Incomplete CUDA stages or invalid scale/draw {actual}"
        )
    stages.zero_()


def _launch(kernel, dim, *args):
    wp.launch(kernel, dim, list(args), device=DEVICE)


def _points(data, sizes, stats, sums, values, stages):
    for g, x in enumerate(data):
        n = x.shape[0]
        blocks = ceil(n / 256)
        work = wp.zeros((blocks, 224, 5), dtype=_D, device=DEVICE)
        _launch(_summaries, (blocks, 224), x, work, stages)
        _launch(_point, 224, work, n, g, stats, sums, stages)
        del work
    _launch(_contrasts, (1, FAMILY), 1, sums, sizes, stats, values, stages)
    _check(stages, [0, 0, 0, 7, 7, 1, 0, 0, 0])
    point = values[0].numpy().reshape(7, 4, 32)
    summary = stats.numpy().reshape(7, 7, 32, 5)
    if not np.isfinite(point).all() or not np.isfinite(summary).all():
        raise ArithmeticError("Invalid point or reference scale")
    return point, summary


def _validate_mode(algorithm_mode):
    if type(algorithm_mode) is not str or algorithm_mode not in (
        "reference",
        "optimized",
        "packed",
    ):
        raise ValueError(
            "algorithm_mode must be 'reference', 'optimized' or 'packed'"
        )


def _tiles(
    data,
    fixed,
    first,
    draws,
    prefix,
    rows,
    paths,
    sizes,
    stats,
    sums,
    values,
    heap,
    stages,
    *,
    partials,
    layouts=None,
):
    span, width = paths, 128
    if layouts is not None:
        from scoring_packed import reduce_chunk, tile_shape

        span, width = tile_shape(
            max(columns.shape[0] for columns, _, _ in layouts),
            rows,
            paths,
            _summary_bytes(max(x.shape[0] for x in data)),
        )
    index = wp.zeros((rows, span), dtype=int, device=DEVICE)
    work = wp.zeros((rows, ceil(span / 128), width), dtype=_D, device=DEVICE)
    literal = [wp.zeros((1, 1), dtype=int, device=DEVICE)] * 7
    if fixed is not None:
        literal = [wp.array(x, dtype=int, device=DEVICE) for x in fixed]
    count = 0
    for begin in range(first, first + draws, rows):
        batch = min(rows, first + draws - begin)
        chunks = 0
        for g, x in enumerate(data):
            n = x.shape[0]
            for start in range(0, n, span):
                size = min(span, n - start)
                blocks = ceil(size / 128)
                _launch(
                    _indices,
                    (batch, size),
                    batch,
                    size,
                    prefix,
                    g,
                    begin,
                    start,
                    n,
                    literal[g],
                    index,
                    stages,
                )
                chunks += 1
                if layouts is not None:
                    reduce_chunk(
                        _launch,
                        layouts[g],
                        batch,
                        index,
                        size,
                        blocks,
                        work,
                        stages,
                        start,
                        g,
                        sums,
                    )
                    continue
                _launch(
                    partials,
                    (batch, blocks, 128)
                    if partials is _partials
                    else (4, batch, blocks, 32),
                    batch,
                    x,
                    index,
                    size,
                    work,
                    stages,
                )
                _launch(
                    _accumulate,
                    (batch, 128),
                    batch,
                    work,
                    blocks,
                    start,
                    g,
                    sums,
                    stages,
                )
        _launch(
            _contrasts,
            (batch, FAMILY),
            batch,
            sums,
            sizes,
            stats,
            values,
            stages,
        )
        _launch(_retain, 2 * FAMILY, values, batch, heap, stages)
        _check(stages, [chunks, chunks, chunks, 0, 0, 1, 1, 0, 0])
        count += chunks
    # Receipts count actual grids. Report logical chunks at the requested
    # geometry even if several contiguous chunks shared each launch.
    if span != paths:
        return ceil(draws / rows) * sum(ceil(x.shape[0] / paths) for x in data)
    return count


def _diagnostics(point, summary, tails, sizes, resolved):
    # Each shared term and paired shift has its own quarter allowance.
    limits = np.full_like(point, 0.25)
    limits[1:, 0] = 1
    low, high = tails[..., 0, 0], tails[..., 1, 0]
    if not np.isfinite(tails).all() or (low > high).any():
        raise ArithmeticError("Incomplete quantiles")
    if resolved:
        low_outer, high_outer = tails[..., 0, 1], tails[..., 1, 1]
        low_inner, high_inner = tails[..., 0, 2], tails[..., 1, 2]
        if not (
            (low_outer <= low).all()
            and (low <= low_inner).all()
            and (low_inner <= high_inner).all()
            and (high_inner <= high).all()
            and (high <= high_outer).all()
        ):
            raise ArithmeticError("Inconsistent tail rank ordering")
    outer = np.max(abs(tails[..., 1 if resolved else 0]), axis=-1)
    inner = np.max(abs(tails[..., 2]), axis=-1)
    with np.errstate(over="raise", invalid="raise"):
        width = np.stack([point - low, high - point], axis=-1)
    return dict(
        summary=summary,
        signed=point,
        percentile=tails[..., 0],
        rank_bracket=tails[..., 1:] if resolved else None,
        distances=width,
        limits=limits,
        outside=(np.maximum(abs(point), outer) > limits),
        rank_sensitive=(
            (inner <= limits) & (outer > limits) if resolved else None
        ),
        collapsed=low == high,
        constant=summary[..., 1] == summary[..., 2],
        sparse=np.minimum(summary[..., 3], summary[..., 4]) < 10,
        small=np.asarray(sizes) < 128,
    )


def workload(
    samples,
    draws,
    *,
    prefix,
    first=0,
    rows=128,
    paths=4096,
    fixed=None,
    memory_limit=3 * 2**30,
    algorithm_mode="reference",
):
    """Calculate diagnostics only, including device draws and rank selection.

    Supply seven Sample objects, a reserved 32-bit resampling prefix and
    a replicate range. Tile sizes bound live memory. Literal index matrices
    are restricted to tiny oracle cases. No scientific pass is returned.

    ``algorithm_mode="reference"`` (default) keeps the original kernels and
    launch geometry. ``algorithm_mode="optimized"`` lazily imports sibling
    ``scoring_kernels``, subtracts each group's baseline in place on its
    private CUDA copy after point summaries, and dispatches the variant-major
    partial-sum kernel without changing workspace accounting or outputs.
    ``algorithm_mode="packed"`` packs nonzero columns into stripes after
    point summaries. It may process several complete chunks in one grid,
    preserving the logical chunk count, block boundaries and sum order.
    """
    _validate_mode(algorithm_mode)
    counts = _validate(samples, fixed, first, draws, prefix, rows, paths)
    rank, remainder = divmod(draws - 1, DENOM)
    outer, inner = (799, 1200) if draws == DRAWS else (rank, rank + 1)
    # Exercise the same storage and selection work in short timing calls.
    capacity = 1201
    required = workspace_bytes(counts, rows, paths, capacity)
    if fixed is not None:
        required += sum(x.nbytes for x in fixed)
    if (
        type(memory_limit) is not int
        or required > memory_limit
        or required + 2**30 > wp.get_device(DEVICE).free_memory
    ):
        raise MemoryError("Insufficient CUDA workspace")
    data = [wp.array(s.values, dtype=_D, device=DEVICE) for s in samples]
    sizes = wp.array(
        np.asarray(counts, dtype=np.int32), dtype=int, device=DEVICE
    )
    stages = wp.zeros(9, dtype=int, device=DEVICE)
    stats = wp.zeros((7, 224, 5), dtype=_D, device=DEVICE)
    sums = wp.zeros((rows, 7, 128), dtype=_D, device=DEVICE)
    values = wp.zeros((rows, FAMILY), dtype=_D, device=DEVICE)

    def allocate_heap():
        return wp.full(
            (2 * FAMILY, capacity), value=np.inf, dtype=_D, device=DEVICE
        )

    if algorithm_mode != "packed":
        heap = allocate_heap()
    result = wp.full((2 * FAMILY, 3), value=np.nan, dtype=_D, device=DEVICE)
    point, summary = _points(data, sizes, stats, sums, values, stages)
    partials = _partials
    if algorithm_mode == "optimized":
        from scoring_kernels import _partials_fast, _prepare

        # Only private device copies change. Check and reset the preparation
        # count independently before reusing stages[1] for tile partials.
        for x in data:
            _launch(_prepare, (x.shape[0], 3, 32), x, stages)
        _check(stages, [0, 7, 0, 0, 0, 0, 0, 0, 0])
        partials = _partials_fast
    layouts = None
    if algorithm_mode == "packed":
        from scoring_packed import prepare

        layouts = prepare(data, summary, stages, _launch, _check)
        heap = allocate_heap()
    chunks = _tiles(
        data,
        fixed,
        first,
        draws,
        prefix,
        rows,
        paths,
        sizes,
        stats,
        sums,
        values,
        heap,
        stages,
        partials=partials,
        layouts=layouts,
    )
    _launch(
        _select,
        2 * FAMILY,
        heap,
        rank,
        remainder / DENOM,
        outer,
        inner,
        result,
        stages,
    )
    _check(stages, [0, 0, 0, 0, 0, 0, 0, 1, 0])
    tails = result.numpy().reshape(7, 4, 32, 2, 3)
    return dict(
        **_diagnostics(point, summary, tails, counts, draws == DRAWS),
        prefix=prefix,
        first=first,
        rows=rows,
        paths=paths,
        draws=draws,
        chunks=chunks,
        workspace_bytes=required,
        rank_bound=rank_error(draws) if draws == DRAWS else None,
        indices=draws * sum(counts),
        inference=False,
    )
