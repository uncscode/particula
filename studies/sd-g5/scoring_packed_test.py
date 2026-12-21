"""Check stripe packing, CUDA draw parity and failed launch detection."""

import os
from math import ceil

import numpy as np
import pytest

if os.environ.get("G5_REQUIRE_CUDA") == "1":
    import warp as wp
else:
    wp = pytest.importorskip("warp")

import scoring_gpu as gpu  # noqa: E402
import scoring_packed as packed  # noqa: E402
from scoring_gpu_test import _compare, _literal, _word  # noqa: E402
from scoring_gpu_test import cuda as cuda  # noqa: E402
from scoring_optimized_test import _assert_identical  # noqa: E402

PREFIX = 0x53331000
IRREGULAR = tuple(range(389, 402, 2))
MIXED = (16387, 8193, 8191, 4097, 129, 128, 2)
SMALL = (2, 3, 5, 7, 9, 11, 13)


def _samples(case, sizes):
    rng = np.random.default_rng(PREFIX + case)
    first = 160_000_000 + 100_000 * case
    samples = []
    for g, n in enumerate(sizes):
        ids = np.arange(first, first + n, dtype=np.int64)
        first += n
        x = rng.uniform(0.26, 0.74, (n, 4, 32))
        x[:, 1:] = x[:, :1] + rng.uniform(-0.24, 0.25, (n, 3, 32))
        x[:, :, 1] *= 11.5
        x[:, :, 2] *= 1.3e-31
        x[:, :, 4:6] -= 0.5
        x[:, :, 4:8] *= 1e-22
        if case in (5, 6):
            # Four baseline columns and three shifts per refinement fit
            # in one stripe. Keep uptake positive for the exchange scale.
            x[:, :, 3:6] = 0.0
            x[:, :, 7:] = 0.0
            x[:, 1:, 6] = x[:, :1, 6]
        elif case and not (case == 2 and g == 1):
            # Different masks per group, one shift only at the last path,
            # signed zeros and a subnormal that must survive compaction.
            x[:, :, 25:] = -0.0
            x[:, 1:, 3 + g :] = x[:, :1, 3 + g :]
            x[::2, 1, 25] = 0.0
            x[-1, 3, 31] = 0.125
            x[-1, 2, 30] = np.nextafter(0.0, 1.0)
        samples.append(
            gpu.Sample(
                gpu.GROUPS[g],
                gpu.CELL if g else gpu.REFERENCE,
                ids,
                np.tile(ids, (4, 1)),
                np.ones((4, n), dtype=bool),
                x,
            )
        )
    return samples


def _index(prefix, g, r, i, n):
    for attempt in range(16):
        word = _word(prefix, g, r, i, attempt)
        if word < 2**32 // n * n:
            return word % n
    raise AssertionError("Philox rejection limit exceeded")


@pytest.mark.cuda
@pytest.mark.usefixtures("cuda")
@pytest.mark.parametrize(
    ("case", "sizes", "draws", "first", "rows", "paths"),
    [
        (0, IRREGULAR, 7, 0, 3, 128),
        (1, IRREGULAR, 7, 0, 3, 260),
        (2, MIXED, 5, 249, 2, 4096),
        (3, SMALL, 1217, 43, 128, 7),
        (5, (8192, *SMALL[1:]), 3, 1, 2, 2048),
        (6, SMALL, 3, 0, 2, 1),
    ],
)
def test_packed(monkeypatch, case, sizes, draws, first, rows, paths):
    """Check direct means, all draws before selection and every result byte."""
    samples = _samples(case, sizes)
    prefix = PREFIX + case
    fixed = None if first else _literal(samples, draws)
    if case == 2:
        n = sizes[0]
        assert _word(prefix, 0, 250, 8842) >= 2**32 // n * n
    expected = fixed or [
        np.array(
            [
                [_index(prefix, g, r, i, n) for i in range(n)]
                for r in range(first, first + draws)
            ],
            dtype=np.int32,
        )
        for g, n in enumerate(sizes)
    ]
    inputs = [
        x for s in samples for x in (s.manifest, s.ids, s.values, s.success)
    ] + (fixed or [])
    before = [x.tobytes() for x in inputs]
    launch = gpu._launch
    captured, widths, spans = [], [], []

    def trace(kernel, dim, *args):
        if kernel is gpu._retain:
            wp.synchronize_device(gpu.DEVICE)
            captured.append(args[0].numpy()[: args[1]].copy())
        if kernel is packed._pack:
            widths.append(dim[1])
        if kernel is gpu._indices:
            spans.append(dim[1])
        launch(kernel, dim, *args)

    monkeypatch.setattr(gpu, "_launch", trace)
    kwargs = dict(
        prefix=prefix, first=first, fixed=fixed, paths=paths, rows=rows
    )
    ref = gpu.workload(samples, draws, **kwargs)
    contrasts = np.concatenate(captured)
    captured.clear()
    spans.clear()
    assert [x.tobytes() for x in inputs] == before
    result = gpu.workload(
        samples,
        draws,
        algorithm_mode="packed",
        memory_limit=ref["workspace_bytes"],
        **kwargs,
    )
    assert [x.tobytes() for x in inputs] == before
    expected_widths = []
    for s in samples:
        x = s.values
        raw = np.concatenate((x[:, :1], x[:, 1:] - x[:, :1]), axis=1)
        width = np.count_nonzero(np.any(raw != 0, axis=0))
        expected_widths.extend([width] * ceil(len(x) / packed._STRIP))
    assert widths == expected_widths
    if case in (5, 6):
        assert widths == [13] * 7
    assert max(spans) == {0: 401, 1: 260, 2: 16384, 3: 7, 5: 8192, 6: 1}[case]
    assert contrasts.shape == (draws, 896)
    assert np.concatenate(captured).tobytes() == contrasts.tobytes()
    _assert_identical(result, ref)
    _compare(result, samples, expected, captured)


@pytest.mark.parametrize(("width", "copies"), [(51, 3), (128, 2)])
def test_grouped_buffers(width, copies):
    """Bound the actual dense and sparse pilot grids by the original budget."""
    rows, paths = 128, 4096
    spare = gpu._summary_bytes(220575)
    span, columns = packed.tile_shape(width, rows, paths, spare)
    assert (span, columns) == (paths * copies, width)
    assert rows * (4 * span + 8 * ceil(span / 128) * columns) <= (
        spare + rows * (4 * paths + 8 * ceil(paths / 128) * 128)
    )


def test_workspace(monkeypatch):
    """Enforce the same preflight bound, including literal draws."""
    samples = _samples(1, IRREGULAR)
    fixed = _literal(samples, 7)
    required = gpu.workspace_bytes(IRREGULAR, 3, 260, 1201)
    required += sum(x.nbytes for x in fixed)
    assert packed._STRIP * 128 * 8 <= 2 * gpu.FAMILY * 1201 * 8

    def forbid(*args, **kwargs):
        pytest.fail("Allocation before preflight")

    monkeypatch.setattr(wp, "array", forbid)
    with pytest.raises(MemoryError):
        gpu.workload(
            samples,
            7,
            prefix=PREFIX + 1,
            rows=3,
            paths=260,
            fixed=fixed,
            algorithm_mode="packed",
            memory_limit=required - 1,
        )


@pytest.mark.cuda
@pytest.mark.usefixtures("cuda")
@pytest.mark.parametrize(
    ("target", "axis"),
    [
        (kernel, axis)
        for kernel, axes in [
            (packed._stage, 2),
            (packed._pack, 2),
            (gpu._indices, 2),
            (packed._gather, 4),
            (packed._expand, 2),
        ]
        for axis in [None, *range(axes)]
    ],
)
def test_receipts(monkeypatch, target, axis):
    """Reject missing grids and every shortened axis after buffer reuse."""
    samples = _samples(1, IRREGULAR)
    launch = gpu._launch
    preparation = target in (packed._stage, packed._pack)
    seen = 0

    def inject(kernel, dim, *args):
        nonlocal seen
        if preparation and kernel is gpu._indices:
            pytest.fail("Sampled before checking preparation")
        if kernel is target:
            seen += 1
            if seen == (7 if preparation else 15):
                if axis is None:
                    return
                shape = list(dim)
                assert shape[axis] > 1
                shape[axis] -= 1
                dim = tuple(shape)
        launch(kernel, dim, *args)

    monkeypatch.setattr(gpu, "_launch", inject)
    with pytest.raises(ArithmeticError, match="stages"):
        gpu.workload(
            samples,
            7,
            prefix=PREFIX + 1,
            rows=3,
            paths=260,
            fixed=_literal(samples, 7),
            algorithm_mode="packed",
        )
    assert seen >= (7 if preparation else 15)


@pytest.mark.cuda
@pytest.mark.usefixtures("cuda")
@pytest.mark.parametrize(
    "target", [packed._stage, packed._pack, packed._gather, packed._expand]
)
@pytest.mark.parametrize("change", [None, -1, 1])
def test_grouped_receipts(monkeypatch, target, change):
    """Omit, truncate or overrun work after the first full strip."""
    launch = gpu._launch
    injected = False
    chunk_start = None

    def inject(kernel, dim, *args):
        nonlocal injected, chunk_start
        if kernel is gpu._indices:
            chunk_start = args[5]
        if kernel is target and not injected:
            if kernel in (packed._stage, packed._pack):
                start, axis = args[1], 0
            elif kernel is packed._gather:
                # Four 1024-path chunks share each gather and expansion.
                assert args[3] == 4096
                start, axis = chunk_start, 2
            else:
                start, axis = args[3], 1
            if start == packed._STRIP:
                injected = True
                if change is None:
                    return
                shape = list(dim)
                shape[axis] += change
                dim = tuple(shape)
        launch(kernel, dim, *args)

    monkeypatch.setattr(gpu, "_launch", inject)
    with pytest.raises(ArithmeticError, match="stages"):
        gpu.workload(
            _samples(7, MIXED),
            3,
            prefix=PREFIX + 7,
            rows=3,
            paths=1024,
            algorithm_mode="packed",
        )
    assert injected


@pytest.mark.cuda
@pytest.mark.usefixtures("cuda")
@pytest.mark.parametrize("position", [0, 3, 6])
def test_bad_index(monkeypatch, position):
    """Exercise both the four-position reads and the short final loop."""
    launch = gpu._launch

    def inject(kernel, dim, *args):
        if kernel is gpu._contrasts and dim[0] == 3:
            assert args[-1].numpy()[8] == 1
        launch(kernel, dim, *args)
        if kernel is gpu._indices and args[3] == 3:
            index = args[-2]
            bad = index.numpy()
            bad[0, position] = -1 if position == 0 else args[6]
            index.assign(bad)

    monkeypatch.setattr(gpu, "_launch", inject)
    with pytest.raises(ArithmeticError, match="stages"):
        gpu.workload(
            _samples(4, SMALL),
            3,
            prefix=PREFIX + 4,
            rows=3,
            paths=7,
            algorithm_mode="packed",
        )
