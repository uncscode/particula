"""Check optimized CUDA scoring against the reference and direct means."""

import os
from dataclasses import replace
from math import ceil
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

if os.environ.get("G5_REQUIRE_CUDA") == "1":
    import warp as wp
else:
    wp = pytest.importorskip("warp")

import scoring_gpu as gpu  # noqa: E402
import scoring_kernels as kernels  # noqa: E402
from scoring_gpu_test import _compare, _literal, _word  # noqa: E402
from scoring_gpu_test import cuda as cuda  # noqa: E402

PREFIX = 0x47355354
SMALL = (7, 9, 11, 13, 15, 17, 19)
MEDIUM = (7, 131, 13, 259, 19, 137, 263)
LARGE = (4097, 4103, 131, 259, 4109, 17, 4229)


def _samples(sizes=SMALL, start=100_000_000):
    """Use asymmetric paired shifts, signed exchange and support controls."""
    rng = np.random.default_rng(PREFIX + start)
    groups = []
    for g, n in enumerate(sizes):
        ids = np.arange(start, start + n, dtype=np.int64)
        start += n
        assert 100_000_000 <= ids[0] and ids[-1] < 100_100_000
        x = rng.uniform(0.3, 0.7, (n, 4, 32))
        x[:, 1:] = x[:, :1] + rng.uniform(-0.25, 0.25, (n, 3, 32))
        x[:, :, 1] *= 11.5
        x[:, :, 2] *= 1.3e-31
        x[:, :, 4:6] -= 0.5
        x[:, :, 4:8] *= 1e-22
        x[:, :, 29:] = (0.0, 0.25, -0.0)
        x[0, :, 29] = 0.5
        groups.append(
            gpu.Sample(
                gpu.GROUPS[g],
                gpu.CELL if g else gpu.REFERENCE,
                ids,
                np.tile(ids, (4, 1)),
                np.ones((4, n), bool),
                x,
            )
        )
    return groups


def _index(g, r, i, n):
    for attempt in range(16):
        word = _word(PREFIX, g, r, i, attempt)
        if word < (2**32 // n) * n:
            return word % n
    raise AssertionError("Philox rejection limit exceeded")


def _generated(sizes, first, draws):
    return [
        np.array(
            [
                [_index(g, r, i, n) for i in range(n)]
                for r in range(first, first + draws)
            ],
            dtype=np.int32,
        )
        for g, n in enumerate(sizes)
    ]


def _assert_identical(actual, expected):
    assert actual.keys() == expected.keys()
    for key, right in expected.items():
        left = actual[key]
        assert type(left) is type(right), key
        if isinstance(right, np.ndarray):
            assert left.dtype == right.dtype and left.shape == right.shape, key
            assert left.tobytes() == right.tobytes(), key
        else:
            assert left == right, key


def test_preflight(monkeypatch):
    """Reject bad modes, pairing, workspace and unavailable CUDA at entry."""
    samples = _samples()

    def forbid(*args, **kwargs):
        pytest.fail("Unexpected launch")

    monkeypatch.setattr(wp, "launch", forbid)
    for bad in (
        "fast",
        "auto",
        "Reference",
        "",
        "optimized ",
        None,
        1,
        True,
        ["optimized"],
        np.str_("optimized"),
    ):
        with pytest.raises(ValueError, match="algorithm_mode"):
            gpu.workload(samples, 3, prefix=PREFIX, algorithm_mode=bad)

    kwargs = dict(prefix=PREFIX, rows=4, paths=16, algorithm_mode="optimized")
    required = gpu.workspace_bytes(SMALL, 4, 16, 1201)
    for limit in (required - 1, float(required + 2**30), True):
        with pytest.raises(MemoryError):
            gpu.workload(samples, 3, memory_limit=limit, **kwargs)

    s = samples[2]
    swapped = s.ids.copy()
    swapped[2, :2] = swapped[2, 1::-1]
    for bad_sample in (
        replace(s, ids=swapped),
        replace(s, variants=gpu.REFERENCE),
    ):
        with pytest.raises(ValueError, match="mismatched"):
            gpu.workload([*samples[:2], bad_sample, *samples[3:]], 3, **kwargs)
    dup_ids = samples[3].manifest[:11].copy()
    duplicate = replace(s, manifest=dup_ids, ids=np.tile(dup_ids, (4, 1)))
    assert duplicate.validate(2) == 11
    with pytest.raises(ValueError, match="Independent groups reuse IDs"):
        gpu.workload([*samples[:2], duplicate, *samples[3:]], 3, **kwargs)

    def device(alias):
        assert alias == "cuda:0"
        return SimpleNamespace(free_memory=required + 2**30 - 1)

    monkeypatch.setattr(wp, "get_device", device)
    with pytest.raises(MemoryError):
        gpu.workload(samples, 3, **kwargs)

    def unavailable(alias):
        assert alias == "cuda:0"
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(wp, "get_device", unavailable)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        gpu.workload(samples, 3, **kwargs)


@pytest.mark.cuda
@pytest.mark.usefixtures("cuda")
@pytest.mark.parametrize(
    ("sizes", "start", "draws", "first", "rows", "paths"),
    [
        (MEDIUM, 100_002_000, 11, 0, 4, 131),
        (SMALL, 100_000_000, 17, 211, 6, 11),
        (LARGE, 100_020_000, 8, 43, 5, 4096),
    ],
)
def test_parity(monkeypatch, sizes, start, draws, first, rows, paths):
    """Compare every draw, both tails, support, metadata and launch shapes."""
    samples = _samples(sizes, start)
    fixed = None if first else _literal(samples, draws)
    expected = fixed or _generated(sizes, first, draws)
    inputs = [
        a for s in samples for a in (s.ids, s.manifest, s.success, s.values)
    ]
    inputs.extend(fixed or [])
    snapshot = [x.tobytes() for x in inputs]
    tiles = [
        (min(rows, draws - r), ceil(min(paths, n - i) / 128))
        for r in range(0, draws, rows)
        for n in sizes
        for i in range(0, n, paths)
    ]
    launch = gpu._launch
    captured, prep, partials = [], [], []

    def trace(kernel, dim, *args):
        if kernel is kernels._prepare:
            prep.append(dim)
        if kernel in (gpu._partials, kernels._partials_fast):
            partials.append((kernel, dim))
        if kernel is gpu._retain:
            wp.synchronize_device(gpu.DEVICE)
            captured.append(args[0].numpy()[: args[1]].copy())
        launch(kernel, dim, *args)

    monkeypatch.setattr(gpu, "_launch", trace)
    kwargs = dict(
        prefix=PREFIX, first=first, rows=rows, paths=paths, fixed=fixed
    )
    for mode in (None, "reference", "optimized", "optimized"):
        captured.clear()
        prep.clear()
        partials.clear()
        selector = {} if mode is None else {"algorithm_mode": mode}
        result = gpu.workload(samples, draws, **selector, **kwargs)
        assert [x.tobytes() for x in inputs] == snapshot
        observed = np.concatenate(captured)
        assert observed.shape == (draws, 896)
        if mode == "optimized":
            assert prep == [(n, 3, 32) for n in sizes]
            assert partials == [
                (kernels._partials_fast, (4, b, k, 32)) for b, k in tiles
            ]
        else:
            assert not prep
            assert partials == [(gpu._partials, (b, k, 128)) for b, k in tiles]
        if mode is None:
            reference, contrasts = result, observed
        else:
            _assert_identical(result, reference)
            assert observed.tobytes() == contrasts.tobytes()
    _compare(result, samples, expected, captured)
    for g, sample in enumerate(samples):
        raw = sample.values
        columns = np.concatenate((raw, raw[:, 1:] - raw[:, :1]), axis=1)
        report = result["summary"][g]
        assert_array_equal(report[..., 1], columns.min(0))
        assert_array_equal(report[..., 2], columns.max(0))
        assert_array_equal(report[..., 3], np.count_nonzero(columns, axis=0))
        assert_array_equal(
            report[..., 4], np.count_nonzero(columns != 1, axis=0)
        )
    if fixed:
        with pytest.raises(MemoryError):
            gpu.workload(
                samples,
                draws,
                algorithm_mode="optimized",
                memory_limit=result["workspace_bytes"] - 1,
                **kwargs,
            )


@pytest.mark.cuda
@pytest.mark.usefixtures("cuda")
@pytest.mark.parametrize(
    ("target", "occurrence", "axis"),
    [
        *(("_prepare", i, None) for i in (1, 7)),
        *(("_prepare", 7, a) for a in range(3)),
        *(("_partials_fast", i, None) for i in (1, 2, 15)),
        # Two chunks/group. Launch 16 reuses both row and path buffers.
        *(("_partials_fast", i, a) for i in (1, 16) for a in range(4)),
    ],
)
def test_incomplete_launch(monkeypatch, target, occurrence, axis):
    """Reject omitted and shortened grids, even with stale partial sums."""
    samples = _samples(range(389, 402, 2), 100_010_000)
    launch = gpu._launch
    seen = 0

    def inject(kernel, dim, *args):
        nonlocal seen
        if target == "_prepare" and kernel is gpu._indices:
            pytest.fail("Started sampling after incomplete preparation")
        if kernel is getattr(kernels, target):
            seen += 1
            if seen == occurrence:
                if axis is None:
                    return
                extent = list(dim)
                assert extent[axis] > 1
                extent[axis] -= 1
                dim = tuple(extent)
        launch(kernel, dim, *args)

    monkeypatch.setattr(gpu, "_launch", inject)
    with pytest.raises(ArithmeticError, match="stages"):
        gpu.workload(
            samples,
            5,
            prefix=PREFIX,
            fixed=_literal(samples, 5),
            rows=3,
            paths=260,
            algorithm_mode="optimized",
        )
    assert seen >= occurrence


@pytest.mark.cuda
@pytest.mark.usefixtures("cuda")
@pytest.mark.parametrize("position", [0, 3, 6])
def test_bad_device_index(monkeypatch, position):
    """Reject invalid indices in both four-position loads and their tail."""
    launch = gpu._launch

    def inject(kernel, dim, *args):
        if kernel is gpu._contrasts and dim[0] == 3:
            # Check the index error before scale checks can set the same bit.
            assert args[-1].numpy()[8] == 1
        launch(kernel, dim, *args)
        if kernel is gpu._indices:
            _, _, _, group, _, start, n, _, index, _ = args
            # Keep the reference scales and the launch receipt intact.
            if group == 1 and start == 0:
                bad = index.numpy()
                bad[0, position] = -1 if position == 0 else n
                index.assign(bad)

    monkeypatch.setattr(gpu, "_launch", inject)
    gpu_args = dict(prefix=PREFIX, rows=3, paths=7, algorithm_mode="optimized")
    with pytest.raises(ArithmeticError, match="stages"):
        gpu.workload(_samples(), 3, **gpu_args)


@pytest.mark.cuda
@pytest.mark.usefixtures("cuda")
@pytest.mark.parametrize("fault", ["raw", "double", "rolled"])
def test_pairing_sensitivity(monkeypatch, fault):
    """Show that launch counts alone cannot establish paired differences."""
    samples = _samples()
    kwargs = dict(prefix=PREFIX, fixed=_literal(samples, 7), rows=4, paths=6)
    ref = gpu.workload(samples, 7, **kwargs)
    launch = gpu._launch

    def inject(kernel, dim, *args):
        if kernel is kernels._prepare:
            x, stages = args
            if fault == "raw":
                return launch(kernel, dim, wp.clone(x), stages)
            if fault == "double":
                launch(kernel, dim, x, wp.zeros_like(stages))
        launch(kernel, dim, *args)

    if fault == "rolled":
        for sample in samples:
            x = sample.values
            x[:, 1] = np.roll(x[:, 1], 1, axis=0)
    monkeypatch.setattr(gpu, "_launch", inject)
    changed = gpu.workload(samples, 7, algorithm_mode="optimized", **kwargs)
    np.testing.assert_allclose(
        changed["signed"], ref["signed"], atol=1e-10, rtol=0
    )
    delta = changed["percentile"][:, 1] - ref["percentile"][:, 1]
    assert np.max(abs(delta)) > 1.0
