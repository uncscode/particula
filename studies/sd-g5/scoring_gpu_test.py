"""Synthetic whole paths and tiny direct calculations. See scoring.md."""

import os
from dataclasses import replace
from hashlib import sha256
from math import ceil, pi

import numpy as np
import pilot
import pytest
from coupled import Frame
from feasibility import allowance
from numpy.testing import assert_allclose, assert_array_equal

if os.environ.get("G5_REQUIRE_CUDA") == "1":
    import warp as wp
else:
    wp = pytest.importorskip("warp")

import metrics_gpu as metrics  # noqa: E402
import scoring_gpu as gpu  # noqa: E402

PREFIX = 0x47353542
LITERAL = 0x47353546


@pytest.fixture(scope="module")
def cuda():
    """Require the selected GPU for every device assertion."""
    if not wp.is_cuda_available():
        if os.environ.get("G5_REQUIRE_CUDA") == "1":
            pytest.fail("CUDA required")
        pytest.skip("No CUDA")
    device = wp.get_device("cuda:0")
    print(device.name, wp.__version__, device.free_memory)
    return device


def _endpoints():
    slots = np.zeros((5, 4, 4))
    slots[0, :2] = [[2, 1, 0, 1e-21], [2, 0, 1, 1e-21]]
    slots[1, :3] = [[2, 1, 0, 1e-21], [1, 0, 1, 0.5e-21], [1, 0, 1, 1.6e-21]]
    slots[2, :3] = [[1, 1, 1, 2e-21], [1, 1, 0, 1.1e-21], [1, 0, 1, 0.8e-21]]
    slots[3, 0] = [1, 2, 2, 4.1e-21]
    slots[4, :2] = [[1, 1, 2, 3.4e-21], [1, 1, 0, 0.6e-21]]
    gases = np.tile(pilot.GAS, (5, 1))
    gross = np.array([[0, 0], [4, 3], [1, 2], [3, 2], [2, 2]]) * 1e-22
    gases[:, 1] -= (gross[:, 0] - gross[:, 1]) / pilot.VOLUME
    return slots, gases, gross


@wp.kernel(enable_backward=False)
def _bands(radii: wp.array(dtype=wp.float64), indices: wp.array(dtype=int)):
    i = wp.tid()
    indices[i] = metrics._bin(radii[i])


def _check_frame(observed, frame):
    oracle = pilot.observe(frame)
    assert tuple(oracle) == metrics.METRICS
    for j, (name, value) in enumerate(oracle.items()):
        if name == "gain":
            assert abs(observed[j] - value) <= 2e-36
        elif name in ("number", "mixed") or name.startswith(
            ("count_", "joint_")
        ):
            assert observed[j] == value
        else:
            assert_allclose(observed[j], value, rtol=5e-14, atol=0)


@pytest.mark.cuda
def test_observations(cuda):
    """Expand each weight and check inclusive edges separately."""
    slots, gases, gross = _endpoints()
    output = metrics.observe(slots, gases, gross)
    for i, row in enumerate(slots):
        expanded = np.repeat(row, row[:, 0].astype(int), axis=0)
        frame = Frame(
            0.24, expanded[:, 1:3], expanded[:, 3], gases[i], *gross[i]
        )
        _check_frame(output[i], frame)
    metrics.check_zero(output[:1], np.zeros(1))
    trimer = (1e-21 + 1e-21) + 1e-21
    merged = np.array(
        [[[1, 2, 1, trimer], [1, 0, 1, 1e-21], [0, 0, 0, 0], [0, 0, 0, 0]]]
    )
    after = metrics.observe(merged, gases[:1], gross[:1])
    assert after[0, 5] == -0.5 * np.spacing(trimer)
    metrics.check_zero(after, np.array([0.5 * np.spacing(trimer)]))
    with pytest.raises(ArithmeticError):
        metrics.check_zero(after, np.zeros(1))
    for j in range(4, 8):
        bad = output[:1].copy()
        bad[0, j] = 1e-40
        with pytest.raises(ArithmeticError):
            metrics.check_zero(bad, np.zeros(1))
    edges = np.array([12, 15, 16]) * 1e-9
    radii = np.stack(
        [np.nextafter(edges, 0), edges, np.nextafter(edges, 1)], axis=1
    )
    x = wp.array(radii.flatten(), dtype=wp.float64, device=cuda)
    y = wp.full(9, value=-1, dtype=int, device=cuda)
    wp.launch(_bands, 9, [x, y], device=cuda)
    wp.synchronize_device(cuda)
    assert_array_equal(y.numpy(), [0, 0, 1, 1, 1, 2, 2, 2, 3])
    print("endpoint sha256", sha256(output.tobytes()).hexdigest())


@pytest.mark.cuda
def test_invalid_observations(cuda, monkeypatch):
    """Refuse stale weights, invalid mass denominators and missing work."""
    slots, gases, gross = _endpoints()
    for col, value in [(0, 1), (0, 1.5), (3, np.nan)]:
        bad = slots.copy()
        bad[0, 0, col] = value
        with pytest.raises(ValueError):
            metrics.observe(bad, gases, gross)
    bare = slots.copy()
    bare[0, :, 3] = 0
    with pytest.raises(ArithmeticError):
        metrics.observe(bare, gases, gross)
    monkeypatch.setattr(wp, "launch", lambda *a, **kw: None)
    with pytest.raises(ArithmeticError):
        metrics.observe(slots, gases, gross)


def _samples(n=5):
    groups = []
    for g, label in enumerate(gpu.GROUPS):
        size = n + g
        ids = 52_500_000 + 10_000 * g + np.arange(size, dtype=np.int64)
        i, v, j = np.indices((size, 4, 32))
        x = (
            1
            + ((i * (j + 1) + 3 * g) % 17) / 20
            + v * (i % 3 - 0.75) * (j + 1) / 500
        )
        x[:, :, 1] *= 10
        x[:, :, 2] *= 1e-31
        x[:, :, 3:] /= 4
        x[:, :, 4:8] *= 1e-22
        x[:, :, 4] *= -1
        x[:, :, 31] = 0
        x[:, :, 30] = 0.25
        x[:, :, 29] = 0
        x[0, :, 29] = 0.5
        groups.append(
            gpu.Sample(
                label,
                gpu.CELL if g else gpu.REFERENCE,
                ids,
                np.tile(ids, (4, 1)),
                np.ones((4, size), bool),
                x,
            )
        )
    return groups


def _literal(samples, draws):
    fixed = []
    for g, s in enumerate(samples):
        n = len(s.values)
        r, i = np.indices((draws, n))
        fixed.append(((g + r + i * r) % n).astype(np.int32))
    return fixed


def _oracle(samples, indices):
    baseline = samples[0].values[:, 0].mean(0)
    data = [s.values[k].mean(0) for s, k in zip(samples, indices, strict=True)]
    ref = data[0][0]
    means = dict(zip(metrics.METRICS, ref, strict=True))
    scale = [allowance(name, means) for name in metrics.METRICS]
    result = np.array(data)
    result[:, 1:] -= result[:, :1]
    result[0, 0] -= baseline
    result[1:, 0] -= ref
    return result / scale


def _compare(actual, samples, fixed, captured=None):
    point = _oracle(samples, [slice(None)] * 7)
    draws = np.array([_oracle(samples, ix) for ix in zip(*fixed, strict=True)])
    if captured is not None:
        observed = np.concatenate(captured).reshape(draws.shape)
        assert_allclose(observed, draws, atol=1e-10, rtol=0)
        print("max draw difference", np.max(abs(observed - draws)))
    q = np.quantile(draws, [1 / 35840, 1 - 1 / 35840], axis=0)
    assert actual["signed"].size == 896
    assert_allclose(actual["signed"], point, atol=1e-10, rtol=0)
    assert_allclose(
        actual["percentile"], np.moveaxis(q, 0, -1), atol=1e-10, rtol=0
    )
    assert_allclose(
        actual["distances"][..., 0], point - q[0], atol=1e-10, rtol=0
    )
    assert_allclose(
        actual["distances"][..., 1], q[1] - point, atol=1e-10, rtol=0
    )
    assert actual["rank_bound"] is None and actual["inference"] is False
    assert actual["rank_sensitive"] is None and actual["rank_bracket"] is None
    print(
        "draws, chunks, workspace bytes, percentile sha256",
        actual["draws"],
        actual["chunks"],
        actual["workspace_bytes"],
        sha256(actual["percentile"].tobytes()).hexdigest(),
    )


@pytest.mark.cuda
@pytest.mark.parametrize(("n", "paths"), [(5, 3), (257, 131)])
def test_layout(cuda, n, paths, monkeypatch):
    """Check every entry across incomplete path, block and replicate tiles."""
    captured = []
    launch = gpu._launch

    def capture(kernel, dim, *args):
        if kernel is gpu._retain:
            wp.synchronize_device(cuda)
            captured.append(args[0].numpy()[: args[1]].copy())
        launch(kernel, dim, *args)

    monkeypatch.setattr(gpu, "_launch", capture)
    samples = _samples(n)
    fixed = _literal(samples, 11)
    result = gpu.workload(
        samples, 11, prefix=LITERAL, fixed=fixed, rows=4, paths=paths
    )
    _compare(result, samples, fixed, captured)
    assert result["indices"] == 11 * sum(len(s.values) for s in samples)
    assert result["chunks"] == 3 * sum(ceil((n + g) / paths) for g in range(7))
    assert result["constant"][:, :, 30:].all()
    assert result["sparse"][:, :, [29, 31]].all()
    assert result["collapsed"][:, :, 31].all()
    assert result["constant"][:, 4:, 29].all()
    assert result["small"].all() == (n < 128)
    assert (result["limits"][0] == 0.25).all()
    assert (result["limits"][1:, 1:] == 0.25).all()
    assert (result["limits"][1:, 0] == 1).all()


@pytest.mark.cuda
def test_signed_offsets(cuda):
    """Keep point bias separate from paired perturbations and widths."""
    samples = _samples()
    for g, sample in enumerate(samples):
        sample.values[:, :, 3] = 0.5 + (g - 3 if g else 0) * 0.03
        sample.values[:, 2, 3] -= 0.006
    actual = gpu.workload(samples, 3, prefix=PREFIX, first=100)
    assert_allclose(
        actual["signed"][1:, 0, 3], np.arange(-2, 4) * 1.5, atol=1e-12
    )
    assert_allclose(actual["signed"][:, 2, 3], -0.3)
    assert_allclose(actual["distances"][..., 3, :], 0, atol=1e-12)
    assert actual["outside"][:, 2, 3].all()
    assert actual["outside"][1, 0, 3]


def _word(key, group, r, i, attempt=0):
    mask = 2**32 - 1
    x, y, z, w = i, r, attempt, 0
    for turn in range(10):
        a, b = divmod(3528531795 * x, 2**32)
        c, d = divmod(3449720151 * z, 2**32)
        x = (c ^ y ^ (key + turn * 2654435769)) & mask
        z = (a ^ w ^ (group + turn * 3144134277)) & mask
        y, w = d, b
    return x


@pytest.mark.cuda
@pytest.mark.parametrize("first", [0, 211])
def test_random(cuda, first):
    """Check counter indexing against direct arithmetic and tiled replay."""
    assert _word(0, 0, 0, 0) == 0x6627E8D5
    samples = _samples()
    fixed = []
    for g, sample in enumerate(samples):
        n = len(sample.values)
        indices = [
            [_word(PREFIX, g, r, i) % n for i in range(n)]
            for r in range(first, first + 17)
        ]
        fixed.append(np.array(indices, dtype=np.int32))
    for rows, paths in [(7, 4), (17, 13)]:
        result = gpu.workload(
            samples, 17, prefix=PREFIX, rows=rows, paths=paths, first=first
        )
        _compare(result, samples, fixed)


@pytest.mark.cuda
def test_rejection(cuda):
    """A literal counter needs a second word for this valid group size."""
    n = 349_999
    assert _word(PREFIX, 2, 4, 191) >= 2**32 // n * n
    assert _word(PREFIX, 2, 4, 191, 1) % n == 61811
    out = wp.zeros((1, 1), dtype=int, device=cuda)
    stages = wp.zeros(9, dtype=int, device=cuda)
    gpu._launch(
        gpu._indices, (1, 1), 1, 1, PREFIX, 2, 4, 191, n, out, out, stages
    )
    gpu._check(stages, [1] + [0] * 8)
    assert out.numpy()[0, 0] == 61811


@pytest.mark.cuda
def test_uncertainty_exceeds_quarter(cuda):
    """A centered shift with variable support cannot pass a quarter check."""
    samples = _samples()
    for sample in samples:
        sample.values[:, :, 3] = 0.5
        sample.values[:2, 1, 3] = [0.51, 0.49]
    samples[0].values[:2, :, 8] = [[0.51], [0.49]]
    fixed = _literal(samples, 3)
    for indices in fixed:
        indices[:2] = [[0], [1]]
    result = gpu.workload(samples, 3, prefix=LITERAL, fixed=fixed)
    assert_allclose(result["signed"][:, 1, 3], 0, atol=1e-13)
    assert result["outside"][:, 1, 3].all()
    assert result["outside"][0, 0, 8]


def test_rank_hold():
    """Hold if the outer rank crosses a limit despite an interior estimate."""
    point = np.zeros((7, 4, 32))
    tails = np.zeros((7, 4, 32, 2, 3))
    tails[0, 2, 0, 0] = [-0.24, -0.26, -0.22]
    tails[6, 0, 4, 1] = [0.99, 1.02, 0.9]
    result = gpu._diagnostics(
        point, np.zeros((7, 7, 32, 5)), tails, [128] * 7, True
    )
    assert result["rank_sensitive"].sum() == 2
    assert result["outside"][0, 2, 0] and result["outside"][6, 0, 4]
    tails[0, 2, 0, 0, 1] = -0.23
    with pytest.raises(ArithmeticError, match="ordering"):
        gpu._diagnostics(point, np.zeros((7, 7, 32, 5)), tails, [128] * 7, True)


def test_resolution():
    """Check exact tail ranks and an independent Chernoff bound."""
    assert gpu.FAMILY == 896 and gpu.DENOM == 35840
    assert (gpu.DRAWS - 1) // gpu.DENOM == 1000
    assert 0.55 < 20_000 / gpu.DENOM < 0.56
    with pytest.raises(ValueError):
        gpu.rank_error(20_000)
    assert 7.41e-7 < gpu.rank_error(gpu.DRAWS) < 7.43e-7
    mean = gpu.DRAWS / 35840
    bound = sum(np.exp(k - mean + k * np.log(mean / k)) for k in (799, 1201))
    assert 1792 * bound < 0.01
    print("rank union bound", gpu.rank_error(gpu.DRAWS), 1792 * bound)


@pytest.mark.cuda
def test_real_ranks(cuda):
    """Use full-size heaps on a short signed sequence with ties."""
    x = np.arange(3203)
    stream = np.column_stack(((x * 47) % 3203 - 1600, x % 5, -x)).astype(float)
    heap = wp.full((6, 1201), value=np.inf, dtype=wp.float64, device=cuda)
    result = wp.full((6, 3), value=np.nan, dtype=wp.float64, device=cuda)
    stages = wp.zeros(9, dtype=int, device=cuda)
    for start in range(0, len(x), 128):
        tile = wp.array(
            stream[start : start + 128], dtype=wp.float64, device=cuda
        )
        gpu._launch(gpu._retain, 6, tile, len(tile), heap, stages)
    gpu._launch(gpu._select, 6, heap, 1000, 0.0, 799, 1200, result, stages)
    gpu._check(stages, [0, 0, 0, 0, 0, 0, 26, 1, 0])
    ordered = np.sort(stream, axis=0)
    expected = np.stack([ordered, ordered[::-1]], axis=1)[[1000, 799, 1200]]
    assert_array_equal(result.numpy().reshape(3, 2, 3), expected.T)


def test_pairing_and_bounds():
    """Reject misplaced whole paths, broken manifests and invalid plans."""
    samples = _samples()
    s = samples[2]
    for changed in (
        replace(s, ids=s.ids[:, ::-1]),
        replace(s, variants=gpu.REFERENCE),
        replace(s, group=np.ma.masked),
        replace(s, variants=(*gpu.CELL[:-1], np.ma.masked)),
        replace(s, success=np.zeros_like(s.success)),
        replace(s, manifest=s.manifest[:-1]),
        replace(s, values=s.values.astype(np.float32)),
        replace(s, manifest=s.manifest - 10_000, ids=s.ids - 10_000),
    ):
        with pytest.raises(ValueError):
            gpu.workload(
                [*samples[:2], changed, *samples[3:]], 3, prefix=PREFIX
            )
    for field, value in ((0, 0), (1, np.nan), (29, np.inf), (7, -1)):
        bad = _samples()
        bad[5].values[1, 1, field] = value
        with pytest.raises(ValueError):
            gpu.workload(bad, 3, prefix=PREFIX)
    for kwargs in (dict(paths=0), dict(rows=257), dict(first=gpu.DRAWS)):
        with pytest.raises(ValueError):
            gpu.workload(samples, 3, prefix=PREFIX, **kwargs)
    with pytest.raises(MemoryError):
        gpu.workload(samples, 3, prefix=PREFIX, memory_limit=1)
    fixed = _literal(samples, 3)
    fixed[0][0, 1] = -1
    with pytest.raises(ValueError):
        gpu.workload(samples, 3, prefix=LITERAL, fixed=fixed)
    duplicate = s.manifest.copy()
    duplicate[2] = duplicate[1]
    with pytest.raises(ValueError):
        replace(s, manifest=duplicate, ids=np.tile(duplicate, (4, 1))).validate(
            2
        )
    s.ids[3, :2] = s.ids[3, 1::-1]
    with pytest.raises(ValueError):
        gpu.workload(samples, 3, prefix=PREFIX)


@pytest.mark.cuda
def test_bad_scales(cuda):
    """Stop on a zero gross denominator even in just one resample."""
    samples = _samples()
    fixed = _literal(samples, 3)
    samples[0].values[0, 0, 6:8] = 0
    with pytest.raises(ArithmeticError, match="stages"):
        gpu.workload(samples, 3, prefix=LITERAL, fixed=fixed)
    samples[0].values[:, 0, 6:8] = 0
    with pytest.raises(ArithmeticError, match="scale"):
        gpu.workload(samples, 3, prefix=LITERAL, fixed=fixed)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "kernel",
    [
        gpu._summaries,
        gpu._point,
        gpu._indices,
        gpu._partials,
        gpu._accumulate,
        gpu._contrasts,
        gpu._retain,
        gpu._select,
    ],
)
def test_missing_launch(cuda, monkeypatch, kernel):
    """Detect a single skipped launch even when a stale buffer is finite."""
    launch = gpu._launch
    skipped = []

    def omit(target, *args):
        if target is kernel and not skipped:
            skipped.append(target)
            return
        launch(target, *args)

    monkeypatch.setattr(gpu, "_launch", omit)
    with pytest.raises(ArithmeticError, match="stages"):
        gpu.workload(_samples(), 3, prefix=PREFIX, first=50, rows=2, paths=4)
    assert skipped


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("cut", "tags"), [(12, pilot.TAGS), (15, ((2, 1), (0, 1))), (16, ((2, 2),))]
)
def test_wet_bin_ambiguity(cuda, cut, tags):
    """Exercise full wet-volume arithmetic on both sides of each edge."""
    radius = cut * 1e-9
    core = sum(pilot.UNIT * tags[0] / pilot.DENSITY[:2])

    def film(r):
        return (4 * pi * r**3 / 3 - core) * pilot.DENSITY[2]

    middle = film(radius)
    if cut == 12:
        assert middle == float.fromhex("0x1.147dae3fc7035p-68")
    offset = 128 * np.finfo(float).eps
    for first, ambiguous in (
        (film(radius * (1 - offset)), False),
        (film(radius * (1 + offset)), False),
        (np.nextafter(middle, 0), True),
        (middle, True),
        (np.nextafter(middle, np.inf), True),
    ):
        rest = sum(pilot.FILM) - first
        films = np.array(
            [first] + [rest / max(1, len(tags) - 1)] * (len(tags) - 1)
        )
        gas = np.array(pilot.GAS)
        release = rest if cut == 16 else 0.0
        gas[1] += release / pilot.VOLUME
        frame = Frame(0.24, np.array(tags), films, gas, 0.0, release)
        slots = np.zeros((1, 4, 4))
        slots[0, : len(tags)] = np.column_stack(
            (np.ones(len(tags)), tags, films)
        )
        args = slots, gas[None], np.array([[0.0, release]])
        print(
            "edge",
            cut,
            float(first).hex(),
            pilot.observe(frame)[f"count_{cut}"],
            "refuse" if ambiguous else "compare",
        )
        if ambiguous:
            with pytest.raises(ArithmeticError, match="Ambiguous wet radius"):
                metrics.observe(*args)
        else:
            _check_frame(metrics.observe(*args)[0], frame)


def test_plain_arrays():
    """A mask cannot turn missing or invalid data into valid evidence."""
    samples = _samples()
    s = samples[0]
    for field in ("manifest", "ids", "success", "values"):
        hidden = np.ma.array(getattr(s, field), copy=True)
        if field == "success":
            hidden[3, 0] = False
        if field == "ids":
            hidden[3, :2] = hidden[3, 1::-1].copy()
        if field == "values":
            hidden[1, 0, 6] = np.nan
        hidden.mask = True
        with pytest.raises(ValueError, match="plain"):
            replace(s, **{field: hidden}).validate(0)
    fixed = _literal(samples, 3)
    fixed[1] = np.ma.array(fixed[1], mask=True)
    with pytest.raises(ValueError):
        gpu.workload(samples, 3, prefix=LITERAL, fixed=fixed)
    for i in range(3):
        endpoints = list(_endpoints())
        endpoints[i] = np.ma.array(endpoints[i], mask=True)
        with pytest.raises(ValueError, match="plain"):
            metrics.observe(*endpoints)
    for i in range(2):
        values = np.zeros((1, 32))
        values[0, 4] = 1e-46
        control = [values, np.zeros(1)]
        for invalid in (
            np.ma.array(control[i], mask=True),
            control[i].astype(np.float32),
        ):
            args = control.copy()
            args[i] = invalid
            with pytest.raises(ArithmeticError, match="binary64"):
                metrics.check_zero(*args)


def test_fraction_domain():
    """Reject invalid mixed, count, material and composition fractions."""
    sample = _samples()[0]
    for col in (3, *range(8, 32)):
        for value in (np.nextafter(1.0, 2.0), -0.01):
            sample.values[0, 2, col] = value
            with pytest.raises(ValueError, match="metrics"):
                sample.validate(0)
            control = np.zeros((1, 32))
            control[0, col] = value
            with pytest.raises(ArithmeticError):
                metrics.check_zero(control, np.zeros(1))
        sample.values[0, 2, col] = 1.0
    sample.validate(0)


@pytest.mark.cuda
def test_support(cuda):
    """Check all summary fields on raw and paired paths across two blocks."""
    samples = _samples(257)
    for sample in samples:
        sample.values[:, :, 28] = 1.0
        sample.values[:3, :, 28] = 0.5
        sample.values[:, :, 27] = 0.5
        sample.values[::2, :, 27] = 0.25
    result = gpu.workload(
        samples, 3, prefix=LITERAL, fixed=_literal(samples, 3)
    )
    assert result["sparse"][:, :4, 28].all()
    assert not result["sparse"][:, :4, 27].any()
    base = dict(
        zip(metrics.METRICS, samples[0].values[:, 0].mean(0), strict=True)
    )
    scale = np.array([allowance(key, base) for key in metrics.METRICS])
    for g, sample in enumerate(samples):
        raw = sample.values
        columns = np.concatenate((raw, raw[:, 1:] - raw[:, :1]), axis=1)
        report = result["summary"][g]
        assert_allclose(
            (report[..., 0] - columns.mean(0)) / scale, 0, atol=1e-10
        )
        assert_array_equal(report[..., 1], columns.min(0))
        assert_array_equal(report[..., 2], columns.max(0))
        assert_array_equal(report[..., 3], np.count_nonzero(columns, axis=0))
        assert_array_equal(
            report[..., 4], np.count_nonzero(columns != 1, axis=0)
        )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "axis", "occurrence"),
    [
        (gpu._summaries, 0, 1),
        (gpu._summaries, 1, 1),
        (gpu._point, 0, 1),
        (gpu._indices, 0, 1),
        (gpu._indices, 1, 1),
        (gpu._indices, 1, 2),
        (gpu._partials, 0, 1),
        (gpu._partials, 1, 1),
        (gpu._partials, 2, 2),
        (gpu._accumulate, 0, 1),
        (gpu._accumulate, 1, 2),
        (gpu._contrasts, 0, 2),
        (gpu._contrasts, 1, 1),
        (gpu._retain, 0, 2),
        (gpu._select, 0, 1),
    ],
)
def test_short_grid(cuda, monkeypatch, kernel, axis, occurrence):
    """Actually shorten one submitted dimension, retaining the same inputs."""
    launch = gpu._launch
    seen = 0

    def truncate(target, dim, *args):
        nonlocal seen
        if target is kernel:
            seen += 1
            if seen == occurrence:
                extent = [dim] if isinstance(dim, int) else list(dim)
                assert extent[axis] > 1
                extent[axis] -= 5 if extent[axis] == 128 else 1
                dim = extent[0] if isinstance(dim, int) else tuple(extent)
        launch(target, dim, *args)

    monkeypatch.setattr(gpu, "_launch", truncate)
    wide = (kernel is gpu._partials and axis == 1) or kernel is gpu._summaries
    samples = _samples(257 if wide else 5)
    with pytest.raises(ArithmeticError, match="stages"):
        gpu.workload(
            samples,
            3,
            prefix=LITERAL,
            fixed=_literal(samples, 3),
            rows=2,
            paths=131 if wide else 3,
        )
    assert seen >= occurrence


@pytest.mark.cuda
def test_short_observation(cuda, monkeypatch):
    """Reject a missing final endpoint."""
    launch = wp.launch

    def truncate(kernel, dim, *args, **kwargs):
        launch(kernel, dim - 1, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", truncate)
    with pytest.raises(ArithmeticError, match="Missing observation"):
        metrics.observe(*_endpoints())
