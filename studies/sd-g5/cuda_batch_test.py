"""Same-device equivalence and failure boundaries for CUDA path batches."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal, assert_equal
from pilot import GAS

if os.environ.get("G5_REQUIRE_CUDA") == "1":
    import warp as wp
else:
    wp = pytest.importorskip("warp")

import cuda_path as path  # noqa: E402

WET = ((2.6, 0.174), (0.4, 0.8), (0.15, 0.3))
WAIT = (10, 0.174)
STREAMS = ((WAIT, *WET[1:]), (WET[0], WAIT, WAIT), (*WET[:2], WAIT), WET)
STAGES = (path._propose, path._locate, path._accept, path._commit)


@pytest.fixture(scope="module")
def cuda():
    """Require the selected GPU when running the CUDA gate."""
    if not wp.is_cuda_available():
        if os.environ.get("G5_REQUIRE_CUDA") == "1":
            pytest.fail("Required cuda:0 unavailable")
        pytest.skip("CUDA unavailable")
    return wp.get_device("cuda:0")


def test_preflight():
    """Only an explicit optimized request on CUDA can raise the cap."""
    for mode in ("auto", "Optimized", None, True, ["optimized"]):
        with pytest.raises(ValueError, match="algorithm_mode"):
            path.paths([0], [0.24], [WET], device="cpu", algorithm_mode=mode)
    for mode, cap in (("reference", 33), ("optimized", 256)):
        for n in (0, cap + 1):
            with pytest.raises(ValueError, match="distinct path IDs"):
                path.paths(range(n), [0.24], [WET] * n, algorithm_mode=mode)
    with pytest.raises(ValueError, match="require CUDA"):
        path.paths([0], [0.24], [WET], device="cpu", algorithm_mode="optimized")


def test_reference_cpu():
    """Explicit reference mode keeps the default Warp CPU fixture path."""
    args = ([7], [0.24], [WET])
    (default,) = path.paths(*args, device="cpu")
    (reference,) = path.paths(*args, device="cpu", algorithm_mode="reference")
    assert_array_equal(default.flights, reference.flights, strict=True)


def test_workspace(monkeypatch):
    """Even one byte below the allocation budget must reject before upload."""
    n, attempts = 256, 16384
    history = (
        n * attempts * np.dtype(path.clock._Segment.numpy_dtype()).itemsize
    )
    log = n * 19 * np.dtype(path._Leg.numpy_dtype()).itemsize
    inputs = n * (np.dtype(path._Box.numpy_dtype()).itemsize + 3 * 16) + 16 * 8
    budget = path._workspace_bytes(n)
    assert budget >= history + 2 * (log + inputs) + 16 * 2**20
    device = SimpleNamespace(is_cuda=True, free_memory=budget + 2**31 - 1)

    def resolve(name):
        assert name == "cuda:1"
        return device

    def unexpected(*args, **kwargs):
        pytest.fail("allocated before checking workspace")

    monkeypatch.setattr(wp, "get_device", resolve)
    for name in ("array", "empty", "zeros"):
        monkeypatch.setattr(wp, name, unexpected)
    with pytest.raises(MemoryError, match="2 GiB"):
        path.paths(
            range(n),
            [0.24],
            [WET] * n,
            device="cuda:1",
            algorithm_mode="optimized",
        )


@pytest.mark.cuda
@pytest.mark.parametrize("n", [65, 256])
def test_wet_batches(cuda, n):
    """Match every named field across order, warp and chunk boundaries."""
    times = (0.03, 0.06, 0.12, 0.24)
    ids = [(i * 73 + 17) % 257 + 1000 for i in range(n)]

    def run(rows, mode):
        return path.paths(
            rows,
            times,
            [STREAMS[i % 4] for i in rows],
            gas_kg_m3=[[GAS[0] + i * 1e-10, GAS[1] + i * 1e-12] for i in rows],
            film_kg=[
                [1e-21 * (1 + (i + j) * 1e-5) for j in range(4)] for i in rows
            ],
            device=cuda,
            algorithm_mode=mode,
        )

    reference = [
        p
        for start in range(0, n, 32)
        for p in run(ids[start : start + 32], "reference")
    ]
    actual = run(ids[::-1], "optimized")
    assert {len(p.frames) - len(times) for p in actual} == {0, 1, 2, 3}
    for i, got, ref in zip(ids, reversed(actual), reference, strict=True):
        assert i == got.path_id == ref.path_id
        # Structured array equality ignores padding, including inside boxes.
        assert_array_equal(
            got.flights, ref.flights, strict=True, err_msg=str(i)
        )
        for a, b in zip(got.frames, ref.frames, strict=True):
            assert_equal(vars(a), vars(b), err_msg=str(i))


@pytest.mark.cuda
def test_geometry(cuda, monkeypatch):
    """Exercise all four real launches per round, including the idle tail."""
    launch = wp.launch
    calls = []

    def record(kernel, dim, inputs, **kwargs):
        assert wp.get_device(kwargs["device"]) == cuda
        calls.append((kernel, dim, inputs[0], kwargs.get("block_dim")))
        return launch(kernel, dim, inputs, **kwargs)

    monkeypatch.setattr(wp, "launch", record)
    for options, n, block in (
        ({}, 33, None),
        ({"algorithm_mode": "optimized"}, 65, 32),
    ):
        calls.clear()
        path.paths(
            range(n),
            [0.125],
            [WET] * n,
            law="zero",
            kernel="constant",
            **options,
        )
        assert calls == [
            (stage, n, k, block) for k in range(4) for stage in STAGES
        ]


@pytest.mark.cuda
def test_late_wet_failure(cuda):
    """An unresolved crossing in the last lane vetoes the whole batch."""
    draws = [STREAMS[0]] * 64 + [((3.6242897688442595, 0.4), *WET[1:])]
    with pytest.raises(
        ArithmeticError, match="Path 64: unresolved crossing"
    ) as caught:
        path.paths(
            range(65),
            (0.12, 0.12000003309188516),
            draws,
            device=cuda,
            algorithm_mode="optimized",
        )
    records = caught.value.records
    assert (records[:64]["stage"] == 4).all()
    assert (records[:64]["status"] == 1).all()
    assert records[64, 0]["stage"] == 4 and records[64, 1]["status"] == 7


@pytest.mark.cuda
@pytest.mark.parametrize("stage", STAGES, ids=lambda stage: stage.key)
@pytest.mark.parametrize("truncate", [False, True])
def test_missing_stage(cuda, monkeypatch, stage, truncate):
    """Detect incomplete final-round launches even after an observation."""
    launch = wp.launch

    def skip(kernel, dim, inputs, **kwargs):
        if kernel is stage and inputs[0] == 3:
            if not truncate:
                return None
            dim -= 1
        return launch(kernel, dim, inputs, **kwargs)

    monkeypatch.setattr(wp, "launch", skip)
    failed = 64 if truncate else 0
    with pytest.raises(
        ArithmeticError, match=f"Path {failed}: missing launch"
    ) as caught:
        path.paths(
            range(65),
            [0.125],
            [WET] * 65,
            kernel="constant",
            law="zero",
            device=cuda,
            algorithm_mode="optimized",
        )
    assert caught.value.records[64, 3]["stage"] == STAGES.index(stage)
