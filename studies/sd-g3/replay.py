"""Opt-in comparison against the sealed pre-integration G2 vectors."""
# ruff: noqa: S101 -- test runner refuses optimized Python.

import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import particula
import pytest
import warp as wp
from particula import _cpu_batch
from particula.dynamics.coagulation.particle_resolved_step import (
    _brownian_window as window,
)
from particula.execution.cpu_configuration import cpu_process_identity
from particula.execution.cpu_restart import load_cpu_checkpoint
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.recording import run_until
from particula.gpu.kernels import _super_droplet_window as cuda
from particula.gpu.kernels._super_droplet_window import _cuda_pass
from particula.particles.particle_data import ParticleData

MANIFEST = "57740ed43fe5104389595fa521af6795cf0bccae080d8d824603ff76644a5a1c"
MASS = 4 * np.pi / 3 * 1400.0 * (10e-9) ** 3


def digest(*arrays):
    """Fingerprint shape, dtype and ordered array values."""
    sha = hashlib.sha256()
    for a in arrays:
        sha.update(str((a.shape, a.dtype)).encode())
        sha.update(np.ascontiguousarray(a).view(np.uint8))
    return sha.hexdigest()


def payload(state):
    """Preserve the reference field order, including holes."""
    return digest(
        state.population,
        state.masses,
        state.charge,
        state.volume,
        state.density,
    )


def legacy(where):
    """Resume a native CPU snapshot created before the prototype."""
    from particula.execution.tests.prepared_restart_capture_test import scenario

    expected = json.loads((where / "legacy.json").read_bytes())
    _, process, dt = scenario("coagulation")
    assert repr(cpu_process_identity(process)) == expected["identity"]
    assert dt == expected["dt"]
    sim = CPUSimulation.resume(
        load_cpu_checkpoint(where / "legacy.pcr"), process
    )
    run_until(sim, 5.5 * dt)
    assert {
        str(k): digest(v) for k, v in _cpu_batch.arrays(sim.snapshot()).items()
    } == expected["after"]
    assert hashlib.sha256(sim.checkpoint().rng).hexdigest() == expected["rng"]
    print("Legacy native process, state and stream match")


def fresh_box(w):
    """Construct a fresh eligible box at the pinned concentration."""
    n = 8192 // w
    masses = np.zeros((1, n, 2))
    masses[0, ::2, 0] = MASS
    masses[0, 1::2, 1] = 8 * MASS
    return ParticleData(
        population=np.full((1, n), float(w)),
        charge=np.zeros((1, n)),
        density=np.full(2, 1400.0),
        masses=masses,
        volume=np.array([8192 / 1e13]),
        distribution_type="particle_resolved",
    )


def initial(backend, w, passes, index=0):
    """Initialize the pinned sampler from a fresh alternating box."""
    return window._start(
        fresh_box(w),
        box_id=index,
        backend=backend,
        sampler="pcg64",
        time_step=40.0 / passes,
        temperature=293.0,
        pressure=101325.0,
    )


def replay(backend, vector, archived):
    """Check every pass and compare uninterrupted and resumed paths."""
    w, passes = vector["arm"]
    assert vector["seed"] == [0x47324201, 2, w, passes, 0]
    if archived is not None:
        assert archived["original"]["arm"] == vector["arm"]
        assert archived["seed"] == vector["seed"]
        assert len(archived["steps"]) == passes
    observed = []
    current = initial(backend, w, passes)
    rate = "numpy_rate" if backend == "numpy" else "rate"
    for idx in range(passes):
        (out,) = window._advance((current,))
        current = out.window
        if current.time == 20:
            saved = deepcopy(current)
        k, p, batch = out.data.T
        actual = dict(
            schedule=digest(out.pairs, out.tickets),
            decisions=digest(out.tickets < p, batch),
            payload=payload(current.snapshot()),
            clock=current.time,
            step=current.completed,
            rng=json.loads(current.stream),
            bound=out.bound,
        )
        actual[rate] = digest(k, p)
        observed.append(actual)
        if archived is not None:
            row = archived["steps"][idx]
            for key, value in actual.items():
                assert value == row[key], (backend, w, passes, idx + 1, key)
    encoded = json.dumps(observed, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(encoded.encode()).hexdigest() == vector[rate]
    assert current.time == 40
    for _ in range(passes // 2):
        saved = window._advance((saved,))[0].window
    assert saved == current
    with pytest.raises(ValueError, match="40 s"):
        window._advance((current,))
    print(backend, w, passes, "all steps and 20 s restart match", flush=True)


def transactions(backend):
    """Inject a failure after both streams have been consumed."""
    a, b = (initial(backend, 4, 64, i) for i in (0, 1))
    clean = window._advance((a, b))
    reverse = window._advance((b, a))
    assert a.stream != b.stream
    assert clean[0].window.stream != clean[1].window.stream
    assert not np.array_equal(clean[0].pairs, clean[1].pairs)
    assert not np.array_equal(clean[0].tickets, clean[1].tickets)
    # Derive the second box's first draw separately from the adapter.
    rng = np.random.Generator(np.random.PCG64([0x47324201, 2, 4, 64, 1]))
    expected_pairs = rng.permutation(np.arange(2048)).reshape(-1, 2)
    np.testing.assert_array_equal(clean[1].pairs, expected_pairs)
    np.testing.assert_array_equal(clean[1].tickets, rng.random(1024))
    assert json.loads(clean[1].window.stream) == rng.bit_generator.state
    step = window._step
    completed = []

    def fail_after_draw(x):
        staged = step(x)
        completed.append(staged.window)
        if x.box_id == 1:
            raise ArithmeticError("late box failure")
        return staged

    with (
        patch.object(window, "_step", fail_after_draw),
        pytest.raises(ArithmeticError, match="late box"),
    ):
        window._advance((a, b))
    assert (a, b) == tuple(initial(backend, 4, 64, i) for i in (0, 1))
    retry = window._advance((a, b))
    assert completed == [x.window for x in clean]
    for x, y, z in zip(clean, reversed(reverse), retry, strict=True):
        assert x.window == y.window == z.window
        for attr in ("pairs", "tickets", "data"):
            assert (
                digest(getattr(x, attr))
                == digest(getattr(y, attr))
                == digest(getattr(z, attr))
            )
    print(backend, "box reordering, rollback and retry match")


def compilation_options():
    """Reject a change in kernel arithmetic before resuming a stream."""
    checkpoint = initial("cuda:0", 4, 64)
    options = wp.get_module_options(cuda)
    for key, changed in (("fuse_fp", False), ("fast_math", True)):
        saved = options[key]
        try:
            wp.set_module_options({key: changed}, module=cuda)
            with pytest.raises(ValueError, match="floating-point options"):
                window._advance((checkpoint,))
        finally:
            wp.set_module_options({key: saved}, module=cuda)
    print("Changed CUDA fusion and fast math rejected")


def partial_readback():
    """Fail box two after counts arrive but before the masses are copied."""
    inputs = tuple(initial("cuda:0", 4, 64, i) for i in (0, 1))
    expected = window._advance(inputs)
    readback = cuda._readback
    calls = []

    def fail(destination, source):
        calls.append(destination.ndim)
        if len(calls) == 4:
            raise RuntimeError("injected mass readback failure")
        readback(destination, source)

    with (
        patch.object(cuda, "_readback", fail),
        pytest.raises(RuntimeError, match="injected mass"),
    ):
        window._advance(inputs)
    assert calls == [1, 2, 1, 2]
    assert inputs == tuple(initial("cuda:0", 4, 64, i) for i in (0, 1))
    # Only a host exception was injected. Verify the context before retry.
    wp.synchronize_device("cuda:0")
    retry = window._advance(inputs)
    for x, y in zip(expected, retry, strict=True):
        assert x.window == y.window
        assert digest(x.pairs, x.tickets, x.data) == digest(
            y.pairs, y.tickets, y.data
        )
    print("Partial device readback discarded, healthy-context retry matched")


def boundaries():
    """Exercise both sides of an unequal-radius acceptance threshold."""
    state = initial("numpy", 4, 32).snapshot()
    radius = state.radii[0, :2]
    d, g, v = window._get_brownian_transport(
        radius, state.total_mass[0, :2], 293.0, 101325.0
    )
    props = np.stack((radius, d, abs(g), v))

    def apply(fn, u):
        x = state.copy()
        data = fn(x, np.array([[1, 0]]), np.array([u]), props, 2047, 1.25, 0.25)
        return data[0], payload(x)

    thresholds = []
    for fn in (window._numpy_pass, _cuda_pass):
        (_, p, _), _ = apply(fn, 0.0)
        thresholds.append(p)
        for ticket in (np.nextafter(p, 0.0), p, np.nextafter(p, 1.0)):
            (_, prob, batch), result = apply(fn, ticket)
            assert prob == p and batch == (4 if ticket < p else 0)
            assert (payload(state) == result) == (ticket >= p)
        print(fn.__name__, "heterogeneous strict boundary", p)
    assert thresholds[0] == thresholds[1]


def aggregate_blind_spots():
    """Unchanged population summaries can hide distinct ordered payloads."""
    # Two equal-weight monomers change places. This cannot be detected
    # from any permutation-invariant aggregate.
    state = initial("numpy", 4, 32).snapshot()
    # Start with fresh input so the marker on snapshots cannot mask a
    # failure to reject an initial permutation.
    swapped = fresh_box(4)
    swapped.masses[0, [0, 1]] = swapped.masses[0, [1, 0]]
    assert payload(state) != payload(swapped)
    with pytest.raises(ValueError, match="initial Brownian"):
        window._start(
            swapped,
            box_id=0,
            backend="numpy",
            sampler="pcg64",
            time_step=1.25,
            temperature=293.0,
            pressure=101325.0,
        )

    # In overflow, exchange eight A units for one B. Keep each volume,
    # both material totals and the number of mixed particles.
    for first, second in (
        (np.array([[1, 8], [10, 0]]), np.array([[9, 0], [2, 8]])),
        (np.array([[2, 16], [11, 8]]), np.array([[10, 8], [3, 16]])),
    ):
        sizes = first.sum(axis=1)
        assert np.all(sizes >= 9)
        assert np.array_equal(sizes, second.sum(axis=1))
        assert np.array_equal(first.sum(axis=0), second.sum(axis=0))
        assert np.count_nonzero(
            first.min(axis=1) * 10 >= sizes
        ) == np.count_nonzero(second.min(axis=1) * 10 >= sizes)
        state.masses[0, :2] = first * MASS
        swapped.masses[0, :2] = second * MASS
        assert payload(state) != payload(swapped)
    print("Slot order and overflow swaps distinguished")


def main(root):
    """Verify the original evidence and runtime before comparing paths."""
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    assert (
        Path(particula.__file__).resolve()
        == Path.cwd() / "particula/__init__.py"
    )
    raw = Path(__file__).with_name("fingerprints.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "c1e93aa861edf7af2e3bce23f448fee903535f3290de6c8f39f1b26625433867"
    )
    frozen = json.loads(raw)
    archived = [None] * 6
    if root is not None:
        manifest = (root / "SHA256SUMS").read_bytes()
        assert hashlib.sha256(manifest).hexdigest() == MANIFEST
        for line in manifest.decode().splitlines():
            sha, name = line.split(maxsplit=1)
            assert (
                hashlib.sha256((root / name).read_bytes()).hexdigest() == sha
            ), name
        where = root / ".artifacts/sd-g2/oracle"
        archived = json.loads((where / "scored.json").read_bytes())["vectors"]
        legacy(where)
    wp.init()
    gpu = wp.get_device("cuda:0")
    assert (
        gpu.is_cuda
        and gpu.arch == frozen["arch"]
        and gpu.name == frozen["device"]
    )
    assert (sys.version.split()[0], np.__version__, wp.__version__) == (
        frozen["python"],
        frozen["numpy"],
        frozen["warp"],
    )
    wp.set_mempool_enabled(gpu, False)
    print("cuda:0", gpu.name, "free bytes", gpu.free_memory)
    assert 512 * 2**20 + 256 * 8192 < min(4 * 2**30, gpu.free_memory // 2)
    vectors = frozen["vectors"]
    assert [v["arm"] for v in vectors] == [
        [w, p] for w in (1, 2, 4) for p in (32, 64)
    ]
    compilation_options()
    partial_readback()
    boundaries()
    aggregate_blind_spots()
    for backend in ("numpy", "cuda:0"):
        transactions(backend)
        for vector, full in zip(vectors, archived, strict=True):
            replay(backend, vector, full)
    print("Passed all six frozen arms per backend")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("usage: replay.py [archive]")
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else None)
