"""Focused opt-in tests for the private GPU-resident dry Brownian window."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from math import pi

import numpy as np
import pytest

from particula.dynamics.coagulation.particle_resolved_step import (
    _brownian_resident_window as resident,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    _brownian_window as baseline,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet as sd,
)
from particula.particles.particle_data import ParticleData


def _g2_box(weight: int = 4) -> ParticleData:
    """Construct the exact dry G2 alternating 10/20 nm box."""
    n_slots = 8192 // weight
    mass_a = 4.0 * pi / 3.0 * 1400.0 * (10e-9) ** 3
    masses = np.zeros((1, n_slots, 2), dtype=np.float64)
    masses[0, ::2, 0] = mass_a
    masses[0, 1::2, 1] = 8.0 * mass_a
    return ParticleData(
        population=np.full((1, n_slots), float(weight), dtype=np.float64),
        masses=masses,
        charge=np.zeros((1, n_slots), dtype=np.float64),
        density=np.full(2, 1400.0, dtype=np.float64),
        volume=np.array([8192.0 / 1e13], dtype=np.float64),
        distribution_type="particle_resolved",
    )


def _require_verified_cuda():
    """Skip CUDA tests when Warp or the verified RTX 5060 stack is absent."""
    if (
        sys.version_info[:3] != (3, 12, 12)
        or sys.byteorder != "little"
        or np.__version__ != "2.3.4"
        or np.dtype(np.intp).itemsize != 8
    ):
        pytest.skip("exact pinned Python/NumPy runtime required")
    wp = pytest.importorskip("warp", reason="Warp not installed")
    from particula.gpu.kernels import _super_droplet_resident as gpu_res

    try:
        wp.init()
        device = gpu_res._device()
    except (ValueError, RuntimeError) as exc:
        pytest.skip(f"verified CUDA device unavailable: {exc}")
    return wp, gpu_res, device


def test_resident_controls_and_identity_validation():
    """Reject invalid controls and verify distinct contract identity on CPU."""
    box = _g2_box(weight=4)
    for bad in (
        dict(box_id=True),
        dict(box_id=-1),
        dict(box_id=2**32),
        dict(time_step=2.5),
        dict(time_step=np.array(1.25)),
        dict(temperature=293.15),
        dict(pressure=100000.0),
        dict(max_volume_index=7),
        dict(max_volume_index=4096 + 8 * 4096 + 1),
        dict(max_volume_index=True),
        dict(pool_size=0),
        dict(pool_size=-10),
        dict(pool_size=True),
        dict(_ceiling=0.0),
        dict(_ceiling=0.30),
    ):
        kwargs = dict(box_id=2048, time_step=1.25)
        kwargs.update(bad)
        with pytest.raises((ValueError, TypeError)):
            resident.open_resident_window(box, **kwargs)

    # Reject an oversized random pool before generating any host words.
    oversize = resident.default_pool_size(2048, 32) + 1
    with pytest.raises(ValueError, match="pool_size"):
        resident.open_resident_window(
            box, box_id=0, time_step=1.25, pool_size=oversize
        )

    # Non-canonical negative zero must be rejected before GPU allocation.
    bad_zero = _g2_box(weight=4)
    bad_zero.masses[0, 0, 1] = -0.0
    with pytest.raises(ValueError, match="positive zeros"):
        resident.open_resident_window(bad_zero, box_id=2048, time_step=1.25)

    # Distinct identity from baseline _brownian_window.
    res_id = resident._resident_identity(4096)
    base_id = baseline._identity("pcg64", "cuda:0")
    assert res_id != base_id
    assert "G2-resident-lattice-v1" in res_id
    assert "smax-4096" in res_id


def test_lattice_transport_and_memory_estimate():
    """Verify lattice table invariants and conservative memory sizing."""
    pytest.importorskip("warp", reason="Warp not installed")
    from particula.dynamics.coagulation.brownian_kernel import (
        _get_brownian_transport,
    )
    from particula.gpu.kernels import _super_droplet_resident as gpu_res

    table = gpu_res._build_lattice_transport(64)
    assert table.shape == (65, 5)
    assert not table.flags.writeable
    assert np.all(table[0] == 0.0)
    assert np.all(np.isfinite(table[1:]))
    assert np.all((table[1:, :4] > 1e-60) & (table[1:, :4] < 1e60))

    assert gpu_res._VOLUME == baseline._VOLUME
    assert gpu_res._DENSITY == baseline._DENSITY
    assert gpu_res._MASS_A == baseline._MASS
    assert gpu_res._MASS_B == 8 * baseline._MASS
    assert gpu_res._ADMISSION_CEILING == resident._ADMISSION_CEILING
    assert (
        gpu_res._MAX_ALLOWED_VOLUME_INDEX == resident._MAX_ALLOWED_VOLUME_INDEX
    )

    # Initial monomer transport uses the same radii and masses as ParticleData.
    box = _g2_box(weight=4)
    r = box.radii[0, :2]
    d, g, v = _get_brownian_transport(r, box.total_mass[0, :2], 293.0, 101325.0)
    np.testing.assert_array_equal(
        table[[1, 8], :4], np.column_stack((r, d, abs(g), v))
    )

    # Mixed coalescence products also need correct transport. Lattice row s
    # contains s monomer volumes, so r scales as s^(1/3) and speed as s^(-1/2).
    from particula.util.constants import BOLTZMANN_CONSTANT

    s = np.arange(1, 65)
    radius = 10e-9 * np.cbrt(s)
    mass = (4 * pi / 3) * 1400 * (10e-9) ** 3 * s
    speed = np.sqrt(8 * BOLTZMANN_CONSTANT * 293 / (pi * mass))
    np.testing.assert_allclose(table[1:, 0], radius, rtol=2e-14, atol=0)
    np.testing.assert_allclose(table[1:, 3], speed, rtol=2e-14, atol=0)
    np.testing.assert_allclose(table[1:, 4], np.log(radius), rtol=2e-14, atol=0)

    # Worst-case G2 box (weight=1, passes=64) stays well below 4 GiB.
    max_pool = resident.default_pool_size(8192, 64)
    est = gpu_res._estimate_device_bytes(8192, 4096, max_pool)
    assert est < 16 * 2**20

    class _FakeDevice:
        """Minimal device stub for testing VRAM limit enforcement."""

        free_memory = 1 * 2**30

    with pytest.raises(MemoryError, match="VRAM limit"):
        gpu_res._check_vram_budget(_FakeDevice(), 600 * 2**20)


@pytest.mark.warp
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_dry_pair_pass_rates_and_member_debits(device):
    """Probe detached pair arithmetic without opening a resident window."""
    wp = pytest.importorskip("warp")
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    from particula.gpu.kernels._super_droplet_resident import (
        _build_lattice_transport,
    )
    from particula.gpu.kernels._super_droplet_window import _collide
    from particula.gpu.kernels.tests._coagulation_validation_support import (
        Fixture,
        brownian_rate_from_properties,
    )

    # Each pair contains one 10 nm and one 20 nm droplet type. Compare
    # transport from the resident lattice to a separate SI rate calculation.
    fixture = Fixture(
        name="monomers",
        radii=np.array([[10e-9, 20e-9]]),
        density=np.full((1, 2), 1400.0),
        charges=np.zeros((1, 2)),
        temperature=np.array([293.0]),
        pressure=np.array([101325.0]),
        dissipation=np.zeros(1),
        fluid_density=np.ones(1),
        active=((0, 1),),
    )
    rate = brownian_rate_from_properties(fixture, 0, 0, 1)
    props = _build_lattice_transport(8)[[1, 8], :4].T
    initial = np.array([1, 1, 3, 3, 2, 4, 4, 2, 4, 2, 6, 2], dtype=float)
    material = np.tile(np.diag(fixture.masses[0]), (6, 1))
    counts = wp.array(initial, dtype=wp.float64, device=device, copy=True)
    masses = wp.array(material, dtype=wp.float64, device=device, copy=True)
    result = wp.empty((6, 3), dtype=wp.float64, device=device)
    # Eleven possible partners per slot. Choose V for a probability of 0.1
    # per unit of the larger multiplicity over the half-second pass.
    volume = 11 * rate * 0.5 / 0.1
    wp.launch(
        _collide,
        dim=6,
        inputs=[
            wp.array(
                np.arange(12).reshape(6, 2), dtype=wp.int64, device=device
            ),
            # Straddle 0.4 and accept both unequal weight orders. The last
            # pair exceeds the 0.5 bound even with a zero ticket.
            wp.array(
                [0.0, 0.0, 0.399, 0.401, 0.399, 0.0],
                dtype=wp.float64,
                device=device,
            ),
            wp.array(np.tile(props, 6), dtype=wp.float64, device=device),
            11.0,
            volume,
            0.5,
            pi,
            0.5,
            counts,
            masses,
            result,
        ],
        device=device,
    )
    rates, probabilities, debits = result.numpy().T
    np.testing.assert_allclose(rates, rate, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        probabilities, [0.1, 0.3, 0.4, 0.4, 0.4, 0.6], rtol=1e-12, atol=0
    )
    # A -1 sentinel reports inadmissibility without removing any members.
    np.testing.assert_array_equal(debits, [1, 3, 2, 0, 2, -1])
    expected = material.copy()
    expected[0] = 0
    expected[1:5] = fixture.masses[0]
    expected[9] = fixture.masses[0]
    np.testing.assert_array_equal(masses.numpy(), expected)
    np.testing.assert_array_equal(
        counts.numpy(), [0, 1, 1, 2, 2, 2, 4, 2, 2, 2, 6, 2]
    )
    np.testing.assert_array_equal(
        (initial - counts.numpy()).reshape(6, 2).sum(axis=1),
        np.maximum(debits, 0),
    )
    np.testing.assert_allclose(
        (counts.numpy()[:, None] * masses.numpy()).reshape(6, 2, 2).sum(axis=1),
        (initial[:, None] * material).reshape(6, 2, 2).sum(axis=1),
        rtol=1e-14,
        atol=0,
    )


def _record_copy_direction(counts, dest, src):
    """Classify a Warp copy as D2D, D2H, or H2D."""
    dest_dev = getattr(dest, "device", None)
    src_dev = getattr(src, "device", None)
    if dest_dev is None or src_dev is None:
        return
    if dest_dev.is_cuda and src_dev.is_cuda:
        counts["d2d"] += 1
    elif not dest_dev.is_cuda and src_dev.is_cuda:
        counts["d2h"] += 1
    elif dest_dev.is_cuda and not src_dev.is_cuda:
        counts["h2d"] += 1


def _make_counter(counts, state, total_key, loop_key, fn):
    """Wrap a Warp callable to track total and in-loop invocations."""

    def wrapped(*args, **kwargs):
        counts[total_key] += 1
        counts[loop_key] += int(state["in_loop"])
        return fn(*args, **kwargs)

    return wrapped


def _install_residency_audit(patch, wp, dev, counts):
    """Patch Warp entry points to count allocations, copies, launches, waits."""
    state = {"in_loop": False}
    orig_copy = wp.copy
    orig_launch = wp.launch
    orig_enqueue = dev.enqueue_pass

    def wrapped_copy(dest, src, *args, **kwargs):
        counts["loop_copy"] += int(state["in_loop"])
        _record_copy_direction(counts, dest, src)
        return orig_copy(dest, src, *args, **kwargs)

    def wrapped_launch(*args, **kwargs):
        counts["launch"] += 1
        return orig_launch(*args, **kwargs)

    def wrapped_enqueue():
        state["in_loop"] = True
        try:
            return orig_enqueue()
        finally:
            state["in_loop"] = False

    for name in ("array", "empty", "zeros", "empty_like"):
        fn = getattr(wp, name)
        patch.setattr(
            wp, name, _make_counter(counts, state, "alloc", "loop_alloc", fn)
        )
    for name in ("synchronize_device", "synchronize", "synchronize_stream"):
        fn = getattr(wp, name)
        patch.setattr(
            wp, name, _make_counter(counts, state, "sync", "loop_sync", fn)
        )
    patch.setattr(wp, "launch", wrapped_launch)
    patch.setattr(wp, "copy", wrapped_copy)
    patch.setattr(dev, "enqueue_pass", wrapped_enqueue)


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
def test_true_residency_no_per_pass_transfers_allocs_or_waits(monkeypatch):
    """Audit a 16-pass segment to prove zero per-pass host activity."""
    wp, gpu_res, device = _require_verified_cuda()
    box = _g2_box(weight=1)

    with resident.open_resident_window(box, box_id=2049, time_step=1.25) as win:
        # Verify VRAM budget on the actual RTX 5060 device.
        free_bytes = int(device.free_memory)
        assert win.allocated_bytes + gpu_res._CUDA_CONTEXT_RESERVE_BYTES < min(
            4 * 2**30, free_bytes // 2
        )

        # Warp 1.11.1 caches the compiled module by context and block size.
        dev = win._device_state
        assert dev.raw_pool.shape == (dev.pool_size,)
        assert dev.active_slots.shape == (8192,)
        assert dev.pass_f64.shape == (gpu_res._PASS_F64_LEN,)
        module = gpu_res._resident_collide.module
        key = (device.context, module.options["block_dim"])
        loaded = module.execs[key]
        counts = {
            "alloc": 0,
            "sync": 0,
            "d2h": 0,
            "h2d": 0,
            "d2d": 0,
            "launch": 0,
            "loop_alloc": 0,
            "loop_sync": 0,
            "loop_copy": 0,
        }
        with monkeypatch.context() as patch:
            _install_residency_audit(patch, wp, win._device_state, counts)
            status_20s = win.advance_to_midpoint()

        assert loaded is not None and module.execs[key] is loaded
        assert status_20s.completed == 16
        assert status_20s.time == 20.0
        assert counts["loop_alloc"] == 0
        assert counts["loop_sync"] == 0
        assert counts["loop_copy"] == 0
        assert counts["alloc"] == 0
        assert counts["h2d"] == 0
        # One status wait and one wait for the verified rollback copy.
        assert counts["sync"] == 2
        assert counts["d2h"] == 4
        assert (
            counts["launch"]
            == gpu_res._PREFLIGHT_KERNELS_PER_SEGMENT
            + 16 * gpu_res._KERNELS_PER_PASS
        )
        assert counts["d2d"] == 8

        # Explicit snapshot at 20 s: 0 allocs, 1 sync, 2 D2H copies.
        for key in counts:
            counts[key] = 0
        with monkeypatch.context() as patch:
            _install_residency_audit(patch, wp, win._device_state, counts)
            snap_20s = win.snapshot()
        assert counts["alloc"] == 0
        assert counts["h2d"] == 0
        assert counts["sync"] == 1
        assert counts["d2h"] == 2
        assert snap_20s.population.sum() == status_20s.members


def _assert_snapshot(actual, expected, status):
    """Check ordered bytes (including zero signs) and both monomer budgets."""
    for name in ("population", "masses"):
        array = getattr(actual, name)
        assert array.flags.owndata
        assert array.tobytes() == getattr(expected, name).tobytes()
    np.testing.assert_array_equal(actual.charge, 0)
    np.testing.assert_array_equal(actual.volume, [8192 / 1e13])
    assert actual.population.sum() == 8192 - status.total_loss
    inventory = sd._preflight(actual, False, None)
    assert inventory.members == status.members
    np.testing.assert_allclose(
        inventory.species, baseline._INVENTORY, rtol=2e-12, atol=0
    )
    tags = actual.masses[0] / [baseline._MASS, 8 * baseline._MASS]
    np.testing.assert_allclose(tags, np.rint(tags), rtol=2e-12, atol=0)
    np.testing.assert_array_equal(
        actual.population[0] @ np.rint(tags), [4096, 4096]
    )


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize(
    ("weight", "time_step", "box_id"),
    [(w, h, 2048) for w in (1, 2, 4) for h in (1.25, 0.625)]
    + [(4, 1.25, 2057), (4, 0.625, 2058)],
)
def test_resident_matches_controls_across_g2_settings_and_streams(
    weight: int, time_step: float, box_id: int
):
    """Compare resident states, decisions, and streams against controls."""
    _require_verified_cuda()
    passes = int(40 / time_step)
    box = _g2_box(weight=weight)
    box_copy_before = box.copy()

    res_run = resident.run_resident_window(
        box, box_id=box_id, time_step=time_step
    )
    # Caller's input box must never be mutated.
    np.testing.assert_array_equal(box.population, box_copy_before.population)
    np.testing.assert_array_equal(box.masses, box_copy_before.masses)

    for backend in ("numpy", "cuda:0"):
        cur = baseline._start(
            box,
            box_id=box_id,
            backend=backend,
            sampler="pcg64",
            time_step=time_step,
            temperature=293.0,
            pressure=101325.0,
        )
        events = loss = 0
        for snapshot, status in (
            (res_run.snapshot_20s, res_run.status_20s),
            (res_run.snapshot_40s, res_run.status_40s),
        ):
            for _ in range(passes // 2):
                (out,) = baseline._advance((cur,))
                cur = out.window
                debit = out.data[:, 2]
                loss += int(debit.sum())
                events += int(np.count_nonzero(debit))
            _assert_snapshot(snapshot, cur.snapshot(), status)
            assert status.total_events == events
            assert status.total_loss == loss
            assert status.members == 8192 - loss
        assert res_run.pcg64_state_40s == json.loads(cur.stream)


def _device_bytes(dev):
    """Read all committed device fields independently of the host status."""
    return {
        name: getattr(dev, name).numpy().tobytes()
        for name in (
            "w",
            "mass",
            "vol_idx",
            "tag_a",
            "tag_b",
            "rng_state",
            "totals_i64",
            "totals_f64",
        )
    }


def _observations(owner):
    """Capture committed state, including exact slot order and RNG cache."""
    if isinstance(owner, resident.ResidentBrownianBatch):
        statuses = owner.statuses()
        streams = owner.pcg64_states()
        snapshots = owner.snapshots()
    else:
        statuses = (owner.status(),)
        streams = (owner.pcg64_state(),)
        snapshots = (owner.snapshot(),)
    return (
        statuses,
        streams,
        tuple(
            (box.population.tobytes(), box.masses.tobytes())
            for box in snapshots
        ),
        _device_bytes(owner._device_state),
    )


def _omit_launch(wp, target, occurrence):
    """Return a Warp launch wrapper that silently drops one submission."""
    original = wp.launch
    seen = 0

    def launch(kernel, *args, **kwargs):
        nonlocal seen
        if kernel is target:
            seen += 1
            if seen == occurrence:
                return None
        return original(kernel, *args, **kwargs)

    return launch


_COMMON_STAGES = (
    "_scan_chunks_pass",
    "_prefix_chunks_pass",
    "_compact_and_group_chunks",
    "_reduce_groups_pass",
    "_admit_and_shuffle_pass",
    "_resident_collide",
    "_validate_chunks_conservation",
    "_finalize_pass_conservation",
)
_PERM_STAGES = (
    "_init_perm_chunks",
    "_apply_swap_chunks",
    "_compose_perm_chunks",
)


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
@pytest.mark.parametrize(
    ("mode", "stage"),
    [("reference", name) for name in _COMMON_STAGES]
    + [("optimized", name) for name in _COMMON_STAGES + _PERM_STAGES],
)
def test_missing_stage_rolls_back_and_retries(monkeypatch, batch, mode, stage):
    """Omit whole launches without raising, including after a failed attempt."""
    wp, gpu, _ = _require_verified_cuda()

    def open_owner():
        if batch:
            return resident.open_resident_batch(
                [_g2_box(), _g2_box()],
                box_ids=[3074, 3073],
                time_step=1.25,
                algorithm_mode=mode,
            )
        return resident.open_resident_window(
            _g2_box(), box_id=3074, time_step=1.25, algorithm_mode=mode
        )

    with open_owner() as clean:
        clean.advance_passes(4)
        expected = _observations(clean)

    with open_owner() as owner:
        owner.advance_passes(1)
        before = _observations(owner)
        assert before[1][0]["has_uint32"] == 1
        assert before[1][0]["uinteger"] != 0

        # Leave successful work through pass 3, then skip the same stage
        # on pass 3 of the retry. Optimized preflight runs only on entry.
        entry_only = mode == "optimized" and stage in (
            "_scan_chunks_pass",
            "_prefix_chunks_pass",
        )
        occurrences = (1,) if entry_only else (3, 2)
        for occurrence in occurrences:
            omit = _omit_launch(wp, getattr(gpu, stage), occurrence)
            with monkeypatch.context() as patch:
                patch.setattr(wp, "launch", omit)
                with pytest.raises(
                    RuntimeError, match="missing resident stage"
                ) as exc:
                    owner.advance_passes(3)
            messages = str(exc.value).splitlines()
            assert len(messages) == len(before[0])
            for message in messages:
                assert (
                    f"code={gpu.ERR_MISSING_STAGE}, pass={1 + occurrence}"
                    in message
                )
            assert _observations(owner) == before

        owner.advance_passes(3)
        assert _observations(owner) == expected


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
def test_missing_stage_and_failed_clear_fault_the_batch(monkeypatch):
    """Refuse retry if a silent reset failure left stale launch counters."""
    wp, gpu, _ = _require_verified_cuda()
    with resident.open_resident_batch(
        [_g2_box(), _g2_box()], box_ids=[3073, 3074], time_step=1.25
    ) as batch:
        before = batch.advance_passes(1)
        omit = _omit_launch(wp, gpu._resident_collide, 1)
        with monkeypatch.context() as patch:
            patch.setattr(wp, "launch", omit)
            patch.setattr(batch._device_state.pass_i32, "zero_", lambda: None)
            with pytest.raises(RuntimeError, match="reset resident stage"):
                batch.advance_passes(1)
        assert batch.statuses() == before
        with pytest.raises(RuntimeError, match="faulted"):
            batch.advance_passes(1)
        with pytest.raises(RuntimeError, match="faulted"):
            batch.snapshots()


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
def test_missing_stage_preserves_prior_box_error(monkeypatch):
    """Keep the first box's conservation failure across a later launch gap."""
    wp, gpu, _ = _require_verified_cuda()
    with resident.open_resident_batch(
        [_g2_box(), _g2_box()], box_ids=[3060, 3061], time_step=1.25
    ) as batch:
        batch.advance_passes(1)
        before = _observations(batch)
        mass = batch._device_state.mass
        corrupted = mass.numpy()
        corrupted[0, :, 0] *= 1.0 + 1e-13
        mass.assign(corrupted)
        omit = _omit_launch(wp, gpu._resident_collide, 2)
        with monkeypatch.context() as patch:
            patch.setattr(wp, "launch", omit)
            with pytest.raises(ArithmeticError, match="conservation") as exc:
                batch.advance_passes(2)
        first, second = str(exc.value).splitlines()
        assert f"code={gpu.ERR_CONSERVATION_PASS}, pass=2" in first
        assert f"code={gpu.ERR_MISSING_STAGE}, pass=3" in second
        assert _observations(batch) == before


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_resident_zero_events_still_requires_collision(monkeypatch, mode):
    """Distinguish a real all-rejected pass from a skipped collision."""
    wp, gpu, _ = _require_verified_cuda()
    with resident.open_resident_window(
        _g2_box(), box_id=3074, time_step=1.25, algorithm_mode=mode
    ) as win:
        # Replace only the first pass's uniform tickets with values near 1.
        # Locate them independently using NumPy's shuffle and PCG64 state.
        rng = np.random.Generator(np.random.PCG64([0x47324201, 2, 4, 32, 3074]))
        rng.permutation(2048)
        rng.random(1024)
        pool = win._device_state.raw_pool
        words = pool.numpy()
        cursor = int(np.flatnonzero(words == rng.bit_generator.random_raw())[0])
        words[cursor - 1024 : cursor] = np.iinfo(np.uint64).max
        pool.assign(words)
        before = _observations(win)
        omit = _omit_launch(wp, gpu._resident_collide, 1)
        with monkeypatch.context() as patch:
            patch.setattr(wp, "launch", omit)
            with pytest.raises(RuntimeError, match="missing resident stage"):
                win.advance_passes(1)
        assert _observations(win) == before
        status = win.advance_passes(1)
        assert status.completed == 1 and status.total_events == 0
        assert status.rng_words_consumed == cursor
        assert _observations(win)[2] == before[2]


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
def test_explicit_rejections_and_full_rollback():
    """Verify lattice bounds, RNG exhaustion, admission, conservation, and rollback."""
    _require_verified_cuda()

    # 1. Explicit out-of-range lattice rejection + full rollback to 0 s.
    box = _g2_box(weight=4)
    with resident.open_resident_window(
        box, box_id=2050, time_step=1.25, max_volume_index=16
    ) as win:
        init_snap = win.snapshot()
        init_rng = win.pcg64_state()
        before = _device_bytes(win._device_state)
        with pytest.raises(ValueError, match="lattice"):
            win.advance_to_midpoint()
        assert _device_bytes(win._device_state) == before
        assert win.completed == 0
        assert win.time == 0.0
        assert win.pcg64_state() == init_rng
        after_fail = win.snapshot()
        np.testing.assert_array_equal(
            after_fail.population, init_snap.population
        )
        np.testing.assert_array_equal(after_fail.masses, init_snap.masses)

    # 2. Midpoint commit + RNG pool exhaustion during 20->40 s -> rollback to 20 s.
    # Weight 4, 32 passes (n_slots=2048): 16 passes use ~38k uint64 words.
    with resident.open_resident_window(
        box, box_id=2051, time_step=1.25, pool_size=45000
    ) as win:
        st_20 = win.advance_to_midpoint()
        assert st_20.completed == 16
        snap_20 = win.snapshot()
        rng_20 = win.pcg64_state()
        before = _device_bytes(win._device_state)
        with pytest.raises(RuntimeError, match="pool exhausted"):
            win.advance_to_end()
        assert _device_bytes(win._device_state) == before
        assert win.completed == 16
        assert win.time == 20.0
        assert win.pcg64_state() == rng_20
        rolled = win.snapshot()
        np.testing.assert_array_equal(rolled.population, snap_20.population)
        np.testing.assert_array_equal(rolled.masses, snap_20.masses)

        # Snapshot cannot serve as an initial box.
        with pytest.raises(ValueError, match="snapshot"):
            resident.open_resident_window(snap_20, box_id=2051, time_step=1.25)

    # Closed window refuses further operations.
    with pytest.raises(RuntimeError, match="closed"):
        win.snapshot()

    # 3. Admission ceiling rejection BEFORE any RNG draw or collision update.
    with resident.open_resident_window(
        box, box_id=2052, time_step=1.25, _ceiling=0.01
    ) as win:
        init_snap = win.snapshot()
        before = _device_bytes(win._device_state)
        with pytest.raises(ValueError, match="admission"):
            win.advance_passes(1)
        assert _device_bytes(win._device_state) == before
        st = win.status()
        assert st.completed == 0
        assert st.rng_words_consumed == 0
        assert st.total_events == 0
        rolled = win.snapshot()
        np.testing.assert_array_equal(rolled.population, init_snap.population)
        np.testing.assert_array_equal(rolled.masses, init_snap.masses)

    # 4. Single-pass conservation rejection (1e-13 mass gain > 2e-15 pass rtol).
    with resident.open_resident_window(box, box_id=2053, time_step=1.25) as win:
        win.advance_passes(1)
        assert win.completed == 1
        rng_after_1 = win.pcg64_state()
        # Inject a 1e-13 species mass gain on device (within 2e-12 lattice tol
        # and cumulative tol, but violates single-pass 2e-15 conservation).
        dev = win._device_state
        before = _device_bytes(dev)
        corrupted = dev.mass.numpy()
        corrupted[:, 0] *= 1.0 + 1e-13
        dev.mass.assign(corrupted)
        with pytest.raises(ArithmeticError, match="conservation"):
            win.advance_passes(1)
        assert win.completed == 1
        assert win.pcg64_state() == rng_after_1
        assert _device_bytes(dev) == before
        win.advance_to_end()
        clean = resident.run_resident_window(box, box_id=2053, time_step=1.25)
        _assert_snapshot(win.snapshot(), clean.snapshot_40s, clean.status_40s)
        assert win.pcg64_state() == clean.pcg64_state_40s

    # 5. Explicit tie-split & unit-pair slot identity check (weight=1).
    # At weight=1 every pass-1 collision is a unit-pair tie-split that frees
    # the lower slot (exact +0.0 masses) and places the dimer in the higher slot.
    box_w1 = _g2_box(weight=1)
    with resident.open_resident_window(
        box_w1, box_id=2054, time_step=1.25
    ) as win:
        st1 = win.advance_passes(1)
        snap1 = win.snapshot()
    assert st1.total_events > 0
    assert st1.total_loss == st1.total_events
    freed = snap1.population[0] == 0.0
    assert int(freed.sum()) == st1.total_events
    assert np.all(snap1.masses[0, freed] == 0.0)
    assert not np.signbit(snap1.masses).any()
    # Exact slot-for-slot agreement with NumPy baseline after pass 1.
    base1 = baseline._advance(
        (
            baseline._start(
                _g2_box(weight=1),
                box_id=2054,
                backend="numpy",
                sampler="pcg64",
                time_step=1.25,
                temperature=293.0,
                pressure=101325.0,
            ),
        )
    )[0].window.snapshot()
    np.testing.assert_array_equal(snap1.population, base1.population)
    np.testing.assert_array_equal(snap1.masses, base1.masses)


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize(
    "fault", ["launch", "enqueue_pass", "sync_and_read_status"]
)
@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_resident_host_failure_rolls_back_and_retries(monkeypatch, fault, mode):
    """Interrupt a partial pass, a full pass or readback, then retry."""
    wp, gpu, _ = _require_verified_cuda()
    box = _g2_box()
    kwargs = dict(box_id=2056, time_step=1.25, algorithm_mode=mode)
    clean = resident.run_resident_window(box, **kwargs)
    with resident.open_resident_window(box, **kwargs) as win:
        status = win.advance_to_midpoint()
        rng = win.pcg64_state()
        dev = win._device_state
        before = _device_bytes(dev)
        target = wp if fault == "launch" else dev
        original = getattr(target, fault)

        def interrupt(*args, **kwargs):
            if fault == "launch":
                # Fail after the shuffle advanced PCG64 and before collision.
                if args[0] is not gpu._resident_collide:
                    return original(*args, **kwargs)
            else:
                original()
            raise RuntimeError("injected host failure")

        with monkeypatch.context() as patch:
            patch.setattr(target, fault, interrupt)
            with pytest.raises(RuntimeError, match="injected host"):
                win.advance_to_end()
        assert _device_bytes(dev) == before
        assert win.status() == status
        assert win.pcg64_state() == rng
        snap = win.snapshot()
        np.testing.assert_array_equal(snap.masses, clean.snapshot_20s.masses)
        np.testing.assert_array_equal(
            snap.population, clean.snapshot_20s.population
        )
        assert win.advance_to_end() == clean.status_40s
        assert win.pcg64_state() == clean.pcg64_state_40s
        final = win.snapshot()
        np.testing.assert_array_equal(final.masses, clean.snapshot_40s.masses)
        np.testing.assert_array_equal(
            final.population, clean.snapshot_40s.population
        )


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
def test_resident_single_owner_and_option_guard(monkeypatch):
    """Reject aliased device owners and runtime changes before a new segment."""
    from copy import copy, deepcopy

    wp, gpu, _ = _require_verified_cuda()
    with resident.open_resident_window(
        _g2_box(), box_id=2057, time_step=1.25
    ) as win:
        for clone in (copy, deepcopy):
            with pytest.raises(TypeError, match="cannot"):
                clone(win)
        with pytest.raises(ValueError, match="snapshot"):
            baseline._initial_box(win.snapshot().copy())
        with monkeypatch.context() as patch:
            real = wp.get_module_options

            def changed(module):
                options = real(module)
                return (
                    dict(options, fast_math=True) if module is gpu else options
                )

            patch.setattr(wp, "get_module_options", changed)
            with pytest.raises(ValueError, match="floating-point"):
                win.advance_to_midpoint()
        assert win.completed == 0
        assert win.advance_to_end().completed == 32


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize("fault", ["save_backup", "restore_backup"])
def test_partial_commit_or_restore_invalidates_owner(monkeypatch, fault):
    """Never resume a window when a device copy failed mid-transaction."""
    wp, _, _ = _require_verified_cuda()
    with resident.open_resident_window(
        _g2_box(), box_id=2059, time_step=1.25
    ) as win:
        dev = win._device_state
        status = win.advance_to_midpoint()

        def interrupt():
            if fault == "restore_backup":
                wp.copy(dev.w, dev.backup_w)
            else:
                wp.copy(dev.backup_w, dev.w)
            raise RuntimeError("injected copy failure")

        with monkeypatch.context() as patch:
            patch.setattr(dev, fault, interrupt)
            if fault == "restore_backup":
                patch.setattr(
                    dev,
                    "sync_and_read_status",
                    lambda: pytest.fail("force rollback"),
                )
            with pytest.raises(RuntimeError, match="copy failure"):
                win.advance_to_end()
        assert win.status() == status
        with pytest.raises(RuntimeError, match="faulted"):
            win.snapshot()
        with pytest.raises(RuntimeError, match="faulted"):
            win.advance_to_end()


def _assert_batch_matches_single(batch_run, single_run, expected_bytes: int):
    """Compare one batched ResidentWindowRun against single-window output."""
    assert batch_run.identity == single_run.identity
    assert batch_run.pcg64_state_40s == single_run.pcg64_state_40s
    for b_snap, s_snap, b_st, s_st in (
        (
            batch_run.snapshot_20s,
            single_run.snapshot_20s,
            batch_run.status_20s,
            single_run.status_20s,
        ),
        (
            batch_run.snapshot_40s,
            single_run.snapshot_40s,
            batch_run.status_40s,
            single_run.status_40s,
        ),
    ):
        _assert_snapshot(b_snap, s_snap, b_st)
        assert b_st.allocated_bytes == expected_bytes
        for field in (
            "box_id",
            "weight",
            "passes",
            "completed",
            "time",
            "members",
            "species",
            "volume",
            "total_events",
            "total_loss",
            "rng_words_consumed",
            "rng_pool_size",
            "max_volume_index",
            "identity",
        ):
            assert getattr(b_st, field) == getattr(s_st, field)


def test_resident_batch_invalid_inputs_before_draws_or_allocs(monkeypatch):
    """Reject malformed/duplicate IDs, mixed weights and caps before draws."""
    box_w4 = _g2_box(weight=4)
    box_w2 = _g2_box(weight=2)

    def _forbid_draw(*args, **kwargs):
        pytest.fail("PCG64 should not be constructed for rejected batch inputs")

    monkeypatch.setattr(np.random, "PCG64", _forbid_draw)

    # Malformed sequence containers.
    for bad_particles, bad_ids in (
        (box_w4, [3000]),
        ((box_w4 for _ in range(1)), [3000]),
        ({3000: box_w4}, [3000]),
        ("abc", [3000, 3001, 3002]),
        ([box_w4], 3000),
        ([box_w4], np.array([3000], dtype=np.int64)),
        ([box_w4], {3000}),
        ([box_w4], "a"),
    ):
        with pytest.raises(TypeError):
            resident.open_resident_batch(
                bad_particles, box_ids=bad_ids, time_step=1.25
            )

    # Empty batch, length mismatch, malformed IDs, duplicates, mixed weights.
    for bad_particles, bad_ids, match in (
        ((), (), "nonempty"),
        ([box_w4], [3000, 3001], "equal length"),
        ([box_w4], [True], "invalid box ID"),
        ([box_w4], [-1], "invalid box ID"),
        ([box_w4], [2**32], "invalid box ID"),
        ([box_w4], [3000.0], "invalid box ID"),
        ([box_w4], [np.int64(3000)], "invalid box ID"),
        ([box_w4, box_w4], [3000, 3000], "duplicate"),
        ([box_w4, box_w4, box_w4], [3000, 3001, 3000], "duplicate"),
        ([box_w4, box_w2], [3000, 3001], "mixed initial weights"),
        ([_g2_box(1), box_w4], [3000, 3001], "mixed initial weights"),
    ):
        with pytest.raises(ValueError, match=match):
            resident.open_resident_batch(
                bad_particles, box_ids=bad_ids, time_step=1.25
            )
        with pytest.raises(ValueError, match=match):
            resident.run_resident_batch(
                bad_particles, box_ids=bad_ids, time_step=1.25
            )

    # Bad scalar controls and non-canonical negative zero in later box.
    for bad_kwargs in (
        dict(time_step=2.5),
        dict(temperature=293.15),
        dict(pressure=100000.0),
        dict(max_volume_index=7),
        dict(pool_size=0),
        dict(_ceiling=0.30),
    ):
        kwargs = dict(box_ids=(3000, 3001), time_step=1.25)
        kwargs.update(bad_kwargs)
        with pytest.raises((ValueError, TypeError)):
            resident.open_resident_batch((box_w4, box_w4), **kwargs)

    bad_zero = _g2_box(weight=4)
    bad_zero.masses[0, 0, 1] = -0.0
    with pytest.raises(ValueError, match="positive zeros"):
        resident.open_resident_batch(
            (box_w4, bad_zero), box_ids=(3000, 3001), time_step=1.25
        )

    # Per-box pool capacity and whole-batch host pool budget.
    oversize = resident.default_pool_size(2048, 32) + 1
    with pytest.raises(ValueError, match="pool_size"):
        resident.open_resident_batch(
            (box_w4, box_w4),
            box_ids=(3000, 3001),
            time_step=1.25,
            pool_size=oversize,
        )

    with monkeypatch.context() as patch:
        patch.setattr(resident, "_MAX_HOST_POOL_BYTES", 1024)
        with pytest.raises(MemoryError, match="host pool limit"):
            resident.open_resident_batch(
                (box_w4, box_w4), box_ids=(3000, 3001), time_step=1.25
            )

    # Pinned runtime guard before CUDA/PCG64.
    with monkeypatch.context() as patch:
        patch.setattr(np, "__version__", "different")
        with pytest.raises(ValueError, match="permutation runtime"):
            resident.open_resident_batch(
                (box_w4, box_w4), box_ids=(3000, 3001), time_step=1.25
            )


def test_batch_rejects_oversize_before_copying_remaining_boxes(monkeypatch):
    """Repeated references must not create unbounded detached copies."""
    box = _g2_box(weight=1)
    original = baseline._initial_box
    calls = 0

    def first_only(particle):
        nonlocal calls
        calls += 1
        if calls > 1:
            pytest.fail("oversized batch copied additional boxes")
        return original(particle)

    monkeypatch.setattr(baseline, "_initial_box", first_only)
    with pytest.raises(MemoryError, match="host pool limit"):
        resident.open_resident_batch(
            [box] * 64, box_ids=range(64), time_step=0.625
        )
    assert calls == 1
    calls = 0
    with pytest.raises(MemoryError, match="detached input limit"):
        resident.open_resident_batch(
            [box] * 2048, box_ids=range(2048), time_step=0.625, pool_size=1
        )
    assert calls == 1
    calls = 0
    with pytest.raises(MemoryError, match="detached input limit"):
        resident.open_resident_batch(
            [box] * 8193, box_ids=range(8193), time_step=1.25
        )
    assert calls == 0


def test_resident_batch_identical_box_preflight_checks(monkeypatch):
    """Accelerate identical batch preflight while retaining all rejections."""
    box = _g2_box(weight=4)
    original = baseline._initial_box
    calls = 0

    def counting_initial_box(particle):
        nonlocal calls
        calls += 1
        return original(particle)

    monkeypatch.setattr(baseline, "_initial_box", counting_initial_box)
    monkeypatch.setattr(
        resident,
        "_check_host_runtime",
        lambda: (_ for _ in ()).throw(RuntimeError("reached runtime check")),
    )

    # Identical repeated references and distinct copies validate baseline once.
    for boxes in ([box] * 4, [_g2_box(weight=4) for _ in range(4)]):
        calls = 0
        with pytest.raises(RuntimeError, match="reached runtime check"):
            resident.open_resident_batch(
                boxes, box_ids=(3100, 3101, 3102, 3103), time_step=1.25
            )
        assert calls == 1

    # Read-only density/volume are still accepted (only writers must be writable).
    ro_meta = _g2_box(weight=4)
    ro_meta.density.flags.writeable = False
    ro_meta.volume.flags.writeable = False
    calls = 0
    with pytest.raises(RuntimeError, match="reached runtime check"):
        resident.open_resident_batch(
            (box, ro_meta), box_ids=(3100, 3101), time_step=1.25
        )
    assert calls == 1

    # Metadata, subclass, ownership, writability, layout and value rejections.
    bad_dist = _g2_box(weight=4)
    bad_dist.distribution_type = None

    bad_grid = _g2_box(weight=4)
    bad_grid.radius_grid = np.linspace(1e-8, 2e-8, 2048)

    snapshot = baseline._Inspection(
        population=box.population.copy(),
        masses=box.masses.copy(),
        charge=box.charge.copy(),
        density=box.density.copy(),
        volume=box.volume.copy(),
        distribution_type="particle_resolved",
    )

    class _CheckedBox(ParticleData):
        def validate_representation(self) -> None:
            raise ValueError("custom validation")

    custom_sub = _CheckedBox(
        population=box.population.copy(),
        masses=box.masses.copy(),
        charge=box.charge.copy(),
        density=box.density.copy(),
        volume=box.volume.copy(),
        distribution_type="particle_resolved",
    )

    view_pop = _g2_box(weight=4)
    view_pop.population = view_pop.population[:]

    ro_pop = _g2_box(weight=4)
    ro_pop.population.flags.writeable = False

    ro_mass = _g2_box(weight=4)
    ro_mass.masses.flags.writeable = False

    ro_charge = _g2_box(weight=4)
    ro_charge.charge.flags.writeable = False

    fortran_mass = _g2_box(weight=4)
    fortran_mass.masses = np.asfortranarray(fortran_mass.masses)

    big_endian = _g2_box(weight=4)
    big_endian.masses = big_endian.masses.astype(">f8")

    masked_charge = _g2_box(weight=4)
    masked_charge.charge = np.ma.array(masked_charge.charge)

    neg_zero_charge = _g2_box(weight=4)
    neg_zero_charge.charge[0, 0] = -0.0

    nonzero_charge = _g2_box(weight=4)
    nonzero_charge.charge[0, 0] = 1.0

    bad_density = _g2_box(weight=4)
    bad_density.density[0] = 1500.0

    bad_volume = _g2_box(weight=4)
    bad_volume.volume[0] *= 2.0

    for bad_box, exc_type, match in (
        (bad_dist, ValueError, "distribution_type"),
        (bad_grid, ValueError, "radius_grid"),
        (snapshot, ValueError, "snapshot"),
        (custom_sub, ValueError, "custom validation"),
        (view_pop, TypeError, "owned"),
        (ro_pop, ValueError, "writable"),
        (ro_mass, ValueError, "writable"),
        (ro_charge, ValueError, "writable"),
        (fortran_mass, TypeError, "owned"),
        (big_endian, ValueError, "float64"),
        (masked_charge, ValueError, "masked"),
        (neg_zero_charge, ValueError, "positive zeros"),
        (nonzero_charge, ValueError, "charged"),
        (bad_density, ValueError, "unsupported initial Brownian box"),
        (bad_volume, ValueError, "unsupported initial Brownian box"),
    ):
        with pytest.raises(exc_type, match=match):
            resident.open_resident_batch(
                (box, bad_box), box_ids=(3100, 3101), time_step=1.25
            )


def test_resident_batch_memory_estimates_and_vram_guard(monkeypatch):
    """Verify batched VRAM/host accounting and pre-draw VRAM rejection."""
    pytest.importorskip("warp", reason="Warp not installed")
    from particula.gpu.kernels import _super_droplet_resident as gpu_res

    max_pool = resident.default_pool_size(8192, 64)
    est1 = gpu_res._estimate_device_bytes(8192, 4096, max_pool)
    assert est1 == gpu_res._estimate_device_bytes(
        8192, 4096, max_pool, batch_size=1
    )
    transport_bytes = (4096 + 1) * 5 * 8
    est16 = gpu_res._estimate_device_bytes(8192, 4096, max_pool, batch_size=16)
    # Shared transport table is allocated once across the whole batch.
    assert est16 - transport_bytes == 16 * (est1 - transport_bytes)
    assert est16 < 256 * 2**20

    for bad_b in (0, -2, True):
        with pytest.raises(ValueError, match="batch_size"):
            gpu_res._estimate_device_bytes(
                8192, 4096, max_pool, batch_size=bad_b
            )

    # Bounded host pool accounting: 16 worst-case boxes pass, 64 exceed 512 MiB.
    assert resident._check_host_pool_budget(16, max_pool) == 16 * max_pool * 8
    with pytest.raises(MemoryError, match="host pool limit"):
        resident._check_host_pool_budget(64, max_pool)

    # VRAM budget check rejects before any PCG64 draw or GPU allocation.
    class _TightDevice:
        free_memory = 1 * 2**30 + 60 * 2**20  # half free ~= 542 MiB

    with monkeypatch.context() as patch:
        patch.setattr(resident, "_check_host_runtime", lambda: None)
        patch.setattr(gpu_res, "_device", lambda: _TightDevice())
        patch.setattr(
            np.random,
            "PCG64",
            lambda *a, **k: pytest.fail("PCG64 drawn past VRAM budget"),
        )
        # 8 boxes at weight=1, 64 passes -> ~70 MiB + 514 MiB > 542 MiB.
        boxes = [_g2_box(weight=1) for _ in range(8)]
        with pytest.raises(MemoryError, match="VRAM limit"):
            resident.open_resident_batch(
                boxes, box_ids=list(range(3000, 3008)), time_step=0.625
            )


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
def test_resident_batch_equivalence_reordering_and_sizes():
    """Verify exact per-ID equivalence across sizes 1/2/3/4/8/16 and orders."""
    _, gpu_res, _ = _require_verified_cuda()

    # Reference single-window runs at weight=4, 32 passes (IDs 3000-3003).
    box_w4 = _g2_box(weight=4)
    singles_w4 = {
        bid: resident.run_resident_window(box_w4, box_id=bid, time_step=1.25)
        for bid in (3000, 3001, 3002, 3003)
    }

    # Test batch sizes 1, 2, 3 (non-power-of-two) and 4 (reordered).
    for ids in (
        (3000,),
        (3000, 3001),
        (3002, 3000, 3001),
        (3003, 3001, 3000, 3002),
    ):
        boxes = tuple(_g2_box(weight=4) for _ in ids)
        copies = tuple(b.copy() for b in boxes)
        runs = resident.run_resident_batch(boxes, box_ids=ids, time_step=1.25)
        assert len(runs) == len(ids)
        expected_bytes = gpu_res._estimate_device_bytes(
            2048,
            resident._DEFAULT_MAX_VOLUME_INDEX,
            resident.default_pool_size(2048, 32),
            batch_size=len(ids),
        )
        for box, before, bid, run in zip(boxes, copies, ids, runs, strict=True):
            np.testing.assert_array_equal(box.population, before.population)
            np.testing.assert_array_equal(box.masses, before.masses)
            _assert_batch_matches_single(run, singles_w4[bid], expected_bytes)

    # Check weight=1, 64 passes with non-power-of-two size 3 (IDs 3010-3012).
    ids_w1 = (3012, 3010, 3011)
    box_w1 = _g2_box(weight=1)
    runs_w1 = resident.run_resident_batch(
        [box_w1, box_w1, box_w1], box_ids=ids_w1, time_step=0.625
    )
    expected_bytes_w1 = gpu_res._estimate_device_bytes(
        8192,
        resident._DEFAULT_MAX_VOLUME_INDEX,
        resident.default_pool_size(8192, 64),
        batch_size=3,
    )
    for bid, run in zip(ids_w1, runs_w1, strict=True):
        single = resident.run_resident_window(
            box_w1, box_id=bid, time_step=0.625
        )
        _assert_batch_matches_single(run, single, expected_bytes_w1)

    # Check sizes 8 (IDs 3020-3027) and 16 (IDs 3030-3045), w=4, 32 passes.
    for ids, spot_indices in (
        (tuple(range(3020, 3028)), (0, 3, 7)),
        (tuple(range(3030, 3046)), (0, 7, 15)),
    ):
        runs = resident.run_resident_batch(
            [box_w4] * len(ids), box_ids=ids, time_step=1.25
        )
        assert len(runs) == len(ids)
        expected_bytes = gpu_res._estimate_device_bytes(
            2048,
            resident._DEFAULT_MAX_VOLUME_INDEX,
            resident.default_pool_size(2048, 32),
            batch_size=len(ids),
        )
        seen_final_bytes = set()
        for idx, (bid, run) in enumerate(zip(ids, runs, strict=True)):
            assert run.status_20s.box_id == bid
            assert run.status_40s.box_id == bid
            assert run.status_40s.completed == 32
            assert run.status_40s.allocated_bytes == expected_bytes
            seen_final_bytes.add(run.snapshot_40s.masses.tobytes())
            # Conservation and monomer tags on every box in the batch.
            for snap, st in (
                (run.snapshot_20s, run.status_20s),
                (run.snapshot_40s, run.status_40s),
            ):
                _assert_snapshot(snap, snap, st)
            if idx in spot_indices:
                single = resident.run_resident_window(
                    box_w4, box_id=bid, time_step=1.25
                )
                _assert_batch_matches_single(run, single, expected_bytes)
        # All distinct IDs produce distinct trajectories.
        assert len(seen_final_bytes) == len(ids)

    # Detached snapshots: mutating one does not affect siblings; cannot reopen.
    runs_det = resident.run_resident_batch(
        (box_w4, box_w4), box_ids=(3046, 3047), time_step=1.25
    )
    saved_sibling = runs_det[1].snapshot_20s.masses.copy()
    runs_det[0].snapshot_20s.masses.fill(0.0)
    np.testing.assert_array_equal(
        runs_det[1].snapshot_20s.masses, saved_sibling
    )
    with pytest.raises(ValueError, match="snapshot"):
        resident.open_resident_batch(
            (runs_det[0].snapshot_40s, box_w4),
            box_ids=(3048, 3049),
            time_step=1.25,
        )


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize(
    ("box_ids", "weight"),
    [((3050, 3051, 3052, 3053), 2), ((3054, 3055, 3056), 4)],
)
@pytest.mark.parametrize(
    ("mode", "expected_launches"),
    [("reference", 16 * 8), ("optimized", 2 + 16 * 9)],
)
def test_resident_batch_true_residency_and_fixed_launches(
    monkeypatch, box_ids, weight, mode, expected_launches
):
    """Prove zero per-pass host work and batch-size-independent launch count."""
    wp, gpu_res, device = _require_verified_cuda()
    boxes = [_g2_box(weight=weight) for _ in box_ids]

    with resident.open_resident_batch(
        boxes, box_ids=box_ids, time_step=1.25, algorithm_mode=mode
    ) as batch:
        free_bytes = int(device.free_memory)
        assert batch.allocated_bytes + gpu_res._CUDA_CONTEXT_RESERVE_BYTES < (
            min(4 * 2**30, free_bytes // 2)
        )
        module = gpu_res._resident_collide.module
        key = (device.context, module.options["block_dim"])
        loaded = module.execs[key]

        counts = {
            "alloc": 0,
            "sync": 0,
            "d2h": 0,
            "h2d": 0,
            "d2d": 0,
            "launch": 0,
            "loop_alloc": 0,
            "loop_sync": 0,
            "loop_copy": 0,
        }
        with monkeypatch.context() as patch:
            _install_residency_audit(patch, wp, batch._device_state, counts)
            statuses_20s = batch.advance_to_midpoint()

        assert loaded is not None and module.execs[key] is loaded
        assert all(
            st.completed == 16 and st.time == 20.0 for st in statuses_20s
        )
        assert counts["loop_alloc"] == 0
        assert counts["loop_sync"] == 0
        assert counts["loop_copy"] == 0
        assert counts["alloc"] == 0
        assert counts["h2d"] == 0
        # Batch-size-independent transfer, sync, and launch counts!
        assert counts["sync"] == 2
        assert counts["d2h"] == 4
        assert counts["d2d"] == 8
        assert counts["launch"] == expected_launches

        for k in counts:
            counts[k] = 0
        with monkeypatch.context() as patch:
            _install_residency_audit(patch, wp, batch._device_state, counts)
            snaps_20s = batch.snapshots()
        assert counts["alloc"] == 0
        assert counts["h2d"] == 0
        assert counts["sync"] == 1
        assert counts["d2h"] == 2
        for snap, st in zip(snaps_20s, statuses_20s, strict=True):
            assert snap.population.flags.owndata
            assert snap.masses.flags.owndata
            assert snap.population.sum() == st.members


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
def test_resident_batch_isolation_device_failures_and_retry():
    """Report every device error and roll back the entire batch."""
    _, gpu, _ = _require_verified_cuda()
    box = _g2_box(weight=4)

    # Each position can fail independently. No sibling may publish a step.
    ids = (3060, 3061, 3062)
    clean = resident.run_resident_batch(
        (box, box, box), box_ids=ids, time_step=1.25
    )
    with resident.open_resident_batch(
        (box, box, box), box_ids=ids, time_step=1.25
    ) as batch:
        st1 = batch.advance_passes(1)
        rng1 = batch.pcg64_states()
        dev = batch._device_state
        before = _device_bytes(dev)

        for failing in ((0,), (1,), (2,), (0, 2)):
            corrupted = dev.mass.numpy()
            for idx in failing:
                corrupted[idx, :, 0] *= 1.0 + 1e-13
            dev.mass.assign(corrupted)

            with pytest.raises(ArithmeticError, match="conservation") as exc:
                batch.advance_passes(1)
            messages = str(exc.value).splitlines()
            for idx, message in zip(failing, messages, strict=True):
                assert f"box_id={ids[idx]}, index={idx}," in message
                assert f"code={gpu.ERR_CONSERVATION_PASS}, pass=2" in message
            assert batch.completed == 1
            assert batch.statuses() == st1
            assert batch.pcg64_states() == rng1
            assert _device_bytes(dev) == before

        # Retry to 40 s reproduces the exact clean batch.
        st_end = batch.advance_to_end()
        snaps_end = batch.snapshots()
        rng_end = batch.pcg64_states()
        for idx in range(3):
            assert st_end[idx] == clean[idx].status_40s
            assert rng_end[idx] == clean[idx].pcg64_state_40s
            _assert_snapshot(
                snaps_end[idx], clean[idx].snapshot_40s, clean[idx].status_40s
            )

    # 2. RNG pool exhaustion during 20->40 s rolls back all 3 boxes to 20 s.
    with resident.open_resident_batch(
        (box, box, box),
        box_ids=(3063, 3064, 3065),
        time_step=1.25,
        pool_size=45000,
    ) as batch:
        st20 = batch.advance_to_midpoint()
        rng20 = batch.pcg64_states()
        snaps20 = batch.snapshots()
        before = _device_bytes(batch._device_state)
        with pytest.raises(RuntimeError, match="pool exhausted") as exc:
            batch.advance_to_end()
        messages = str(exc.value).splitlines()
        assert len(messages) == len(batch.box_ids)
        for idx, message in enumerate(messages):
            assert f"box_id={batch.box_ids[idx]}, index={idx}," in message
            assert f"code={gpu.ERR_RNG_POOL_EXHAUSTED}," in message
        assert batch.completed == 16
        assert batch.statuses() == st20
        assert batch.pcg64_states() == rng20
        assert _device_bytes(batch._device_state) == before
        for rolled, expected in zip(batch.snapshots(), snaps20, strict=True):
            np.testing.assert_array_equal(
                rolled.population, expected.population
            )
            np.testing.assert_array_equal(rolled.masses, expected.masses)

    # 3. Lattice bound overflow rolls back whole batch to 0 s.
    with resident.open_resident_batch(
        (box, box),
        box_ids=(3066, 3067),
        time_step=1.25,
        max_volume_index=16,
    ) as batch:
        before = _device_bytes(batch._device_state)
        st0 = batch.statuses()
        with pytest.raises(ValueError, match="lattice"):
            batch.advance_to_midpoint()
        assert batch.completed == 0
        assert batch.statuses() == st0
        assert _device_bytes(batch._device_state) == before

    # 4. Admission ceiling rejection consumes zero RNG words across all boxes.
    with resident.open_resident_batch(
        (box, box), box_ids=(3068, 3069), time_step=1.25, _ceiling=0.01
    ) as batch:
        before = _device_bytes(batch._device_state)
        with pytest.raises(ValueError, match="admission"):
            batch.advance_passes(1)
        assert _device_bytes(batch._device_state) == before
        assert all(
            st.completed == 0
            and st.rng_words_consumed == 0
            and st.total_events == 0
            for st in batch.statuses()
        )


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize(
    "fault", ["launch", "enqueue_pass", "sync_and_read_batch_status"]
)
@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_resident_batch_host_failure_rolls_back_and_retries(
    monkeypatch, fault, mode
):
    """Interrupt a batched segment mid-pass or at readback, then retry."""
    wp, gpu, _ = _require_verified_cuda()
    box = _g2_box(weight=4)
    ids = (3070, 3071, 3072)
    clean = resident.run_resident_batch(
        (box, box, box), box_ids=ids, time_step=1.25, algorithm_mode=mode
    )
    with resident.open_resident_batch(
        (box, box, box), box_ids=ids, time_step=1.25, algorithm_mode=mode
    ) as batch:
        st20 = batch.advance_to_midpoint()
        rng20 = batch.pcg64_states()
        dev = batch._device_state
        before = _device_bytes(dev)
        target = wp if fault == "launch" else dev
        original = getattr(target, fault)

        def interrupt(*args, **kwargs):
            if fault == "launch":
                # Fail after batched shuffle advanced PCG64 and before collide.
                if args[0] is not gpu._resident_collide:
                    return original(*args, **kwargs)
            else:
                original()
            raise RuntimeError("injected batched host failure")

        with monkeypatch.context() as patch:
            patch.setattr(target, fault, interrupt)
            with pytest.raises(RuntimeError, match="injected batched host"):
                batch.advance_to_end()
        assert _device_bytes(dev) == before
        assert batch.statuses() == st20
        assert batch.pcg64_states() == rng20
        for snap, ref in zip(batch.snapshots(), clean, strict=True):
            np.testing.assert_array_equal(snap.masses, ref.snapshot_20s.masses)
            np.testing.assert_array_equal(
                snap.population, ref.snapshot_20s.population
            )
        st40 = batch.advance_to_end()
        rng40 = batch.pcg64_states()
        snaps40 = batch.snapshots()
        for idx in range(3):
            assert st40[idx] == clean[idx].status_40s
            assert rng40[idx] == clean[idx].pcg64_state_40s
            np.testing.assert_array_equal(
                snaps40[idx].masses, clean[idx].snapshot_40s.masses
            )
            np.testing.assert_array_equal(
                snaps40[idx].population, clean[idx].snapshot_40s.population
            )


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize("fault", ["save_backup", "restore_backup"])
def test_resident_batch_owner_guards_and_faulted_state(monkeypatch, fault):
    """Verify non-copyable owner, option guards, close and fault transitions."""
    from copy import copy, deepcopy

    wp, gpu, _ = _require_verified_cuda()
    box = _g2_box(weight=4)
    with resident.open_resident_batch(
        (box, box), box_ids=(3073, 3074), time_step=1.25
    ) as batch:
        for clone in (copy, deepcopy):
            with pytest.raises(TypeError, match="cannot"):
                clone(batch)

        # Runtime and Warp option drift rejected cleanly without faulting.
        with monkeypatch.context() as patch:
            real = wp.get_module_options

            def changed(module):
                options = real(module)
                return (
                    dict(options, fast_math=True) if module is gpu else options
                )

            patch.setattr(wp, "get_module_options", changed)
            with pytest.raises(ValueError, match="floating-point"):
                batch.advance_to_midpoint()
        assert batch.completed == 0

        dev = batch._device_state
        st20 = batch.advance_to_midpoint()

        def interrupt():
            if fault == "restore_backup":
                wp.copy(dev.w, dev.backup_w)
            else:
                wp.copy(dev.backup_w, dev.w)
            raise RuntimeError("injected batch copy failure")

        with monkeypatch.context() as patch:
            patch.setattr(dev, fault, interrupt)
            if fault == "restore_backup":
                patch.setattr(
                    dev,
                    "sync_and_read_batch_status",
                    lambda: pytest.fail("force batch rollback"),
                )
            with pytest.raises(RuntimeError, match="batch copy failure"):
                batch.advance_to_end()
        assert batch.statuses() == st20
        with pytest.raises(RuntimeError, match="faulted"):
            batch.snapshots()
        with pytest.raises(RuntimeError, match="faulted"):
            batch.advance_to_end()

    # Closed batch refuses all operations.
    with pytest.raises(RuntimeError, match="closed"):
        batch.snapshots()


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
def test_resident_shuffle_matches_numpy_every_pass():
    """Exercise odd lengths, mask changes and saved half-words between passes."""
    _require_verified_cuda()
    box_ids = (8270, 8271, 8272)
    generators = [
        np.random.Generator(np.random.PCG64([0x47324201, 2, 1, 64, i]))
        for i in box_ids
    ]
    boxes = tuple(_g2_box(1) for _ in box_ids)
    active = [np.arange(8192) for _ in boxes]
    half_words = set()
    saw_odd = False
    with resident.open_resident_batch(
        boxes, box_ids=box_ids, time_step=0.625
    ) as batch:
        dev = batch._device_state
        pool = dev.raw_pool.numpy()
        for _ in range(64):
            batch.advance_passes(1)
            order = dev.active_slots.numpy()
            starts = dev.rng_state.numpy()[:, 3]
            states = batch.pcg64_states()
            snapshots = batch.snapshots()
            for row, rng in enumerate(generators):
                n = len(active[row])
                saw_odd |= n % 2 == 1
                np.testing.assert_array_equal(
                    order[row, :n], rng.permutation(active[row])
                )
                start = int(starts[row])
                words = pool[row, start : start + n // 2]
                np.testing.assert_array_equal(
                    (words >> 11) * 2.0**-53, rng.random(n // 2)
                )
                assert states[row] == rng.bit_generator.state
                half_words.add(states[row]["has_uint32"])
                active[row] = np.flatnonzero(snapshots[row].population)
    assert saw_odd and half_words == {0, 1}


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
def test_segment_preflight_carried_scan_and_rollover(monkeypatch):
    """Verify segment-boundary preflight, carried scan launches, and rollover."""
    wp, gpu_res, _ = _require_verified_cuda()
    box = _g2_box(weight=4)
    clean = resident.run_resident_window(box, box_id=2060, time_step=1.25)

    with resident.open_resident_window(box, box_id=2060, time_step=1.25) as win:
        dev = win._device_state
        counts = {
            "alloc": 0,
            "sync": 0,
            "d2h": 0,
            "h2d": 0,
            "d2d": 0,
            "launch": 0,
            "loop_alloc": 0,
            "loop_sync": 0,
            "loop_copy": 0,
        }
        with monkeypatch.context() as patch:
            _install_residency_audit(patch, wp, dev, counts)
            st1 = win.advance_passes(1)
        assert st1.completed == 1
        assert counts["launch"] == (
            gpu_res._PREFLIGHT_KERNELS_PER_SEGMENT + gpu_res._KERNELS_PER_PASS
        )

        # Corrupt slot state across the segment boundary; preflight must reject
        # before any RNG draw and roll back cleanly.
        before = _device_bytes(dev)
        rng1 = win.pcg64_state()
        bad_w = dev.w.numpy()
        bad_w[0] = -1.0
        dev.w.assign(bad_w)
        with pytest.raises(ValueError, match="invalid resident slot state"):
            win.advance_passes(2)
        assert not dev._preflight_ready
        assert win.completed == 1
        assert win.pcg64_state() == rng1
        assert _device_bytes(dev) == before

        # Multi-pass segment reuses carried exit scan after pass-0 preflight.
        for key in counts:
            counts[key] = 0
        with monkeypatch.context() as patch:
            _install_residency_audit(patch, wp, dev, counts)
            st20 = win.advance_passes(15)
        assert st20 == clean.status_20s
        assert counts["launch"] == (
            gpu_res._PREFLIGHT_KERNELS_PER_SEGMENT
            + 15 * gpu_res._KERNELS_PER_PASS
        )
        _assert_snapshot(win.snapshot(), clean.snapshot_20s, clean.status_20s)

        # Rollover across the 20 s boundary reproduces the exact clean 40 s run.
        st40 = win.advance_to_end()
        assert st40 == clean.status_40s
        assert win.pcg64_state() == clean.pcg64_state_40s
        _assert_snapshot(win.snapshot(), clean.snapshot_40s, clean.status_40s)


def test_invalid_algorithm_mode_rejected_before_box_validation(monkeypatch):
    """A misspelled mode cannot silently run the other implementation."""
    box = _g2_box()
    monkeypatch.setattr(
        baseline, "_initial_box", lambda *a: pytest.fail("unexpected copy")
    )
    for mode in (None, True, 0, "auto", "Optimized", ["reference"]):
        with pytest.raises(ValueError, match="algorithm_mode"):
            resident.run_resident_window(
                box, box_id=0, time_step=1.25, algorithm_mode=mode
            )
        with pytest.raises(ValueError, match="algorithm_mode"):
            resident.run_resident_batch(
                [box], box_ids=[0], time_step=1.25, algorithm_mode=mode
            )


@pytest.mark.warp
@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.parametrize("weight", [1, 2, 4])
@pytest.mark.parametrize("h", [0.625, 1.25])
def test_resident_modes_match(weight, h):
    """Independent full scans and cached scans must agree at both clocks."""
    _require_verified_cuda()
    ids = (8322, 8320, 8321)
    boxes = tuple(_g2_box(weight) for _ in ids)
    reference = resident.run_resident_batch(
        boxes, box_ids=ids, time_step=h, algorithm_mode="reference"
    )
    fast = resident.run_resident_batch(
        boxes, box_ids=ids, time_step=h, algorithm_mode="optimized"
    )
    for ref, opt in zip(reference, fast, strict=True):
        assert ref.algorithm_mode == "reference"
        assert opt.algorithm_mode == "optimized"
        assert ref.identity != opt.identity
        assert ref.pcg64_state_40s == opt.pcg64_state_40s
        for clock in ("20s", "40s"):
            status = getattr(opt, "status_" + clock)
            expected = getattr(ref, "status_" + clock)
            assert status == replace(
                expected, identity=opt.identity, algorithm_mode="optimized"
            )
            _assert_snapshot(
                getattr(opt, "snapshot_" + clock),
                getattr(ref, "snapshot_" + clock),
                status,
            )
