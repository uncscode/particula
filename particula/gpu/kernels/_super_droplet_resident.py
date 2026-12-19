"""Private GPU-resident fp64 Brownian window kernels for the dry G2 box.

This module implements an opt-in, fully device-resident execution engine for
the dry alternating neutral two-material G2 box (8192 represented members,
10 nm / 20 nm initial radii, density 1400 kg/m^3, 293 K, 101325 Pa, weights
1/2/4, 32/64 passes), supporting both single-box and concurrent multi-box
batched execution. The optimized path applies independent slices of a
Fisher-Yates shuffle in parallel and composes them in the original order.

Named numerical contract (``G2-resident-lattice-v1``):
- Single-particle Fuchs transport properties ``(r, D, |g|, v, log r)`` are
  precomputed once on a bounded integer volume-index lattice ``s = a + 8*b``
  for ``1 <= s <= max_volume_index`` using Particula's
  ``_get_brownian_transport`` on ``mass = s * m_A`` and
  ``radius = cbrt(3 * (s * m_A / rho) / (4 * pi))``, rather than re-evaluating
  ``_get_brownian_transport`` from accumulated fp64 species masses each pass.
  Any out-of-range volume index or off-lattice mass drift is explicitly
  rejected on device and triggers segment rollback.
- Ordered counts, ordered two-species masses, integer monomer tags, lattice
  indices, parallel chunked active-slot compaction, 16-bin grouped admission
  (0.25 ceiling), exact NumPy 2.3.4 PCG64 Fisher-Yates permutation (stable
  ascending active indices, bitmask rejection, persistent low/high 32-bit
  cache), uniform ``(uint64 >> 11) * 2**-53`` ticket consumption, disjoint
  tie-split updates, and parallel chunked Neumaier-compensated conservation
  checks all execute on device without per-pass host transfers, allocations,
  callbacks, or waits.
- Batched launches assign each independent box its own row of device buffers
  and a separate thread for sequential reductions and shuffle draws.
  All boxes share one read-only transport lattice.
- This is a distinct private opt-in numerical path and carries no inherited
  G2/G3/G6b qualification.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from math import pi
from typing import Any, no_type_check

import numpy as np
import warp as wp
from numpy.typing import NDArray

from particula.dynamics.coagulation.brownian_kernel import (
    _get_brownian_transport,
)

# Physical constants for the bounded G2 dry box.
_VOLUME: float = 8192.0 / 1e13
_DENSITY: float = 1400.0
_MASS_A: float = 4.0 * pi / 3.0 * _DENSITY * (10e-9) ** 3
_MASS_B: float = 8.0 * _MASS_A
_INIT_MEMBERS: int = 8192
_INIT_MONOMERS_A: int = 4096
_INIT_MONOMERS_B: int = 4096
_INIT_SPECIES_0: float = _INIT_MONOMERS_A * _MASS_A
_INIT_SPECIES_1: float = _INIT_MONOMERS_B * _MASS_B
_INIT_VOLUME: float = (_INIT_SPECIES_0 + _INIT_SPECIES_1) / _DENSITY

_MAX_ALLOWED_VOLUME_INDEX: int = _INIT_MONOMERS_A + 8 * _INIT_MONOMERS_B

# Parallel chunk count dividing 2048, 4096, and 8192 evenly.
_N_CHUNKS: int = 128

# With Warp's default block size, this stride puts the sequential work for
# different boxes in separate blocks. CUDA determines their SM placement.
_BOX_BLOCK_STRIDE: int = 256

_ADMISSION_CEILING: float = 0.25

# Device status / error codes (monotone nonzero codes).
ERR_DEPLETED: int = 1
ERR_INVALID_SLOT_STATE: int = 2
ERR_LATTICE_OUT_OF_RANGE: int = 3
ERR_ADMISSION_NONFINITE: int = 4
ERR_ADMISSION_CEILING: int = 5
ERR_ADMISSION_UNDERFLOW: int = 6
ERR_RNG_POOL_EXHAUSTED: int = 7
ERR_RATE_BOUNDS: int = 8
ERR_PROB_BOUNDS: int = 9
ERR_CONSERVATION_COUNT: int = 10
ERR_CONSERVATION_PASS: int = 11
ERR_CONSERVATION_DRIFT: int = 12
ERR_MISSING_STAGE: int = 13

ERROR_MESSAGES: dict[int, str] = {
    ERR_DEPLETED: "depleted beyond the measured domain",
    ERR_INVALID_SLOT_STATE: "invalid resident slot state",
    ERR_LATTICE_OUT_OF_RANGE: (
        "volume index outside bounded lattice or off-lattice mass"
    ),
    ERR_ADMISSION_NONFINITE: "unrepresentable grouped Brownian kernel bound",
    ERR_ADMISSION_CEILING: "grouped admission probability exceeds ceiling",
    ERR_ADMISSION_UNDERFLOW: (
        "grouped admission bound below float64 ticket spacing 2**-53"
    ),
    ERR_RNG_POOL_EXHAUSTED: "bounded raw PCG64 pool exhausted on device",
    ERR_RATE_BOUNDS: "unsupported Brownian pair kernel rate",
    ERR_PROB_BOUNDS: "unsupported Brownian pair probability or ticket",
    ERR_CONSERVATION_COUNT: "inconsistent represented member or monomer count",
    ERR_CONSERVATION_PASS: (
        "single-pass species mass or material volume conservation violated"
    ),
    ERR_CONSERVATION_DRIFT: (
        "cumulative species mass or material volume inventory drift"
    ),
    ERR_MISSING_STAGE: "missing resident stage",
}

# Indices into device metadata arrays.
# totals_i64: (B, 4) -> [completed, members, total_events, total_loss]
_TOTALS_I64_LEN: int = 4

# totals_f64: (B, 3) -> [prev_species_0, prev_species_1, prev_volume]
_TOTALS_F64_LEN: int = 3

# rng_state_i64: (B, 4) -> [cursor, has_u32, u32_cache, ticket_base]
_RNG_STATE_LEN: int = 4

# pass_i32: flattened per-box rows of active count, pairs, loss, events,
# status, failed pass and two alternating launch sequence numbers.
_PI_STATUS: int = 4
_PI_FAILED_PASS: int = 5
_PI_STAGE: int = 6
_PASS_I32_LEN: int = 8

# pass_f64: (B, 5) -> [factor, bound, max_kernel, min_lr, span_lr]
_PASS_F64_LEN: int = 5

# Context reserve aligned with studies/sd-g6/time_paths.py (514 MiB).
_CUDA_CONTEXT_RESERVE_BYTES: int = 514 * 2**20
_MAX_VRAM_CAP_BYTES: int = 4 * 2**30
# Optimized mode reuses the entry scan. Reference mode runs 8 kernels per pass.
_PREFLIGHT_KERNELS_PER_SEGMENT: int = 2
_KERNELS_PER_PASS: int = 9
# Layout fixed by the four-bit chunk indices in the permutation kernels.
_N_SHUFFLE_CHUNKS: int = 16


def _device():
    """Require the verified Warp 1.11.1 / RTX 5060 / fp64-options device."""
    options = wp.get_module_options(sys.modules[__name__])
    if (
        options.get("fuse_fp") is not True
        or options.get("fast_math") is not False
    ):
        raise ValueError("unverified Brownian floating-point options")
    device = wp.get_device("cuda:0")
    if (
        not device.is_cuda
        or device.arch != 120
        or device.name != "NVIDIA GeForce RTX 5060"
        or wp.__version__ != "1.11.1"
    ):
        raise ValueError("unverified Brownian CUDA configuration")
    return device


@lru_cache(maxsize=8)
def _build_lattice_transport(max_volume_index: int) -> NDArray[np.float64]:
    """Precompute read-only (r, D, |g|, v, log r) for integer s = a + 8*b.

    Args:
        max_volume_index: Inclusive maximum lattice volume index ``s >= 8``.

    Returns:
        Read-only C-contiguous float64 array of shape
        ``(max_volume_index + 1, 5)``. Row 0 is zero and never queried for
        active slots. Rows ``1..max_volume_index`` hold SI radius [m],
        diffusivity [m^2/s], absolute collection length [m], thermal speed
        [m/s], and natural log of radius.
    """
    if (
        type(max_volume_index) is not int
        or not 8 <= max_volume_index <= _MAX_ALLOWED_VOLUME_INDEX
    ):
        raise ValueError("invalid max_volume_index for G2 lattice")
    indices = np.arange(1, max_volume_index + 1, dtype=np.float64)
    total_mass = indices * _MASS_A
    with np.errstate(all="raise"):
        volume = total_mass / _DENSITY
        radius = np.cbrt(3.0 * volume / (4.0 * pi))
        diff, g_len, speed = _get_brownian_transport(
            radius, total_mass, 293.0, 101325.0
        )
        abs_g = np.abs(g_len)
        log_r = np.log(radius)
    props = (radius, diff, abs_g, speed)
    if not all(
        np.all(np.isfinite(x) & (x > 1e-60) & (x < 1e60)) for x in props
    ) or not np.all(np.isfinite(log_r)):
        raise ValueError("unsupported Brownian transport on lattice")
    table = np.zeros((max_volume_index + 1, 5), dtype=np.float64)
    table[1:, 0] = radius
    table[1:, 1] = diff
    table[1:, 2] = abs_g
    table[1:, 3] = speed
    table[1:, 4] = log_r
    table.flags.writeable = False
    return table


@no_type_check
@wp.func
def _fuchs_pair_kernel(
    r0: wp.float64,
    d0: wp.float64,
    g0: wp.float64,
    v0: wp.float64,
    r1: wp.float64,
    d1: wp.float64,
    g1: wp.float64,
    v1: wp.float64,
    circle: wp.float64,
) -> wp.float64:
    """Evaluate the Fuchs Brownian pair kernel [m^3/s] for one pair."""
    one = wp.float64(1.0)
    r = r0 + r1
    d = d0 + d1
    g = wp.sqrt(g0 * g0 + g1 * g1)
    speed = wp.sqrt(v0 * v0 + v1 * v1)
    diff = wp.float64(4.0) * circle * d * (r + g)
    ballistic = circle * (r * r) * speed
    return one / (one / diff + one / ballistic)


@no_type_check
@wp.func
def _enter_stage(
    pass_i32: wp.array(dtype=wp.int32),
    p_base: wp.int32,
    lane: wp.int32,
    stage: wp.int32,
) -> wp.bool:
    """Require the previous launch before consuming any of its outputs.

    Warp can return normally after CUDA rejects a whole launch. Every lane
    checks the previous slot, while only lane zero writes the other slot.
    Same-stream kernel ordering makes that witness visible to the next
    stage after all lanes finish. A gap blocks the rest of the attempt.
    """
    previous = stage - wp.int32(1)
    base = p_base + wp.int32(_PI_STAGE)
    if pass_i32[base + previous % wp.int32(2)] != previous:
        return False
    if lane == wp.int32(0):
        pass_i32[base + stage % wp.int32(2)] = stage
    return True


@no_type_check
@wp.kernel(enable_backward=False)
def _scan_chunks_pass(  # noqa: C901
    chunk_len: wp.int32,
    max_weight: wp.float64,
    s_max: wp.int32,
    w: wp.array2d(dtype=wp.float64),
    mass: wp.array3d(dtype=wp.float64),
    vol_idx: wp.array2d(dtype=wp.int32),
    tag_a: wp.array2d(dtype=wp.int32),
    tag_b: wp.array2d(dtype=wp.int32),
    transport: wp.array2d(dtype=wp.float64),
    chunk_counts: wp.array2d(dtype=wp.int32),
    chunk_min_lr: wp.array2d(dtype=wp.float64),
    chunk_max_lr: wp.array2d(dtype=wp.float64),
    totals_i64: wp.array2d(dtype=wp.int64),
    pass_i32: wp.array(dtype=wp.int32),
    stage: wp.int32,
):
    """Validate one slot chunk per box and find active count and log-r span."""
    box_idx, c = wp.tid()
    p_base = box_idx * wp.int32(_PASS_I32_LEN)
    if not _enter_stage(pass_i32, p_base, c, stage):
        return
    # Other lanes of this box may atomically raise its error flag.
    if wp.atomic_add(pass_i32, p_base + wp.int32(4), wp.int32(0)) != 0:
        return

    start = c * chunk_len
    end = start + chunk_len
    zero = wp.float64(0.0)
    pass_num = wp.int32(totals_i64[box_idx, 0]) + wp.int32(1)

    cnt = wp.int32(0)
    min_lr = zero
    max_lr = zero

    for slot in range(start, end):
        w_val = w[box_idx, slot]
        m0 = mass[box_idx, slot, 0]
        m1 = mass[box_idx, slot, 1]
        s_val = vol_idx[box_idx, slot]
        ta = tag_a[box_idx, slot]
        tb = tag_b[box_idx, slot]
        if not (
            wp.isfinite(w_val)
            and w_val >= zero
            and w_val <= max_weight
            and w_val == wp.floor(w_val)
            and wp.isfinite(m0)
            and wp.isfinite(m1)
            and m0 >= zero
            and m1 >= zero
        ):
            wp.atomic_max(
                pass_i32,
                p_base + wp.int32(4),
                wp.int32(ERR_INVALID_SLOT_STATE),
            )
            wp.atomic_max(pass_i32, p_base + wp.int32(5), pass_num)
            return
        if w_val > zero:
            if (
                ta < 0
                or tb < 0
                or s_val < 1
                or wp.int64(s_val) != wp.int64(ta) + wp.int64(8) * wp.int64(tb)
            ):
                wp.atomic_max(
                    pass_i32,
                    p_base + wp.int32(4),
                    wp.int32(ERR_INVALID_SLOT_STATE),
                )
                wp.atomic_max(pass_i32, p_base + wp.int32(5), pass_num)
                return
            if s_val > s_max:
                wp.atomic_max(
                    pass_i32,
                    p_base + wp.int32(4),
                    wp.int32(ERR_LATTICE_OUT_OF_RANGE),
                )
                wp.atomic_max(pass_i32, p_base + wp.int32(5), pass_num)
                return
            if not (m0 + m1 > zero):
                wp.atomic_max(
                    pass_i32,
                    p_base + wp.int32(4),
                    wp.int32(ERR_INVALID_SLOT_STATE),
                )
                wp.atomic_max(pass_i32, p_base + wp.int32(5), pass_num)
                return
            lr = transport[s_val, 4]
            if cnt == 0:
                min_lr = lr
                max_lr = lr
            else:
                if lr < min_lr:
                    min_lr = lr
                if lr > max_lr:
                    max_lr = lr
            cnt = cnt + wp.int32(1)
        else:
            if m0 != zero or m1 != zero or s_val != 0 or ta != 0 or tb != 0:
                wp.atomic_max(
                    pass_i32,
                    p_base + wp.int32(4),
                    wp.int32(ERR_INVALID_SLOT_STATE),
                )
                wp.atomic_max(pass_i32, p_base + wp.int32(5), pass_num)
                return

    chunk_counts[box_idx, c] = cnt
    chunk_min_lr[box_idx, c] = min_lr
    chunk_max_lr[box_idx, c] = max_lr


@no_type_check
@wp.kernel(enable_backward=False)
def _prefix_chunks_pass(  # noqa: C901
    n_chunks: wp.int32,
    chunk_counts: wp.array2d(dtype=wp.int32),
    chunk_offsets: wp.array2d(dtype=wp.int32),
    chunk_min_lr: wp.array2d(dtype=wp.float64),
    chunk_max_lr: wp.array2d(dtype=wp.float64),
    totals_i64: wp.array2d(dtype=wp.int64),
    pass_i32: wp.array(dtype=wp.int32),
    pass_f64: wp.array2d(dtype=wp.float64),
    stage: wp.int32,
):
    """Compute per-box exclusive chunk offsets, active count and log-r span."""
    box_idx, lane = wp.tid()
    if lane != wp.int32(0):
        return
    p_base = box_idx * wp.int32(_PASS_I32_LEN)
    if not _enter_stage(pass_i32, p_base, lane, stage):
        return
    if pass_i32[p_base + wp.int32(4)] != 0:
        return

    zero = wp.float64(0.0)
    pass_num = wp.int32(totals_i64[box_idx, 0]) + wp.int32(1)

    total = wp.int32(0)
    min_lr = zero
    max_lr = zero
    have_any = wp.int32(0)

    for c in range(n_chunks):
        chunk_offsets[box_idx, c] = total
        cnt = chunk_counts[box_idx, c]
        if cnt > 0:
            c_min = chunk_min_lr[box_idx, c]
            c_max = chunk_max_lr[box_idx, c]
            if have_any == 0:
                min_lr = c_min
                max_lr = c_max
                have_any = wp.int32(1)
            else:
                if c_min < min_lr:
                    min_lr = c_min
                if c_max > max_lr:
                    max_lr = c_max
            total = total + cnt

    if total < wp.int32(2):
        pass_i32[p_base + wp.int32(4)] = wp.int32(ERR_DEPLETED)
        pass_i32[p_base + wp.int32(5)] = pass_num
        return

    n_pairs = total // wp.int32(2)
    n_act_64 = wp.int64(total)
    factor_i64 = (n_act_64 * (n_act_64 - wp.int64(1))) // (
        wp.int64(2) * wp.int64(n_pairs)
    )

    pass_i32[p_base + wp.int32(0)] = total
    pass_i32[p_base + wp.int32(1)] = n_pairs
    pass_i32[p_base + wp.int32(2)] = wp.int32(0)
    pass_i32[p_base + wp.int32(3)] = wp.int32(0)
    pass_f64[box_idx, 0] = wp.float64(factor_i64)
    pass_f64[box_idx, 3] = min_lr
    pass_f64[box_idx, 4] = max_lr - min_lr


@no_type_check
@wp.kernel(enable_backward=False)
def _compact_and_group_chunks(  # noqa: C901
    chunk_len: wp.int32,
    w: wp.array2d(dtype=wp.float64),
    vol_idx: wp.array2d(dtype=wp.int32),
    transport: wp.array2d(dtype=wp.float64),
    chunk_counts: wp.array2d(dtype=wp.int32),
    chunk_offsets: wp.array2d(dtype=wp.int32),
    active_slots: wp.array2d(dtype=wp.int32),
    chunk_group_sizes: wp.array3d(dtype=wp.int32),
    chunk_group_max: wp.array3d(dtype=wp.float64),
    pass_i32: wp.array(dtype=wp.int32),
    pass_f64: wp.array2d(dtype=wp.float64),
    stage: wp.int32,
):
    """Compact active slots per box in ascending order and build chunk bins."""
    box_idx, c = wp.tid()
    p_base = box_idx * wp.int32(_PASS_I32_LEN)
    if not _enter_stage(pass_i32, p_base, c, stage):
        return
    if pass_i32[p_base + wp.int32(4)] != 0:
        return
    if pass_i32[p_base + wp.int32(0)] < wp.int32(2):
        return

    cg_base = c * wp.int32(16)
    for g_idx in range(16):
        chunk_group_sizes[box_idx, c, g_idx] = wp.int32(0)

    c_cnt = chunk_counts[box_idx, c]
    if c_cnt == wp.int32(0):
        return

    zero = wp.float64(0.0)
    start = c * chunk_len
    end = start + chunk_len
    out_pos = chunk_offsets[box_idx, c]
    out_end = out_pos + c_cnt
    min_lr = pass_f64[box_idx, 3]
    span = pass_f64[box_idx, 4]

    for slot in range(start, end):
        w_val = w[box_idx, slot]
        if w_val > zero:
            active_slots[box_idx, out_pos] = slot
            out_pos = out_pos + wp.int32(1)
            s_val = vol_idx[box_idx, slot]
            grp = wp.int32(0)
            if span > zero:
                pos = (transport[s_val, 4] - min_lr) / span
                grp = wp.int32(wp.floor(wp.float64(16.0) * pos))
                if grp < 0:
                    grp = wp.int32(0)
                if grp > 15:
                    grp = wp.int32(15)
            prev_sz = chunk_group_sizes[box_idx, c, grp]
            chunk_group_sizes[box_idx, c, grp] = prev_sz + wp.int32(1)
            cg_row = cg_base + grp
            r_v = transport[s_val, 0]
            d_v = transport[s_val, 1]
            g_v = transport[s_val, 2]
            v_v = transport[s_val, 3]
            if prev_sz == wp.int32(0):
                chunk_group_max[box_idx, cg_row, 0] = r_v
                chunk_group_max[box_idx, cg_row, 1] = d_v
                chunk_group_max[box_idx, cg_row, 2] = g_v
                chunk_group_max[box_idx, cg_row, 3] = v_v
                chunk_group_max[box_idx, cg_row, 4] = w_val
            else:
                if r_v > chunk_group_max[box_idx, cg_row, 0]:
                    chunk_group_max[box_idx, cg_row, 0] = r_v
                if d_v > chunk_group_max[box_idx, cg_row, 1]:
                    chunk_group_max[box_idx, cg_row, 1] = d_v
                if g_v > chunk_group_max[box_idx, cg_row, 2]:
                    chunk_group_max[box_idx, cg_row, 2] = g_v
                if v_v > chunk_group_max[box_idx, cg_row, 3]:
                    chunk_group_max[box_idx, cg_row, 3] = v_v
                if w_val > chunk_group_max[box_idx, cg_row, 4]:
                    chunk_group_max[box_idx, cg_row, 4] = w_val
            if out_pos == out_end:
                break


@no_type_check
@wp.kernel(enable_backward=False)
def _reduce_groups_pass(
    n_chunks: wp.int32,
    chunk_group_sizes: wp.array3d(dtype=wp.int32),
    chunk_group_max: wp.array3d(dtype=wp.float64),
    group_sizes: wp.array2d(dtype=wp.int32),
    group_max: wp.array3d(dtype=wp.float64),
    pass_i32: wp.array(dtype=wp.int32),
    stage: wp.int32,
):
    """Reduce chunk 16-bin sizes and transport maxima per box and group."""
    box_idx, g = wp.tid()
    if g >= 16:
        return
    p_base = box_idx * wp.int32(_PASS_I32_LEN)
    if not _enter_stage(pass_i32, p_base, g, stage):
        return
    if pass_i32[p_base + wp.int32(4)] != 0:
        return
    if pass_i32[p_base + wp.int32(0)] < wp.int32(2):
        return

    zero = wp.float64(0.0)
    sz = wp.int32(0)
    mr = zero
    md = zero
    mg = zero
    mv = zero
    mw = zero
    for c in range(n_chunks):
        c_sz = chunk_group_sizes[box_idx, c, g]
        if c_sz > 0:
            sz = sz + c_sz
            cg_row = c * wp.int32(16) + g
            mr = wp.max(mr, chunk_group_max[box_idx, cg_row, 0])
            md = wp.max(md, chunk_group_max[box_idx, cg_row, 1])
            mg = wp.max(mg, chunk_group_max[box_idx, cg_row, 2])
            mv = wp.max(mv, chunk_group_max[box_idx, cg_row, 3])
            mw = wp.max(mw, chunk_group_max[box_idx, cg_row, 4])
    group_sizes[box_idx, g] = sz
    group_max[box_idx, g, 0] = mr
    group_max[box_idx, g, 1] = md
    group_max[box_idx, g, 2] = mg
    group_max[box_idx, g, 3] = mv
    group_max[box_idx, g, 4] = mw


@no_type_check
@wp.kernel(enable_backward=False)
def _admit_and_shuffle_pass(  # noqa: C901
    optimized: wp.bool,
    swap_j: wp.array2d(dtype=wp.int32),
    volume: wp.float64,
    h: wp.float64,
    circle: wp.float64,
    ceiling: wp.float64,
    pool_size: wp.int64,
    raw_pool: wp.array2d(dtype=wp.uint64),
    active_slots: wp.array2d(dtype=wp.int32),
    group_sizes: wp.array2d(dtype=wp.int32),
    group_max: wp.array3d(dtype=wp.float64),
    rng_state: wp.array2d(dtype=wp.int64),
    totals_i64: wp.array2d(dtype=wp.int64),
    pass_i32: wp.array(dtype=wp.int32),
    pass_f64: wp.array2d(dtype=wp.float64),
    stage: wp.int32,
):
    """Evaluate 16-bin grouped admission and run exact PCG64 Fisher-Yates."""
    box_idx, lane = wp.tid()
    if lane != wp.int32(0):
        return
    p_base = box_idx * wp.int32(_PASS_I32_LEN)
    if not _enter_stage(pass_i32, p_base, lane, stage):
        return
    if pass_i32[p_base + wp.int32(4)] != 0:
        return

    zero = wp.float64(0.0)
    eps = wp.float64(2.220446049250313e-16)
    pass_num = wp.int32(totals_i64[box_idx, 0]) + wp.int32(1)
    n_active = pass_i32[p_base + wp.int32(0)]
    if n_active < wp.int32(2):
        pass_i32[p_base + wp.int32(4)] = wp.int32(ERR_DEPLETED)
        pass_i32[p_base + wp.int32(5)] = pass_num
        return
    n_pairs = pass_i32[p_base + wp.int32(1)]
    factor = pass_f64[box_idx, 0]

    max_kernel = zero
    max_rate = zero
    pad_kernel = wp.float64(1.0) + wp.float64(34.0) * eps
    for g1 in range(16):
        sz1 = group_sizes[box_idx, g1]
        if sz1 > 0:
            r1 = group_max[box_idx, g1, 0]
            d1 = group_max[box_idx, g1, 1]
            g1_len = group_max[box_idx, g1, 2]
            v1 = group_max[box_idx, g1, 3]
            w1 = group_max[box_idx, g1, 4]
            for g2 in range(g1, 16):
                sz2 = group_sizes[box_idx, g2]
                if sz2 > 0 and (g1 != g2 or sz1 >= 2):
                    upper = _fuchs_pair_kernel(
                        r1,
                        d1,
                        g1_len,
                        v1,
                        group_max[box_idx, g2, 0],
                        group_max[box_idx, g2, 1],
                        group_max[box_idx, g2, 2],
                        group_max[box_idx, g2, 3],
                        circle,
                    )
                    if not (wp.isfinite(upper) and upper > zero):
                        pass_i32[p_base + wp.int32(4)] = wp.int32(
                            ERR_ADMISSION_NONFINITE
                        )
                        pass_i32[p_base + wp.int32(5)] = pass_num
                        return
                    upper = upper * pad_kernel
                    if not wp.isfinite(upper):
                        pass_i32[p_base + wp.int32(4)] = wp.int32(
                            ERR_ADMISSION_NONFINITE
                        )
                        pass_i32[p_base + wp.int32(5)] = pass_num
                        return
                    if upper > max_kernel:
                        max_kernel = upper
                    c_max = wp.max(w1, group_max[box_idx, g2, 4])
                    rate = factor * upper * c_max / volume
                    if not (wp.isfinite(rate) and rate > zero):
                        pass_i32[p_base + wp.int32(4)] = wp.int32(
                            ERR_ADMISSION_NONFINITE
                        )
                        pass_i32[p_base + wp.int32(5)] = pass_num
                        return
                    if rate > max_rate:
                        max_rate = rate

    prob_est = max_rate * h
    bound = prob_est * (wp.float64(1.0) + wp.float64(8.0) * eps)
    if not (wp.isfinite(bound) and bound <= ceiling):
        pass_i32[p_base + wp.int32(4)] = wp.int32(ERR_ADMISSION_CEILING)
        pass_i32[p_base + wp.int32(5)] = pass_num
        return
    if not (prob_est >= wp.float64(1.1102230246251565e-16)):
        pass_i32[p_base + wp.int32(4)] = wp.int32(ERR_ADMISSION_UNDERFLOW)
        pass_i32[p_base + wp.int32(5)] = pass_num
        return

    # Only the random draws depend on the preceding rejection decisions.
    # The optimized path replays the swaps separately on the same stream.
    cursor = rng_state[box_idx, 0]
    has_u32 = wp.int32(rng_state[box_idx, 1])
    u32_cache = wp.uint32(rng_state[box_idx, 2])
    if optimized:
        i_u32 = wp.uint32(n_active - wp.int32(1))
        mask = i_u32
        mask = mask | (mask >> wp.uint32(1))
        mask = mask | (mask >> wp.uint32(2))
        mask = mask | (mask >> wp.uint32(4))
        mask = mask | (mask >> wp.uint32(8))
        mask = mask | (mask >> wp.uint32(16))
        mask_half = mask >> wp.uint32(1)
        j_u32 = wp.uint32(0)

        # Use the cached high half before reading any new words.
        if has_u32 != wp.int32(0):
            has_u32 = wp.int32(0)
            j_u32 = u32_cache & mask
            if j_u32 <= i_u32:
                swap_j[box_idx, wp.int32(i_u32)] = wp.int32(j_u32)
                i_u32 = i_u32 - wp.uint32(1)
                if i_u32 >= wp.uint32(1) and i_u32 <= mask_half:
                    mask = mask_half
                    mask_half = mask >> wp.uint32(1)

        while i_u32 >= wp.uint32(1):
            # Batch 4 uint64 loads (8 draws) while i_u32 stays strictly above
            # mask_half. Eight acceptances cannot change the mask.
            safe_floor = mask_half + wp.uint32(9)
            mask64 = wp.uint64(mask)
            while i_u32 >= safe_floor and cursor + wp.int64(4) <= pool_size:
                # Warp unrolls this fixed four-word loop. Accepted entries
                # still decrement i in the original NumPy draw order.
                for offset in range(4):
                    bits = raw_pool[box_idx, cursor + wp.int64(offset)]
                    u32_cache = wp.uint32(bits >> wp.uint64(32))
                    j_u32 = wp.uint32(bits & mask64)
                    if j_u32 <= i_u32:
                        swap_j[box_idx, wp.int32(i_u32)] = wp.int32(j_u32)
                        i_u32 = i_u32 - wp.uint32(1)
                    j_u32 = u32_cache & mask
                    if j_u32 <= i_u32:
                        swap_j[box_idx, wp.int32(i_u32)] = wp.int32(j_u32)
                        i_u32 = i_u32 - wp.uint32(1)
                cursor = cursor + wp.int64(4)

            # Draw one word near a mask boundary or the pool tail.
            if cursor >= pool_size:
                pass_i32[p_base + wp.int32(4)] = wp.int32(
                    ERR_RNG_POOL_EXHAUSTED
                )
                pass_i32[p_base + wp.int32(5)] = pass_num
                return
            word = raw_pool[box_idx, cursor]
            cursor = cursor + wp.int64(1)
            lo = wp.uint32(word & wp.uint64(0xFFFFFFFF))
            hi = wp.uint32(word >> wp.uint64(32))
            u32_cache = hi

            j_u32 = lo & mask
            if j_u32 <= i_u32:
                swap_j[box_idx, wp.int32(i_u32)] = wp.int32(j_u32)
                i_u32 = i_u32 - wp.uint32(1)
                if i_u32 == wp.uint32(0):
                    has_u32 = wp.int32(1)
                else:
                    if i_u32 <= mask_half:
                        mask = mask_half
                        mask_half = mask >> wp.uint32(1)

            if i_u32 >= wp.uint32(1):
                j_u32 = hi & mask
                if j_u32 <= i_u32:
                    swap_j[box_idx, wp.int32(i_u32)] = wp.int32(j_u32)
                    i_u32 = i_u32 - wp.uint32(1)
                    if i_u32 >= wp.uint32(1) and i_u32 <= mask_half:
                        mask = mask_half
                        mask_half = mask >> wp.uint32(1)

    else:
        i = n_active - wp.int32(1)
        mask = wp.uint32(i)
        mask = mask | (mask >> wp.uint32(1))
        mask = mask | (mask >> wp.uint32(2))
        mask = mask | (mask >> wp.uint32(4))
        mask = mask | (mask >> wp.uint32(8))
        mask = mask | (mask >> wp.uint32(16))

        while i >= wp.int32(1):
            i_u32 = wp.uint32(i)
            if i_u32 <= (mask >> wp.uint32(1)):
                mask = mask >> wp.uint32(1)

            j_u32 = i_u32 + wp.uint32(1)
            while j_u32 > i_u32:
                if has_u32 != wp.int32(0):
                    val_u32 = u32_cache
                    has_u32 = wp.int32(0)
                else:
                    if cursor >= pool_size:
                        pass_i32[p_base + wp.int32(4)] = wp.int32(
                            ERR_RNG_POOL_EXHAUSTED
                        )
                        pass_i32[p_base + wp.int32(5)] = pass_num
                        return
                    word = raw_pool[box_idx, cursor]
                    cursor = cursor + wp.int64(1)
                    val_u32 = wp.uint32(word & wp.uint64(0xFFFFFFFF))
                    u32_cache = wp.uint32(word >> wp.uint64(32))
                    has_u32 = wp.int32(1)
                j_u32 = val_u32 & mask

            j_idx = wp.int32(j_u32)
            tmp = active_slots[box_idx, i]
            active_slots[box_idx, i] = active_slots[box_idx, j_idx]
            active_slots[box_idx, j_idx] = tmp
            i = i - wp.int32(1)

    ticket_base = cursor
    next_cursor = ticket_base + wp.int64(n_pairs)
    if next_cursor > pool_size:
        pass_i32[p_base + wp.int32(4)] = wp.int32(ERR_RNG_POOL_EXHAUSTED)
        pass_i32[p_base + wp.int32(5)] = pass_num
        return

    rng_state[box_idx, 0] = next_cursor
    rng_state[box_idx, 1] = wp.int64(has_u32)
    rng_state[box_idx, 2] = wp.int64(u32_cache)
    rng_state[box_idx, 3] = ticket_base

    pass_f64[box_idx, 1] = bound
    pass_f64[box_idx, 2] = max_kernel


@no_type_check
@wp.kernel(enable_backward=False)
def _init_perm_chunks(
    active_slots: wp.array2d(dtype=wp.int32),
    perm_chunks: wp.array3d(dtype=wp.int32),
    pass_i32: wp.array(dtype=wp.int32),
    stage: wp.int32,
):
    """Initialize chunk 0 from active slots and active chunk identities."""
    box_idx, k = wp.tid()
    p_base = box_idx * wp.int32(_PASS_I32_LEN)
    if not _enter_stage(pass_i32, p_base, k, stage):
        return
    if pass_i32[p_base + wp.int32(4)] != 0:
        return
    n_active = pass_i32[p_base + wp.int32(0)]
    if k >= n_active:
        return

    perm_chunks[box_idx, 0, k] = active_slots[box_idx, k]
    n_swaps = n_active - wp.int32(1)
    for c in range(1, 16):
        start_off = (c * n_swaps) >> wp.int32(4)
        end_off = ((c + wp.int32(1)) * n_swaps) >> wp.int32(4)
        if start_off < end_off:
            hi_c = n_swaps - start_off
            if k <= hi_c:
                perm_chunks[box_idx, c, k] = k


@no_type_check
@wp.kernel(enable_backward=False)
def _apply_swap_chunks(
    swap_j: wp.array2d(dtype=wp.int32),
    perm_chunks: wp.array3d(dtype=wp.int32),
    pass_i32: wp.array(dtype=wp.int32),
    stage: wp.int32,
):
    """Apply one disjoint Fisher-Yates swap slice per box and chunk."""
    flat_chunk, lane = wp.tid()
    if lane != wp.int32(0):
        return
    box_idx = flat_chunk >> wp.int32(4)
    c = flat_chunk & wp.int32(15)
    p_base = box_idx * wp.int32(_PASS_I32_LEN)
    if not _enter_stage(pass_i32, p_base, c, stage):
        return
    if pass_i32[p_base + wp.int32(4)] != 0:
        return

    n_active = pass_i32[p_base + wp.int32(0)]
    n_swaps = n_active - wp.int32(1)
    start_off = (c * n_swaps) >> wp.int32(4)
    end_off = ((c + wp.int32(1)) * n_swaps) >> wp.int32(4)
    hi = n_swaps - start_off
    lo = n_active - end_off

    i = hi
    while i >= lo:
        j = swap_j[box_idx, i]
        if j != i:
            tmp = perm_chunks[box_idx, c, i]
            perm_chunks[box_idx, c, i] = perm_chunks[box_idx, c, j]
            perm_chunks[box_idx, c, j] = tmp
        i = i - wp.int32(1)


@no_type_check
@wp.kernel(enable_backward=False)
def _compose_perm_chunks(
    active_slots: wp.array2d(dtype=wp.int32),
    perm_chunks: wp.array3d(dtype=wp.int32),
    pass_i32: wp.array(dtype=wp.int32),
    stage: wp.int32,
):
    """Trace each destination back through the chunks in reverse order.

    Chunk zero carries the original slot IDs. The other chunks are local
    permutations of positions. Positions above each chunk's largest swap
    index are unchanged and never read from its scratch space.
    """
    box_idx, k = wp.tid()
    p_base = box_idx * wp.int32(_PASS_I32_LEN)
    if not _enter_stage(pass_i32, p_base, k, stage):
        return
    if pass_i32[p_base + wp.int32(4)] != 0:
        return
    n_active = pass_i32[p_base + wp.int32(0)]
    if k >= n_active:
        return

    n_swaps = n_active - wp.int32(1)
    v = k
    for step in range(1, 16):
        c = wp.int32(16) - step
        start_off = (c * n_swaps) >> wp.int32(4)
        end_off = ((c + wp.int32(1)) * n_swaps) >> wp.int32(4)
        if start_off < end_off:
            hi_c = n_swaps - start_off
            if v <= hi_c:
                v = perm_chunks[box_idx, c, v]
    active_slots[box_idx, k] = perm_chunks[box_idx, 0, v]


@no_type_check
@wp.kernel(enable_backward=False)
def _resident_collide(  # noqa: C901
    s_max: wp.int32,
    volume: wp.float64,
    h: wp.float64,
    circle: wp.float64,
    w: wp.array2d(dtype=wp.float64),
    mass: wp.array3d(dtype=wp.float64),
    vol_idx: wp.array2d(dtype=wp.int32),
    tag_a: wp.array2d(dtype=wp.int32),
    tag_b: wp.array2d(dtype=wp.int32),
    transport: wp.array2d(dtype=wp.float64),
    raw_pool: wp.array2d(dtype=wp.uint64),
    active_slots: wp.array2d(dtype=wp.int32),
    rng_state: wp.array2d(dtype=wp.int64),
    totals_i64: wp.array2d(dtype=wp.int64),
    pass_i32: wp.array(dtype=wp.int32),
    pass_f64: wp.array2d(dtype=wp.float64),
    stage: wp.int32,
):
    """Evaluate and update one disjoint active pair per box on device."""
    box_idx, k = wp.tid()
    p_base = box_idx * wp.int32(_PASS_I32_LEN)
    if not _enter_stage(pass_i32, p_base, k, stage):
        return
    # Other lanes of this box may atomically raise its error flag.
    if wp.atomic_add(pass_i32, p_base + wp.int32(4), wp.int32(0)) != 0:
        return
    n_pairs = pass_i32[p_base + wp.int32(1)]
    if k >= n_pairs:
        return

    i = active_slots[box_idx, 2 * k]
    j = active_slots[box_idx, 2 * k + 1]
    si = vol_idx[box_idx, i]
    sj = vol_idx[box_idx, j]

    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    factor = pass_f64[box_idx, 0]
    bound = pass_f64[box_idx, 1]
    max_kernel = pass_f64[box_idx, 2]

    rate = _fuchs_pair_kernel(
        transport[si, 0],
        transport[si, 1],
        transport[si, 2],
        transport[si, 3],
        transport[sj, 0],
        transport[sj, 1],
        transport[sj, 2],
        transport[sj, 3],
        circle,
    )
    if not (wp.isfinite(rate) and rate > zero and rate <= max_kernel):
        wp.atomic_max(pass_i32, p_base + wp.int32(4), wp.int32(ERR_RATE_BOUNDS))
        wp.atomic_max(
            pass_i32,
            p_base + wp.int32(5),
            wp.int32(totals_i64[box_idx, 0]) + wp.int32(1),
        )
        return

    wi = w[box_idx, i]
    wj = w[box_idx, j]
    prob = factor * rate * wp.max(wi, wj) / volume * h
    if not (
        wp.isfinite(prob)
        and prob > wp.float64(2.220446049250313e-16)
        and prob <= bound
    ):
        wp.atomic_max(pass_i32, p_base + wp.int32(4), wp.int32(ERR_PROB_BOUNDS))
        wp.atomic_max(
            pass_i32,
            p_base + wp.int32(5),
            wp.int32(totals_i64[box_idx, 0]) + wp.int32(1),
        )
        return

    ticket_base = rng_state[box_idx, 3]
    word = raw_pool[box_idx, ticket_base + wp.int64(k)]
    # Exact NumPy uint64_to_double: (word >> 11) * 2**-53.
    ticket = wp.float64(wp.int64(word >> wp.uint64(11))) * wp.float64(
        1.1102230246251565e-16
    )
    if not (ticket >= zero and ticket < one):
        wp.atomic_max(pass_i32, p_base + wp.int32(4), wp.int32(ERR_PROB_BOUNDS))
        wp.atomic_max(
            pass_i32,
            p_base + wp.int32(5),
            wp.int32(totals_i64[box_idx, 0]) + wp.int32(1),
        )
        return

    if ticket < prob:
        tie = wi == wj
        a = i
        b = j
        if wi < wj or (tie and i > j):
            a = j
            b = i
        batch = wp.min(wi, wj)
        w[box_idx, a] = w[box_idx, a] - batch
        mass[box_idx, b, 0] = mass[box_idx, b, 0] + mass[box_idx, a, 0]
        mass[box_idx, b, 1] = mass[box_idx, b, 1] + mass[box_idx, a, 1]
        new_ta = tag_a[box_idx, b] + tag_a[box_idx, a]
        new_tb = tag_b[box_idx, b] + tag_b[box_idx, a]
        new_s = vol_idx[box_idx, b] + vol_idx[box_idx, a]
        tag_a[box_idx, b] = new_ta
        tag_b[box_idx, b] = new_tb
        vol_idx[box_idx, b] = new_s
        if new_s > s_max:
            wp.atomic_max(
                pass_i32,
                p_base + wp.int32(4),
                wp.int32(ERR_LATTICE_OUT_OF_RANGE),
            )
            wp.atomic_max(
                pass_i32,
                p_base + wp.int32(5),
                wp.int32(totals_i64[box_idx, 0]) + wp.int32(1),
            )
        if tie:
            w[box_idx, a] = wp.floor(batch / wp.float64(2.0))
            w[box_idx, b] = batch - w[box_idx, a]
            mass[box_idx, a, 0] = mass[box_idx, b, 0]
            mass[box_idx, a, 1] = mass[box_idx, b, 1]
            tag_a[box_idx, a] = new_ta
            tag_b[box_idx, a] = new_tb
            vol_idx[box_idx, a] = new_s
            if w[box_idx, a] == zero:
                mass[box_idx, a, 0] = zero
                mass[box_idx, a, 1] = zero
                tag_a[box_idx, a] = wp.int32(0)
                tag_b[box_idx, a] = wp.int32(0)
                vol_idx[box_idx, a] = wp.int32(0)
        wp.atomic_add(pass_i32, p_base + wp.int32(2), wp.int32(batch))
        wp.atomic_add(pass_i32, p_base + wp.int32(3), wp.int32(1))


@no_type_check
@wp.kernel(enable_backward=False)
def _validate_chunks_conservation(  # noqa: C901
    chunk_len: wp.int32,
    max_weight: wp.float64,
    s_max: wp.int32,
    density: wp.float64,
    mass_a: wp.float64,
    mass_b: wp.float64,
    w: wp.array2d(dtype=wp.float64),
    mass: wp.array3d(dtype=wp.float64),
    vol_idx: wp.array2d(dtype=wp.int32),
    tag_a: wp.array2d(dtype=wp.int32),
    tag_b: wp.array2d(dtype=wp.int32),
    transport: wp.array2d(dtype=wp.float64),
    chunk_counts: wp.array2d(dtype=wp.int32),
    chunk_min_lr: wp.array2d(dtype=wp.float64),
    chunk_max_lr: wp.array2d(dtype=wp.float64),
    chunk_val_i64: wp.array3d(dtype=wp.int64),
    chunk_val_f64: wp.array3d(dtype=wp.float64),
    totals_i64: wp.array2d(dtype=wp.int64),
    pass_i32: wp.array(dtype=wp.int32),
    stage: wp.int32,
):
    """Validate slots, sum Neumaier totals, and record next chunk scan."""
    box_idx, c = wp.tid()
    p_base = box_idx * wp.int32(_PASS_I32_LEN)
    if not _enter_stage(pass_i32, p_base, c, stage):
        return
    # Other lanes of this box may atomically raise its error flag.
    if wp.atomic_add(pass_i32, p_base + wp.int32(4), wp.int32(0)) != 0:
        return

    start = c * chunk_len
    end = start + chunk_len
    zero = wp.float64(0.0)
    pass_num = wp.int32(totals_i64[box_idx, 0]) + wp.int32(1)
    lattice_rtol = wp.float64(2e-12)

    cnt = wp.int32(0)
    min_lr = zero
    max_lr = zero

    members = wp.int64(0)
    mon_a = wp.int64(0)
    mon_b = wp.int64(0)

    s0 = zero
    c0 = zero
    s1 = zero
    c1 = zero
    sv = zero
    cv = zero

    for slot in range(start, end):
        w_val = w[box_idx, slot]
        m0 = mass[box_idx, slot, 0]
        m1 = mass[box_idx, slot, 1]
        s_val = vol_idx[box_idx, slot]
        ta = tag_a[box_idx, slot]
        tb = tag_b[box_idx, slot]
        if not (
            wp.isfinite(w_val)
            and w_val >= zero
            and w_val <= max_weight
            and w_val == wp.floor(w_val)
            and wp.isfinite(m0)
            and wp.isfinite(m1)
            and m0 >= zero
            and m1 >= zero
        ):
            wp.atomic_max(
                pass_i32,
                p_base + wp.int32(4),
                wp.int32(ERR_INVALID_SLOT_STATE),
            )
            wp.atomic_max(pass_i32, p_base + wp.int32(5), pass_num)
            return

        if w_val > zero:
            if (
                ta < 0
                or tb < 0
                or s_val < 1
                or wp.int64(s_val) != wp.int64(ta) + wp.int64(8) * wp.int64(tb)
            ):
                wp.atomic_max(
                    pass_i32,
                    p_base + wp.int32(4),
                    wp.int32(ERR_INVALID_SLOT_STATE),
                )
                wp.atomic_max(pass_i32, p_base + wp.int32(5), pass_num)
                return
            if s_val > s_max:
                wp.atomic_max(
                    pass_i32,
                    p_base + wp.int32(4),
                    wp.int32(ERR_LATTICE_OUT_OF_RANGE),
                )
                wp.atomic_max(pass_i32, p_base + wp.int32(5), pass_num)
                return
            if not (m0 + m1 > zero):
                wp.atomic_max(
                    pass_i32,
                    p_base + wp.int32(4),
                    wp.int32(ERR_INVALID_SLOT_STATE),
                )
                wp.atomic_max(pass_i32, p_base + wp.int32(5), pass_num)
                return
            exp_m0 = wp.float64(ta) * mass_a
            exp_m1 = wp.float64(tb) * mass_b
            if (
                wp.abs(m0 - exp_m0) > lattice_rtol * exp_m0
                or wp.abs(m1 - exp_m1) > lattice_rtol * exp_m1
            ):
                wp.atomic_max(
                    pass_i32,
                    p_base + wp.int32(4),
                    wp.int32(ERR_LATTICE_OUT_OF_RANGE),
                )
                wp.atomic_max(pass_i32, p_base + wp.int32(5), pass_num)
                return

            lr = transport[s_val, 4]
            if cnt == wp.int32(0):
                min_lr = lr
                max_lr = lr
            else:
                if lr < min_lr:
                    min_lr = lr
                if lr > max_lr:
                    max_lr = lr
            cnt = cnt + wp.int32(1)

            w_i64 = wp.int64(w_val)
            members = members + w_i64
            mon_a = mon_a + w_i64 * wp.int64(ta)
            mon_b = mon_b + w_i64 * wp.int64(tb)

            val0 = w_val * m0
            t0 = s0 + val0
            if wp.abs(s0) >= wp.abs(val0):
                c0 = c0 + ((s0 - t0) + val0)
            else:
                c0 = c0 + ((val0 - t0) + s0)
            s0 = t0

            val1 = w_val * m1
            t1 = s1 + val1
            if wp.abs(s1) >= wp.abs(val1):
                c1 = c1 + ((s1 - t1) + val1)
            else:
                c1 = c1 + ((val1 - t1) + s1)
            s1 = t1

            val_v = w_val * (m0 / density + m1 / density)
            tv = sv + val_v
            if wp.abs(sv) >= wp.abs(val_v):
                cv = cv + ((sv - tv) + val_v)
            else:
                cv = cv + ((val_v - tv) + sv)
            sv = tv
        else:
            if m0 != zero or m1 != zero or s_val != 0 or ta != 0 or tb != 0:
                wp.atomic_max(
                    pass_i32,
                    p_base + wp.int32(4),
                    wp.int32(ERR_INVALID_SLOT_STATE),
                )
                wp.atomic_max(pass_i32, p_base + wp.int32(5), pass_num)
                return

    chunk_counts[box_idx, c] = cnt
    chunk_min_lr[box_idx, c] = min_lr
    chunk_max_lr[box_idx, c] = max_lr
    chunk_val_i64[box_idx, c, 0] = members
    chunk_val_i64[box_idx, c, 1] = mon_a
    chunk_val_i64[box_idx, c, 2] = mon_b
    chunk_val_f64[box_idx, c, 0] = s0 + c0
    chunk_val_f64[box_idx, c, 1] = s1 + c1
    chunk_val_f64[box_idx, c, 2] = sv + cv


@no_type_check
@wp.kernel(enable_backward=False)
def _finalize_pass_conservation(  # noqa: C901
    n_chunks: wp.int32,
    init_species_0: wp.float64,
    init_species_1: wp.float64,
    init_volume: wp.float64,
    chunk_counts: wp.array2d(dtype=wp.int32),
    chunk_offsets: wp.array2d(dtype=wp.int32),
    chunk_min_lr: wp.array2d(dtype=wp.float64),
    chunk_max_lr: wp.array2d(dtype=wp.float64),
    chunk_val_i64: wp.array3d(dtype=wp.int64),
    chunk_val_f64: wp.array3d(dtype=wp.float64),
    totals_i64: wp.array2d(dtype=wp.int64),
    totals_f64: wp.array2d(dtype=wp.float64),
    pass_i32: wp.array(dtype=wp.int32),
    pass_f64: wp.array2d(dtype=wp.float64),
    stage: wp.int32,
):
    """Reduce conservation totals and carry chunk prefix metadata forward."""
    box_idx, lane = wp.tid()
    if lane != wp.int32(0):
        return
    p_base = box_idx * wp.int32(_PASS_I32_LEN)
    if not _enter_stage(pass_i32, p_base, lane, stage):
        return
    if pass_i32[p_base + wp.int32(4)] != 0:
        return

    zero = wp.float64(0.0)
    pass_num = wp.int32(totals_i64[box_idx, 0]) + wp.int32(1)

    members = wp.int64(0)
    mon_a = wp.int64(0)
    mon_b = wp.int64(0)
    s0 = zero
    c0 = zero
    s1 = zero
    c1 = zero
    sv = zero
    cv = zero

    total_active = wp.int32(0)
    min_lr = zero
    max_lr = zero
    have_any = wp.int32(0)

    for c in range(n_chunks):
        members = members + chunk_val_i64[box_idx, c, 0]
        mon_a = mon_a + chunk_val_i64[box_idx, c, 1]
        mon_b = mon_b + chunk_val_i64[box_idx, c, 2]

        val0 = chunk_val_f64[box_idx, c, 0]
        t0 = s0 + val0
        if wp.abs(s0) >= wp.abs(val0):
            c0 = c0 + ((s0 - t0) + val0)
        else:
            c0 = c0 + ((val0 - t0) + s0)
        s0 = t0

        val1 = chunk_val_f64[box_idx, c, 1]
        t1 = s1 + val1
        if wp.abs(s1) >= wp.abs(val1):
            c1 = c1 + ((s1 - t1) + val1)
        else:
            c1 = c1 + ((val1 - t1) + s1)
        s1 = t1

        val_v = chunk_val_f64[box_idx, c, 2]
        tv = sv + val_v
        if wp.abs(sv) >= wp.abs(val_v):
            cv = cv + ((sv - tv) + val_v)
        else:
            cv = cv + ((val_v - tv) + sv)
        sv = tv

        chunk_offsets[box_idx, c] = total_active
        cnt = chunk_counts[box_idx, c]
        if cnt > 0:
            c_min = chunk_min_lr[box_idx, c]
            c_max = chunk_max_lr[box_idx, c]
            if have_any == 0:
                min_lr = c_min
                max_lr = c_max
                have_any = wp.int32(1)
            else:
                if c_min < min_lr:
                    min_lr = c_min
                if c_max > max_lr:
                    max_lr = c_max
            total_active = total_active + cnt

    species_0 = s0 + c0
    species_1 = s1 + c1
    vol_sum = sv + cv

    prev_members = totals_i64[box_idx, 1]
    pass_loss = wp.int64(pass_i32[p_base + wp.int32(2)])
    pass_events = wp.int64(pass_i32[p_base + wp.int32(3)])
    if (
        members != prev_members - pass_loss
        or mon_a != wp.int64(4096)
        or mon_b != wp.int64(4096)
    ):
        pass_i32[p_base + wp.int32(4)] = wp.int32(ERR_CONSERVATION_COUNT)
        pass_i32[p_base + wp.int32(5)] = pass_num
        return

    prev_s0 = totals_f64[box_idx, 0]
    prev_s1 = totals_f64[box_idx, 1]
    prev_vol = totals_f64[box_idx, 2]
    pass_rtol = wp.float64(2e-15)
    if (
        wp.abs(species_0 - prev_s0) > pass_rtol * prev_s0
        or wp.abs(species_1 - prev_s1) > pass_rtol * prev_s1
        or wp.abs(vol_sum - prev_vol) > pass_rtol * prev_vol
    ):
        pass_i32[p_base + wp.int32(4)] = wp.int32(ERR_CONSERVATION_PASS)
        pass_i32[p_base + wp.int32(5)] = pass_num
        return

    cum_rtol = wp.float64(2e-12)
    if (
        wp.abs(species_0 - init_species_0) > cum_rtol * init_species_0
        or wp.abs(species_1 - init_species_1) > cum_rtol * init_species_1
        or wp.abs(vol_sum - init_volume) > cum_rtol * init_volume
    ):
        pass_i32[p_base + wp.int32(4)] = wp.int32(ERR_CONSERVATION_DRIFT)
        pass_i32[p_base + wp.int32(5)] = pass_num
        return

    totals_i64[box_idx, 0] = totals_i64[box_idx, 0] + wp.int64(1)
    totals_i64[box_idx, 1] = members
    totals_i64[box_idx, 2] = totals_i64[box_idx, 2] + pass_events
    totals_i64[box_idx, 3] = totals_i64[box_idx, 3] + pass_loss
    totals_f64[box_idx, 0] = species_0
    totals_f64[box_idx, 1] = species_1
    totals_f64[box_idx, 2] = vol_sum

    # Carry validated post-pass scan/prefix metadata to the next pass in the
    # segment; defer ERR_DEPLETED until a subsequent pass actually executes.
    pass_i32[p_base + wp.int32(0)] = total_active
    pass_i32[p_base + wp.int32(2)] = wp.int32(0)
    pass_i32[p_base + wp.int32(3)] = wp.int32(0)
    if total_active >= wp.int32(2):
        n_pairs = total_active // wp.int32(2)
        n_act_64 = wp.int64(total_active)
        factor_i64 = (n_act_64 * (n_act_64 - wp.int64(1))) // (
            wp.int64(2) * wp.int64(n_pairs)
        )
        pass_i32[p_base + wp.int32(1)] = n_pairs
        pass_f64[box_idx, 0] = wp.float64(factor_i64)
        pass_f64[box_idx, 3] = min_lr
        pass_f64[box_idx, 4] = max_lr - min_lr
    else:
        pass_i32[p_base + wp.int32(1)] = wp.int32(0)
        pass_f64[box_idx, 0] = zero
        pass_f64[box_idx, 3] = zero
        pass_f64[box_idx, 4] = zero


def _estimate_device_bytes(
    n_slots: int,
    max_volume_index: int,
    pool_size: int,
    batch_size: int = 1,
) -> int:
    """Return requested array bytes for a batch, excluding runtime overhead."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    # Per-box live + backup: counts (f64), masses (2*f64), tags/vol_idx (3*i32).
    state_bytes = batch_size * 2 * n_slots * (8 + 16 + 12)
    active_bytes = batch_size * n_slots * 4
    shuffle_bytes = batch_size * (n_slots * 4 + _N_SHUFFLE_CHUNKS * n_slots * 4)
    group_bytes = batch_size * (16 * 4 + 16 * 5 * 8)
    chunk_bytes = batch_size * (
        _N_CHUNKS * (2 * 4 + 2 * 8)
        + _N_CHUNKS * 16 * (4 + 5 * 8)
        + _N_CHUNKS * 3 * (8 + 8)
    )
    # One read-only transport lattice is shared across all boxes in the batch.
    transport_bytes = (max_volume_index + 1) * 5 * 8
    rng_pool_bytes = batch_size * pool_size * 8
    meta_bytes = batch_size * (
        2 * (_RNG_STATE_LEN * 8 + _TOTALS_I64_LEN * 8 + _TOTALS_F64_LEN * 8)
        + _PASS_I32_LEN * 4
        + _PASS_F64_LEN * 8
    )
    return (
        state_bytes
        + active_bytes
        + shuffle_bytes
        + group_bytes
        + chunk_bytes
        + transport_bytes
        + rng_pool_bytes
        + meta_bytes
    )


def _check_vram_budget(device, allocated_bytes: int) -> None:
    """Enforce total device allocation + reserve < min(4 GiB, half free)."""
    free_bytes = int(device.free_memory)
    limit = min(_MAX_VRAM_CAP_BYTES, free_bytes // 2)
    if allocated_bytes + _CUDA_CONTEXT_RESERVE_BYTES >= limit:
        raise MemoryError(
            f"resident allocation ({allocated_bytes} B + reserve) exceeds "
            f"VRAM limit ({limit} B from {free_bytes} B free)"
        )


class _ResidentBatchDeviceState:
    """Device-resident buffers and launch lists for a batch of G2 boxes."""

    def __init__(
        self,
        *,
        counts: NDArray[np.float64],
        masses: NDArray[np.float64],
        vol_idx: NDArray[np.int32],
        tag_a: NDArray[np.int32],
        tag_b: NDArray[np.int32],
        raw_pool: NDArray[np.uint64],
        weight: int,
        h: float,
        max_volume_index: int,
        ceiling: float = _ADMISSION_CEILING,
        optimized: bool,
    ) -> None:
        """Allocate and upload all batched device-resident state once."""
        self._optimized = optimized
        self.device = _device()
        if counts.ndim != 2 or counts.shape[0] <= 0:
            raise ValueError("counts must have shape (batch_size, n_slots)")
        self.batch_size = int(counts.shape[0])
        self.n_slots = int(counts.shape[1])
        if (
            masses.shape != (self.batch_size, self.n_slots, 2)
            or vol_idx.shape != (self.batch_size, self.n_slots)
            or tag_a.shape != (self.batch_size, self.n_slots)
            or tag_b.shape != (self.batch_size, self.n_slots)
            or raw_pool.ndim != 2
            or raw_pool.shape[0] != self.batch_size
            or raw_pool.shape[1] <= 0
        ):
            raise ValueError("inconsistent batched resident array shapes")
        if self.n_slots % _N_CHUNKS != 0:
            raise ValueError("slot count must divide resident chunk count")
        self.chunk_len = self.n_slots // _N_CHUNKS
        self.max_pairs = self.n_slots // 2
        self.max_volume_index = int(max_volume_index)
        self.pool_size = int(raw_pool.shape[1])
        self.weight = int(weight)
        self.h = float(h)
        self.ceiling = float(ceiling)
        self.allocated_bytes = _estimate_device_bytes(
            self.n_slots,
            self.max_volume_index,
            self.pool_size,
            batch_size=self.batch_size,
        )
        _check_vram_budget(self.device, self.allocated_bytes)

        transport_host = _build_lattice_transport(self.max_volume_index)

        # Single upfront upload of batched state, shared lattice and RNG pools.
        self._batch_w: Any = wp.array(
            counts, dtype=wp.float64, device=self.device, copy=True
        )
        self._batch_mass: Any = wp.array(
            masses, dtype=wp.float64, device=self.device, copy=True
        )
        self._batch_vol_idx: Any = wp.array(
            vol_idx, dtype=wp.int32, device=self.device, copy=True
        )
        self._batch_tag_a: Any = wp.array(
            tag_a, dtype=wp.int32, device=self.device, copy=True
        )
        self._batch_tag_b: Any = wp.array(
            tag_b, dtype=wp.int32, device=self.device, copy=True
        )
        self.transport: Any = wp.array(
            transport_host, dtype=wp.float64, device=self.device, copy=True
        )
        self.raw_pool: Any = wp.array(
            raw_pool, dtype=wp.uint64, device=self.device, copy=True
        )

        # Batched scratch arrays allocated once.
        self.active_slots: Any = wp.zeros(
            (self.batch_size, self.n_slots), dtype=wp.int32, device=self.device
        )
        self.swap_j: Any = wp.empty(
            (self.batch_size, self.n_slots), dtype=wp.int32, device=self.device
        )
        self.perm_chunks: Any = wp.empty(
            (self.batch_size, _N_SHUFFLE_CHUNKS, self.n_slots),
            dtype=wp.int32,
            device=self.device,
        )
        self.group_sizes: Any = wp.zeros(
            (self.batch_size, 16), dtype=wp.int32, device=self.device
        )
        self.group_max: Any = wp.zeros(
            (self.batch_size, 16, 5), dtype=wp.float64, device=self.device
        )
        self.chunk_counts: Any = wp.zeros(
            (self.batch_size, _N_CHUNKS), dtype=wp.int32, device=self.device
        )
        self.chunk_offsets: Any = wp.zeros(
            (self.batch_size, _N_CHUNKS), dtype=wp.int32, device=self.device
        )
        self.chunk_min_lr: Any = wp.zeros(
            (self.batch_size, _N_CHUNKS), dtype=wp.float64, device=self.device
        )
        self.chunk_max_lr: Any = wp.zeros(
            (self.batch_size, _N_CHUNKS), dtype=wp.float64, device=self.device
        )
        self.chunk_group_sizes: Any = wp.zeros(
            (self.batch_size, _N_CHUNKS, 16),
            dtype=wp.int32,
            device=self.device,
        )
        self.chunk_group_max: Any = wp.zeros(
            (self.batch_size, _N_CHUNKS * 16, 5),
            dtype=wp.float64,
            device=self.device,
        )
        self.chunk_val_i64: Any = wp.zeros(
            (self.batch_size, _N_CHUNKS, 3), dtype=wp.int64, device=self.device
        )
        self.chunk_val_f64: Any = wp.zeros(
            (self.batch_size, _N_CHUNKS, 3),
            dtype=wp.float64,
            device=self.device,
        )

        init_rng = np.zeros((self.batch_size, _RNG_STATE_LEN), dtype=np.int64)
        init_ti = np.broadcast_to(
            np.array([0, _INIT_MEMBERS, 0, 0], dtype=np.int64),
            (self.batch_size, _TOTALS_I64_LEN),
        ).copy()
        init_tf = np.broadcast_to(
            np.array(
                [_INIT_SPECIES_0, _INIT_SPECIES_1, _INIT_VOLUME],
                dtype=np.float64,
            ),
            (self.batch_size, _TOTALS_F64_LEN),
        ).copy()
        self._batch_rng_state: Any = wp.array(
            init_rng, dtype=wp.int64, device=self.device, copy=True
        )
        self._batch_totals_i64: Any = wp.array(
            init_ti, dtype=wp.int64, device=self.device, copy=True
        )
        self._batch_totals_f64: Any = wp.array(
            init_tf, dtype=wp.float64, device=self.device, copy=True
        )
        self.pass_i32: Any = wp.zeros(
            self.batch_size * _PASS_I32_LEN,
            dtype=wp.int32,
            device=self.device,
        )
        self.pass_f64: Any = wp.zeros(
            (self.batch_size, _PASS_F64_LEN),
            dtype=wp.float64,
            device=self.device,
        )

        # Device-resident rollback backups (D2D copy at segment boundaries).
        self._batch_backup_w: Any = wp.empty_like(self._batch_w)
        self._batch_backup_mass: Any = wp.empty_like(self._batch_mass)
        self._batch_backup_vol_idx: Any = wp.empty_like(self._batch_vol_idx)
        self._batch_backup_tag_a: Any = wp.empty_like(self._batch_tag_a)
        self._batch_backup_tag_b: Any = wp.empty_like(self._batch_tag_b)
        self._batch_backup_rng_state: Any = wp.empty_like(self._batch_rng_state)
        self._batch_backup_totals_i64: Any = wp.empty_like(
            self._batch_totals_i64
        )
        self._batch_backup_totals_f64: Any = wp.empty_like(
            self._batch_totals_f64
        )

        # Expose batched arrays directly on the batch device owner.
        self.w: Any = self._batch_w
        self.mass: Any = self._batch_mass
        self.vol_idx: Any = self._batch_vol_idx
        self.tag_a: Any = self._batch_tag_a
        self.tag_b: Any = self._batch_tag_b
        self.rng_state: Any = self._batch_rng_state
        self.totals_i64: Any = self._batch_totals_i64
        self.totals_f64: Any = self._batch_totals_f64
        self.backup_w: Any = self._batch_backup_w
        self.backup_mass: Any = self._batch_backup_mass
        self.backup_vol_idx: Any = self._batch_backup_vol_idx
        self.backup_tag_a: Any = self._batch_backup_tag_a
        self.backup_tag_b: Any = self._batch_backup_tag_b
        self.backup_rng_state: Any = self._batch_backup_rng_state
        self.backup_totals_i64: Any = self._batch_backup_totals_i64
        self.backup_totals_f64: Any = self._batch_backup_totals_f64

        # Preallocated CPU staging buffers avoid allocations on status/snapshot.
        self._host_pass_i32: Any = wp.empty(
            self.batch_size * _PASS_I32_LEN, dtype=wp.int32, device="cpu"
        )
        self._host_totals_i64: Any = wp.empty(
            (self.batch_size, _TOTALS_I64_LEN), dtype=wp.int64, device="cpu"
        )
        self._host_totals_f64: Any = wp.empty(
            (self.batch_size, _TOTALS_F64_LEN), dtype=wp.float64, device="cpu"
        )
        self._host_rng_state: Any = wp.empty(
            (self.batch_size, _RNG_STATE_LEN), dtype=wp.int64, device="cpu"
        )
        self._host_w: Any = wp.empty(
            (self.batch_size, self.n_slots), dtype=wp.float64, device="cpu"
        )
        self._host_mass: Any = wp.empty(
            (self.batch_size, self.n_slots, 2), dtype=wp.float64, device="cpu"
        )

        # Pre-built launch argument lists avoid per-pass host list churn.
        # The last argument is a scalar sequence number, packed by value
        # at launch. At most 64 passes of 11 launches fit in a window.
        self._stage = 0
        self._scan_inputs = [
            self.chunk_len,
            float(self.weight),
            self.max_volume_index,
            self._batch_w,
            self._batch_mass,
            self._batch_vol_idx,
            self._batch_tag_a,
            self._batch_tag_b,
            self.transport,
            self.chunk_counts,
            self.chunk_min_lr,
            self.chunk_max_lr,
            self._batch_totals_i64,
            self.pass_i32,
            0,
        ]
        self._prefix_inputs = [
            _N_CHUNKS,
            self.chunk_counts,
            self.chunk_offsets,
            self.chunk_min_lr,
            self.chunk_max_lr,
            self._batch_totals_i64,
            self.pass_i32,
            self.pass_f64,
            0,
        ]
        self._compact_inputs = [
            self.chunk_len,
            self._batch_w,
            self._batch_vol_idx,
            self.transport,
            self.chunk_counts,
            self.chunk_offsets,
            self.active_slots,
            self.chunk_group_sizes,
            self.chunk_group_max,
            self.pass_i32,
            self.pass_f64,
            0,
        ]
        self._reduce_groups_inputs = [
            _N_CHUNKS,
            self.chunk_group_sizes,
            self.chunk_group_max,
            self.group_sizes,
            self.group_max,
            self.pass_i32,
            0,
        ]
        self._admit_shuffle_inputs = [
            self._optimized,
            self.swap_j,
            _VOLUME,
            self.h,
            pi,
            self.ceiling,
            self.pool_size,
            self.raw_pool,
            self.active_slots,
            self.group_sizes,
            self.group_max,
            self._batch_rng_state,
            self._batch_totals_i64,
            self.pass_i32,
            self.pass_f64,
            0,
        ]
        self._perm_inputs = [
            self.active_slots,
            self.perm_chunks,
            self.pass_i32,
            0,
        ]
        self._apply_swap_inputs = [
            self.swap_j,
            self.perm_chunks,
            self.pass_i32,
            0,
        ]
        self._collide_inputs = [
            self.max_volume_index,
            _VOLUME,
            self.h,
            pi,
            self._batch_w,
            self._batch_mass,
            self._batch_vol_idx,
            self._batch_tag_a,
            self._batch_tag_b,
            self.transport,
            self.raw_pool,
            self.active_slots,
            self._batch_rng_state,
            self._batch_totals_i64,
            self.pass_i32,
            self.pass_f64,
            0,
        ]
        self._validate_chunks_inputs = [
            self.chunk_len,
            float(self.weight),
            self.max_volume_index,
            _DENSITY,
            _MASS_A,
            _MASS_B,
            self._batch_w,
            self._batch_mass,
            self._batch_vol_idx,
            self._batch_tag_a,
            self._batch_tag_b,
            self.transport,
            self.chunk_counts,
            self.chunk_min_lr,
            self.chunk_max_lr,
            self.chunk_val_i64,
            self.chunk_val_f64,
            self._batch_totals_i64,
            self.pass_i32,
            0,
        ]
        self._finalize_inputs = [
            _N_CHUNKS,
            _INIT_SPECIES_0,
            _INIT_SPECIES_1,
            _INIT_VOLUME,
            self.chunk_counts,
            self.chunk_offsets,
            self.chunk_min_lr,
            self.chunk_max_lr,
            self.chunk_val_i64,
            self.chunk_val_f64,
            self._batch_totals_i64,
            self._batch_totals_f64,
            self.pass_i32,
            self.pass_f64,
            0,
        ]

        self._dim_chunks = (self.batch_size, _N_CHUNKS)
        self._dim_box_serial = (self.batch_size, _BOX_BLOCK_STRIDE)
        self._dim_groups = (self.batch_size, _BOX_BLOCK_STRIDE)
        self._dim_slots = (self.batch_size, self.n_slots)
        self._dim_shuffle_chunks = (
            self.batch_size * _N_SHUFFLE_CHUNKS,
            _BOX_BLOCK_STRIDE,
        )
        self._dim_pairs = (self.batch_size, self.max_pairs)
        self._preflight_ready: bool = False

        # Compile before the first segment, even with an empty Warp cache.
        wp.load_module(sys.modules[__name__], device=self.device)
        self.save_backup()

    def reset_segment_preflight(self) -> None:
        """Require full chunk scan/prefix preflight on the next pass."""
        self._preflight_ready = False

    def save_backup(self) -> None:
        """Snapshot committed live device buffers into device backup buffers."""
        wp.copy(self._batch_backup_w, self._batch_w)
        wp.copy(self._batch_backup_mass, self._batch_mass)
        wp.copy(self._batch_backup_vol_idx, self._batch_vol_idx)
        wp.copy(self._batch_backup_tag_a, self._batch_tag_a)
        wp.copy(self._batch_backup_tag_b, self._batch_tag_b)
        wp.copy(self._batch_backup_rng_state, self._batch_rng_state)
        wp.copy(self._batch_backup_totals_i64, self._batch_totals_i64)
        wp.copy(self._batch_backup_totals_f64, self._batch_totals_f64)
        wp.synchronize_device(self.device)

    def restore_backup(self) -> None:
        """Restore committed device state for all boxes after any error."""
        self.reset_segment_preflight()
        wp.copy(self._batch_w, self._batch_backup_w)
        wp.copy(self._batch_mass, self._batch_backup_mass)
        wp.copy(self._batch_vol_idx, self._batch_backup_vol_idx)
        wp.copy(self._batch_tag_a, self._batch_backup_tag_a)
        wp.copy(self._batch_tag_b, self._batch_backup_tag_b)
        wp.copy(self._batch_rng_state, self._batch_backup_rng_state)
        wp.copy(self._batch_totals_i64, self._batch_backup_totals_i64)
        wp.copy(self._batch_totals_f64, self._batch_backup_totals_f64)
        self.pass_i32.zero_()
        self.pass_f64.zero_()
        # A failed device clear can leave old sequence numbers that match
        # the retry. Verify the reset before allowing stage numbers to repeat.
        wp.copy(self._host_pass_i32, self.pass_i32)
        wp.synchronize_device(self.device)
        if self._host_pass_i32.numpy().any():
            raise RuntimeError("failed to reset resident stage counters")
        self._stage = 0

    def _launch_stage(self, kernel, dim, inputs) -> None:
        """Number attempted launches independently of device progress."""
        self._stage += 1
        inputs[-1] = self._stage
        wp.launch(kernel, dim=dim, inputs=inputs, device=self.device)

    def enqueue_pass(self) -> None:
        """Queue one resident pass, reusing carried exit scan in-segment."""
        if not self._preflight_ready:
            self._launch_stage(
                _scan_chunks_pass,
                dim=self._dim_chunks,
                inputs=self._scan_inputs,
            )
            self._launch_stage(
                _prefix_chunks_pass,
                dim=self._dim_box_serial,
                inputs=self._prefix_inputs,
            )
        self._launch_stage(
            _compact_and_group_chunks,
            dim=self._dim_chunks,
            inputs=self._compact_inputs,
        )
        self._launch_stage(
            _reduce_groups_pass,
            dim=self._dim_groups,
            inputs=self._reduce_groups_inputs,
        )
        self._launch_stage(
            _admit_and_shuffle_pass,
            dim=self._dim_box_serial,
            inputs=self._admit_shuffle_inputs,
        )
        if self._optimized:
            self._launch_stage(
                _init_perm_chunks,
                dim=self._dim_slots,
                inputs=self._perm_inputs,
            )
            self._launch_stage(
                _apply_swap_chunks,
                dim=self._dim_shuffle_chunks,
                inputs=self._apply_swap_inputs,
            )
            self._launch_stage(
                _compose_perm_chunks,
                dim=self._dim_slots,
                inputs=self._perm_inputs,
            )
        self._launch_stage(
            _resident_collide,
            dim=self._dim_pairs,
            inputs=self._collide_inputs,
        )
        self._launch_stage(
            _validate_chunks_conservation,
            dim=self._dim_chunks,
            inputs=self._validate_chunks_inputs,
        )
        self._launch_stage(
            _finalize_pass_conservation,
            dim=self._dim_box_serial,
            inputs=self._finalize_inputs,
        )
        self._preflight_ready = self._optimized

    def sync_and_read_batch_status(
        self,
    ) -> tuple[
        NDArray[np.int32],
        NDArray[np.int32],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.int64],
    ]:
        """Synchronize once at segment end and read compact batched status."""
        wp.copy(self._host_pass_i32, self.pass_i32)
        wp.copy(self._host_totals_i64, self._batch_totals_i64)
        wp.copy(self._host_totals_f64, self._batch_totals_f64)
        wp.copy(self._host_rng_state, self._batch_rng_state)
        wp.synchronize_device(self.device)
        p_i32 = self._host_pass_i32.numpy().reshape(
            self.batch_size, _PASS_I32_LEN
        )
        codes = p_i32[:, _PI_STATUS].copy()
        failed_passes = p_i32[:, _PI_FAILED_PASS].copy()
        t_i64 = self._host_totals_i64.numpy().copy()
        # Check the last launch too, even if no later kernel ran. Preserve
        # the original numerical failure when a box already reported one.
        last = p_i32[:, _PI_STAGE + self._stage % 2]
        missing = (codes == 0) & (last != self._stage)
        codes[missing] = ERR_MISSING_STAGE
        failed_passes[missing] = t_i64[missing, 0] + 1
        t_f64 = self._host_totals_f64.numpy().copy()
        r_i64 = self._host_rng_state.numpy().copy()
        return codes, failed_passes, t_i64, t_f64, r_i64

    def read_snapshot_arrays(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Borrow staging views until the next snapshot. Copy each row."""
        wp.copy(self._host_w, self._batch_w)
        wp.copy(self._host_mass, self._batch_mass)
        wp.synchronize_device(self.device)
        return (
            self._host_w.numpy(),
            self._host_mass.numpy(),
        )


class _ResidentDeviceState(_ResidentBatchDeviceState):
    """Single-box view over the shared batched resident device state."""

    def __init__(
        self,
        *,
        counts: NDArray[np.float64],
        masses: NDArray[np.float64],
        vol_idx: NDArray[np.int32],
        tag_a: NDArray[np.int32],
        tag_b: NDArray[np.int32],
        raw_pool: NDArray[np.uint64],
        weight: int,
        h: float,
        max_volume_index: int,
        ceiling: float = _ADMISSION_CEILING,
        optimized: bool,
    ) -> None:
        """Allocate and upload a single-box resident state (batch_size=1)."""
        super().__init__(
            counts=np.ascontiguousarray(counts)[np.newaxis, :],
            masses=np.ascontiguousarray(masses)[np.newaxis, :, :],
            vol_idx=np.ascontiguousarray(vol_idx)[np.newaxis, :],
            tag_a=np.ascontiguousarray(tag_a)[np.newaxis, :],
            tag_b=np.ascontiguousarray(tag_b)[np.newaxis, :],
            raw_pool=np.ascontiguousarray(raw_pool)[np.newaxis, :],
            weight=weight,
            h=h,
            max_volume_index=max_volume_index,
            ceiling=ceiling,
            optimized=optimized,
        )
        # Preserve single-box 1D/2D zero-copy views for existing callers/tests.
        # The kernel input lists retain the original batched arrays.
        self.raw_pool = self.raw_pool.reshape((self.pool_size,))
        self.active_slots = self.active_slots.reshape((self.n_slots,))
        self.pass_f64 = self.pass_f64.reshape((_PASS_F64_LEN,))
        self.w = self._batch_w.reshape((self.n_slots,))
        self.mass = self._batch_mass.reshape((self.n_slots, 2))
        self.vol_idx = self._batch_vol_idx.reshape((self.n_slots,))
        self.tag_a = self._batch_tag_a.reshape((self.n_slots,))
        self.tag_b = self._batch_tag_b.reshape((self.n_slots,))
        self.rng_state = self._batch_rng_state.reshape((_RNG_STATE_LEN,))
        self.totals_i64 = self._batch_totals_i64.reshape((_TOTALS_I64_LEN,))
        self.totals_f64 = self._batch_totals_f64.reshape((_TOTALS_F64_LEN,))
        self.backup_w = self._batch_backup_w.reshape((self.n_slots,))
        self.backup_mass = self._batch_backup_mass.reshape((self.n_slots, 2))
        self.backup_vol_idx = self._batch_backup_vol_idx.reshape(
            (self.n_slots,)
        )
        self.backup_tag_a = self._batch_backup_tag_a.reshape((self.n_slots,))
        self.backup_tag_b = self._batch_backup_tag_b.reshape((self.n_slots,))
        self.backup_rng_state = self._batch_backup_rng_state.reshape(
            (_RNG_STATE_LEN,)
        )
        self.backup_totals_i64 = self._batch_backup_totals_i64.reshape(
            (_TOTALS_I64_LEN,)
        )
        self.backup_totals_f64 = self._batch_backup_totals_f64.reshape(
            (_TOTALS_F64_LEN,)
        )

    def sync_and_read_status(
        self,
    ) -> tuple[
        int,
        int,
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.int64],
    ]:
        """Synchronize once at segment end and read single-box status."""
        codes, failed_passes, t_i64, t_f64, r_i64 = (
            self.sync_and_read_batch_status()
        )
        return (
            int(codes[0]),
            int(failed_passes[0]),
            t_i64[0].copy(),
            t_f64[0].copy(),
            r_i64[0].copy(),
        )
