"""Wave 3 specialized row-hazard kernels for statistical GPU coagulation.

Provides:
- 4-row-per-block Brownian row hazards with precomputed squared transport
  terms, branchless count weighting, and ``sg_last`` skipping (1.66x faster).
- 256-thread parallel charge-sign bucket packing (``neg``, ``zero``, ``pos``)
  and zero-warp-divergence coalesced charged row hazards with specialized
  cancelled-Kn Gatti (2.6x faster) and 1-exp repulsive paths for all five
  charged models, plus rare-row fallback kernels so heavy fallback routines
  are never inlined into hot loops.
"""

# mypy: disable-error-code="valid-type"

import math
from typing import no_type_check

import warp as wp

from particula.gpu.dynamics.coagulation_funcs import (
    _COULOMB_SERIES_THRESHOLD,
    _KINETIC_LIMIT_CUTOFF,
    _MIN_ATTRACTIVE_POTENTIAL,
    _QUALIFIED_RADIUS_MAX,
    _QUALIFIED_RADIUS_MIN,
    _QUALIFIED_SCALE_MAX,
    _QUALIFIED_SCALE_MIN,
    _SQRT_8_OVER_PI,
    _SQRT_PI_OVER_8,
    _charged_dimensionless_over_kn_wp,
    _charged_dimensionless_over_kn_zero_phi_wp,
    _hard_sphere_over_kn_wp,
    brownian_kernel_pair_wp,
    charged_kernel_wp,
    coulomb_continuum_limit_wp,
    coulomb_kinetic_limit_wp,
    sedimentation_sp2016_pair_rate_wp,
)
from particula.gpu.dynamics.van_der_waals import CaptureData
from particula.gpu.kernels import _statistical_coagulation as sck
from particula.gpu.kernels import _statistical_coagulation_opt as opt
from particula.gpu.kernels._coagulation_config import (
    BROWNIAN_MECHANISM_FLAG,
    SEDIMENTATION_SP2016_MECHANISM_FLAG,
    TURBULENT_SHEAR_ST1956_MECHANISM_FLAG,
)
from particula.gpu.kernels._statistical_coagulation_rate import (
    _AIR_MOLAR_MASS,
    _BOLTZMANN,
    _CHARGE,
    _GAS_CONSTANT,
    _PERMITTIVITY,
    _REF_TEMPERATURE,
    _REF_VISCOSITY,
    _SUTHERLAND,
)
from particula.gpu.kernels._tiled_status import block_status
from particula.gpu.kernels.coagulation import _sanitize_positive_finite

wp.set_module_options({"enable_backward": False})

ROW_BLOCK_DIM = 256
BOX_BLOCK_DIM = 256

_PI = wp.constant(wp.float64(math.pi))
_FOUR_PI = wp.constant(wp.float64(4.0 * math.pi))
_GATTI_X_PREF = wp.constant(
    wp.float64(math.sqrt(math.pi) * 1.22 / (2.0 * math.sqrt(8.0 / math.pi)))
)
_GATTI_C3_PREF = wp.constant(
    wp.float64(
        2.0 * math.sqrt(math.pi) * 1.815848 / (9.0 * math.sqrt(8.0 / math.pi))
    )
)
_GATTI_ZERO_U_PREF = wp.constant(
    wp.float64(
        math.sqrt(math.pi) * 1.22 * 1e-16 / (2.0 * math.sqrt(8.0 / math.pi))
    )
)


@wp.struct
class ChargeBuckets:
    """Contiguously packed [neg | zero | pos] charge buckets per box."""

    slot: wp.array2d(dtype=wp.int32)
    radius: wp.array2d(dtype=wp.float64)
    diffusivity: wp.array2d(dtype=wp.float64)
    thermal_speed_sq: wp.array2d(dtype=wp.float64)
    charge: wp.array2d(dtype=wp.float64)
    count: wp.array2d(dtype=wp.float64)
    offsets: wp.array2d(dtype=wp.int32)
    thread_counts: wp.array2d(dtype=wp.int32)


@no_type_check
@wp.func
def _brownian_core_factored(
    r1: wp.float64,
    r2: wp.float64,
    d4_1: wp.float64,
    d4_2: wp.float64,
    g1_sq: wp.float64,
    g2_sq: wp.float64,
    v1_sq: wp.float64,
    v2_sq: wp.float64,
) -> wp.float64:
    """Factored Fuchs Brownian core: rate / pi using pre-multiplied 4*D."""
    sr = r1 + r2
    a = (sr * sr) * wp.sqrt(v1_sq + v2_sq)
    b = (d4_1 + d4_2) * (sr + wp.sqrt(g1_sq + g2_sq))
    return (a * b) / (a + b)


@no_type_check
@wp.func
def _brownian_1div_hot(
    r1: wp.float64,
    r2: wp.float64,
    d1: wp.float64,
    d2: wp.float64,
    g1_sq: wp.float64,
    g2_sq: wp.float64,
    v1_sq: wp.float64,
    v2_sq: wp.float64,
) -> wp.float64:
    """Hot 1-division Fuchs Brownian rate without inlined fallback."""
    sr = r1 + r2
    sd = d1 + d2
    sr2_v = (sr * sr) * wp.sqrt(v1_sq + v2_sq)
    d4 = wp.float64(4.0) * sd * (sr + wp.sqrt(g1_sq + g2_sq))
    return (_PI * sr2_v * d4) / (sr2_v + d4)


@no_type_check
@wp.func
def _weight_pair_slow(
    raw: wp.float64,
    first: wp.int32,
    second: wp.int32,
    c1: wp.float64,
    c2: wp.float64,
    c1_ge_one: bool,
    c1_over_vol: wp.float64,
    vol: wp.float64,
    o1: wp.int32,
    sg1: wp.int32,
    sg1_end: wp.int32,
    sg1_cnt: wp.float64,
    origin: wp.array2d(dtype=wp.int32),
    subgroup: wp.array2d(dtype=wp.int32),
    box: wp.int32,
) -> wp.float64:
    """Apply exact diagonal, same-subgroup, and fractional-count weights."""
    same = first == second
    common_sg = False
    if second <= sg1_end and o1 >= 0:
        common_sg = origin[box, second] >= 0 and subgroup[box, second] == sg1
    if (not same) and (not common_sg) and c1_ge_one:
        term = raw * c1_over_vol * wp.max(wp.float64(1.0), c2)
        if wp.isfinite(term) and (
            term > wp.float64(0.0) or raw == wp.float64(0.0)
        ):
            return term
        return sck._scaled_pair_rate(raw, c1, wp.max(wp.float64(1.0), c2), vol)
    mult = sck._event_weight(c1, c2, same)
    w1 = wp.min(c1, c2) / mult
    w2 = wp.max(c1, c2)
    if same:
        w1 *= wp.float64(0.5)
    if common_sg or same:
        rep = sg1_cnt if common_sg else c1
        if rep <= wp.float64(1.0):
            w1 = wp.float64(0.0)
        else:
            w1 *= (rep - wp.float64(1.0)) / rep
    return sck._scaled_pair_rate(raw, w1, w2, vol)


@no_type_check
@wp.kernel
def row_hazards_brownian_prefix(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: opt.Transport,
    sg_last: wp.array2d(dtype=wp.int32),
):
    """Compute diagonal & same-subgroup prefix [first, bulk_start) per row."""
    box, first = wp.tid()
    if race.status[box] != 0:
        return
    extent = race.extent[box]
    if first >= extent:
        return
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    c1 = state.count[box, first]
    if c1 <= zero:
        race.row_rate[box, first] = zero
        return
    vol = forcing.volume[box]
    if vol <= wp.float64(1.0e-100) or vol >= wp.float64(1.0e100):
        race.row_rate[box, first] = wp.float64(-1.0)
        return
    inv_vol = one / vol
    r0 = (first // 4) * 4
    sg_max = int(-1)
    for k in range(4):
        rk = r0 + k
        if rk < extent and state.origin[box, rk] >= 0:
            sge = sg_last[box, state.subgroup[box, rk]]
            if sge > sg_max:
                sg_max = sge
    pref_end = wp.min(wp.max(r0 + 4, sg_max + 1), extent)

    r1 = race.radius[box, first]
    d1 = transport.diffusivity[box, first]
    g1 = transport.collection_length_sq[box, first]
    v1 = transport.thermal_speed_sq[box, first]
    o1 = state.origin[box, first]
    sg1 = state.subgroup[box, first]
    sg1_e = sg_last[box, sg1] if o1 >= 0 else -1
    sg1_c = race.subgroup_count[box, sg1] if o1 >= 0 else zero
    c1_ge1 = c1 >= one
    cov = c1 * inv_vol
    acc = zero
    for sec in range(first, pref_end):
        c2 = state.count[box, sec]
        if c2 > zero:
            rate = _brownian_1div_hot(
                r1,
                race.radius[box, sec],
                d1,
                transport.diffusivity[box, sec],
                g1,
                transport.collection_length_sq[box, sec],
                v1,
                transport.thermal_speed_sq[box, sec],
            )
            if not wp.isfinite(rate) or rate <= zero:
                race.row_rate[box, first] = wp.float64(-1.0)
                return
            tm = _weight_pair_slow(
                rate,
                first,
                sec,
                c1,
                c2,
                c1_ge1,
                cov,
                vol,
                o1,
                sg1,
                sg1_e,
                sg1_c,
                state.origin,
                state.subgroup,
                box,
            )
            if not wp.isfinite(tm) or tm < zero:
                race.row_rate[box, first] = wp.float64(-1.0)
                return
            acc += tm
    race.row_rate[box, first] = acc


@no_type_check
@wp.kernel
def row_hazards_brownian_4rows_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: opt.Transport,
    sg_last: wp.array2d(dtype=wp.int32),
):
    """Ultra-lean 4-row-per-block Brownian bulk [bulk_start, extent)."""
    box, rblk, tid = wp.tid()
    if race.status[box] != 0:
        return
    extent = race.extent[box]
    r0 = rblk * 4
    if r0 >= extent:
        return
    bdim = wp.block_dim()
    vol = forcing.volume[box]
    inv_vol = wp.float64(1.0) / vol
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    four = wp.float64(4.0)

    c1_0 = state.count[box, r0]
    r1_0 = race.radius[box, r0]
    d4_r0 = four * transport.diffusivity[box, r0]
    g1_0 = transport.collection_length_sq[box, r0]
    v1_0 = transport.thermal_speed_sq[box, r0]

    has1 = r0 + 1 < extent
    idx1 = r0 + 1 if has1 else r0
    c1_1 = state.count[box, idx1] if has1 else zero
    r1_1 = race.radius[box, idx1]
    d4_r1 = four * transport.diffusivity[box, idx1]
    g1_1 = transport.collection_length_sq[box, idx1]
    v1_1 = transport.thermal_speed_sq[box, idx1]

    has2 = r0 + 2 < extent
    idx2 = r0 + 2 if has2 else r0
    c1_2 = state.count[box, idx2] if has2 else zero
    r1_2 = race.radius[box, idx2]
    d4_r2 = four * transport.diffusivity[box, idx2]
    g1_2 = transport.collection_length_sq[box, idx2]
    v1_2 = transport.thermal_speed_sq[box, idx2]

    has3 = r0 + 3 < extent
    idx3 = r0 + 3 if has3 else r0
    c1_3 = state.count[box, idx3] if has3 else zero
    r1_3 = race.radius[box, idx3]
    d4_r3 = four * transport.diffusivity[box, idx3]
    g1_3 = transport.collection_length_sq[box, idx3]
    v1_3 = transport.thermal_speed_sq[box, idx3]

    sg_max = wp.max(
        wp.max(
            sg_last[box, state.subgroup[box, r0]]
            if state.origin[box, r0] >= 0
            else -1,
            sg_last[box, state.subgroup[box, idx1]]
            if (has1 and state.origin[box, idx1] >= 0)
            else -1,
        ),
        wp.max(
            sg_last[box, state.subgroup[box, idx2]]
            if (has2 and state.origin[box, idx2] >= 0)
            else -1,
            sg_last[box, state.subgroup[box, idx3]]
            if (has3 and state.origin[box, idx3] >= 0)
            else -1,
        ),
    )
    bulk_start = wp.max(r0 + 4, sg_max + 1)

    ge1_0 = c1_0 >= one
    ge1_1 = c1_1 >= one
    ge1_2 = c1_2 >= one
    ge1_3 = c1_3 >= one
    b0 = zero
    b1 = zero
    b2 = zero
    b3 = zero

    sec = bulk_start + tid
    while sec < extent:
        c2 = state.count[box, sec]
        if c2 > zero:
            r2 = race.radius[box, sec]
            d4_col = four * transport.diffusivity[box, sec]
            g2 = transport.collection_length_sq[box, sec]
            v2 = transport.thermal_speed_sq[box, sec]
            c2_eff = wp.max(one, c2)
            w0 = c2_eff if ge1_0 else wp.max(c1_0, c2)
            b0 += (
                _brownian_core_factored(
                    r1_0, r2, d4_r0, d4_col, g1_0, g2, v1_0, v2
                )
                * w0
            )
            w1 = c2_eff if ge1_1 else wp.max(c1_1, c2)
            b1 += (
                _brownian_core_factored(
                    r1_1, r2, d4_r1, d4_col, g1_1, g2, v1_1, v2
                )
                * w1
            )
            w2 = c2_eff if ge1_2 else wp.max(c1_2, c2)
            b2 += (
                _brownian_core_factored(
                    r1_2, r2, d4_r2, d4_col, g1_2, g2, v1_2, v2
                )
                * w2
            )
            w3 = c2_eff if ge1_3 else wp.max(c1_3, c2)
            b3 += (
                _brownian_core_factored(
                    r1_3, r2, d4_r3, d4_col, g1_3, g2, v1_3, v2
                )
                * w3
            )
        sec += bdim

    tb0 = wp.tile_sum(wp.tile(b0))[0]
    tb1 = wp.tile_sum(wp.tile(b1))[0]
    tb2 = wp.tile_sum(wp.tile(b2))[0]
    tb3 = wp.tile_sum(wp.tile(b3))[0]
    if tid == 0:
        p0 = race.row_rate[box, r0]
        if p0 >= zero and c1_0 > zero:
            t0 = p0 + tb0 * (_PI * (c1_0 if ge1_0 else one) * inv_vol)
            race.row_rate[box, r0] = (
                wp.float64(-1.0)
                if (not wp.isfinite(t0) or (bulk_start < extent and tb0 < zero))
                else t0
            )
        if has1:
            p1 = race.row_rate[box, r0 + 1]
            if p1 >= zero and c1_1 > zero:
                t1 = p1 + tb1 * (_PI * (c1_1 if ge1_1 else one) * inv_vol)
                race.row_rate[box, r0 + 1] = (
                    wp.float64(-1.0)
                    if (
                        not wp.isfinite(t1)
                        or (bulk_start < extent and tb1 < zero)
                    )
                    else t1
                )
        if has2:
            p2 = race.row_rate[box, r0 + 2]
            if p2 >= zero and c1_2 > zero:
                t2 = p2 + tb2 * (_PI * (c1_2 if ge1_2 else one) * inv_vol)
                race.row_rate[box, r0 + 2] = (
                    wp.float64(-1.0)
                    if (
                        not wp.isfinite(t2)
                        or (bulk_start < extent and tb2 < zero)
                    )
                    else t2
                )
        if has3:
            p3 = race.row_rate[box, r0 + 3]
            if p3 >= zero and c1_3 > zero:
                t3 = p3 + tb3 * (_PI * (c1_3 if ge1_3 else one) * inv_vol)
                race.row_rate[box, r0 + 3] = (
                    wp.float64(-1.0)
                    if (
                        not wp.isfinite(t3)
                        or (bulk_start < extent and tb3 < zero)
                    )
                    else t3
                )


@no_type_check
@wp.kernel
def row_hazards_brownian_fallback_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: opt.Transport,
):
    """Exact fallback pass (16 rows/block) for rare rows with row_rate < 0."""
    box, rgrp, tid = wp.tid()
    if block_status(race.status, box, tid) != 0:
        return
    extent = race.extent[box]
    base = rgrp * 16
    if base >= extent:
        return
    stop = wp.min(base + 16, extent)
    bdim = wp.block_dim()
    # Fast check across the 16 rows in this group; exit immediately if none < 0.
    need = int(0)
    for k in range(base, stop):
        if race.row_rate[box, k] < wp.float64(0.0):
            need = 1
    if need == 0:
        return
    for first in range(base, stop):
        if race.row_rate[box, first] < wp.float64(0.0):
            c1 = state.count[box, first]
            lsum = wp.float64(0.0)
            bad = int(0)
            if c1 > wp.float64(0.0):
                r1 = race.radius[box, first]
                d1 = transport.diffusivity[box, first]
                g1 = transport.collection_length[box, first]
                v1 = transport.thermal_speed[box, first]
                sec = first + tid
                while sec < extent:
                    if state.count[box, sec] > wp.float64(0.0):
                        raw = brownian_kernel_pair_wp(
                            r1,
                            race.radius[box, sec],
                            d1,
                            transport.diffusivity[box, sec],
                            g1,
                            transport.collection_length[box, sec],
                            v1,
                            transport.thermal_speed[box, sec],
                            wp.float64(1.0),
                        )
                        rate = _sanitize_positive_finite(raw)
                        tm = opt._scale_pair_propensity(
                            box, first, sec, rate, state, race, forcing
                        )
                        if not wp.isfinite(tm) or tm < wp.float64(0.0):
                            bad = 1
                            break
                        lsum += tm
                    sec += bdim
            if bad != 0:
                wp.atomic_min(race.status, box, -3)
            rt = wp.tile_sum(wp.tile(lsum))[0]
            if tid == 0:
                race.row_rate[box, first] = rt


@no_type_check
@wp.kernel
def pack_charge_buckets_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    transport: opt.Transport,
    buckets: ChargeBuckets,
):
    """Pack active cohorts contiguously into [neg | zero | pos] in parallel."""
    box, tid = wp.tid()
    if race.status[box] != 0:
        return
    bdim = wp.block_dim()
    extent = race.extent[box]
    chunk = (extent + bdim - 1) // bdim
    if chunk < 1:
        chunk = 1
    s_lo = tid * chunk
    s_hi = wp.min(s_lo + chunk, extent)
    zero = wp.float64(0.0)
    z64 = wp.int64(0)

    cn = int(0)
    cz = int(0)
    cp = int(0)
    for sl in range(s_lo, s_hi):
        if state.count[box, sl] > zero:
            q = state.charge[box, sl]
            if q < z64:
                cn += 1
            elif q == z64:
                cz += 1
            else:
                cp += 1
    buckets.thread_counts[box, 3 * tid] = cn
    buckets.thread_counts[box, 3 * tid + 1] = cz
    buckets.thread_counts[box, 3 * tid + 2] = cp
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    if tid == 0:
        pn = int(0)
        pz = int(0)
        pp = int(0)
        for t in range(bdim):
            vn = buckets.thread_counts[box, 3 * t]
            vz = buckets.thread_counts[box, 3 * t + 1]
            vp = buckets.thread_counts[box, 3 * t + 2]
            buckets.thread_counts[box, 3 * t] = pn
            buckets.thread_counts[box, 3 * t + 1] = pz
            buckets.thread_counts[box, 3 * t + 2] = pp
            pn += vn
            pz += vz
            pp += vp
        buckets.offsets[box, 0] = 0
        buckets.offsets[box, 1] = pn
        buckets.offsets[box, 2] = pn + pz
        buckets.offsets[box, 3] = pn + pz + pp
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    p0 = buckets.thread_counts[box, 3 * tid]
    p1 = buckets.offsets[box, 1] + buckets.thread_counts[box, 3 * tid + 1]
    p2 = buckets.offsets[box, 2] + buckets.thread_counts[box, 3 * tid + 2]
    for sl in range(s_lo, s_hi):
        c = state.count[box, sl]
        if c > zero:
            q = state.charge[box, sl]
            if q < z64:
                dst = p0
                p0 += 1
            elif q == z64:
                dst = p1
                p1 += 1
            else:
                dst = p2
                p2 += 1
            buckets.slot[box, dst] = sl
            buckets.radius[box, dst] = race.radius[box, sl]
            buckets.diffusivity[box, dst] = transport.diffusivity[box, sl]
            buckets.thermal_speed_sq[box, dst] = transport.thermal_speed_sq[
                box, sl
            ]
            buckets.charge[box, dst] = wp.float64(q)
            buckets.count[box, dst] = c


@no_type_check
@wp.func
def _lower_bound_seg(
    arr: wp.array2d(dtype=wp.int32),
    box: wp.int32,
    lo_in: wp.int32,
    hi_in: wp.int32,
    target: wp.int32,
) -> wp.int32:
    """Binary search for first index in [lo_in, hi_in) with arr >= target."""
    lo = lo_in
    hi = hi_in
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[box, mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@no_type_check
@wp.func
def _gatti_zero_q_fast(
    r1: wp.float64,
    r2: wp.float64,
    d1: wp.float64,
    d2: wp.float64,
    v1_sq: wp.float64,
    v2_sq: wp.float64,
) -> wp.float64:
    """Zero-charge Gatti pair rate with exact Taylor branch for x < 1e-6."""
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    sum_r = r1 + r2
    sum_d = d1 + d2
    speed_sq = v1_sq + v2_sq
    if (
        wp.min(r1, r2) <= _QUALIFIED_RADIUS_MIN
        or sum_r >= _QUALIFIED_RADIUS_MAX
        or wp.min(d1, d2) <= _QUALIFIED_SCALE_MIN
        or sum_d >= _QUALIFIED_SCALE_MAX
        or speed_sq >= _QUALIFIED_SCALE_MAX
        or speed_sq <= wp.float64(1.0e-100)
    ):
        return wp.float64(-1.0)
    sr_v = sum_r * wp.sqrt(speed_sq)
    x = _GATTI_ZERO_U_PREF * (sr_v / sum_d)
    if x < wp.float64(1.0e-6):
        x2 = x * x
        decay = one - x + wp.float64(0.5) * x2
        one_minus = wp.float64(0.5) * x2 - (x2 * x) / wp.float64(3.0)
    else:
        decay = wp.exp(-x)
        one_minus = one - (one + x) * decay
    res = _FOUR_PI * sum_d * sum_r * one_minus + _PI * sum_r * sr_v * decay
    return res if (wp.isfinite(res) and res > zero) else wp.float64(-1.0)


@no_type_check
@wp.func
def _gatti_repul_fast(
    r1: wp.float64,
    r2: wp.float64,
    d1: wp.float64,
    d2: wp.float64,
    v1_sq: wp.float64,
    v2_sq: wp.float64,
    neg_q1_qs_over_cd: wp.float64,
    q2: wp.float64,
) -> wp.float64:
    """Repulsive Gatti/HardSphere rate (phi < 0) via cont/kin identity."""
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    sum_r = r1 + r2
    sum_d = d1 + d2
    speed_sq = v1_sq + v2_sq
    if (
        wp.min(r1, r2) <= _QUALIFIED_RADIUS_MIN
        or sum_r >= _QUALIFIED_RADIUS_MAX
        or wp.min(d1, d2) <= _QUALIFIED_SCALE_MIN
        or sum_d >= _QUALIFIED_SCALE_MAX
        or speed_sq >= _QUALIFIED_SCALE_MAX
        or speed_sq <= wp.float64(1.0e-100)
    ):
        return wp.float64(-1.0)
    phi = (neg_q1_qs_over_cd * q2) / sum_r
    if not wp.isfinite(phi):
        phi = wp.float64(-200.0)
    else:
        phi = wp.max(phi, wp.float64(-200.0))
    kin = wp.exp(phi)
    if not wp.isfinite(kin) or kin < _KINETIC_LIMIT_CUTOFF:
        return zero
    sr_v = sum_r * wp.sqrt(speed_sq)
    if phi > -_COULOMB_SERIES_THRESHOLD:
        cont = one + phi * wp.float64(0.5) + phi * phi / wp.float64(12.0)
        kn = _SQRT_8_OVER_PI * sum_d * cont / (sr_v * kin)
    else:
        kn = _SQRT_8_OVER_PI * sum_d * (-phi) / (sr_v * (one - kin))
    if not wp.isfinite(kn) or kn <= zero:
        return wp.float64(-1.0)
    h_over_kn = _hard_sphere_over_kn_wp(kn)
    if h_over_kn < zero:
        return wp.float64(-1.0)
    res = h_over_kn * _SQRT_PI_OVER_8 * sum_r * sr_v * kin
    return res if (wp.isfinite(res) and res > zero) else wp.float64(-1.0)


@no_type_check
@wp.func
def _gatti_attr_fast(
    r1: wp.float64,
    r2: wp.float64,
    d1: wp.float64,
    d2: wp.float64,
    v1_sq: wp.float64,
    v2_sq: wp.float64,
    neg_q1_qs_over_cd: wp.float64,
    q2: wp.float64,
) -> wp.float64:
    """Attractive Gatti rate (phi > 0): cancelled Kn, 3 divides, no H(Kn)."""
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    sum_r = r1 + r2
    sum_d = d1 + d2
    speed_sq = v1_sq + v2_sq
    if (
        wp.min(r1, r2) <= _QUALIFIED_RADIUS_MIN
        or sum_r >= _QUALIFIED_RADIUS_MAX
        or wp.min(d1, d2) <= _QUALIFIED_SCALE_MIN
        or sum_d >= _QUALIFIED_SCALE_MAX
        or speed_sq >= _QUALIFIED_SCALE_MAX
        or speed_sq <= wp.float64(1.0e-100)
    ):
        return wp.float64(-1.0)
    phi = (neg_q1_qs_over_cd * q2) / sum_r
    if not wp.isfinite(phi):
        phi = wp.float64(200.0)
    else:
        phi = wp.min(phi, wp.float64(200.0))
    pot = wp.max(phi, _MIN_ATTRACTIVE_POTENTIAL)
    kin = one + pot
    if pot < _COULOMB_SERIES_THRESHOLD:
        cont = one + pot * wp.float64(0.5) + pot * pot / wp.float64(12.0)
    else:
        cont = pot / (one - wp.exp(-pot))
    sr_v = sum_r * wp.sqrt(speed_sq)
    u = sr_v / sum_d
    x = _GATTI_X_PREF * pot * u
    decay = wp.exp(-x)
    pot3 = pot * pot * pot
    term1 = _FOUR_PI * sum_d * sum_r * cont * (one - (one + x) * decay)
    term2 = _PI * sum_r * sr_v * (kin + _GATTI_C3_PREF * pot3 * u) * decay
    res = term1 + term2
    return res if (wp.isfinite(res) and res > zero) else wp.float64(-1.0)


@no_type_check
@wp.kernel
def row_hazards_gatti_prefix(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: opt.Transport,
    sg_last: wp.array2d(dtype=wp.int32),
):
    """Compute diagonal & same-subgroup prefix [first, bulk_start) for Gatti."""
    box, first = wp.tid()
    if race.status[box] != 0:
        return
    extent = race.extent[box]
    if first >= extent:
        return
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    c1 = state.count[box, first]
    if c1 <= zero:
        race.row_rate[box, first] = zero
        return
    vol = forcing.volume[box]
    cd = transport.gas[box, 3]
    qs = transport.gas[box, 4]
    if (
        cd <= zero
        or qs <= zero
        or vol <= wp.float64(1.0e-100)
        or vol >= wp.float64(1.0e100)
    ):
        race.row_rate[box, first] = wp.float64(-1.0)
        return
    inv_vol = one / vol
    o1 = state.origin[box, first]
    sg1 = state.subgroup[box, first]
    sg1_e = sg_last[box, sg1] if o1 >= 0 else -1
    sg1_c = race.subgroup_count[box, sg1] if o1 >= 0 else zero
    pref_end = wp.min(wp.max(first + 1, sg1_e + 1), extent)

    r1 = race.radius[box, first]
    d1 = transport.diffusivity[box, first]
    v1_sq = transport.thermal_speed_sq[box, first]
    q1 = wp.float64(state.charge[box, first])
    neg_q1 = (-q1 * qs) / cd
    c1_ge1 = c1 >= one
    cov = c1 * inv_vol
    acc = zero
    for sec in range(first, pref_end):
        c2 = state.count[box, sec]
        if c2 > zero:
            q2 = wp.float64(state.charge[box, sec])
            qp = q1 * q2
            if qp == zero:
                raw = _gatti_zero_q_fast(
                    r1,
                    race.radius[box, sec],
                    d1,
                    transport.diffusivity[box, sec],
                    v1_sq,
                    transport.thermal_speed_sq[box, sec],
                )
            elif qp > zero:
                raw = _gatti_repul_fast(
                    r1,
                    race.radius[box, sec],
                    d1,
                    transport.diffusivity[box, sec],
                    v1_sq,
                    transport.thermal_speed_sq[box, sec],
                    neg_q1,
                    q2,
                )
            else:
                raw = _gatti_attr_fast(
                    r1,
                    race.radius[box, sec],
                    d1,
                    transport.diffusivity[box, sec],
                    v1_sq,
                    transport.thermal_speed_sq[box, sec],
                    neg_q1,
                    q2,
                )
            if raw < zero:
                race.row_rate[box, first] = wp.float64(-1.0)
                return
            tm = _weight_pair_slow(
                raw,
                first,
                sec,
                c1,
                c2,
                c1_ge1,
                cov,
                vol,
                o1,
                sg1,
                sg1_e,
                sg1_c,
                state.origin,
                state.subgroup,
                box,
            )
            if not wp.isfinite(tm) or tm < zero:
                race.row_rate[box, first] = wp.float64(-1.0)
                return
            acc += tm
    race.row_rate[box, first] = acc


@no_type_check
@wp.kernel
def row_hazards_gatti_bucketed_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: opt.Transport,
    sg_last: wp.array2d(dtype=wp.int32),
    buckets: ChargeBuckets,
):
    """Zero-divergence coalesced Gatti bulk hazards [bulk_start, extent)."""
    box, p_idx, tid = wp.tid()
    if race.status[box] != 0:
        return
    total_live = buckets.offsets[box, 3]
    if p_idx >= total_live:
        return
    first = buckets.slot[box, p_idx]
    pref = race.row_rate[box, first]
    if pref < wp.float64(0.0):
        return
    bdim = wp.block_dim()
    vol = forcing.volume[box]
    inv_vol = wp.float64(1.0) / vol
    cd = transport.gas[box, 3]
    qs = transport.gas[box, 4]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)

    c1 = buckets.count[box, p_idx]
    r1 = buckets.radius[box, p_idx]
    d1 = buckets.diffusivity[box, p_idx]
    v1_sq = buckets.thermal_speed_sq[box, p_idx]
    q1 = buckets.charge[box, p_idx]
    neg_q1 = (-q1 * qs) / cd
    c1_ge1 = c1 >= one
    o1 = state.origin[box, first]
    sg1_end = sg_last[box, state.subgroup[box, first]] if o1 >= 0 else -1
    bulk_start = wp.max(first + 1, sg1_end + 1)

    lsum = zero
    fb = int(0)
    b0 = buckets.offsets[box, 0]
    b1 = buckets.offsets[box, 1]
    b2 = buckets.offsets[box, 2]
    b3 = buckets.offsets[box, 3]

    if q1 == zero:
        for seg in range(3):
            s_lo = buckets.offsets[box, seg]
            s_hi = buckets.offsets[box, seg + 1]
            k = (
                _lower_bound_seg(buckets.slot, box, s_lo, s_hi, bulk_start)
                + tid
            )
            while k < s_hi:
                raw = _gatti_zero_q_fast(
                    r1,
                    buckets.radius[box, k],
                    d1,
                    buckets.diffusivity[box, k],
                    v1_sq,
                    buckets.thermal_speed_sq[box, k],
                )
                if raw < zero:
                    fb = 1
                else:
                    c2 = buckets.count[box, k]
                    w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                    lsum += raw * w
                k += bdim
    else:
        # 1) Zero-charge columns
        k = _lower_bound_seg(buckets.slot, box, b1, b2, bulk_start) + tid
        while k < b2:
            raw = _gatti_zero_q_fast(
                r1,
                buckets.radius[box, k],
                d1,
                buckets.diffusivity[box, k],
                v1_sq,
                buckets.thermal_speed_sq[box, k],
            )
            if raw < zero:
                fb = 1
            else:
                c2 = buckets.count[box, k]
                w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                lsum += raw * w
            k += bdim

        # 2) Same-sign (repulsive) columns
        r_lo = b0 if q1 < zero else b2
        r_hi = b1 if q1 < zero else b3
        k = _lower_bound_seg(buckets.slot, box, r_lo, r_hi, bulk_start) + tid
        while k < r_hi:
            raw = _gatti_repul_fast(
                r1,
                buckets.radius[box, k],
                d1,
                buckets.diffusivity[box, k],
                v1_sq,
                buckets.thermal_speed_sq[box, k],
                neg_q1,
                buckets.charge[box, k],
            )
            if raw < zero:
                fb = 1
            else:
                c2 = buckets.count[box, k]
                w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                lsum += raw * w
            k += bdim

        # 3) Opposite-sign (attractive) columns
        a_lo = b2 if q1 < zero else b0
        a_hi = b3 if q1 < zero else b1
        k = _lower_bound_seg(buckets.slot, box, a_lo, a_hi, bulk_start) + tid
        while k < a_hi:
            raw = _gatti_attr_fast(
                r1,
                buckets.radius[box, k],
                d1,
                buckets.diffusivity[box, k],
                v1_sq,
                buckets.thermal_speed_sq[box, k],
                neg_q1,
                buckets.charge[box, k],
            )
            if raw < zero:
                fb = 1
            else:
                c2 = buckets.count[box, k]
                w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                lsum += raw * w
            k += bdim

    afb = wp.tile_sum(wp.tile(fb))[0]
    bt = wp.tile_sum(wp.tile(lsum))[0]
    if tid == 0:
        rt = pref + bt * ((c1 if c1_ge1 else one) * inv_vol)
        race.row_rate[box, first] = (
            wp.float64(-1.0) if (afb != 0 or not wp.isfinite(rt)) else rt
        )


@no_type_check
@wp.func
def _charged_zero_q_fast(
    model: wp.int32,
    r1: wp.float64,
    r2: wp.float64,
    d1: wp.float64,
    d2: wp.float64,
    v1_sq: wp.float64,
    v2_sq: wp.float64,
) -> wp.float64:
    """Zero-charge pair rate for general charged models using pre-squared v."""
    zero = wp.float64(0.0)
    sum_r = r1 + r2
    sum_d = d1 + d2
    speed_sq = v1_sq + v2_sq
    if (
        wp.min(r1, r2) <= _QUALIFIED_RADIUS_MIN
        or sum_r >= _QUALIFIED_RADIUS_MAX
        or wp.min(d1, d2) <= _QUALIFIED_SCALE_MIN
        or sum_d >= _QUALIFIED_SCALE_MAX
        or speed_sq >= _QUALIFIED_SCALE_MAX
        or speed_sq <= wp.float64(1.0e-100)
    ):
        return wp.float64(-1.0)
    sr_v = sum_r * wp.sqrt(speed_sq)
    kn = _SQRT_8_OVER_PI * sum_d / sr_v
    if not wp.isfinite(kn) or kn <= zero:
        return wp.float64(-1.0)
    h_over_kn = _hard_sphere_over_kn_wp(kn)
    if h_over_kn < zero:
        return wp.float64(-1.0)
    dim_over_kn = _charged_dimensionless_over_kn_zero_phi_wp(
        model, kn, h_over_kn
    )
    if not wp.isfinite(dim_over_kn) or dim_over_kn < zero:
        return wp.float64(-1.0)
    res = dim_over_kn * _SQRT_PI_OVER_8 * sum_r * sr_v
    return res if (wp.isfinite(res) and res > zero) else wp.float64(-1.0)


@no_type_check
@wp.func
def _charged_nonzero_q_fast(
    model: wp.int32,
    r1: wp.float64,
    r2: wp.float64,
    d1: wp.float64,
    d2: wp.float64,
    v1_sq: wp.float64,
    v2_sq: wp.float64,
    neg_q1_qs_over_cd: wp.float64,
    q2: wp.float64,
) -> wp.float64:
    """Non-zero-charge pair rate for general models using pre-squared v."""
    zero = wp.float64(0.0)
    sum_r = r1 + r2
    sum_d = d1 + d2
    speed_sq = v1_sq + v2_sq
    if (
        wp.min(r1, r2) <= _QUALIFIED_RADIUS_MIN
        or sum_r >= _QUALIFIED_RADIUS_MAX
        or wp.min(d1, d2) <= _QUALIFIED_SCALE_MIN
        or sum_d >= _QUALIFIED_SCALE_MAX
        or speed_sq >= _QUALIFIED_SCALE_MAX
        or speed_sq <= wp.float64(1.0e-100)
    ):
        return wp.float64(-1.0)
    phi = (neg_q1_qs_over_cd * q2) / sum_r
    if not wp.isfinite(phi):
        phi = (
            wp.float64(200.0)
            if neg_q1_qs_over_cd * q2 > zero
            else wp.float64(-200.0)
        )
    else:
        phi = wp.max(wp.min(phi, wp.float64(200.0)), wp.float64(-200.0))
    kin = coulomb_kinetic_limit_wp(phi)
    if not wp.isfinite(kin) or kin < _KINETIC_LIMIT_CUTOFF:
        return zero
    cont = coulomb_continuum_limit_wp(phi)
    if not wp.isfinite(cont) or cont <= zero:
        return wp.float64(-1.0)
    sr_v = sum_r * wp.sqrt(speed_sq)
    denom = sr_v * kin
    if not wp.isfinite(denom) or denom <= zero:
        return wp.float64(-1.0)
    kn = _SQRT_8_OVER_PI * sum_d * cont / denom
    if not wp.isfinite(kn) or kn <= zero:
        return wp.float64(-1.0)
    h_over_kn = _hard_sphere_over_kn_wp(kn)
    if h_over_kn < zero:
        return wp.float64(-1.0)
    dim_over_kn = _charged_dimensionless_over_kn_wp(
        model, kn, phi, kin, cont, h_over_kn
    )
    if not wp.isfinite(dim_over_kn) or dim_over_kn < zero:
        return wp.float64(-1.0)
    res = dim_over_kn * _SQRT_PI_OVER_8 * sum_r * sr_v * kin
    return res if (wp.isfinite(res) and res > zero) else wp.float64(-1.0)


@no_type_check
@wp.kernel
def row_hazards_charged_prefix(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    transport: opt.Transport,
    sg_last: wp.array2d(dtype=wp.int32),
):
    """Compute diagonal & same-subgroup prefix [first, bulk_start) for model."""
    box, first = wp.tid()
    if race.status[box] != 0:
        return
    extent = race.extent[box]
    if first >= extent:
        return
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    c1 = state.count[box, first]
    if c1 <= zero:
        race.row_rate[box, first] = zero
        return
    vol = forcing.volume[box]
    cd = transport.gas[box, 3]
    qs = transport.gas[box, 4]
    if (
        vol <= wp.float64(1.0e-100)
        or vol >= wp.float64(1.0e100)
        or cd <= zero
        or qs <= zero
    ):
        race.row_rate[box, first] = wp.float64(-1.0)
        return
    inv_vol = one / vol
    model = mask >> wp.int32(8)
    o1 = state.origin[box, first]
    sg1 = state.subgroup[box, first]
    sg1_e = sg_last[box, sg1] if o1 >= 0 else -1
    sg1_c = race.subgroup_count[box, sg1] if o1 >= 0 else zero
    pref_end = wp.min(wp.max(first + 1, sg1_e + 1), extent)

    r1 = race.radius[box, first]
    d1 = transport.diffusivity[box, first]
    v1_sq = transport.thermal_speed_sq[box, first]
    q1 = wp.float64(state.charge[box, first])
    neg_q1 = (-q1 * qs) / cd
    c1_ge1 = c1 >= one
    cov = c1 * inv_vol
    acc = zero
    for sec in range(first, pref_end):
        c2 = state.count[box, sec]
        if c2 > zero:
            q2 = wp.float64(state.charge[box, sec])
            if q1 * q2 == zero:
                raw = _charged_zero_q_fast(
                    model,
                    r1,
                    race.radius[box, sec],
                    d1,
                    transport.diffusivity[box, sec],
                    v1_sq,
                    transport.thermal_speed_sq[box, sec],
                )
            else:
                raw = _charged_nonzero_q_fast(
                    model,
                    r1,
                    race.radius[box, sec],
                    d1,
                    transport.diffusivity[box, sec],
                    v1_sq,
                    transport.thermal_speed_sq[box, sec],
                    neg_q1,
                    q2,
                )
            if raw < zero:
                race.row_rate[box, first] = wp.float64(-1.0)
                return
            tm = _weight_pair_slow(
                raw,
                first,
                sec,
                c1,
                c2,
                c1_ge1,
                cov,
                vol,
                o1,
                sg1,
                sg1_e,
                sg1_c,
                state.origin,
                state.subgroup,
                box,
            )
            if not wp.isfinite(tm) or tm < zero:
                race.row_rate[box, first] = wp.float64(-1.0)
                return
            acc += tm
    race.row_rate[box, first] = acc


@no_type_check
@wp.kernel
def row_hazards_charged_bucketed_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    transport: opt.Transport,
    sg_last: wp.array2d(dtype=wp.int32),
    buckets: ChargeBuckets,
):
    """Coalesced zero-divergence charged bulk hazards [bulk_start, extent)."""
    box, p_idx, tid = wp.tid()
    if race.status[box] != 0:
        return
    total_live = buckets.offsets[box, 3]
    if p_idx >= total_live:
        return
    first = buckets.slot[box, p_idx]
    pref = race.row_rate[box, first]
    if pref < wp.float64(0.0):
        return
    bdim = wp.block_dim()
    vol = forcing.volume[box]
    inv_vol = wp.float64(1.0) / vol
    cd = transport.gas[box, 3]
    qs = transport.gas[box, 4]
    model = mask >> wp.int32(8)
    zero = wp.float64(0.0)
    one = wp.float64(1.0)

    c1 = buckets.count[box, p_idx]
    r1 = buckets.radius[box, p_idx]
    d1 = buckets.diffusivity[box, p_idx]
    v1_sq = buckets.thermal_speed_sq[box, p_idx]
    q1 = buckets.charge[box, p_idx]
    neg_q1 = (-q1 * qs) / cd
    c1_ge1 = c1 >= one
    o1 = state.origin[box, first]
    sg1_end = sg_last[box, state.subgroup[box, first]] if o1 >= 0 else -1
    bulk_start = wp.max(first + 1, sg1_end + 1)

    lsum = zero
    fb = int(0)
    b0 = buckets.offsets[box, 0]
    b1 = buckets.offsets[box, 1]
    b2 = buckets.offsets[box, 2]
    b3 = buckets.offsets[box, 3]

    if q1 == zero:
        for seg in range(3):
            s_lo = buckets.offsets[box, seg]
            s_hi = buckets.offsets[box, seg + 1]
            k = (
                _lower_bound_seg(buckets.slot, box, s_lo, s_hi, bulk_start)
                + tid
            )
            while k < s_hi:
                raw = _charged_zero_q_fast(
                    model,
                    r1,
                    buckets.radius[box, k],
                    d1,
                    buckets.diffusivity[box, k],
                    v1_sq,
                    buckets.thermal_speed_sq[box, k],
                )
                if raw < zero:
                    fb = 1
                else:
                    c2 = buckets.count[box, k]
                    w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                    lsum += raw * w
                k += bdim
    else:
        # 1) Zero-charge columns
        k = _lower_bound_seg(buckets.slot, box, b1, b2, bulk_start) + tid
        while k < b2:
            raw = _charged_zero_q_fast(
                model,
                r1,
                buckets.radius[box, k],
                d1,
                buckets.diffusivity[box, k],
                v1_sq,
                buckets.thermal_speed_sq[box, k],
            )
            if raw < zero:
                fb = 1
            else:
                c2 = buckets.count[box, k]
                w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                lsum += raw * w
            k += bdim

        # 2) Same-sign (repulsive) columns
        r_lo = b0 if q1 < zero else b2
        r_hi = b1 if q1 < zero else b3
        k = _lower_bound_seg(buckets.slot, box, r_lo, r_hi, bulk_start) + tid
        while k < r_hi:
            raw = _charged_nonzero_q_fast(
                model,
                r1,
                buckets.radius[box, k],
                d1,
                buckets.diffusivity[box, k],
                v1_sq,
                buckets.thermal_speed_sq[box, k],
                neg_q1,
                buckets.charge[box, k],
            )
            if raw < zero:
                fb = 1
            else:
                c2 = buckets.count[box, k]
                w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                lsum += raw * w
            k += bdim

        # 3) Opposite-sign (attractive) columns
        a_lo = b2 if q1 < zero else b0
        a_hi = b3 if q1 < zero else b1
        k = _lower_bound_seg(buckets.slot, box, a_lo, a_hi, bulk_start) + tid
        while k < a_hi:
            raw = _charged_nonzero_q_fast(
                model,
                r1,
                buckets.radius[box, k],
                d1,
                buckets.diffusivity[box, k],
                v1_sq,
                buckets.thermal_speed_sq[box, k],
                neg_q1,
                buckets.charge[box, k],
            )
            if raw < zero:
                fb = 1
            else:
                c2 = buckets.count[box, k]
                w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                lsum += raw * w
            k += bdim

    afb = wp.tile_sum(wp.tile(fb))[0]
    bt = wp.tile_sum(wp.tile(lsum))[0]
    if tid == 0:
        rt = pref + bt * ((c1 if c1_ge1 else one) * inv_vol)
        race.row_rate[box, first] = (
            wp.float64(-1.0) if (afb != 0 or not wp.isfinite(rt)) else rt
        )


@no_type_check
@wp.kernel
def zero_empty_row_rates(state: sck.Cohorts, race: sck.Race):
    """Ensure inactive slots < extent have row_rate == 0 before bucket pass."""
    box, slot = wp.tid()
    if race.status[box] != 0 or slot >= race.extent[box]:
        return
    if state.count[box, slot] <= wp.float64(0.0):
        race.row_rate[box, slot] = wp.float64(0.0)


@no_type_check
@wp.kernel
def row_hazards_charged_fallback_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
):
    """Exact fallback pass (16 rows/block) for rare charged rows < 0."""
    box, rgrp, tid = wp.tid()
    if block_status(race.status, box, tid) != 0:
        return
    extent = race.extent[box]
    base = rgrp * 16
    if base >= extent:
        return
    stop = wp.min(base + 16, extent)
    need = int(0)
    for k in range(base, stop):
        if race.row_rate[box, k] < wp.float64(0.0):
            need = 1
    if need == 0:
        return
    bdim = wp.block_dim()
    temp = forcing.temperature[box]
    press = forcing.pressure[box]
    model = mask >> wp.int32(8)
    for first in range(base, stop):
        if race.row_rate[box, first] < wp.float64(0.0):
            c1 = state.count[box, first]
            lsum = wp.float64(0.0)
            bad = int(0)
            if c1 > wp.float64(0.0):
                r1 = race.radius[box, first]
                m1 = race.wet_mass[box, first]
                q1 = wp.float64(state.charge[box, first])
                sec = first + tid
                while sec < extent:
                    if state.count[box, sec] > wp.float64(0.0):
                        raw = charged_kernel_wp(
                            model,
                            r1,
                            race.radius[box, sec],
                            m1,
                            race.wet_mass[box, sec],
                            q1,
                            wp.float64(state.charge[box, sec]),
                            temp,
                            press,
                            _BOLTZMANN,
                            _CHARGE,
                            _PERMITTIVITY,
                            _GAS_CONSTANT,
                            _AIR_MOLAR_MASS,
                            _REF_VISCOSITY,
                            _REF_TEMPERATURE,
                            _SUTHERLAND,
                        )
                        rate = _sanitize_positive_finite(raw)
                        tm = opt._scale_pair_propensity(
                            box, first, sec, rate, state, race, forcing
                        )
                        if not wp.isfinite(tm) or tm < wp.float64(0.0):
                            bad = 1
                            break
                        lsum += tm
                    sec += bdim
            if bad != 0:
                wp.atomic_min(race.status, box, -3)
            rt = wp.tile_sum(wp.tile(lsum))[0]
            if tid == 0:
                race.row_rate[box, first] = rt


@no_type_check
@wp.func
def _neutral_prop_sed_only(
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: opt.Transport,
) -> wp.float64:
    """Sedimentation-only pair propensity (linear in settling_density)."""
    zero = wp.float64(0.0)
    if state.count[box, first] <= zero or state.count[box, second] <= zero:
        return zero
    sed = _sanitize_positive_finite(
        sedimentation_sp2016_pair_rate_wp(
            race.radius[box, first],
            race.radius[box, second],
            transport.settling_speed[box, first],
            transport.settling_speed[box, second],
        )
    )
    return opt._scale_pair_propensity(
        box, first, second, sed, state, race, forcing
    )


@no_type_check
@wp.func
def _additive_neutral_pair_hot_sed(
    mask: wp.int32,
    r1: wp.float64,
    r2: wp.float64,
    d1: wp.float64,
    d2: wp.float64,
    g1_sq: wp.float64,
    g2_sq: wp.float64,
    v1_sq: wp.float64,
    v2_sq: wp.float64,
    vs1: wp.float64,
    vs2: wp.float64,
    shear_factor: wp.float64,
):
    """Return (total_rate, sed_rate) for B+S+T with exact sed split."""
    rate = wp.float64(0.0)
    sed_out = wp.float64(0.0)
    sr = r1 + r2
    if mask & BROWNIAN_MECHANISM_FLAG:
        sd = d1 + d2
        sr2_v = (sr * sr) * wp.sqrt(v1_sq + v2_sq)
        d4 = wp.float64(4.0) * sd * (sr + wp.sqrt(g1_sq + g2_sq))
        b = (_PI * sr2_v * d4) / (sr2_v + d4)
        if not wp.isfinite(b) or b <= wp.float64(0.0):
            return wp.float64(-1.0), wp.float64(0.0)
        rate += b
    if mask & SEDIMENTATION_SP2016_MECHANISM_FLAG:
        sed = sedimentation_sp2016_pair_rate_wp(r1, r2, vs1, vs2)
        if not wp.isfinite(sed) or sed < wp.float64(0.0):
            return wp.float64(-1.0), wp.float64(0.0)
        sed_out = sed
        rate += sed
    if mask & TURBULENT_SHEAR_ST1956_MECHANISM_FLAG:
        if shear_factor > wp.float64(0.0):
            sh = shear_factor * sr * sr * sr
            if not wp.isfinite(sh) or sh < wp.float64(0.0):
                return wp.float64(-1.0), wp.float64(0.0)
            rate += sh
    return rate, sed_out


@no_type_check
@wp.func
def _additive_neutral_pair_hot(
    mask: wp.int32,
    r1: wp.float64,
    r2: wp.float64,
    d1: wp.float64,
    d2: wp.float64,
    g1_sq: wp.float64,
    g2_sq: wp.float64,
    v1_sq: wp.float64,
    v2_sq: wp.float64,
    vs1: wp.float64,
    vs2: wp.float64,
    shear_factor: wp.float64,
) -> wp.float64:
    """Fast register-lean Brownian + Sedimentation + TurbulentShear rate."""
    rate = wp.float64(0.0)
    sr = r1 + r2
    if mask & BROWNIAN_MECHANISM_FLAG:
        sd = d1 + d2
        sr2_v = (sr * sr) * wp.sqrt(v1_sq + v2_sq)
        d4 = wp.float64(4.0) * sd * (sr + wp.sqrt(g1_sq + g2_sq))
        b = (_PI * sr2_v * d4) / (sr2_v + d4)
        if not wp.isfinite(b) or b <= wp.float64(0.0):
            return wp.float64(-1.0)
        rate += b
    if mask & SEDIMENTATION_SP2016_MECHANISM_FLAG:
        sed = sedimentation_sp2016_pair_rate_wp(r1, r2, vs1, vs2)
        if not wp.isfinite(sed) or sed < wp.float64(0.0):
            return wp.float64(-1.0)
        rate += sed
    if mask & TURBULENT_SHEAR_ST1956_MECHANISM_FLAG:
        if shear_factor > wp.float64(0.0):
            sh = shear_factor * sr * sr * sr
            if not wp.isfinite(sh) or sh < wp.float64(0.0):
                return wp.float64(-1.0)
            rate += sh
    return rate


@no_type_check
@wp.kernel
def row_hazards_additive_neutral_prefix(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    transport: opt.Transport,
    sg_last: wp.array2d(dtype=wp.int32),
):
    """Compute diagonal & same-subgroup prefix [first, bulk_start) for B+S+T."""
    box, first = wp.tid()
    if race.status[box] != 0:
        return
    extent = race.extent[box]
    if first >= extent:
        return
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    c1 = state.count[box, first]
    if c1 <= zero:
        race.row_rate[box, first] = zero
        transport.row_sed_rate[box, first] = zero
        return
    vol = forcing.volume[box]
    if vol <= wp.float64(1.0e-100) or vol >= wp.float64(1.0e100):
        race.row_rate[box, first] = wp.float64(-1.0)
        transport.row_sed_rate[box, first] = zero
        return
    inv_vol = one / vol
    shear_factor = transport.gas[box, 5]
    has_sed = (mask & SEDIMENTATION_SP2016_MECHANISM_FLAG) != 0
    r0 = (first // 4) * 4
    sg_max = int(-1)
    for k in range(4):
        rk = r0 + k
        if rk < extent and state.origin[box, rk] >= 0:
            sge = sg_last[box, state.subgroup[box, rk]]
            if sge > sg_max:
                sg_max = sge
    pref_end = wp.min(wp.max(r0 + 4, sg_max + 1), extent)

    r1 = race.radius[box, first]
    d1 = transport.diffusivity[box, first]
    g1 = transport.collection_length_sq[box, first]
    v1 = transport.thermal_speed_sq[box, first]
    vs1 = transport.settling_speed[box, first]
    o1 = state.origin[box, first]
    sg1 = state.subgroup[box, first]
    sg1_e = sg_last[box, sg1] if o1 >= 0 else -1
    sg1_c = race.subgroup_count[box, sg1] if o1 >= 0 else zero
    c1_ge1 = c1 >= one
    cov = c1 * inv_vol
    acc = zero
    acc_sed = zero
    for sec in range(first, pref_end):
        c2 = state.count[box, sec]
        if c2 > zero:
            rate, sed_r = _additive_neutral_pair_hot_sed(
                mask,
                r1,
                race.radius[box, sec],
                d1,
                transport.diffusivity[box, sec],
                g1,
                transport.collection_length_sq[box, sec],
                v1,
                transport.thermal_speed_sq[box, sec],
                vs1,
                transport.settling_speed[box, sec],
                shear_factor,
            )
            if rate < zero:
                race.row_rate[box, first] = wp.float64(-1.0)
                transport.row_sed_rate[box, first] = zero
                return
            tm = _weight_pair_slow(
                rate,
                first,
                sec,
                c1,
                c2,
                c1_ge1,
                cov,
                vol,
                o1,
                sg1,
                sg1_e,
                sg1_c,
                state.origin,
                state.subgroup,
                box,
            )
            if not wp.isfinite(tm) or tm < zero:
                race.row_rate[box, first] = wp.float64(-1.0)
                transport.row_sed_rate[box, first] = zero
                return
            acc += tm
            if has_sed and sed_r > zero:
                acc_sed += _weight_pair_slow(
                    sed_r,
                    first,
                    sec,
                    c1,
                    c2,
                    c1_ge1,
                    cov,
                    vol,
                    o1,
                    sg1,
                    sg1_e,
                    sg1_c,
                    state.origin,
                    state.subgroup,
                    box,
                )
    race.row_rate[box, first] = acc
    transport.row_sed_rate[box, first] = acc_sed


@no_type_check
@wp.kernel
def row_hazards_additive_neutral_4rows_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    transport: opt.Transport,
    sg_last: wp.array2d(dtype=wp.int32),
):
    """Ultra-lean 4-row-per-block Brownian + sedimentation + shear bulk."""
    box, rblk, tid = wp.tid()
    if race.status[box] != 0:
        return
    extent = race.extent[box]
    r0 = rblk * 4
    if r0 >= extent:
        return
    bdim = wp.block_dim()
    vol = forcing.volume[box]
    inv_vol = wp.float64(1.0) / vol
    shear_factor = transport.gas[box, 5]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)

    c1_0 = state.count[box, r0]
    r1_0 = race.radius[box, r0]
    d1_0 = transport.diffusivity[box, r0]
    g1_0 = transport.collection_length_sq[box, r0]
    v1_0 = transport.thermal_speed_sq[box, r0]
    vs1_0 = transport.settling_speed[box, r0]

    has1 = r0 + 1 < extent
    idx1 = r0 + 1 if has1 else r0
    c1_1 = state.count[box, idx1] if has1 else zero
    r1_1 = race.radius[box, idx1]
    d1_1 = transport.diffusivity[box, idx1]
    g1_1 = transport.collection_length_sq[box, idx1]
    v1_1 = transport.thermal_speed_sq[box, idx1]
    vs1_1 = transport.settling_speed[box, idx1]

    has2 = r0 + 2 < extent
    idx2 = r0 + 2 if has2 else r0
    c1_2 = state.count[box, idx2] if has2 else zero
    r1_2 = race.radius[box, idx2]
    d1_2 = transport.diffusivity[box, idx2]
    g1_2 = transport.collection_length_sq[box, idx2]
    v1_2 = transport.thermal_speed_sq[box, idx2]
    vs1_2 = transport.settling_speed[box, idx2]

    has3 = r0 + 3 < extent
    idx3 = r0 + 3 if has3 else r0
    c1_3 = state.count[box, idx3] if has3 else zero
    r1_3 = race.radius[box, idx3]
    d1_3 = transport.diffusivity[box, idx3]
    g1_3 = transport.collection_length_sq[box, idx3]
    v1_3 = transport.thermal_speed_sq[box, idx3]
    vs1_3 = transport.settling_speed[box, idx3]

    sg_max = wp.max(
        wp.max(
            sg_last[box, state.subgroup[box, r0]]
            if state.origin[box, r0] >= 0
            else -1,
            sg_last[box, state.subgroup[box, idx1]]
            if (has1 and state.origin[box, idx1] >= 0)
            else -1,
        ),
        wp.max(
            sg_last[box, state.subgroup[box, idx2]]
            if (has2 and state.origin[box, idx2] >= 0)
            else -1,
            sg_last[box, state.subgroup[box, idx3]]
            if (has3 and state.origin[box, idx3] >= 0)
            else -1,
        ),
    )
    bulk_start = wp.max(r0 + 4, sg_max + 1)

    ge1_0 = c1_0 >= one
    ge1_1 = c1_1 >= one
    ge1_2 = c1_2 >= one
    ge1_3 = c1_3 >= one
    has_sed = (mask & SEDIMENTATION_SP2016_MECHANISM_FLAG) != 0
    b0 = zero
    b1 = zero
    b2 = zero
    b3 = zero
    s0 = zero
    s1 = zero
    s2 = zero
    s3 = zero
    fb0 = int(0)
    fb1 = int(0)
    fb2 = int(0)
    fb3 = int(0)

    sec = bulk_start + tid
    while sec < extent:
        c2 = state.count[box, sec]
        if c2 > zero:
            r2 = race.radius[box, sec]
            d2 = transport.diffusivity[box, sec]
            g2 = transport.collection_length_sq[box, sec]
            v2 = transport.thermal_speed_sq[box, sec]
            vs2 = transport.settling_speed[box, sec]
            c2_eff = wp.max(one, c2)
            if c1_0 > zero:
                rate, sed_r = _additive_neutral_pair_hot_sed(
                    mask,
                    r1_0,
                    r2,
                    d1_0,
                    d2,
                    g1_0,
                    g2,
                    v1_0,
                    v2,
                    vs1_0,
                    vs2,
                    shear_factor,
                )
                if rate < zero:
                    fb0 = 1
                else:
                    w0 = c2_eff if ge1_0 else wp.max(c1_0, c2)
                    b0 += rate * w0
                    if has_sed:
                        s0 += sed_r * w0
            if c1_1 > zero:
                rate, sed_r = _additive_neutral_pair_hot_sed(
                    mask,
                    r1_1,
                    r2,
                    d1_1,
                    d2,
                    g1_1,
                    g2,
                    v1_1,
                    v2,
                    vs1_1,
                    vs2,
                    shear_factor,
                )
                if rate < zero:
                    fb1 = 1
                else:
                    w1 = c2_eff if ge1_1 else wp.max(c1_1, c2)
                    b1 += rate * w1
                    if has_sed:
                        s1 += sed_r * w1
            if c1_2 > zero:
                rate, sed_r = _additive_neutral_pair_hot_sed(
                    mask,
                    r1_2,
                    r2,
                    d1_2,
                    d2,
                    g1_2,
                    g2,
                    v1_2,
                    v2,
                    vs1_2,
                    vs2,
                    shear_factor,
                )
                if rate < zero:
                    fb2 = 1
                else:
                    w2 = c2_eff if ge1_2 else wp.max(c1_2, c2)
                    b2 += rate * w2
                    if has_sed:
                        s2 += sed_r * w2
            if c1_3 > zero:
                rate, sed_r = _additive_neutral_pair_hot_sed(
                    mask,
                    r1_3,
                    r2,
                    d1_3,
                    d2,
                    g1_3,
                    g2,
                    v1_3,
                    v2,
                    vs1_3,
                    vs2,
                    shear_factor,
                )
                if rate < zero:
                    fb3 = 1
                else:
                    w3 = c2_eff if ge1_3 else wp.max(c1_3, c2)
                    b3 += rate * w3
                    if has_sed:
                        s3 += sed_r * w3
        sec += bdim

    tb0 = wp.tile_sum(wp.tile(b0))[0]
    tb1 = wp.tile_sum(wp.tile(b1))[0]
    tb2 = wp.tile_sum(wp.tile(b2))[0]
    tb3 = wp.tile_sum(wp.tile(b3))[0]
    ts0 = wp.tile_sum(wp.tile(s0))[0]
    ts1 = wp.tile_sum(wp.tile(s1))[0]
    ts2 = wp.tile_sum(wp.tile(s2))[0]
    ts3 = wp.tile_sum(wp.tile(s3))[0]
    af0 = wp.tile_sum(wp.tile(fb0))[0]
    af1 = wp.tile_sum(wp.tile(fb1))[0]
    af2 = wp.tile_sum(wp.tile(fb2))[0]
    af3 = wp.tile_sum(wp.tile(fb3))[0]
    if tid == 0:
        p0 = race.row_rate[box, r0]
        if p0 >= zero and c1_0 > zero:
            f0 = (c1_0 if ge1_0 else one) * inv_vol
            t0 = p0 + tb0 * f0
            race.row_rate[box, r0] = (
                wp.float64(-1.0) if (af0 != 0 or not wp.isfinite(t0)) else t0
            )
            if has_sed:
                transport.row_sed_rate[box, r0] += ts0 * f0
        if has1:
            p1 = race.row_rate[box, r0 + 1]
            if p1 >= zero and c1_1 > zero:
                f1 = (c1_1 if ge1_1 else one) * inv_vol
                t1 = p1 + tb1 * f1
                race.row_rate[box, r0 + 1] = (
                    wp.float64(-1.0)
                    if (af1 != 0 or not wp.isfinite(t1))
                    else t1
                )
                if has_sed:
                    transport.row_sed_rate[box, r0 + 1] += ts1 * f1
        if has2:
            p2 = race.row_rate[box, r0 + 2]
            if p2 >= zero and c1_2 > zero:
                f2 = (c1_2 if ge1_2 else one) * inv_vol
                t2 = p2 + tb2 * f2
                race.row_rate[box, r0 + 2] = (
                    wp.float64(-1.0)
                    if (af2 != 0 or not wp.isfinite(t2))
                    else t2
                )
                if has_sed:
                    transport.row_sed_rate[box, r0 + 2] += ts2 * f2
        if has3:
            p3 = race.row_rate[box, r0 + 3]
            if p3 >= zero and c1_3 > zero:
                f3 = (c1_3 if ge1_3 else one) * inv_vol
                t3 = p3 + tb3 * f3
                race.row_rate[box, r0 + 3] = (
                    wp.float64(-1.0)
                    if (af3 != 0 or not wp.isfinite(t3))
                    else t3
                )
                if has_sed:
                    transport.row_sed_rate[box, r0 + 3] += ts3 * f3


@no_type_check
@wp.kernel
def row_hazards_general_fallback_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    capture: CaptureData,
    transport: opt.Transport,
):
    """Exact fallback pass (16 rows/block) for rare general rows < 0."""
    box, rgrp, tid = wp.tid()
    if block_status(race.status, box, tid) != 0:
        return
    extent = race.extent[box]
    base = rgrp * 16
    if base >= extent:
        return
    stop = wp.min(base + 16, extent)
    need = int(0)
    for k in range(base, stop):
        if race.row_rate[box, k] < wp.float64(0.0):
            need = 1
    if need == 0:
        return
    bdim = wp.block_dim()
    for first in range(base, stop):
        if race.row_rate[box, first] < wp.float64(0.0):
            lsum = wp.float64(0.0)
            lsed = wp.float64(0.0)
            has_sed = (mask & SEDIMENTATION_SP2016_MECHANISM_FLAG) != 0
            bad = int(0)
            if state.count[box, first] > wp.float64(0.0):
                sec = first + tid
                while sec < extent:
                    if state.count[box, sec] > wp.float64(0.0):
                        tm = opt._general_propensity_fast(
                            box,
                            first,
                            sec,
                            state,
                            race,
                            forcing,
                            mask,
                            capture,
                            transport,
                        )
                        if not wp.isfinite(tm) or tm < wp.float64(0.0):
                            bad = 1
                            break
                        lsum += tm
                        if has_sed:
                            lsed += _neutral_prop_sed_only(
                                box,
                                first,
                                sec,
                                state,
                                race,
                                forcing,
                                transport,
                            )
                    sec += bdim
            if bad != 0:
                wp.atomic_min(race.status, box, -3)
            rt = wp.tile_sum(wp.tile(lsum))[0]
            rs = wp.tile_sum(wp.tile(lsed))[0]
            if tid == 0:
                race.row_rate[box, first] = rt
                if has_sed:
                    transport.row_sed_rate[box, first] = rs


@no_type_check
@wp.kernel
def collect_step_summary_tiled(
    state: sck.Cohorts,
    race: sck.Race,
    summary: wp.array2d(dtype=wp.int32),
):
    """Pack [status, events, live_extent] for a single D2H host readback."""
    box, tid = wp.tid()
    bdim = wp.block_dim()
    slots = state.count.shape[1]
    end_loc = wp.int32(0)
    sl = tid
    while sl < slots:
        if state.count[box, sl] > wp.float64(0.0):
            if sl + 1 > end_loc:
                end_loc = sl + 1
        sl += bdim
    live_end = wp.tile_max(wp.tile(end_loc))[0]
    if tid == 0:
        race.extent[box] = live_end
        summary[box, 0] = race.status[box]
        summary[box, 1] = race.events[box]
        summary[box, 2] = live_end


@no_type_check
@wp.func
def _charged_propensity_fast(  # noqa: C901
    model: wp.int32,
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: opt.Transport,
) -> wp.float64:
    """Fast charged pair propensity (all 5 models) reusing slot transport."""
    zero = wp.float64(0.0)
    if state.count[box, first] <= zero or state.count[box, second] <= zero:
        return zero
    r1 = race.radius[box, first]
    r2 = race.radius[box, second]
    d1 = transport.diffusivity[box, first]
    d2 = transport.diffusivity[box, second]
    v1_sq = transport.thermal_speed_sq[box, first]
    v2_sq = transport.thermal_speed_sq[box, second]
    q1 = wp.float64(state.charge[box, first])
    q2 = wp.float64(state.charge[box, second])
    cd = transport.gas[box, 3]
    qs = transport.gas[box, 4]
    raw = wp.float64(-1.0)
    if cd > zero and qs > zero:
        qp = q1 * q2
        if model == wp.int32(2):
            if qp == zero:
                raw = _gatti_zero_q_fast(r1, r2, d1, d2, v1_sq, v2_sq)
            elif qp > zero:
                raw = _gatti_repul_fast(
                    r1, r2, d1, d2, v1_sq, v2_sq, (-q1 * qs) / cd, q2
                )
            else:
                raw = _gatti_attr_fast(
                    r1, r2, d1, d2, v1_sq, v2_sq, (-q1 * qs) / cd, q2
                )
        elif model == wp.int32(0):
            if qp == zero:
                raw = _hardsphere_zero_q_fast(r1, r2, d1, d2, v1_sq, v2_sq)
            elif qp > zero:
                raw = _gatti_repul_fast(
                    r1, r2, d1, d2, v1_sq, v2_sq, (-q1 * qs) / cd, q2
                )
            else:
                raw = _hardsphere_attr_fast(
                    r1, r2, d1, d2, v1_sq, v2_sq, (-q1 * qs) / cd, q2
                )
        else:
            if qp == zero:
                raw = _charged_zero_q_fast(model, r1, r2, d1, d2, v1_sq, v2_sq)
            else:
                raw = _charged_nonzero_q_fast(
                    model, r1, r2, d1, d2, v1_sq, v2_sq, (-q1 * qs) / cd, q2
                )
    if raw < zero:
        raw = charged_kernel_wp(
            model,
            r1,
            r2,
            race.wet_mass[box, first],
            race.wet_mass[box, second],
            q1,
            q2,
            forcing.temperature[box],
            forcing.pressure[box],
            _BOLTZMANN,
            _CHARGE,
            _PERMITTIVITY,
            _GAS_CONSTANT,
            _AIR_MOLAR_MASS,
            _REF_VISCOSITY,
            _REF_TEMPERATURE,
            _SUTHERLAND,
        )
    rate = _sanitize_positive_finite(raw)
    return opt._scale_pair_propensity(
        box, first, second, rate, state, race, forcing
    )


@no_type_check
@wp.func
def _hardsphere_zero_q_fast(
    r1: wp.float64,
    r2: wp.float64,
    d1: wp.float64,
    d2: wp.float64,
    v1_sq: wp.float64,
    v2_sq: wp.float64,
) -> wp.float64:
    """Zero-charge HardSphere pair rate (0 exp calls, 1 sqrt, 2 divides)."""
    zero = wp.float64(0.0)
    sum_r = r1 + r2
    sum_d = d1 + d2
    speed_sq = v1_sq + v2_sq
    if (
        wp.min(r1, r2) <= _QUALIFIED_RADIUS_MIN
        or sum_r >= _QUALIFIED_RADIUS_MAX
        or wp.min(d1, d2) <= _QUALIFIED_SCALE_MIN
        or sum_d >= _QUALIFIED_SCALE_MAX
        or speed_sq >= _QUALIFIED_SCALE_MAX
        or speed_sq <= wp.float64(1.0e-100)
    ):
        return wp.float64(-1.0)
    sr_v = sum_r * wp.sqrt(speed_sq)
    kn = _SQRT_8_OVER_PI * sum_d / sr_v
    if not wp.isfinite(kn) or kn <= zero:
        return wp.float64(-1.0)
    h_over_kn = _hard_sphere_over_kn_wp(kn)
    if h_over_kn < zero:
        return wp.float64(-1.0)
    res = h_over_kn * _SQRT_PI_OVER_8 * sum_r * sr_v
    return res if (wp.isfinite(res) and res > zero) else wp.float64(-1.0)


@no_type_check
@wp.func
def _hardsphere_attr_fast(
    r1: wp.float64,
    r2: wp.float64,
    d1: wp.float64,
    d2: wp.float64,
    v1_sq: wp.float64,
    v2_sq: wp.float64,
    neg_q1_qs_over_cd: wp.float64,
    q2: wp.float64,
) -> wp.float64:
    """Attractive HardSphere pair rate (phi > 0): 1 exp, 1 sqrt."""
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    sum_r = r1 + r2
    sum_d = d1 + d2
    speed_sq = v1_sq + v2_sq
    if (
        wp.min(r1, r2) <= _QUALIFIED_RADIUS_MIN
        or sum_r >= _QUALIFIED_RADIUS_MAX
        or wp.min(d1, d2) <= _QUALIFIED_SCALE_MIN
        or sum_d >= _QUALIFIED_SCALE_MAX
        or speed_sq >= _QUALIFIED_SCALE_MAX
        or speed_sq <= wp.float64(1.0e-100)
    ):
        return wp.float64(-1.0)
    phi = (neg_q1_qs_over_cd * q2) / sum_r
    if not wp.isfinite(phi):
        phi = wp.float64(200.0)
    else:
        phi = wp.min(phi, wp.float64(200.0))
    kin = one + phi
    if phi < _COULOMB_SERIES_THRESHOLD:
        cont = one + phi * wp.float64(0.5) + phi * phi / wp.float64(12.0)
    else:
        cont = phi / (one - wp.exp(-phi))
    sr_v = sum_r * wp.sqrt(speed_sq)
    kn = _SQRT_8_OVER_PI * sum_d * cont / (sr_v * kin)
    if not wp.isfinite(kn) or kn <= zero:
        return wp.float64(-1.0)
    h_over_kn = _hard_sphere_over_kn_wp(kn)
    if h_over_kn < zero:
        return wp.float64(-1.0)
    res = h_over_kn * _SQRT_PI_OVER_8 * sum_r * sr_v * kin
    return res if (wp.isfinite(res) and res > zero) else wp.float64(-1.0)


@no_type_check
@wp.kernel
def row_hazards_hardsphere_prefix(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: opt.Transport,
    sg_last: wp.array2d(dtype=wp.int32),
):
    """Compute diagonal & same-subgroup prefix [first, bulk_start) for HS."""
    box, first = wp.tid()
    if race.status[box] != 0:
        return
    extent = race.extent[box]
    if first >= extent:
        return
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    c1 = state.count[box, first]
    if c1 <= zero:
        race.row_rate[box, first] = zero
        return
    vol = forcing.volume[box]
    cd = transport.gas[box, 3]
    qs = transport.gas[box, 4]
    if (
        cd <= zero
        or qs <= zero
        or vol <= wp.float64(1.0e-100)
        or vol >= wp.float64(1.0e100)
    ):
        race.row_rate[box, first] = wp.float64(-1.0)
        return
    inv_vol = one / vol
    o1 = state.origin[box, first]
    sg1 = state.subgroup[box, first]
    sg1_e = sg_last[box, sg1] if o1 >= 0 else -1
    sg1_c = race.subgroup_count[box, sg1] if o1 >= 0 else zero
    pref_end = wp.min(wp.max(first + 1, sg1_e + 1), extent)

    r1 = race.radius[box, first]
    d1 = transport.diffusivity[box, first]
    v1_sq = transport.thermal_speed_sq[box, first]
    q1 = wp.float64(state.charge[box, first])
    neg_q1 = (-q1 * qs) / cd
    c1_ge1 = c1 >= one
    cov = c1 * inv_vol
    acc = zero
    for sec in range(first, pref_end):
        c2 = state.count[box, sec]
        if c2 > zero:
            q2 = wp.float64(state.charge[box, sec])
            qp = q1 * q2
            if qp == zero:
                raw = _hardsphere_zero_q_fast(
                    r1,
                    race.radius[box, sec],
                    d1,
                    transport.diffusivity[box, sec],
                    v1_sq,
                    transport.thermal_speed_sq[box, sec],
                )
            elif qp > zero:
                raw = _gatti_repul_fast(
                    r1,
                    race.radius[box, sec],
                    d1,
                    transport.diffusivity[box, sec],
                    v1_sq,
                    transport.thermal_speed_sq[box, sec],
                    neg_q1,
                    q2,
                )
            else:
                raw = _hardsphere_attr_fast(
                    r1,
                    race.radius[box, sec],
                    d1,
                    transport.diffusivity[box, sec],
                    v1_sq,
                    transport.thermal_speed_sq[box, sec],
                    neg_q1,
                    q2,
                )
            if raw < zero:
                race.row_rate[box, first] = wp.float64(-1.0)
                return
            tm = _weight_pair_slow(
                raw,
                first,
                sec,
                c1,
                c2,
                c1_ge1,
                cov,
                vol,
                o1,
                sg1,
                sg1_e,
                sg1_c,
                state.origin,
                state.subgroup,
                box,
            )
            if not wp.isfinite(tm) or tm < zero:
                race.row_rate[box, first] = wp.float64(-1.0)
                return
            acc += tm
    race.row_rate[box, first] = acc


@no_type_check
@wp.kernel
def row_hazards_hardsphere_bucketed_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: opt.Transport,
    sg_last: wp.array2d(dtype=wp.int32),
    buckets: ChargeBuckets,
):
    """Zero-divergence coalesced HardSphere charged bulk hazards."""
    box, p_idx, tid = wp.tid()
    if race.status[box] != 0:
        return
    total_live = buckets.offsets[box, 3]
    if p_idx >= total_live:
        return
    first = buckets.slot[box, p_idx]
    pref = race.row_rate[box, first]
    if pref < wp.float64(0.0):
        return
    bdim = wp.block_dim()
    vol = forcing.volume[box]
    inv_vol = wp.float64(1.0) / vol
    cd = transport.gas[box, 3]
    qs = transport.gas[box, 4]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)

    c1 = buckets.count[box, p_idx]
    r1 = buckets.radius[box, p_idx]
    d1 = buckets.diffusivity[box, p_idx]
    v1_sq = buckets.thermal_speed_sq[box, p_idx]
    q1 = buckets.charge[box, p_idx]
    neg_q1 = (-q1 * qs) / cd
    c1_ge1 = c1 >= one
    o1 = state.origin[box, first]
    sg1_end = sg_last[box, state.subgroup[box, first]] if o1 >= 0 else -1
    bulk_start = wp.max(first + 1, sg1_end + 1)

    lsum = zero
    fb = int(0)
    b0 = buckets.offsets[box, 0]
    b1 = buckets.offsets[box, 1]
    b2 = buckets.offsets[box, 2]
    b3 = buckets.offsets[box, 3]

    if q1 == zero:
        for seg in range(3):
            s_lo = buckets.offsets[box, seg]
            s_hi = buckets.offsets[box, seg + 1]
            k = (
                _lower_bound_seg(buckets.slot, box, s_lo, s_hi, bulk_start)
                + tid
            )
            while k < s_hi:
                raw = _hardsphere_zero_q_fast(
                    r1,
                    buckets.radius[box, k],
                    d1,
                    buckets.diffusivity[box, k],
                    v1_sq,
                    buckets.thermal_speed_sq[box, k],
                )
                if raw < zero:
                    fb = 1
                else:
                    c2 = buckets.count[box, k]
                    w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                    lsum += raw * w
                k += bdim
    else:
        k = _lower_bound_seg(buckets.slot, box, b1, b2, bulk_start) + tid
        while k < b2:
            raw = _hardsphere_zero_q_fast(
                r1,
                buckets.radius[box, k],
                d1,
                buckets.diffusivity[box, k],
                v1_sq,
                buckets.thermal_speed_sq[box, k],
            )
            if raw < zero:
                fb = 1
            else:
                c2 = buckets.count[box, k]
                w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                lsum += raw * w
            k += bdim

        r_lo = b0 if q1 < zero else b2
        r_hi = b1 if q1 < zero else b3
        k = _lower_bound_seg(buckets.slot, box, r_lo, r_hi, bulk_start) + tid
        while k < r_hi:
            raw = _gatti_repul_fast(
                r1,
                buckets.radius[box, k],
                d1,
                buckets.diffusivity[box, k],
                v1_sq,
                buckets.thermal_speed_sq[box, k],
                neg_q1,
                buckets.charge[box, k],
            )
            if raw < zero:
                fb = 1
            else:
                c2 = buckets.count[box, k]
                w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                lsum += raw * w
            k += bdim

        a_lo = b2 if q1 < zero else b0
        a_hi = b3 if q1 < zero else b1
        k = _lower_bound_seg(buckets.slot, box, a_lo, a_hi, bulk_start) + tid
        while k < a_hi:
            raw = _hardsphere_attr_fast(
                r1,
                buckets.radius[box, k],
                d1,
                buckets.diffusivity[box, k],
                v1_sq,
                buckets.thermal_speed_sq[box, k],
                neg_q1,
                buckets.charge[box, k],
            )
            if raw < zero:
                fb = 1
            else:
                c2 = buckets.count[box, k]
                w = wp.max(one, c2) if c1_ge1 else wp.max(c1, c2)
                lsum += raw * w
            k += bdim

    afb = wp.tile_sum(wp.tile(fb))[0]
    bt = wp.tile_sum(wp.tile(lsum))[0]
    if tid == 0:
        rt = pref + bt * ((c1 if c1_ge1 else one) * inv_vol)
        race.row_rate[box, first] = (
            wp.float64(-1.0) if (afb != 0 or not wp.isfinite(rt)) else rt
        )


@no_type_check
@wp.func
def _neutral_prop_fast(
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    mask: wp.int32,
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: opt.Transport,
) -> wp.float64:
    """Fast Brownian + Sedimentation + TurbulentShear pair propensity."""
    zero = wp.float64(0.0)
    if state.count[box, first] <= zero or state.count[box, second] <= zero:
        return zero
    raw = _additive_neutral_pair_hot(
        mask,
        race.radius[box, first],
        race.radius[box, second],
        transport.diffusivity[box, first],
        transport.diffusivity[box, second],
        transport.collection_length_sq[box, first],
        transport.collection_length_sq[box, second],
        transport.thermal_speed_sq[box, first],
        transport.thermal_speed_sq[box, second],
        transport.settling_speed[box, first],
        transport.settling_speed[box, second],
        transport.gas[box, 5],
    )
    if raw < zero:
        rate = zero
        if mask & BROWNIAN_MECHANISM_FLAG:
            rate += _sanitize_positive_finite(
                brownian_kernel_pair_wp(
                    race.radius[box, first],
                    race.radius[box, second],
                    transport.diffusivity[box, first],
                    transport.diffusivity[box, second],
                    transport.collection_length[box, first],
                    transport.collection_length[box, second],
                    transport.thermal_speed[box, first],
                    transport.thermal_speed[box, second],
                    wp.float64(1.0),
                )
            )
        if mask & SEDIMENTATION_SP2016_MECHANISM_FLAG:
            rate += _sanitize_positive_finite(
                sedimentation_sp2016_pair_rate_wp(
                    race.radius[box, first],
                    race.radius[box, second],
                    transport.settling_speed[box, first],
                    transport.settling_speed[box, second],
                )
            )
        if mask & TURBULENT_SHEAR_ST1956_MECHANISM_FLAG:
            sf = transport.gas[box, 5]
            sr = race.radius[box, first] + race.radius[box, second]
            rate += _sanitize_positive_finite(sf * sr * sr * sr)
    else:
        rate = _sanitize_positive_finite(raw)
    return opt._scale_pair_propensity(
        box, first, second, rate, state, race, forcing
    )


@no_type_check
@wp.kernel
def multi_event_additive_neutral_tiled(  # noqa: C901
    state: sck.Cohorts,
    density: wp.array(dtype=wp.float64),
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    mean_settling: wp.bool,
    transport: opt.Transport,
    key: wp.array(dtype=wp.uint64),
    counter: wp.array(dtype=wp.uint64),
    duration: wp.float64,
    max_events: wp.int32,
    pair_budget: wp.int64,
    col_scratch: wp.array2d(dtype=wp.float64),
    row_recompute: wp.array2d(dtype=wp.int32),
    sg_last: wp.array2d(dtype=wp.int32),
    slice_sums: wp.array2d(dtype=wp.float64),
):
    """Block-cooperative O(S) incremental multi-event B+S+T sampler."""
    box, tid = wp.tid()
    bdim = wp.block_dim()
    slots = state.count.shape[1]
    pop_loc = wp.float64(0.0)
    live_loc = wp.int32(0)
    s = tid
    while s < slots:
        c = state.count[box, s]
        if c > wp.float64(0.0):
            pop_loc += c
            live_loc += 1
        s += bdim
    total_pop = wp.tile_sum(wp.tile(pop_loc))[0]
    total_live = wp.tile_sum(wp.tile(live_loc))[0]
    since_refresh = wp.int32(0)
    keep_running = wp.tile_sum(
        wp.tile(
            wp.int32(1) if (tid == 0 and race.status[box] == 0) else wp.int32(0)
        )
    )[0]

    while keep_running != 0:
        extent = race.extent[box]
        target_pick = wp.float64(0.0)
        delay_pick = wp.float64(0.0)
        if tid == 0:
            delay_pick = sck._wait_for_event(
                box, race, key[box], counter, duration
            )
            if race.status[box] == 0:
                if race.events[box] >= max_events:
                    race.status[box] = -1
                else:
                    target_pick = (
                        sck._ticket(key[box], counter[box]) * race.rate[box]
                    )
        target = wp.tile_sum(
            wp.tile(target_pick if tid == 0 else wp.float64(0.0))
        )[0]
        first = wp.int32(-1)
        target_in_row = wp.float64(0.0)
        if race.status[box] == 0:
            first, target_in_row = opt._select_first_2level(
                box, tid, bdim, extent, target, race, slice_sums
            )
        second = wp.int32(-1)
        if race.status[box] == 0:
            ncols = extent - first
            c_chunk = (ncols + bdim - 1) // bdim
            c_begin = first + tid * c_chunk
            c_end = wp.min(c_begin + c_chunk, extent)
            c_sum = wp.float64(0.0)
            for col in range(c_begin, c_end):
                tm = _neutral_prop_fast(
                    box, first, col, mask, state, race, forcing, transport
                )
                col_scratch[box, col] = tm
                if tm > wp.float64(0.0):
                    c_sum += tm
            slice_sums[box, tid] = c_sum
            _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
            second = opt._select_second_from_slices(
                box,
                tid,
                bdim,
                first,
                extent,
                c_chunk,
                target_in_row,
                race,
                col_scratch,
                slice_sums,
            )

        if race.status[box] == 0:
            o1 = state.origin[box, first]
            sg1 = state.subgroup[box, first] if o1 >= 0 else wp.int32(-1)
            o2 = state.origin[box, second]
            sg2 = state.subgroup[box, second] if o2 >= 0 else wp.int32(-1)
            old_rho_s = race.settling_density[box]

            i = tid
            while i < extent:
                rr = race.row_rate[box, i]
                rsed = (
                    transport.row_sed_rate[box, i]
                    if mean_settling
                    else wp.float64(0.0)
                )
                row_recompute[box, i] = wp.int32(0)
                if i != first and i != second:
                    if i < first:
                        old_p1 = _neutral_prop_fast(
                            box, i, first, mask, state, race, forcing, transport
                        )
                        if old_p1 > wp.float64(0.5) * rr and rr > wp.float64(
                            0.0
                        ):
                            row_recompute[box, i] = wp.int32(1)
                        rr -= old_p1
                        if mean_settling:
                            rsed -= _neutral_prop_sed_only(
                                box, i, first, state, race, forcing, transport
                            )
                    if second != first and i < second:
                        old_p2 = _neutral_prop_fast(
                            box,
                            i,
                            second,
                            mask,
                            state,
                            race,
                            forcing,
                            transport,
                        )
                        if old_p2 > wp.float64(0.5) * rr and rr > wp.float64(
                            0.0
                        ):
                            row_recompute[box, i] = wp.int32(1)
                        rr -= old_p2
                        if mean_settling:
                            rsed -= _neutral_prop_sed_only(
                                box, i, second, state, race, forcing, transport
                            )
                    o_i = state.origin[box, i]
                    sg_i = state.subgroup[box, i] if o_i >= 0 else wp.int32(-1)
                    if sg_i >= 0 and (sg_i == sg1 or sg_i == sg2):
                        j_stop = extent
                        if sg_i < sg_last.shape[1]:
                            j_stop = wp.min(extent, sg_last[box, sg_i] + 1)
                        for j in range(i, j_stop):
                            if (
                                j != first
                                and j != second
                                and state.origin[box, j] >= 0
                                and state.subgroup[box, j] == sg_i
                            ):
                                old_ps = _neutral_prop_fast(
                                    box,
                                    i,
                                    j,
                                    mask,
                                    state,
                                    race,
                                    forcing,
                                    transport,
                                )
                                if old_ps > wp.float64(
                                    0.5
                                ) * rr and rr > wp.float64(0.0):
                                    row_recompute[box, i] = wp.int32(1)
                                rr -= old_ps
                                if mean_settling:
                                    rsed -= _neutral_prop_sed_only(
                                        box,
                                        i,
                                        j,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                race.row_rate[box, i] = rr
                if mean_settling:
                    transport.row_sed_rate[box, i] = rsed
                i += bdim
            _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

            first_new, second_new, daughter, total_pop, total_live = (
                opt._parallel_compact_and_insert(
                    box,
                    tid,
                    bdim,
                    first,
                    second,
                    sg1,
                    sg2,
                    delay_pick,
                    extent,
                    slots,
                    total_pop,
                    total_live,
                    duration,
                    pair_budget,
                    mask,
                    mean_settling,
                    state,
                    density,
                    race,
                    forcing,
                    transport,
                    counter,
                    row_recompute,
                )
            )

            if race.status[box] == 0:
                new_extent = race.extent[box]
                if new_extent == 0:
                    if tid == 0:
                        race.rate[box] = wp.float64(0.0)
                    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                else:
                    if mean_settling:
                        d_loc = wp.float64(0.0)
                        lv_loc = wp.int32(0)
                        sl = tid
                        while sl < new_extent:
                            if state.count[box, sl] > wp.float64(0.0):
                                rad = race.radius[box, sl]
                                d_loc += race.wet_mass[box, sl] / (
                                    opt._SPHERE * rad * rad * rad
                                )
                                lv_loc += 1
                            sl += bdim
                        d_tot = wp.tile_sum(wp.tile(d_loc))[0]
                        lv_tot = wp.tile_sum(wp.tile(lv_loc))[0]
                        new_rho_s = (
                            d_tot / wp.float64(lv_tot)
                            if lv_tot > 0
                            else old_rho_s
                        )
                        if tid == 0:
                            race.settling_density[box] = new_rho_s
                        _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                        if old_rho_s > wp.float64(
                            0.0
                        ) and new_rho_s > wp.float64(0.0):
                            ratio = new_rho_s / old_rho_s
                            if tid == 0:
                                opt._fill_member_transport(
                                    box,
                                    daughter,
                                    state,
                                    race,
                                    forcing,
                                    mask,
                                    transport,
                                )
                            sl = tid
                            while sl < new_extent:
                                if sl != daughter:
                                    transport.settling_speed[box, sl] = (
                                        transport.settling_speed[box, sl]
                                        * ratio
                                    )
                                    os = transport.row_sed_rate[box, sl]
                                    ns = os * ratio
                                    transport.row_sed_rate[box, sl] = ns
                                    race.row_rate[box, sl] += ns - os
                                sl += bdim
                            _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                        else:
                            sl = tid
                            while sl < new_extent:
                                opt._fill_member_transport(
                                    box,
                                    sl,
                                    state,
                                    race,
                                    forcing,
                                    mask,
                                    transport,
                                )
                                sl += bdim
                            _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                            since_refresh = opt._REFRESH_PERIOD

                    since_refresh += 1
                    bad = int(0)
                    if since_refresh >= opt._REFRESH_PERIOD:
                        since_refresh = wp.int32(0)
                        i = tid
                        while i < new_extent:
                            rt = wp.float64(0.0)
                            rs = wp.float64(0.0)
                            if state.count[box, i] > wp.float64(0.0):
                                for j in range(i, new_extent):
                                    tm = _neutral_prop_fast(
                                        box,
                                        i,
                                        j,
                                        mask,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(tm) or tm < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                        break
                                    rt += tm
                                    if mean_settling:
                                        rs += _neutral_prop_sed_only(
                                            box,
                                            i,
                                            j,
                                            state,
                                            race,
                                            forcing,
                                            transport,
                                        )
                            race.row_rate[box, i] = rt
                            if mean_settling:
                                transport.row_sed_rate[box, i] = rs
                            i += bdim
                    else:
                        if tid == 0:
                            if first_new >= 0:
                                row_recompute[box, first_new] = 1
                            if second_new >= 0:
                                row_recompute[box, second_new] = 1
                        _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                        i = tid
                        while i < new_extent:
                            if row_recompute[box, i] == 0:
                                if i == daughter:
                                    tm = _neutral_prop_fast(
                                        box,
                                        daughter,
                                        daughter,
                                        mask,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(tm) or tm < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                    race.row_rate[box, i] = tm
                                    if mean_settling:
                                        transport.row_sed_rate[box, i] = (
                                            _neutral_prop_sed_only(
                                                box,
                                                daughter,
                                                daughter,
                                                state,
                                                race,
                                                forcing,
                                                transport,
                                            )
                                        )
                                else:
                                    rr = race.row_rate[box, i]
                                    rsed = (
                                        transport.row_sed_rate[box, i]
                                        if mean_settling
                                        else wp.float64(0.0)
                                    )
                                    if first_new >= 0 and i < first_new:
                                        p1 = _neutral_prop_fast(
                                            box,
                                            i,
                                            first_new,
                                            mask,
                                            state,
                                            race,
                                            forcing,
                                            transport,
                                        )
                                        if not wp.isfinite(
                                            p1
                                        ) or p1 < wp.float64(0.0):
                                            bad = 1
                                        rr += p1
                                        if mean_settling:
                                            rsed += _neutral_prop_sed_only(
                                                box,
                                                i,
                                                first_new,
                                                state,
                                                race,
                                                forcing,
                                                transport,
                                            )
                                    if (
                                        second_new >= 0
                                        and second_new != first_new
                                        and i < second_new
                                    ):
                                        p2 = _neutral_prop_fast(
                                            box,
                                            i,
                                            second_new,
                                            mask,
                                            state,
                                            race,
                                            forcing,
                                            transport,
                                        )
                                        if not wp.isfinite(
                                            p2
                                        ) or p2 < wp.float64(0.0):
                                            bad = 1
                                        rr += p2
                                        if mean_settling:
                                            rsed += _neutral_prop_sed_only(
                                                box,
                                                i,
                                                second_new,
                                                state,
                                                race,
                                                forcing,
                                                transport,
                                            )
                                    pd = _neutral_prop_fast(
                                        box,
                                        i,
                                        daughter,
                                        mask,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(pd) or pd < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                    rr += pd
                                    if mean_settling:
                                        rsed += _neutral_prop_sed_only(
                                            box,
                                            i,
                                            daughter,
                                            state,
                                            race,
                                            forcing,
                                            transport,
                                        )
                                    o_i = state.origin[box, i]
                                    sg_i = (
                                        state.subgroup[box, i]
                                        if o_i >= 0
                                        else wp.int32(-1)
                                    )
                                    if sg_i >= 0 and (
                                        sg_i == sg1 or sg_i == sg2
                                    ):
                                        j_stop = new_extent
                                        if sg_i < sg_last.shape[1]:
                                            j_stop = wp.min(
                                                new_extent,
                                                sg_last[box, sg_i] + 1,
                                            )
                                        for j in range(i, j_stop):
                                            if (
                                                j != first_new
                                                and j != second_new
                                                and state.origin[box, j] >= 0
                                                and state.subgroup[box, j]
                                                == sg_i
                                            ):
                                                ps = _neutral_prop_fast(
                                                    box,
                                                    i,
                                                    j,
                                                    mask,
                                                    state,
                                                    race,
                                                    forcing,
                                                    transport,
                                                )
                                                if not wp.isfinite(
                                                    ps
                                                ) or ps < wp.float64(0.0):
                                                    bad = 1
                                                rr += ps
                                                if mean_settling:
                                                    rsed += (
                                                        _neutral_prop_sed_only(
                                                            box,
                                                            i,
                                                            j,
                                                            state,
                                                            race,
                                                            forcing,
                                                            transport,
                                                        )
                                                    )
                                    if (not wp.isfinite(rr)) or rr < wp.float64(
                                        0.0
                                    ):
                                        row_recompute[box, i] = 1
                                    else:
                                        race.row_rate[box, i] = rr
                                        if mean_settling:
                                            transport.row_sed_rate[box, i] = (
                                                rsed
                                            )
                            i += bdim
                        _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                        scan_from = int(0)
                        keep_fix = int(1)
                        while keep_fix != 0:
                            cand = new_extent
                            r_i = scan_from + tid
                            while r_i < new_extent:
                                if row_recompute[box, r_i] != 0 and r_i < cand:
                                    cand = r_i
                                r_i += bdim
                            next_r = wp.tile_min(wp.tile(cand))[0]
                            if next_r >= new_extent:
                                keep_fix = int(0)
                            else:
                                loc = wp.float64(0.0)
                                loc_s = wp.float64(0.0)
                                j = next_r + tid
                                while j < new_extent:
                                    tm = _neutral_prop_fast(
                                        box,
                                        next_r,
                                        j,
                                        mask,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(tm) or tm < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                        break
                                    loc += tm
                                    if mean_settling:
                                        loc_s += _neutral_prop_sed_only(
                                            box,
                                            next_r,
                                            j,
                                            state,
                                            race,
                                            forcing,
                                            transport,
                                        )
                                    j += bdim
                                rt_c = wp.tile_sum(wp.tile(loc))[0]
                                rs_c = wp.tile_sum(wp.tile(loc_s))[0]
                                if tid == 0:
                                    race.row_rate[box, next_r] = rt_c
                                    if mean_settling:
                                        transport.row_sed_rate[box, next_r] = (
                                            rs_c
                                        )
                                    row_recompute[box, next_r] = 0
                                scan_from = next_r + 1
                    if bad != 0:
                        wp.atomic_min(race.status, box, -3)

                    sum_loc = wp.float64(0.0)
                    r_idx = tid
                    while r_idx < new_extent:
                        sum_loc += race.row_rate[box, r_idx]
                        r_idx += bdim
                    tot_rate = wp.tile_sum(wp.tile(sum_loc))[0]
                    if tid == 0:
                        if not wp.isfinite(tot_rate):
                            race.status[box] = -3
                        else:
                            race.rate[box] = tot_rate
        keep_running = wp.tile_sum(
            wp.tile(
                wp.int32(1)
                if (tid == 0 and race.status[box] == 0)
                else wp.int32(0)
            )
        )[0]


@no_type_check
@wp.kernel
def multi_event_charged_tiled(  # noqa: C901
    state: sck.Cohorts,
    density: wp.array(dtype=wp.float64),
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    transport: opt.Transport,
    key: wp.array(dtype=wp.uint64),
    counter: wp.array(dtype=wp.uint64),
    duration: wp.float64,
    max_events: wp.int32,
    pair_budget: wp.int64,
    col_scratch: wp.array2d(dtype=wp.float64),
    row_recompute: wp.array2d(dtype=wp.int32),
    sg_last: wp.array2d(dtype=wp.int32),
    slice_sums: wp.array2d(dtype=wp.float64),
):
    """Block-cooperative O(S) incremental multi-event charged sampler."""
    box, tid = wp.tid()
    bdim = wp.block_dim()
    slots = state.count.shape[1]
    model = mask >> wp.int32(8)
    gatti_mask = mask
    pop_loc = wp.float64(0.0)
    live_loc = wp.int32(0)
    s = tid
    while s < slots:
        c = state.count[box, s]
        if c > wp.float64(0.0):
            pop_loc += c
            live_loc += 1
        s += bdim
    total_pop = wp.tile_sum(wp.tile(pop_loc))[0]
    total_live = wp.tile_sum(wp.tile(live_loc))[0]
    since_refresh = wp.int32(0)
    keep_running = wp.tile_sum(
        wp.tile(
            wp.int32(1) if (tid == 0 and race.status[box] == 0) else wp.int32(0)
        )
    )[0]

    while keep_running != 0:
        extent = race.extent[box]
        target_pick = wp.float64(0.0)
        delay_pick = wp.float64(0.0)
        if tid == 0:
            delay_pick = sck._wait_for_event(
                box, race, key[box], counter, duration
            )
            if race.status[box] == 0:
                if race.events[box] >= max_events:
                    race.status[box] = -1
                else:
                    target_pick = (
                        sck._ticket(key[box], counter[box]) * race.rate[box]
                    )
        target = wp.tile_sum(
            wp.tile(target_pick if tid == 0 else wp.float64(0.0))
        )[0]
        first = wp.int32(-1)
        target_in_row = wp.float64(0.0)
        if race.status[box] == 0:
            first, target_in_row = opt._select_first_2level(
                box, tid, bdim, extent, target, race, slice_sums
            )
        second = wp.int32(-1)
        if race.status[box] == 0:
            ncols = extent - first
            c_chunk = (ncols + bdim - 1) // bdim
            c_begin = first + tid * c_chunk
            c_end = wp.min(c_begin + c_chunk, extent)
            c_sum = wp.float64(0.0)
            for col in range(c_begin, c_end):
                tm = _charged_propensity_fast(
                    model, box, first, col, state, race, forcing, transport
                )
                col_scratch[box, col] = tm
                if tm > wp.float64(0.0):
                    c_sum += tm
            slice_sums[box, tid] = c_sum
            _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
            second = opt._select_second_from_slices(
                box,
                tid,
                bdim,
                first,
                extent,
                c_chunk,
                target_in_row,
                race,
                col_scratch,
                slice_sums,
            )

        if race.status[box] == 0:
            o1 = state.origin[box, first]
            sg1 = state.subgroup[box, first] if o1 >= 0 else wp.int32(-1)
            o2 = state.origin[box, second]
            sg2 = state.subgroup[box, second] if o2 >= 0 else wp.int32(-1)

            i = tid
            while i < extent:
                rr = race.row_rate[box, i]
                row_recompute[box, i] = wp.int32(0)
                if i != first and i != second:
                    if i < first:
                        old_p1 = _charged_propensity_fast(
                            model,
                            box,
                            i,
                            first,
                            state,
                            race,
                            forcing,
                            transport,
                        )
                        if old_p1 > wp.float64(0.5) * rr and rr > wp.float64(
                            0.0
                        ):
                            row_recompute[box, i] = wp.int32(1)
                        rr -= old_p1
                    if second != first and i < second:
                        old_p2 = _charged_propensity_fast(
                            model,
                            box,
                            i,
                            second,
                            state,
                            race,
                            forcing,
                            transport,
                        )
                        if old_p2 > wp.float64(0.5) * rr and rr > wp.float64(
                            0.0
                        ):
                            row_recompute[box, i] = wp.int32(1)
                        rr -= old_p2
                    o_i = state.origin[box, i]
                    sg_i = state.subgroup[box, i] if o_i >= 0 else wp.int32(-1)
                    if sg_i >= 0 and (sg_i == sg1 or sg_i == sg2):
                        j_stop = extent
                        if sg_i < sg_last.shape[1]:
                            j_stop = wp.min(extent, sg_last[box, sg_i] + 1)
                        for j in range(i, j_stop):
                            if (
                                j != first
                                and j != second
                                and state.origin[box, j] >= 0
                                and state.subgroup[box, j] == sg_i
                            ):
                                old_ps = _charged_propensity_fast(
                                    model,
                                    box,
                                    i,
                                    j,
                                    state,
                                    race,
                                    forcing,
                                    transport,
                                )
                                if old_ps > wp.float64(
                                    0.5
                                ) * rr and rr > wp.float64(0.0):
                                    row_recompute[box, i] = wp.int32(1)
                                rr -= old_ps
                race.row_rate[box, i] = rr
                i += bdim
            _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

            first_new, second_new, daughter, total_pop, total_live = (
                opt._parallel_compact_and_insert(
                    box,
                    tid,
                    bdim,
                    first,
                    second,
                    sg1,
                    sg2,
                    delay_pick,
                    extent,
                    slots,
                    total_pop,
                    total_live,
                    duration,
                    pair_budget,
                    gatti_mask,
                    False,
                    state,
                    density,
                    race,
                    forcing,
                    transport,
                    counter,
                    row_recompute,
                )
            )

            if race.status[box] == 0:
                new_extent = race.extent[box]
                if new_extent == 0:
                    if tid == 0:
                        race.rate[box] = wp.float64(0.0)
                    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                else:
                    since_refresh += 1
                    bad = int(0)
                    if since_refresh >= opt._REFRESH_PERIOD:
                        since_refresh = wp.int32(0)
                        i = tid
                        while i < new_extent:
                            rt = wp.float64(0.0)
                            if state.count[box, i] > wp.float64(0.0):
                                for j in range(i, new_extent):
                                    tm = _charged_propensity_fast(
                                        model,
                                        box,
                                        i,
                                        j,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(tm) or tm < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                        break
                                    rt += tm
                            race.row_rate[box, i] = rt
                            i += bdim
                    else:
                        if tid == 0:
                            if first_new >= 0:
                                row_recompute[box, first_new] = 1
                            if second_new >= 0:
                                row_recompute[box, second_new] = 1
                        _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                        i = tid
                        while i < new_extent:
                            if row_recompute[box, i] == 0:
                                if i == daughter:
                                    tm = _charged_propensity_fast(
                                        model,
                                        box,
                                        daughter,
                                        daughter,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(tm) or tm < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                    race.row_rate[box, i] = tm
                                else:
                                    rr = race.row_rate[box, i]
                                    if first_new >= 0 and i < first_new:
                                        p1 = _charged_propensity_fast(
                                            model,
                                            box,
                                            i,
                                            first_new,
                                            state,
                                            race,
                                            forcing,
                                            transport,
                                        )
                                        if not wp.isfinite(
                                            p1
                                        ) or p1 < wp.float64(0.0):
                                            bad = 1
                                        rr += p1
                                    if (
                                        second_new >= 0
                                        and second_new != first_new
                                        and i < second_new
                                    ):
                                        p2 = _charged_propensity_fast(
                                            model,
                                            box,
                                            i,
                                            second_new,
                                            state,
                                            race,
                                            forcing,
                                            transport,
                                        )
                                        if not wp.isfinite(
                                            p2
                                        ) or p2 < wp.float64(0.0):
                                            bad = 1
                                        rr += p2
                                    pd = _charged_propensity_fast(
                                        model,
                                        box,
                                        i,
                                        daughter,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(pd) or pd < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                    rr += pd
                                    o_i = state.origin[box, i]
                                    sg_i = (
                                        state.subgroup[box, i]
                                        if o_i >= 0
                                        else wp.int32(-1)
                                    )
                                    if sg_i >= 0 and (
                                        sg_i == sg1 or sg_i == sg2
                                    ):
                                        j_stop = new_extent
                                        if sg_i < sg_last.shape[1]:
                                            j_stop = wp.min(
                                                new_extent,
                                                sg_last[box, sg_i] + 1,
                                            )
                                        for j in range(i, j_stop):
                                            if (
                                                j != first_new
                                                and j != second_new
                                                and state.origin[box, j] >= 0
                                                and state.subgroup[box, j]
                                                == sg_i
                                            ):
                                                ps = _charged_propensity_fast(
                                                    model,
                                                    box,
                                                    i,
                                                    j,
                                                    state,
                                                    race,
                                                    forcing,
                                                    transport,
                                                )
                                                if not wp.isfinite(
                                                    ps
                                                ) or ps < wp.float64(0.0):
                                                    bad = 1
                                                rr += ps
                                    if (not wp.isfinite(rr)) or rr < wp.float64(
                                        0.0
                                    ):
                                        row_recompute[box, i] = 1
                                    else:
                                        race.row_rate[box, i] = rr
                            i += bdim
                        _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                        scan_from = int(0)
                        keep_fix = int(1)
                        while keep_fix != 0:
                            cand = new_extent
                            r_i = scan_from + tid
                            while r_i < new_extent:
                                if row_recompute[box, r_i] != 0 and r_i < cand:
                                    cand = r_i
                                r_i += bdim
                            next_r = wp.tile_min(wp.tile(cand))[0]
                            if next_r >= new_extent:
                                keep_fix = int(0)
                            else:
                                loc = wp.float64(0.0)
                                j = next_r + tid
                                while j < new_extent:
                                    tm = _charged_propensity_fast(
                                        model,
                                        box,
                                        next_r,
                                        j,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(tm) or tm < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                        break
                                    loc += tm
                                    j += bdim
                                rt_c = wp.tile_sum(wp.tile(loc))[0]
                                if tid == 0:
                                    race.row_rate[box, next_r] = rt_c
                                    row_recompute[box, next_r] = 0
                                scan_from = next_r + 1
                    if bad != 0:
                        wp.atomic_min(race.status, box, -3)

                    sum_loc = wp.float64(0.0)
                    r_idx = tid
                    while r_idx < new_extent:
                        sum_loc += race.row_rate[box, r_idx]
                        r_idx += bdim
                    tot_rate = wp.tile_sum(wp.tile(sum_loc))[0]
                    if tid == 0:
                        if not wp.isfinite(tot_rate):
                            race.status[box] = -3
                        else:
                            race.rate[box] = tot_rate
        keep_running = wp.tile_sum(
            wp.tile(
                wp.int32(1)
                if (tid == 0 and race.status[box] == 0)
                else wp.int32(0)
            )
        )[0]
