"""Optimized block-cooperative FSAL RK23 kernels for resident chemistry.

Implements ``algorithm_mode="optimized"`` for ``StatisticalChemistry`` and
``ResolvedChemistry``:
- Block-cooperative 256-thread-per-box tiled execution for gas-coupled
  particle chemistry (``slots > 1``), replacing the single-thread-per-box loop
  with parallel slot evaluation, deterministic ``wp.tile_sum`` gas-uptake
  reduction, and ``wp.tile_max`` error-norm reduction.
- FSAL (First Same As Last) Bogacki-Shampine RK23 reusing ``k4 -> k1`` on
  accepted steps and preserving ``k1`` on rejected steps (25% fewer rate
  evaluations per trial).
- Fast ``wp.cbrt`` radius calculation and fast integer powers (``order=1,2,3``)
  eliminating redundant ``wp.pow`` transcendental calls.
"""

# mypy: disable-error-code="valid-type"

import math
from typing import no_type_check

import warp as wp

from particula.dynamics.chemistry.resolved_device import (
    NEGATIVE_THIRD,
    PI,
    SAFETY,
    Network,
    R,
    Stages,
    _uptake_velocity,
)
from particula.gpu.kernels._tiled_status import block_status

wp.set_module_options({"enable_backward": False})

BLOCK_DIM = 256
_INV_SPHERE = wp.constant(wp.float64(3.0 / (4.0 * math.pi)))
_FOUR_PI = wp.constant(wp.float64(4.0 * math.pi))
_C2 = wp.constant(wp.float64(2.0 / 9.0))
_C3 = wp.constant(wp.float64(1.0 / 3.0))
_C4 = wp.constant(wp.float64(4.0 / 9.0))
_E1 = wp.constant(wp.float64(-5.0 / 72.0))
_E2 = wp.constant(wp.float64(1.0 / 12.0))
_E3 = wp.constant(wp.float64(1.0 / 9.0))
_E4 = wp.constant(wp.float64(-0.125))


@no_type_check
@wp.func
def _int_pow(x: wp.float64, order: int) -> wp.float64:
    """Fast exact power for small positive integer reaction orders."""
    if order == 1:
        return x
    if order == 2:
        return x * x
    if order == 3:
        return x * x * x
    return wp.pow(x, wp.float64(order))


@no_type_check
@wp.func
def _evaluate_fast_serial(  # noqa: C901
    m: Network, w: Stages, b: int, target: int
) -> bool:
    """Single-thread FSAL-ready evaluator (for slots == 1 independent_bulk)."""
    ng = m.gm.shape[0]
    ns = m.pm.shape[0]
    width = w.v.shape[2]
    zero = wp.float64(0.0)
    for i in range(width):
        x = w.v[b, 1, i]
        if not wp.isfinite(x) or x < zero:
            return False
        w.v[b, target, i] = zero
    n_rxn = m.kinds.shape[0]
    for r in range(n_rxn):
        if m.kinds[r] == 0:
            flux = w.rates[b, r]
            for i in range(ng):
                ord_i = m.orders[r, i]
                if ord_i > 0:
                    flux *= _int_pow(w.v[b, 1, i], ord_i)
            for term in range(m.offsets[r], m.offsets[r + 1]):
                w.v[b, target, m.columns[term]] += (
                    wp.float64(m.coefficients_net[term]) * flux
                )
    for slot in range(w.reference.shape[1]):
        ref = w.reference[b, slot]
        if ref > zero:
            start = ng + slot * ns
            ratio = zero
            for j in range(ns):
                ratio += w.v[b, 1, start + j] * m.pm[j] / m.density[j]
            if not wp.isfinite(ratio) or ratio <= zero:
                return False
            inv_ratio = wp.float64(1.0) / ratio
            radius = wp.cbrt((ref * ratio) * _INV_SPHERE)
            area = _FOUR_PI * radius * radius
            for r in range(n_rxn):
                kind = m.kinds[r]
                flux = zero
                if kind == 1:
                    flux = w.rates[b, r] * ratio
                    for j in range(ns):
                        order = m.orders[r, ng + j]
                        if order > 0:
                            flux *= _int_pow(
                                w.v[b, 1, start + j] * inv_ratio, order
                            )
                elif kind == 2:
                    source = m.sources[r]
                    speed = _uptake_velocity(m, r, w.rates[b, r], radius)
                    extent = speed * area * w.v[b, 1, source]
                    w.v[b, target, source] -= w.weights[b, slot] * extent
                    flux = extent / ref
                if kind != 0:
                    for term in range(m.offsets[r], m.offsets[r + 1]):
                        j = m.columns[term] - ng
                        if j >= 0:
                            w.v[b, target, start + j] += (
                                wp.float64(m.coefficients_net[term]) * flux
                            )
    return True


@no_type_check
@wp.kernel
def stage_independent_optimized(  # noqa: C901
    m: Network,
    w: Stages,
    gas: wp.array2d(dtype=wp.float64),
    particles: wp.array3d(dtype=wp.float64),
    counts: wp.array2d(dtype=wp.float64),
    volume: wp.array(dtype=wp.float64),
    temp: wp.array(dtype=wp.float64),
    dt: wp.float64,
    failure: wp.array(dtype=int),
):
    """FSAL RK23 with wp.cbrt and fast integer powers for independent_bulk."""
    b = wp.tid()
    if failure[0] != 0:
        return
    ng = m.gm.shape[0]
    ns = m.pm.shape[0]
    width = w.v.shape[2]
    zero = wp.float64(0.0)
    for r in range(m.kinds.shape[0]):
        k = m.params[r, 0]
        if m.kinds[r] == 2:
            k *= wp.sqrt(
                wp.float64(8.0) * R * temp[b] / (PI * m.gm[m.sources[r]])
            ) * wp.float64(0.25)
        else:
            k *= wp.pow(temp[b] / m.params[r, 3], m.params[r, 1]) * wp.exp(
                -m.params[r, 2] / (R * temp[b])
            )
        if not wp.isfinite(k):
            wp.atomic_max(failure, 0, 111)
            return
        w.rates[b, r] = k
    for i in range(ng):
        w.v[b, 0, i] = gas[b, i] / m.gm[i]
    for slot in range(particles.shape[1]):
        ref = zero
        for j in range(ns):
            ref += particles[b, slot, j] / m.density[j]
        if (ref > zero) != (counts[b, slot] > zero) or not wp.isfinite(ref):
            wp.atomic_max(failure, 0, 111)
            return
        w.reference[b, slot] = ref
        w.weights[b, slot] = counts[b, slot] / volume[b]
        for j in range(ns):
            val = zero
            if ref > zero:
                val = particles[b, slot, j] / m.pm[j] / ref
            w.v[b, 0, ng + slot * ns + j] = val

    # FSAL initial derivative k1 in w.v[b, 2, :]
    for i in range(width):
        w.v[b, 1, i] = w.v[b, 0, i]
    if not _evaluate_fast_serial(m, w, b, 2):
        wp.atomic_max(failure, 0, 110)
        return

    elapsed = zero
    step = m.first
    for _attempt in range(m.limit):
        remaining = dt - elapsed
        h = wp.min(step, remaining)
        if h < wp.min(m.minimum, remaining) or elapsed + h == elapsed:
            wp.atomic_max(failure, 0, 110)
            return
        # Stage 2 -> k2 in row 3
        for i in range(width):
            w.v[b, 1, i] = w.v[b, 0, i] + (h * wp.float64(0.5)) * w.v[b, 2, i]
        valid = _evaluate_fast_serial(m, w, b, 3)
        if valid:
            # Stage 3 -> k3 in row 4
            for i in range(width):
                w.v[b, 1, i] = (
                    w.v[b, 0, i] + (h * wp.float64(0.75)) * w.v[b, 3, i]
                )
            valid = _evaluate_fast_serial(m, w, b, 4)
        if valid:
            # Candidate & Stage 4 -> k4 in row 5
            for i in range(width):
                w.v[b, 1, i] = w.v[b, 0, i] + h * (
                    _C2 * w.v[b, 2, i] + _C3 * w.v[b, 3, i] + _C4 * w.v[b, 4, i]
                )
            valid = _evaluate_fast_serial(m, w, b, 5)
        norm = zero
        if valid:
            for i in range(width):
                err = h * (
                    _E1 * w.v[b, 2, i]
                    + _E2 * w.v[b, 3, i]
                    + _E3 * w.v[b, 4, i]
                    + _E4 * w.v[b, 5, i]
                )
                sc = m.atol + m.rtol * wp.max(w.v[b, 0, i], w.v[b, 1, i])
                if not wp.isfinite(err):
                    valid = False
                norm = wp.max(norm, wp.abs(err) / sc)
        if not valid or norm > wp.float64(1.0):
            w.counts[b, 1] += wp.int64(1)
            step = h * wp.float64(0.5)
            if valid:
                step = h * wp.clamp(
                    SAFETY * wp.pow(norm, NEGATIVE_THIRD),
                    wp.float64(0.1),
                    wp.float64(0.5),
                )
        else:
            for i in range(width):
                w.v[b, 0, i] = w.v[b, 1, i]
                w.v[b, 2, i] = w.v[b, 5, i]  # FSAL!
            w.counts[b, 0] += wp.int64(1)
            if h == remaining:
                return
            elapsed += h
            factor = wp.float64(5.0)
            if norm > zero:
                factor = wp.clamp(
                    SAFETY * wp.pow(norm, NEGATIVE_THIRD),
                    wp.float64(0.2),
                    wp.float64(5.0),
                )
            step = wp.clamp(h * factor, m.minimum, m.maximum)
    wp.atomic_max(failure, 0, 110)


@no_type_check
@wp.func
def _stage_and_evaluate_tiled(  # noqa: C901
    m: Network,
    w: Stages,
    gas_scratch: wp.array3d(dtype=wp.float64),
    molar_vol: wp.array(dtype=wp.float64),
    b: int,
    tid: int,
    bdim: int,
    h: wp.float64,
    stg: int,
    has_uptake: int,
) -> wp.int32:
    """Fused 1-pass stage combine + domain check + zero + rate evaluation.

    stg=0: init k1 (target=2, v[1]=v[0])
    stg=1: k2 (target=3, v[1]=v[0] + 0.5*h*v[2])
    stg=2: k3 (target=4, v[1]=v[0] + 0.75*h*v[3])
    stg=3: k4 (target=5, v[1]=v[0] + h*(2/9*v[2] + 1/3*v[3] + 4/9*v[4]))
    """
    ng = m.gm.shape[0]
    ns = m.pm.shape[0]
    n_slots = w.reference.shape[1]
    n_rxn = m.kinds.shape[0]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    target = stg + 2
    bad = wp.int32(0)

    # 1) Gas coordinates: combine, validate, zero target, evaluate kind==0
    if tid == 0:
        for gi in range(ng):
            if stg == 0:
                gv = w.v[b, 0, gi]
            elif stg == 1:
                gv = w.v[b, 0, gi] + (h * wp.float64(0.5)) * w.v[b, 2, gi]
            elif stg == 2:
                gv = w.v[b, 0, gi] + (h * wp.float64(0.75)) * w.v[b, 3, gi]
            else:
                gv = w.v[b, 0, gi] + h * (
                    _C2 * w.v[b, 2, gi]
                    + _C3 * w.v[b, 3, gi]
                    + _C4 * w.v[b, 4, gi]
                )
            w.v[b, 1, gi] = gv
            w.v[b, target, gi] = zero
            if not wp.isfinite(gv) or gv < zero:
                bad = wp.int32(1)
        if bad == 0:
            for r in range(n_rxn):
                if m.kinds[r] == 0:
                    flux = w.rates[b, r]
                    for gi in range(ng):
                        ord_i = m.orders[r, gi]
                        if ord_i > 0:
                            flux *= _int_pow(w.v[b, 1, gi], ord_i)
                    for term in range(m.offsets[r], m.offsets[r + 1]):
                        w.v[b, target, m.columns[term]] += (
                            wp.float64(m.coefficients_net[term]) * flux
                        )
    if has_uptake != 0:
        for g in range(ng):
            gas_scratch[b, tid, g] = zero
    if wp.tile_sum(wp.tile(bad))[0] != 0:
        return wp.int32(0)

    # 2) Single fused pass over all particle slots: combine + validate +
    #    zero target + evaluate bulk & uptake reactions!
    h05 = h * wp.float64(0.5)
    h75 = h * wp.float64(0.75)
    slot = tid
    while slot < n_slots:
        start = ng + slot * ns
        ref = w.reference[b, slot]
        ratio = zero
        slot_bad = int(0)
        for j in range(ns):
            idx = start + j
            if stg == 0:
                xv = w.v[b, 0, idx]
            elif stg == 1:
                xv = w.v[b, 0, idx] + h05 * w.v[b, 2, idx]
            elif stg == 2:
                xv = w.v[b, 0, idx] + h75 * w.v[b, 3, idx]
            else:
                xv = w.v[b, 0, idx] + h * (
                    _C2 * w.v[b, 2, idx]
                    + _C3 * w.v[b, 3, idx]
                    + _C4 * w.v[b, 4, idx]
                )
            w.v[b, 1, idx] = xv
            w.v[b, target, idx] = zero
            if not wp.isfinite(xv) or xv < zero:
                slot_bad = 1
            if ref > zero:
                ratio += xv * molar_vol[j]
        if slot_bad != 0:
            bad = wp.int32(1)
        elif ref > zero:
            if not wp.isfinite(ratio) or ratio <= zero:
                bad = wp.int32(1)
            else:
                inv_ratio = one / ratio
                radius = zero
                area = zero
                if has_uptake != 0:
                    radius = wp.cbrt((ref * ratio) * _INV_SPHERE)
                    area = _FOUR_PI * radius * radius
                inv_ref = one / ref
                w_slot = w.weights[b, slot]
                for r in range(n_rxn):
                    kind = m.kinds[r]
                    if kind == 1:
                        flux = w.rates[b, r] * ratio
                        for j in range(ns):
                            order = m.orders[r, ng + j]
                            if order > 0:
                                flux *= _int_pow(
                                    w.v[b, 1, start + j] * inv_ratio, order
                                )
                        for term in range(m.offsets[r], m.offsets[r + 1]):
                            j = m.columns[term] - ng
                            if j >= 0:
                                w.v[b, target, start + j] += (
                                    wp.float64(m.coefficients_net[term]) * flux
                                )
                    elif kind == 2:
                        source = m.sources[r]
                        speed = _uptake_velocity(m, r, w.rates[b, r], radius)
                        extent = speed * area * w.v[b, 1, source]
                        gas_scratch[b, tid, source] -= w_slot * extent
                        flux = extent * inv_ref
                        for term in range(m.offsets[r], m.offsets[r + 1]):
                            j = m.columns[term] - ng
                            if j >= 0:
                                w.v[b, target, start + j] += (
                                    wp.float64(m.coefficients_net[term]) * flux
                                )
        slot += bdim

    if wp.tile_sum(wp.tile(bad))[0] != 0:
        return wp.int32(0)

    if has_uptake != 0:
        for g in range(ng):
            gs_val = gas_scratch[b, tid, g]
            dg = wp.tile_sum(wp.tile(gs_val))[0]
            if tid == 0:
                w.v[b, target, g] += dg
        _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
    return wp.int32(1)


@no_type_check
@wp.kernel
def stage_optimized_tiled(  # noqa: C901
    m: Network,
    w: Stages,
    gas: wp.array2d(dtype=wp.float64),
    particles: wp.array3d(dtype=wp.float64),
    counts: wp.array2d(dtype=wp.float64),
    volume: wp.array(dtype=wp.float64),
    temp: wp.array(dtype=wp.float64),
    dt: wp.float64,
    gas_scratch: wp.array3d(dtype=wp.float64),
    molar_vol: wp.array(dtype=wp.float64),
    has_uptake: int,
    failure: wp.array(dtype=int),
):
    """Block-cooperative 256-thread 1-pass FSAL RK23 for coupled chemistry."""
    b, tid = wp.tid()
    if block_status(failure, 0, tid) != 0:
        return
    bdim = wp.block_dim()
    ng = m.gm.shape[0]
    ns = m.pm.shape[0]
    n_slots = particles.shape[1]
    width = w.v.shape[2]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)

    # 1) Rate constants & gas state init
    bad_init = wp.int32(0)
    if tid == 0:
        t_val = temp[b]
        for r in range(m.kinds.shape[0]):
            k = m.params[r, 0]
            if m.kinds[r] == 2:
                k *= wp.sqrt(
                    wp.float64(8.0) * R * t_val / (PI * m.gm[m.sources[r]])
                ) * wp.float64(0.25)
            else:
                k *= wp.pow(t_val / m.params[r, 3], m.params[r, 1]) * wp.exp(
                    -m.params[r, 2] / (R * t_val)
                )
            if not wp.isfinite(k):
                bad_init = wp.int32(1)
            w.rates[b, r] = k
        for gi in range(ng):
            w.v[b, 0, gi] = gas[b, gi] / m.gm[gi]

    # 2) Parallel particle reference, weights, and initial molar state
    vol_b = volume[b]
    inv_vol = one / vol_b
    use_inv_vol = wp.isfinite(inv_vol)
    slot = tid
    while slot < n_slots:
        ref = zero
        for j in range(ns):
            ref += particles[b, slot, j] / m.density[j]
        if (ref > zero) != (counts[b, slot] > zero) or not wp.isfinite(ref):
            bad_init = wp.int32(1)
        w.reference[b, slot] = ref
        w.weights[b, slot] = (
            counts[b, slot] * inv_vol
            if use_inv_vol
            else counts[b, slot] / vol_b
        )
        base = ng + slot * ns
        if ref > zero:
            for j in range(ns):
                w.v[b, 0, base + j] = particles[b, slot, j] / m.pm[j] / ref
        else:
            for j in range(ns):
                w.v[b, 0, base + j] = zero
        slot += bdim

    if wp.tile_sum(wp.tile(bad_init))[0] != 0:
        if tid == 0:
            wp.atomic_max(failure, 0, 111)
        return

    # 3) FSAL initial k1 in w.v[b, 2, :]
    ok_init = _stage_and_evaluate_tiled(
        m, w, gas_scratch, molar_vol, b, tid, bdim, zero, 0, has_uptake
    )
    if ok_init == 0:
        if tid == 0:
            wp.atomic_max(failure, 0, 110)
        return

    # 4) Cooperative adaptive FSAL RK23 loop (1 pass per stage!)
    elapsed = zero
    step = m.first
    keep_going = int(1)
    done_ok = int(0)
    attempt = int(0)

    while attempt < m.limit and keep_going != 0:
        remaining = dt - elapsed
        h = wp.min(step, remaining)
        if h < wp.min(m.minimum, remaining) or elapsed + h == elapsed:
            keep_going = int(0)
        if keep_going != 0:
            valid = _stage_and_evaluate_tiled(
                m, w, gas_scratch, molar_vol, b, tid, bdim, h, 1, has_uptake
            )
            if valid != 0:
                valid = _stage_and_evaluate_tiled(
                    m, w, gas_scratch, molar_vol, b, tid, bdim, h, 2, has_uptake
                )
            if valid != 0:
                valid = _stage_and_evaluate_tiled(
                    m, w, gas_scratch, molar_vol, b, tid, bdim, h, 3, has_uptake
                )

            norm = zero
            if valid != 0:
                norm_loc = zero
                err_bad = wp.int32(0)
                i = tid
                while i < width:
                    err = h * (
                        _E1 * w.v[b, 2, i]
                        + _E2 * w.v[b, 3, i]
                        + _E3 * w.v[b, 4, i]
                        + _E4 * w.v[b, 5, i]
                    )
                    sc = m.atol + m.rtol * wp.max(w.v[b, 0, i], w.v[b, 1, i])
                    if not wp.isfinite(err):
                        err_bad = wp.int32(1)
                    else:
                        v_n = wp.abs(err) / sc
                        if v_n > norm_loc:
                            norm_loc = v_n
                    i += bdim
                if wp.tile_sum(wp.tile(err_bad))[0] != 0:
                    valid = wp.int32(0)
                norm = wp.tile_max(wp.tile(norm_loc))[0]

            if valid == 0 or norm > one:
                if tid == 0:
                    w.counts[b, 1] += wp.int64(1)
                step = h * wp.float64(0.5)
                if valid != 0:
                    step = h * wp.clamp(
                        SAFETY * wp.pow(norm, NEGATIVE_THIRD),
                        wp.float64(0.1),
                        wp.float64(0.5),
                    )
            else:
                i = tid
                while i < width:
                    w.v[b, 0, i] = w.v[b, 1, i]
                    w.v[b, 2, i] = w.v[b, 5, i]
                    i += bdim
                _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                if tid == 0:
                    w.counts[b, 0] += wp.int64(1)
                if h == remaining:
                    done_ok = int(1)
                    keep_going = int(0)
                else:
                    elapsed += h
                    factor = wp.float64(5.0)
                    if norm > zero:
                        factor = wp.clamp(
                            SAFETY * wp.pow(norm, NEGATIVE_THIRD),
                            wp.float64(0.2),
                            wp.float64(5.0),
                        )
                    step = wp.clamp(h * factor, m.minimum, m.maximum)
        attempt += 1

    if done_ok == 0 and tid == 0:
        wp.atomic_max(failure, 0, 110)


@no_type_check
@wp.kernel
def chem_mb_init_box(  # noqa: C901
    m: Network,
    w: Stages,
    gas: wp.array2d(dtype=wp.float64),
    temp: wp.array(dtype=wp.float64),
    dt: wp.float64,
    elapsed: wp.array(dtype=wp.float64),
    step_arr: wp.array(dtype=wp.float64),
    h_arr: wp.array(dtype=wp.float64),
    attempt_arr: wp.array(dtype=wp.int32),
    active_arr: wp.array(dtype=wp.int32),
    valid_arr: wp.array(dtype=wp.int32),
    norm_arr: wp.array(dtype=wp.float64),
    cond: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=int),
):
    """Initialize per-box rates, gas state, and multi-block RK23 control."""
    b = wp.tid()
    if b == 0:
        cond[0] = 0
    if failure[0] != 0:
        active_arr[b] = 0
        return
    ng = m.gm.shape[0]
    t_val = temp[b]
    for r in range(m.kinds.shape[0]):
        k = m.params[r, 0]
        if m.kinds[r] == 2:
            k *= wp.sqrt(
                wp.float64(8.0) * R * t_val / (PI * m.gm[m.sources[r]])
            ) * wp.float64(0.25)
        else:
            k *= wp.pow(t_val / m.params[r, 3], m.params[r, 1]) * wp.exp(
                -m.params[r, 2] / (R * t_val)
            )
        if not wp.isfinite(k):
            wp.atomic_max(failure, 0, 111)
            active_arr[b] = 0
            return
        w.rates[b, r] = k
    for gi in range(ng):
        gv = gas[b, gi] / m.gm[gi]
        w.v[b, 0, gi] = gv
        w.v[b, 1, gi] = gv
        w.v[b, 2, gi] = wp.float64(0.0)
        if not wp.isfinite(gv) or gv < wp.float64(0.0):
            wp.atomic_max(failure, 0, 110)
            active_arr[b] = 0
            return
    for r in range(m.kinds.shape[0]):
        if m.kinds[r] == 0:
            flux = w.rates[b, r]
            for gi in range(ng):
                oi = m.orders[r, gi]
                if oi > 0:
                    flux *= _int_pow(w.v[b, 1, gi], oi)
            for term in range(m.offsets[r], m.offsets[r + 1]):
                w.v[b, 2, m.columns[term]] += (
                    wp.float64(m.coefficients_net[term]) * flux
                )
    elapsed[b] = wp.float64(0.0)
    step_arr[b] = m.first
    h0 = wp.min(m.first, dt)
    attempt_arr[b] = 0
    valid_arr[b] = 1
    norm_arr[b] = wp.float64(0.0)
    if dt <= wp.float64(0.0):
        h_arr[b] = wp.float64(0.0)
        active_arr[b] = 0
        return
    if h0 < wp.min(m.minimum, dt) or h0 == wp.float64(0.0) or m.limit <= 0:
        wp.atomic_max(failure, 0, 110)
        active_arr[b] = 0
        return
    h_arr[b] = h0
    active_arr[b] = 1
    wp.atomic_max(cond, 0, 1)


@no_type_check
@wp.kernel
def chem_mb_init_slots_tiled(  # noqa: C901
    m: Network,
    w: Stages,
    particles: wp.array3d(dtype=wp.float64),
    counts: wp.array2d(dtype=wp.float64),
    volume: wp.array(dtype=wp.float64),
    molar_vol: wp.array(dtype=wp.float64),
    gas_partials: wp.array3d(dtype=wp.float64),
    has_uptake: int,
    single_uptake_src: int,
    failure: wp.array(dtype=int),
):
    """Multi-block init of particle slots and initial FSAL k1 across all SMs."""
    b, blk, tid = wp.tid()
    if block_status(failure, 0, tid) != 0:
        return
    bdim = wp.block_dim()
    n_slots = particles.shape[1]
    ng = m.gm.shape[0]
    ns = m.pm.shape[0]
    n_rxn = m.kinds.shape[0]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    vol_b = volume[b]
    inv_vol = one / vol_b
    use_inv_vol = wp.isfinite(inv_vol)

    slot = blk * bdim + tid
    dg_loc = zero
    radius = zero
    area_saved = zero
    w_slot_saved = zero
    slot_ok = int(0)
    if slot < n_slots:
        ref = zero
        for j in range(ns):
            ref += particles[b, slot, j] / m.density[j]
        if (ref > zero) != (counts[b, slot] > zero) or not wp.isfinite(ref):
            wp.atomic_max(failure, 0, 111)
        else:
            w.reference[b, slot] = ref
            w_slot = (
                counts[b, slot] * inv_vol
                if use_inv_vol
                else counts[b, slot] / vol_b
            )
            w.weights[b, slot] = w_slot
            base = ng + slot * ns
            ratio = zero
            if ref > zero:
                bad_slot = int(0)
                for j in range(ns):
                    xv = particles[b, slot, j] / m.pm[j] / ref
                    if not wp.isfinite(xv) or xv < zero:
                        bad_slot = 1
                    w.v[b, 0, base + j] = xv
                    w.v[b, 1, base + j] = xv
                    w.v[b, 2, base + j] = zero
                    ratio += xv * molar_vol[j]
                if bad_slot != 0 or not wp.isfinite(ratio) or ratio <= zero:
                    wp.atomic_max(failure, 0, 110)
                else:
                    slot_ok = int(1)
                    inv_ratio = one / ratio
                    area = zero
                    if has_uptake != 0:
                        radius = wp.cbrt((ref * ratio) * _INV_SPHERE)
                        area = _FOUR_PI * radius * radius
                        area_saved = area
                        w_slot_saved = w_slot
                    inv_ref = one / ref
                    for r in range(n_rxn):
                        kind = m.kinds[r]
                        if kind == 1:
                            flux = w.rates[b, r] * ratio
                            for j in range(ns):
                                oi = m.orders[r, ng + j]
                                if oi > 0:
                                    flux *= _int_pow(
                                        w.v[b, 1, base + j] * inv_ratio, oi
                                    )
                            for term in range(m.offsets[r], m.offsets[r + 1]):
                                j = m.columns[term] - ng
                                if j >= 0:
                                    w.v[b, 2, base + j] += (
                                        wp.float64(m.coefficients_net[term])
                                        * flux
                                    )
                        elif kind == 2:
                            src = m.sources[r]
                            speed = _uptake_velocity(
                                m, r, w.rates[b, r], radius
                            )
                            extent = speed * area * w.v[b, 1, src]
                            if single_uptake_src >= 0:
                                dg_loc -= w_slot * extent
                            flux = extent * inv_ref
                            for term in range(m.offsets[r], m.offsets[r + 1]):
                                j = m.columns[term] - ng
                                if j >= 0:
                                    w.v[b, 2, base + j] += (
                                        wp.float64(m.coefficients_net[term])
                                        * flux
                                    )
            else:
                for j in range(ns):
                    w.v[b, 0, base + j] = zero
                    w.v[b, 1, base + j] = zero
                    w.v[b, 2, base + j] = zero
    if has_uptake != 0:
        if single_uptake_src >= 0:
            b_dg = wp.tile_sum(wp.tile(dg_loc))[0]
            if tid == 0:
                gas_partials[b, blk, single_uptake_src] = b_dg
        else:
            for gi in range(ng):
                dg_g = zero
                if slot_ok != 0:
                    for r in range(n_rxn):
                        if m.kinds[r] == 2 and m.sources[r] == gi:
                            dg_g -= (
                                w_slot_saved
                                * _uptake_velocity(m, r, w.rates[b, r], radius)
                                * area_saved
                                * w.v[b, 1, gi]
                            )
                b_dg = wp.tile_sum(wp.tile(dg_g))[0]
                if tid == 0:
                    gas_partials[b, blk, gi] = b_dg


@no_type_check
@wp.kernel
def chem_mb_gas_stage(  # noqa: C901
    m: Network,
    w: Stages,
    h_arr: wp.array(dtype=wp.float64),
    active_arr: wp.array(dtype=wp.int32),
    valid_arr: wp.array(dtype=wp.int32),
    cond: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=int),
    stg: int,
):
    """Advance gas stage coordinates and evaluate kind==0 gas reactions."""
    b = wp.tid()
    if stg == 3 and b == 0:
        cond[0] = 0
    if failure[0] != 0:
        active_arr[b] = 0
        valid_arr[b] = 0
        return
    if active_arr[b] == 0 or valid_arr[b] == 0:
        return
    ng = m.gm.shape[0]
    h = h_arr[b]
    target = stg + 2
    zero = wp.float64(0.0)
    for gi in range(ng):
        if stg == 1:
            gv = w.v[b, 0, gi] + (h * wp.float64(0.5)) * w.v[b, 2, gi]
        elif stg == 2:
            gv = w.v[b, 0, gi] + (h * wp.float64(0.75)) * w.v[b, 3, gi]
        else:
            gv = w.v[b, 0, gi] + h * (
                _C2 * w.v[b, 2, gi] + _C3 * w.v[b, 3, gi] + _C4 * w.v[b, 4, gi]
            )
        w.v[b, 1, gi] = gv
        w.v[b, target, gi] = zero
        if not wp.isfinite(gv) or gv < zero:
            valid_arr[b] = 0
            return
    for r in range(m.kinds.shape[0]):
        if m.kinds[r] == 0:
            flux = w.rates[b, r]
            for gi in range(ng):
                oi = m.orders[r, gi]
                if oi > 0:
                    flux *= _int_pow(w.v[b, 1, gi], oi)
            for term in range(m.offsets[r], m.offsets[r + 1]):
                w.v[b, target, m.columns[term]] += (
                    wp.float64(m.coefficients_net[term]) * flux
                )


@no_type_check
@wp.kernel
def chem_mb_slots_stage_tiled(  # noqa: C901
    m: Network,
    w: Stages,
    molar_vol: wp.array(dtype=wp.float64),
    gas_partials: wp.array3d(dtype=wp.float64),
    h_arr: wp.array(dtype=wp.float64),
    active_arr: wp.array(dtype=wp.int32),
    valid_arr: wp.array(dtype=wp.int32),
    norm_arr: wp.array(dtype=wp.float64),
    stg: int,
    has_uptake: int,
    single_uptake_src: int,
):
    """Multi-block 1-pass slot stage, reactions, and stage-3 error norm."""
    b, blk, tid = wp.tid()
    if active_arr[b] == 0:
        return
    if block_status(valid_arr, b, tid) == 0:
        return
    bdim = wp.block_dim()
    n_slots = w.reference.shape[1]
    ng = m.gm.shape[0]
    ns = m.pm.shape[0]
    n_rxn = m.kinds.shape[0]
    h = h_arr[b]
    target = stg + 2
    zero = wp.float64(0.0)
    one = wp.float64(1.0)

    slot = blk * bdim + tid
    bad = int(0)
    dg_loc = zero
    radius = zero
    area_saved = zero
    w_slot_saved = zero
    slot_ok = int(0)
    norm_loc = zero
    if slot < n_slots:
        base = ng + slot * ns
        ref = w.reference[b, slot]
        ratio = zero
        for j in range(ns):
            idx = base + j
            if stg == 1:
                xv = w.v[b, 0, idx] + (h * wp.float64(0.5)) * w.v[b, 2, idx]
            elif stg == 2:
                xv = w.v[b, 0, idx] + (h * wp.float64(0.75)) * w.v[b, 3, idx]
            else:
                xv = w.v[b, 0, idx] + h * (
                    _C2 * w.v[b, 2, idx]
                    + _C3 * w.v[b, 3, idx]
                    + _C4 * w.v[b, 4, idx]
                )
            w.v[b, 1, idx] = xv
            w.v[b, target, idx] = zero
            if not wp.isfinite(xv) or xv < zero:
                bad = 1
            if ref > zero:
                ratio += xv * molar_vol[j]
        if bad == 0 and ref > zero:
            if not wp.isfinite(ratio) or ratio <= zero:
                bad = 1
            else:
                slot_ok = int(1)
                inv_ratio = one / ratio
                area = zero
                if has_uptake != 0:
                    radius = wp.cbrt((ref * ratio) * _INV_SPHERE)
                    area = _FOUR_PI * radius * radius
                    area_saved = area
                inv_ref = one / ref
                w_slot = w.weights[b, slot]
                w_slot_saved = w_slot
                for r in range(n_rxn):
                    kind = m.kinds[r]
                    if kind == 1:
                        flux = w.rates[b, r] * ratio
                        for j in range(ns):
                            oi = m.orders[r, ng + j]
                            if oi > 0:
                                flux *= _int_pow(
                                    w.v[b, 1, base + j] * inv_ratio, oi
                                )
                        for term in range(m.offsets[r], m.offsets[r + 1]):
                            j = m.columns[term] - ng
                            if j >= 0:
                                w.v[b, target, base + j] += (
                                    wp.float64(m.coefficients_net[term]) * flux
                                )
                    elif kind == 2:
                        src = m.sources[r]
                        speed = _uptake_velocity(m, r, w.rates[b, r], radius)
                        extent = speed * area * w.v[b, 1, src]
                        if single_uptake_src >= 0:
                            dg_loc -= w_slot * extent
                        flux = extent * inv_ref
                        for term in range(m.offsets[r], m.offsets[r + 1]):
                            j = m.columns[term] - ng
                            if j >= 0:
                                w.v[b, target, base + j] += (
                                    wp.float64(m.coefficients_net[term]) * flux
                                )
        if stg == 3 and bad == 0:
            for j in range(ns):
                idx = base + j
                err = h * (
                    _E1 * w.v[b, 2, idx]
                    + _E2 * w.v[b, 3, idx]
                    + _E3 * w.v[b, 4, idx]
                    + _E4 * w.v[b, 5, idx]
                )
                sc = m.atol + m.rtol * wp.max(w.v[b, 0, idx], w.v[b, 1, idx])
                if not wp.isfinite(err):
                    bad = 1
                else:
                    vn = wp.abs(err) / sc
                    if vn > norm_loc:
                        norm_loc = vn

    any_bad = wp.tile_sum(wp.tile(bad))[0]
    if tid == 0 and any_bad != 0:
        wp.atomic_min(valid_arr, b, 0)
    if has_uptake != 0:
        if single_uptake_src >= 0:
            b_dg = wp.tile_sum(wp.tile(dg_loc))[0]
            if tid == 0:
                gas_partials[b, blk, single_uptake_src] = b_dg
        else:
            for gi in range(ng):
                dg_g = zero
                if slot_ok != 0:
                    for r in range(n_rxn):
                        if m.kinds[r] == 2 and m.sources[r] == gi:
                            dg_g -= (
                                w_slot_saved
                                * _uptake_velocity(m, r, w.rates[b, r], radius)
                                * area_saved
                                * w.v[b, 1, gi]
                            )
                b_dg = wp.tile_sum(wp.tile(dg_g))[0]
                if tid == 0:
                    gas_partials[b, blk, gi] = b_dg
    if stg == 3:
        b_norm = wp.tile_max(wp.tile(norm_loc))[0]
        if tid == 0 and b_norm > zero:
            wp.atomic_max(norm_arr, b, b_norm)


@no_type_check
@wp.kernel
def chem_mb_reduce_gas_partials(
    w: Stages,
    gas_partials: wp.array3d(dtype=wp.float64),
    active_arr: wp.array(dtype=wp.int32),
    valid_arr: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=int),
    n_blks: int,
    target: int,
):
    """Deterministically sum per-block uptake gas derivatives in block order."""
    b, gi = wp.tid()
    if failure[0] != 0 or active_arr[b] == 0 or valid_arr[b] == 0:
        return
    acc = wp.float64(0.0)
    for blk in range(n_blks):
        acc += gas_partials[b, blk, gi]
    w.v[b, target, gi] += acc


@no_type_check
@wp.kernel
def chem_mb_decide(  # noqa: C901
    m: Network,
    w: Stages,
    dt: wp.float64,
    elapsed: wp.array(dtype=wp.float64),
    step_arr: wp.array(dtype=wp.float64),
    h_arr: wp.array(dtype=wp.float64),
    attempt_arr: wp.array(dtype=wp.int32),
    active_arr: wp.array(dtype=wp.int32),
    valid_arr: wp.array(dtype=wp.int32),
    norm_arr: wp.array(dtype=wp.float64),
    accepted_arr: wp.array(dtype=wp.int32),
    cond: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=int),
):
    """Evaluate gas error norm and advance per-box RK23 step controller."""
    b = wp.tid()
    if active_arr[b] == 0:
        accepted_arr[b] = 0
        return
    h = h_arr[b]
    valid = valid_arr[b] != 0
    norm = norm_arr[b]
    if valid:
        for gi in range(m.gm.shape[0]):
            err = h * (
                _E1 * w.v[b, 2, gi]
                + _E2 * w.v[b, 3, gi]
                + _E3 * w.v[b, 4, gi]
                + _E4 * w.v[b, 5, gi]
            )
            sc = m.atol + m.rtol * wp.max(w.v[b, 0, gi], w.v[b, 1, gi])
            if not wp.isfinite(err):
                valid = False
            else:
                norm = wp.max(norm, wp.abs(err) / sc)
    remaining = dt - elapsed[b]
    if not valid or norm > wp.float64(1.0):
        accepted_arr[b] = 0
        w.counts[b, 1] += wp.int64(1)
        new_step = h * wp.float64(0.5)
        if valid:
            new_step = h * wp.clamp(
                SAFETY * wp.pow(norm, NEGATIVE_THIRD),
                wp.float64(0.1),
                wp.float64(0.5),
            )
        step_arr[b] = new_step
        attempt_arr[b] += 1
        if attempt_arr[b] >= m.limit:
            active_arr[b] = 0
            wp.atomic_max(failure, 0, 110)
        else:
            nh = wp.min(new_step, remaining)
            if (
                nh < wp.min(m.minimum, remaining)
                or elapsed[b] + nh == elapsed[b]
            ):
                active_arr[b] = 0
                wp.atomic_max(failure, 0, 110)
            else:
                h_arr[b] = nh
                valid_arr[b] = 1
                norm_arr[b] = wp.float64(0.0)
                wp.atomic_max(cond, 0, 1)
    else:
        accepted_arr[b] = 1
        w.counts[b, 0] += wp.int64(1)
        if h == remaining:
            active_arr[b] = 0
        else:
            el = elapsed[b] + h
            elapsed[b] = el
            factor = wp.float64(5.0)
            if norm > wp.float64(0.0):
                factor = wp.clamp(
                    SAFETY * wp.pow(norm, NEGATIVE_THIRD),
                    wp.float64(0.2),
                    wp.float64(5.0),
                )
            new_step = wp.clamp(h * factor, m.minimum, m.maximum)
            step_arr[b] = new_step
            attempt_arr[b] += 1
            if attempt_arr[b] >= m.limit:
                active_arr[b] = 0
                wp.atomic_max(failure, 0, 110)
            else:
                rem2 = dt - el
                nh = wp.min(new_step, rem2)
                if nh < wp.min(m.minimum, rem2) or el + nh == el:
                    active_arr[b] = 0
                    wp.atomic_max(failure, 0, 110)
                else:
                    h_arr[b] = nh
                    valid_arr[b] = 1
                    norm_arr[b] = wp.float64(0.0)
                    wp.atomic_max(cond, 0, 1)


@no_type_check
@wp.kernel
def chem_mb_commit_fsal(
    w: Stages,
    accepted_arr: wp.array(dtype=wp.int32),
):
    """Commit accepted candidate state and carry FSAL k1 <- k4 across boxes."""
    b, i = wp.tid()
    if accepted_arr[b] != 0:
        w.v[b, 0, i] = w.v[b, 1, i]
        w.v[b, 2, i] = w.v[b, 5, i]
