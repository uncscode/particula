"""Optimized block-cooperative kernels for statistical LF2013 ion kinetics.

Uses parallel block initialization of wet radii, LF2013 attachment rates,
and 3-level prefix weights (slot -> 256 slices -> 16 super-slices), followed
by O(1)-per-event incremental updates and a lowest-free-slot hint whenever
active ion pools are at least 1. Falls back transparently to the exact
parallel scan for rare fractional ion pools (0 < pool < 1).
"""

# mypy: disable-error-code="valid-type"

from typing import no_type_check

import warp as wp

from particula.gpu.dynamics.ion_attachment import ion_attachment_wp
from particula.gpu.kernels._statistical_coagulation import _ticket
from particula.gpu.statistical_ions import (
    _LIMIT,
    _NEGATIVE,
    _ONE,
    _POSITIVE,
    _ZERO,
    _add,
    _IonArrays,
    _valid_transfer,
)

wp.set_module_options({"enable_backward": False})

BLOCK_DIM = 256
SUPER_DIM = 16
_UNCOMPUTED = wp.constant(wp.float64(-2.0))


@no_type_check
@wp.func
def _slot_radius(stage: _IonArrays, box: int, slot: int):
    """Compute volume-equivalent wet radius (m) for one occupied slot."""
    wet_volume = wp.float64(0.0)
    for species in range(stage.density.shape[0]):
        wet_volume += stage.mass[box, slot, species] / stage.density[species]
    return wp.pow(
        wet_volume * wp.float64(0.238732414637843),
        _ONE / wp.float64(3.0),
    )


@no_type_check
@wp.func
def _refresh_slice(
    box: int,
    slot: int,
    pol: int,
    slots: int,
    slice_len: int,
    event_rates: wp.array2d(dtype=wp.float64),
    slice_w: wp.array3d(dtype=wp.float64),
    super_w: wp.array3d(dtype=wp.float64),
) -> wp.float64:
    """Recompute one slice, its super-slice, and the box total drift-free."""
    s_idx = slot // slice_len
    s_begin = s_idx * slice_len
    s_end = wp.min(s_begin + slice_len, slots)
    s_sum = _ZERO
    for sl in range(s_begin, s_end):
        s_sum += event_rates[box, 2 + 2 * sl + pol]
    slice_w[box, s_idx, pol] = s_sum

    g_idx = s_idx // SUPER_DIM
    g_begin = g_idx * SUPER_DIM
    g_sum = _ZERO
    for s in range(g_begin, g_begin + SUPER_DIM):
        g_sum += slice_w[box, s, pol]
    super_w[box, g_idx, pol] = g_sum

    tot = _ZERO
    for g in range(SUPER_DIM):
        tot += super_w[box, g, pol]
    return tot


@no_type_check
@wp.func
def _init_polarity_parallel(
    box: int,
    tid: int,
    bdim: int,
    pol: int,
    slots: int,
    slice_len: int,
    omitted: int,
    stage: _IonArrays,
    tables: wp.array3d(dtype=wp.float64),
    event_rates: wp.array2d(dtype=wp.float64),
    cached_radius: wp.array2d(dtype=wp.float64),
    cached_attach: wp.array3d(dtype=wp.float64),
    slice_w: wp.array3d(dtype=wp.float64),
    super_w: wp.array3d(dtype=wp.float64),
) -> wp.int32:
    """Populate cached_attach, unscaled weights, slice_w and super_w."""
    bad = wp.int32(0)
    s = tid
    while s < BLOCK_DIM:
        s_begin = s * slice_len
        s_end = wp.min(s_begin + slice_len, slots)
        s_sum = _ZERO
        for sl in range(s_begin, s_end):
            cnt = stage.count[box, sl]
            if cnt > _ZERO:
                att = cached_attach[box, sl, pol]
                if att == _UNCOMPUTED:
                    att = ion_attachment_wp(
                        cached_radius[box, sl],
                        wp.float64(stage.charge[box, sl]),
                        1 - 2 * pol,
                        omitted,
                        tables,
                    )
                    cached_attach[box, sl, pol] = att
                if att < _ZERO:
                    bad = wp.int32(1)
                    event_rates[box, 2 + 2 * sl + pol] = _ZERO
                else:
                    w = att * wp.max(_ONE, cnt)
                    event_rates[box, 2 + 2 * sl + pol] = w
                    s_sum += w
            else:
                event_rates[box, 2 + 2 * sl + pol] = _ZERO
        slice_w[box, s, pol] = s_sum
        s += bdim
    any_bad = wp.tile_sum(wp.tile(bad))[0]
    if tid == 0:
        for g in range(SUPER_DIM):
            g_sum = _ZERO
            g_begin = g * SUPER_DIM
            for si in range(g_begin, g_begin + SUPER_DIM):
                g_sum += slice_w[box, si, pol]
            super_w[box, g, pol] = g_sum
    return any_bad


@no_type_check
@wp.func
def _apply_attachment_daughter(
    box: int,
    parent: int,
    pol: int,
    transfer: wp.float64,
    positive: int,
    negative: int,
    slots: int,
    omitted: int,
    have_pol0: int,
    have_pol1: int,
    free_hint: int,
    stage: _IonArrays,
    tables: wp.array3d(dtype=wp.float64),
    cached_radius: wp.array2d(dtype=wp.float64),
    cached_attach: wp.array3d(dtype=wp.float64),
) -> wp.vec2i:
    """Place daughter in first vacant slot >= free_hint; return (slot, code).

    code: 0=ok, 1=attachment table error, 4=capacity/transfer error.
    """
    daughter = int(-1)
    scan = free_hint
    while scan < slots:
        if stage.count[box, scan] == _ZERO:
            daughter = scan
            break
        scan += 1
    if daughter < 0:
        return wp.vec2i(-1, 4)
    lane = positive if pol == 0 else negative
    ion_mass = _POSITIVE if pol == 0 else _NEGATIVE
    for sp in range(stage.density.shape[0]):
        stage.mass[box, daughter, sp] = stage.mass[box, parent, sp]
    before = stage.mass[box, daughter, lane]
    stage.mass[box, daughter, lane] = before + ion_mass
    chg = stage.charge[box, parent] + wp.int64(1 - 2 * pol)
    stage.charge[box, daughter] = chg
    stage.origin[box, daughter] = -1
    stage.count[box, daughter] = transfer
    rad = _slot_radius(stage, box, daughter)
    cached_radius[box, daughter] = rad
    if not (
        wp.abs(chg) <= wp.int64(100)
        and _valid_transfer(before, stage.mass[box, daughter, lane], ion_mass)
    ):
        return wp.vec2i(daughter, 4)
    if have_pol0 != 0:
        a0 = ion_attachment_wp(rad, wp.float64(chg), 1, omitted, tables)
        cached_attach[box, daughter, 0] = a0
        if a0 < _ZERO:
            return wp.vec2i(daughter, 1)
    else:
        cached_attach[box, daughter, 0] = _UNCOMPUTED
    if have_pol1 != 0:
        a1 = ion_attachment_wp(rad, wp.float64(chg), -1, omitted, tables)
        cached_attach[box, daughter, 1] = a1
        if a1 < _ZERO:
            return wp.vec2i(daughter, 1)
    else:
        cached_attach[box, daughter, 1] = _UNCOMPUTED
    return wp.vec2i(daughter, 0)


@no_type_check
@wp.kernel
def advance_ions_optimized_tiled(  # noqa: C901
    stage: _IonArrays,
    positive: int,
    negative: int,
    duration: wp.float64,
    production: wp.float64,
    recombination: wp.float64,
    omitted: int,
    max_events: int,
    tables: wp.array3d(dtype=wp.float64),
    event_rates: wp.array2d(dtype=wp.float64),
    cached_radius: wp.array2d(dtype=wp.float64),
    cached_attach: wp.array3d(dtype=wp.float64),
    slice_w: wp.array3d(dtype=wp.float64),
    super_w: wp.array3d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Simulate one box's LF2013 ion race using incremental O(1) updates."""
    box, tid = wp.tid()
    if status[box] != 0 or duration <= _ZERO:
        return
    bdim = wp.block_dim()
    slots = stage.count.shape[1]
    slice_len = (slots + BLOCK_DIM - 1) // BLOCK_DIM
    if slice_len < 1:
        slice_len = 1

    # Parallel init of wet radii, uncomputed markers, live_end, and free_hint.
    end_loc = wp.int32(0)
    free_loc = wp.int32(slots)
    sl = tid
    while sl < slots:
        if stage.count[box, sl] > _ZERO:
            cached_radius[box, sl] = _slot_radius(stage, box, sl)
            if sl + 1 > end_loc:
                end_loc = sl + 1
        else:
            cached_radius[box, sl] = _ZERO
            if sl < free_loc:
                free_loc = sl
        cached_attach[box, sl, 0] = _UNCOMPUTED
        cached_attach[box, sl, 1] = _UNCOMPUTED
        event_rates[box, 2 + 2 * sl] = _ZERO
        event_rates[box, 2 + 2 * sl + 1] = _ZERO
        sl += bdim
    live_end = wp.tile_max(wp.tile(end_loc))[0]
    free_hint = wp.tile_min(wp.tile(free_loc))[0]

    volume = stage.volume[box]
    inv_vol = _ONE / volume
    elapsed = wp.float64(0.0)
    cursor = stage.counters[box]
    event_count = int(0)
    have_pol0 = int(0)
    have_pol1 = int(0)
    total_w0 = _ZERO
    total_w1 = _ZERO
    keep_going = int(1)

    while event_count <= max_events and keep_going != 0:
        init_mask_p = int(0)
        if tid == 0:
            if stage.pools[box, 0] > _ZERO and have_pol0 == 0:
                init_mask_p = init_mask_p | int(1)
            if stage.pools[box, 1] > _ZERO and have_pol1 == 0:
                init_mask_p = init_mask_p | int(2)
        init_mask = wp.tile_sum(wp.tile(init_mask_p if tid == 0 else int(0)))[0]

        # Lazily initialize polarity weights in parallel when pool > 0.
        if (init_mask & int(1)) != 0:
            bad0 = _init_polarity_parallel(
                box,
                tid,
                bdim,
                0,
                slots,
                slice_len,
                omitted,
                stage,
                tables,
                event_rates,
                cached_radius,
                cached_attach,
                slice_w,
                super_w,
            )
            if bad0 != 0:
                if tid == 0:
                    status[box] = 1
                keep_going = int(0)
            elif tid == 0:
                have_pol0 = int(1)
                total_w0 = _ZERO
                for g in range(SUPER_DIM):
                    total_w0 += super_w[box, g, 0]

        if keep_going != 0 and (init_mask & int(2)) != 0:
            bad1 = _init_polarity_parallel(
                box,
                tid,
                bdim,
                1,
                slots,
                slice_len,
                omitted,
                stage,
                tables,
                event_rates,
                cached_radius,
                cached_attach,
                slice_w,
                super_w,
            )
            if bad1 != 0:
                if tid == 0:
                    status[box] = 1
                keep_going = int(0)
            elif tid == 0:
                have_pol1 = int(1)
                total_w1 = _ZERO
                for g in range(SUPER_DIM):
                    total_w1 += super_w[box, g, 1]

        if keep_going != 0:
            # Fast incremental loop on tid == 0 while pools are 0 or >= 1 and
            # every positive pool is already initialized.
            next_action = int(0)  # 0=done, 1=need_init, 2=fractional_step
            if tid == 0:
                while event_count <= max_events:
                    if elapsed >= duration:
                        next_action = int(0)
                        break
                    p0 = stage.pools[box, 0]
                    p1 = stage.pools[box, 1]
                    if (p0 > _ZERO and have_pol0 == 0) or (
                        p1 > _ZERO and have_pol1 == 0
                    ):
                        next_action = int(1)
                        break
                    if (p0 > _ZERO and p0 < _ONE) or (p1 > _ZERO and p1 < _ONE):
                        next_action = int(2)
                        break

                    r_prod = production * volume
                    r_rec = (
                        recombination * p0 * p1 * inv_vol
                        if (p0 > _ZERO and p1 > _ZERO)
                        else _ZERO
                    )
                    s0 = p0 * inv_vol if p0 > _ZERO else _ZERO
                    s1 = p1 * inv_vol if p1 > _ZERO else _ZERO
                    total = r_prod + r_rec + s0 * total_w0 + s1 * total_w1
                    if total < _ZERO or not wp.isfinite(total):
                        status[box] = 1
                        next_action = int(0)
                        break
                    if total == _ZERO:
                        next_action = int(0)
                        break
                    if cursor == _LIMIT:
                        status[box] = 1
                        next_action = int(0)
                        break
                    wait = (
                        -wp.log(_ONE - _ticket(stage.keys[box], cursor)) / total
                    )
                    cursor += wp.uint64(1)
                    if wait > duration - elapsed:
                        next_action = int(0)
                        break
                    if event_count == max_events:
                        status[box] = 2
                        next_action = int(0)
                        break
                    if elapsed + wait <= elapsed or cursor == _LIMIT:
                        status[box] = 3
                        next_action = int(0)
                        break
                    elapsed += wait
                    draw = _ticket(stage.keys[box], cursor) * total
                    cursor += wp.uint64(1)

                    if r_prod > draw or r_prod == total:
                        ok = (
                            _add(stage.pools, box, 0, _ONE)
                            and _add(stage.pools, box, 1, _ONE)
                            and _add(stage.ledger, box, 0, _ONE)
                        )
                        if not ok:
                            status[box] = 4
                            next_action = int(0)
                            break
                    elif r_prod + r_rec > draw or r_prod + r_rec == total:
                        amt = _ONE
                        ok = (
                            _add(stage.pools, box, 0, -amt)
                            and _add(stage.pools, box, 1, -amt)
                            and _add(stage.pools, box, 2, amt)
                            and _add(stage.ledger, box, 1, amt)
                        )
                        if not ok:
                            status[box] = 4
                            next_action = int(0)
                            break
                    else:
                        prefix = r_prod + r_rec
                        win_g = SUPER_DIM - 1
                        for g in range(SUPER_DIM):
                            gr = (
                                s0 * super_w[box, g, 0]
                                + s1 * super_w[box, g, 1]
                            )
                            if prefix + gr > draw or prefix + gr == total:
                                win_g = g
                                break
                            prefix += gr
                        g_begin = win_g * SUPER_DIM
                        win_s = g_begin + SUPER_DIM - 1
                        for s_i in range(g_begin, g_begin + SUPER_DIM):
                            sr = (
                                s0 * slice_w[box, s_i, 0]
                                + s1 * slice_w[box, s_i, 1]
                            )
                            if prefix + sr > draw or prefix + sr == total:
                                win_s = s_i
                                break
                            prefix += sr
                        sb = win_s * slice_len
                        se = wp.min(sb + slice_len, slots)
                        parent = se - 1
                        pol = int(1)
                        found_ev = int(0)
                        for sl_i in range(sb, se):
                            r0 = s0 * event_rates[box, 2 + 2 * sl_i]
                            prefix += r0
                            if prefix > draw or prefix == total:
                                parent = sl_i
                                pol = int(0)
                                found_ev = int(1)
                                break
                            r1 = s1 * event_rates[box, 2 + 2 * sl_i + 1]
                            prefix += r1
                            if prefix > draw or prefix == total:
                                parent = sl_i
                                pol = int(1)
                                found_ev = int(1)
                                break
                        if found_ev == 0:
                            # Numerical rounding edge: fall back to last active.
                            parent = wp.max(0, live_end - 1)
                            pol = int(1) if s1 > _ZERO else int(0)
                        avail = stage.pools[box, pol]
                        transfer = wp.min(
                            _ONE, wp.min(avail, stage.count[box, parent])
                        )
                        if not (
                            _add(stage.pools, box, pol, -transfer)
                            and _add(stage.count, box, parent, -transfer)
                            and _add(stage.ledger, box, 2 + pol, transfer)
                        ):
                            status[box] = 4
                            next_action = int(0)
                            break
                        if (
                            stage.count[box, parent] == _ZERO
                            and parent < free_hint
                        ):
                            scan_start = parent
                            keep_hint = free_hint
                        else:
                            scan_start = free_hint
                            keep_hint = int(-1)
                        eval_pol0 = (
                            int(1)
                            if (have_pol0 != 0 and stage.pools[box, 0] > _ZERO)
                            else int(0)
                        )
                        eval_pol1 = (
                            int(1)
                            if (have_pol1 != 0 and stage.pools[box, 1] > _ZERO)
                            else int(0)
                        )
                        res = _apply_attachment_daughter(
                            box,
                            parent,
                            pol,
                            transfer,
                            positive,
                            negative,
                            slots,
                            omitted,
                            eval_pol0,
                            eval_pol1,
                            scan_start,
                            stage,
                            tables,
                            cached_radius,
                            cached_attach,
                        )
                        daughter = res[0]
                        err_code = res[1]
                        if err_code != 0:
                            status[box] = err_code
                            next_action = int(0)
                            break
                        if eval_pol0 == 0:
                            have_pol0 = int(0)
                        if eval_pol1 == 0:
                            have_pol1 = int(0)
                        if keep_hint >= 0:
                            free_hint = keep_hint
                        else:
                            free_hint = daughter + 1
                        if daughter + 1 > live_end:
                            live_end = daughter + 1

                        # Drift-free O(1) weight update for parent & daughter.
                        pc = stage.count[box, parent]
                        dc = stage.count[box, daughter]
                        if have_pol0 != 0:
                            event_rates[box, 2 + 2 * parent] = (
                                cached_attach[box, parent, 0] * wp.max(_ONE, pc)
                                if pc > _ZERO
                                else _ZERO
                            )
                            event_rates[box, 2 + 2 * daughter] = cached_attach[
                                box, daughter, 0
                            ] * wp.max(_ONE, dc)
                            total_w0 = _refresh_slice(
                                box,
                                parent,
                                0,
                                slots,
                                slice_len,
                                event_rates,
                                slice_w,
                                super_w,
                            )
                            if (daughter // slice_len) != (parent // slice_len):
                                total_w0 = _refresh_slice(
                                    box,
                                    daughter,
                                    0,
                                    slots,
                                    slice_len,
                                    event_rates,
                                    slice_w,
                                    super_w,
                                )
                        if have_pol1 != 0:
                            event_rates[box, 2 + 2 * parent + 1] = (
                                cached_attach[box, parent, 1] * wp.max(_ONE, pc)
                                if pc > _ZERO
                                else _ZERO
                            )
                            event_rates[box, 2 + 2 * daughter + 1] = (
                                cached_attach[box, daughter, 1]
                                * wp.max(_ONE, dc)
                            )
                            total_w1 = _refresh_slice(
                                box,
                                parent,
                                1,
                                slots,
                                slice_len,
                                event_rates,
                                slice_w,
                                super_w,
                            )
                            if (daughter // slice_len) != (parent // slice_len):
                                total_w1 = _refresh_slice(
                                    box,
                                    daughter,
                                    1,
                                    slots,
                                    slice_len,
                                    event_rates,
                                    slice_w,
                                    super_w,
                                )
                    event_count += 1

            action = wp.tile_sum(wp.tile(next_action if tid == 0 else int(0)))[
                0
            ]
            event_count = wp.tile_max(
                wp.tile(event_count if tid == 0 else int(0))
            )[0]
            if action == 0:
                keep_going = int(0)
            elif action == 2:
                # Rare fractional ion pool (0 < pool < 1): exact single step on
                # tid == 0 using cached_attach.
                frac_done = int(0)
                if tid == 0:
                    p0 = stage.pools[box, 0]
                    p1 = stage.pools[box, 1]
                    r_prod = production * volume
                    r_rec = (
                        recombination
                        * wp.max(p0, p1)
                        * wp.max(_ONE, wp.min(p0, p1))
                        * inv_vol
                        if (p0 > _ZERO and p1 > _ZERO)
                        else _ZERO
                    )
                    total = r_prod + r_rec
                    for sl_i in range(live_end):
                        cnt = stage.count[box, sl_i]
                        if cnt > _ZERO:
                            if p0 > _ZERO:
                                total += (
                                    cached_attach[box, sl_i, 0]
                                    * wp.max(p0, cnt)
                                    * wp.max(_ONE, wp.min(p0, cnt))
                                    * inv_vol
                                )
                            if p1 > _ZERO:
                                total += (
                                    cached_attach[box, sl_i, 1]
                                    * wp.max(p1, cnt)
                                    * wp.max(_ONE, wp.min(p1, cnt))
                                    * inv_vol
                                )
                    if total < _ZERO or not wp.isfinite(total):
                        status[box] = 1
                        frac_done = int(1)
                    elif total == _ZERO:
                        frac_done = int(1)
                    elif cursor == _LIMIT:
                        status[box] = 1
                        frac_done = int(1)
                    else:
                        wait = (
                            -wp.log(_ONE - _ticket(stage.keys[box], cursor))
                            / total
                        )
                        cursor += wp.uint64(1)
                        if wait > duration - elapsed:
                            frac_done = int(1)
                        elif event_count == max_events:
                            status[box] = 2
                            frac_done = int(1)
                        elif elapsed + wait <= elapsed or cursor == _LIMIT:
                            status[box] = 3
                            frac_done = int(1)
                        else:
                            elapsed += wait
                            draw = _ticket(stage.keys[box], cursor) * total
                            cursor += wp.uint64(1)
                            if r_prod > draw or r_prod == total:
                                if not (
                                    _add(stage.pools, box, 0, _ONE)
                                    and _add(stage.pools, box, 1, _ONE)
                                    and _add(stage.ledger, box, 0, _ONE)
                                ):
                                    status[box] = 4
                                    frac_done = int(1)
                            elif (
                                r_prod + r_rec > draw or r_prod + r_rec == total
                            ):
                                amt = wp.min(_ONE, wp.min(p0, p1))
                                if not (
                                    _add(stage.pools, box, 0, -amt)
                                    and _add(stage.pools, box, 1, -amt)
                                    and _add(stage.pools, box, 2, amt)
                                    and _add(stage.ledger, box, 1, amt)
                                ):
                                    status[box] = 4
                                    frac_done = int(1)
                            else:
                                prefix = r_prod + r_rec
                                parent = wp.max(0, live_end - 1)
                                pol = int(1) if p1 > _ZERO else int(0)
                                for sl_i in range(live_end):
                                    cnt = stage.count[box, sl_i]
                                    if cnt > _ZERO:
                                        if p0 > _ZERO:
                                            prefix += (
                                                cached_attach[box, sl_i, 0]
                                                * wp.max(p0, cnt)
                                                * wp.max(_ONE, wp.min(p0, cnt))
                                                * inv_vol
                                            )
                                            if prefix > draw or prefix == total:
                                                parent = sl_i
                                                pol = int(0)
                                                break
                                        if p1 > _ZERO:
                                            prefix += (
                                                cached_attach[box, sl_i, 1]
                                                * wp.max(p1, cnt)
                                                * wp.max(_ONE, wp.min(p1, cnt))
                                                * inv_vol
                                            )
                                            if prefix > draw or prefix == total:
                                                parent = sl_i
                                                pol = int(1)
                                                break
                                avail = stage.pools[box, pol]
                                transfer = wp.min(
                                    _ONE,
                                    wp.min(avail, stage.count[box, parent]),
                                )
                                if not (
                                    _add(stage.pools, box, pol, -transfer)
                                    and _add(
                                        stage.count, box, parent, -transfer
                                    )
                                    and _add(
                                        stage.ledger, box, 2 + pol, transfer
                                    )
                                ):
                                    status[box] = 4
                                    frac_done = int(1)
                                else:
                                    if (
                                        stage.count[box, parent] == _ZERO
                                        and parent < free_hint
                                    ):
                                        scan_start = parent
                                        keep_hint = free_hint
                                    else:
                                        scan_start = free_hint
                                        keep_hint = int(-1)
                                    eval_pol0 = (
                                        int(1)
                                        if (
                                            have_pol0 != 0
                                            and stage.pools[box, 0] > _ZERO
                                        )
                                        else int(0)
                                    )
                                    eval_pol1 = (
                                        int(1)
                                        if (
                                            have_pol1 != 0
                                            and stage.pools[box, 1] > _ZERO
                                        )
                                        else int(0)
                                    )
                                    res = _apply_attachment_daughter(
                                        box,
                                        parent,
                                        pol,
                                        transfer,
                                        positive,
                                        negative,
                                        slots,
                                        omitted,
                                        eval_pol0,
                                        eval_pol1,
                                        scan_start,
                                        stage,
                                        tables,
                                        cached_radius,
                                        cached_attach,
                                    )
                                    daughter = res[0]
                                    err_code = res[1]
                                    if err_code != 0:
                                        status[box] = err_code
                                        frac_done = int(1)
                                    else:
                                        if eval_pol0 == 0:
                                            have_pol0 = int(0)
                                        if eval_pol1 == 0:
                                            have_pol1 = int(0)
                                        if keep_hint >= 0:
                                            free_hint = keep_hint
                                        else:
                                            free_hint = daughter + 1
                                        if daughter + 1 > live_end:
                                            live_end = daughter + 1
                                        pc = stage.count[box, parent]
                                        dc = stage.count[box, daughter]
                                        if have_pol0 != 0:
                                            event_rates[box, 2 + 2 * parent] = (
                                                cached_attach[box, parent, 0]
                                                * wp.max(_ONE, pc)
                                                if pc > _ZERO
                                                else _ZERO
                                            )
                                            event_rates[
                                                box, 2 + 2 * daughter
                                            ] = cached_attach[
                                                box, daughter, 0
                                            ] * wp.max(_ONE, dc)
                                            total_w0 = _refresh_slice(
                                                box,
                                                parent,
                                                0,
                                                slots,
                                                slice_len,
                                                event_rates,
                                                slice_w,
                                                super_w,
                                            )
                                            if (daughter // slice_len) != (
                                                parent // slice_len
                                            ):
                                                total_w0 = _refresh_slice(
                                                    box,
                                                    daughter,
                                                    0,
                                                    slots,
                                                    slice_len,
                                                    event_rates,
                                                    slice_w,
                                                    super_w,
                                                )
                                        if have_pol1 != 0:
                                            event_rates[
                                                box, 2 + 2 * parent + 1
                                            ] = (
                                                cached_attach[box, parent, 1]
                                                * wp.max(_ONE, pc)
                                                if pc > _ZERO
                                                else _ZERO
                                            )
                                            event_rates[
                                                box, 2 + 2 * daughter + 1
                                            ] = cached_attach[
                                                box, daughter, 1
                                            ] * wp.max(_ONE, dc)
                                            total_w1 = _refresh_slice(
                                                box,
                                                parent,
                                                1,
                                                slots,
                                                slice_len,
                                                event_rates,
                                                slice_w,
                                                super_w,
                                            )
                                            if (daughter // slice_len) != (
                                                parent // slice_len
                                            ):
                                                total_w1 = _refresh_slice(
                                                    box,
                                                    daughter,
                                                    1,
                                                    slots,
                                                    slice_len,
                                                    event_rates,
                                                    slice_w,
                                                    super_w,
                                                )
                            if frac_done == 0:
                                event_count += 1
                fstop = wp.tile_sum(wp.tile(frac_done if tid == 0 else int(0)))[
                    0
                ]
                event_count = wp.tile_max(
                    wp.tile(event_count if tid == 0 else int(0))
                )[0]
                if fstop != 0:
                    keep_going = int(0)

    if tid == 0 and status[box] == 0:
        stage.counters[box] = cursor
