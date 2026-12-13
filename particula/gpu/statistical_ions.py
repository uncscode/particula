"""Staged Warp event races for explicit ions and statistical aerosols."""

# mypy: disable-error-code="valid-type"
from typing import no_type_check

import numpy as np
import warp as wp

from particula.dynamics.ions.attachment_table import centered_attachment_tables
from particula.dynamics.ions.coagulation import (
    NEGATIVE_ION_MASS,
    POSITIVE_ION_MASS,
)
from particula.dynamics.ions.statistical import DEPLETION_ROUNDOFF
from particula.gpu.dynamics.ion_attachment import ion_attachment_wp
from particula.gpu.kernels._statistical_coagulation import _ticket

_DEPLETION_ROUNDOFF = wp.constant(wp.float64(DEPLETION_ROUNDOFF))
_POSITIVE = wp.constant(wp.float64(POSITIVE_ION_MASS))
_NEGATIVE = wp.constant(wp.float64(NEGATIVE_ION_MASS))
_LIMIT = wp.constant(wp.uint64(2**64 - 1))
_ZERO = wp.constant(wp.float64(0.0))
_ONE = wp.constant(wp.float64(1.0))


@wp.struct
class _IonArrays:
    """Trial aerosol cohorts, separate ion counts, ledgers and RNG state."""

    mass: wp.array3d(dtype=wp.float64)
    count: wp.array2d(dtype=wp.float64)
    charge: wp.array2d(dtype=wp.int64)
    origin: wp.array2d(dtype=wp.int32)
    pools: wp.array2d(dtype=wp.float64)
    ledger: wp.array2d(dtype=wp.float64)
    keys: wp.array(dtype=wp.uint64)
    counters: wp.array(dtype=wp.uint64)
    density: wp.array(dtype=wp.float64)
    volume: wp.array(dtype=wp.float64)


@no_type_check
@wp.func
def _frequency(
    coefficient: wp.float64,
    left: wp.float64,
    right: wp.float64,
    volume: wp.float64,
):
    """Scale a binary collision rate by the inverse represented event count."""
    if left <= _ZERO or right <= _ZERO:
        return _ZERO
    return (
        coefficient
        * wp.max(left, right)
        * wp.max(_ONE, wp.min(left, right))
        / volume
    )


@no_type_check
@wp.func
def _build_prefix(
    stage: _IonArrays,
    box: int,
    production: wp.float64,
    recombination: wp.float64,
    omitted: int,
    tables: wp.array3d(dtype=wp.float64),
    prefix: wp.array2d(dtype=wp.float64),
):
    """Accumulate pair and attachment rates in stable polarity order (s⁻¹)."""
    volume = stage.volume[box]
    total = production * volume
    prefix[box, 0] = total
    total += _frequency(
        recombination, stage.pools[box, 0], stage.pools[box, 1], volume
    )
    prefix[box, 1] = total
    for slot in range(stage.count.shape[1]):
        count = stage.count[box, slot]
        for polarity in range(2):
            available = stage.pools[box, polarity]
            if available > _ZERO and count > _ZERO:
                wet_volume = wp.float64(0.0)
                for species in range(stage.density.shape[0]):
                    wet_volume += (
                        stage.mass[box, slot, species] / stage.density[species]
                    )
                radius = wp.pow(
                    wet_volume * wp.float64(0.238732414637843),
                    _ONE / wp.float64(3.0),
                )
                rate = ion_attachment_wp(
                    radius,
                    wp.float64(stage.charge[box, slot]),
                    1 - 2 * polarity,
                    omitted,
                    tables,
                )
                if rate < _ZERO:
                    return wp.float64(-1.0)
                total += _frequency(rate, available, count, volume)
            prefix[box, 2 + 2 * slot + polarity] = total
    return total


@no_type_check
@wp.func
def _valid_transfer(before: wp.float64, after: wp.float64, amount: wp.float64):
    """Ensure the signed count or mass change survives float64 rounding."""
    return (
        wp.isfinite(after)
        and after >= _ZERO
        and wp.abs((after - before) - amount)
        <= wp.abs(amount) * wp.float64(1.0e-10)
    )


@no_type_check
@wp.func
def _add(
    values: wp.array2d(dtype=wp.float64),
    box: int,
    column: int,
    amount: wp.float64,
):
    """Apply a checked count change with the NumPy depletion convention."""
    before = values[box, column]
    after = before + amount
    if after > _ZERO and after <= -amount * _DEPLETION_ROUNDOFF:
        after = wp.float64(0.0)
    values[box, column] = after
    return _valid_transfer(before, after, amount)


@no_type_check
@wp.func
def _apply(
    stage: _IonArrays, box: int, event: int, positive: int, negative: int
):
    """Stage one ion-pair source, recombination or weighted attachment."""
    if event == 0:
        return (
            _add(stage.pools, box, 0, _ONE)
            and _add(stage.pools, box, 1, _ONE)
            and _add(stage.ledger, box, 0, _ONE)
        )
    if event == 1:
        amount = wp.min(_ONE, wp.min(stage.pools[box, 0], stage.pools[box, 1]))
        return (
            _add(stage.pools, box, 0, -amount)
            and _add(stage.pools, box, 1, -amount)
            and _add(stage.pools, box, 2, amount)
            and _add(stage.ledger, box, 1, amount)
        )
    parent = (event - 2) // 2
    polarity = (event - 2) % 2
    transfer = wp.min(
        _ONE, wp.min(stage.pools[box, polarity], stage.count[box, parent])
    )
    if not (
        _add(stage.pools, box, polarity, -transfer)
        and _add(stage.count, box, parent, -transfer)
        and _add(stage.ledger, box, 2 + polarity, transfer)
    ):
        return False
    lane = positive if polarity == 0 else negative
    ion_mass = _POSITIVE if polarity == 0 else _NEGATIVE
    for daughter in range(stage.count.shape[1]):
        if stage.count[box, daughter] == _ZERO:
            for species in range(stage.density.shape[0]):
                stage.mass[box, daughter, species] = stage.mass[
                    box, parent, species
                ]
            before = stage.mass[box, daughter, lane]
            stage.mass[box, daughter, lane] += ion_mass
            charge = stage.charge[box, parent] + wp.int64(1 - 2 * polarity)
            stage.charge[box, daughter] = charge
            stage.origin[box, daughter] = -1
            stage.count[box, daughter] = transfer
            return wp.abs(charge) <= wp.int64(100) and _valid_transfer(
                before, stage.mass[box, daughter, lane], ion_mass
            )
    return False


@no_type_check
@wp.func
def _select_event(
    box: int,
    prefix: wp.array2d(dtype=wp.float64),
    draw: wp.float64,
    total: wp.float64,
):
    """Select the first cumulative rate above the draw, guarding roundoff."""
    for event in range(prefix.shape[1]):
        if prefix[box, event] > draw or prefix[box, event] == total:
            return event
    return prefix.shape[1] - 1


@no_type_check
@wp.kernel
def validate_ion_targets(
    stage: _IonArrays,
    positive: int,
    negative: int,
    status: wp.array(dtype=wp.int32),
):
    """Check live cores and LF2013 charges after upstream split operators."""
    box, slot = wp.tid()
    if stage.count[box, slot] <= _ZERO:
        return
    mass = wp.float64(0.0)
    for lane in range(stage.mass.shape[2]):
        if lane != positive and lane != negative:
            mass += stage.mass[box, slot, lane]
    if mass <= _ZERO:
        wp.atomic_max(status, box, 94)
    charge = stage.charge[box, slot]
    if charge < wp.int64(-100) or charge > wp.int64(100):
        wp.atomic_max(status, box, 95)


@no_type_check
@wp.kernel
def _advance(
    stage: _IonArrays,
    positive: int,
    negative: int,
    duration: wp.float64,
    production: wp.float64,
    recombination: wp.float64,
    omitted: int,
    max_events: int,
    tables: wp.array3d(dtype=wp.float64),
    prefix: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Simulate one independent ion event race per box."""
    box = wp.tid()
    if status[box] != 0:
        return
    elapsed = wp.float64(0.0)
    cursor = stage.counters[box]
    for event_count in range(max_events + 1):
        if elapsed >= duration:
            break
        total = _build_prefix(
            stage, box, production, recombination, omitted, tables, prefix
        )
        if total == _ZERO:
            break
        if total < _ZERO or not wp.isfinite(total) or cursor == _LIMIT:
            status[box] = 1
            return
        wait = -wp.log(_ONE - _ticket(stage.keys[box], cursor)) / total
        cursor += wp.uint64(1)
        if wait > duration - elapsed:
            break
        if event_count == max_events:
            status[box] = 2
            return
        if elapsed + wait <= elapsed or cursor == _LIMIT:
            status[box] = 3
            return
        elapsed += wait
        draw = _ticket(stage.keys[box], cursor) * total
        cursor += wp.uint64(1)
        event = _select_event(box, prefix, draw, total)
        if not _apply(stage, box, event, positive, negative):
            status[box] = 4
            return
    stage.counters[box] = cursor


def advance_ion_stage(
    stage,
    columns,
    duration,
    production,
    recombination,
    omitted,
    max_events,
    *,
    device,
    algorithm_mode="optimized",
):
    """Advance detached scratch on Warp and download only successful batches.

    Args:
        stage: Mutable NumPy cohort arrays and ion reservoirs.
        columns: Positive and negative dry material indices.
        duration: Physical elapsed seconds.
        production: Pairs per m³ per second.
        recombination: Recombination coefficient (m³/s).
        omitted: LF2013 repulsive-rate policy.
        max_events: Per-parcel work limit.
        device: Explicit Warp CPU or CUDA device.
        algorithm_mode: Implementation mode: ``"optimized"`` (default, cached
            per-slot radii/attachment rates and block-cooperative prefix) or
            ``"reference"`` (textbook single-thread per-event rebuild).
    """
    if not isinstance(device, str) or not (
        device == "cpu" or device.startswith("cuda:")
    ):
        raise ValueError("select numpy, cpu or cuda:N for statistical ions")
    if not isinstance(algorithm_mode, str) or algorithm_mode not in (
        "optimized",
        "reference",
    ):
        raise ValueError("algorithm_mode must be 'optimized' or 'reference'")
    target = wp.get_device(device)
    arrays = _IonArrays()
    for name, values in vars(stage).items():
        setattr(arrays, name, wp.array(values, device=target, copy=True))
    boxes, slots = stage.count.shape
    tables = wp.array(centered_attachment_tables(), device=target)
    prefix = wp.empty((boxes, 2 + 2 * slots), dtype=wp.float64, device=target)
    status = wp.zeros(boxes, dtype=wp.int32, device=target)
    if algorithm_mode == "optimized":
        from particula.gpu.kernels import _statistical_ions_opt as ion_opt

        cached_radius = wp.empty(
            (boxes, slots), dtype=wp.float64, device=target
        )
        cached_attach = wp.empty(
            (boxes, slots, 2), dtype=wp.float64, device=target
        )
        slice_w = wp.zeros(
            (boxes, ion_opt.BLOCK_DIM, 2), dtype=wp.float64, device=target
        )
        super_w = wp.zeros(
            (boxes, ion_opt.SUPER_DIM, 2), dtype=wp.float64, device=target
        )
        wp.launch_tiled(
            ion_opt.advance_ions_optimized_tiled,
            dim=[boxes],
            inputs=[
                arrays,
                *columns,
                wp.float64(duration),
                wp.float64(production),
                wp.float64(recombination),
                ("reject", "lower", "upper").index(omitted),
                max_events,
                tables,
                prefix,
                cached_radius,
                cached_attach,
                slice_w,
                super_w,
                status,
            ],
            block_dim=ion_opt.BLOCK_DIM,
            device=target,
        )
    else:
        wp.launch(
            _advance,
            dim=boxes,
            inputs=[
                arrays,
                *columns,
                wp.float64(duration),
                wp.float64(production),
                wp.float64(recombination),
                ("reject", "lower", "upper").index(omitted),
                max_events,
                tables,
                prefix,
                status,
            ],
            device=target,
        )
    failures = status.numpy()
    if np.any(failures == 2):
        raise RuntimeError("ion event budget exhausted")
    if np.any(failures):
        raise ValueError("invalid LF2013 rate, clock, counter or ion transfer")
    for name in (
        "mass",
        "count",
        "charge",
        "origin",
        "pools",
        "ledger",
        "counters",
    ):
        getattr(stage, name)[:] = getattr(arrays, name).numpy()
