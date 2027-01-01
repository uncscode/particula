"""Fixed-address transport between statistical endpoints and event cohorts."""

# mypy: disable-error-code="valid-type"

from sys import float_info
from typing import no_type_check

import warp as wp

from particula.dynamics.nucleation.statistical_source import (
    SOURCE_GAS_DEBIT_RTOL,
)
from particula.gpu.kernels._statistical_coagulation import Cohorts
from particula.gpu.kernels._statistical_loss import _attenuate
from particula.gpu.warp_types import WarpParticleData
from particula.particles._statistical.packet_ops import MIN_POSITIVE_COUNT

_MIN_COUNT = wp.constant(wp.float64(MIN_POSITIVE_COUNT))
_MAX_COUNT = wp.constant(wp.float64(float_info.max))
_EXACT_CHARGE = wp.constant(wp.int64(2**53))
_MIN_EXACT_CHARGE = wp.constant(wp.int64(-(2**53)))
_POOL_LIMIT = wp.constant(wp.float64(2**52))
_MAX_ORIGIN = wp.constant(wp.int64(2**63 - 1))
_DEBIT_RTOL = wp.constant(wp.float64(SOURCE_GAS_DEBIT_RTOL))


@wp.struct
class Edges:
    """Endpoint pairs with row, template group, draws, resolution and origin."""

    particles: WarpParticleData
    labels: wp.array3d(dtype=wp.int64)
    pools: wp.array2d(dtype=wp.float64)
    counters: wp.array(dtype=wp.uint64)
    next_origin: wp.array(dtype=wp.int64)


@no_type_check
@wp.func
def _collision_group(live: Edges, box: int, slot: int, collision: bool):
    """Map a persistent origin to a bounded index for finite pair counts.

    Local template groups occupy the first half of the workspace. Exchange
    writes retained flanks first, so a returning fraction can use its local
    group even when the two flanks have grown to different masses.
    """
    group = live.labels[box, slot, 1]
    slots = live.labels.shape[1]
    if group >= wp.int64(0):
        return int(group)
    if collision and live.labels[box, slot, 0] == wp.int64(-3):
        nodes = live.particles
        for candidate in range(slot):
            if live.labels[box, candidate, 4] == live.labels[box, slot, 4] and (
                nodes.population[box, 2 * candidate] > wp.float64(0.0)
                or nodes.population[box, 2 * candidate + 1] > wp.float64(0.0)
            ):
                local_group = live.labels[box, candidate, 1]
                if local_group >= wp.int64(0):
                    return int(local_group)
                return slots + candidate
    return slots + slot


@no_type_check
@wp.func
def _stage_sidecars(live: Edges, trial: Edges, box: int):
    """Stage each box's random counter, free ions and shared origin range."""
    trial.counters[box] = live.counters[box]
    for lane in range(3):
        trial.pools[box, lane] = live.pools[box, lane]
    # One writer reserves a disjoint range for the later scatter kernel.
    if box == 0:
        stride = wp.int64(live.labels.shape[0]) * wp.int64(live.labels.shape[1])
        if (
            live.next_origin[0] < wp.int64(0)
            or live.next_origin[0] > _MAX_ORIGIN - stride
        ):
            trial.next_origin[0] = wp.int64(-1)
        else:
            trial.next_origin[0] = live.next_origin[0] + stride


@no_type_check
@wp.kernel
def gather(
    live: Edges,
    trial: Edges,
    state: Cohorts,
    point: wp.array2d(dtype=wp.bool),
    radius: wp.array2d(dtype=wp.float64),
    effective: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
    collision: bool,
    failure: wp.array(dtype=wp.int32),
):
    """Integrate flanks for event selection, retaining their origins."""
    box, slot = wp.tid()
    if failure[0] != 0:
        # Later scratch kernels may still launch during graph replay.
        state.count[box, slot] = wp.float64(0.0)
        if slot == 0:
            status[box] = 1
            trial.counters[box] = wp.uint64(0)
            for lane in range(3):
                trial.pools[box, lane] = wp.float64(0.0)
        return
    if slot == 0:
        _stage_sidecars(live, trial, box)
    nodes = live.particles
    left = slot * 2
    first = nodes.population[box, left]
    second = nodes.population[box, left + 1]
    total = first + second
    state.count[box, slot] = total
    state.origin[box, slot] = -1
    point[box, slot] = True
    if total == wp.float64(0.0):
        return
    state.origin[box, slot] = slot
    state.subgroup[box, slot] = _collision_group(live, box, slot, collision)
    member = left if first > wp.float64(0.0) else left + 1
    state.charge[box, slot] = wp.int64(nodes.charge[box, member])
    wet = wp.float64(0.0)
    volume = wp.float64(0.0)
    for lane in range(nodes.masses.shape[2]):
        low = nodes.masses[box, left, lane]
        high = nodes.masses[box, left + 1, lane]
        mass = low * (first / total) + high * (second / total)
        if first > wp.float64(0.0) and second > wp.float64(0.0) and low != high:
            point[box, slot] = False
        state.mass[box, slot, lane] = mass
        wet += mass
        volume += mass / nodes.density[lane]
    if (
        volume <= wp.float64(0.0)
        or not wp.isfinite(volume)
        or not wp.isfinite(total)
    ):
        wp.atomic_max(status, box, 1)
        return
    radius[box, slot] = wp.cbrt(volume / wp.float64(4.1887902047863905))
    effective[box, slot] = wet / volume


@no_type_check
@wp.func
def _survive(
    live: Edges,
    trial: Edges,
    box: int,
    slot: int,
    origin: int,
    total: wp.float64,
    charge: wp.int64,
    failure: wp.array(dtype=wp.int32),
):
    """Preserve shape and composition while changing multiplicity."""
    for field in range(live.labels.shape[2]):
        trial.labels[box, slot, field] = live.labels[box, origin, field]
    left = live.particles.population[box, 2 * origin]
    right = live.particles.population[box, 2 * origin + 1]
    previous = left + right
    # Each active end of a split flank carries at least a third of its
    # members. Near the floor, scale the smaller end directly so rounding
    # the larger one cannot push a legal remainder below the minimum.
    near_floor = total <= wp.float64(4.0) * _MIN_COUNT
    first = 1 if near_floor and right < left else 0
    scaled_first = wp.float64(0.0)
    for position in range(2):
        endpoint = (first + position) % 2
        source = 2 * origin + endpoint
        target = 2 * slot + endpoint
        before = live.particles.population[box, source]
        if before > wp.float64(0.0):
            # An integer binomial survivor count must remain integral for the
            # next draw. Assign the remainder to the last active endpoint.
            after = before
            if previous != total:
                if near_floor:
                    # Split and subtract in binary-scaled units as in native
                    # loss. Rounding the first half to a physical count too
                    # soon can put the other half below the floor at a tie.
                    scaled_total = total / _MIN_COUNT
                    if position == 0:
                        scaled_first = scaled_total * (before / previous)
                        after = scaled_first * _MIN_COUNT
                    else:
                        after = (scaled_total - scaled_first) * _MIN_COUNT
                elif position == 0:
                    after = total * (before / previous)
                else:
                    after = (
                        total
                        - trial.particles.population[box, 2 * slot + first]
                    )
            if not wp.isfinite(after) or after < _MIN_COUNT:
                wp.atomic_max(failure, 0, 92)
                return
            trial.particles.population[box, target] = after
            trial.particles.charge[box, target] = wp.float64(charge)
            for lane in range(live.particles.masses.shape[2]):
                trial.particles.masses[box, target, lane] = (
                    live.particles.masses[box, source, lane]
                )


@no_type_check
@wp.func
def _check_inventories(
    live: Edges,
    box: int,
    next_origin: wp.int64,
    failure: wp.array(dtype=wp.int32),
):
    """Report exhausted product identifiers or invalid free ion counts."""
    if next_origin < wp.int64(0):
        wp.atomic_max(failure, 0, 96)
    for lane in range(3):
        if live.pools[box, lane] > _POOL_LIMIT or not wp.isfinite(
            live.pools[box, lane]
        ):
            wp.atomic_max(failure, 0, 92)


@no_type_check
@wp.kernel
def scatter(
    live: Edges,
    trial: Edges,
    state: Cohorts,
    role: int,
    status: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    """Scale survivor endpoint counts and append new exact point products."""
    if failure[0] != 0:
        return
    box, slot = wp.tid()
    total = state.count[box, slot]
    if slot == 0:
        _check_inventories(trial, box, trial.next_origin[0], failure)
    if status[box] == 94 or status[box] == 95:
        wp.atomic_max(failure, 0, status[box])
        return
    if (
        status[box] != 0
        or not wp.isfinite(total)
        or (total != wp.float64(0.0) and total < _MIN_COUNT)
    ):
        wp.atomic_max(failure, 0, 92)
        return
    if total == wp.float64(0.0):
        return
    origin = state.origin[box, slot]
    charge = state.charge[box, slot]
    if charge > _EXACT_CHARGE or charge < _MIN_EXACT_CHARGE:
        wp.atomic_max(failure, 0, 92)
        return
    if origin < 0:
        trial.labels[box, slot, 0] = -wp.int64(role)
        trial.labels[box, slot, 1] = wp.int64(-1)
        trial.labels[box, slot, 2] = wp.int64(1)
        trial.labels[box, slot, 3] = wp.int64(1)
        # The template group sentinel -1 describes provenance only.
        # Each new point owns a unique origin, including reused slots.
        trial.labels[box, slot, 4] = (
            trial.next_origin[0]
            - wp.int64(state.count.shape[0] - box)
            * wp.int64(state.count.shape[1])
            + wp.int64(slot)
        )
        peak = 2 * slot + 1
        trial.particles.population[box, peak] = total
        trial.particles.charge[box, peak] = wp.float64(charge)
        for lane in range(live.particles.masses.shape[2]):
            trial.particles.masses[box, peak, lane] = state.mass[
                box, slot, lane
            ]
        return
    _survive(live, trial, box, slot, origin, total, charge, failure)


@no_type_check
@wp.kernel
def publish(
    live: Edges,
    trial: Edges,
    transport: bool,
    failure: wp.array(dtype=wp.int32),
):
    """Commit endpoints and continuation state only after all boxes passed."""
    if failure[0] != 0:
        return
    box, slot = wp.tid()
    if slot == 0:
        for lane in range(3):
            live.pools[box, lane] = trial.pools[box, lane]
        if not transport:
            live.counters[box] = trial.counters[box]
            if box == 0:
                live.next_origin[0] = trial.next_origin[0]
    for field in range(live.labels.shape[2]):
        live.labels[box, slot, field] = trial.labels[box, slot, field]
    for endpoint in range(2):
        index = 2 * slot + endpoint
        live.particles.population[box, index] = trial.particles.population[
            box, index
        ]
        live.particles.charge[box, index] = trial.particles.charge[box, index]
        for lane in range(live.particles.masses.shape[2]):
            live.particles.masses[box, index, lane] = trial.particles.masses[
                box, index, lane
            ]


@no_type_check
@wp.kernel
def validate_source_debit(
    concentration: wp.array2d(dtype=wp.float64),
    removal: wp.array2d(dtype=wp.float64),
    event_mass: wp.array(dtype=wp.float64),
    admitted: wp.array(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    """Reject a rounded or unrepresentable gas debit before admitting points.

    Compare the actual change in kg/m³ to the requested debit for every
    vapor. The kernel boundary keeps all gas lanes unchanged on failure.
    """
    if failure[0] != 0:
        return
    box = wp.tid()
    if invalid[0] != 0 or invalid[1] != 0:
        wp.atomic_max(failure, 0, 92)
        admitted[box] = wp.float64(0.0)
        return
    for lane in range(removal.shape[1]):
        before = concentration[box, lane]
        requested = removal[box, lane]
        remaining = before - requested
        if (
            not wp.isfinite(remaining)
            or remaining < wp.float64(0.0)
            or wp.abs((before - remaining) - requested)
            > _DEBIT_RTOL * requested
            or (
                admitted[box] > wp.float64(0.0)
                and event_mass[lane] > wp.float64(0.0)
                and requested == wp.float64(0.0)
            )
        ):
            wp.atomic_max(failure, 0, 97)
            admitted[box] = wp.float64(0.0)
            return


@no_type_check
@wp.kernel
def debit_source(
    concentration: wp.array2d(dtype=wp.float64),
    removal: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    """Apply the validated debit only for successfully admitted points."""
    box, lane = wp.tid()
    if failure[0] == 0 and status[box] == 0:
        concentration[box, lane] -= removal[box, lane]


@no_type_check
@wp.func
def _transfer_group(edges: Edges, box: int, slot: int):
    """Keep the fitted donor address for checkpoint validation."""
    group = edges.labels[box, slot, 1]
    if group < wp.int64(0):
        return group
    return (
        wp.int64(-2) - wp.int64(box) * wp.int64(edges.labels.shape[1]) - group
    )


@no_type_check
@wp.func
def _matches(
    live: Edges,
    trial: Edges,
    donor: int,
    receiver: int,
    source: int,
    target: int,
):
    """Combine only identical charged flanks of matching resolution."""
    if live.labels[donor, source, 4] != trial.labels[receiver, target, 4]:
        return False
    if live.labels[donor, source, 3] != trial.labels[receiver, target, 3]:
        return False
    for endpoint in range(2):
        left = 2 * source + endpoint
        right = 2 * target + endpoint
        if (
            live.particles.charge[donor, left]
            != trial.particles.charge[receiver, right]
        ):
            return False
        for lane in range(live.particles.masses.shape[2]):
            if (
                live.particles.masses[donor, left, lane]
                != trial.particles.masses[receiver, right, lane]
            ):
                return False
    return True


@no_type_check
@wp.func
def _destination(
    live: Edges, trial: Edges, donor: int, receiver: int, source: int, used: int
):
    """Find an exact incoming match or use the next available slot."""
    target = used
    if donor != receiver:
        for candidate in range(used):
            if _matches(live, trial, donor, receiver, source, candidate):
                target = candidate
                break
    return target


@no_type_check
@wp.func
def _receive(
    live: Edges,
    trial: Edges,
    donor: int,
    receiver: int,
    source: int,
    used: int,
    share: wp.float64,
):
    """Keep local rows first, adding physical counts from a frozen donor."""
    target = _destination(live, trial, donor, receiver, source, used)
    if target >= trial.labels.shape[1]:
        return int(-1)
    if target == used:
        for field in range(live.labels.shape[2]):
            trial.labels[receiver, target, field] = live.labels[
                donor, source, field
            ]
        if donor != receiver:
            trial.labels[receiver, target, 0] = wp.int64(-3)
            trial.labels[receiver, target, 1] = _transfer_group(
                live, donor, source
            )
    for endpoint in range(2):
        left = 2 * source + endpoint
        right = 2 * target + endpoint
        amount = share * live.particles.population[donor, left]
        updated = trial.particles.population[receiver, right] + amount
        if not wp.isfinite(updated) or (
            live.particles.population[donor, left] > wp.float64(0.0)
            and amount == wp.float64(0.0)
        ):
            return int(-1)
        trial.particles.population[receiver, right] = updated
        trial.particles.charge[receiver, right] = live.particles.charge[
            donor, left
        ]
        for lane in range(live.particles.masses.shape[2]):
            trial.particles.masses[receiver, right, lane] = (
                live.particles.masses[donor, left, lane]
            )
    return wp.max(target + 1, used)


@no_type_check
@wp.func
def _transfer_pools(
    live: Edges, trial: Edges, receiver: int, donor: int, share: wp.float64
):
    """Reject an unrepresentable free ion inventory before publication."""
    for lane in range(3):
        total = trial.pools[receiver, lane] + share * live.pools[donor, lane]
        if not wp.isfinite(total) or total > _POOL_LIMIT:
            return False
        trial.pools[receiver, lane] = total
    return True


@no_type_check
@wp.func
def _subgroup_total(trial: Edges, receiver: int, used: int, origin: wp.int64):
    """Sum flanks in snapshot order, including fractions returning home."""
    total = wp.float64(0.0)
    for slot in range(used):
        if trial.labels[receiver, slot, 4] == origin:
            total += (
                trial.particles.population[receiver, 2 * slot]
                + trial.particles.population[receiver, 2 * slot + 1]
            )
    return total


@no_type_check
@wp.func
def _valid_staged_count(trial: Edges, box: int, slot: int, slots: int):
    """Check one completed flank and its subgroup after counts combine."""
    left = trial.particles.population[box, 2 * slot]
    right = trial.particles.population[box, 2 * slot + 1]
    total = left + right
    if (
        not wp.isfinite(total)
        or (left > wp.float64(0.0) and left < _MIN_COUNT)
        or (right > wp.float64(0.0) and right < _MIN_COUNT)
    ):
        return False
    # If every flank is below this bound, even one shared origin uses at
    # most half the float64 range. Scan by origin only for extreme counts.
    if total > _MAX_COUNT * wp.float64(0.5) / wp.float64(slots):
        origin = trial.labels[box, slot, 4]
        return wp.isfinite(_subgroup_total(trial, box, slots, origin))
    return True


@no_type_check
@wp.kernel
def validate_birth_counts(trial: Edges, failure: wp.array(dtype=wp.int32)):
    """Check matching points after all flanks have finished scattering."""
    box, slot = wp.tid()
    if failure[0] == 0 and not _valid_staged_count(
        trial, box, slot, trial.labels.shape[1]
    ):
        wp.atomic_max(failure, 0, 92)


@no_type_check
@wp.func
def _check_exchange_counts(
    trial: Edges, receiver: int, used: int, failure: wp.array(dtype=wp.int32)
):
    """Check each occupied slot after matching flanks combine."""
    for slot in range(used):
        if not _valid_staged_count(trial, receiver, slot, used):
            wp.atomic_max(failure, 0, 93)
            return


@no_type_check
@wp.kernel
def exchange(
    live: Edges,
    trial: Edges,
    order: wp.array(dtype=wp.int32),
    matrix: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Transfer extensive endpoint and free ion counts without cascading."""
    if failure[0] != 0:
        return
    receiver = wp.tid()
    used = int(0)
    for position in range(-1, order.shape[0]):
        donor = receiver
        if position >= 0:
            donor = order[position]
            if donor == receiver:
                continue
        share = matrix[receiver, donor]
        if share > wp.float64(0.0):
            if not _transfer_pools(live, trial, receiver, donor, share):
                wp.atomic_max(failure, 0, 93)
                return
            for slot in range(live.labels.shape[1]):
                if live.particles.population[
                    donor, slot * 2
                ] + live.particles.population[donor, slot * 2 + 1] > wp.float64(
                    0.0
                ):
                    used = _receive(
                        live, trial, donor, receiver, slot, used, share
                    )
                    if used < 0:
                        wp.atomic_max(failure, 0, 93)
                        return
    _check_exchange_counts(trial, receiver, used, failure)


@no_type_check
@wp.kernel
def attenuate(
    amount: wp.array2d(dtype=wp.float64),
    depth: wp.float64,
    failure: wp.array(dtype=wp.int32),
):
    """Dilute a concentration or physical count by the same survival law."""
    if failure[0] != 0:
        return
    box, lane = wp.tid()
    amount[box, lane] = _attenuate(amount[box, lane], depth)


@no_type_check
@wp.kernel
def cleanup(pools: wp.array2d(dtype=wp.float64)):
    """Export neutral pairs after the positive interval's ion events."""
    box = wp.tid()
    pools[box, 2] = wp.float64(0.0)


@no_type_check
@wp.kernel
def check_domain(
    precursor: wp.array(dtype=wp.float64),
    temperature: wp.array(dtype=wp.float64),
    saturation: wp.array2d(dtype=wp.float64),
    lane: int,
    lower: wp.float64,
    upper: wp.float64,
    minimum: wp.float64,
    maximum: wp.float64,
    ceiling: wp.float64,
    invalid: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    """Recheck the birth law after earlier operators change local forcing."""
    if failure[0] != 0:
        return
    box = wp.tid()
    if precursor[box] > wp.float64(0.0) and (
        precursor[box] < lower
        or precursor[box] > upper
        or temperature[box] < minimum
        or temperature[box] > maximum
        or (ceiling >= wp.float64(0.0) and saturation[box, lane] > ceiling)
    ):
        wp.atomic_max(invalid, 0, 1)
