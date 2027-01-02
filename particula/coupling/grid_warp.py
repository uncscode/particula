"""Float64 Warp operations for prescribed field sampling and transport."""

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from particula.execution._condensation_ode_kernels import (
    FloatMatrix,
    FloatTensor,
    FloatVector,
    IntVector,
)
from particula.flow._sampling_warp import (
    profile_sample as profile_sample,
)
from particula.flow._sampling_warp import (
    uniform_sample as uniform_sample,
)

_EXPOSURE_DIGITS = wp.constant(10)
# Allow four upward float64 spacings for rounding the exposure,
# fraction and preliminary cell product around twice the minimum normal.
_TRANSFER_LIMIT_KG = 2.0**-1021 + 8 * 2.0**-1074
_TRANSFER_LIMIT = wp.constant(wp.float64(_TRANSFER_LIMIT_KG))

if TYPE_CHECKING:
    IntMatrix = Any
    Keys = Any
    Index3 = Any
    Position3 = Any
    F = Any
    _Exposure = Any
else:
    IntMatrix = wp.array2d(dtype=wp.int32)
    Keys = wp.array(dtype=wp.uint64)
    Index3 = wp.vec3i
    Position3 = wp.vec3d
    F = wp.float64
    _Exposure = wp.types.vector(length=1 + _EXPOSURE_DIGITS, dtype=wp.float64)


def _array(values, device, dtype=F):
    return wp.array(np.ascontiguousarray(values), dtype=dtype, device=device)


_MIN_NORMAL = wp.constant(wp.float64(2.0**-1022))
_FACE_SCALE = wp.constant(wp.float64(2.0**540))


@wp.func
def _face_amount(transfer: F, measure: F, inventory: F, steps: F):
    """Apply the same scaled small-fraction calculation as NumPy."""
    if transfer == F(0.0):
        return F(0.0)
    fraction = transfer / measure / steps
    if fraction < _MIN_NORMAL:
        scaled = (transfer * _FACE_SCALE) / (measure / _FACE_SCALE)
        return scaled * (inventory / _FACE_SCALE) / steps / _FACE_SCALE
    return fraction * inventory


@wp.func
def _gather(
    i: int,
    j: int,
    nb: IntMatrix,
    incoming: FloatMatrix,
    outgoing: FloatMatrix,
    volume: FloatVector,
    inlet: FloatTensor,
    old: FloatMatrix,
    updated: FloatMatrix,
    imports: FloatMatrix,
    exports: FloatMatrix,
    steps: F,
):
    """Gather one conservative substep per cell and inventory lane."""
    retain = F(1.0)
    gain = F(0.0)
    for side in range(6):
        neighbor = nb[i, side]
        frac = outgoing[i, side] / volume[i] / steps
        retain -= frac
        if neighbor >= 0:
            gain += _face_amount(
                incoming[i, side], volume[neighbor], old[neighbor, j], steps
            )
        else:
            added = (incoming[i, side] / steps) * inlet[i, side, j]
            gain += added
            imports[i, j] += added
            exports[i, j] += _face_amount(
                outgoing[i, side], volume[i], old[i, j], steps
            )
    updated[i, j] = old[i, j] * retain + gain


@wp.kernel
def transport(
    nb: IntMatrix,
    incoming: FloatMatrix,
    outgoing: FloatMatrix,
    volume: FloatVector,
    inlet: FloatTensor,
    old: FloatMatrix,
    updated: FloatMatrix,
    imports: FloatMatrix,
    exports: FloatMatrix,
):
    """Gather face transfers already expressed per substep."""
    i, j = wp.tid()  # type: ignore[misc]  # two-dimensional launch
    _gather(
        i,
        j,
        nb,
        incoming,
        outgoing,
        volume,
        inlet,
        old,
        updated,
        imports,
        exports,
        F(1.0),
    )


@wp.kernel
def transport_interval(
    nb: IntMatrix,
    incoming: FloatMatrix,
    outgoing: FloatMatrix,
    volume: FloatVector,
    inlet: FloatTensor,
    old: FloatMatrix,
    updated: FloatMatrix,
    imports: FloatMatrix,
    exports: FloatMatrix,
    steps: F,
):
    """Gather one equal share of the supplied interval's face transfers.

    For indivisible subnormal inflows, GridRun supplies the rounded
    substep inlet amount and a unit multiplier after division by steps.
    """
    i, j = wp.tid()  # type: ignore[misc]  # two-dimensional launch
    _gather(
        i,
        j,
        nb,
        incoming,
        outgoing,
        volume,
        inlet,
        old,
        updated,
        imports,
        exports,
        steps,
    )


@wp.kernel
def check_inventory(
    state: FloatMatrix,
    imports: FloatMatrix,
    exports: FloatMatrix,
    gases: int,
    bins: int,
    materials: int,
    mass_sum_limit: F,
    status: IntVector,
):
    """Mirror the host inventory checks and report only a failure code."""
    i = wp.tid()
    for j in range(state.shape[1]):
        if (
            not wp.isfinite(state[i, j])
            or state[i, j] < F(0.0)
            or not wp.isfinite(imports[i, j])
            or not wp.isfinite(exports[i, j])
        ):
            wp.atomic_max(status, 0, 1)
            return
    for b in range(bins):
        count = state[i, gases + b]
        positive = int(0)
        total = F(0.0)
        for m in range(materials):
            mass = state[i, gases + bins + b * materials + m]
            if mass > F(0.0):
                positive += 1
                if count > F(0.0):
                    individual = mass / count
                    total += individual
                    if individual == F(0.0):
                        wp.atomic_max(status, 0, 3)
        if not wp.isfinite(total) or (positive > 2 and total > mass_sum_limit):
            wp.atomic_max(status, 0, 3)
        if (positive > 0) != (count > F(0.0)):
            wp.atomic_max(status, 0, 2)


@wp.func
def _deposit(state: FloatMatrix, i: int, gas: int, material: int, fraction: F):
    amount = fraction * state[i, gas]
    state[i, gas] -= amount
    state[i, material] += amount


@wp.kernel
def uptake(
    state: FloatMatrix,
    gas: int,
    number: int,
    material: int,
    fraction: F,
):
    """Transfer a supplied fraction for positive count in a validated field.

    This kernel subtracts the transfer from the gas. A fraction rounded
    to one leaves zero gas. Use GridRun with Uptake to resolve small
    surviving masses from a first-order rate and interval duration.
    """
    i = wp.tid()  # Scalar index for a one-dimensional launch.
    if state[i, number] > F(0.0):
        _deposit(state, i, gas, material, fraction)  # type: ignore[arg-type]


_MIN_PRODUCT = wp.constant(wp.float64(2.0**-1074))
_RADIX = wp.constant(wp.float64(2.0**24))
_Columns = wp.types.vector(length=5 + _EXPOSURE_DIGITS, dtype=wp.float64)
_TWO53 = wp.constant(wp.float64(2.0**53))
_TWO54 = wp.constant(wp.float64(2.0**54))
_Powers = wp.types.vector(length=10, dtype=wp.float64)
_POWERS = wp.constant(_Powers(*(2.0 ** (1 << i) for i in range(10))))


@wp.func
def _weak_product(gas: F, exposure: _Exposure, scale: F):
    """Round the smaller mass once, at its local float64 spacing."""
    unit = _MIN_PRODUCT
    # When scale > 1 the multiplier is 2**53. For gas >= 1 kg,
    # reduced is then at least 0.5 and we can enlarge the unit
    # immediately. For smaller gas, scaling first preserves its bits.
    if gas >= F(1.0):
        unit = unit * scale
    else:
        gas = gas * scale
    # Divide first to avoid overflow. Any underflow implies zero
    # transfer. Normalize to [2**53, 2**54) unless unit is minimal.
    reduced = (gas / _TWO54) * exposure[0]
    for step in range(10):
        power = _POWERS[9 - step]
        if reduced >= power * F(0.5):
            reduced = reduced / power
            unit = unit * power
    scaled = reduced * _TWO54
    if scaled < F(0.5):
        return F(0.0)
    # Six base-2**24 digits (powers 2 to -3) hold scaled exactly.
    # More exposure digits add columns, not terms per column. Six
    # 48-bit products plus the incoming carry still fit in 51 bits.
    columns = _Columns()
    rest = scaled / _RADIX / _RADIX
    for i in range(6):
        digit = wp.floor(rest)
        rest = (rest - digit) * _RADIX
        for j in range(_EXPOSURE_DIGITS):
            columns[i + j] += digit * exposure[j + 1]
    # The first two columns are integral. Carry the fractional columns
    # upward with ceil to preserve the direction of every midpoint.
    carry = F(0.0)
    for k in range(_EXPOSURE_DIGITS + 2):
        carry = wp.ceil((columns[_EXPOSURE_DIGITS + 4 - k] + carry) / _RADIX)
    high = columns[0] * _RADIX
    tail = (columns[2] + carry) / _RADIX
    upper = columns[1] + wp.ceil(tail)
    # The product rounds down on ties. Above 2**53 the spacing
    # doubles, so round the ceiling down to an even integer. Compare
    # before adding high to avoid losing the deciding low bit.
    if upper > _TWO53 - high:
        low = F(2.0) * wp.floor(upper * F(0.5))
    else:
        low = columns[1] + wp.ceil(tail - F(0.5))
    return (high + low) * unit


@wp.kernel
def _uptake_occupied(
    state: FloatMatrix,
    gas: int,
    number: int,
    material: int,
    retain: bool,
    fraction: F,
    scale: F,
    exposure: _Exposure,
    first: int,
    stop: int,
):
    """Require both count and existing material in the destination bin."""
    i = wp.tid()  # Scalar index for a one-dimensional launch.
    if state[i, number] <= F(0.0):
        return
    for lane in range(first, stop):
        if state[i, lane] > F(0.0):
            if retain:
                initial = state[i, gas]
                if exposure[0] > F(0.0):
                    # Only the packed survivor needs the extra scale.
                    remaining = initial * fraction
                    if initial <= F(2.0) * _MIN_NORMAL:
                        remaining = _weak_product(initial, exposure, scale)
                else:
                    remaining = initial * fraction * scale
                state[i, gas] = remaining
                state[i, material] += initial - remaining
            elif (
                exposure[0] > F(0.0)
                and state[i, gas] * fraction <= _TRANSFER_LIMIT
            ):
                amount = _weak_product(state[i, gas], exposure, scale)
                state[i, gas] -= amount
                state[i, material] += amount
            else:
                _deposit(state, i, gas, material, fraction)  # type: ignore[arg-type]
            return


# Typed constants prevent Warp from narrowing Python literals in device code.
_MIX_FIRST = wp.constant(wp.uint64(0xBF58476D1CE4E5B9))
_MIX_SECOND = wp.constant(wp.uint64(0x94D049BB133111EB))
_TWO_PI = wp.constant(wp.float64(2.0 * np.pi))


@wp.func
def _mix64(x: wp.uint64):
    # SplitMix64 finalizer; unsigned arithmetic wraps on both devices.
    x = (wp.bit_xor(x, wp.rshift(x, wp.uint64(30)))) * _MIX_FIRST
    x = (wp.bit_xor(x, wp.rshift(x, wp.uint64(27)))) * _MIX_SECOND
    return wp.bit_xor(x, wp.rshift(x, wp.uint64(31)))


@wp.func
def _uniform_draw(key: wp.uint64, interval: int, step: int, lane: int):
    counter = wp.bit_or(
        wp.lshift(wp.uint64(interval), wp.uint64(32)), wp.uint64(step)
    )
    bits = _mix64(_mix64(wp.bit_xor(key, counter)) + wp.uint64(lane))
    # Midpoints of equal 52-bit bins are strictly inside (0,1).
    return (F(wp.rshift(bits, wp.uint64(12))) + F(0.5)) * F(
        2.220446049250313e-16
    )


@wp.func
def _normal_draw(key: wp.uint64, interval: int, step: int, axis: int):
    u = _uniform_draw(key, interval, step, 2 * axis)
    v = _uniform_draw(key, interval, step, 2 * axis + 1)
    return wp.sqrt(F(-2.0) * wp.log(u)) * wp.cos(_TWO_PI * v)


@wp.func
def _contact_time(start: F, residual: F, elapsed: F, end: F):
    """Add an interior flight to the split substep clock in seconds."""
    total = start + elapsed
    if not wp.isfinite(total):
        # Only positive overflow is possible. Avoid inf - inf below.
        return end
    # FastTwoSum recovers the rounding error by subtracting the larger
    # operand first. Adding the residual directly to elapsed can erase
    # which side of a clock midpoint the contact is on.
    if wp.abs(start) >= elapsed:
        error = elapsed - (total - start)
    else:
        error = start - (total - elapsed)
    return wp.clamp(total + (error + residual), start, end)


@wp.kernel
def move_particles(  # noqa: C901 - single-device face traversal
    interval: int,
    step: int,
    keys: Keys,
    diffusivity: Position3,
    start: F,
    residual: F,
    end: F,
    dt: F,
    shape: Index3,
    lo: Position3,
    width: Position3,
    bc: IntVector,
    jac: FloatVector,
    speed: FloatMatrix,
    slip: FloatVector,
    release: IntVector,
    pos: FloatMatrix,
    cell: IntVector,
    status: IntVector,
    event_time: FloatVector,
):
    """Advance each stable record through mapped cell faces."""
    p = wp.tid()
    if status[p] == 0 and release[p] == interval:
        status[p] = 1
    if status[p] != 1:
        return
    old = cell[p]
    idx = Index3(
        old // (shape[1] * shape[2]),
        (old // shape[2]) % shape[1],
        old % shape[2],
    )
    vel = Position3(
        speed[old, 0], speed[old, 1], speed[old, 2] - slip[p] / jac[old]
    )
    for a in range(3):
        if diffusivity[a] > F(0.0):
            vel[a] += wp.sqrt(F(2.0) * diffusivity[a] / dt) * _normal_draw(
                keys[p], interval, step, a
            )
    # Velocity is frozen in reference coordinates. Measure each crossing
    # from the start of that axis's straight segment. A transverse crossing
    # must not round the distance or time left to an outlet.
    origin = Position3(pos[p, 0], pos[p, 1], pos[p, 2])
    origin_time = Position3()
    elapsed = F(0.0)
    while True:
        axis = int(-1)
        sign = int(0)
        arrival = dt
        face = F(0.0)
        mode = int(-1)  # Internal face.
        for a in range(3):
            v = vel[a]
            if v != F(0.0):
                direction = int(1)
                edge = idx[a] + 1
                if v < F(0.0):
                    edge = idx[a]
                    direction = -1
                boundary = lo[a] + F(edge) * width[a]
                hit = wp.max(
                    elapsed, origin_time[a] + (boundary - origin[a]) / v
                )
                if hit <= arrival:
                    candidate = int(-1)
                    if edge == 0 or edge == shape[a]:
                        candidate = bc[2 * a + int(direction > 0)]
                    # Record absorption on the incident side of a tie,
                    # keeping the existing order among absorbing faces.
                    if hit < arrival or mode < 2 or candidate >= 2:
                        arrival = hit
                        face = boundary
                        sign = direction
                        axis = a
                        mode = candidate
        elapsed = arrival
        if axis < 0:
            break
        if mode < 0:
            idx[axis] += sign
            if elapsed < dt:
                continue
        # Only this component changes segment or ends exactly on a face.
        origin[axis] = face
        origin_time[axis] = elapsed
        if mode == 1:
            idx[axis] = (idx[axis] + sign + shape[axis]) % shape[axis]
            origin[axis] -= F(sign * shape[axis]) * width[axis]
        elif mode == 0:
            if diffusivity[axis] > F(0.0):
                vel[axis] = -vel[axis]
            else:
                vel[axis] = F(0.0)
        elif mode >= 2:
            status[p] = mode
            # Share boundary times with mixing even when dt rounded.
            if elapsed == F(0.0):
                event_time[p] = start
            elif elapsed == dt:
                event_time[p] = end
            else:
                event_time[p] = _contact_time(start, residual, elapsed, end)
            break
        if elapsed == dt:
            # This axis is at its final position. Exclude it from the next
            # scan so each other axis can finish an exact endpoint hit once.
            vel[axis] = F(0.0)
    cell[p] = (idx[0] * shape[1] + idx[1]) * shape[2] + idx[2]
    for a in range(3):
        pos[p, a] = origin[a] + vel[a] * (elapsed - origin_time[a])


@wp.kernel
def diffuse_cells(
    interval: int,
    step: int,
    end: F,
    keys: Keys,
    fraction: FloatMatrix,
    neighbors: IntMatrix,
    shape: Index3,
    lo: Position3,
    width: Position3,
    jac_edge: FloatVector,
    bc: IntVector,
    pos: FloatMatrix,
    cells: IntVector,
    status: IntVector,
    event_time: FloatVector,
):
    """Sample conservative face exchanges on variable-K or mapped cells."""
    p = wp.tid()
    if status[p] != 1:
        return
    old = cells[p]
    draw = _uniform_draw(keys[p], interval, step, 6)
    for side in range(6):
        draw -= fraction[old, side]
        if draw < F(0.0):
            axis = side // 2
            stride = int(1)
            if axis == 0:
                stride = shape[1] * shape[2]
            elif axis == 1:
                stride = shape[2]
            index = (old // stride) % shape[axis]
            dest = neighbors[old, side]
            if dest < 0:
                pos[p, axis] = lo[axis] + F(index + side % 2) * width[axis]
                status[p] = bc[side]
                event_time[p] = end
            else:
                new_index = (dest // stride) % shape[axis]
                location = (pos[p, axis] - lo[axis]) / width[axis] - F(index)
                if axis == 0:
                    location = wp.clamp(location, F(0.0), F(1.0))
                    # Carry the physical-volume quantile across the sloped cell.
                    a = jac_edge[index]
                    b = jac_edge[index + 1]
                    area_rank = (
                        location * (F(2.0) * a + (b - a) * location) / (a + b)
                    )
                    c = jac_edge[new_index]
                    d = jac_edge[new_index + 1]
                    location = (
                        area_rank
                        * (c + d)
                        / (
                            c
                            + wp.sqrt(
                                c * c * (F(1.0) - area_rank) + d * d * area_rank
                            )
                        )
                    )
                pos[p, axis] = (
                    lo[axis] + (F(new_index) + location) * width[axis]
                )
                cells[p] = dest
            break


@wp.kernel
def field_totals(state: FloatMatrix, total: FloatVector):
    """Reduce extensive fields at an observation boundary."""
    i, j = wp.tid()  # type: ignore[misc]  # two-dimensional launch
    wp.atomic_add(total, j, state[i, j])


@wp.kernel
def particle_totals(
    state: IntVector,
    inventory: FloatMatrix,
    total: FloatMatrix,
):
    """Reduce particle payloads by transport fate."""
    i, j = wp.tid()  # type: ignore[misc]  # two-dimensional launch
    wp.atomic_add(total, state[i], j, inventory[i, j])


@wp.kernel
def accumulate(ledger: FloatMatrix, increment: FloatMatrix):
    """Accumulate host-reported boundary totals on device."""
    i, j = wp.tid()  # type: ignore[misc]  # two-dimensional launch
    ledger[i, j] += increment[i, j]
