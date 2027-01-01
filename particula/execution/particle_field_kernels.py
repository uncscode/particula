"""Resident particle-field lifecycle kernels using native event decisions."""

from typing import Any, no_type_check

import warp as wp


@no_type_check
@wp.kernel
def merge_fields(
    values: wp.array3d(dtype=wp.float64),
    pairs: wp.array3d(dtype=wp.int32),
    collisions: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    """Sum extensive per-particle quantities along applied compacted pairs."""
    box, channel = wp.tid()
    if failure[0] != 0:
        return
    for index in range(collisions[box]):
        recipient = pairs[box, index, 0]
        donor = pairs[box, index, 1]
        values[box, recipient, channel] += values[box, donor, channel]
        values[box, donor, channel] = wp.float64(0)


# Fixed local storage per box and channel, independent of slot capacity.
# Reject exhaustion instead of discarding a partial that may become the net.
_MAX_PARTIALS = wp.constant(64)
_Partials = wp.types.vector(length=_MAX_PARTIALS, dtype=wp.float64)
# A product has at most 106 significant bits. Below this threshold
# even a fused product residual can round in the subnormal range.
_FULL_PRODUCT = wp.constant(wp.float64(2.0**-968))
_RESCALE = wp.constant(wp.float64(2.0**128))
# Half the least subnormal (2**-1074), in the scaled sum's units.
_SCALED_HALF = wp.constant(wp.float64(2.0**-947))
# Match the CPU fast-sum threshold (5e-14) and reserve 1e-12 for
# the final underflow check on the more accurate sum.
_REMOVAL_INVERSE_RTOL = wp.constant(wp.float64(2e13))
_MIN_NET = wp.constant(wp.float64(2.0**-1074 * 1e12))


@wp.func_native("""
    #if defined(__CUDA_ARCH__)
    return __fma_rn(a, b, c);
    #else
    return __builtin_fma(a, b, c);
    #endif
""")
def _fma(  # type: ignore[empty-body]
    a: wp.float64, b: wp.float64, c: wp.float64
) -> wp.float64:
    """Round once, including when recovering the residual of a product."""
    ...


@no_type_check
@wp.func
def _lost_product_bits(
    a: wp.float64, b: wp.float64, product: wp.float64, error: wp.float64
):
    """Check whether the product residual itself rounded near underflow."""
    if product == wp.float64(0):
        return True
    # Even the least subnormal, scaled by 2**128, has room for all
    # 106 product bits. Scale the smaller factor to avoid overflow.
    if wp.abs(a) < wp.abs(b):
        scaled = _fma(a * _RESCALE, b, -product * _RESCALE)
    else:
        scaled = _fma(a, b * _RESCALE, -product * _RESCALE)
    return scaled != error * _RESCALE


@no_type_check
@wp.func
def _accumulate(parts: _Partials, size: int, term: wp.float64):
    """Keep nonoverlapping partial sums, smallest first, as in math.fsum."""
    used = int(0)
    for index in range(size):
        term, low = _sum_with_error(term, parts[index])
        if low != wp.float64(0):
            parts[used] = low
            used += 1
    if term != wp.float64(0):
        if used == _MAX_PARTIALS or not wp.isfinite(term):
            return parts, int(-1)
        parts[used] = term
        used += 1
    return parts, used


@no_type_check
@wp.func
def _round_removal(
    parts: _Partials, size: int, scale: wp.float64, minimum: wp.float64
):
    """Fold the partials and resolve any midpoint introduced by scaling."""
    total = wp.float64(0)
    for index in range(size):
        total += parts[index]
    net = total / scale
    if scale == _RESCALE and wp.abs(total - net * scale) == _SCALED_HALF:
        # Subtract the midpoint from the expansion. Its largest remaining
        # partial gives the direction. An empty remainder is a true tie,
        # already rounded to even by the division above.
        parts, size = _accumulate(parts, size, -total)
        if size < 0 or minimum != wp.float64(0):
            return wp.float64(0), False
        if size > 0:
            offset = wp.sign(parts[size - 1]) * _SCALED_HALF
            net = (total + offset) / scale
    valid = minimum == wp.float64(0) or wp.abs(total) > minimum
    return net, valid and (total == wp.float64(0) or net != wp.float64(0))


@no_type_check
@wp.func
def _signed_removal(
    values: wp.array3d(dtype=Any),
    before: wp.array2d(dtype=wp.float64),
    after: wp.array2d(dtype=wp.float64),
    prior: wp.float64,
    scale: wp.float64,
    box: int,
    channel: int,
):
    """Recompute a cancelling or tiny ledger, including its prior."""
    parts = _Partials()
    parts[0] = prior * scale
    size = int(1)
    minimum = wp.float64(0)
    for slot in range(after.shape[1]):
        tag = wp.float64(values[box, slot, channel])
        count, tail = _sum_with_error(before[box, slot], -after[box, slot])
        # A zero factor must not hide NaN or infinity before a retired
        # slot is cleared. Check the same weighted loss as the fast sum.
        if not wp.isfinite(count * tag):
            return wp.float64(0), False
        # Only a subnormal gross is scaled. A nonzero count is at
        # least 2**-1074, so its label then has ample exponent headroom.
        tag = wp.where(count == wp.float64(0), wp.float64(0), tag) * scale
        weights = wp.vec2d(count, tail)
        for i in range(2):
            weight = weights[i]
            if weight != wp.float64(0) and tag != wp.float64(0):
                product = _fma(weight, tag, wp.float64(0))
                error = _fma(weight, tag, -product)
                if wp.abs(product) < _FULL_PRODUCT and _lost_product_bits(
                    weight, tag, product, error
                ):
                    # Allow one least subnormal per product at 1e-12
                    # relative to the net, with no absolute tolerance.
                    minimum += _MIN_NET
                parts, size = _accumulate(parts, size, product)
                if size < 0:
                    return wp.float64(0), False
                if error != wp.float64(0):
                    parts, size = _accumulate(parts, size, error)
                    if size < 0:
                        return wp.float64(0), False
    return _round_removal(parts, size, scale, minimum)


@no_type_check
@wp.func
def _first_occupied(
    values: wp.array3d(dtype=Any),
    before: wp.array2d(dtype=wp.float64),
    after: wp.array2d(dtype=wp.float64),
    box: int,
    channel: int,
):
    """Skip leading free slots only when both counts and label are zero."""
    for first in range(after.shape[1]):
        if (
            before[box, first] != wp.float64(0)
            or after[box, first] != wp.float64(0)
            or wp.float64(values[box, first, channel]) != wp.float64(0)
        ):
            return first
    return after.shape[1]


@no_type_check
@wp.func
def _uniform_removal(
    values: wp.array3d(dtype=Any),
    before: wp.array2d(dtype=wp.float64),
    after: wp.array2d(dtype=wp.float64),
    prior: wp.float64,
    box: int,
    channel: int,
):
    """Combine equal and opposite losses before weighting their balance."""
    first = _first_occupied(values, before, after, box, channel)
    if first == after.shape[1]:
        return prior, True, False
    start = before[box, first]
    end = after[box, first]
    magnitude = wp.abs(wp.float64(values[box, first, channel]))
    weight = start - end
    if weight <= wp.float64(0) or not wp.isfinite(weight * magnitude):
        return prior, False, False
    balance = int(0)
    for slot in range(first, after.shape[1]):
        tag = wp.float64(values[box, slot, channel])
        if (
            before[box, slot] != start
            or after[box, slot] != end
            or wp.abs(tag) != magnitude
        ):
            if (
                before[box, slot] == wp.float64(0)
                and after[box, slot] == wp.float64(0)
                and tag == wp.float64(0)
            ):
                continue
            return prior, False, False
        balance += wp.where(tag < wp.float64(0), -1, 1)
    if balance == 0 or magnitude == wp.float64(0):
        return prior, True, end == wp.float64(0)

    # Group the counts first, so fractional losses smaller than the
    # least subnormal per slot can still have a representable total.
    factor = wp.float64(balance)
    count = _fma(weight, factor, wp.float64(0))
    change = _fma(count, magnitude, wp.float64(0))
    if not wp.isfinite(change) or change == wp.float64(0):
        return prior, False, False
    # An opposing prior can expose any of the three rounding errors.
    # Keep an exact grouped change even if individual products underflow.
    opposed = (change > wp.float64(0) and prior < wp.float64(0)) or (
        change < wp.float64(0) and prior > wp.float64(0)
    )
    if wp.abs(change) < _TINY or opposed:
        if (
            (start - weight) != end
            or _fma(weight, factor, -count) != wp.float64(0)
            or _fma(count, magnitude, -change) != wp.float64(0)
            or (
                wp.abs(change) < _FULL_PRODUCT
                and _lost_product_bits(count, magnitude, change, wp.float64(0))
            )
        ):
            return prior, False, False
    return prior + change, True, end == wp.float64(0)


@no_type_check
@wp.func
def _plan_retirement(
    values: wp.array3d(dtype=Any),
    before: wp.array2d(dtype=wp.float64),
    after: wp.array2d(dtype=wp.float64),
    removed: wp.array2d(dtype=wp.float64),
    additive: int,
    box: int,
    channel: int,
):
    """Check losses and retain the one-pass sum for single-sign labels."""
    inventory = wp.float64(0)
    prior = wp.float64(0)
    if additive != 0:
        prior = removed[box, channel]
        net, uniform, retired = _uniform_removal(
            values, before, after, prior, box, channel
        )
        if uniform and wp.isfinite(net):
            return net, retired, int(0)
    positive = bool(False)
    negative = bool(False)
    retired = bool(False)
    block = wp.float64(0)
    subtotal = wp.float64(0)
    correction = wp.float64(0)
    errors = wp.float64(0)
    gross = wp.abs(prior)
    for slot in range(after.shape[1]):
        if after[box, slot] > before[box, slot]:
            return prior, retired, int(91)
        retired = retired or after[box, slot] == wp.float64(0)
        if additive != 0:
            weight = before[box, slot] - after[box, slot]
            tag = wp.float64(values[box, slot, channel])
            product = weight * tag
            inventory += product
            gross += wp.abs(product)
            block += product
            if slot % 8 == 7:
                subtotal, error = _sum_with_error(subtotal, block)
                correction += error
                errors += wp.abs(error)
                block = wp.float64(0)
            positive = positive or (
                weight > wp.float64(0) and tag > wp.float64(0)
            )
            negative = negative or (
                weight > wp.float64(0) and tag < wp.float64(0)
            )
    total = prior + inventory
    valid = bool(True)
    # A same-sign prior can mask losses rounded to zero per slot.
    underflow = wp.abs(total) < _TINY and (positive or negative)
    mixed = (positive or prior > wp.float64(0)) and (
        negative or prior < wp.float64(0)
    )
    if mixed or underflow:
        total = prior + (subtotal + block) + correction
        # Seven adds per block, subtraction, product and three final
        # additions cost at most 12 rounds per path. Allow 32 unit
        # roundoffs including slack for gross and higher orders.
        # The residual sum has at most slots / 8 terms.
        slots = wp.float64(after.shape[1])
        margin = _EPS * (
            wp.float64(16) * (gross + slots * _TINY) + slots * errors
        )
        if (
            not wp.isfinite(total)
            or not wp.isfinite(margin)
            or wp.abs(total) <= margin * _REMOVAL_INVERSE_RTOL
        ):
            # Sum fractions of a subnormal unit before rounding the
            # combined ledger. A small net alone cannot ensure headroom.
            scale = wp.where(gross < _TINY, _RESCALE, wp.float64(1))
            total, valid = _signed_removal(
                values, before, after, prior, scale, box, channel
            )
    if not valid or not wp.isfinite(total):
        return prior, retired, int(90)
    return total, retired, int(0)


@no_type_check
@wp.kernel
def retire_fields(
    values: wp.array3d(dtype=Any),
    zero: Any,
    before: wp.array2d(dtype=wp.float64),
    after: wp.array2d(dtype=wp.float64),
    removed: wp.array2d(dtype=wp.float64),
    additive: int,
    failure: wp.array(dtype=wp.int32),
):
    """Preserve per-particle values under count loss and clear retired slots."""
    box, channel = wp.tid()
    if failure[0] != 0:
        return
    total, retired, status = _plan_retirement(
        values, before, after, removed, additive, box, channel
    )
    if status != 0:
        wp.atomic_max(failure, 0, status)
        return
    if additive != 0:
        removed[box, channel] = total
    if retired:
        for slot in range(after.shape[1]):
            if after[box, slot] == wp.float64(0):
                values[box, slot, channel] = zero


@no_type_check
@wp.kernel
def birth_fields(
    values: wp.array3d(dtype=Any),
    initial: Any,
    counts: wp.array2d(dtype=wp.float64),
    selected: wp.array2d(dtype=wp.int32),
    selected_counts: wp.array(dtype=wp.int32),
    source: wp.array2d(dtype=wp.float64),
    additive: int,
    failure: wp.array(dtype=wp.int32),
):
    """Initialize actual activated slots, including reused resampling slots."""
    box, channel = wp.tid()
    if failure[0] != 0:
        return
    inventory = wp.float64(0)
    for rank in range(selected_counts[box]):
        slot = selected[box, rank]
        values[box, slot, channel] = initial
        inventory += counts[box, slot] * wp.float64(initial)
    if additive != 0:
        source[box, channel] += inventory


# Kernel float literals pass through float32. Pin binary64 constants here.
_SPLITTER = wp.constant(wp.float64(2**27 + 1))
_SPLIT_LIMIT = wp.constant(wp.float64(1e300))
_MIN_SPLIT_PRODUCT = wp.constant(wp.float64(1e-270))
_INVERSE_RTOL = wp.constant(wp.float64(1e12))
_TINY = wp.constant(wp.float64(2.2250738585072014e-308))
_EPS = wp.constant(wp.float64(2.220446049250313e-16))


@no_type_check
@wp.func
def _sum_with_error(left: wp.float64, right: wp.float64):
    """Return a rounded sum and the signed bits lost in that addition."""
    total = left + right
    if wp.abs(left) >= wp.abs(right):
        return total, (left - total) + right
    return total, (right - total) + left


@no_type_check
@wp.func
def _split_high(value: wp.float64):
    """Split a binary64 significand for Dekker's product residual."""
    scaled = _SPLITTER * value
    return scaled - (scaled - value)


@no_type_check
@wp.func
def _add_weighted(
    total: wp.float64,
    low: wp.float64,
    count: wp.float64,
    tag: wp.float64,
):
    """Return signed addition residuals and any product uncertainty."""
    product = count * tag
    uncertainty = wp.float64(0)
    lost_tail = wp.float64(0)
    if count != wp.float64(0) and tag != wp.float64(0):
        # Avoid overflowing the split or underflowing its low product.
        if (
            wp.abs(product) < _MIN_SPLIT_PRODUCT
            or wp.abs(product) > _SPLIT_LIMIT
            or wp.abs(tag) > _SPLIT_LIMIT
            or count > _SPLIT_LIMIT
        ):
            uncertainty = _EPS * wp.max(wp.abs(product), _TINY)
        else:
            a = _split_high(count)
            b = _split_high(tag)
            da = count - a
            db = tag - b
            tail = (((a * b - product) + da * b) + a * db) + da * db
            low, lost_tail = _sum_with_error(low, tail)
    total, error = _sum_with_error(total, product)
    low, lost_sum = _sum_with_error(low, error)
    return total, low, lost_tail, lost_sum, uncertainty


@no_type_check
@wp.func
def _add_inventory(
    total: wp.float64,
    low: wp.float64,
    uncertainty: wp.float64,
    count: wp.float64,
    tag: wp.float64,
    failure: wp.array(dtype=wp.int32),
):
    """Check represented products, independent of intermediate overlaps."""
    if count != wp.float64(0) and tag != wp.float64(0):
        if wp.abs(count * tag) < _TINY:
            wp.atomic_max(failure, 0, 1)
    total, low, tail, error, lost = _add_weighted(total, low, count, tag)
    lost += wp.abs(tail) + wp.abs(error)
    return total, low, uncertainty + lost


@no_type_check
@wp.func
def _overlap_weight(
    overlaps: wp.array2d(dtype=wp.float64), box: int, start: int, stop: int
):
    """Sum the actual donor counts for one replacement."""
    total = wp.float64(0)
    low = wp.float64(0)
    for index in range(start, stop):
        total, error = _sum_with_error(total, overlaps[box, index])
        low += error
    return total + low


@no_type_check
@wp.kernel(module="unique")
def remap_fields(
    values: wp.array3d(dtype=wp.float64),
    original: wp.array3d(dtype=wp.float64),
    entries: wp.array(dtype=wp.int32),
    targets: wp.array2d(dtype=wp.int32),
    donors: wp.array2d(dtype=wp.int32),
    overlaps: wp.array2d(dtype=wp.float64),
    retained: wp.array2d(dtype=wp.int32),
    replacement_counts: wp.array2d(dtype=wp.float64),
    counts: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Stage each tracer channel and gate the whole remap on its inventory."""
    box, channel = wp.tid()
    if entries[box] == 0:
        return
    before = wp.float64(0)
    after = wp.float64(0)
    before_low = wp.float64(0)
    after_low = wp.float64(0)
    uncertainty = wp.float64(0)
    for slot in range(values.shape[1]):
        before, before_low, uncertainty = _add_inventory(
            before,
            before_low,
            uncertainty,
            counts[box, slot],
            original[box, slot, channel],
            failure,
        )
        values[box, slot, channel] = wp.float64(0)
    entry = int(0)
    while entry < entries[box]:
        start = entry
        rank = targets[box, entry]
        lower = original[box, donors[box, entry], channel]
        upper = lower
        amount = wp.float64(0)
        amount_low = wp.float64(0)
        residual = wp.float64(0)
        local_error = wp.float64(0)
        while entry < entries[box] and targets[box, entry] == rank:
            value = original[box, donors[box, entry], channel]
            lower = wp.min(lower, value)
            upper = wp.max(upper, value)
            amount, amount_low, tail, error, lost = _add_weighted(
                amount, amount_low, overlaps[box, entry], value
            )
            # Deep cancellation can leave only the terms lost from the
            # low part. Retain their signs and bound anything still lost.
            residual, lost_tail = _sum_with_error(residual, tail)
            residual, lost_sum = _sum_with_error(residual, error)
            local_error += lost + wp.abs(lost_tail) + wp.abs(lost_sum)
            entry += 1
        count = replacement_counts[box, rank]
        amount, amount_low = _sum_with_error(amount, amount_low)
        amount_low, lost_low = _sum_with_error(amount_low, residual)
        local_error += wp.abs(lost_low)
        amount += amount_low
        weight = count
        mean = amount / count
        if lower != upper and (mean < lower or mean > upper):
            # Rounded equal counts can differ from the last group's total
            # overlap. Recover the convex mean, keeping count for the box.
            weight = _overlap_weight(overlaps, box, start, entry)
            mean = amount / weight
        if not wp.isfinite(mean):
            wp.atomic_max(failure, 0, 1)
            return
        # Bound roundoff by the actual donors, including constant channels.
        mean = wp.clamp(mean, lower, upper)
        # Opposite survivor errors can cancel in the box-wide check.
        # Constant means are exact by construction.
        if lower != upper:
            local_error += _EPS * wp.abs(amount)
            bound = wp.abs(weight * mean - amount) + wp.float64(2) * local_error
            if not wp.isfinite(bound) or bound * _INVERSE_RTOL > wp.abs(amount):
                wp.atomic_max(failure, 0, 1)
                return
        values[box, retained[box, rank], channel] = mean
        after, after_low, uncertainty = _add_inventory(
            after, after_low, uncertainty, count, mean, failure
        )
    # Subtract the low parts too. Rounding the two inventories separately
    # can hide a loss just above the relative limit.
    before, before_low = _sum_with_error(before, before_low)
    after, after_low = _sum_with_error(after, after_low)
    difference, lost = _sum_with_error(after, -before)
    correction, lost_low = _sum_with_error(after_low, -before_low)
    uncertainty += wp.abs(lost) + wp.abs(lost_low)
    error = wp.abs(difference + correction)
    if (
        not wp.isfinite(before)
        or not wp.isfinite(after)
        or not wp.isfinite(uncertainty)
        or (error + wp.float64(2) * uncertainty) * _INVERSE_RTOL
        > (wp.float64(1) - wp.float64(4) * _EPS) * wp.abs(before)
    ):
        wp.atomic_max(failure, 0, 1)


# Product residuals require separately rounded operations. Keep this option
# local to the remap so other particle events retain their existing arithmetic.
remap_fields.module.options["fuse_fp"] = False


@no_type_check
@wp.kernel
def commit_remap_fields(
    values: wp.array3d(dtype=wp.float64),
    staged: wp.array3d(dtype=wp.float64),
    entries: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    """Publish staged tracers only when all boxes and fields passed."""
    box, slot, channel = wp.tid()
    if failure[0] == 0 and entries[box] != 0:
        values[box, slot, channel] = staged[box, slot, channel]


@no_type_check
@wp.kernel
def validate_fields(
    values: wp.array3d(dtype=Any),
    lower: Any,
    upper: Any,
    zero: Any,
    counts: wp.array2d(dtype=wp.float64),
    source: wp.array2d(dtype=wp.float64),
    removed: wp.array2d(dtype=wp.float64),
    additive: int,
    failure: wp.array(dtype=wp.int32),
):
    """Check active bounds, inactive clearing and finite inventory ledgers."""
    box, channel = wp.tid()
    if failure[0] != 0:
        return
    for slot in range(values.shape[1]):
        value = values[box, slot, channel]
        if not wp.isfinite(wp.float64(value)):
            wp.atomic_max(failure, 0, 90)
        if counts[box, slot] > wp.float64(0):
            if value < lower or value > upper:
                wp.atomic_max(failure, 0, 90)
        elif value != zero:
            wp.atomic_max(failure, 0, 90)
    if additive != 0:
        if not wp.isfinite(source[box, channel]) or not wp.isfinite(
            removed[box, channel]
        ):
            wp.atomic_max(failure, 0, 90)


@no_type_check
@wp.kernel
def preserve_activity(
    before: wp.array2d(dtype=wp.float64),
    after: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Custom value updates must preserve particle slot activity."""
    box, slot = wp.tid()
    if failure[0] == 0:
        if (before[box, slot] > wp.float64(0)) != (
            after[box, slot] > wp.float64(0)
        ):
            wp.atomic_max(failure, 0, 91)
