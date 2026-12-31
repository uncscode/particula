"""Warp kernels for conservative transport of fitted statistical subgroups."""

# Warp array annotations and arithmetic are compiled by its kernel frontend.
# mypy: disable-error-code="valid-type, operator"

from sys import float_info

import warp as wp

from particula.particles._statistical.packet_ops import MIN_POSITIVE_COUNT

_MIN_COUNT = wp.constant(wp.float64(MIN_POSITIVE_COUNT))
_MAX_COUNT = wp.constant(wp.float64(float_info.max))
_EPSILON = wp.constant(wp.float64(float_info.epsilon))


@wp.kernel
def _stage_exchange(
    original: wp.array2d(dtype=wp.float64),
    inventory: wp.array2d(dtype=wp.float64),
    endpoint_minima: wp.array(dtype=wp.float64),
    staged: wp.array2d(dtype=wp.float64),
    counts: wp.array(dtype=wp.float64),
    starts: wp.array2d(dtype=wp.int32),
    donor: int,
    fraction: wp.float64,
    status: wp.array(dtype=wp.int32),
):
    """Stage a debit and credit for each subgroup.

    Args:
        original: Committed weight by parcel and compact subgroup.
        inventory: Subgroup counts in column zero, followed by inventories.
        endpoint_minima: Lower or exact bound per unit source weight.
        staged: Candidate weight ledger to write on the device.
        counts: Rounded receiver products for the subsequent range check.
        starts: Candidate row starts, indexed by parcel and catalog member.
        donor: Index of the sending parcel.
        fraction: Fraction of physical multiplicity transferred.
        status: Error, arrival (0 empty, 1 repeat, 2 new) and move count.
    """
    member = wp.tid()
    receiver = 1 - donor
    available = original[donor, member]
    received = original[receiver, member]
    transfer = available * fraction
    remaining = available - transfer
    arriving = received + transfer
    # The kernel boundary prevents CUDA from fusing this product with
    # the next addition. Detachment also rounds each product first.
    counts[member] = arriving * inventory[member, 0]
    if available > 0.0:
        if (
            remaining == available
            or arriving == received
            or not wp.isfinite(counts[member])
            or transfer < _MIN_COUNT
            or (fraction < 1.0 and remaining < _MIN_COUNT)
        ):
            wp.atomic_max(status, 0, 1)
        elif arriving * endpoint_minima[member] < _MIN_COUNT or (
            fraction < 1.0 and remaining * endpoint_minima[member] < _MIN_COUNT
        ):
            # Request exact counts if the compact lower bound was used.
            wp.atomic_max(status, 0, 3)
        wp.atomic_max(status, 1, 2 if received == 0.0 else 1)
    staged[donor, member] = remaining
    staged[receiver, member] = arriving
    if fraction == 1.0:
        starts[donor, member] = 0


@wp.kernel
def _compute_totals(
    weights: wp.array2d(dtype=wp.float64),
    inventory: wp.array2d(dtype=wp.float64),
    parcel: int,
    totals: wp.array(dtype=wp.float64),
):
    """Sum one physical inventory column in stable catalog order.

    Args:
        weights: Number of copies of each subgroup per parcel.
        inventory: Catalog counts, water (kg), cloud counts and dry species kg.
        parcel: Target parcel index.
        totals: Parcel totals in the same column order as inventory.
    """
    column = wp.tid()
    total = wp.float64(0.0)
    for member in range(inventory.shape[0]):
        total += weights[parcel, member] * inventory[member, column]
    totals[column] = total


@wp.kernel
def _compute_priorities(
    weights: wp.array2d(dtype=wp.float64),
    inventory: wp.array2d(dtype=wp.float64),
    totals: wp.array(dtype=wp.float64),
    parcel: int,
    blend: wp.float64,
    priorities: wp.array(dtype=wp.float64),
):
    """Calculate per-subgroup allocation priorities.

    Args:
        weights: Number of copies of each subgroup per parcel.
        inventory: Catalog counts, water (kg), cloud counts and dry species kg.
        totals: Parcel totals in the same column order as inventory.
        parcel: Target parcel index.
        blend: Applied cloud allocation fraction in [0, 1].
        priorities: Destination for normalized subgroup priorities.
    """
    member = wp.tid()
    dry = wp.float64(0.0)
    dry_total = wp.float64(0.0)
    chemistry = wp.float64(0.0)
    present = int(0)
    for column in range(3, inventory.shape[1]):
        if totals[column] > 0.0:
            mass = weights[parcel, member] * inventory[member, column]
            dry += mass
            dry_total += totals[column]
            chemistry += mass / totals[column]
            present += 1
    value = wp.float64(0.0)
    if present > 0:
        dry_weight = wp.float64(0.25) - wp.float64(0.20) * blend
        water_weight = wp.float64(0.0)
        if totals[1] > 0.0:
            water_weight = wp.float64(0.05) * blend
            value += (
                water_weight
                * weights[parcel, member]
                * inventory[member, 1]
                / totals[1]
            )
        number_weight = (
            wp.float64(1.0) - wp.float64(2.0) * dry_weight - water_weight
        )
        value += (
            number_weight
            * weights[parcel, member]
            * inventory[member, 0]
            / totals[0]
        )
        value += dry_weight * (
            dry / dry_total + chemistry / wp.float64(present)
        )
    elif totals[0] > 0.0:
        water_weight = wp.float64(0.0)
        if totals[1] > 0.0:
            water_weight = wp.float64(0.05) * blend
            value = (
                water_weight
                * weights[parcel, member]
                * inventory[member, 1]
                / totals[1]
            )
        value += (
            (wp.float64(1.0) - water_weight)
            * weights[parcel, member]
            * inventory[member, 0]
            / totals[0]
        )
    priorities[member] = value


@wp.func
def _receiver_in_range(
    weights: wp.array2d(dtype=wp.float64),
    inventory: wp.array2d(dtype=wp.float64),
    counts: wp.array(dtype=wp.float64),
    count_terms: wp.array(dtype=wp.int64),
    parcel: int,
    number: wp.float64,
    volume: wp.float64,
):
    """Check the staged count and density before any layout change."""
    density = number / volume
    if not wp.isfinite(number) or not wp.isfinite(density):
        return False
    # Only scan for summation-order risk near the float64 ceiling.
    if wp.max(number, density) <= _MAX_COUNT * wp.float64(0.5):
        return True
    terms = wp.int64(0)
    scaled = bool(False)
    rounded_total = wp.float64(0.0)
    for member in range(weights.shape[1]):
        if weights[parcel, member] > 0.0:
            rounded_total += counts[member]
            terms += count_terms[member]
            if weights[parcel, member] != 1.0 and inventory[member, 0] != 1.0:
                scaled = True
    limit = wp.float64(_MAX_COUNT)
    if terms > wp.int64(2):
        limit *= wp.float64(1.0) - wp.float64(terms - wp.int64(1)) * _EPSILON
    elif terms == wp.int64(2) and scaled:
        # Protect both the fused inventory and separately scaled export.
        steps = wp.float64(2.0) if volume < 1.0 else wp.float64(1.0)
        limit *= wp.float64(1.0) - steps * (_EPSILON * wp.float64(0.5))
    return rounded_total <= limit and rounded_total / volume <= limit


@wp.kernel
def _pack_arrivals(
    weights: wp.array2d(dtype=wp.float64),
    starts: wp.array2d(dtype=wp.int32),
    order: wp.array(dtype=wp.int32),
    classes: wp.array(dtype=wp.int32),
    diameter: wp.array(dtype=wp.float64),
    totals: wp.array(dtype=wp.float64),
    inventory: wp.array2d(dtype=wp.float64),
    counts: wp.array(dtype=wp.float64),
    count_terms: wp.array(dtype=wp.int64),
    volume: wp.float64,
    parcel: int,
    ratio: wp.float64,
    limit: int,
    capacity: int,
    status: wp.array(dtype=wp.int32),
):
    """Pack a receiver within its class, diameter and capacity limits.

    Args:
        weights: Number of copies of each subgroup per parcel.
        starts: Candidate row starts, indexed by parcel and catalog member.
        order: Catalog member indices in deterministic traversal order.
        classes: Joint charge, wet tier and dominant species label.
        diameter: Representative dry diameter (m) per catalog subgroup.
        totals: Staged receiver inventories, starting with represented count.
        inventory: Catalog with unit-weight counts in the first column.
        counts: Rounded count products from the staging kernel.
        count_terms: Subgroup and endpoint terms in the count range check.
        volume: Receiving air volume (m³).
        parcel: Target parcel index.
        ratio: Maximum largest/smallest diameter ratio of a merged row.
        limit: Maximum compact subgroups in one mapped row.
        capacity: Available core and buffer slots in the receiver.
        status: Error, arrival (0 empty, 1 repeat, 2 new) and move count.
    """
    if status[0] != 0 or status[1] == 0:
        return
    # An existing subgroup can grow without triggering a new row layout.
    if not _receiver_in_range(
        weights, inventory, counts, count_terms, parcel, totals[0], volume
    ):
        status[0] = 1
        return
    if status[1] != 2:
        return
    rows = int(0)
    length = int(0)
    lower = wp.float64(0.0)
    upper = wp.float64(0.0)
    row_class = int(-1)
    for position in range(diameter.shape[0]):
        member = order[position]
        starts[parcel, member] = 0
        if weights[parcel, member] > 0.0:
            size = diameter[member]
            if (
                length == 0
                or length == limit
                or row_class != classes[member]
                or wp.max(upper, size) > ratio * wp.min(lower, size)
            ):
                starts[parcel, member] = 1
                rows += 1
                length = 0
                row_class = classes[member]
                lower = size
                upper = size
            length += 1
            lower = wp.min(lower, size)
            upper = wp.max(upper, size)
    if rows > capacity:
        status[0] = 2


@wp.struct
class _RowWorkspace:
    """Per-row scratch shared by sequential device layout passes."""

    first: wp.array(dtype=wp.int32)
    lengths: wp.array(dtype=wp.int32)
    labels: wp.array(dtype=wp.int32)
    minimum: wp.array(dtype=wp.float64)
    maximum: wp.array(dtype=wp.float64)
    scores: wp.array(dtype=wp.float64)


@wp.func
def _summarize_rows(
    weights: wp.array2d(dtype=wp.float64),
    starts: wp.array2d(dtype=wp.int32),
    order: wp.array(dtype=wp.int32),
    classes: wp.array(dtype=wp.int32),
    diameter: wp.array(dtype=wp.float64),
    priority: wp.array(dtype=wp.float64),
    parcel: int,
    rows: _RowWorkspace,
):
    """Collect class, joint diameter range, priority and membership per row.

    Args:
        weights: Number of copies of each subgroup per parcel.
        starts: Candidate row starts, indexed by parcel and catalog member.
        order: Catalog member indices in deterministic traversal order.
        classes: Joint charge, wet tier and dominant species label.
        diameter: Representative dry diameter (m) per catalog subgroup.
        priority: Normalized weight assigned to each compact subgroup.
        parcel: Target parcel index.
        rows: Reusable device workspace of row sums and extrema.

    Returns:
        Number of occupied rows.
    """
    row = int(-1)
    for position in range(diameter.shape[0]):
        member = order[position]
        if weights[parcel, member] <= 0.0:
            continue
        if starts[parcel, member] != 0:
            row += 1
            rows.first[row] = position
            rows.lengths[row] = 0
            rows.labels[row] = classes[member]
            rows.minimum[row] = diameter[member]
            rows.maximum[row] = diameter[member]
            rows.scores[row] = wp.float64(0.0)
        rows.lengths[row] += 1
        rows.scores[row] += priority[member]
        rows.minimum[row] = wp.min(rows.minimum[row], diameter[member])
        rows.maximum[row] = wp.max(rows.maximum[row], diameter[member])
        if rows.labels[row] != classes[member]:
            rows.labels[row] = -1
    return row + 1


@wp.func
def _find_merge(
    row_count: int,
    recipient: int,
    ratio: wp.float64,
    limit: int,
    core: int,
    rows: _RowWorkspace,
):
    """Choose the lowest priority compatible adjacent pair for a merge.

    Args:
        row_count: Number of occupied rows in the candidate layout.
        recipient: Row reserved for a split, or -1 when none can split.
        ratio: Maximum largest/smallest diameter ratio of a merged row.
        limit: Maximum compact subgroups in one mapped row.
        core: Target occupied core row count.
        rows: Reusable device workspace of row sums and extrema.

    Returns:
        Left row index and combined priority of the selected pair.
    """
    donor = int(-1)
    cost = wp.float64(1.0e300)
    for left in range(row_count - 1):
        right = left + 1
        if row_count == core and (recipient == left or recipient == right):
            continue
        if (
            rows.labels[left] < 0
            or rows.labels[left] != rows.labels[right]
            or rows.lengths[left] + rows.lengths[right] > limit
        ):
            continue
        if wp.max(rows.maximum[left], rows.maximum[right]) > ratio * wp.min(
            rows.minimum[left], rows.minimum[right]
        ):
            continue
        combined = rows.scores[left] + rows.scores[right]
        if combined < cost:
            cost = combined
            donor = left
    return donor, cost


@wp.func
def _split_row(
    weights: wp.array2d(dtype=wp.float64),
    starts: wp.array2d(dtype=wp.int32),
    order: wp.array(dtype=wp.int32),
    priority: wp.array(dtype=wp.float64),
    parcel: int,
    recipient: int,
    rows: _RowWorkspace,
):
    """Split before the first member beyond half the chosen row's priority.

    Args:
        weights: Multiplicity by parcel and subgroup.
        starts: Mutable boundary mask.
        order: Candidate subgroup traversal order.
        priority: Allocation weight per subgroup.
        parcel: Selected parcel index.
        recipient: Non-singleton row selected for splitting.
        rows: Workspace containing the current row summaries.
    """
    cumulative = wp.float64(0.0)
    seen = int(0)
    for position in range(rows.first[recipient], order.shape[0]):
        member = order[position]
        if weights[parcel, member] > 0.0:
            if seen > 0 and (
                cumulative >= rows.scores[recipient] * wp.float64(0.5)
                or seen == rows.lengths[recipient] - 1
            ):
                starts[parcel, member] = 1
                break
            cumulative += priority[member]
            seen += 1


@wp.func
def _move_boundary(
    weights: wp.array2d(dtype=wp.float64),
    starts: wp.array2d(dtype=wp.int32),
    order: wp.array(dtype=wp.int32),
    classes: wp.array(dtype=wp.int32),
    diameter: wp.array(dtype=wp.float64),
    priority: wp.array(dtype=wp.float64),
    parcel: int,
    ratio: wp.float64,
    limit: int,
    core: int,
    fill_only: int,
    rows: _RowWorkspace,
):
    """Apply one compatible merge or priority-weighted split.

    Args:
        weights: Number of copies of each subgroup per parcel.
        starts: Candidate row starts, indexed by parcel and catalog member.
        order: Catalog member indices in deterministic traversal order.
        classes: Joint charge, wet tier and dominant species label.
        diameter: Representative dry diameter (m) per catalog subgroup.
        priority: Normalized weight assigned to each compact subgroup.
        parcel: Target parcel index.
        ratio: Maximum largest/smallest diameter ratio of a merged row.
        limit: Maximum compact subgroups in one mapped row.
        core: Target occupied core row count.
        fill_only: One to stop when core slots are filled, zero to redistribute.
        rows: Reusable device workspace of row sums and extrema.

    Returns:
        One for a changed layout, zero when no move was feasible.
    """
    row_count = _summarize_rows(
        weights, starts, order, classes, diameter, priority, parcel, rows
    )
    if fill_only != 0 and row_count >= core:
        return int(0)
    recipient = int(-1)
    best = wp.float64(-1.0)
    for candidate in range(row_count):
        if rows.lengths[candidate] > 1 and rows.scores[candidate] > best:
            recipient = candidate
            best = rows.scores[candidate]
    if row_count >= core:
        donor, cost = _find_merge(
            row_count, recipient, ratio, limit, core, rows
        )
        if donor < 0 or (row_count == core and (recipient < 0 or cost >= best)):
            return int(0)
        starts[parcel, order[rows.first[donor + 1]]] = 0
        if row_count > core:
            return int(1)
    if recipient < 0:
        return int(0)
    _split_row(weights, starts, order, priority, parcel, recipient, rows)
    return int(1)


@wp.kernel
def _adjust_layout(
    weights: wp.array2d(dtype=wp.float64),
    starts: wp.array2d(dtype=wp.int32),
    order: wp.array(dtype=wp.int32),
    classes: wp.array(dtype=wp.int32),
    diameter: wp.array(dtype=wp.float64),
    priority: wp.array(dtype=wp.float64),
    parcel: int,
    ratio: wp.float64,
    limit: int,
    core: int,
    attempts: int,
    fill_only: int,
    rows: _RowWorkspace,
    status: wp.array(dtype=wp.int32),
):
    """Move feasible boundaries in sequence on the device.

    Args:
        weights: Number of copies of each subgroup per parcel.
        starts: Candidate row starts, indexed by parcel and catalog member.
        order: Catalog member indices in deterministic traversal order.
        classes: Joint charge, wet tier and dominant species label.
        diameter: Representative dry diameter (m) per catalog subgroup.
        priority: Normalized weight assigned to each compact subgroup.
        parcel: Target parcel index.
        ratio: Maximum largest/smallest diameter ratio of a merged row.
        limit: Maximum compact subgroups in one mapped row.
        core: Target occupied core row count.
        attempts: Maximum requested direct boundary moves.
        fill_only: One to stop when core slots are filled, zero to redistribute.
        rows: Reusable device workspace of row sums and extrema.
        status: Error, arrival (0 empty, 1 repeat, 2 new) and move count.
    """
    if status[0] != 0 or (fill_only != 0 and status[1] != 2):
        return
    for _attempt in range(attempts):
        if (
            _move_boundary(
                weights,
                starts,
                order,
                classes,
                diameter,
                priority,
                parcel,
                ratio,
                limit,
                core,
                fill_only,
                rows,
            )
            == 0
        ):
            break
        status[2] += 1
