"""Direct statistical-row splits and merges on ordered compact subgroups."""

import numpy as np


def _get_priorities(counts, masses, water, blend):
    """Evaluate number, mass and chemistry priorities in one parcel.

    Args:
        counts: Represented count per subgroup.
        masses: Dry species inventory (kg) by subgroup and material.
        water: Liquid water inventory (kg) per subgroup.
        blend: Smooth cloud allocation target in [0, 1].

    Returns:
        Normalized subgroup priorities in catalog order.
    """
    if not counts.any():
        return counts.copy()
    dry_inventory = masses.sum(axis=0)
    present = dry_inventory > 0
    if not present.any():
        water_weight = 0.05 * blend if water.sum() else 0.0
        priority = (1 - water_weight) * counts / counts.sum()
        return (
            priority + water_weight * water / water.sum()
            if water_weight
            else priority
        )
    chemistry = (masses[:, present] / dry_inventory[present]).mean(axis=1)
    dry_weight = 0.25 - 0.20 * blend
    water_total = water.sum()
    water_weight = 0.05 * blend if water_total else 0.0
    priority = (
        1 - 2 * dry_weight - water_weight
    ) * counts / counts.sum() + dry_weight * (
        masses.sum(axis=1) / dry_inventory.sum() + chemistry
    )
    if water_weight:
        priority += water_weight * water / water_total
    return priority


def _get_rows(active, starts):
    """Return nonempty rows as ordered arrays of compact subgroup indices.

    Args:
        active: Boolean mask of subgroups with positive source weight.
        starts: Boolean row boundaries indexed by catalog position.

    Returns:
        Member-index arrays, one per occupied statistical row.
    """
    members = np.flatnonzero(active)
    if not members.size:
        return []
    return list(np.split(members, np.flatnonzero(starts[members])[1:]))


def _get_mandatory_starts(active, classes, diameters, ratio, limit):
    """Pack arriving subgroups without crossing a physical or storage bound.

    Args:
        active: Positive-weight subgroup mask in deterministic catalog order.
        classes: Charge, wet tier and dominant material class per subgroup.
        diameters: Subgroup dry diameter representatives (m).
        ratio: Maximum joint largest/smallest diameter ratio in a new row.
        limit: Maximum number of conditional subgroups in one new row.

    Returns:
        New row boundaries; an empty parcel has none.
    """
    starts = np.zeros(len(active), dtype=bool)
    length = 0
    row_class = -1
    lower = upper = 0.0
    for member in np.flatnonzero(active):
        diameter = diameters[member]
        if (
            length == 0
            or length == limit
            or classes[member] != row_class
            or max(upper, diameter) > ratio * min(lower, diameter)
        ):
            starts[member] = True
            length = 0
            row_class = classes[member]
            lower = upper = diameter
        length += 1
        lower, upper = min(lower, diameter), max(upper, diameter)
    return starts


def _move_boundary(
    rows, starts, priority, classes, diameter, ratio, limit, core
):
    """Apply one compatible merge and/or one priority-weighted split.

    Args:
        rows: Ordered arrays of active subgroup indices.
        starts: Mutable candidate boundary mask.
        priority: Allocation priority per subgroup.
        classes: Physical compatibility labels.
        diameter: Representative dry diameters (m).
        ratio: Maximum joint receiving diameter ratio.
        limit: Maximum subgroups in a newly formed row.
        core: Target number of statistical rows.

    Returns:
        True when a boundary changed. Ties follow catalog order.
    """
    scores = [float(priority[row].sum()) for row in rows]
    splittable = [index for index, row in enumerate(rows) if len(row) > 1]
    recipient = max(splittable, key=scores.__getitem__, default=-1)
    if len(rows) >= core:
        candidates = []
        for left in range(len(rows) - 1):
            if len(rows) == core and recipient in (left, left + 1):
                continue
            joined = np.concatenate(rows[left : left + 2])
            if (
                len(joined) <= limit
                and np.all(classes[joined] == classes[joined[0]])
                and diameter[joined].max() <= ratio * diameter[joined].min()
            ):
                candidates.append((scores[left] + scores[left + 1], left))
        if not candidates:
            return False
        cost, donor = min(candidates)
        if len(rows) == core and (recipient < 0 or cost >= scores[recipient]):
            return False
        starts[rows[donor + 1][0]] = False
        if len(rows) > core:
            return True
    if recipient < 0:
        return False
    members = rows[recipient]
    # Split before the first member after half of this row's priority.
    cut = (
        np.searchsorted(np.cumsum(priority[members]), scores[recipient] / 2) + 1
    )
    starts[members[min(cut, len(members) - 1)]] = True
    return True
