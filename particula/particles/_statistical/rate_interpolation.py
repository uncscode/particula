"""Select local interpolation points for single-vapor condensation proposals."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RateInterpolation:
    """Exact node indices and a pair of weighted anchors for every live node."""

    anchors: np.ndarray
    left: np.ndarray
    right: np.ndarray
    weight: np.ndarray


def get_rate_interpolation(mass, group, volatile):
    """Select short, nearly linear chords in wet mass and composition.

    Args:
        mass: Positive live-node material masses (kg/member) in packet order.
        group: Source subgroup for each node, contiguous or interleaved.
        volatile: The single mapped material column in the same order.

    Returns:
        Node indices and fixed interpolation weights. Pure-volatile nodes
        remain exact because an evaporation front can retire their counts.
    """
    total = mass.sum(axis=1)
    features = np.column_stack(
        (np.log(total) / 0.16, mass / total[:, None] / 0.20)
    )
    # Test presence directly to preserve tiny nonvolatile cores.
    has_core = np.any(np.delete(mass, volatile, axis=1) > 0, axis=1)
    left = np.arange(len(mass), dtype=np.int32)
    right = left.copy()
    weight = np.zeros(len(mass))
    ordered = np.argsort(group, kind="stable")
    pending = [
        members[has_core[members]]
        for members in np.split(
            ordered, np.flatnonzero(np.diff(group[ordered])) + 1
        )
    ]
    while pending:
        members = pending.pop()
        if len(members) < 3:
            continue
        axis = np.ptp(features[members], axis=0).argmax()
        members = members[np.argsort(features[members, axis], kind="stable")]
        values = features[members]
        width = values[-1, axis] - values[0, axis]
        coordinates = (
            (values[:, axis] - values[0, axis]) / width
            if width
            else np.zeros(len(members))
        )
        residual = np.max(
            abs(
                values
                - values[0]
                - coordinates[:, None] * (values[-1] - values[0])
            ),
            axis=1,
        )
        if width > 1 or residual.max() > 0.1:
            cut = len(members) // 2 if width > 1 else int(residual.argmax())
            pending.extend((members[: cut + 1], members[cut:]))
        else:
            interior = members[1:-1]
            left[interior], right[interior] = members[0], members[-1]
            weight[interior] = coordinates[1:-1]
    # A shared endpoint used by an adjacent chord must itself be evaluated.
    anchors = np.unique(np.concatenate((left, right)))
    left[anchors] = right[anchors] = anchors
    weight[anchors] = 0.0
    return RateInterpolation(anchors, left, right, weight)
