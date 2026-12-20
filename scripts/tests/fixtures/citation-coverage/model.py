"""Dimensionless synthetic calculations for the contributor walkthrough."""

import math

from particula.citations._collection import mark


def _magnitude(x: float) -> float:
    """Return a magnitude using an external helper."""
    return math.fabs(x)


def evaluate(x: float, *, doubled: bool) -> float:
    """Select a synthetic method. References are in the fixture topic."""
    value = _magnitude(x)
    if doubled:
        result = 2 * value
        mark("demo.double")
        return result
    mark("demo.identity")
    return value
