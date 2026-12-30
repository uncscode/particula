"""Citation selection for direct chemical lookups."""

import numpy as np

from particula._citation_guard import native_real, seen_marks

from . import thermo_import


def observing(identifier):
    """Require an explicit collection and a nonblank native identifier."""
    return (
        seen_marks() is not None
        and type(identifier) is str
        and bool(identifier.strip())
    )


def _numeric(value):
    """Inspect each sequence once and leave shape validation to NumPy."""
    if type(value) is not list and type(value) is not tuple:
        return _numeric_leaf(value)
    pending = [value]
    visited = set()
    while pending:
        sequence = pending.pop()
        if id(sequence) in visited:
            continue
        visited.add(id(sequence))
        for item in sequence:
            if type(item) is list or type(item) is tuple:
                pending.append(item)
            elif not _numeric_leaf(item):
                return False
    return True


def _numeric_leaf(value):
    """Exclude opaque conversions and boolean arrays."""
    if type(value) is np.ndarray:
        return value.dtype.kind in "fiu"
    return native_real(value)


def grid_eligible(backend, identifier, temperature):
    """Check operands before a conversion hook can rewrite the input."""
    return (
        observing(identifier)
        and backend is thermo_import._ORIGINAL_CHEMICAL
        and _numeric(temperature)
    )


def record_grid(scope, eligible, temps, result):
    """Credit Thermo once for a complete, finite temperature query."""
    if (
        eligible
        and result.size
        and np.all(np.isfinite(temps))
        and np.all(temps > 0)
        and np.all(np.isfinite(result))
    ):
        from particula.citations._collection import mark

        mark(scope)
