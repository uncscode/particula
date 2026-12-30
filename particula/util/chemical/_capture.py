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


def _numeric(value, depth=0):
    """Check the original input without invoking conversion hooks again."""
    if type(value) is np.ndarray:
        return value.dtype.kind in "fiu"
    if type(value) is list or type(value) is tuple:
        # NumPy 2 accepts at most 64 axes. Bound cycles before conversion.
        return depth < 64 and all(_numeric(item, depth + 1) for item in value)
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
